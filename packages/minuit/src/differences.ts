// SPDX-License-Identifier: LGPL-2.1-or-later
// MnStrategy, Numerical2PGradientCalculator and MnHesse. The finite
// difference steps live in internal coordinates and follow the local scale.
import { clamp, type Point, type Run, type Vector } from './problem.ts';
import { inverseHessian } from './matrix.ts';

export interface Slope { g: Vector; second: Vector; step: Vector }
const cycles = [2, 3, 5], stepTolerance = [0.5, 0.3, 0.1], derivativeTolerance = [0.1, 0.05, 0.02];

/** A user step corresponds to the displacement for a unit error. */
export function initialSlope(r: Run): Slope {
  const second = r.scales.map(s => 2 * r.up / (s * s));
  const g = r.scales.map((s, i) => s * second[i]);
  const step = r.scales.map((s, i) => Math.min(r.bounded[i] ? 0.5 : Infinity, 0.1 * s));
  return { g, second, step };
}

export function slope(r: Run, p: Point, prev: Slope): Slope {
  if (r.gradient) return { ...prev, g: r.gradient(p.x) };
  const { strategy, eps2 } = r;
  const df = 8 * eps2 * (Math.abs(p.value) + r.up);
  const x = p.x.slice(), g = prev.g.slice(), step = prev.step.slice(), second = prev.second.slice();
  for (let i = 0; i < r.n; i++) {
    const floor = 8 * Math.max(r.precision ** 2, eps2 * Math.abs(x[i]));
    const noise = eps2 * (1 + Math.abs(g[i]));
    let last = 0;
    for (let pass = 0; pass < cycles[strategy]; pass++) {
      const optimal = Math.sqrt(df / (Math.abs(second[i]) + noise));
      let h = clamp(optimal, 0.1 * step[i], 10 * step[i]);
      h = Math.max(floor, r.bounded[i] ? Math.min(h, 0.5) : h);
      if (Math.abs(h - last) < h * stepTolerance[strategy]) break;
      x[i] = p.x[i] + h;
      const plus = r.evaluate(x);
      x[i] = p.x[i] - h;
      const minus = r.evaluate(x);
      x[i] = p.x[i];
      const old = g[i];
      step[i] = last = h;
      g[i] = (plus - minus) / (2 * h);
      second[i] = (plus + minus - 2 * p.value) / (h * h);
      if (Math.abs(old - g[i]) < derivativeTolerance[strategy] * (Math.abs(g[i]) + df / h)) break;
    }
  }
  return { g, second, step };
}

/** For an analytic gradient, differentiate its components instead of
 * evaluating every mixed pair of displacements. Symmetry holds up to
 * truncation and rounding errors. This costs 2n rather than O(n²) calls. */
function gradientHessian(r: Run, p: Point) {
  const { n, precision } = r;
  const hessian = new Float64Array(n * n), x = p.x.slice();
  for (let i = 0; i < n; i++) {
    const d = Math.cbrt(precision) * Math.max(Math.abs(x[i]), r.scales[i]);
    x[i] = p.x[i] + d;
    const a = r.gradient!(x);
    x[i] = p.x[i] - d;
    const b = r.gradient!(x);
    x[i] = p.x[i];
    for (let j = 0; j < n; j++) hessian[i * n + j] = (a[j] - b[j]) / (2 * d);
  }
  for (let i = 0; i < n; i++) for (let j = 0; j < i; j++) {
    hessian[i * n + j] = hessian[j * n + i] = 0.5 * (hessian[i * n + j] + hessian[j * n + i]);
  }
  return hessian;
}

/** Adjust the step until a second difference rises above roundoff, then
 * reuse the upper samples in every off-diagonal difference. */
function numericalHessian(r: Run, p: Point, s: Slope) {
  const { n, strategy, eps2 } = r;
  const hessian = new Float64Array(n * n), forward = new Float64Array(n);
  const x = p.x.slice();
  const target = Math.sqrt(eps2) * (Math.abs(p.value) + r.up);
  for (let i = 0; i < n; i++) {
    const floor = 8 * eps2 * (Math.abs(x[i]) + eps2);
    let d = Math.max(s.step[i], floor);
    for (let pass = 0; pass < [3, 5, 7][strategy]; pass++) {
      let plus = 0, minus = 0, delta = 0;
      for (let trial = 0; trial < 5; trial++) {
        x[i] = p.x[i] + d;
        plus = r.evaluate(x);
        x[i] = p.x[i] - d;
        minus = r.evaluate(x);
        x[i] = p.x[i];
        delta = plus + minus - 2 * p.value;
        if (delta !== 0) break;
        if (r.bounded[i] && d > 0.5) return;
        d = Math.min(10 * d, r.bounded[i] ? 0.51 : Infinity);
      }
      if (!Number.isFinite(delta) || delta === 0) return;
      const prev = s.second[i], second = delta / (d * d);
      s.g[i] = (plus - minus) / (2 * d);
      s.second[i] = hessian[i * n + i] = second;
      s.step[i] = d;
      forward[i] = plus;
      const next = clamp(Math.sqrt(2 * target / Math.abs(second)), floor, r.bounded[i] ? 0.5 : Infinity);
      if (Math.abs(next - d) < next * stepTolerance[strategy] ||
          Math.abs(second - prev) < Math.abs(second) * derivativeTolerance[strategy]) break;
      d = clamp(next, 0.1 * d, 10 * d);
    }
  }
  for (let i = 0; i < n; i++) {
    x[i] += s.step[i];
    for (let j = i + 1; j < n; j++) {
      x[j] += s.step[j];
      const delta = r.evaluate(x) + p.value - forward[i] - forward[j];
      x[j] = p.x[j];
      hessian[i * n + j] = hessian[j * n + i] = delta / (s.step[i] * s.step[j]);
    }
    x[i] = p.x[i];
  }
  // The differences optimal for curvature are too wide for an EDM test.
  if (strategy > 0) s.g = slope(r, p, s).g;
  return hessian;
}

export function hessian(r: Run, p: Point, s: Slope) {
  const h = r.gradient ? gradientHessian(r, p) : numericalHessian(r, p, s);
  if (!h || r.exhausted()) return;
  for (let i = 0; i < r.n; i++) {
    if (h[i * r.n + i] === 0) return;
    s.second[i] = h[i * r.n + i];
  }
  return inverseHessian(h, r.n, r.eps2);
}
