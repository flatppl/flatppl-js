// SPDX-License-Identifier: LGPL-2.1-or-later
// MnStrategy, Numerical2PGradientCalculator and MnHesse. The finite
// difference steps live in internal coordinates and follow the local scale.
import { clamp, type Point, type Run, type Vector } from './problem.ts';
import { inverseHessian } from './matrix.ts';

export interface Slope { g: Vector; second: Vector; step: Vector; analytic?: boolean }
const cycles = [2, 3, 5], stepTolerance = [0.5, 0.3, 0.1], derivativeTolerance = [0.1, 0.05, 0.02];

/** A user step corresponds to the displacement for a unit error. */
export function initialSlope(r: Run): Slope {
  const second = r.scales.map(s => 2 * r.up / (s * s));
  const g = r.scales.map((s, i) => s * second[i]);
  const step = r.scales.map((s, i) => Math.min(r.bounded[i] ? 0.5 : Infinity,
    Math.max(0.1 * s, 8 * r.eps2 * (Math.abs(r.initial[i]) + r.eps2))));
  return { g, second, step };
}

export function slope(r: Run, p: Point, prev: Slope): Slope {
  if (r.gradient) return { ...prev, g: r.gradient(p.x), analytic: true };
  return numericalSlope(r, p, prev);
}

// Minuit2 estimates the starting curvature from the FCN even when the
// caller supplies first derivatives for the subsequent MIGRAD steps.
export function numericalSlope(r: Run, p: Point, prev: Slope): Slope {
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
      second[i] = (plus + minus - 2 * p.value) / h / h;
      if (Math.abs(old - g[i]) < derivativeTolerance[strategy] * (Math.abs(g[i]) + df / h)) break;
    }
  }
  return { g, second, step };
}

/** HessianGradientCalculator refines the gradient for the EDM estimate
 * at a smaller displacement than the one used for second differences. */
function refineGradient(r: Run, p: Point, s: Slope) {
  const x = p.x.slice();
  const df = 4 * r.eps2 * (Math.abs(p.value) + r.up);
  for (let i = 0; i < r.n; i++) {
    const floor = 4 * r.eps2 * (x[i] + r.eps2);
    const noise = r.eps2 * (1 + Math.abs(s.g[i]));
    let d = Math.max(floor, Math.min(0.2 * s.step[i], Math.sqrt(df / (Math.abs(s.second[i]) + noise))));
    let previous = 1e4;
    for (let j = 0; j < [1, 2, 6][r.strategy]; j++) {
      x[i] = p.x[i] + d;
      const plus = r.evaluate(x);
      x[i] = p.x[i] - d;
      const minus = r.evaluate(x);
      x[i] = p.x[i];
      const next = (plus - minus) / (2 * d);
      if (next === 0) break;
      const delta = Math.abs(s.g[i] - next);
      const change = delta / Math.abs(next);
      if (j > 1 && change > previous) break;
      previous = change;
      s.g[i] = next;
      s.step[i] = d;
      if (change < 0.05 || delta < r.precision * (Math.abs(plus) + Math.abs(minus)) / d || d < floor) break;
      d *= 0.2;
    }
  }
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
  if (strategy > 0) refineGradient(r, p, s);
  return hessian;
}

export function hessian(r: Run, p: Point, s: Slope) {
  r.evaluate(p.x);
  if (s.analytic) {
    const initial = numericalSlope(r, p, initialSlope(r));
    s.step = initial.step;
    s.second = initial.second;
    s.analytic = false;
  }
  const h = numericalHessian(r, p, s);
  if (!h || r.exhausted()) return;
  for (let i = 0; i < r.n; i++) {
    if (h[i * r.n + i] === 0) return;
    s.second[i] = h[i * r.n + i];
  }
  return inverseHessian(h, r.n, r.eps2);
}
