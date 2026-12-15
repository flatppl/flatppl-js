// SPDX-License-Identifier: LGPL-2.1-or-later
// VariableMetricBuilder, MnLineSearch and NegativeG2LineSearch. Minuit's
// EDM is the predicted remaining fall, not a norm of the raw gradient.
import { callLimit, clamp, type Point, type Quality, type Result, type Run, type Vector } from './problem.ts';
import { hessian, initialSlope, slope, type Slope } from './differences.ts';
import { davidon, dot, edm, multiply } from './matrix.ts';

type Sample = { t: number; f: number };

/** Start with the Newton step and the slope at zero. Once three objective
 * values are available, interpolate a parabola through the best samples. */
function line(r: Run, p: Point, step: Vector, slope0: number): Point {
  let best: Sample = { t: 0, f: p.value };
  const x = p.x.slice();
  function sample(t: number) {
    for (let i = 0; i < x.length; i++) x[i] = p.x[i] + t * step[i];
    const trial = { t, f: r.evaluate(x) };
    if (trial.f < best.f) best = trial;
    return trial;
  }
  function finish() {
    return best.t === 0 ? p : { x: step.map((s, i) => p.x[i] + best.t * s), value: best.f };
  }

  let first = best, second = sample(1), third: Sample;
  let lower = -100, upper = 1000, width = 5, gap = 0.05, calls = 2;
  do {
    const { f, t } = second;
    const denom = 2 * (f - p.value - slope0 * t) / (t * t);
    const proposed = denom === 0 ? 1 : -slope0 / denom;
    let u = proposed < 0 ? width : clamp(proposed, gap, width);
    if (Math.abs(u - 1) < gap) {
      if (f < p.value) return finish();
      u = 1 + gap;
    }
    third = sample(u);
    calls++;
    if (proposed < 0) {
      const opposite = sample(2 * proposed - 1);
      if (opposite.f < third.f) {
        third = opposite;
        lower += third.t;
      }
    }
    if (best.f < p.value) break;
    second = third;
    gap = 0.05 * Math.abs(third.t);
    upper = width = third.t - gap;
  } while (calls < 12 && !r.exhausted());

  while (calls < 12 && !r.exhausted()) {
    width = Math.max(width, 2 * Math.abs(best.t));
    const s = (second.f - first.f) / (second.t - first.t);
    const a = ((third.f - first.f) / (third.t - first.t) - s) / (third.t - second.t);
    const b = s - a * (second.t + first.t);
    let u = a < r.eps2 ? best.t - Math.sign(2 * a * best.t + b) * width : -b / (2 * a);
    if (!Number.isFinite(u)) break;
    u = clamp(u, Math.max(lower, best.t - width), Math.min(upper, best.t + width));
    let trial: Sample;
    do {
      const tol = gap * Math.max(1, Math.abs(u));
      if (Math.min(Math.abs(first.t - u), Math.abs(second.t - u), Math.abs(third.t - u)) < tol) return finish();
      const lastBest = best.t;
      trial = sample(u);
      if (best.t === lastBest) {
        if (u > best.t) upper = Math.min(upper, u - gap);
        else lower = Math.max(lower, u + gap);
      }
      calls++;
      if (trial.f <= Math.max(first.f, second.f, third.f)) break;
      u = 0.5 * (u + best.t);
    } while (calls < 12 && !r.exhausted());
    if (first.f > second.f && first.f > third.f) first = trial;
    else if (second.f > first.f && second.f > third.f) second = trial;
    else third = trial;
  }
  return finish();
}

/** Check for negative curvature at stationary starts. Bound transforms
 * also have turning points where the internal gradient vanishes. */
function start(r: Run, p: Point) {
  let s = slope(r, p, initialSlope(r));
  for (let iter = 0; iter <= 2 * r.n && !r.exhausted(); iter++) {
    if (r.gradient) {
      for (let i = 0; i < r.n; i++) {
        if (Math.abs(s.g[i]) > r.eps2) continue;
        const x = p.x.slice(), d = s.step[i];
        x[i] += d;
        const plus = r.evaluate(x);
        x[i] -= 2 * d;
        s.second[i] = (plus + r.evaluate(x) - 2 * p.value) / (d * d);
      }
    }
    const i = s.second.findIndex((v, j) => v <= 0 && (Math.abs(v) > r.precision || Math.abs(s.g[j]) > r.precision));
    if (i < 0) break;
    const step = new Float64Array(r.n);
    step[i] = s.g[i] < 0 ? s.step[i] : -s.step[i];
    const next = line(r, p, step, step[i] * s.g[i]);
    if (next === p) break;
    p = next;
    s = slope(r, p, initialSlope(r));
  }
  return { p, s };
}

/** MnHesse can improve a converged mode's error matrix or expose a large
 * EDM that warrants a further MIGRAD pass. */
export function refine(r: Run, p: Point, s: Slope): Result {
  const h = hessian(r, p, s);
  if (!h) return { ...p, valid: false, status: r.exhausted() ? callLimit : 'HESSE failed',
    edm: Infinity, quality: 'failed' };
  const distance = edm(h.inverse, s.g);
  return { ...p, inverse: h.inverse, quality: h.forced ? 'forced' : 'accurate', edm: distance,
    valid: !h.forced && Number.isFinite(distance), status: h.forced ? 'Forced positive definite' : 'HESSE' };
}

export function variableMetric(r: Run, seed: Point): Result {
  let { p, s } = start(r, seed);
  const { n, goal, strategy } = r;
  let v: Vector = new Float64Array(n * n);
  for (let i = 0; i < n; i++) v[i * n + i] = 1 / (s.second[i] > 0 ? s.second[i] : 1);
  let change = 1, quality: Quality = 'approximate';
  if (strategy === 2) {
    const h = refine(r, p, s);
    if (h.inverse) {
      v = h.inverse;
      quality = h.quality!;
      change = 0;
    }
  }
  let distance = edm(v, s.g);
  let lastPass = Infinity;
  while (!r.exhausted()) {
    do {
      if (!s.g.every(Number.isFinite)) {
        return { ...p, valid: false, status: 'Nonfinite gradient', edm: Infinity };
      }
      const step = multiply(v, s.g);
      for (let i = 0; i < n; i++) step[i] = -step[i];
      const slope0 = dot(s.g, step);
      if (!(slope0 < 0)) break;
      const next = line(r, p, step, slope0);
      if (next === p || r.exhausted()) break;
      const nextSlope = slope(r, next, s);
      if (r.exhausted()) break;
      r.count.iterations++;
      const dx = next.x.map((x, i) => x - p.x[i]);
      const dg = nextSlope.g.map((g, i) => g - s.g[i]);
      change = davidon(v, dx, dg, change);
      // Small starting steps can underestimate EDM by orders of magnitude.
      // Use the metric that would produce the next step.
      distance = edm(v, nextSlope.g);
      p = next;
      s = nextSlope;
      quality = 'approximate';
    } while (distance * (1 + 3 * change) > goal);
    if (r.exhausted() || !(strategy === 2 || (strategy === 1 && change > 0.05))) break;
    const h = refine(r, p, s);
    quality = h.quality!;
    if (!h.inverse) break;
    v = h.inverse;
    distance = h.edm;
    change = 0;
    if (distance <= goal || distance >= lastPass) break;
    lastPass = distance;
  }
  if (r.exhausted()) return { ...r.best, valid: false, status: callLimit, edm: Infinity };
  if (quality === 'failed' || quality === 'forced') {
    return { ...p, valid: false, status: quality === 'failed' ? 'HESSE failed' : 'Forced positive definite',
      quality, edm: distance, inverse: quality === 'forced' ? v : undefined };
  }
  const valid = distance >= 0 && distance * (1 + 3 * change) <= Math.max(10 * goal, Math.abs(p.value) * r.eps2);
  return { ...p, edm: distance, valid, inverse: v, quality,
    status: valid ? 'Converged' : 'EDM above tolerance' };
}
