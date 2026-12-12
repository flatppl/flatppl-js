'use strict';

// One model coordinate at a time (§06, Likelihoods and posteriors). Both
// curves refit all free nuisance coordinates, including components of arrays.
import type { Curvature, Curve, Mode, Problem } from './fit-types';
const { maximize, curvature, precondition } = require('./fit-mode.ts');
const { probit, numericalQuantile } = require('./inverse-cdf.ts');

type Field = { mean: number; sd: number };
type Point = { x: number; log: number; position: Float64Array; field?: Field };
type Visit = (x: number, position: Float64Array, info: Curvature) => Field | void;

/** Conditioning leaves the model coordinates unchanged. For Laplace,
 * integrating out the nuisance Gaussian contributes (2π)^(d/2) / √det H.
 * The dimension and the joint score at the mode cancel on normalization. */
function conditional(problem: Problem, mode: Mode, index: number, mass: number, laplace: boolean, visit?: Visit) {
  if (!mode.converged) throw new Error(`The joint fit did not converge. ${mode.status}`);
  if (!(mass > 0 && mass < 1)) throw new Error('Interval probability must be between zero and one.');
  const lower = problem.lower.slice(), upper = problem.upper.slice();
  if (!(lower[index] < upper[index])) throw new Error('Select a free parameter for the interval.');
  lower[index] = upper[index] = mode.position[index];
  const fixed = { ...problem, initial: mode.position, lower, upper };
  // All refits share the same nuisance subspace and its initial scaling.
  if (!fixed.fisher && fixed.initial.length > 2) fixed.preconditioner = precondition(fixed);
  return (x: number, warm: Float64Array): Point => {
    fixed.initial = warm.slice();
    fixed.initial[index] = lower[index] = upper[index] = x;
    const fit: Mode = x === mode.position[index] ? mode : maximize(fixed);
    // At a physical endpoint the density itself may vanish, e.g. a
    // positive count at zero rate. No Gaussian volume is needed there.
    if (fit.value === -Infinity && (x === problem.lower[index] || x === problem.upper[index])) {
      return { x, log: -Infinity, position: warm };
    }
    if (!fit.converged) throw new Error(`Nuisance refit at ${x} failed. ${fit.status}`);
    const { position } = fit;
    const log = fit.value - mode.value;
    if (log > 1e-6) throw new Error(`Nuisance refit at ${x} improved the joint maximum. Refit from this point.`);
    if (!laplace) return { x, log, position };
    const info: Curvature = curvature(fixed, position, !!visit);
    const field = visit?.(x, position, info) || undefined;
    return { x, log: log - 0.5 * info.logDet, position, field };
  };
}

/** The one-degree-of-freedom Wilks cutoff is the square of a Normal quantile.
 * Follow the connected interval around the maximum, retaining attained bounds. */
function profile(problem: Problem, mode: Mode, index: number, mass: number): Curve {
  const fit = conditional(problem, mode, index, mass, false);
  const center = fit(mode.position[index], mode.position);
  const cutoff = -probit((1 - mass) / 2);
  const ratio = (p: Point) => Math.max(0, -2 * p.log);
  const notes: string[] = [];

  function endpoint(sign: number, inner = center, outer?: Point): Point {
    const bound = sign < 0 ? problem.lower[index] : problem.upper[index];
    let step = Math.max(1, Math.abs(center.x)) / 8;
    for (let k = 0; k < 128; k++) {
      if (inner.x === bound) return inner;
      let x: number;
      if (outer) {
        // Interpolate in √(−2 Δlog L), linear for a quadratic profile.
        const a = Math.sqrt(ratio(inner)), b = Math.sqrt(ratio(outer));
        const t = Number.isFinite(b) ? (cutoff - a) / (b - a) : 0.875;
        const span = outer.x - inner.x;
        x = inner.x + span * t;
        if (t <= 0.1 || t >= 0.9 || x === inner.x || x === outer.x) x = inner.x + span / 2;
      } else {
        x = center.x + sign * step;
        if (sign * (x - bound) > 0) x = bound;
        step *= 2;
      }
      if (!Number.isFinite(x)) break;
      if (x === inner.x || x === outer?.x) {
        if (!outer || inner === center) break;
        notes.push(`The ${sign < 0 ? 'lower' : 'upper'} endpoint is limited by coordinate precision.`);
        return inner;
      }
      const trial = fit(x, inner.position);
      const r = Math.sqrt(ratio(trial));
      if (Math.abs(r - cutoff) < 1e-7 * cutoff) return trial;
      if (r > cutoff) outer = trial;
      else inner = trial;
    }
    throw new Error(`Could not locate the ${sign < 0 ? 'lower' : 'upper'} profile endpoint.`);
  }

  // Bracketing trials cluster at the endpoints and can overshoot the plot.
  function side(sign: number) {
    const end = endpoint(sign), points: Point[] = [];
    if (end.x === problem.lower[index]) notes.push('Reached the lower bound.');
    if (end.x === problem.upper[index]) notes.push('Reached the upper bound.');
    if (end === center) return points;
    let warm = center.position;
    for (let i = 1; i < 10; i++) {
      const point = fit(center.x + (end.x - center.x) * (i / 10), warm);
      // A coarse bracket can span a valley between two local maxima.
      if (ratio(point) > cutoff * cutoff) {
        return points.concat(endpoint(sign, points[points.length - 1] ?? center, point));
      }
      points.push(point);
      warm = point.position;
    }
    return points.concat(end);
  }
  const points = side(-1).reverse().concat(center, side(1));
  const x = points.map(p => p.x);
  return { x, y: points.map(ratio), lower: x[0], upper: x[x.length - 1], note: notes.join(' ') || undefined };
}

/** Each consecutive pair of gaps is a Simpson panel. Invert the integral
 * of its quadratic interpolant so the interval uses the same mass rule. */
function quantile(x: number[], y: number[], probability: number, step: number): number {
  for (let i = step > 0 ? 0 : x.length - 1; i + step > 0 && i + step < x.length; i += 2 * step) {
    const a = y[i], m = y[i + step], b = y[i + 2 * step], width = x[i + 2 * step] - x[i];
    const area = Math.abs(width) * (a + 4 * m + b) / 6;
    if (probability <= area) {
      const cdf = (t: number) => t * (a + t * ((4 * m - 3 * a - b) / 2
        + t * (2 / 3) * (a - 2 * m + b))) * Math.abs(width) / area;
      return x[i] + width * numericalQuantile(cdf, probability / area, 0, 1);
    }
    probability -= area;
  }
  throw new Error('Could not locate the marginal quantile.');
}

/** Nested Laplace approximation for one scalar. Grow panels geometrically
 * from the joint mode. Check tails by mass on that scale, since a low
 * density alone does not imply a small tail on an unbounded interval. */
function marginal(problem: Problem, mode: Mode, index: number, mass: number, visit?: Visit): Curve {
  const fit = conditional(problem, mode, index, mass, true, visit);
  const center = fit(mode.position[index], mode.position);
  const tail = (1 - mass) / 2;

  function side(sign: number) {
    const bound = sign < 0 ? problem.lower[index] : problem.upper[index];
    const points: Point[] = [];
    let largest = -Infinity;

    // Compare one Simpson panel with its two halves. Scale in log space
    // before comparing mass and keep the finer grid for plotting and reuse.
    function refine(a: Point, m: Point, b: Point, depth: number) {
      const l = fit((a.x + m.x) / 2, a.position), r = fit((m.x + b.x) / 2, m.position);
      const knots = [a, l, m, r, b];
      const peak = Math.max(a.log, l.log, m.log, r.log, b.log);
      const [u, v, w, s, t] = knots.map(p => Math.exp(p.log - peak));
      const coarse = 2 * (u + 4 * w + t), fine = u + 4 * v + 2 * w + 4 * s + t;
      const area = peak + Math.log(Math.abs(b.x - a.x) * (fine / 12));
      const tailRatio = tail * Math.exp(largest - area);
      // Avoid inverting the interpolant at a zero-density endpoint, where
      // a small absolute error can dominate the requested tail probability.
      const resolveBound = b.log === -Infinity && tailRatio < 1;
      // INLA mixes narrow field conditionals even where the hyperparameter
      // density is flat. Both a moving mean and a changing scale matter.
      const resolveField = visit && tailRatio < 1e5 && knots.some((p, i) => {
        const prev = knots[i - 1]?.field;
        if (!prev || !p.field) return false;
        const sd = Math.min(prev.sd, p.field.sd);
        return Math.abs(prev.mean - p.field.mean) > 0.5 * sd || Math.abs(prev.sd - p.field.sd) > 0.08 * sd;
      });
      if (!resolveBound && !resolveField && Math.abs(fine - coarse) <= 3e-5 * fine * Math.max(1, tailRatio)) {
        largest = Math.max(largest, area);
        points.push(l, m, r, b);
        return;
      }
      if (!depth) throw new Error('Marginal quadrature did not converge.');
      refine(a, l, m, depth - 1);
      refine(m, r, b, depth - 1);
    }

    let a = center, step = sign * Math.max(1, Math.abs(center.x)) / 4;
    for (let k = 0; k < 64; k++) {
      if (a.x === bound) return points;
      let x = center.x + step;
      if (sign * (x - bound) > 0) x = bound;
      if (!Number.isFinite(x) || x === a.x) break;
      const m = fit((a.x + x) / 2, a.position);
      // Resolve a narrow central peak before expanding towards either tail.
      if (a === center && m.log < center.log - 2) {
        step = (m.x - center.x) / 2;
        continue;
      }
      const b = fit(x, m.position);
      refine(a, m, b, 48);
      if (b.log + Math.log(Math.abs(x - center.x)) < largest + Math.log(1e-8 * tail)) return points;
      a = b;
      step *= 2;
    }
    throw new Error('Could not resolve the marginal tail.');
  }

  const points = side(-1).reverse().concat(center, side(1));
  return normalizedCurve(points, tail);
}

/** Normalize Simpson panels and read both tails on the integration scale. */
function normalizedCurve(points: { x: number; log: number }[], tail: number): Curve {
  const peak = points.reduce((v, p) => Math.max(v, p.log), -Infinity);
  const x = points.map(p => p.x), y = points.map(p => Math.exp(p.log - peak));
  let total = 0;
  for (let i = 0; i + 2 < x.length; i += 2) {
    total += (x[i + 2] - x[i]) * (y[i] + 4 * y[i + 1] + y[i + 2]) / 6;
  }
  if (!(total > 0 && Number.isFinite(total))) throw new Error('Cannot normalize the marginal.');
  for (let i = 0; i < y.length; i++) y[i] /= total;
  return { x, y, lower: quantile(x, y, tail, 1), upper: quantile(x, y, tail, -1) };
}

module.exports = { profile, marginal, normalizedCurve };
