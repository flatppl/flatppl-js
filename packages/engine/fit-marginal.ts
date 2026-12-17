'use strict';

// Scalar and pairwise profiles (§06, Likelihoods and posteriors).
// Each trial refits the free nuisance coordinates, including components of arrays.
import type { Contour, Curvature, Curve, Mode, Problem, ProfileGrid } from './fit-types';
const { maximize, curvature, precondition } = require('./fit-mode.ts');
const { probit, numericalQuantile } = require('./inverse-cdf.ts');

type Field = { mean: number; sd: number };
type Point = { x: number; log: number; position: Float64Array; field?: Field; info?: Curvature };
type Visit = (x: number, position: Float64Array, info: Curvature) => Field | void;
type Refit = (fixed: Problem) => Mode;

function checkMass(mass: number) {
  if (!(mass > 0 && mass < 1)) throw new Error('Interval probability must be between zero and one.');
}

/** Conditioning leaves the model coordinates unchanged. For Laplace,
 * integrating out the nuisance Gaussian contributes (2π)^(d/2) / √det H.
 * The dimension and the reference score cancel on normalization. */
function conditional(problem: Problem, mode: Mode, index: number, laplace: boolean | 'draw',
  visit?: Visit, other?: number, grid?: { refit?: Refit }) {
  const refit = grid?.refit ?? maximize;
  if (!mode.converged) throw new Error(`The joint fit did not converge. ${mode.status}`);
  const lower = problem.lower.slice(), upper = problem.upper.slice();
  const held = other === undefined ? [index] : [index, other];
  for (const i of held) {
    if (!(lower[i] < upper[i])) throw new Error('Select free parameters for the interval.');
    lower[i] = upper[i] = mode.position[i];
  }
  const hasNuisance = lower.some((x, i) => x < upper[i]);
  const fixed = { ...problem, initial: mode.position, lower, upper };
  // A scale can change the field curvature by orders of magnitude along
  // a marginal. Reuse the initial scaling only for local profiles.
  if (refit === maximize && !laplace && !fixed.fisher && fixed.initial.length > 2) fixed.preconditioner = precondition(fixed);
  return (x: number, warm: Float64Array, y?: number): Point => {
    fixed.initial = warm.slice();
    fixed.initial[index] = lower[index] = upper[index] = x;
    if (other !== undefined) fixed.initial[other] = lower[other] = upper[other] = y!;
    let fit = held.every(i => lower[i] === mode.position[i]) ? mode : refit(fixed);
    // A previous nuisance optimum can give zero likelihood on this slice
    // (e.g. zero Poisson background at zero signal). Retry from the interior.
    if (fit.value === -Infinity && warm.some((v, i) => lower[i] < upper[i] && (v === lower[i] || v === upper[i]))) {
      fixed.initial = fixed.initial.map((v, i) => {
        if (lower[i] === upper[i] || (v > lower[i] && v < upper[i])) return v;
        const step = Math.min(1, (upper[i] - lower[i]) / 2);
        return v === lower[i] ? v + step : v - step;
      });
      fit = refit(fixed);
    }
    // A rate can cross zero inside the declared parameter range. For a
    // profile this brackets the crossing just like a zero-density endpoint.
    if (fit.value === -Infinity && (!laplace || !hasNuisance || x === problem.lower[index] || x === problem.upper[index])) {
      return { x, log: -Infinity, position: warm };
    }
    // On wide profiles a free scale can move far from the joint mode.
    // Retry a stalled refit with the local curvature at its last iterate.
    if (!fit.converged && fixed.preconditioner && Number.isFinite(fit.value)) {
      fit = refit({ ...fixed, initial: fit.position, preconditioner: undefined });
      // A stalled line search can stay on the same side of a calibration
      // knot after rescaling. Retry the slice from the joint optimum.
      if (!fit.converged && grid && warm !== mode.position) {
        fixed.initial = mode.position.slice();
        for (const i of held) fixed.initial[i] = lower[i];
        fit = refit(fixed);
      }
    }
    if (!fit.converged) throw new Error(`Nuisance refit at ${x} failed. ${fit.status}`);
    const { position } = fit;
    const log = fit.value - mode.value;
    // Intervals and continuous contours need the joint maximum. A grid
    // uses its own best score, and Laplace cancels the reference density.
    if (!laplace && !grid && log > 1e-6) throw new Error(`Nuisance refit at ${x} improved the joint maximum. Refit from this point.`);
    if (!laplace) return { x, log, position };
    const info: Curvature = curvature(fixed, position, !!visit);
    if (laplace === 'draw') return { x, log, position, info };
    const field = visit?.(x, position, info) || undefined;
    return { x, log: log - 0.5 * info.logDet, position, field };
  };
}

const ratio = (p: Point) => Math.max(0, -2 * p.log);

/** Bracket the connected interval on a profile through its conditional
 * maximum. In a joint region this slice already used some of the cutoff. */
function profileLine(problem: Problem, index: number, fit: (x: number, warm: Float64Array) => Point,
                     center: Point, limit: number, steps: number, notes: string[]) {
  const offset = ratio(center);
  if (offset > limit * (1 + 1e-6)) throw new Error('The joint profile has disconnected slices.');
  if (offset >= limit * (1 - 1e-7)) return [center];
  const cutoff = Math.sqrt(limit - offset);
  const distance = (p: Point) => Math.sqrt(Math.max(0, ratio(p) - offset));

  function endpoint(sign: number, inner = center, outer?: Point): Point {
    const bound = sign < 0 ? problem.lower[index] : problem.upper[index];
    let step = Math.max(1, Math.abs(center.x)) / 8;
    for (let k = 0; k < 128; k++) {
      if (inner.x === bound) return inner;
      let x: number;
      if (outer) {
        // Interpolate in √(−2 Δlog L), linear for a quadratic profile.
        const a = distance(inner), b = distance(outer);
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
      const r = distance(trial);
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
    for (let i = 1; i < steps; i++) {
      const t = Math.sin(i * Math.PI / (2 * steps));
      const point = fit(center.x + (end.x - center.x) * t, warm);
      // A coarse bracket can span a valley between two local maxima.
      if (ratio(point) > limit) {
        return points.concat(endpoint(sign, points[points.length - 1] ?? center, point));
      }
      points.push(point);
      warm = point.position;
    }
    return points.concat(end);
  }
  return side(-1).reverse().concat(center, side(1));
}

/** The one-degree-of-freedom Wilks cutoff is a squared Normal quantile. */
function profile(problem: Problem, mode: Mode, index: number, mass: number): Curve {
  checkMass(mass);
  const fit = conditional(problem, mode, index, false);
  const center = fit(mode.position[index], mode.position);
  const notes: string[] = [];
  const points = profileLine(problem, index, fit, center, probit((1 - mass) / 2) ** 2, 10, notes);
  const x = points.map(p => p.x);
  return { x, y: points.map(ratio), lower: x[0], upper: x[x.length - 1], note: notes.join(' ') || undefined };
}

/** A two-degree-of-freedom Wilks region. Project onto x, then follow the
 * lower and upper y crossings at each x. This tracks tilted and curved
 * regions without assuming an ellipse or radial symmetry about the MLE. */
function contour(problem: Problem, mode: Mode, x: number, y: number, mass: number): Contour {
  checkMass(mass);
  const project = conditional(problem, mode, x, false);
  const pair = conditional(problem, mode, y, false, undefined, x);
  const limit = -2 * Math.log1p(-mass);
  const notes: string[] = [];
  const slices = profileLine(problem, x, project, project(mode.position[x], mode.position), limit, 24, notes);
  const lower: number[][] = [], upper: number[][] = [];
  for (const slice of slices) {
    const center = { ...slice, x: slice.position[y] };
    const fit = (v: number, warm: Float64Array) => pair(v, warm, slice.x);
    const line = profileLine(problem, y, fit, center, limit, 1, notes);
    lower.push([slice.x, line[0].x]);
    upper.push([slice.x, line[line.length - 1].x]);
  }
  const points = lower.concat(upper.reverse(), [lower[0]]);
  return { mass, limit, points, note: notes.length ? 'The contour reaches a bound or coordinate precision limit.' : undefined };
}

/** Profile every pair of supplied coordinates once, across all contour levels.
 * The reference is the highest grid score, which can differ from the mode. */
function profileGrid(problem: Problem, mode: Mode, indices: number[], axes: number[][], refit?: Refit, restart = false): ProfileGrid {
  const [i, j] = indices;
  if (indices.length !== 2 || i === j || axes?.length !== 2) throw new Error('Choose two different free parameters and both grid axes.');
  function axis(values: number[], k: number) {
    if (values.length < 2 || values.some((v, t) => !Number.isFinite(v) || (t > 0 && v <= values[t - 1])
        || !(v >= problem.lower[k] && v <= problem.upper[k]))) {
      throw new Error('Each grid axis needs at least two increasing finite values within the parameter bounds.');
    }
    return Float64Array.from(values);
  }
  const x = axis(axes[0], i), y = axis(axes[1], j);
  const pair = conditional(problem, mode, i, false, undefined, j, { refit });
  const deviance = new Float64Array(x.length * y.length);
  let best = 0, first = mode.position;
  for (let a = 0; a < x.length; a++) {
    let warm = first;
    for (let b = 0; b < y.length; b++) {
      // Independent starts avoid carrying a local optimum along a grid row.
      const point = pair(x[a], restart ? problem.initial : warm, y[b]);
      if (!Number.isFinite(point.log)) throw new Error('The fitted grid contains a nonfinite score. Narrow the grid axes.');
      warm = point.position;
      if (b === 0) first = warm;
      const k = b * x.length + a;
      deviance[k] = -2 * point.log;
      if (deviance[k] < deviance[best]) best = k;
    }
  }
  const offset = deviance[best];
  for (let k = 0; k < deviance.length; k++) deviance[k] -= offset;
  return { x, y, deviance, best: [x[best % x.length], y[Math.floor(best / x.length)]] };
}

/** Each consecutive pair of gaps is a Simpson panel. Invert the integral
 * of its quadratic interpolant so the interval uses the same mass rule. */
function quantile(x: number[], y: number[], probability: number, step: number): number {
  for (let i = step > 0 ? 0 : x.length - 1; i + step > 0 && i + step < x.length; i += 2 * step) {
    const a = y[i], m = y[i + step], b = y[i + 2 * step], width = x[i + 2 * step] - x[i];
    const area = Math.abs(width) * (a + 4 * m + b) / 6;
    if (area > 0 && probability <= area) {
      const cdf = (t: number) => t * (a + t * ((4 * m - 3 * a - b) / 2
        + t * (2 / 3) * (a - 2 * m + b))) * Math.abs(width) / area;
      return x[i] + width * numericalQuantile(cdf, probability / area, 0, 1);
    }
    probability -= area;
  }
  throw new Error('Could not locate the marginal quantile.');
}

/** Nested Laplace approximation for one scalar. Grow panels geometrically
 * from the reference fit. Check tails by mass on that scale, since a low
 * density alone does not imply a small tail on an unbounded interval. */
function marginal(problem: Problem, mode: Mode, index: number, mass: number, visit?: Visit): Curve {
  checkMass(mass);
  const fit = conditional(problem, mode, index, true, visit);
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
      if (peak === -Infinity) {
        points.push(l, m, r, b);
        return;
      }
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

/** Draw a continuous marginal value, then refit at that value. Simpson
 * nodes are integration points and can include both support endpoints. */
function marginalSampler(problem: Problem, mode: Mode, index: number) {
  const { x, y } = marginal(problem, mode, index, 0.99);
  const fit = conditional(problem, mode, index, 'draw');
  return {
    knots: x.length,
    sample(u: number) {
      const { position, info } = fit(quantile(x, y, u, 1), mode.position);
      if (!info) throw new Error('Sampled a point with zero marginal density.');
      return { position, free: info.free, factor: info.factor };
    },
  };
}

module.exports = { profile, contour, profileGrid, marginal, marginalSampler, normalizedCurve };
