'use strict';

// Local fits in the supplied model coordinates (§06, Likelihoods and posteriors).
// The caller chooses the log density. Neither search nor curvature adds a prior
// or the volume of a coordinate transformation.
import type { Curvature, Mode, Problem } from './fit-types';
import type { Pair, Point, Response } from './gradient-types';
const { dot, searchDirection, updateHistory } = require('./lbfgs.ts');
const { cholesky } = require('./smc-sample.ts');
const { choleskySolve } = require('./ext-linalg-solves.ts');
const differenceStep = Math.cbrt(Number.EPSILON);

/** Evaluators may reuse the gradient buffer. A fixed parameter never needs a derivative. */
function evaluate(problem: Problem, position: Float64Array): Point {
  const { value, grad } = problem.valueGrad(position);
  if (grad.length !== position.length) throw new Error('Fit gradient dimension mismatch.');
  const owned = Float64Array.from(grad);
  for (let i = 0; i < owned.length; i++) if (problem.lower[i] === problem.upper[i]) owned[i] = 0;
  return { position, value, grad: owned };
}

function finite(point: Point): boolean {
  return Number.isFinite(point.value) && point.grad.every(Number.isFinite) && point.position.every(Number.isFinite);
}

function solve(factor: Float64Array, rhs: Float64Array): Float64Array {
  const n = rhs.length;
  return choleskySolve({ shape: [n, n], data: factor }, { shape: [n], data: rhs }).data;
}

/** Average the two estimates of each cross derivative into the triangle
 * read by Cholesky. */
function symmetrize(matrix: Float64Array, n: number): void {
  for (let i = 0; i < n; i++) {
    for (let j = 0; j < i; j++) matrix[i * n + j] = (matrix[i * n + j] + matrix[j * n + i]) / 2;
  }
}

/** Initial L-BFGS metric, reusable across nuisance refits. One gradient
 * probe per free coordinate captures correlations as well as scale. Away
 * from a maximum the curvature can be indefinite, so keep only scales then.
 * Fixed coordinates retain their slots with an identity block.
 * Profiles omit the current iterate and reuse the joint fit. */
function precondition(problem: Problem, center?: Point,
                      probe = (q: Float64Array) => evaluate(problem, q),
                      step = differenceStep): Float64Array {
  const { lower, upper } = problem;
  const { position, grad } = center ?? probe(problem.initial);
  const n = position.length, info = new Float64Array(n * n);
  const nearby = position.map((x, i) => {
    const left = x - lower[i], right = upper[i] - x;
    const h = Math.min(step * Math.max(1, Math.abs(x)), Math.max(left, right) / 2);
    return right >= left ? x + h : x - h;
  });
  for (let j = 0; j < n; j++) {
    if (lower[j] === upper[j]) {
      info[j * n + j] = 1;
      continue;
    }
    const x = position[j];
    const trial = position.slice();
    trial[j] = nearby[j];
    const next = probe(trial);
    if (!finite(next) || trial[j] === x) continue;
    for (let i = 0; i < n; i++) info[i * n + j] = (grad[i] - next.grad[i]) / (trial[j] - x);
  }
  symmetrize(info, n);
  const factor = new Float64Array(n * n);
  if (cholesky(info, factor, n) && factor.every(Number.isFinite)) return factor;
  // A joint mode can sit on a calibration knot. A gradient jump across
  // the knot can make the shared profile metric indefinite. Probe a
  // nearby smooth patch before dropping all nuisance correlations.
  // This changes only the search metric, never the fit or its score.
  if (!center) {
    const trial = probe(nearby);
    if (finite(trial)) return precondition(problem, trial, probe, Math.sqrt(Number.EPSILON));
  }
  factor.fill(0);
  for (let i = 0; i < n; i++) factor[i * n + i] = Math.sqrt(Math.abs(info[i * n + i])) || 1;
  return factor;
}

/** Solve AᵀA d = score on movable coordinates. Unlike the prior-coordinate
 * sampler, a likelihood can have a rank-deficient response. A small ridge
 * regularizes that search direction only, never the observed information. */
function scoringStep(a: Response, grad: Float64Array, movable: number[]): Float64Array {
  const n = movable.length;
  const basis = new Float64Array(grad.length);
  const columns: Float64Array[] = [];
  const information = new Float64Array(n * n);
  let scale = 0;
  for (let i = 0; i < n; i++) {
    basis[movable[i]] = 1;
    const column = a.forward(basis).slice();
    basis[movable[i]] = 0;
    columns.push(column);
    for (let j = 0; j <= i; j++) information[i * n + j] = dot(column, columns[j]);
    scale = Math.max(scale, information[i * n + i]);
  }
  const factor = new Float64Array(n * n);
  if (!cholesky(information, factor, n)) {
    for (let i = 0; i < n; i++) information[i * n + i] += Math.sqrt(Number.EPSILON) * scale;
    if (!cholesky(information, factor, n)) throw new Error('The Fisher information is singular.');
  }
  const rhs = Float64Array.from(movable, i => grad[i]);
  const data = solve(factor, rhs);
  const step = new Float64Array(grad.length);
  for (let i = 0; i < n; i++) step[movable[i]] = data[i];
  return step;
}

/** An outward derivative at a bound satisfies the first-order condition.
 * Zero it for both the search and the L-BFGS curvature update. */
function project({ lower, upper }: Problem, { position, grad }: Point): number[] {
  const movable: number[] = [];
  for (let i = 0; i < grad.length; i++) {
    if ((position[i] === lower[i] && grad[i] <= 0) || (position[i] === upper[i] && grad[i] >= 0)) grad[i] = 0;
    else movable.push(i);
  }
  return movable;
}

/** Projected L-BFGS or Fisher scoring with a backtracking line search. */
function maximize(problem: Problem): Mode {
  const { lower, upper, initial, fisher, maxIterations = 500, tolerance = 1e-6 } = problem;
  const clip = (x: number, i: number) => Math.min(upper[i], Math.max(lower[i], x));
  const history: Pair[] = [];
  let iterations = 0, evaluations = 0, stable = 0;
  function probe(q: Float64Array) {
    evaluations++;
    return evaluate(problem, q);
  }
  let point = probe(initial.map(clip));
  function finish(converged: boolean, status: string): Mode {
    return { position: point.position, value: point.value, converged, status, iterations, evaluations };
  }
  if (!finite(point)) return finish(false, 'Non-finite initial log density or gradient.');
  const factor = problem.preconditioner ?? (!fisher && maxIterations > 0 &&
    point.grad.some(g => g !== 0) ? precondition(problem, point, probe) : undefined);
  const metric = factor ? (v: Float64Array) => solve(factor, v) : 1;
  let movable = project(problem, point);
  for (;;) {
    const { position, grad, value } = point;
    if (movable.every(i => grad[i] === 0)) {
      // A zero start is often an exact stationary point of a symmetric
      // model. Refuse an uphill direction at that point.
      if (iterations === 0) for (const i of movable) {
        const trial = position.slice();
        for (const sign of [-1, 1]) {
          trial[i] = clip(position[i] + sign * differenceStep, i);
          if (probe(trial).value > value + 8 * Number.EPSILON * Math.max(1, Math.abs(value))) {
            return finish(false, 'The starting point is stationary but not a maximum. Change the start.');
          }
        }
      }
      return finish(true, 'Converged.');
    }
    const direction: Float64Array = fisher ? scoringStep(fisher(position), grad, movable)
      : searchDirection(grad, history, metric);
    // The squared Newton decrement measures stationarity in log-density
    // units even when coordinates use very different scales.
    const slope = dot(grad, direction);
    if (slope >= 0 && slope <= tolerance * tolerance) return finish(true, 'Converged.');
    if (iterations >= maxIterations) return finish(false, 'Iteration limit reached.');

    // Stop at the first face. Clipping a long step coordinate by coordinate
    // can reverse ascent on a correlated target.
    let step = 1, hit = -1;
    for (const i of movable) {
      const bound = direction[i] > 0 ? upper[i] : lower[i];
      const limit = (bound - position[i]) / direction[i];
      if (limit > 0 && limit <= step) {
        step = limit;
        hit = i;
      }
    }
    let next: Point | undefined;
    for (let attempt = 0; attempt < 52; attempt++, step /= 2) {
      const trial = position.slice();
      let gain = 0;
      for (const i of movable) {
        trial[i] = !attempt && i === hit ? (direction[i] > 0 ? upper[i] : lower[i])
          : clip(position[i] + step * direction[i], i);
        gain += grad[i] * (trial[i] - position[i]);
      }
      if (!(gain > 0) || !trial.every(Number.isFinite)) continue;
      const candidate = probe(trial);
      if (!finite(candidate)) continue;
      // When the Armijo gain is below rounding error require a reduction
      // in slope along the actual displacement.
      const noise = 8 * Number.EPSILON * Math.max(1, Math.abs(value));
      // Only a feasible slope matters when a short step reaches a bound.
      if (gain <= noise) project(problem, candidate);
      if (candidate.value - value >= 1e-4 * gain ||
          (gain <= noise && candidate.value >= value - noise &&
           Math.abs(dot(candidate.grad, trial.map((x, i) => x - position[i]))) < 0.9 * gain)) {
        next = candidate;
        break;
      }
    }
    if (!next) return finish(false, 'Line search could not improve the fit.');
    // At a kink the one-sided slopes can stay nonzero. Require repeated
    // stability in both parameters and log density on accepted steps.
    const small = Math.abs(next.value - value) <= tolerance * tolerance * Math.max(1, Math.abs(value)) &&
      next.position.every((x, i) => Math.abs(x - position[i]) <= tolerance * Math.max(1, Math.abs(x)));
    stable = small ? stable + 1 : 0;
    const active = project(problem, next);
    if (!fisher) {
      if (active.length !== movable.length || active.some((i, j) => i !== movable[j])) history.length = 0;
      else updateHistory(point, next, history, 10);
    }
    movable = active;
    point = next;
    iterations++;
    if (stable >= 3) return finish(true, 'Converged by step size and log density change.');
  }
}

/** Observed information in the free subspace by central differences of
 * gradients. Each pair of evaluations gives a full column.
 * Laplace integration needs only the log determinant of the precision. */
function curvature(problem: Problem, position: Float64Array, inverse = true, step = differenceStep): Curvature {
  const { lower, upper } = problem;
  const free: number[] = [];
  for (let i = 0; i < position.length; i++) {
    if (lower[i] === upper[i]) continue;
    if (!(position[i] > lower[i] && position[i] < upper[i])) {
      throw new Error('Observed curvature is unavailable at an active bound.');
    }
    free.push(i);
  }
  const n = free.length;
  const information = new Float64Array(n * n);
  for (let j = 0; j < n; j++) {
    const k = free[j], x = position[k];
    const room = Math.min(x - lower[k], upper[k] - x);
    let h = Math.min(room / 2, Math.max(128 * Number.EPSILON * Math.abs(x), step * Math.min(1, room)));
    const minus = position.slice(), plus = position.slice();
    // Require a stable diagonal at two scales. A cusp and a quartic
    // maximum can each give a positive finite difference at a single step.
    let previous = NaN;
    for (let attempt = 0; ; attempt++, h /= 2) {
      minus[k] = x - h;
      plus[k] = x + h;
      const left = evaluate(problem, minus), right = evaluate(problem, plus);
      const span = plus[k] - minus[k];
      if (!(span > 0) || !finite(left) || !finite(right)) throw new Error('Cannot estimate finite observed curvature.');
      const diagonal = (left.grad[k] - right.grad[k]) / span;
      if (Math.abs(diagonal - previous) <= 0.01 * Math.abs(diagonal)) {
        for (let i = 0; i < n; i++) information[i * n + j] = (left.grad[free[i]] - right.grad[free[i]]) / span;
        break;
      }
      if (attempt === 3) throw new Error('The local curvature is unstable. Symmetric errors are unavailable.');
      previous = diagonal;
    }
  }
  symmetrize(information, n);
  const factor = new Float64Array(n * n);
  if (!cholesky(information, factor, n) || !factor.every(Number.isFinite)) {
    throw new Error('The observed information is not positive definite.');
  }
  for (let i = 0; i < n; i++) {
    // A ridge can leave a tiny positive pivot within differencing error.
    if (factor[i * n + i] <= differenceStep * Math.sqrt(information[i * n + i])) throw new Error('The observed information is singular.');
  }
  return fromPrecision(free, factor, inverse);
}

function fromPrecision(free: number[], factor: Float64Array, inverse: boolean): Curvature {
  const n = free.length;
  let logDet = 0;
  for (let i = 0; i < n; i++) logDet += 2 * Math.log(factor[i * n + i]);
  if (!inverse || !n) return { free, factor, logDet, covariance: new Float64Array(0) };
  const shape = [n, n];
  const identity = new Float64Array(n * n);
  for (let i = 0; i < n; i++) identity[i * n + i] = 1;
  const { data: covariance } = choleskySolve({ shape, data: factor }, { shape, data: identity });
  if (!covariance.every(Number.isFinite)) throw new Error('The fitted covariance is not finite.');
  return { free, factor, logDet, covariance };
}

module.exports = { maximize, curvature, precondition, fromPrecision, solve };
