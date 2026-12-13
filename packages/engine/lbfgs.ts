'use strict';

import type { Pair, Point, ValueGrad } from './gradient-types';

function dot(x: ArrayLike<number>, y: ArrayLike<number>): number {
  let sum = 0;
  for (let i = 0; i < x.length; i++) sum += x[i] * y[i];
  return sum;
}

function addScaled(x: Float64Array, y: Float64Array, a: number): void {
  for (let i = 0; i < x.length; i++) x[i] += a * y[i];
}

/** Standard two-loop L-BFGS inverse Hessian product with a scalar or operator initial inverse Hessian. */
function searchDirection(grad: Float64Array, history: Pair[], scale: number | ((v: Float64Array) => Float64Array)): Float64Array {
  let direction: Float64Array = grad.slice();
  const weights = new Float64Array(history.length);
  for (let j = history.length - 1; j >= 0; j--) {
    const { s, y, sy } = history[j];
    weights[j] = dot(s, direction) / sy;
    addScaled(direction, y, -weights[j]);
  }
  if (typeof scale === 'number') {
    for (let i = 0; i < direction.length; i++) direction[i] *= scale;
  } else direction = scale(direction);
  for (let j = 0; j < history.length; j++) {
    const { s, y, sy } = history[j];
    addScaled(direction, s, weights[j] - dot(y, direction) / sy);
  }
  return direction;
}

/** Bracket a step satisfying sufficient ascent and the Wolfe curvature condition. */
function* bracket(point: Point, direction: Float64Array): Generator<Float64Array, Point | null, ReturnType<ValueGrad>> {
  const slope = dot(point.grad, direction);
  if (!(slope > 0) || !Number.isFinite(slope)) return null;
  let lo = 0, hi = Infinity, step = 1;
  for (let i = 0; i < 64; i++) {
    const position = point.position.map((x, j) => x + step * direction[j]);
    const { value, grad } = yield position;
    if (grad.length !== position.length) throw new Error('L-BFGS gradient dimension mismatch');
    const newSlope = dot(direction, grad);
    if (!Number.isFinite(value) || !Number.isFinite(newSlope)) {
      hi = step;
    } else if (value === point.value && newSlope > 0.9 * slope) {
      // A sub-ulp score gain with an ascending derivative needs a larger trial,
      // not repeated halving. Acceptance below still requires Armijo and Wolfe.
      lo = step;
    } else if (value - point.value < 1e-4 * step * slope) {
      hi = step;
    } else if (newSlope > 0.9 * slope) {
      lo = step;
    } else {
      // The target may return a gradient backed by reusable evaluation storage.
      return { position, value, grad: Float64Array.from(grad) };
    }
    step = hi === Infinity ? 2 * lo : (lo + hi) / 2;
  }
  return null;
}

/** Share the same sequence of trials between direct and batched objectives. */
function lineSearch(valueGrad: ValueGrad, point: Point, direction: Float64Array): Point | null {
  const search = bracket(point, direction);
  let trial = search.next();
  while (!trial.done) trial = search.next(valueGrad(trial.value));
  return trial.value;
}

async function lineSearchAsync(valueGrad: (x: Float64Array) => Promise<ReturnType<ValueGrad>>, point: Point, direction: Float64Array) {
  const search = bracket(point, direction);
  let trial = search.next();
  while (!trial.done) trial = search.next(await valueGrad(trial.value));
  return trial.value;
}

function appendPair(history: Pair[], pair: Pair, size: number): void {
  if (history.length === size) history.shift();
  history.push(pair);
}

function updateHistory(point: Point, next: Point, searchHistory: Pair[], historySize: number) {
  const s = next.position.map((x, i) => x - point.position[i]);
  const y = point.grad.map((g, i) => g - next.grad[i]); // gradient of negative log p
  const sy = dot(s, y), yy = dot(y, y);
  const pair = { s, y, sy };
  if (sy > Number.EPSILON * yy) {
    appendPair(searchHistory, pair, historySize);
  }
  return { pair, yy };
}

/** One L-BFGS search history per path. Pathfinder uses the curvature pairs
 * as well as the positions. BaLLS only needs a starting point for warmup. */
function lbfgsStep(valueGrad: ValueGrad, historySize = 6) {
  const history: Pair[] = [];
  let scale = 1;
  return (point: Point) => {
    const direction = searchDirection(point.grad, history, scale);
    // Bound the first trial's norm until we have a curvature estimate.
    if (!history.length) {
      let norm = 0;
      for (const x of direction) norm = Math.hypot(norm, x);
      if (norm > 1) for (let i = 0; i < direction.length; i++) direction[i] /= norm;
    }
    const next = lineSearch(valueGrad, point, direction);
    if (!next) return null;
    const { pair, yy } = updateHistory(point, next, history, historySize);
    if (pair.sy > Number.EPSILON * yy) scale = pair.sy / yy;
    return { next, pair, yy };
  };
}

/** One inverse BFGS update in whitened coordinates. For the scaled
 * displacement u and gradient difference t with tᵀu = 1, the updated
 * covariance is R Rᵀ, R = I + u vᵀ. Its determinant det(R) is ‖u‖. */
function inverseBfgsFactor(u: Float64Array, t: Float64Array) {
  const det = Math.sqrt(dot(u, u));
  const v = u.map((x, i) => x / det - t[i]);
  return { u, v, det };
}

module.exports = { dot, addScaled, searchDirection, lineSearch, lineSearchAsync, updateHistory, appendPair, lbfgsStep, inverseBfgsFactor };
