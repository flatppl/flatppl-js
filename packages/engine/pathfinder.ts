'use strict';

// Single-path Pathfinder in free coordinates, Zhang et al. (2022), Algorithms
// 1, 3 and 4: https://jmlr.org/papers/v23/21-0889.html . Each accepted L-BFGS
// step supplies a local Gaussian. Fresh draws from the highest estimated ELBO
// approximation are independent conditional on the fitted path.
const { importanceResample } = require('./variational-importance.ts');
const { gaussianNoise } = require('./mcmc-driver.ts');
const { GradientInitializationError } = require('./gradient-mcmc.ts');

import type { Pair, Point, ValueGrad } from './gradient-types';
const { dot, addScaled, searchDirection, lineSearch, appendPair, updateHistory } = require('./lbfgs.ts');
type Factor = { u: Float64Array; v: Float64Array; det: number };
type Gaussian = { mean: Float64Array; scale: Float64Array; factors: Factor[]; logDetFactor: number };
type Options = { draws: number; importance?: boolean; maxIterations?: number; historySize?: number; elboDraws?: number; covariance?: 'dense' | 'diagonal' };

/** Gilbert and Lemaréchal (1989), eq. 4.9, used for Pathfinder's Gaussian
 * recovery independently of the scalar scaling used for optimization. */
function recoverDiagonal(alpha: Float64Array, { s, y, sy }: Pair): Float64Array {
  let a = 0, c = 0;
  for (let i = 0; i < alpha.length; i++) {
    a += y[i] * y[i] * alpha[i];
    c += s[i] * s[i] / alpha[i];
  }
  return alpha.map((ai, i) => sy / (a * (1 - (s[i] * s[i] / ai) / c) / ai + y[i] * y[i]));
}

/** Multiply by the Gaussian covariance square root D^(1/2) R1 ... Rm in place. */
function applyFactor(x: Float64Array, scale: Float64Array, factors: Factor[]): void {
  for (let j = factors.length - 1; j >= 0; j--) {
    const { u, v } = factors[j];
    addScaled(x, u, dot(v, x));
  }
  for (let i = 0; i < x.length; i++) x[i] *= scale[i];
}

/** Factor the inverse BFGS covariance without a dimension-by-dimension matrix.
 * If H = C C', put u = C^-1 s / sqrt(s'y), t = C' y / sqrt(s'y). Then t'u = 1.
 * R = I - u t' + u u'/||u|| gives the BFGS update H_new = C R R' C'.
 * Each R = I + u v' has determinant ||u|| and costs two vectors to store. */
function extendFactor(scale: Float64Array, factors: Factor[], history: Pair[]) {
  for (const { s, y, sy } of history) {
    const rootSy = Math.sqrt(sy);
    const u = s.map((x, i) => x / scale[i] / rootSy);
    const t = y.map((x, i) => x * scale[i] / rootSy);
    for (const prev of factors) {
      addScaled(u, prev.u, -dot(prev.v, u) / prev.det); // R^-1 u
      addScaled(t, prev.v, dot(prev.u, t));             // R' t
    }
    const det = Math.sqrt(dot(u, u));
    const v = u.map((x, i) => x / det - t[i]);
    factors.push({ u, v, det });
  }
}

function covarianceProduct(x: Float64Array, scale: Float64Array, factors: Factor[]) {
  const y = x.map((g, i) => g * scale[i]);
  for (const { u, v } of factors) addScaled(y, v, dot(u, y));
  applyFactor(y, scale, factors);
  return y;
}

function localGaussian(point: Point, alpha: Float64Array, history: Pair[]): Gaussian {
  const scale = alpha.map(Math.sqrt);
  const factors: Factor[] = [];
  extendFactor(scale, factors, history);
  let logDetFactor = 0;
  for (const sd of scale) logDetFactor += Math.log(sd);
  for (const { det } of factors) logDetFactor += Math.log(det);
  // The local quadratic's mean is theta + H grad(log p), including off-mode steps.
  const mean = covarianceProduct(point.grad, scale, factors);
  addScaled(mean, point.position, 1);
  return { mean, scale, factors, logDetFactor };
}

/** The whitened norm supplies the draw's exact Gaussian log density (eq. 6). */
function drawGaussian(fit: Gaussian, rng: () => number) {
  const position = new Float64Array(fit.mean.length);
  let normSq = 0;
  for (let i = 0; i < position.length; i++) {
    position[i] = gaussianNoise(rng);
    normSq += position[i] * position[i];
  }
  applyFactor(position, fit.scale, fit.factors);
  addScaled(position, fit.mean, 1);
  const logDensity = -fit.logDetFactor - 0.5 * (position.length * Math.log(2 * Math.PI) + normSq);
  return { position, logDensity };
}

/** Fit a single path from a finite interior start. An optional log density
 * evaluates Gaussian probes while the optimizer uses the value and gradient. */
function fitPathfinder(valueGrad: ValueGrad, initialPosition: ArrayLike<number>, rng: () => number,
                          options: Options, score: (q: Float64Array) => number = q => valueGrad(q).value) {
  const { draws, maxIterations = 1000, historySize = 6, elboDraws = 25 } = options;
  for (const [name, count] of Object.entries({ draws, maxIterations, historySize, elboDraws })) {
    if (!Number.isSafeInteger(count) || count < 1) throw new Error(`Pathfinder ${name} must be a positive integer`);
  }
  const position = Float64Array.from(initialPosition);
  const { value: initialValue, grad: initialGrad } = valueGrad(position);
  let point: Point = { position, value: initialValue, grad: Float64Array.from(initialGrad) };
  if (point.grad.length !== position.length) throw new Error('Pathfinder gradient dimension mismatch');
  if (!Number.isFinite(point.value) || !point.grad.every(Number.isFinite) || !position.every(Number.isFinite)) {
    throw new Error('Pathfinder needs a finite initial position, log density and gradient');
  }
  const searchHistory: Pair[] = [], fitHistory: Pair[] = [];
  let searchScale = 1;
  let alpha: Float64Array = new Float64Array(position.length).fill(1);
  let iterations = 0, selectedIteration = 0, bestElbo = -Infinity, bestAnchor = 0;
  let best: Gaussian | undefined;
  while (iterations < maxIterations) {
    const direction = searchDirection(point.grad, searchHistory, searchScale);
    // Without a curvature estimate, a raw gradient can jump across the whole
    // target before line search brackets a step. Bound the initial trial's norm
    // by one; never enlarge a small direction near a stationary point.
    if (!searchHistory.length) {
      let norm = 0;
      for (const x of direction) norm = Math.hypot(norm, x);
      if (norm > 1) for (let i = 0; i < direction.length; i++) direction[i] /= norm;
    }
    const next = lineSearch(valueGrad, point, direction);
    if (!next) break;
    iterations++;
    const { pair, yy } = updateHistory(point, next, searchHistory, historySize);
    const { sy } = pair;
    if (sy > Number.EPSILON * yy) searchScale = sy / yy;
    // The Gaussian recovery omits sharper updates than the optimizer (section 2.1).
    if (sy > 1e-12 * yy) {
      alpha = recoverDiagonal(alpha, pair);
      appendPair(fitHistory, pair, historySize);
    }
    const fit = localGaussian(next, alpha, fitHistory);
    let elbo = 0, anchor = 0;
    for (let k = 0; k < elboDraws; k++) {
      const { position: draw, logDensity } = drawGaussian(fit, rng);
      const value = score(draw);
      if (k === 0) anchor = value;
      elbo += (value - anchor - logDensity) / elboDraws;
    }
    // Local probe anchors preserve small ELBO differences after an explosive
    // starting score, including Gaussian extrapolation far from the optimizer point.
    if (Number.isFinite(elbo) && (anchor - bestAnchor) + (elbo - bestElbo) > 0) {
      best = fit;
      bestElbo = elbo;
      bestAnchor = anchor;
      selectedIteration = iterations;
    }
    const improvement = next.value - point.value;
    point = next;
    // Neither a remote starting score nor a steep outgoing slope should relax
    // convergence. Accepted log-density gains also ignore additive constants.
    if (improvement <= 1e-13) break;
  }
  if (!iterations) throw new GradientInitializationError('Pathfinder could not take an L-BFGS step. Try a different nonstationary initial position.');
  if (!best) throw new Error('Pathfinder found no Gaussian with a finite estimated ELBO');
  return { best, iterations, selectedIteration, elbo: bestElbo + bestAnchor };
}

/** Reuse the fitted square root for a Gaussian with updated curvature and zero mean. */
function quasiNewtonMetric(base: Gaussian, history: Pair[]) {
  const { scale } = base;
  const factors = base.factors.slice();
  extendFactor(scale, factors, history);
  return {
    draw(random: () => number) {
      const x = Float64Array.from({ length: scale.length }, () => gaussianNoise(random));
      applyFactor(x, scale, factors);
      return x;
    },
    solve: (x: Float64Array) => covarianceProduct(x, scale, factors),
    squaredNorm(x: Float64Array) {
      const z = x.map((a, i) => a / scale[i]);
      for (const { u, v, det } of factors) addScaled(z, u, -dot(v, z) / det);
      return dot(z, z);
    },
  };
}

function samplePathfinder(valueGrad: ValueGrad, initialPosition: ArrayLike<number>, rng: () => number,
                          options: Options, score?: (q: Float64Array) => number) {
  const { best, iterations, selectedIteration, elbo } = fitPathfinder(valueGrad, initialPosition, rng, options, score);
  const { draws } = options;
  const logQ = options.importance ? new Float64Array(draws) : null;
  let samples = Array.from({ length: draws }, (_, i) => {
    const { position, logDensity } = drawGaussian(best, rng);
    if (logQ) logQ[i] = logDensity;
    return position;
  });
  const diagnostics: any = { iterations, selectedIteration, elbo, mean: Array.from(best.mean) };
  if (logQ) {
    const corrected = importanceResample(samples, logQ, score ?? ((q: Float64Array) => valueGrad(q).value), rng);
    samples = corrected.draws;
    Object.assign(diagnostics, corrected.diagnostics);
  }
  if (options.covariance) {
    // Covariance = S S' with S the factor; its columns S e_k give it exactly.
    const d = best.mean.length, columns: Float64Array[] = [];
    const variance = new Float64Array(d);
    for (let k = 0; k < d; k++) {
      const column = new Float64Array(d);
      column[k] = 1;
      applyFactor(column, best.scale, best.factors);
      for (let i = 0; i < d; i++) variance[i] += column[i] * column[i];
      if (options.covariance === 'dense') columns.push(column);
    }
    diagnostics.variance = variance;
    if (options.covariance === 'diagonal') return { draws: samples, diagnostics };
    const covariance = new Float64Array(d * d);
    for (let i = 0; i < d; i++) {
      for (let j = 0; j <= i; j++) {
        let sum = 0;
        for (let k = 0; k < d; k++) sum += columns[k][i] * columns[k][j];
        covariance[i * d + j] = covariance[j * d + i] = sum;
      }
    }
    diagnostics.covariance = covariance;
  }
  return { draws: samples, diagnostics };
}

module.exports = { samplePathfinder, fitPathfinder, quasiNewtonMetric };
