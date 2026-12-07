'use strict';

// Single-path Pathfinder in free coordinates, Zhang et al. (2022), Algorithms
// 1, 3 and 4: https://jmlr.org/papers/v23/21-0889.html . Each accepted L-BFGS
// step supplies a local Gaussian. Fresh draws from the highest estimated ELBO
// approximation are independent conditional on the fitted path.
const { gaussianNoise } = require('./mcmc-driver.ts');
const { GradientInitializationError } = require('./gradient-mcmc.ts');

type ValueGrad = (position: Float64Array) => { value: number; grad: ArrayLike<number> };
type Point = { position: Float64Array; value: number; grad: Float64Array };
type Pair = { s: Float64Array; y: Float64Array; sy: number };
type Factor = { u: Float64Array; v: Float64Array; det: number };
type Gaussian = { mean: Float64Array; scale: Float64Array; factors: Factor[]; logDetFactor: number };
type Options = { draws: number; maxIterations?: number; historySize?: number; elboDraws?: number; covariance?: 'dense' | 'diagonal' };

function dot(x: ArrayLike<number>, y: ArrayLike<number>): number {
  let sum = 0;
  for (let i = 0; i < x.length; i++) sum += x[i] * y[i];
  return sum;
}

function addScaled(x: Float64Array, y: Float64Array, a: number): void {
  for (let i = 0; i < x.length; i++) x[i] += a * y[i];
}

/** Standard two-loop L-BFGS inverse Hessian product with a scaled identity. */
function searchDirection(grad: Float64Array, history: Pair[], scale: number): Float64Array {
  const direction = grad.slice();
  const weights = new Float64Array(history.length);
  for (let j = history.length - 1; j >= 0; j--) {
    const { s, y, sy } = history[j];
    weights[j] = dot(s, direction) / sy;
    addScaled(direction, y, -weights[j]);
  }
  for (let i = 0; i < direction.length; i++) direction[i] *= scale;
  for (let j = 0; j < history.length; j++) {
    const { s, y, sy } = history[j];
    addScaled(direction, s, weights[j] - dot(y, direction) / sy);
  }
  return direction;
}

/** Bracket a step satisfying sufficient ascent and the Wolfe curvature condition. */
function lineSearch(valueGrad: ValueGrad, point: Point, direction: Float64Array): Point | null {
  const slope = dot(point.grad, direction);
  if (!(slope > 0) || !Number.isFinite(slope)) return null;
  let lo = 0, hi = Infinity, step = 1;
  for (let i = 0; i < 64; i++) {
    const position = point.position.map((x, j) => x + step * direction[j]);
    const { value, grad } = valueGrad(position);
    if (grad.length !== position.length) throw new Error('Pathfinder gradient dimension mismatch');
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
function localGaussian(point: Point, alpha: Float64Array, history: Pair[]): Gaussian {
  const scale = alpha.map(Math.sqrt);
  const factors: Factor[] = [];
  let logDetFactor = 0;
  for (const sd of scale) logDetFactor += Math.log(sd);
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
    logDetFactor += Math.log(det);
  }
  // The local quadratic's mean is theta + H grad(log p), including off-mode steps.
  const mean = point.grad.map((g, i) => g * scale[i]);
  for (const { u, v } of factors) addScaled(mean, v, dot(u, mean));
  applyFactor(mean, scale, factors);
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

function appendPair(history: Pair[], pair: Pair, size: number): void {
  if (history.length === size) history.shift();
  history.push(pair);
}

/** Fit a single path from a finite interior start. An optional log density
 * evaluates Gaussian probes while the optimizer uses the value and gradient. */
function samplePathfinder(valueGrad: ValueGrad, initialPosition: ArrayLike<number>, rng: () => number,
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
    const s = next.position.map((x, i) => x - point.position[i]);
    const y = point.grad.map((g, i) => g - next.grad[i]); // gradient of negative log p
    const sy = dot(s, y), yy = dot(y, y);
    const pair = { s, y, sy };
    if (sy > Number.EPSILON * yy) {
      appendPair(searchHistory, pair, historySize);
      searchScale = sy / yy;
    }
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
  const samples = Array.from({ length: draws }, () => drawGaussian(best, rng).position);
  const diagnostics: any = { iterations, selectedIteration, elbo: bestElbo + bestAnchor, mean: Array.from(best.mean) };
  if (options.covariance) {
    // Covariance = S S' with S the factor; its columns S e_k give it exactly.
    const d = position.length, columns: Float64Array[] = [];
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

module.exports = { samplePathfinder };
