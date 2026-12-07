'use strict';

// Stein variational gradient descent in free coordinates: Liu and Wang,
// arXiv:1608.04471. Each iteration moves every particle along
//   phi(x_i) = (1/n) sum_j [k(x_j,x_i) grad log p(x_j) + grad_{x_j} k(x_j,x_i)].
// The optional noise term (Gallego and Insua, arXiv:1812.00071; Leviyev et
// al., arXiv:2204.09039) adds Gaussian noise with covariance (2 tau/n) K per
// coordinate, which makes the update a discretized Langevin diffusion with
// preconditioner K/n. Neither form is exact: plain SVGD collapses the variance
// as the dimension grows, and the noise form keeps a step-size and
// finite-particle error.
//
// The cloud starts from several Pathfinder fits and runs in coordinates
// whitened by them (`svgdStart`). That start and whitening rule is ours.

const { REGISTRY } = require('./sampler-registry.ts');
const { GradientInitializationError } = require('./gradient-mcmc.ts');
const { cholesky } = require('./smc-sample.ts');

type GradientTarget = (q: Float64Array) => { value: number; grad: ArrayLike<number> };
type SvgdOptions = {
  iterations?: number; noise?: boolean; stepSize?: number;
  progressInterval?: number; isCancelled?: () => boolean;
  onProgress?: (p: { phase: string; iteration: number; total: number }) => void | Promise<void>;
};

/** AdaGrad with momentum, as in the authors' reference code. */
const ADAGRAD_DECAY = 0.9, ADAGRAD_FUDGE = 1e-6;
/**
 * The authors' AdaGrad step, and the noise step tau0. The noise form has no
 * reference constants. SVGD runs in coordinates whitened by a fixed affine
 * map, where the target is near N(0, I), so tau0 is dimensionless; this rule
 * is ours. A fixed map keeps the diffusion's preconditioner constant in time,
 * so the product target stays invariant.
 */
const DEFAULT_ADAGRAD_STEP = 1e-3, DEFAULT_NOISE_STEP = 0.5;
/** The mean particle move is averaged over this final fraction of iterations. */
const MOVE_WINDOW = 0.1;
/** Above this dimension the whitening uses the diagonal of the path covariances only. */
const DENSE_WHITENING_LIMIT = 200;

function formatPoint(x: ArrayLike<number>): string {
  return '[' + Array.from(x, v => v.toPrecision(6)).join(', ') + ']';
}

/** Squared Euclidean distances, row-major n by n. */
function squaredDistances(x: Float64Array[]): Float64Array {
  const n = x.length, out = new Float64Array(n * n);
  for (let i = 0; i < n; i++) {
    for (let j = 0; j < i; j++) {
      let s = 0;
      for (let k = 0; k < x[i].length; k++) s += (x[i][k] - x[j][k]) ** 2;
      out[i * n + j] = out[j * n + i] = s;
    }
  }
  return out;
}

/** Partition the distances so the requested rank has its sorted value. */
function selectRank(distances: Float64Array, rank: number): number {
  let left = 0, right = distances.length - 1;
  while (left < right) {
    const pivot = distances[left + Math.floor((right - left) / 2)];
    let less = left, greater = right;
    for (let i = left; i <= greater;) {
      const distance = distances[i];
      if (distance < pivot) {
        distances[i++] = distances[less];
        distances[less++] = distance;
      } else if (distance > pivot) {
        distances[i] = distances[greater];
        distances[greater--] = distance;
      } else {
        i++;
      }
    }
    if (rank < less) right = less - 1;
    else if (rank > greater) left = greater + 1;
    else break;
  }
  return distances[rank];
}

/**
 * Median heuristic as the authors' code has it: h = median of all n^2
 * squared distances, zero diagonal included, over log(n+1). The paper
 * prints the median distance and log n.
 */
function bandwidth(sq: Float64Array, n: number, work = new Float64Array(sq.length)): number {
  work.set(sq);
  const middle = Math.floor(work.length / 2);
  let median = selectRank(work, middle);
  if (work.length % 2 === 0) {
    // Selection leaves the lower half unsorted. Its maximum is the adjacent rank.
    let lower = work[0];
    for (let i = 1; i < middle; i++) if (work[i] > lower) lower = work[i];
    median = 0.5 * (lower + median);
  }
  const h = median / Math.log(n + 1);
  // Coincident particles leave no scale. Fall back to the mean squared distance, then to one.
  if (h > 0 && Number.isFinite(h)) return h;
  const mean = sq.reduce((s, v) => s + v, 0) / (n * (n - 1));
  return mean > 0 && Number.isFinite(mean) ? mean / Math.log(n + 1) : 1;
}

/**
 * Kernel Stein discrepancy, V-statistic, with k(x,y) = exp(-|x-y|^2/h).
 * It needs only the scores, so the unknown normalizing constant cancels.
 */
function kernelSteinDiscrepancy(x: Float64Array[], grad: Float64Array[], h: number): number {
  const n = x.length, d = x[0].length;
  let total = 0;
  for (let i = 0; i < n; i++) {
    for (let j = 0; j < n; j++) {
      let r2 = 0, ss = 0, si = 0, sj = 0;
      for (let k = 0; k < d; k++) {
        const diff = x[i][k] - x[j][k];
        r2 += diff * diff;
        ss += grad[i][k] * grad[j][k];
        si += grad[i][k] * diff;
        sj += grad[j][k] * diff;
      }
      total += Math.exp(-r2 / h) * (ss + 2 * (si - sj) / h + 2 * d / h - 4 * r2 / (h * h));
    }
  }
  return Math.sqrt(Math.max(0, total)) / n;
}

/**
 * The affine map x = m + L z, with L L' the pooled covariance (dense) or its
 * diagonal. In z the target is near N(0, I), so the steps and the isotropic
 * kernel are dimensionless there. Scores map as grad_z = L' grad_x.
 */
function whitening(center: Float64Array, covariance: Float64Array, dense: boolean) {
  const d = center.length;
  let factor: Float64Array | null = null;
  if (dense) {
    factor = new Float64Array(d * d);
    if (!cholesky(covariance, factor, d)) factor = null;
  }
  const sd = Float64Array.from({ length: d }, (_, i) => Math.sqrt(dense ? covariance[i * d + i] : covariance[i]));
  if (!sd.every(v => v > 0 && Number.isFinite(v))) throw new Error('Pathfinder gave a non-positive or non-finite variance for the SVGD whitening.');
  const toX = (z: ArrayLike<number>) => {
    const x = Float64Array.from(center);
    for (let i = 0; i < d; i++) {
      if (!factor) { x[i] += sd[i] * z[i]; continue; }
      for (let j = 0; j <= i; j++) x[i] += factor[i * d + j] * z[j];
    }
    return x;
  };
  const toZ = (x: ArrayLike<number>) => {
    const z = new Float64Array(d);
    for (let i = 0; i < d; i++) {
      let r = x[i] - center[i];
      if (!factor) { z[i] = r / sd[i]; continue; }
      for (let j = 0; j < i; j++) r -= factor[i * d + j] * z[j];
      z[i] = r / factor[i * d + i];
    }
    return z;
  };
  const wrap = (valueGrad: GradientTarget): GradientTarget => (z: Float64Array) => {
    const { value, grad } = valueGrad(toX(z));
    const out = new Float64Array(d);
    for (let j = 0; j < d; j++) {
      if (!factor) { out[j] = sd[j] * grad[j]; continue; }
      for (let i = j; i < d; i++) out[j] += factor[i * d + j] * grad[i];
    }
    return { value, grad: out };
  };
  return { dense: !!factor, toX, toZ, wrap };
}

/**
 * Start n particles from several Pathfinder paths, each from its own
 * automatic start in (-2, 2)^d, with an equal share of the particles. Equal
 * shares keep every mode a path finds; resampling across paths by ELBO would
 * collapse the cloud onto the best path. Paths pick modes at random: with 8
 * paths, two equal modes are both missed by chance with probability 2^-7.
 * The pooled within-path covariance (the mean of the path covariances, so
 * the gap between modes does not inflate it) defines the whitening.
 */
function svgdStart(valueGrad: GradientTarget, score: (q: Float64Array) => number, n: number,
  dimension: number, rng: () => number, paths = 8) {
  const { samplePathfinder } = require('./pathfinder.ts');
  const count = Math.max(1, Math.min(paths, n));
  const dense = dimension <= DENSE_WHITENING_LIMIT;
  const initial: Float64Array[] = [];
  const pooled = new Float64Array(dense ? dimension * dimension : dimension);
  const center = new Float64Array(dimension);
  const finite = (x: Float64Array) => {
    const r = valueGrad(x);
    return Number.isFinite(r.value) && Array.from(r.grad).every(Number.isFinite);
  };
  for (let p = 0; p < count; p++) {
    const share = Math.floor(n / count) + (p < n % count ? 1 : 0);
    let fit: any = null, failure: unknown = null;
    for (let attempt = 0; attempt < 100 && !fit; attempt++) {
      const q = Float64Array.from({ length: dimension }, () => 4 * rng() - 2);
      if (!finite(q)) continue;
      try {
        fit = samplePathfinder(valueGrad, q, rng, { draws: 4 * share, covariance: dense ? 'dense' : 'diagonal' }, score);
      } catch (error) {
        failure = error;
        if (!(error instanceof GradientInitializationError) && attempt >= 9) throw error;
      }
    }
    if (!fit) throw failure ?? new GradientInitializationError('SVGD found no start point with a finite log density and gradient in (-2, 2) per free coordinate.');
    const kept = fit.draws.filter(finite).slice(0, share);
    if (kept.length < share) throw new Error(`Pathfinder path ${p + 1} gave fewer than ${share} draws with a finite log density and gradient.`);
    initial.push(...kept);
    const covariance = dense ? fit.diagnostics.covariance : fit.diagnostics.variance;
    for (let i = 0; i < pooled.length; i++) pooled[i] += covariance[i] / count;
    for (let i = 0; i < dimension; i++) center[i] += fit.diagnostics.mean[i] / count;
  }
  return { initial, whitening: whitening(center, pooled, dense) };
}

/** Run SVGD from the given particles. The particle count and dimension come from them. */
async function sampleSvgd(valueGrad: GradientTarget, initial: Float64Array[], rng: () => number, options: SvgdOptions = {}) {
  const n = initial.length, dimension = initial[0]?.length ?? 0;
  const iterations = options.iterations ?? 1000, interval = options.progressInterval ?? 25;
  const noise = options.noise ?? true;
  const step = options.stepSize ?? (noise ? DEFAULT_NOISE_STEP : DEFAULT_ADAGRAD_STEP);
  if (n < 2) throw new Error('SVGD needs at least two particles: its kernel bandwidth uses the spread between them.');
  if (!dimension) throw new Error('SVGD requires at least one free coordinate');
  for (const [name, value, minimum] of [['iterations', iterations, 0], ['progressInterval', interval, 1]] as const) {
    if (!Number.isSafeInteger(value) || value < minimum) throw new Error(`${name} must be an integer >= ${minimum}`);
  }
  if (!(step > 0 && Number.isFinite(step))) throw new Error('stepSize must be finite and positive');
  const normal = REGISTRY.Normal.randFn.factory(0, 1, { prng: rng });
  let evaluations = 0;
  const evaluate = (x: Float64Array) => {
    if (x.some(v => !Number.isFinite(v))) return { value: NaN, grad: new Float64Array(dimension).fill(NaN) };
    evaluations++;
    const result = valueGrad(x);
    if (typeof result.value !== 'number' || result.grad.length !== dimension) {
      throw new Error('valueGrad must return a numeric value and one gradient per coordinate');
    }
    return { value: result.value, grad: Float64Array.from(result.grad) };
  };
  const x = initial.map(p => Float64Array.from(p));
  const grad = x.map(p => {
    const r = evaluate(p);
    if (!Number.isFinite(r.value) || !r.grad.every(Number.isFinite)) {
      throw new Error(`Initial particle ${formatPoint(p)} has a non-finite log density or gradient`);
    }
    return r.grad;
  });
  const history = Array.from({ length: n }, () => new Float64Array(dimension));
  const kernel = new Float64Array(n * n), factor = new Float64Array(n * n);
  const moves: number[] = [];
  let nonFiniteMoves = 0, cancelled = false;

  for (let iteration = 0; iteration < iterations; iteration++) {
    if (options.isCancelled?.()) { cancelled = true; break; }
    const sq = squaredDistances(x);
    const h = bandwidth(sq, n, kernel);
    for (let i = 0; i < n * n; i++) kernel[i] = Math.exp(-sq[i] / h);
    const phi = x.map((xi, i) => {
      const out = new Float64Array(dimension);
      for (let j = 0; j < n; j++) {
        const k = kernel[i * n + j];
        for (let c = 0; c < dimension; c++) out[c] += k * (grad[j][c] + 2 * (xi[c] - x[j][c]) / h);
      }
      for (let c = 0; c < dimension; c++) out[c] /= n;
      return out;
    });
    const next = x.map(xi => xi.slice());
    if (noise) {
      // Coincident particles make K singular; a jitter keeps the factor real.
      let jitter = 0;
      for (;;) {
        for (let i = 0; i < n * n; i++) factor[i] = kernel[i];
        for (let i = 0; i < n; i++) factor[i * n + i] += jitter;
        if (cholesky(factor.slice(), factor, n)) break;
        jitter = jitter ? 10 * jitter : 1e-10;
      }
      const spread = Math.sqrt(2 * step / n);
      for (let c = 0; c < dimension; c++) {
        const z = Float64Array.from({ length: n }, normal);
        for (let i = 0; i < n; i++) {
          let e = 0;
          for (let j = 0; j <= i; j++) e += factor[i * n + j] * z[j];
          next[i][c] += step * phi[i][c] + spread * e;
        }
      }
    } else {
      for (let i = 0; i < n; i++) {
        for (let c = 0; c < dimension; c++) {
          const g2 = phi[i][c] * phi[i][c];
          history[i][c] = iteration === 0 ? g2 : ADAGRAD_DECAY * history[i][c] + (1 - ADAGRAD_DECAY) * g2;
          next[i][c] += step * phi[i][c] / (ADAGRAD_FUDGE + Math.sqrt(history[i][c]));
        }
      }
    }
    let move = 0, failed = 0;
    for (let i = 0; i < n; i++) {
      const r = evaluate(next[i]);
      if (!Number.isFinite(r.value) || !r.grad.every(Number.isFinite)) {
        // No rejection step exists: the particle stays and the event is counted.
        if (++failed === n) {
          throw new Error(`SVGD moved every particle to a point with a non-finite log density or gradient at iteration ${iteration + 1}, for example ${formatPoint(next[i])}, step size ${step}. Lower the step size or check the model.`);
        }
        continue;
      }
      let d2 = 0;
      for (let c = 0; c < dimension; c++) d2 += (next[i][c] - x[i][c]) ** 2;
      move += Math.sqrt(d2) / n;
      x[i] = next[i];
      grad[i] = r.grad;
    }
    nonFiniteMoves += failed;
    moves.push(move);
    if (options.onProgress && ((iteration + 1) % interval === 0 || iteration + 1 === iterations)) {
      await options.onProgress({ phase: 'sampling', iteration: iteration + 1, total: iterations });
    }
  }
  const recent = moves.slice(-Math.max(1, Math.ceil(MOVE_WINDOW * moves.length)));
  const h = bandwidth(squaredDistances(x), n, kernel);
  return { draws: x, cancelled, diagnostics: {
    particles: n, iterations: moves.length, noise, stepSize: step, bandwidth: h, nonFiniteMoves,
    kernelSteinDiscrepancy: kernelSteinDiscrepancy(x, grad, h),
    meanMove: recent.length ? recent.reduce((s, v) => s + v, 0) / recent.length : NaN,
    gradientEvaluations: evaluations,
  } };
}

module.exports = { sampleSvgd, svgdStart, bandwidth, kernelSteinDiscrepancy, squaredDistances };
