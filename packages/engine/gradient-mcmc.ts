'use strict';

// Continuous free-coordinate kernels. Charts and logical-chain seed splitting
// belong to the caller. Every transition uses a caller-owned uniform RNG.
// Multinomial trees and their three termination checks follow Stan base_nuts:
// https://github.com/stan-dev/stan/blob/develop/src/stan/mcmc/hmc/nuts/base_nuts.hpp

const { REGISTRY } = require('./sampler-registry.ts');
const { _choleskyValue } = require('./sampler-linalg.ts');
const { whitening, matrixData } = require('./sampler-whitening.ts');

/** A gradient method could not take its first step from a finite starting point. */
class GradientInitializationError extends Error {}

type GradientTarget = (q: Float64Array) => { value: number; grad: ArrayLike<number> };
type GradientDiagnostic = {
  acceptance: number; accepted: boolean; stepSize: number; energy: number;
  treeDepth: number; leapfrogCount: number; divergent: boolean; depthLimitHit: boolean;
};
type GradientProgress = {
  phase: 'warmup' | 'sampling'; iteration: number; total: number;
  retained: number; stepSize: number; acceptance: number; divergent: boolean;
};
type GradientOptions = {
  draws?: number; warmup?: number; stepSize?: number; targetAcceptance?: number;
  maxTreeDepth?: number; metric?: 'diagonal' | 'dense' | 'fixed' | 'gradient' | 'unit' | 'fisher';
  inverseMetric?: ArrayLike<number> | number[][];
  integrator?: 'leapfrog' | 'minimal-norm' | 'yoshida' | 'omelyan';
  fisherFactor?: ArrayLike<number>;
  maxEnergyError?: number; progressInterval?: number;
  isCancelled?: () => boolean;
  onProgress?: (progress: GradientProgress) => void | Promise<void>;
};
type GradientPoint = { q: Float64Array; grad: Float64Array; value: number; p: Float64Array };
type GradientTree = {
  left: GradientPoint; right: GradientPoint; proposal: GradientPoint;
  rho: Float64Array; logWeight: number; valid: boolean;
};

/** Fixed precision P = Jᵀ diag(1/rate) J + P_prior for independent Poisson
 * observations (§08). J has one row per rate and one column per free
 * coordinate. The prior precision and returned lower factor are row-major
 * square matrices. The sum must be positive definite. */
function poissonFisherFactor(rates: ArrayLike<number>, rateJacobian: ArrayLike<number>,
  priorPrecision: ArrayLike<number>): Float64Array {
  const dimension = Math.sqrt(priorPrecision.length);
  if (!Number.isSafeInteger(dimension) || dimension < 1 || rateJacobian.length !== rates.length * dimension) {
    throw new Error('Poisson Fisher precision requires a square prior precision and a matching rate Jacobian');
  }
  const precision = Float64Array.from(priorPrecision);
  for (let i = 0; i < dimension; i++) {
    for (let j = 0; j <= i; j++) {
      const value = precision[i * dimension + j];
      if (!Number.isFinite(value) || value !== precision[j * dimension + i]) {
        throw new Error('Poisson Fisher prior precision must be finite and symmetric');
      }
    }
  }
  // Scaling each row before its outer product avoids forming 1/rate or J².
  const scaled = new Float64Array(dimension);
  for (let row = 0; row < rates.length; row++) {
    const rate = rates[row];
    if (!(rate > 0 && Number.isFinite(rate))) throw new Error('Poisson Fisher rates must be finite and positive');
    const rootRate = Math.sqrt(rate);
    for (let i = 0; i < dimension; i++) scaled[i] = rateJacobian[row * dimension + i] / rootRate;
    for (let i = 0; i < dimension; i++) {
      for (let j = 0; j <= i; j++) precision[i * dimension + j] += scaled[i] * scaled[j];
    }
  }
  const { data } = _choleskyValue({ shape: [dimension, dimension], data: precision });
  if (!data.every(Number.isFinite)) throw new Error('Poisson Fisher factor must be finite');
  return data;
}

/** Solve Lᵀx = z for a free-coordinate displacement. Reading each row of
 * the fixed lower factor once avoids transposing it for every leapfrog. */
function solveFisherTranspose(factor: Float64Array, z: Float64Array, x: Float64Array = new Float64Array(z.length)): Float64Array {
  x.set(z);
  const n = x.length;
  for (let i = n - 1; i >= 0; i--) {
    const row = i * n;
    x[i] /= factor[row + i];
    for (let j = 0; j < i; j++) x[j] -= factor[row + j] * x[i];
  }
  return x;
}

/** For q = centre + L⁻ᵀz, the score in z is L⁻¹ times the free score. */
function fisherPullback(factor: Float64Array, score: ArrayLike<number>, grad = new Float64Array(score.length)) {
  grad.set(score);
  for (let i = 0; i < grad.length; i++) {
    const row = i * grad.length;
    let value = grad[i];
    for (let j = 0; j < i; j++) value -= factor[row + j] * grad[j];
    grad[i] = value / factor[row + i];
  }
  return grad;
}

/** Alternating momentum kicks and position drifts. Both Euclidean and
 * isokinetic dynamics use these symmetric splittings.
 * https://blackjax-devs.github.io/blackjax/autoapi/blackjax/mcmc/integrators/ */
function integratorWeights(name: string): number[] {
  switch (name) {
    case 'leapfrog': return [0.5, 1, 0.5];
    case 'minimal-norm': {
      const b = 0.1931833275037836;
      return [b, 0.5, 1 - 2 * b, 0.5, b];
    }
    case 'yoshida': {
      const b = 0.11888010966548, a = 0.29619504261126;
      return [b, a, 0.5 - b, 1 - 2 * a, 0.5 - b, a, b];
    }
    case 'omelyan': {
      const b = 0.08398315262876693, a = 0.2539785108410595;
      const d = 0.6822365335719091, c = -0.03230286765269967;
      const e = 0.5 - b - d;
      return [b, a, d, c, e, 1 - 2 * (a + c), e, c, d, a, b];
    }
    default: throw new Error('Unknown integrator');
  }
}

/** Stable sum of positive trajectory weights represented by their logarithms. */
function logAdd(a: number, b: number): number {
  const hi = Math.max(a, b);
  return hi === -Infinity ? hi : hi + Math.log1p(Math.exp(Math.min(a, b) - hi));
}

/** Gaussian kinetic energy: inverseMetric is M^-1, not the momentum covariance M. */
function kinetic(p: Float64Array, inverseMetric: Float64Array): number {
  let value = 0;
  for (let i = 0; i < p.length; i++) value += inverseMetric[i] * p[i] * p[i];
  return 0.5 * value;
}

/** A trajectory has many short-lived vectors, some shared by several subtrees.
 * Give each one a fresh slice of a chain-local block. Never recycle a slice:
 * endpoints can survive a merge or become the next transition's starting point.
 * Retained draws own separate buffers. */
function trajectoryVectors(dimension: number) {
  let block = new Float64Array(0), offset = 0;
  // V8 can store small typed arrays inline. Larger vectors share a 32 KiB block.
  const capacity = 4096;
  if (dimension <= 8 || dimension >= capacity) return () => new Float64Array(dimension);
  return () => {
    if (offset + dimension > block.length) {
      block = new Float64Array(capacity);
      offset = 0;
    }
    const start = offset;
    offset += dimension;
    return block.subarray(start, offset);
  };
}

/** Generalized U-turn criterion using velocities at both ends and summed momenta. */
function noUTurn(left: GradientPoint, right: GradientPoint, rho: Float64Array,
  inverseMetric: Float64Array, extra?: Float64Array): boolean {
  let fromLeft = 0, fromRight = 0;
  for (let i = 0; i < rho.length; i++) {
    const momentum = extra ? rho[i] + extra[i] : rho[i];
    fromLeft += inverseMetric[i] * left.p[i] * momentum;
    fromRight += inverseMetric[i] * right.p[i] * momentum;
  }
  return fromLeft > 0 && fromRight > 0;
}

/** Check the entire merge and both crossing subtrees (Stan's generalized criterion). */
function mergeContinues(left: GradientTree, right: GradientTree, rho: Float64Array,
  inverseMetric: Float64Array): boolean {
  return noUTurn(left.left, right.right, rho, inverseMetric)
    && noUTurn(left.left, right.left, left.rho, inverseMetric, right.left.p)
    && noUTurn(left.right, right.right, right.rho, inverseMetric, left.right.p);
}

/** Stan's fast/slow/fast adaptation schedule, with expanding, memoryless variance windows. */
function metricWindows(warmup: number): { start: number; end: number }[] {
  if (warmup < 20) return [];
  const initial = warmup >= 150 ? 75 : Math.floor(0.15 * warmup);
  const end = warmup - (warmup >= 150 ? 50 : Math.floor(0.10 * warmup));
  let size = warmup >= 150 ? 25 : end - initial;
  const windows = [];
  for (let start = initial; start < end;) {
    const stop = start + 3 * size >= end ? end : start + size;
    windows.push({ start, end: stop });
    start = stop;
    size *= 2;
  }
  return windows;
}

/** Online covariance in the original free coordinates for one warmup window. */
function covarianceWindow(d: number, dense: boolean) {
  let count = 0;
  const mean = new Float64Array(d), m2 = new Float64Array(d);
  const cross = dense ? new Float64Array(d * d) : null;
  function add(position: Float64Array) {
    count++;
    for (let i = 0; i < d; i++) {
      const delta = position[i] - mean[i];
      mean[i] += delta / count;
      m2[i] += delta * (position[i] - mean[i]);
      // Welford: the earlier coordinates already have their new means.
      if (cross) for (let j = 0; j < i; j++) cross[i * d + j] += delta * (position[j] - mean[j]);
    }
  }
  function regularized(scales?: Float64Array) {
    const diagonal = m2.map((v, i) => count / (count + 5) * v / (count - 1)
      + 5e-3 * (scales?.[i] ?? 1) / (count + 5));
    if (!cross) return diagonal;
    for (let i = 0; i < d; i++) {
      cross[i * d + i] = diagonal[i];
      for (let j = 0; j < i; j++) {
        cross[i * d + j] = cross[j * d + i] = count / (count + 5) * cross[i * d + j] / (count - 1);
      }
    }
    return cross;
  }
  return { add, mean, m2, regularized };
}

/** Nesterov dual averaging of log step size, with the Hoffman–Gelman/Stan constants. */
function dualAveraging(stepSize: number, target: number) {
  const mu = Math.log(10 * stepSize);
  let iteration = 0, error = 0, smoothed = Math.log(stepSize);
  return {
    update(acceptance: number) {
      iteration++;
      const eta = 1 / (iteration + 10);
      error = (1 - eta) * error + eta * (target - acceptance);
      const logStep = mu - Math.sqrt(iteration) * error / 0.05;
      const weight = iteration ** -0.75;
      smoothed = weight * logStep + (1 - weight) * smoothed;
      return Math.exp(logStep);
    },
    complete: () => Math.exp(smoothed),
  };
}

/**
 * Sample one logical chain targeting exp(valueGrad(q).value) in free coordinates.
 * Momentum is N(0,M); leapfrog velocity is M^-1 p. MALA is one refreshed
 * leapfrog plus the exact energy Metropolis test (Turing's MALA derivation).
 * NUTS uses multinomial subtree sampling and progressive outer selection.
 * The supplied RNG returns uniforms in [0,1); target exceptions propagate.
 * Warmup is summarized, never retained as posterior draws. Async progress
 * callbacks may yield to the worker host; cancellation discards an unfinished tree.
 * With a fixed Fisher factor, draws and the target stay in free coordinates.
 * The reported inverse metric describes the unit metric in whitened coordinates.
 */
async function sampleGradientChain(method: 'mala' | 'nuts', valueGrad: GradientTarget,
  initialPosition: ArrayLike<number>, rng: () => number, options: GradientOptions = {}) {
  if (method !== 'mala' && method !== 'nuts') throw new Error('Unknown gradient sampler');
  const draws = options.draws ?? 1000, warmup = options.warmup ?? 1000;
  const maxDepth = options.maxTreeDepth ?? 10, interval = options.progressInterval ?? 25;
  for (const [name, value, minimum] of [
    ['draws', draws, 0], ['warmup', warmup, 0], ['maxTreeDepth', maxDepth, 1], ['progressInterval', interval, 1],
  ] as const) {
    if (!Number.isSafeInteger(value) || value < minimum) throw new Error(`${name} must be an integer >= ${minimum}`);
  }
  const target = options.targetAcceptance ?? (method === 'mala' ? 0.57 : 0.8);
  if (!(target > 0 && target < 1)) throw new Error('targetAcceptance must lie between zero and one');
  const maxError = options.maxEnergyError ?? 1000;
  if (!(maxError > 0 && Number.isFinite(maxError))) throw new Error('maxEnergyError must be finite and positive');
  const dimension = initialPosition.length;
  if (!dimension) throw new Error('A gradient chain requires at least one free coordinate');
  const supplied = options.inverseMetric;
  const matrix = supplied && Array.isArray(supplied[0]) ? supplied as number[][] : undefined;
  const metric = options.metric ?? (matrix ? 'dense' : 'diagonal');
  if (!['unit', 'diagonal', 'dense', 'fixed', 'gradient', 'fisher'].includes(metric)) {
    throw new Error('Unknown gradient sampler metric');
  }
  if ((metric === 'gradient' || metric === 'fisher') && method !== 'nuts') {
    throw new Error(`The ${metric} metric requires NUTS`);
  }
  if (metric === 'fixed' && !supplied) throw new Error('The fixed metric requires an inverse mass vector or matrix');
  if (matrix && metric !== 'dense' && metric !== 'fixed') throw new Error('A matrix requires the dense or fixed metric');
  const unitMetric = metric === 'unit' || metric === 'fisher';
  let inverseMetric = supplied && !matrix ? Float64Array.from(supplied as ArrayLike<number>) : new Float64Array(dimension).fill(1);
  if (inverseMetric.length !== dimension || inverseMetric.some(x => !(x > 0 && Number.isFinite(x)))) {
    throw new Error('inverseMetric must contain one finite positive value per coordinate');
  }
  if (unitMetric && inverseMetric.some(x => x !== 1)) throw new Error(`The ${metric} metric requires unit inverseMetric`);
  const center = Float64Array.from(initialPosition);
  // With inverse mass C = LLᵀ, evolve z with unit mass and q = center + Lz.
  // Estimate subsequent windows in the original free coordinates.
  let covariance: Float64Array | undefined;
  let dense: ReturnType<typeof whitening> | undefined;
  const useCovariance = (point: Float64Array, values: Float64Array) => {
    covariance = values;
    dense = whitening(point, values, true);
    if (!dense.dense) throw new Error('The inverse mass matrix must be positive definite');
    inverseMetric.fill(1);
  };
  if (matrix) useCovariance(center, matrixData(matrix, dimension, 'The inverse mass matrix'));
  let fisher: Float64Array | undefined;
  if (metric === 'fisher') {
    if (options.fisherFactor?.length !== dimension * dimension) {
      throw new Error('The fisher metric requires a square fisherFactor matching the free coordinates');
    }
    // Keep a private copy across asynchronous progress callbacks.
    fisher = Float64Array.from(options.fisherFactor);
    for (let i = 0; i < dimension; i++) {
      const row = i * dimension;
      if (!(fisher[row + i] > 0) || !fisher.subarray(row, row + i + 1).every(Number.isFinite)) {
        throw new Error('fisherFactor must have a finite lower triangle and positive diagonal');
      }
    }
  } else if (options.fisherFactor !== undefined) {
    throw new Error('fisherFactor requires the fisher metric');
  }
  const vector = trajectoryVectors(dimension);
  const addMomentum = (a: Float64Array, b: Float64Array) => {
    const sum = vector();
    for (let i = 0; i < dimension; i++) sum[i] = a[i] + b[i];
    return sum;
  };
  // P = LLᵀ, z = Lᵀ(q − center). The Jacobian determinant is constant,
  // and the chain rule gives ∇z log p = L⁻¹ ∇q log p.
  const toFree = (z: Float64Array, out?: Float64Array): Float64Array => {
    if (dense) return out ? dense.toXInto(z, out) : dense.toX(z);
    if (!fisher) return z;
    const q = solveFisherTranspose(fisher, z, out);
    // At zero displacement preserve the supplied start, including signed zeros.
    for (let i = 0; i < dimension; i++) q[i] = q[i] === 0 ? center[i] : center[i] + q[i];
    return q;
  };
  const normal = REGISTRY.Normal.randFn.factory(0, 1, { prng: rng });
  const cancel = Symbol('cancelled gradient chain');
  const checkCancelled = () => { if (options.isCancelled?.()) throw cancel; };
  let evaluations = 0;

  const evaluate = (position: Float64Array) => {
    const q = dense || fisher ? toFree(position, vector()) : position;
    if (q.some(x => !Number.isFinite(x))) return { value: -Infinity, grad: new Float64Array(dimension).fill(NaN) };
    evaluations++;
    const result = valueGrad(q);
    if (typeof result.value !== 'number' || result.grad.length !== dimension) {
      throw new Error('valueGrad must return a numeric value and one gradient per coordinate');
    }
    const grad = vector();
    if (dense) dense.pullback(result.grad, grad);
    else if (fisher) fisherPullback(fisher, result.grad, grad);
    else grad.set(result.grad);
    return { value: result.value, grad };
  };
  const finite = (point: GradientPoint) => Number.isFinite(point.value) && point.grad.every(Number.isFinite);
  const initialQ = fisher || dense ? new Float64Array(dimension) : center;
  let current: GradientPoint = { q: initialQ, ...evaluate(initialQ), p: new Float64Array(dimension) };
  if (!finite(current)) throw new Error('Initial position must have a finite log density and gradient');
  const momentum = () => Float64Array.from(inverseMetric, x => normal() / Math.sqrt(x));
  const energy = (point: GradientPoint) => finite(point) ? -point.value + kinetic(point.p, inverseMetric) : Infinity;

  // Reuse the gradient at each endpoint. MALA always uses one leapfrog.
  const integrator = method === 'mala' ? 'leapfrog' : options.integrator ?? 'leapfrog';
  const weights = integratorWeights(integrator);
  const integrate = (point: GradientPoint, epsilon: number): GradientPoint => {
    const p = vector(), q = vector();
    p.set(point.p);
    q.set(point.q);
    let next: { value: number; grad: Float64Array } = point;
    for (let i = 0; i < dimension; i++) p[i] += weights[0] * epsilon * point.grad[i];
    for (let k = 1; k < weights.length; k += 2) {
      checkCancelled();
      for (let i = 0; i < dimension; i++) q[i] += weights[k] * epsilon * inverseMetric[i] * p[i];
      next = evaluate(q);
      if (!Number.isFinite(next.value)) break;
      for (let i = 0; i < dimension; i++) p[i] += weights[k + 1] * epsilon * next.grad[i];
    }
    return { q, p, value: next.value, grad: next.grad };
  };

  const findStep = (suggested: number, initial = false): number => {
    const point = { ...current, p: momentum() };
    const h0 = energy(point);
    let epsilon = suggested;
    const logAcceptance = (step: number) => h0 - energy(integrate(point, step));
    let ratio = logAcceptance(epsilon);
    const direction = ratio > Math.log(0.5) ? 1 : -1;
    for (let attempt = 0; attempt < 60; attempt++) {
      if (direction * ratio <= -direction * Math.log(2)) return epsilon;
      epsilon *= direction === 1 ? 2 : 0.5;
      ratio = logAcceptance(epsilon);
    }
    const StepError = initial ? GradientInitializationError : Error;
    throw new StepError('Could not find a finite gradient-sampler step size');
  };
  if (options.stepSize !== undefined && !(options.stepSize > 0 && Number.isFinite(options.stepSize))) {
    throw new Error('stepSize must be finite and positive');
  }
  let stepSize = options.stepSize ?? 1;
  const retained: Float64Array[] = [];
  const retainedDiagnostics: GradientDiagnostic[] = [];
  const warmupSummary = { iterations: 0, meanAcceptance: 0, divergences: 0, depthLimitHits: 0 };
  let cancelled = false;
  const windows = unitMetric || metric === 'fixed' ? [] : metricWindows(warmup);
  let windowIndex = 0;
  let positions = covarianceWindow(dimension, metric === 'dense');
  let gradients = metric === 'gradient' ? covarianceWindow(dimension, false) : null;

  try {
    checkCancelled();
    if (options.stepSize === undefined && warmup + draws > 0) stepSize = findStep(stepSize, true);
    let dual = dualAveraging(stepSize, target);
    for (let iteration = 0; iteration < warmup + draws; iteration++) {
      checkCancelled();
      const start: GradientPoint = { ...current, p: momentum() };
      const h0 = energy(start);
      let proposal = start, acceptanceSum = 0, steps = 0, divergent = false, depth = 0;

      if (method === 'mala') {
        const next = integrate(start, stepSize);
        steps = 1;
        const delta = energy(next) - h0;
        divergent = !Number.isFinite(delta) || delta > maxError;
        acceptanceSum = Math.exp(Math.min(0, -delta));
        if (rng() < acceptanceSum) proposal = next;
      } else {
        // A failed subtree is never sampled at the outer level. Its attempted
        // steps still contribute to acceptance adaptation and divergence counts.
        const build = (point: GradientPoint, levels: number, direction: number): GradientTree => {
          if (levels === 0) {
            const next = integrate(point, direction * stepSize);
            const h = energy(next), delta = h - h0;
            steps++;
            acceptanceSum += Math.exp(Math.min(0, -delta));
            const valid = Number.isFinite(delta) && delta <= maxError;
            divergent ||= !valid;
            return { left: next, right: next, proposal: next, rho: next.p, logWeight: h0 - h, valid };
          }
          const first = build(point, levels - 1, direction);
          if (!first.valid) return first;
          const second = build(direction > 0 ? first.right : first.left, levels - 1, direction);
          if (!second.valid) return second;
          const left = direction > 0 ? first : second, right = direction > 0 ? second : first;
          const logWeight = logAdd(first.logWeight, second.logWeight);
          const selected = Math.log(rng()) < second.logWeight - logWeight ? second.proposal : first.proposal;
          const rho = addMomentum(first.rho, second.rho);
          return { left: left.left, right: right.right, proposal: selected, rho, logWeight,
            valid: mergeContinues(left, right, rho, inverseMetric) };
        };
        let tree: GradientTree = { left: start, right: start, proposal: start, rho: start.p, logWeight: 0, valid: true };
        while (depth < maxDepth) {
          const direction = rng() < 0.5 ? -1 : 1;
          const branch = build(direction > 0 ? tree.right : tree.left, depth, direction);
          if (!branch.valid) break;
          // Progressive multinomial sampling is deliberately biased towards
          // a valid new subtree; this is min(1,W_new/W_old), not a reservoir
          // draw over all visited leaves. Internal subtree draws above use W/sumW.
          if (Math.log(rng()) < Math.min(0, branch.logWeight - tree.logWeight)) proposal = branch.proposal;
          depth++;
          const left = direction > 0 ? tree : branch, right = direction > 0 ? branch : tree;
          const rho = addMomentum(tree.rho, branch.rho);
          const continues = mergeContinues(left, right, rho, inverseMetric);
          tree = { left: left.left, right: right.right, proposal, rho,
            logWeight: logAdd(tree.logWeight, branch.logWeight), valid: continues };
          if (!continues) break;
        }
      }

      const diagnostic: GradientDiagnostic = {
        acceptance: acceptanceSum / steps, accepted: proposal !== start, stepSize,
        energy: energy(proposal), treeDepth: depth, leapfrogCount: steps,
        divergent, depthLimitHit: method === 'nuts' && depth === maxDepth,
      };
      current = proposal;
      const adapting = iteration < warmup;
      if (adapting) {
        warmupSummary.iterations++;
        warmupSummary.meanAcceptance += (diagnostic.acceptance - warmupSummary.meanAcceptance) / warmupSummary.iterations;
        warmupSummary.divergences += +divergent;
        warmupSummary.depthLimitHits += +diagnostic.depthLimitHit;
        stepSize = dual.update(diagnostic.acceptance);
        if (!(stepSize > 0 && Number.isFinite(stepSize))) throw new Error('Step-size adaptation overflow');
        const window = windows[windowIndex];
        if (window && iteration >= window.start && iteration < window.end) {
          const position = toFree(current.q);
          positions.add(position);
          gradients?.add(current.grad);
          if (iteration + 1 === window.end) {
            // Paired variances minimize diagonal Fisher divergence (Seyboldt et al.,
            // 2026, Eq. 6). The common variance denominator cancels. Retain the
            // previous coordinate scale if a window cannot identify both variances;
            // this includes repeated draws and a locally constant score.
            // https://arxiv.org/html/2603.18845v1#S2.SS4.SSS1
            const gradM2 = gradients?.m2;
            const next = gradM2 ? positions.m2.map((value, i) => {
              const scale = Math.sqrt(value) / Math.sqrt(gradM2[i]);
              return Number.isFinite(scale) && scale > 0 ? scale : inverseMetric[i];
            }) : positions.regularized();
            if (metric === 'dense') {
              useCovariance(position, next);
              const q = new Float64Array(dimension);
              current = { q, ...evaluate(q), p: new Float64Array(dimension) };
            } else {
              if (next.some(value => !(value > 0 && Number.isFinite(value)))) throw new Error('Metric adaptation overflow');
              inverseMetric = next;
            }
            positions = covarianceWindow(dimension, metric === 'dense');
            if (gradients) gradients = covarianceWindow(dimension, false);
            windowIndex++;
            stepSize = findStep(stepSize);
            dual = dualAveraging(stepSize, target);
          }
        }
        if (iteration + 1 === warmup) stepSize = dual.complete();
      } else {
        retained.push(dense || fisher ? toFree(current.q) : current.q.slice());
        retainedDiagnostics.push(diagnostic);
      }
      if (options.onProgress && ((iteration + 1) % interval === 0 || iteration + 1 === warmup || iteration + 1 === warmup + draws)) {
        await options.onProgress({ phase: adapting ? 'warmup' : 'sampling',
          iteration: iteration + 1, total: warmup + draws, retained: retained.length,
          stepSize, acceptance: diagnostic.acceptance, divergent });
      }
    }
  } catch (error) {
    if (error !== cancel) throw error;
    cancelled = true;
  }
  const adapted = covariance && Array.from({ length: dimension }, (_, i) =>
    Array.from(covariance!.subarray(i * dimension, (i + 1) * dimension)));
  return { draws: retained, diagnostics: { warmup: warmupSummary, retained: retainedDiagnostics,
    stepSize, integrator, inverseMetric: adapted ?? inverseMetric, gradientEvaluations: evaluations }, cancelled };
}

module.exports = { sampleGradientChain, GradientInitializationError, poissonFisherFactor, solveFisherTranspose,
  fisherPullback, integratorWeights, metricWindows, covarianceWindow };
