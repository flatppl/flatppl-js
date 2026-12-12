'use strict';

// Unadjusted microcanonical Langevin Monte Carlo (MCLMC) in free coordinates.
// Dynamics: Robnik and Seljak, arXiv:2303.18221, with the d-1 kinetic form
// of its footnote 1. Partial refresh and the decoherence length: Robnik et
// al., arXiv:2212.08549, section 2.6. Step-size tuning to a target energy
// error variance per dimension: Robnik, Cohn-Gordon and Seljak,
// arXiv:2412.08876, Appendix E. There is no accept/reject step, so every
// position is a draw and the step size leaves a bias that the energy error
// target controls.
//
// Where the papers and the reference implementation differ, this follows the
// reference implementation, which ran the published benchmarks (BlackJAX,
// blackjax/mcmc/integrators.py, mclmc.py, adaptation/mclmc_adaptation.py).
// Each such choice is marked below.

const { REGISTRY } = require('./sampler-registry.ts');
const { GradientInitializationError, integratorWeights } = require('./gradient-mcmc.ts');
const { essBulk } = require('./diagnostics.ts');

type GradientTarget = (q: Float64Array) => { value: number; grad: ArrayLike<number> };
type MclmcProgress = {
  phase: 'warmup' | 'sampling'; iteration: number; total: number;
  retained: number; stepSize: number; acceptance: number; divergent: boolean;
};
type MclmcOptions = {
  draws?: number; warmup?: number; stepSize?: number; momentumDecay?: number;
  energyErrorTarget?: number; integrator?: 'minimal-norm' | 'leapfrog' | 'yoshida' | 'omelyan'; metric?: 'diagonal' | 'unit';
  progressInterval?: number; isCancelled?: () => boolean;
  onProgress?: (progress: MclmcProgress) => void | Promise<void>;
};
type State = { q: Float64Array; u: Float64Array; value: number; grad: Float64Array };

/** Weight memory of the step-size average. 2412.08876 prints 50; the reference code uses 150. */
const TUNING_SAMPLES = 150;
/** Width of the outlier down-weighting in units of log(xi) / 6, as the reference code has it. */
const TUNING_TRUST = 1.5;
/** Ratio of the decoherence length to the autocorrelation length (2212.08549). */
const DECOHERENCE_FACTOR = 0.4;
/** A non-finite tuning step caps the step size at this fraction of the current one. */
const STEP_CAP = 0.8;

/**
 * One momentum kick of size epsilon with the scaled gradient g = scale * grad.
 * With e = g/|g| and zeta = exp(-delta), this is the 2303.18221 update
 * multiplied through by 2 exp(-delta), as the reference code writes it: it
 * never overflows for large delta.
 * Returns the kinetic energy change (d-1) log(cosh delta + (e.u) sinh delta).
 * This is also the negative log Jacobian on the sphere. BaLLS passes
 * the gradient in base coordinates and bounds the turn for reversibility.
 */
function kick(u: Float64Array, grad: Float64Array, scale: Float64Array | null,
  epsilon: number, maxTurn = Infinity): number {
  const d = u.length;
  let norm = 0;
  if (scale) {
    for (let i = 0; i < d; i++) norm = Math.hypot(norm, scale[i] * grad[i]);
  } else {
    for (let i = 0; i < d; i++) norm += grad[i] * grad[i];
    norm = Math.sqrt(norm);
  }
  if (norm < 1e-13) return 0;
  const delta = epsilon * norm / (d - 1);
  if (delta > maxTurn) return Infinity;
  let ue = 0;
  for (let i = 0; i < d; i++) ue += u[i] * (scale ? scale[i] : 1) * grad[i] / norm;
  const zeta = Math.exp(-delta);
  const along = (1 - zeta) * (1 + zeta + ue * (1 - zeta));
  let length = 0;
  for (let i = 0; i < d; i++) {
    u[i] = along * (scale ? scale[i] : 1) * grad[i] / norm + 2 * zeta * u[i];
    length = scale ? Math.hypot(length, u[i]) : length + u[i] * u[i];
  }
  if (!scale) length = Math.sqrt(length);
  for (let i = 0; i < d; i++) u[i] /= length;
  return (d - 1) * (delta - Math.LN2 + Math.log1p(ue + (1 - ue) * zeta * zeta));
}

/**
 * Sample one logical chain targeting exp(valueGrad(q).value) in free coordinates.
 * Warmup stages, after the reference code:
 *   1. tune the step size;
 *   2. tune it while step-size-weighted moments of x accumulate, then set the
 *      diagonal metric to the variances and L = sqrt(d) (or, without a metric,
 *      L = sqrt(sum of variances));
 *   2b. with a metric, retune the step size for a third of stage 2;
 *   3. run with fixed parameters and refine L from the effective sample size.
 */
async function sampleMclmcChain(valueGrad: GradientTarget, initialPosition: ArrayLike<number>,
  rng: () => number, options: MclmcOptions = {}) {
  const draws = options.draws ?? 1000, warmup = options.warmup ?? 1000;
  const interval = options.progressInterval ?? 25;
  for (const [name, value, minimum] of [
    ['draws', draws, 0], ['warmup', warmup, 0], ['progressInterval', interval, 1],
  ] as const) {
    if (!Number.isSafeInteger(value) || value < minimum) throw new Error(`${name} must be an integer >= ${minimum}`);
  }
  const alpha = options.energyErrorTarget ?? 5e-4;
  if (!(alpha > 0 && Number.isFinite(alpha))) throw new Error('energyErrorTarget must be finite and positive');
  const integrator = options.integrator ?? 'minimal-norm';
  const stages = integratorWeights(integrator);
  const metric = options.metric ?? 'diagonal';
  if (metric !== 'diagonal' && metric !== 'unit') throw new Error('Unknown MCLMC metric');
  const dimension = initialPosition.length;
  if (dimension < 2) {
    throw new Error('MCLMC needs at least two free coordinates: its kinetic energy has d-1 degrees of freedom. Use NUTS for a one-dimensional target.');
  }
  for (const [name, value] of [['stepSize', options.stepSize], ['momentumDecay', options.momentumDecay]] as const) {
    if (value !== undefined && !(value > 0 && Number.isFinite(value))) throw new Error(`${name} must be finite and positive`);
  }
  // Positions move along scale * u and kicks use scale * grad. The energy
  // uses the scaled gradient and carries no log-determinant term.
  const scale = new Float64Array(dimension).fill(1);
  const normal = REGISTRY.Normal.randFn.factory(0, 1, { prng: rng });
  const cancel = Symbol('cancelled MCLMC chain');
  const checkCancelled = () => { if (options.isCancelled?.()) throw cancel; };
  let evaluations = 0;

  const evaluate = (q: Float64Array) => {
    if (q.some(x => !Number.isFinite(x))) return { value: NaN, grad: new Float64Array(dimension).fill(NaN) };
    evaluations++;
    const result = valueGrad(q);
    if (typeof result.value !== 'number' || result.grad.length !== dimension) {
      throw new Error('valueGrad must return a numeric value and one gradient per coordinate');
    }
    return { value: result.value, grad: Float64Array.from(result.grad) };
  };
  const finite = (s: { value: number; grad: Float64Array }) => Number.isFinite(s.value) && s.grad.every(Number.isFinite);
  const normalize = (u: Float64Array) => {
    let length = 0;
    for (const x of u) length = Math.hypot(length, x);
    for (let i = 0; i < u.length; i++) u[i] /= length;
    return u;
  };
  const freshDirection = () => normalize(Float64Array.from({ length: dimension }, normal));

  const q0 = Float64Array.from(initialPosition);
  let current: State = { q: q0, u: freshDirection(), ...evaluate(q0) };
  if (!finite(current)) throw new Error('Initial position must have a finite log density and gradient');

  // Kick weights per stage; drifts sit between kicks. The minimal-norm
  // scheme is the reference code's default: two new gradients per step.
  const integrate = (state: State, epsilon: number) => {
    checkCancelled();
    const u = state.u.slice();
    let q = state.q, point: { value: number; grad: Float64Array } = state;
    let kinetic = kick(u, point.grad, scale, stages[0] * epsilon);
    for (let k = 1; k < stages.length; k += 2) {
      q = q.map((x, i) => x + stages[k] * epsilon * scale[i] * u[i]);
      point = evaluate(q);
      if (!finite(point)) return { state: { q, u, ...point }, energyError: NaN };
      kinetic += kick(u, point.grad, scale, stages[k + 1] * epsilon);
    }
    return { state: { q, u, ...point }, energyError: kinetic - (point.value - state.value) };
  };
  const refresh = (u: Float64Array, epsilon: number, length: number) => {
    const nu = Math.sqrt(Math.expm1(2 * epsilon / length) / dimension);
    for (let i = 0; i < dimension; i++) u[i] += nu * normal();
    normalize(u);
  };
  // 2212.08549 refreshes once per step at eps; the reference code refreshes
  // at eps/2 on both sides of the integrator.
  const step = (state: State, epsilon: number, length: number) => {
    const start = { ...state, u: state.u.slice() };
    refresh(start.u, 0.5 * epsilon, length);
    const result = integrate(start, epsilon);
    if (Number.isFinite(result.energyError)) refresh(result.state.u, 0.5 * epsilon, length);
    return result;
  };

  let stepSize = options.stepSize ?? 0.25 * Math.sqrt(dimension);
  let momentumDecay = options.momentumDecay ?? Math.sqrt(dimension);
  const tuneStep = options.stepSize === undefined;
  const tuneDecay = options.momentumDecay === undefined;
  const diagonal = metric === 'diagonal';
  const n1 = diagonal ? Math.round(0.3 * warmup) : Math.floor(warmup / 3);
  const n2 = n1, nRetune = diagonal ? Math.round(n2 / 3) : 0;
  const end1 = n1, end2 = n1 + n2, end2b = end2 + nRetune;
  const decay = (TUNING_SAMPLES - 1) / (TUNING_SAMPLES + 1);
  let weightedXi = 0, weights = 0, maxStep = Infinity;
  // xi is the squared energy error relative to its target; w discounts outliers.
  const tune = (energyError: number) => {
    const xi = energyError * energyError / (dimension * alpha) + 1e-8;
    const w = Math.exp(-0.5 * (Math.log(xi) / (6 * TUNING_TRUST)) ** 2);
    weightedXi = decay * weightedXi + w * xi / stepSize ** 6;
    weights = decay * weights + w;
    stepSize = Math.min((weightedXi / weights) ** (-1 / 6), maxStep);
    if (!(stepSize > 0 && Number.isFinite(stepSize))) throw new Error('MCLMC step-size adaptation overflow');
  };
  let momentWeight = 0;
  const firstMoment = new Float64Array(dimension), secondMoment = new Float64Array(dimension);
  const stage3: Float64Array[] = [];
  const warmupSummary = { iterations: 0, failedSteps: 0, meanSquaredEnergyError: 0 };
  const retained: Float64Array[] = [];
  let squaredErrors = 0, finiteSteps = 0, nonFiniteSteps = 0;
  // The tuning's own outlier-weighted average, reported beside the plain mean.
  let tunedErrors = 0, tunedWeights = 0;
  let failures = 0, cancelled = false;

  try {
    checkCancelled();
    for (let iteration = 0; iteration < warmup + draws; iteration++) {
      const adapting = iteration < warmup;
      const { state: proposal, energyError } = step(current, stepSize, momentumDecay);
      const ok = Number.isFinite(energyError);
      if (ok) {
        failures = 0;
        current = proposal;
      } else if (++failures > 100) {
        const at = '[' + Array.from(current.q, x => x.toPrecision(6)).join(', ') + ']';
        throw new GradientInitializationError(`MCLMC found no finite step in 100 tries from the free-coordinate point ${at}.`);
      }
      if (adapting) {
        warmupSummary.iterations++;
        if (!ok) {
          // The reference code reverts, caps the step size and counts the error as zero.
          warmupSummary.failedSteps++;
          maxStep = STEP_CAP * stepSize;
        } else {
          warmupSummary.meanSquaredEnergyError += (energyError ** 2 - warmupSummary.meanSquaredEnergyError) / warmupSummary.iterations;
        }
        if (iteration < end2b && tuneStep) tune(ok ? energyError : 0);
        else if (!ok) stepSize = Math.min(stepSize, maxStep);
        if (iteration >= end1 && iteration < end2) {
          momentWeight += stepSize;
          for (let i = 0; i < dimension; i++) {
            firstMoment[i] += stepSize * current.q[i];
            secondMoment[i] += stepSize * current.q[i] ** 2;
          }
        }
        if (iteration + 1 === end2 && momentWeight > 0) {
          const variance = Array.from(firstMoment, (m, i) => secondMoment[i] / momentWeight - (m / momentWeight) ** 2);
          if (diagonal) {
            for (let i = 0; i < dimension; i++) if (variance[i] > 0 && Number.isFinite(variance[i])) scale[i] = Math.sqrt(variance[i]);
            if (tuneDecay) momentumDecay = Math.sqrt(dimension);
            // The geometry changed, so the step size relearns from fresh averages.
            weightedXi = 0;
            weights = 0;
          } else if (tuneDecay) {
            const total = variance.reduce((s, v) => s + v, 0);
            if (total > 0 && Number.isFinite(total)) momentumDecay = Math.sqrt(total);
          }
        }
        if (iteration >= end2b) stage3.push(current.q.slice());
        if (iteration + 1 === warmup && tuneDecay && stage3.length >= 8) {
          momentumDecay = refinedDecay(stage3, stepSize, momentumDecay);
        }
      } else if (ok) {
        retained.push(current.q.slice());
        squaredErrors += energyError * energyError;
        finiteSteps++;
        const xi = energyError * energyError / (dimension * alpha) + 1e-8;
        const w = Math.exp(-0.5 * (Math.log(xi) / (6 * TUNING_TRUST)) ** 2);
        tunedErrors += w * energyError * energyError;
        tunedWeights += w;
      } else {
        // No rejection step exists: stay, draw a fresh direction and count the event.
        nonFiniteSteps++;
        current = { ...current, u: freshDirection() };
        retained.push(current.q.slice());
      }
      if (options.onProgress && ((iteration + 1) % interval === 0 || iteration + 1 === warmup || iteration + 1 === warmup + draws)) {
        await options.onProgress({ phase: adapting ? 'warmup' : 'sampling', iteration: iteration + 1,
          total: warmup + draws, retained: retained.length, stepSize, acceptance: 1, divergent: !ok });
      }
    }
  } catch (error) {
    if (error !== cancel) throw error;
    cancelled = true;
  }
  return { draws: retained, diagnostics: {
    warmup: warmupSummary, stepSize, momentumDecay, integrator, metric, nonFiniteSteps,
    energyErrorVariance: finiteSteps ? squaredErrors / finiteSteps / dimension : NaN,
    energyErrorTuned: tunedWeights ? tunedErrors / tunedWeights / dimension : NaN,
    energyErrorTarget: alpha, inverseMetric: Array.from(scale, s => s * s), gradientEvaluations: evaluations,
  }, cancelled };
}

/**
 * Decoherence length from the stage-three effective sample size. 2212.08549
 * eq. 33 divides eps by the mean of ESS_i/n; the reference code multiplies
 * eps by the mean of n/ESS_i over the finite entries, and this follows it.
 */
function refinedDecay(positions: Float64Array[], stepSize: number, previous: number): number {
  const n = positions.length, half = Math.floor(n / 2), d = positions[0].length;
  let stepsPerSample = 0, count = 0;
  for (let i = 0; i < d; i++) {
    const first = Float64Array.from({ length: half }, (_, t) => positions[t][i]);
    const second = Float64Array.from({ length: half }, (_, t) => positions[half + t][i]);
    const tau = 2 * half / essBulk([first, second]);
    if (!(tau > 0 && Number.isFinite(tau))) continue;
    stepsPerSample += tau;
    count++;
  }
  return count ? DECOHERENCE_FACTOR * stepSize * stepsPerSample / count : previous;
}

module.exports = { sampleMclmcChain, kick };
