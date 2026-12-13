'use strict';

// Metric Gaussian variational inference, Knollmüller & Enßlin (2019),
// Algorithm 1. https://arxiv.org/abs/1901.11033
import type { Pair, Response, ValueGrad } from './gradient-types';
const { geometricInverse } = require('./geovi.ts');
const { metricSampler } = require('./fisher.ts');
const { fitPathfinder, quasiNewtonMetric } = require('./pathfinder.ts');
const { importanceResample } = require('./variational-importance.ts');
const { gaussianNoise } = require('./mcmc-driver.ts');
const { dot, addScaled, searchDirection, lineSearchAsync, updateHistory, appendPair } = require('./lbfgs.ts');

type Options = {
  draws: number;
  importance?: boolean;
  retainDraws?: boolean;
  linearFallback?: boolean;
  backend?: 'mgvi' | 'geovi';
  mgviSteps?: number;
  meanTolerance?: number;
  residualPairs?: number;
  meanSteps?: number;
  solver?: 'auto' | 'dense' | 'cg';
  cgTolerance?: number;
  cgSteps?: number;
  gradientBatch?: (trials: Float64Array[]) => Promise<(ReturnType<ValueGrad> | null)[]>;
  basisBatch?: (a: Response, center: Float64Array) => Promise<Float64Array[]>;
  isCancelled?: () => boolean;
  onProgress?: (p: { phase: string; iteration: number; total: number }) => void | Promise<void>;
};

async function sampleMgvi(valueGrad: ValueGrad, response: ((x: Float64Array) => Response) | null,
  initial: Float64Array, random: () => number, options: Options, score?: (x: Float64Array) => number) {
  const d = initial.length;
  const { draws, mgviSteps = 12, residualPairs = 4, meanSteps = 8, meanTolerance = 0.1,
    solver = 'auto', cgTolerance = 1e-6, cgSteps = 200 } = options;
  for (const [name, count] of Object.entries({ draws, mgviSteps, residualPairs, meanSteps, cgSteps })) {
    if (!Number.isSafeInteger(count) || count < 1) throw new Error('MGVI ' + name + ' must be a positive integer.');
  }
  if (!(meanTolerance >= 0 && Number.isFinite(meanTolerance))) throw new Error('Mean shift tolerance must be nonnegative.');
  if (!(cgTolerance > 0 && cgTolerance < 1)) throw new Error('MGVI needs a relative CG tolerance between zero and one.');
  if (!['auto', 'dense', 'cg'].includes(solver)) throw new Error('MGVI solver must be auto, dense or cg.');
  const geometric = options.backend === 'geovi';
  if (geometric && !response) throw new Error('geoVI requires Fisher coordinates.');
  let maxResidual: number | null = null;
  let maxInverseSteps = 0, linearFit = 0, fitInversions = 0, linearDraws = 0;
  let center = initial;
  let gradientEvaluations = 0, iterations = 0, optimizerSteps = 0;
  let maxCgSteps = 0, maxCgResidual = 0, meanShift = Infinity;
  function check() {
    if (options.isCancelled?.()) throw new Error('cancelled');
  }
  check();
  // The opt-in approximation uses the full free-coordinate posterior.
  // Its curvature already includes the prior and the chart Jacobian.
  const first = response?.(center);
  const secants: Pair[] = [];
  let stalledSearches = 0, stableUpdates = 0;
  let stopReason = 'limit';
  const evaluate = (x: Float64Array) => {
    check();
    gradientEvaluations++;
    return valueGrad(x);
  };
  function initialFit() {
    // At a mode or on a symmetry axis BFGS can miss entire directions.
    // Probe near the supplied position when learning the initial curvature.
    const probe = initial.map(x => x + 0.1 * gaussianNoise(random));
    const result = evaluate(probe);
    const start = Number.isFinite(result.value) && Number.isFinite(dot(result.grad, result.grad)) ? probe : initial;
    return fitPathfinder(evaluate, start, random, { draws, elboDraws: residualPairs * 2 }, score).best;
  }
  const base = first ? null : initialFit();
  if (base) center = base.mean;
  let recentered = false;
  // Limit both the factor and the rectangular basis sweep on wide models.
  const method = !first ? 'lbfgs' : solver === 'auto' ?
    (d <= 256 && d * first.observations <= 2_000_000 ? 'dense' : 'cg') : solver;
  async function metricAtCenter(gaussian = false, tolerance = cgTolerance) {
    if (!response) return quasiNewtonMetric(base, secants);
    const a = center === initial ? first! : response(center);
    const products = method === 'dense' ? await options.basisBatch?.(a, center) : undefined;
    const metric = metricSampler(a, method, tolerance, cgSteps, products);
    if (!geometric || gaussian) return metric;
    const invert = geometricInverse(center, a, metric.solve, check, options.linearFallback);
    function inverse(z: Float64Array, start: Float64Array, fitting: boolean) {
      const { delta, rms, steps } = invert(z, start);
      if (fitting) fitInversions++;
      if (rms !== null) maxResidual = Math.max(maxResidual ?? 0, rms);
      else if (fitting) linearFit++;
      else linearDraws++;
      maxInverseSteps = Math.max(maxInverseSteps, steps);
      return delta;
    }
    return {
      ...metric,
      pair() {
        const { rhs, delta } = metric.excitation(random);
        // Opposite excitations generally have asymmetric inverses.
        return [inverse(rhs.map((v: number) => -v), delta.map((v: number) => -v), true), inverse(rhs, delta, true)];
      },
      draw() {
        const { rhs, delta } = metric.excitation(random);
        return inverse(rhs, delta, false);
      },
    };
  }
  function record(stats?: { maxSteps: number; maxResidual: number }) {
    if (!stats) return;
    maxCgSteps = Math.max(maxCgSteps, stats.maxSteps);
    maxCgResidual = Math.max(maxCgResidual, stats.maxResidual);
  }

  while (iterations < mgviSteps) {
    const step = iterations;
    check();
    // Start the curved inverse near the posterior, using two linear fits.
    const warm = geometric && step < Math.min(2, mgviSteps - 1);
    const metric = await metricAtCenter(warm);
    // Freeze residuals throughout each mean fit. Under translation the entropy
    // stays constant. Use a larger batch in the second half of long fits.
    const batch = step >= 6 ? 2 * residualPairs : residualPairs;
    const residuals: Float64Array[] = [];
    for (let i = 0; i < batch; i++) {
      if (geometric && !warm) residuals.push(...metric.pair());
      else {
        const delta: Float64Array = metric.draw(random);
        residuals.push(delta.map(v => -v), delta);
      }
    }
    async function objective(position: Float64Array) {
      check();
      const trialAt = (delta: Float64Array) => {
        const trial = position.slice();
        addScaled(trial, delta, 1);
        return trial;
      };
      // The order of the floating-point sums and of rejected proposals
      // must be independent of how the workers partition the residuals.
      const batch = options.gradientBatch && await options.gradientBatch(residuals.map(trialAt));
      let value = 0;
      const grad = new Float64Array(d);
      for (let i = 0; i < residuals.length; i++) {
        const result = batch?.[i] ?? evaluate(trialAt(residuals[i]));
        if (batch?.[i]) gradientEvaluations++;
        value += result.value / residuals.length;
        addScaled(grad, result.grad, 1 / residuals.length);
      }
      return { value, grad };
    }
    const history: Pair[] = [];
    let point = { position: center, ...await objective(center) };
    if (!Number.isFinite(point.value) || !Number.isFinite(dot(point.grad, point.grad))) {
      // The first local metric can miss directions identified further
      // along the posterior. Recompute it at a Pathfinder start once.
      if (first && !step && !recentered) {
        center = fitPathfinder(evaluate, initial, random, { draws, elboDraws: 2 * residualPairs }, score).best.mean;
        recentered = true;
        continue;
      }
      throw new Error('MGVI needs finite posterior scores and gradients at its residual pairs. Check the initial point and prior support.');
    }
    let stalled = false;
    for (let i = 0; i < meanSteps; i++) {
      const direction = searchDirection(point.grad, history, metric.solve);
      const ascent = dot(point.grad, direction);
      if (ascent >= 0 && ascent < 1e-10 * d) break;
      // Take a full Newton trial for the initial fit. After resampling,
      // start locally when a residual pair produces a very large gradient.
      if (step > 0 && ascent > d) {
        const scale = Math.sqrt(d / ascent);
        for (let j = 0; j < d; j++) direction[j] *= scale;
      }
      const next = await lineSearchAsync(objective, point, direction);
      if (!next) {
        // Keep accepted steps and refresh the batch before trying again.
        stalled = true;
        stalledSearches++;
        break;
      }
      // Only compare gradients of the same sampled objective. The new
      // secants enter the covariance at the next outer update.
      const { pair, yy } = updateHistory(point, next, history, 6);
      if (base && pair.sy > 1e-12 * yy) appendPair(secants, pair, 6);
      point = next;
      optimizerSteps++;
    }
    // RMS movement in units of the local posterior, ||dm||²_M / dimension.
    const change = point.position.map((x, i) => x - center[i]);
    meanShift = Math.sqrt(metric.squaredNorm(change) / d);
    // Average the free-coordinate fits. After a stalled Fisher search, keep
    // subsequent shifts within one RMS prior standard deviation. The local
    // posterior scale can be orders of magnitude smaller for precise data.
    const rms = Math.sqrt(dot(change, change) / d);
    const fraction = base ? 1 / (step + 1)
      : Math.min(stalled ? 0.5 : 1, stalledSearches && rms > 1 ? 1 / rms : 1);
    center = center.map((v, i) => v + change[i] * fraction);
    iterations++;
    record(metric.stats?.());
    await options.onProgress?.({ phase: 'approximation', iteration: step + 1, total: mgviSteps + 1 });
    // Check the full proposal before averaging. A small damping factor or
    // a failed search must never count as a stationary fit.
    stableUpdates = !warm && !stalled && meanShift < meanTolerance ? stableUpdates + 1 : 0;
    if (stableUpdates >= 2) {
      stopReason = 'stable';
      break;
    }
    stopReason = stalled ? 'stalled' : 'limit';
  }
  if (!optimizerSteps && stalledSearches === iterations) {
    throw new Error('MGVI could not improve its sampled objective. Check the initial point.');
  }
  // Recompute the covariance at the fitted center. Return fresh independent
  // draws, never the paired residuals used to fit the approximation.
  // A nonlinear inverse may have several roots. For importance sampling use
  // a fresh Gaussian at the fitted center, whose proposal density is known.
  // A loose adaptive CG solve changes the proposal law. Always solve to
  // at least the default accuracy when evaluating its Gaussian density.
  const final = await metricAtCenter(!!options.importance, options.importance ? Math.min(1e-6, cgTolerance) : cgTolerance);
  const logQ = options.importance ? new Float64Array(draws) : null;
  const samples = [];
  for (let i = 0; i < draws; i++) {
    check();
    const draw = final.draw(random);
    // The log determinant is constant across this fit's draws.
    if (logQ) logQ[i] = -0.5 * final.squaredNorm(draw);
    addScaled(draw, center, 1);
    samples.push(draw);
    if ((i + 1) % 16 === 0 || i + 1 === draws) {
      await options.onProgress?.({ phase: 'approximation', iteration: mgviSteps + (i + 1) / draws, total: mgviSteps + 1 });
    }
  }
  record(final.stats?.());
  const corrected = logQ && importanceResample(samples, logQ, (q: Float64Array) => {
    check();
    return score ? score(q) : evaluate(q).value;
  }, random, options.retainDraws);
  return {
    draws: corrected?.draws ?? samples,
    logWeights: corrected?.logWeights,
    diagnostics: { ...corrected?.diagnostics, approximate: true, iterations, residualPairs, optimizerSteps, gradientEvaluations,
      meanShift, meanTolerance, stopReason, solver: method, maxCgSteps, maxCgResidual, stoppedEarly: iterations < mgviSteps,
      ...(geometric ? { maxResidual, maxInverseSteps, localGeometry: first?.geometry?.local,
        ...(options.linearFallback ? { linearFit, fitInversions, linearDraws } : {}) } : {}),
      stalledSearches, ...(recentered ? { recentered } : {}) },
  };
}

module.exports = { sampleMgvi };
