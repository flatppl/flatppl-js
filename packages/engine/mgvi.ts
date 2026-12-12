'use strict';

// Metric Gaussian variational inference, Knollmüller & Enßlin (2019),
// Algorithm 1. https://arxiv.org/abs/1901.11033
import type { Pair, Response, ValueGrad } from './gradient-types';
const { metricSampler } = require('./fisher.ts');
const { fitPathfinder, quasiNewtonMetric } = require('./pathfinder.ts');
const { gaussianNoise } = require('./mcmc-driver.ts');
const { dot, addScaled, searchDirection, lineSearch, updateHistory, appendPair } = require('./lbfgs.ts');

type Options = {
  draws: number;
  mgviSteps?: number;
  residualPairs?: number;
  meanSteps?: number;
  solver?: 'auto' | 'dense' | 'cg';
  cgTolerance?: number;
  cgSteps?: number;
  isCancelled?: () => boolean;
  onProgress?: (p: { phase: string; iteration: number; total: number }) => void | Promise<void>;
};

async function sampleMgvi(valueGrad: ValueGrad, response: ((x: Float64Array) => Response) | null,
  initial: Float64Array, random: () => number, options: Options, score?: (x: Float64Array) => number) {
  const d = initial.length;
  const { draws, mgviSteps = 6, residualPairs = 4, meanSteps = 8,
    solver = 'auto', cgTolerance = 1e-6, cgSteps = 200 } = options;
  for (const [name, count] of Object.entries({ draws, mgviSteps, residualPairs, meanSteps, cgSteps })) {
    if (!Number.isSafeInteger(count) || count < 1) throw new Error('MGVI ' + name + ' must be a positive integer.');
  }
  if (!(cgTolerance > 0 && cgTolerance < 1)) throw new Error('MGVI needs a relative CG tolerance between zero and one.');
  if (!['auto', 'dense', 'cg'].includes(solver)) throw new Error('MGVI solver must be auto, dense or cg.');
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
  let stalledSearches = 0;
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
  function metricAtCenter() {
    if (!response) return quasiNewtonMetric(base, secants);
    return metricSampler(center === initial ? first : response(center), method, cgTolerance, cgSteps);
  }
  function record(stats?: { maxSteps: number; maxResidual: number }) {
    if (!stats) return;
    maxCgSteps = Math.max(maxCgSteps, stats.maxSteps);
    maxCgResidual = Math.max(maxCgResidual, stats.maxResidual);
  }

  while (iterations < mgviSteps) {
    const step = iterations;
    check();
    const metric = metricAtCenter();
    // Keep these pairs fixed throughout the line searches. The Gaussian
    // entropy is constant in the mean for this fixed covariance.
    const pairs = Array.from({ length: residualPairs }, () => metric.draw(random));
    function objective(position: Float64Array) {
      check();
      let value = 0;
      const grad = new Float64Array(d);
      for (const delta of pairs) {
        for (const sign of [-1, 1]) {
          const trial = position.slice();
          addScaled(trial, delta, sign);
          const result = evaluate(trial);
          value += result.value / (2 * residualPairs);
          addScaled(grad, result.grad, 1 / (2 * residualPairs));
        }
      }
      return { value, grad };
    }
    const history: Pair[] = [];
    let point = { position: center, ...objective(center) };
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
      const next = lineSearch(objective, point, direction);
      if (!next) {
        if (!base) throw new Error('MGVI could not improve its sampled objective. Check the initial point.');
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
    if (base) {
      // Average the fitted means across batches of antithetic residuals.
      center = center.map((v, i) => v + change[i] / (step + 1));
    } else center = point.position;
    iterations++;
    record(metric.stats?.());
    await options.onProgress?.({ phase: 'approximation', iteration: step + 1, total: mgviSteps + 1 });
    if (meanShift < 1e-4 && !stalledSearches) break;
  }
  if (!optimizerSteps && stalledSearches === iterations) {
    throw new Error('MGVI could not improve its sampled objective. Check the initial point.');
  }
  // Recompute the covariance at the fitted center. Return fresh independent
  // draws, never the paired residuals used to fit the approximation.
  const final = metricAtCenter();
  const samples = [];
  for (let i = 0; i < draws; i++) {
    check();
    const draw = final.draw(random);
    addScaled(draw, center, 1);
    samples.push(draw);
    if ((i + 1) % 16 === 0 || i + 1 === draws) {
      await options.onProgress?.({ phase: 'approximation', iteration: mgviSteps + (i + 1) / draws, total: mgviSteps + 1 });
    }
  }
  record(final.stats?.());
  return {
    draws: samples,
    diagnostics: { approximate: true, iterations, residualPairs, optimizerSteps, gradientEvaluations,
      meanShift, solver: method, maxCgSteps, maxCgResidual, stoppedEarly: iterations < mgviSteps,
      ...(base ? { stalledSearches } : {}), ...(recentered ? { recentered } : {}) },
  };
}

module.exports = { sampleMgvi };
