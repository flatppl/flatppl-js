'use strict';

// Metric Gaussian variational inference, Knollmüller & Enßlin (2019),
// Algorithm 1. https://arxiv.org/abs/1901.11033
import type { Pair, Response, ValueGrad } from './gradient-types';
const { metricSampler } = require('./fisher.ts');
const { dot, addScaled, searchDirection, lineSearch, updateHistory } = require('./lbfgs.ts');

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

async function sampleMgvi(valueGrad: ValueGrad, response: (x: Float64Array) => Response,
  initial: Float64Array, random: () => number, options: Options) {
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
  const first = response(center);
  // Limit both the factor and the rectangular basis sweep on wide models.
  const method = solver === 'auto' ?
    (d <= 256 && d * first.observations <= 2_000_000 ? 'dense' : 'cg') : solver;
  function record(stats: { maxSteps: number; maxResidual: number }) {
    maxCgSteps = Math.max(maxCgSteps, stats.maxSteps);
    maxCgResidual = Math.max(maxCgResidual, stats.maxResidual);
  }

  for (let step = 0; step < mgviSteps; step++) {
    check();
    const a = step ? response(center) : first;
    const metric = metricSampler(a, method, cgTolerance, cgSteps);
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
          const result = valueGrad(trial);
          gradientEvaluations++;
          value += result.value / (2 * residualPairs);
          addScaled(grad, result.grad, 1 / (2 * residualPairs));
        }
      }
      return { value, grad };
    }
    const history: Pair[] = [];
    let point = { position: center, ...objective(center) };
    if (!Number.isFinite(point.value) || !point.grad.every(Number.isFinite)) {
      throw new Error('MGVI needs finite posterior scores and gradients at its residual pairs. Check the initial point and prior support.');
    }
    for (let i = 0; i < meanSteps; i++) {
      const direction = searchDirection(point.grad, history, metric.solve);
      const ascent = dot(point.grad, direction);
      if (ascent >= 0 && ascent < 1e-10 * d) break;
      const next = lineSearch(objective, point, direction);
      if (!next) throw new Error('MGVI could not improve its sampled objective. Check the initial point.');
      updateHistory(point, next, history, 6);
      point = next;
      optimizerSteps++;
    }
    // RMS movement in units of the local posterior, ||dm||²_M / dimension.
    const change = point.position.map((x, i) => x - center[i]);
    const projected = a.forward(change);
    meanShift = Math.sqrt((dot(change, change) + dot(projected, projected)) / d);
    center = point.position;
    iterations++;
    record(metric.stats());
    await options.onProgress?.({ phase: 'approximation', iteration: step + 1, total: mgviSteps + 1 });
    if (meanShift < 1e-4) break;
  }
  // Recompute the covariance at the fitted center. Return fresh independent
  // draws, never the paired residuals used to fit the approximation.
  const final = metricSampler(response(center), method, cgTolerance, cgSteps);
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
  record(final.stats());
  return {
    draws: samples,
    diagnostics: { approximate: true, iterations, residualPairs, optimizerSteps, gradientEvaluations,
      meanShift, solver: method, maxCgSteps, maxCgResidual, stoppedEarly: iterations < mgviSteps },
  };
}

module.exports = { sampleMgvi };
