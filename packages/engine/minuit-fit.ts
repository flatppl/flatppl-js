'use strict';

import type { Contour, Curve, MinuitOptions, Mode, Problem } from './fit-types';
import type { Minuit as Minimizer } from '@flatppl/minuit' with { 'resolution-mode': 'import' };
const { Minuit }: { Minuit: typeof Minimizer } = require('@flatppl/minuit');
const { probit } = require('./inverse-cdf.ts');

/** The prepared model already scores a density in the requested coordinates.
 * Minuit minimizes the negative log density. Its bounds change the search
 * coordinates only. One standard error corresponds to a rise of 1/2. */
function minuitFit(problem: Problem, score: (q: Float64Array) => number, options: MinuitOptions) {
  const { initial, lower, upper } = problem;
  const { method, strategy, steps, tolerance, maxCalls } = options;
  const fit = new Minuit({
    initial, strategy, tolerance, maxCalls, errordef: 0.5,
    steps: steps?.map((step, i) => step ?? Math.min(
      .1 * (Math.abs(initial[i]) || 1), .1 * (upper[i] - lower[i]))),
    limits: Array.from(initial, (_, i) => [lower[i], upper[i]] as const),
    objective: q => -score(q),
    gradient: options.numerical || method === 'simplex' ? undefined
      : q => Float64Array.from(problem.valueGrad(q).grad, g => -g),
  });
  if (options.scan) {
    for (let i = 0; i < initial.length; i++) if (lower[i] < upper[i]) fit.scan(i);
  }
  const b = method === 'simplex' ? fit.simplex() : method === 'minimize' ? fit.minimize() : fit.migrad();
  const mode: Mode = { position: b.position, value: -b.value, status: b.status,
    converged: b.valid, iterations: b.iterations, evaluations: b.calls + b.gradients };
  const diagnostics = { method, criterion: b.criterion, edm: b.edm, goal: b.goal, quality: b.quality,
    atLimit: b.atLimit, calls: b.calls, gradients: b.gradients };

  function hesse() {
    // A final accurate MIGRAD matrix already came from HESSE.
    const h = b.quality === 'accurate' ? b : fit.hesse();
    diagnostics.quality = h.quality;
    if (!h.valid) throw new Error(h.quality === 'forced'
      ? 'HESSE found non-positive curvature. The errors are unavailable.'
      : 'HESSE could not estimate the covariance.');
    const errors = Array.from(h.errors, (e, i) => lower[i] < upper[i] ? e : NaN);
    return { errors, covariance: h.covariance, correlation: fit.correlation() };
  }

  /** MINOS solves the two endpoints. Display intermediate ordinates from
   * constrained refits, including the fitted point itself. */
  function profile(index: number, mass: number): Curve {
    const rise = 0.5 * probit((1 - mass) / 2) ** 2;
    const { lower: l, upper: u } = fit.minos(index, rise);
    if (!l.valid) throw new Error('MINOS stopped at the lower endpoint (' + l.status + ').');
    if (!u.valid) throw new Error('MINOS stopped at the upper endpoint (' + u.status + ').');
    const lo = l.position[index], hi = u.position[index], center = b.position[index];
    function half(end: number) {
      if (end === center) return { x: [], y: [] };
      const x = Array.from({ length: 9 }, (_, i) => center + (i + 1) * (end - center) / 10);
      return { x, y: fit.profile(index, x).map(f => 2 * (f - b.value)) };
    }
    const a = half(lo), c = half(hi);
    return { x: [lo, ...a.x.reverse(), center, ...c.x, hi],
      y: [2 * (l.value - b.value), ...a.y.reverse(), 0, ...c.y, 2 * (u.value - b.value)],
      lower: lo, upper: hi, note: l.status === 'limit' || u.status === 'limit'
        ? 'The interval reaches a parameter bound.' : undefined };
  }

  function contour(i: number, j: number, mass: number): Contour {
    const limit = -2 * Math.log1p(-mass);
    const c = fit.contour(i, j, limit / 2, 32);
    if (!c.valid) throw new Error('Minuit could not close the contour (' + c.status + ').');
    return { mass, limit, points: [...c.points, c.points[0]] };
  }

  /** Profile grids start each conditional fit from a nearby solution.
   * SCAN only initializes the joint fit. Keep the chosen Minuit method,
   * gradients and stopping criteria for every nuisance fit. */
  function refit(fixed: Problem): Mode {
    return minuitFit(fixed, score, { ...options, scan: false }).mode;
  }

  return { mode, diagnostics, hesse, profile, contour, refit };
}

module.exports = { minuitFit };
