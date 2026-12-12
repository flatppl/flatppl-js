'use strict';

import type { Curvature, Curve, Mode, Problem } from './fit-types';
const { marginal } = require('./fit-marginal.ts');
const { numericalQuantile } = require('./inverse-cdf.ts');
const erfc = require('@stdlib/math-base-special-erfc');

/**
 * Integrated nested Laplace approximation, Gaussian conditional marginals
 * (Rue, Martino & Chopin, 2009, equations 3–5). Integrate one hyperparameter
 * by quadrature. Each knot has its own field mode and conditional precision.
 */
function inla(problem: Problem, mode: Mode, index: number, mass: number, gaussian: number[]): Curve {
  const field = new Set(gaussian);
  const free = Array.from(problem.lower.keys()).filter(i => problem.lower[i] < problem.upper[i]);
  const hyper = free.filter(i => !field.has(i));
  if (hyper.length !== 1 || free.length < 2 || !free.includes(index)) {
    throw new Error('INLA needs a free Gaussian field and one free hyperparameter. Fix additional hyperparameters or use nested Laplace.');
  }
  if (index === hyper[0]) return marginal(problem, mode, index, mass);

  const components = new Map<number, { mean: number; sd: number; weight: number }>();
  const grid: Curve = marginal(problem, mode, hyper[0], mass, (x: number, position: Float64Array, info: Curvature) => {
    const j = info.free.indexOf(index);
    const sd = Math.sqrt(info.covariance[j * info.free.length + j]);
    const part = { mean: position[index], sd, weight: 0 };
    components.set(x, part);
    return part;
  });
  // Reuse the normalized hyperparameter density on the adaptive Simpson
  // grid. A shared endpoint receives a contribution from each adjacent panel.
  for (let i = 0; i + 2 < grid.x.length; i += 2) {
    const h = (grid.x[i + 2] - grid.x[i]) / 6;
    for (let k = i; k <= i + 2; k++) {
      if (grid.y[k] > 0) components.get(grid.x[k])!.weight += grid.y[k] * h * (k === i + 1 ? 4 : 1);
    }
  }
  const mixture = Array.from(components.values()).filter(c => c.weight > 0);
  const cdf = (x: number) => mixture.reduce((s, c) =>
    s + c.weight * 0.5 * erfc((c.mean - x) / (Math.SQRT2 * c.sd)), 0);
  const density = (x: number) => mixture.reduce((s, c) =>
    s + c.weight * Math.exp(-0.5 * ((x - c.mean) / c.sd) ** 2) / c.sd, 0) / Math.sqrt(2 * Math.PI);
  const quantile = (p: number) => numericalQuantile(cdf, p, -Infinity, Infinity);
  const tail = (1 - mass) / 2;
  const lower = quantile(tail), upper = quantile(1 - tail);
  const a = quantile(Math.min(0.001, tail)), b = quantile(Math.max(0.999, 1 - tail));
  const x = Array.from({ length: 201 }, (_, i) => a + (b - a) * i / 200);
  return { x, y: x.map(density), lower, upper };
}

module.exports = { inla };
