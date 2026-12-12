'use strict';

const { _choleskyValue } = require('./sampler-linalg.ts');
const { choleskySolve } = require('./ext-linalg-solves.ts');
const { solveFisherTranspose } = require('./gradient-mcmc.ts');
const { gaussianNoise } = require('./mcmc-driver.ts');
const { dot, addScaled } = require('./lbfgs.ts');

import type { Response } from './gradient-types';
type Vector = Float64Array;

/** For A = sqrt(F) J, factor M = I + AᵀA using the cheaper basis sweep. */
function fisherFactor(a: Response): Vector {
  const { dimension: d, observations: n } = a;
  const precision = new Float64Array(d * d);
  for (let i = 0; i < d; i++) precision[i * d + i] = 1;
  const basis = new Float64Array(Math.min(n, d));
  if (n <= d) {
    for (let k = 0; k < n; k++) {
      basis[k] = 1;
      const row = a.transpose(basis);
      basis[k] = 0;
      for (let i = 0; i < d; i++) {
        for (let j = 0; j <= i; j++) precision[i * d + j] += row[i] * row[j];
      }
    }
  } else {
    const columns = [];
    for (let i = 0; i < d; i++) {
      basis[i] = 1;
      const column = a.forward(basis);
      basis[i] = 0;
      columns.push(column);
      for (let j = 0; j <= i; j++) precision[i * d + j] += dot(column, columns[j]);
    }
  }
  const { data } = _choleskyValue({ shape: [d, d], data: precision });
  if (!data.every(Number.isFinite)) throw new Error('Fisher factor must be finite.');
  return data;
}

function apply(a: Response, v: Vector) {
  const result = a.transpose(a.forward(v));
  addScaled(result, v, 1);
  return result;
}

/** CG in prior coordinates. Check the true residual before accepting a solve. */
function conjugateGradient(a: Response, b: Vector, tolerance: number, limit: number) {
  const x = new Float64Array(b.length);
  const r = b.slice(), p = r.slice();
  let rr = dot(r, r);
  // M >= I, so ||error||_M <= ||residual||. A very precise observation
  // must not let a large RHS mask lost variance in weakly measured axes.
  const goal = Math.min(rr, b.length) * tolerance * tolerance;
  if (rr === 0) return { x, steps: 0, relative: 0 };
  for (let step = 1; step <= limit; step++) {
    const mp = apply(a, p);
    const alpha = rr / dot(p, mp);
    if (!Number.isFinite(alpha) || alpha <= 0) break;
    addScaled(x, p, alpha);
    addScaled(r, mp, -alpha);
    const next = dot(r, r);
    if (next <= goal) {
      r.set(b);
      addScaled(r, apply(a, x), -1);
      rr = dot(r, r);
      if (rr <= goal) return { x, steps: step, relative: Math.sqrt(rr / dot(b, b)) };
      p.set(r);
    } else {
      const beta = next / rr;
      for (let j = 0; j < b.length; j++) p[j] = r[j] + beta * p[j];
      rr = next;
    }
  }
  throw new Error('The Fisher solve did not converge. Increase the CG step limit or choose dense Cholesky.');
}

function metricSampler(a: Response, solver: 'dense' | 'cg', tolerance: number, limit: number) {
  const { dimension: d, observations: n } = a;
  const factor = solver === 'dense' ? fisherFactor(a) : null;
  let maxSteps = 0, maxResidual = 0;
  function solve(rhs: Vector): Vector {
    if (factor) return choleskySolve({ shape: [d, d], data: factor }, { shape: [d], data: rhs }).data;
    const { x, steps, relative } = conjugateGradient(a, rhs, tolerance, limit);
    maxSteps = Math.max(maxSteps, steps);
    maxResidual = Math.max(maxResidual, relative);
    return x;
  }
  function draw(random: () => number): Vector {
    const noise = () => gaussianNoise(random);
    const rhs = Float64Array.from({ length: d }, noise);
    if (factor) return solveFisherTranspose(factor, rhs);
    // Cov(eta + Aᵀ epsilon) = M, hence Cov(M⁻¹ (eta + Aᵀ epsilon)) = M⁻¹.
    addScaled(rhs, a.transpose(Float64Array.from({ length: n }, noise)), 1);
    return solve(rhs);
  }
  return { solve, draw, stats: () => ({ maxSteps, maxResidual }) };
}

module.exports = { fisherFactor, metricSampler };
