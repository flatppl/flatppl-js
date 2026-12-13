'use strict';

const { _choleskyValue } = require('./sampler-linalg.ts');
const { choleskySolve } = require('./ext-linalg-solves.ts');
const { solveFisherTranspose } = require('./gradient-mcmc.ts');
const { gaussianNoise } = require('./mcmc-driver.ts');
const { dot, addScaled } = require('./lbfgs.ts');
const { integral } = require('./scalar-quadrature.ts');

import type { Response } from './gradient-types';
type Vector = Float64Array;

/** Expected information in the shape of NegativeBinomial2(mu, psi).
 * For q = mu/(mu+psi), summing the expected trigamma difference gives
 * sum_{k>=2} B(k, psi) q^k/k. All terms are positive, including near Poisson. */
function dispersionInformation(mu: number, psi: number): number {
  if (!(mu >= 0 && psi > 0) || !Number.isFinite(mu) || !Number.isFinite(psi)) return NaN;
  const ratio = mu / psi, q = mu / (mu + psi);
  if (q < 0.9 || psi >= 9) {
    let term = q * q / (2 * psi * (psi + 1)), sum = term;
    // Bound the remaining terms by a geometric tail or by summing the Beta integrals.
    for (let k = 2; term * Math.min(ratio, psi > 1 ? k / (psi - 1) : Infinity) > 1e-12 * sum; k++) {
      term *= q * k * k / ((k + 1) * (psi + k));
      sum += term;
    }
    return sum;
  }
  // For a heavy tail use the same series under the Beta integral, with
  // t = 1 - exp(-x). Beyond the cutoff the bracket tends to log(1+mu/psi) - q.
  const limit = Math.log1p(ratio);
  const end = Math.min(limit + 36, 42 / psi);
  return integral((x: number) => {
    const t = -Math.expm1(-x);
    const log = x - Math.log1p(Math.exp(x - limit) * t);
    return Math.exp(-psi * x) * (log / t - q);
  }, 0, end, 1, 1e-11) + (limit - q) * Math.exp(-psi * end) / psi;
}

/** The last two blocks hold mu and psi for each free dispersion response. */
function fisherWeights(values: Vector, count = 0): Vector {
  if (!count) return values;
  const end = values.length - count;
  const scales = values.slice(0, end);
  for (let i = end - count; i < end; i++) {
    scales[i] = Math.sqrt(dispersionInformation(values[i], values[i + count]));
  }
  return scales;
}

/** A contiguous batch of rows or columns of A = sqrt(F) J.
 * Only the products are independent. The fit accumulates them in basis order. */
function fisherProducts(a: Response, start: number, end: number) {
  const { dimension: d, observations: n } = a;
  const basis = new Float64Array(Math.min(n, d));
  const result = [];
  for (let k = start; k < end; k++) {
    basis[k] = 1;
    result.push(n <= d ? a.transpose(basis) : a.forward(basis));
    basis[k] = 0;
  }
  return result;
}

/** For A = sqrt(F) J, factor M = I + AᵀA using the cheaper basis sweep. */
function fisherFactor(a: Response, products?: Vector[]): Vector {
  const { dimension: d, observations: n } = a;
  const precision = new Float64Array(d * d);
  for (let i = 0; i < d; i++) precision[i * d + i] = 1;
  const basis = new Float64Array(Math.min(n, d));
  if (n <= d) {
    for (let k = 0; k < n; k++) {
      basis[k] = 1;
      const row = products ? products[k] : a.transpose(basis);
      basis[k] = 0;
      for (let i = 0; i < d; i++) {
        for (let j = 0; j <= i; j++) precision[i * d + j] += row[i] * row[j];
      }
    }
  } else {
    const columns = [];
    for (let i = 0; i < d; i++) {
      basis[i] = 1;
      const column = products ? products[i] : a.forward(basis);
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

function metricSampler(a: Response, solver: 'dense' | 'cg', tolerance: number, limit: number, products?: Vector[]) {
  const { dimension: d, observations: n } = a;
  const factor = solver === 'dense' ? fisherFactor(a, products) : null;
  let maxSteps = 0, maxResidual = 0;
  function solve(rhs: Vector): Vector {
    if (factor) return choleskySolve({ shape: [d, d], data: factor }, { shape: [d], data: rhs }).data;
    const { x, steps, relative } = conjugateGradient(a, rhs, tolerance, limit);
    maxSteps = Math.max(maxSteps, steps);
    maxResidual = Math.max(maxResidual, relative);
    return x;
  }
  // Keep the original N(0,M) right-hand side for the nonlinear geoVI solve.
  function excitation(random: () => number) {
    const noise = () => gaussianNoise(random);
    const rhs = Float64Array.from({ length: d }, noise);
    if (factor) {
      const delta = solveFisherTranspose(factor, rhs);
      for (let i = d - 1; i >= 0; i--) {
        let v = 0;
        for (let j = 0; j <= i; j++) v += factor[i * d + j] * rhs[j];
        rhs[i] = v;
      }
      return { rhs, delta };
    }
    addScaled(rhs, a.transpose(Float64Array.from({ length: n }, noise)), 1);
    return { rhs, delta: solve(rhs) };
  }
  function draw(random: () => number): Vector {
    if (!factor) return excitation(random).delta;
    return solveFisherTranspose(factor, Float64Array.from({ length: d }, () => gaussianNoise(random)));
  }
  function squaredNorm(x: Vector) {
    const projected = a.forward(x);
    return dot(x, x) + dot(projected, projected);
  }
  return { solve, draw, excitation, squaredNorm, stats: () => ({ maxSteps, maxResidual }) };
}

module.exports = { fisherProducts, fisherFactor, fisherWeights, metricSampler };
