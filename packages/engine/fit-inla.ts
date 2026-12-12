'use strict';

import type { Curvature, Curve, Mode, Problem } from './fit-types';
const { marginal, normalizedCurve } = require('./fit-marginal.ts');
const { maximize, curvature } = require('./fit-mode.ts');
const { transformFor } = require('./transforms.ts');
const { cholesky } = require('./smc-sample.ts');
const { numericalQuantile } = require('./inverse-cdf.ts');
const erfc = require('@stdlib/math-base-special-erfc');

/**
 * Integrated nested Laplace approximation, Gaussian conditional marginals
 * (Rue, Martino & Chopin, 2009, equations 3–5). Each knot in hyperparameter
 * space has its own field mode and conditional precision.
 */
function inla(problem: Problem, mode: Mode, index: number, mass: number, gaussian: number[]): Curve {
  const field = new Set(gaussian);
  const free = Array.from(problem.lower.keys()).filter(i => problem.lower[i] < problem.upper[i]);
  const hyper = free.filter(i => !field.has(i));
  if (!(mass > 0 && mass < 1)) throw new Error('Interval probability must be between zero and one.');
  if (!free.includes(index)) throw new Error('Select a free parameter for the interval.');
  if (hyper.length === free.length) throw new Error('INLA needs a free Gaussian field.');
  if (!hyper.length) {
    if (!mode.converged) throw new Error(mode.status);
    const info = curvature(problem, mode.position);
    return mixtureCurve([{ ...component(index, mode.position, info), weight: 1 }], mass);
  }
  // With a single hyperparameter the adaptive scalar rule can resolve even
  // a narrow field conditional. A funnel may have no joint MAP at all.
  if (hyper.length > 1 || !mode.converged) return joint(problem, hyper, index, mass);
  if (index === hyper[0]) return marginal(problem, mode, index, mass);

  const components = new Map<number, { mean: number; sd: number; weight: number }>();
  const grid: Curve = marginal(problem, mode, hyper[0], mass, (x: number, position: Float64Array, info: Curvature) => {
    const part = { ...component(index, position, info), weight: 0 };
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
  return mixtureCurve(Array.from(components.values()).filter(c => c.weight > 0), mass);
}

function component(index: number, position: Float64Array, info: Curvature) {
  const j = info.free.indexOf(index);
  return { mean: position[index], sd: Math.sqrt(info.covariance[j * info.free.length + j]) };
}

/** Invert the mixture CDF, since averaging conditional intervals loses between-mode variance. */
function mixtureCurve(mixture: { mean: number; sd: number; weight: number }[], mass: number): Curve {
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


/** The field is Gaussian conditional on the hyperparameters. Refit only that
 * field. Its Laplace volume can move the hyperparameter mode far from the
 * joint MAP, so find and scale the integration grid on the marginal itself. */
function joint(problem: Problem, hyper: number[], index: number, mass: number): Curve {
  const d = hyper.length;
  // Put a requested hyperparameter first so a lower triangular map lets us
  // integrate the other coordinates on slices at a fixed value of that one.
  const selected = hyper.indexOf(index);
  if (selected > 0) hyper.unshift(...hyper.splice(selected, 1));
  const charts = hyper.map(i => {
    const a = problem.lower[i], b = problem.upper[i];
    if (Number.isFinite(a)) return transformFor(Number.isFinite(b)
      ? { kind: 'interval', a, b } : { kind: 'greaterThan', lo: a });
    return transformFor(Number.isFinite(b) ? { kind: 'lessThan', hi: b } : { kind: 'real' });
  });
  const start = Float64Array.from(hyper, (i, j) => {
    const x = problem.initial[i];
    return x > problem.lower[i] && x < problem.upper[i] ? charts[j].unconstrain(x) : 0;
  });
  const fixed = { ...problem, lower: problem.lower.slice(), upper: problem.upper.slice() };
  function evaluate(q: Float64Array, field = false, knot = false) {
    const initial = problem.initial.slice();
    let volume = 0;
    for (let j = 0; j < d; j++) {
      const i = hyper[j];
      initial[i] = fixed.lower[i] = fixed.upper[i] = charts[j].constrain(q[j]);
      volume += charts[j].logDetJ(q[j]);
    }
    const fit: Mode = maximize({ ...fixed, initial });
    // A prior can have zero numerical density at a remote grid point.
    if (knot && fit.value === -Infinity) return;
    if (!fit.converged) throw new Error('INLA field fit failed. ' + fit.status);
    const info: Curvature = curvature(fixed, fit.position, field);
    return { log: fit.value + volume - info.logDet / 2, position: fit.position, info };
  }

  // Differencing the integrated log density includes the change in field
  // curvature. Use wider steps than for a directly available score.
  const h = 1e-3;
  const density: Problem = {
    initial: start, lower: start.map(() => -Infinity), upper: start.map(() => Infinity),
    tolerance: 1e-4,
    valueGrad(q) {
      const trial = q.slice();
      const grad = q.map((x, i) => {
        trial[i] = x + h;
        const right = evaluate(trial)!.log;
        trial[i] = x - h;
        const left = evaluate(trial)!.log;
        trial[i] = x;
        return (right - left) / (2 * h);
      });
      return { value: evaluate(q)!.log, grad };
    },
  };
  const mode: Mode = maximize(density);
  if (!mode.converged) throw new Error('INLA hyperparameter fit failed. ' + mode.status);
  const info: Curvature = curvature(density, mode.position, true, h);
  const L = new Float64Array(d*d);
  if (!cholesky(info.covariance, L, d)) throw new Error('INLA could not scale the hyperparameters.');
  function point(z: Float64Array, field: boolean) {
    const q = mode.position.slice();
    for (let i = 0; i < d; i++) {
      for (let j = 0; j <= i; j++) q[i] += L[i*d + j] * z[j];
    }
    return evaluate(q, field, true);
  }

  if (selected >= 0) {
    const knots = nodes(d - 1, 256, true);
    return hyperCurve(x => {
      let sum = -Infinity;
      for (const { z, logWeight } of knots) {
        z[0] = x;
        const sample = point(z, false);
        if (!sample) continue;
        const log = sample.log + logWeight;
        sum = Math.max(sum, log) + Math.log1p(Math.exp(-Math.abs(sum - log)));
      }
      return sum;
    }, mass, mode.position[0], L[0], charts[0]);
  }

  let peak = -Infinity;
  const parts = [];
  for (const { z, logWeight } of nodes(d, 4096)) {
    const sample = point(z, true);
    if (!sample) continue;
    const weight = sample.log + logWeight;
    peak = Math.max(peak, weight);
    parts.push({ ...component(index, sample.position, sample.info), weight });
  }
  if (!parts.length) throw new Error('INLA could not resolve the field weights.');
  let total = 0;
  for (const part of parts) {
    part.weight = Math.exp(part.weight - peak);
    total += part.weight;
  }
  for (const part of parts) part.weight /= total;
  return mixtureCurve(parts, mass);
}

/** A sinh grid covers broad conditional tails in low dimensions. For larger
 * grids use mirrored Halton points with a Student t(2) change of variables
 * to avoid exponential cost. For slices reserve z[0]. */
function nodes(d: number, count: number, slice = false) {
  const out: { z: Float64Array; logWeight: number }[] = [];
  if (!d) return [{ z: new Float64Array(1), logWeight: 0 }];
  if (d === 1 || (d === 2 && !slice)) {
    // Stretch a midpoint grid into both tails. Only the cosh Jacobian
    // varies across the equal-width panels.
    const axis = Array.from({ length: 64 }, (_, i) => (i - 31.5) * 4.6 / 32);
    for (const t of axis) {
      const z = Math.sinh(t), logWeight = Math.log(Math.cosh(t));
      if (d === 1) out.push({ z: slice ? Float64Array.of(0, z) : Float64Array.of(z), logWeight });
      else for (const u of axis) out.push({
        z: Float64Array.of(z, Math.sinh(u)), logWeight: logWeight + Math.log(Math.cosh(u)),
      });
    }
    return out;
  }
  const primes: number[] = [];
  for (let p = 2; primes.length < d; p++) {
    if (primes.every(prime => p % prime !== 0)) primes.push(p);
  }
  for (let i = 1; i <= count/2; i++) {
    let logWeight = 0;
    const z = new Float64Array(d + Number(slice));
    for (let j = 0; j < d; j++) {
      const base = primes[j];
      let u = 0;
      for (let k = i, f = 1/base; k; k = Math.floor(k/base), f /= base) u += k % base * f;
      logWeight -= 1.5 * Math.log(u * (1 - u));
      z[j + Number(slice)] = (2 * u - 1) / Math.sqrt(2 * u * (1 - u));
    }
    out.push({ z, logWeight }, { z: z.map(x => -x), logWeight });
  }
  return out;
}

/** Integrate on the standardized axis. The other coordinates use the same
 * quadrature at every slice. Convert the density and endpoints back to the
 * original measure, reversing decreasing charts. */
function hyperCurve(logDensity: (x: number) => number, mass: number, center: number, scale: number,
                    chart: { constrain(x: number): number; logDetJ(x: number): number }): Curve {
  const mid = { x: 0, log: logDensity(0) }, tail = (1 - mass) / 2;
  function side(sign: number) {
    const points = [];
    for (let i = 1; i <= 512; i++) {
      const x = sign * i / 4, log = logDensity(x);
      points.push({ x, log });
      if (i % 2 === 0 && log < mid.log + Math.log(1e-6 * tail)) return points;
    }
    throw new Error('INLA could not resolve the hyperparameter tail.');
  }
  const curve: Curve = normalizedCurve(side(-1).reverse().concat(mid, side(1)), tail);
  const original = (x: number) => chart.constrain(center + scale*x);
  const x = curve.x.map(original);
  const y = curve.y.map((v, i) => v / (scale * Math.exp(chart.logDetJ(center + scale*curve.x[i]))));
  const lo = original(curve.lower), hi = original(curve.upper);
  return lo < hi ? { x, y, lower: lo, upper: hi } : { x: x.reverse(), y: y.reverse(), lower: hi, upper: lo };
}

module.exports = { inla };
