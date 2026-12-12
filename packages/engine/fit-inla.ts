'use strict';

import type { Curvature, Curve, Mode, Problem } from './fit-types';
const { marginal, marginalSampler, normalizedCurve } = require('./fit-marginal.ts');
const { maximize, curvature, fromPrecision, solve } = require('./fit-mode.ts');
const { transformFor } = require('./transforms.ts');
const { cholesky } = require('./smc-sample.ts');
const { numericalQuantile } = require('./inverse-cdf.ts');
const { multinomialResample } = require('./empirical.ts');
const { solveFisherTranspose } = require('./gradient-mcmc.ts');
const { gaussianNoise } = require('./mcmc-driver.ts');
const erfc = require('@stdlib/math-base-special-erfc');

type Project<T> = (position: Float64Array, info: Curvature) => T;
type Grid<T> = { value: T; weight: number }[];
type Knot = Pick<Curvature, 'factor' | 'free'> & { position: Float64Array };
const knot = (position: Float64Array, { factor, free }: Curvature): Knot => ({ position, factor, free });

function partition(problem: Problem, gaussian: number[]) {
  const field = new Set(gaussian);
  const free = Array.from(problem.lower.keys()).filter(i => problem.lower[i] < problem.upper[i]);
  const hyper = free.filter(i => !field.has(i));
  if (hyper.length === free.length) throw new Error('INLA needs a free Gaussian field.');
  return { free, hyper };
}

function fieldCurvature(problem: Problem, mode: Mode, free: number[], inverse: boolean): Curvature {
  if (!mode.converged) throw new Error(mode.status);
  return problem.poisson
    ? fromPrecision(free, problem.poisson.factor(mode.position, free), inverse)
    : curvature(problem, mode.position, inverse);
}

/** Draw one hyperparameter configuration by integrated mass, then the
 * entire field with its conditional precision LLᵀ.
 * https://www.r-inla.org/learnmore/docs/reference/posterior.sample.html */
function sampleInla(problem: Problem, mode: Mode, gaussian: number[], draws: number, random: () => number) {
  const { free, hyper } = partition(problem, gaussian);
  if (!hyper.length) {
    const field = knot(mode.position, fieldCurvature(problem, mode, free, false));
    return drawField(() => field, draws, random, 1, !!problem.poisson);
  }
  if (hyper.length === 1 && mode.converged && !problem.poisson) {
    return sampleNestedLaplace(problem, mode, hyper[0] + 1, draws, random);
  }
  const grid = joint(problem, mode, hyper, undefined, 0.99, knot);
  if (!Array.isArray(grid)) throw new Error('INLA sampling requires a joint grid.');
  const selected: Int32Array = multinomialResample(grid.map(p => Math.log(p.weight)), draws, random);
  return drawField(i => grid[selected[i]].value, draws, random, grid.length, !!problem.poisson);
}

/** Integrate one coordinate and approximate the rest conditionally. */
function sampleNestedLaplace(problem: Problem, mode: Mode | undefined, axis: number, draws: number, random: () => number) {
  if (!Number.isInteger(axis) || axis < 1 || axis > problem.initial.length) {
    throw new Error('Choose a free coordinate from 1 to ' + problem.initial.length + '.');
  }
  // A hierarchical density can diverge as a scale vanishes. Holding
  // that scale fixed gives a finite starting fit for the marginal.
  if (!mode) {
    const lower = problem.lower.slice(), upper = problem.upper.slice();
    lower[axis - 1] = upper[axis - 1] = problem.initial[axis - 1];
    mode = maximize({ ...problem, lower, upper }) as Mode;
    if (!mode.converged) throw new Error(`Nested Laplace fit with axis ${axis} fixed failed. ${mode.status}`);
  }
  const marginal = marginalSampler(problem, mode, axis - 1);
  return drawField(() => marginal.sample(random()), draws, random, marginal.knots, false);
}

function drawField(at: (i: number) => Knot, draws: number, random: () => number, knots: number, fixedFisher: boolean) {
  let fieldSize = 0;
  const samples = Array.from({ length: draws }, (_, i) => {
    const { position, factor, free } = at(i);
    fieldSize = free.length;
    const delta = solveFisherTranspose(factor, Float64Array.from(free, () => gaussianNoise(random)));
    const point = position.slice();
    for (let j = 0; j < free.length; j++) point[free[j]] += delta[j];
    return point;
  });
  return { draws: samples, diagnostics: { approximate: true, knots, fieldSize, fixedFisher } };
}

/**
 * Integrated nested Laplace approximation, Gaussian conditional marginals
 * (Rue, Martino & Chopin, 2009, equations 3–5). Each knot in hyperparameter
 * space has its own field mode and conditional precision.
 */
function inla(problem: Problem, mode: Mode, index: number, mass: number, gaussian: number[]): Curve {
  const { free, hyper } = partition(problem, gaussian);
  if (!(mass > 0 && mass < 1)) throw new Error('Interval probability must be between zero and one.');
  if (!free.includes(index)) throw new Error('Select a free parameter for the interval.');
  if (!hyper.length) {
    const info = fieldCurvature(problem, mode, free, true);
    return mixtureCurve([{ ...component(index, mode.position, info), weight: 1 }], mass);
  }
  // With a single hyperparameter the adaptive scalar rule can resolve even
  // a narrow field conditional. A funnel may have no joint MAP at all.
  if (problem.poisson || hyper.length > 1 || !mode.converged) {
    const result = joint(problem, mode, hyper, index, mass, (q, info) => component(index, q, info));
    if (!Array.isArray(result)) return result;
    return mixtureCurve(result.map(({ value, weight }) => ({ ...value, weight })), mass);
  }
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
function joint<T>(problem: Problem, fitMode: Mode, hyper: number[], index: number | undefined, mass: number,
                  project: Project<T>): Grid<T> | Curve {
  const d = hyper.length;
  // Put a requested hyperparameter first so a lower triangular map lets us
  // integrate the other coordinates on slices at a fixed value of that one.
  const selected = index === undefined ? -1 : hyper.indexOf(index);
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
  const fisher = problem.poisson && fixedFisher(problem, fitMode, hyper, charts, index !== undefined && selected < 0);
  function evaluate(q: Float64Array, field = false, knot = false) {
    const initial = problem.initial.slice();
    let volume = 0;
    for (let j = 0; j < d; j++) {
      const i = hyper[j];
      initial[i] = fixed.lower[i] = fixed.upper[i] = charts[j].constrain(q[j]);
      volume += charts[j].logDetJ(q[j]);
    }
    if (fisher) return fisher.conditional(initial, volume);
    const fit: Mode = maximize({ ...fixed, initial });
    // A prior can have zero numerical density at a remote grid point.
    if (knot && fit.value === -Infinity) return;
    if (!fit.converged) throw new Error('INLA field fit failed. ' + fit.status);
    const info: Curvature = curvature(fixed, fit.position, field);
    return { log: fit.value + volume - info.logDet / 2, position: fit.position, info };
  }

  const grid = fisher ?? observedGrid(start, evaluate);
  const L = new Float64Array(d*d);
  if (!cholesky(grid.covariance, L, d)) throw new Error('INLA could not scale the hyperparameters.');
  function point(z: Float64Array, field: boolean) {
    const q = grid.center.slice();
    for (let i = 0; i < d; i++) {
      for (let j = 0; j <= i; j++) q[i] += L[i*d + j] * z[j];
    }
    return evaluate(q, field, true);
  }

  if (selected >= 0) {
    const knots = nodes(d - 1, 256, true, fisher ? 32 : 64);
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
    }, mass, grid.center[0], L[0], charts[0]);
  }

  let peak = -Infinity;
  const parts: Grid<T> = [];
  // For joint draws a tensor grid repeats the first coordinate in each
  // row. Use the existing mirrored Halton rule to resolve both marginals.
  const width = index !== undefined ? 64 : d === 1 ? 256 : 0;
  const cauchy = d === 2 && hyper.every(i => problem.lower[i] === -Infinity && problem.upper[i] === Infinity);
  const count = fisher ? (d === 2 && !cauchy ? 256 : 1024) : 4096;
  for (const { z, logWeight } of nodes(d, count, false, width, cauchy)) {
    const sample = point(z, index !== undefined);
    if (!sample) continue;
    const weight = sample.log + logWeight;
    peak = Math.max(peak, weight);
    parts.push({ value: project(sample.position, sample.info), weight });
  }
  if (!parts.length) throw new Error('INLA could not resolve the field weights.');
  let total = 0;
  for (const part of parts) {
    part.weight = Math.exp(part.weight - peak);
    total += part.weight;
  }
  for (const part of parts) part.weight /= total;
  return parts;
}

function observedGrid(start: Float64Array, evaluate: (q: Float64Array) => { log: number } | undefined) {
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
  return { center: mode.position, covariance: info.covariance };
}

/** Freeze the Poisson information plus the residual curvature at the MAP.
 * For precision LLᵀ with L = [A 0; B C], the field precision is AAᵀ and
 * the marginal hyperparameter precision is CCᵀ. The field volume is fixed. */
function fixedFisher(problem: Problem, mode: Mode, hyper: number[], charts: ReturnType<typeof transformFor>[], inverse: boolean) {
  if (!mode.converged) throw new Error('Fixed Poisson Fisher requires a joint MAP. ' + mode.status);
  const { position } = mode;
  const field = Array.from(position.keys()).filter(i => problem.lower[i] < problem.upper[i] && !hyper.includes(i));
  const n = field.length, d = hyper.length, size = n + d;
  const L = problem.poisson!.factor(position, field.concat(hyper));
  const block = (offset: number, width: number) => Float64Array.from({ length: width * width },
    (_, k) => L[(offset + Math.floor(k / width)) * size + offset + k % width]);
  const info: Curvature = fromPrecision(field, block(0, n), inverse);
  const { covariance }: Curvature = fromPrecision(hyper, block(n, d), true);
  // Near a bound the chart derivative at the MAP can vanish. Center the
  // grid one physical SD inside the support, or halfway across a narrow
  // interval. The field predictor still uses the original MAP.
  const sd = Float64Array.from(hyper, (_, j) => Math.sqrt(covariance[j*d+j]));
  const center = Float64Array.from(hyper, (i, j) => {
    const lo = problem.lower[i], hi = problem.upper[i];
    const step = Math.min(sd[j], (hi - lo) / 2);
    return charts[j].unconstrain(Math.max(lo + step, Math.min(hi - step, position[i])));
  });
  const slope = center.map((x, j) => {
    const i = hyper[j];
    const sign = problem.lower[i] === -Infinity && Number.isFinite(problem.upper[i]) ? -1 : 1;
    const derivative = Math.exp(charts[j].logDetJ(x));
    if (!Number.isFinite(problem.lower[i]) && !Number.isFinite(problem.upper[i])) return 1;
    return sign * Math.max(derivative, sd[j] / 2);
  });
  for (let i = 0; i < d; i++) {
    for (let j = 0; j < d; j++) covariance[i*d+j] /= slope[i] * slope[j];
  }

  function conditional(q: Float64Array, volume: number) {
    // Predict the conditional center from Aᵀ Δfield = −Bᵀ Δhyper.
    const rhs = new Float64Array(n);
    for (let j = 0; j < d; j++) {
      const delta = q[hyper[j]] - position[hyper[j]];
      for (let i = 0; i < n; i++) rhs[i] -= L[(n+j)*size+i] * delta;
    }
    const shift = solveFisherTranspose(info.factor, rhs);
    for (let i = 0; i < n; i++) q[field[i]] = position[field[i]] + shift[i];
    const { value, grad } = problem.valueGrad(q);
    if (value === -Infinity) return;
    // One scoring step. Evaluate the original posterior for the weight:
    // a quadratic extrapolation can overstate the gain in the tails.
    const step = solve(info.factor, Float64Array.from(field, i => grad[i]));
    const trial = q.slice();
    for (let i = 0; i < n; i++) trial[field[i]] += step[i];
    const score = problem.poisson!.score(trial);
    if (score > value) return { position: trial, info, log: score + volume };
    return { position: q, info, log: value + volume };
  }
  return { center, covariance, conditional };
}

/** A sinh grid covers broad conditional tails in low dimensions. For larger
 * grids use mirrored Halton points with a Student t(2) change of variables
 * to avoid exponential cost. For slices reserve z[0]. */
function nodes(d: number, count: number, slice: boolean, width: number, cauchy = false) {
  const out: { z: Float64Array; logWeight: number }[] = [];
  if (!d) return [{ z: new Float64Array(1), logWeight: 0 }];
  if (d === 1 || (width && d === 2 && !slice)) {
    // Stretch a midpoint grid into both tails. Only the cosh Jacobian
    // varies across the equal-width panels.
    const axis = Array.from({ length: width }, (_, i) => ((i + 0.5) / width - 0.5) * 9.2);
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
      // A paired Hammersley set gives each first coordinate its own
      // stratum. Mirroring fills the other half without repeating knots.
      if (d === 2 && !slice && !cauchy && j === 0) u = (i - 0.5) / count;
      else for (let k = i, f = 1/base; k; k = Math.floor(k/base), f /= base) u += k % base * f;
      if (cauchy) {
        // Resolve broad tails on real axes. Exponential charts already stretch them.
        z[j] = Math.tan(Math.PI * (u - 0.5));
        logWeight += Math.log1p(z[j] ** 2);
      } else {
        logWeight -= 1.5 * Math.log(u * (1 - u));
        z[j + Number(slice)] = (2 * u - 1) / Math.sqrt(2 * u * (1 - u));
      }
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

module.exports = { inla, sampleInla, sampleNestedLaplace };
