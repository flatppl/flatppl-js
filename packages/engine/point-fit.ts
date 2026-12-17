'use strict';

import type { Contour, ContourProfile, Curve, MinuitOptions, Mode, Problem, Profile, ProfileGrid } from './fit-types';
const { compileInferenceTarget, compileFisher, poissonFactorAt } = require('./gradient-inference.ts');
const { maximize, curvature } = require('./fit-mode.ts');
const { profile, contour, profileGrid, marginal } = require('./fit-marginal.ts');
const { isParameterDomainError } = require('./param-domains.ts');
const { measureFromAtoms } = require('./materialiser-shared.ts');

type Coordinate = { name: string; positive?: boolean; lower: number; upper: number; start: number };
type Options = {
  start?: ArrayLike<number>;
  fixed?: boolean[];
  index?: number;
  indices?: number[];
  levels?: number[];
  contourProfiles?: boolean;
  mass?: number;
  uncertainty?: 'none' | 'hesse' | 'profile' | 'profiles' | 'contour' | 'grid' | 'marginal' | 'inla';
  gridAxes?: number[][];
  gridRestart?: boolean;
  tolerance?: number;
  minuit?: MinuitOptions;
  maxIterations?: number;
  inlaCurvature?: 'auto' | 'observed' | 'poisson';
};

/** Rust packs records in declaration order, tables by column and arrays in
 * logical row order. */
function fitCoordinates(prepared: any) {
  const { layout, unsupported, showPoint } = coordinates(prepared);
  if (unsupported) throw new Error('Unsupported fit domain: ' + unsupported);
  if (layout.length !== prepared.dimension) throw new Error('Fit layout does not match the model dimension.');
  return { layout, showPoint };
}

function fitLayout(prepared: any): Coordinate[] {
  return fitCoordinates(prepared).layout;
}

/** Prefer a broad scale for quadrature. Leave the more sharply identified
 * coordinates to the local Gaussian approximation. */
function defaultLaplaceAxis(prepared: any, problem: Problem) {
  const { layout, unsupported } = coordinates(prepared);
  if (unsupported) return 1;
  const bounded = layout.flatMap((p, i) => Number.isFinite(p.lower) || Number.isFinite(p.upper) ? [i + 1] : []);
  if (bounded.length <= 1) return bounded[0] ?? 1;
  const q = problem.initial.slice();
  let axis = bounded[0], least = Infinity;
  for (const candidate of bounded) {
    const i = candidate - 1, x = q[i], h = 1e-4 * Math.max(1, Math.abs(x));
    q[i] = x + h;
    const right = problem.valueGrad(q).grad[i];
    q[i] = x - h;
    const precision = Math.abs(right - problem.valueGrad(q).grad[i]) / (2 * h);
    q[i] = x;
    if (precision < least) { axis = candidate; least = precision; }
  }
  return axis;
}

function coordinates(prepared: any) {
  const layout: Coordinate[] = [];
  let unsupported: string | undefined;
  let showPoint = !!prepared.charted;
  function add(name: string, lower = -Infinity, upper = Infinity) {
    const start = Number.isFinite(upper) && Number.isFinite(lower)
      ? 0.5 * lower + 0.5 * upper : Number.isFinite(lower) ? lower + 1 : Number.isFinite(upper) ? upper - 1 : 0;
    layout.push({ name, lower, upper, start });
  }
  function visit(set: any, name: string) {
    switch (set.set) {
      case 'record':
        for (const f of set.fields) visit(f.set, name ? name + '.' + f.name : f.name);
        break;
      case 'cartprod':
        set.of.forEach((s: any, i: number) => visit(s, name + '[' + (i + 1) + ']'));
        break;
      case 'cartpow': {
        if (set.of.set === 'record') {
          visit({ set: 'record', fields: set.of.fields.map((f: any) =>
            ({ name: f.name, set: { ...set, of: f.set } })) }, name);
          break;
        }
        function axis(indices: number[]) {
          if (indices.length === set.shape.length) visit(set.of, name + '[' + indices.join(',') + ']');
          else for (let i = 1; i <= set.shape[indices.length]; i++) axis([...indices, i]);
        }
        axis([]);
        break;
      }
      case 'zerosum':
        // The inverse chart takes the first n-1 components. The last is fixed by their sum.
        showPoint = true;
        for (let i = 1; i < set.n; i++) add((name || 'x') + '[' + i + ']');
        break;
      case 'reals': add(name); break;
      case 'unitinterval': add(name, 0, 1); break;
      case 'posreals': add(name, 0); layout[layout.length - 1].positive = true; break;
      case 'nonnegreals': add(name, 0); break;
      case 'interval': add(name, set.lo === '-inf' ? -Infinity : set.lo, set.hi === 'inf' ? Infinity : set.hi); break;
      default: unsupported = set.set;
    }
  }
  if (prepared.charted) {
    for (let i = 1; i <= prepared.dimension; i++) add('q[' + i + ']');
  } else visit(prepared.domain, prepared.dimension === 1 && prepared.domain.set !== 'record' ? 'x' : '');
  return { layout, unsupported, showPoint };
}

function fitMode(prepared: any, target: ReturnType<typeof compileInferenceTarget>, options: Options) {
  const { layout, showPoint } = fitCoordinates(prepared);
  const initial = Float64Array.from(layout, (p, i) => options.start?.[i] ?? p.start);
  const lower = Float64Array.from(layout, p => p.lower);
  const upper = Float64Array.from(layout, p => p.upper);
  for (let i = 0; i < initial.length; i++) {
    const x = initial[i];
    if (!Number.isFinite(x) || x < lower[i] || x > upper[i] || (layout[i].positive && x === 0)) throw new Error('Invalid start for ' + layout[i].name + '.');
    if (options.fixed?.[i]) lower[i] = upper[i] = x;
  }
  let evaluations = 0;
  const problem: Problem = {
    initial, lower, upper, maxIterations: options.maxIterations, tolerance: options.tolerance,
    fisher: prepared.fisher && compileFisher(prepared),
    valueGrad(q) {
      evaluations++;
      try { return target.valueGrad(q); }
      catch (error) {
        if (!isParameterDomainError(error)) throw error;
        return { value: -Infinity, grad: new Float64Array(q.length).fill(NaN) };
      }
    },
  };
  function score(q: Float64Array) {
    evaluations++;
    try { return target.score(q); }
    catch (error) {
      if (!isParameterDomainError(error)) throw error;
      return -Infinity;
    }
  }
  const minuit = options.minuit ? require('./minuit-fit.ts').minuitFit(problem, score, options.minuit) : undefined;
  const mode: Mode = minuit?.mode ?? maximize(problem);
  if (minuit) mode.evaluations = evaluations;
  // A bound transform can stop just above zero with a vanishing internal
  // gradient. Test the actual score before reporting a positive mode.
  function openLimit(p: Coordinate, i: number) {
    if (!p.positive) return false;
    if (mode.position[i] === 0) return true;
    if (!minuit?.diagnostics.atLimit.includes(i)) return false;
    const trial = mode.position.slice();
    trial[i] = 0;
    const limit = score(trial);
    if (limit !== mode.value) return limit > mode.value;
    // A constant offset can round away the last improvement. Test the
    // external slope, keeping derivative-free searches score-only.
    if (!options.minuit?.numerical && options.minuit?.method !== 'simplex') {
      return problem.valueGrad(mode.position).grad[i] < 0;
    }
    trial[i] = mode.position[i] + Math.sqrt(Number.EPSILON) * initial[i];
    return score(trial) < limit;
  }
  if (mode.converged && layout.some(openLimit)) {
    mode.converged = false;
    mode.status = 'The fitted limit is zero on an open positive domain. No maximum was attained.';
  }
  // Observed curvature costs at least four gradient calls per free field
  // coordinate at every knot. Use one Poisson factor for large fields.
  const autoFisher = options.uncertainty === 'inla' && options.inlaCurvature !== 'observed'
    && prepared.poissonFisher && mode.converged
    && prepared.gaussianBlocks?.filter((i: number) => lower[i] < upper[i]).length > 32
    && mode.position.every((x, i) => lower[i] === upper[i] || (x > lower[i] && x < upper[i]));
  if (autoFisher || options.inlaCurvature === 'poisson') {
    if (!prepared.poissonFisher) throw new Error('Fixed Poisson Fisher requires independent Poisson observations.');
    problem.poisson = {
      factor: (q, order) => poissonFactorAt(prepared, q, order, problem),
      score,
    };
  }
  return { mode, problem, layout, showPoint, minuit, get evaluations() { return evaluations; } };
}

function runFit(prepared: any, options: Options = {}) {
  const target = compileInferenceTarget(prepared);
  const fit = fitMode(prepared, target, options);
  const { mode, problem, layout, minuit } = fit;
  const interval = (i: number, p: number) => minuit ? minuit.profile(i, p) : profile(problem, mode, i, p);
  const fitted = mode.converged ? target.constrain(mode.position) : undefined;
  const point = fit.showPoint ? fitted : undefined;
  const measure = fitted == null ? undefined : measureFromAtoms([fitted]);
  let errors: number[] | undefined, curve: Curve | undefined, warning: string | undefined;
  let covariance: Float64Array | undefined, correlation: Float64Array | undefined;
  let profiles: Profile[] | undefined, contours: Contour[] | undefined;
  let contourProfiles: ContourProfile[] | undefined;
  let grid: ProfileGrid | undefined;
  const { uncertainty, index = 0, indices = [], mass = 0.95 } = options;
  // A failed uncertainty calculation does not invalidate a converged mode.
  if (uncertainty === 'inla' || (mode.converged && uncertainty && uncertainty !== 'none')) {
    try {
      if (uncertainty === 'hesse' && minuit) {
        ({ errors, covariance, correlation } = minuit.hesse());
      } else if (uncertainty === 'hesse') {
        const { covariance, free } = curvature(problem, mode.position);
        errors = layout.map(() => NaN);
        for (let j = 0; j < free.length; j++) errors[free[j]] = Math.sqrt(covariance[j * free.length + j]);
      } else if (prepared.charted) throw new Error('Choose a model with scalar or array bounds for marginal or profile intervals.');
      else if (uncertainty === 'grid') {
        grid = profileGrid(problem, mode, indices, options.gridAxes, minuit?.refit, options.gridRestart);
      } else if (uncertainty === 'profile') curve = interval(index, mass);
      else if (uncertainty === 'profiles') {
        if (!indices.length) throw new Error('Select the parameters to profile.');
        profiles = indices.map(i => {
          try { return { index: i, curve: interval(i, mass) }; }
          catch (error) { return { index: i, warning: (error as Error).message }; }
        });
      } else if (uncertainty === 'contour') {
        if (indices.length !== 2 || indices[0] === indices[1]) throw new Error('Choose two different free parameters.');
        contours = (options.levels ?? [mass]).map(p => minuit
          ? minuit.contour(indices[0], indices[1], p) : contour(problem, mode, indices[0], indices[1], p));
        if (options.contourProfiles) {
          // Refit the other axis too. The one-dimensional 1σ endpoints
          // differ from the projections of a joint 68.27% region.
          contourProfiles = indices.map(i => {
            const { lower, upper, note } = interval(i, 0.682689492137);
            const curve = interval(i, 0.9999366575163338); // ±4σ display range
            return { curve, lower, upper, note };
          });
        }
      } else if (uncertainty === 'marginal') curve = marginal(problem, mode, index, mass);
      else if (uncertainty === 'inla') {
        const { inla } = require('./fit-inla.ts');
        curve = inla(problem, mode, index, mass, prepared.gaussianBlocks ?? []);
      }
    } catch (error) { warning = (error as Error).message; }
  }
  return { mode, point, measure, evaluations: fit.evaluations, errors, curve, profiles, contours, contourProfiles, grid, warning,
    minuit: minuit?.diagnostics, covariance, correlation, fixedFisher: !!problem.poisson };
}

module.exports = { fitLayout, fitMode, runFit, defaultLaplaceAxis };
