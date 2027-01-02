'use strict';

const engine = require('./index.ts');
const sampler = require('./sampler.ts');
const coords = require('./value.ts');
const { fnBodyResolver, collectSelfRefs, promotedInputs } = require('./ir-shared.ts');
const { validateFixedVectorInput } = require('./fixed-inputs.ts');
const { isParameterDomainError } = require('./param-domains.ts');
const { sampleGradientChain, GradientInitializationError, poissonFisherFactor, solveFisherTranspose } = require('./gradient-mcmc.ts');
const { gaussianNoise } = require('./mcmc-driver.ts');
const { samplePathfinder } = require('./pathfinder.ts');
const { sampleMclmcChain } = require('./mclmc.ts');
const { sampleBallsChain, usesLinkedBalls } = require('./balls.ts');
const { scaleBlocks } = require('./balls-scales.ts');
const { sampleSvgd, svgdStart } = require('./svgd.ts');
const { fisherFactor, fisherWeights } = require('./fisher.ts');
const { sampleMgvi } = require('./mgvi.ts');
/** INLA uses the MAP query. Other methods use a free or prior chart. */
const GRADIENT_METHODS = ['nuts', 'mala', 'balls', 'pathfinder', 'mclmc', 'svgd', 'mgvi', 'geovi', 'laplace', 'nested-laplace', 'inla'];
const { measureFromAtoms } = require('./materialiser-shared.ts');
const { splitRHat, essBulk } = require('./diagnostics.ts');
const { tryCompileNumeric } = require('./numeric-program.ts');
const { getOptimization } = require('./perf-config.ts');

/** Compile each reachable binding once. Shared value/gradient dependencies occupy one slot. */
function query(source: string, opts: any) {
  const graph = engine.processSource(source, opts);
  const error = graph.diagnostics.find((d: any) => d.severity === 'error');
  if (error) throw new Error(error.message);
  // Keep the supplied values and their dependents out of the constant
  // cache of this query. The original source phases remain unchanged.
  for (const name of promotedInputs(graph.loweredModule)) {
    const b = graph.linkedBindings.get(name);
    if (b) graph.linkedBindings.set(name, { ...b, phase: 'parametric' });
  }
  return engine.orchestrator.buildDerivations(graph.linkedBindings, { moduleRegistry: graph.linkedModuleRegistry });
}

function evaluator(graph: any, input: string | Set<string>, expression: any, direction?: string) {
  const env = Object.assign(Object.create(null), {
    __resolveFnBody: fnBodyResolver(graph.bindings), __moduleRegistry: graph.moduleRegistry,
  });
  const keys = typeof input === 'string' ? [input] : [...input];
  const targets = keys.map(key => {
    const ir = graph.bindings.get(key)?.ir;
    return ir?.kind === 'ref' && ir.ns === 'self' ? ir.name : key;
  });
  const seen = new Set(targets);
  if (direction) seen.add(direction);
  const steps: { name: string; ir: any }[] = [];
  function visit(name: string) {
    if (seen.has(name)) return;
    seen.add(name);
    const b = graph.bindings.get(name);
    if (!b) return; // Builtin names also occur as function operands.
    if (b.phase === 'fixed' && graph.fixedValues.has(name)) {
      env[name] = graph.fixedValues.get(name);
      return;
    }
    if (!b.ir) throw new Error(`Inference target requires a value for '${name}'.`);
    // A named call carries its target separately from value references. Its body can capture either.
    for (const dep of collectSelfRefs(b.ir, true)) visit(dep);
    if (!env.__resolveFnBody(name)) steps.push({ name, ir: b.ir });
  }
  for (const name of collectSelfRefs(expression, true)) visit(name);
  const output = sampler.compileProfileBody(expression, steps);
  env.__bodyEval = output.bodyEval;
  // This evaluator owns fixed IR. Reuse axis structure, while runtime lengths
  // and numerical memo generations remain local to each invocation.
  env.__aggregateShapeScope = {};
  return (value: any, v?: any) => {
    if (typeof input === 'string') env[targets[0]] = value;
    else for (let i = 0; i < keys.length; i++) env[targets[i]] = value[keys[i]];
    if (direction) env[direction] = v;
    output.nextPoint();
    return output.evalPoint(env);
  };
}

function scalar(x: any): number {
  return typeof x === 'number' ? x : coords.asValue(x).data[0];
}

function vector(x: any, dimension?: number): Float64Array {
  const v = coords._logicalDense(coords.asValue(x));
  if (v.shape.length !== 1 || (dimension != null && v.data.length !== dimension) || v.im) {
    throw new Error('Inference target expected a real vector' + (dimension == null ? '.' : ` of length ${dimension}.`));
  }
  return v.data;
}

function modelInput(x: any, domain: any, name = 'initial position'): any {
  if (['stdsimplex', 'ordered', 'zerosum'].includes(domain?.set)) {
    validateFixedVectorInput(name, x, { vs: domain.set, n: domain.n });
  }
  if (domain?.set === 'cartpow' && ['stdsimplex', 'ordered', 'zerosum', 'cartpow'].includes(domain.of?.set)) {
    const point = coords._logicalDense(coords.asValue(x));
    function checkCells(value: any, axis: number, path: string): void {
      if (axis === domain.shape.length) {
        modelInput(value, domain.of, path);
        return;
      }
      if (value?.shape?.[0] !== domain.shape[axis]) throw new Error(`${path} requires ${domain.shape[axis]} elements.`);
      for (let i = 0; i < domain.shape[axis]; i++) {
        checkCells(coords._sliceRow(value, i), axis + 1, path + '[' + (i + 1) + ']');
      }
    }
    checkCells(point, 0, name);
    return point;
  }
  if (coords.isValue(x)) return x;
  if (ArrayBuffer.isView(x)) return coords.asValue(x);
  if (domain?.set === 'cartprod' && Array.isArray(x)) return x.map((v, i) => modelInput(v, domain.of[i], name + '[' + (i + 1) + ']'));
  if (domain?.set === 'cartpow' && domain.of?.set === 'record') {
    if (x?.__table__) return x;
    const columns = Object.fromEntries(domain.of.fields.map((f: any) => [f.name, modelInput(
      Array.isArray(x) ? x.map(r => r[f.name]) : x[f.name],
      { set: 'cartpow', of: f.set, shape: domain.shape }, name + '.' + f.name)]));
    return { __table__: true, columns, nrows: domain.shape[0] };
  }
  if (Array.isArray(x)) return coords.asValue(x);
  if (x && typeof x === 'object' && typeof x.re !== 'number') {
    return Object.fromEntries(Object.entries(x).map(([k, v]) =>
      [k, modelInput(v, domain?.fields?.find((f: any) => f.name === k)?.set, name + '.' + k)]));
  }
  return x;
}

function compileInverse(prepared: any) {
  const { inverse, opts } = prepared;
  const inv = query(inverse.source, { ...opts, path: inverse.path ?? opts?.path });
  const pack = evaluator(inv, inverse.input, inv.bindings.get('outputs').ir);
  if (!prepared.fisher) return pack;
  const standardize = compileProjection(prepared, prepared.fisher.inverse);
  return (point: any) => standardize(vector(pack(point), prepared.dimension));
}

function compileProjection(prepared: any, projection: any) {
  const { dimension, input, opts } = prepared;
  const { source, path, direction } = projection;
  const graph = query(source, { ...opts, path });
  const expr = graph.bindings.get('outputs').ir;
  const fast = getOptimization('evaluate.numericPrograms') && tryCompileNumeric(graph, input, dimension, expr, direction);
  const run = fast || evaluator(graph, input, expr, direction);
  return (q: Float64Array, v?: Float64Array) => vector(
    fast ? run(q, v) : run(coords.asValue(q), v && coords.asValue(v)));
}

function compileFisher(prepared: any, reject?: (error: unknown, q: Float64Array) => number) {
  if (!prepared.fisher) throw new Error('Prepare the inference target with fisher: true for prior coordinates.');
  const coordinates = prepared.fisher.coordinates && compileProjection(prepared, prepared.fisher.coordinates);
  const weights = compileProjection(prepared, prepared.fisher.weights);
  const jvp = compileProjection(prepared, prepared.fisher.jvp);
  const vjp = compileProjection(prepared, prepared.fisher.vjp);
  return (center: Float64Array) => {
    const scale: Float64Array = fisherWeights(weights(center), prepared.fisher.nb2Dispersions);
    if (!scale.every(x => Number.isFinite(x) && x >= 0)) throw new Error('The Fisher metric is not finite at this point.');
    // Whiten observations at the center. Keep the weights fixed during both products.
    const whiten = (x: Float64Array) => x.map((v, i) => v * scale[i]);
    return {
      dimension: center.length, observations: scale.length,
      geometry: coordinates && {
        at: (q: Float64Array) => whiten(coordinates(q)),
        forward: (q: Float64Array, v: Float64Array) => whiten(jvp(q, v)),
        local: !!prepared.fisher.localGeometry, reject,
      },
      forward: (v: Float64Array) => whiten(jvp(center, v)),
      transpose: (v: Float64Array) => vjp(center, whiten(v)),
    };
  };
}

function inferenceOutputs(prepared: any) {
  const graph = query(prepared.source, prepared.opts);
  // Project through the assertion, keeping it on every requested result.
  // Compiling the whole record would also evaluate unused derivatives.
  let record = graph.bindings.get('outputs')?.ir;
  const conditions: any[] = [];
  while (record?.op === 'checked') {
    conditions.push(record.kwargs?.condition ?? record.args[1]);
    record = record.kwargs?.value ?? record.args[0];
  }
  const fields: any[] = record?.fields || [];
  const field = (name: string) => {
    const f = fields.find(f => f.name === name);
    if (!f) throw new Error(`Inference target has no output '${name}'.`);
    if (!conditions.length) return f;
    let value = f.value;
    for (let i = conditions.length - 1; i >= 0; --i) {
      value = { kind: 'call', op: 'checked', args: [value, conditions[i]] };
    }
    return { ...f, value };
  };
  return { graph, field };
}

/** Reuse the likelihood in model coordinates. The sampler still scores its
 * own prior and chart volume. Only compile the scalar output. */
function compileLikelihood(prepared: any, names: string[]) {
  const { domain, input, dimension, outputs, opts } = prepared;
  if (opts.fit !== 'mle' || domain?.set !== 'record' || !getOptimization('evaluate.numericPrograms')
      || !domain.fields.every((f: any) => names.includes(f.name))) return null;
  const { graph, field } = inferenceOutputs(prepared);
  const score = tryCompileNumeric(graph, input, dimension, field(outputs.value).value);
  if (!score) return null;
  const pack = compileInverse(prepared);
  return (point: any) => score(vector(pack(modelInput(point, domain)), dimension));
}

function compileInferenceTarget(prepared: any): Target {
  const base = compileContinuousTarget(prepared);
  if (!prepared.mixture) return base;
  const { atoms, rest } = prepared.mixture;
  return require('./mixed-gradient.ts').mixTargets([base, ...rest.map(compileContinuousTarget)], atoms);
}

function compileContinuousTarget(prepared: any) {
  const { dimension, input, outputs } = prepared;
  const { graph, field } = inferenceOutputs(prepared);
  const valueField = field(outputs.value);
  const jointExpression = { kind: 'call', op: 'record', fields: [valueField, field(outputs.gradient)] };
  const numeric = getOptimization('evaluate.numericPrograms')
    ? tryCompileNumeric(graph, input, dimension, jointExpression) : null;
  let joint: ReturnType<typeof evaluator> | undefined;
  const constrain = evaluator(graph, input, field(outputs.point).value);
  let scoreOnly: ReturnType<typeof evaluator> | undefined;
  let numericScore: ((q: Float64Array) => number) | null | undefined;
  let inverse: ((x: any) => any) | undefined;
  const inversePoint = (point: any) => {
    inverse ??= compileInverse(prepared);
    return vector(inverse(point), dimension);
  };
  return {
    dimension,
    scaleBlocks: () => scaleBlocks(graph, input, field(outputs.point).value, valueField.value),
    score(q: Float64Array) {
      if (numericScore === undefined) numericScore = getOptimization('evaluate.numericPrograms')
        ? tryCompileNumeric(graph, input, dimension, valueField.value) : null;
      if (numericScore && q instanceof Float64Array && q.length === dimension) return numericScore(q);
      scoreOnly ??= evaluator(graph, input, valueField.value);
      return scalar(scoreOnly(coords.asValue(q)));
    },
    valueGrad(q: Float64Array, borrow = false) {
      let r;
      if (numeric && q instanceof Float64Array && q.length === dimension) r = numeric(q, undefined, borrow);
      else {
        joint ??= evaluator(graph, input, jointExpression);
        r = joint(coords.asValue(q));
      }
      return { value: scalar(r[outputs.value]), grad: vector(r[outputs.gradient], dimension) };
    },
    constrain: (q: Float64Array) => constrain(coords.asValue(q)),
    unconstrain: (point: any) => inversePoint(modelInput(point, prepared.domain)),
    // Only failed proposals need this check. Reuse the actual chart, including
    // its structured domains, instead of duplicating transform bounds here.
    // Chart-produced values already have the evaluator's native representation.
    hasFiniteChart: (q: Float64Array) =>
      inversePoint(constrain(coords.asValue(q))).every(Number.isFinite),
  };
}

type Target = ReturnType<typeof compileContinuousTarget> & {
  drawPoint?: (q: Float64Array, random: () => number) => any;
};

function priorCenter(prepared: any, start: any, random: () => number, scale = 1) {
  // The exact origin can give a zero observation scale or a stationary
  // point of every antithetic pair in a symmetric model.
  if (start == null) return Float64Array.from({ length: prepared.dimension }, () => scale * gaussianNoise(random));
  const center = vector(compileInverse(prepared)(modelInput(start, prepared.domain)), prepared.dimension);
  if (!center.every(Number.isFinite)) throw new Error('Fisher needs an interior initial position.');
  return center;
}

function prepareFisher(prepared: any, start?: any, seed = 1) {
  if (!prepared.fisher) return preparePoissonFisher(prepared, start);
  // Use the parent key for the shared metric. Each chain uses a folded key.
  const [a, b] = engine.rng.keyFromSeed(seed);
  const center = priorCenter(prepared, start, sampler.makePhiloxPrngAdapter(engine.rng.stateFromKey(a, b)));
  return { center, factor: fisherFactor(compileFisher(prepared)(center)) };
}

/** The Poisson likelihood contributes expected information. Only the rest
 * of the log density (including the chart Jacobian) contributes curvature.
 * Both derivatives use the same two evaluations per free coordinate. */
function preparePoissonFisher(prepared: any, start?: any) {
  const { dimension: d, poissonFisher } = prepared;
  if (!poissonFisher) throw new Error('Poisson Fisher needs independent Poisson observations. Choose Adaptive diagonal for this model.');
  const center = start == null ? new Float64Array(d)
    : vector(compileInverse(prepared)(modelInput(start, prepared.domain)), d);
  if (!center.every(Number.isFinite)) throw new Error('Poisson Fisher needs an interior initial position.');
  return { center, factor: poissonFactorAt(prepared, center, Array.from(center.keys())) };
}

/** Project directly onto the free coordinates in elimination order. */
function poissonFactorAt(prepared: any, center: Float64Array, free: number[], bounds?: import('./fit-types').Problem) {
  const { dimension, input, opts, poissonFisher } = prepared;
  const d = free.length;
  const graph = query(poissonFisher.source, { ...opts, path: poissonFisher.path ?? opts?.path });
  const expression = graph.bindings.get('outputs').ir;
  const numeric = getOptimization('evaluate.numericPrograms') && tryCompileNumeric(graph, input, dimension, expression);
  const evaluate = numeric || evaluator(graph, input, expression);
  function probe(q: Float64Array) {
    const result = evaluate(numeric ? q : coords.asValue(q));
    return { rates: vector(result.rates), grad: vector(result.residualGradient, dimension) };
  }
  const { rates } = probe(center);
  const jacobian = new Float64Array(rates.length * d);
  const precision = new Float64Array(d * d);
  for (let j = 0; j < d; j++) {
    const k = free[j];
    let h = 2e-5 * Math.max(1, Math.abs(center[k]));
    if (bounds) h = Math.min(h, (center[k] - bounds.lower[k])/2, (bounds.upper[k] - center[k])/2);
    const upper = center.slice(), lower = center.slice();
    upper[k] += h;
    lower[k] -= h;
    if (!(upper[k] > lower[k])) throw new Error('Poisson Fisher needs an interior point.');
    const plus = probe(upper), minus = probe(lower);
    for (let i = 0; i < rates.length; i++) jacobian[i * d + j] = (plus.rates[i] - minus.rates[i]) / (2 * h);
    for (let i = 0; i < d; i++) precision[i * d + j] = (minus.grad[free[i]] - plus.grad[free[i]]) / (2 * h);
  }
  // Mixed partials differ slightly under finite differences.
  for (let i = 0; i < d; i++) {
    for (let j = 0; j < i; j++) {
      precision[i * d + j] = precision[j * d + i] = (precision[i * d + j] + precision[j * d + i]) / 2;
    }
  }
  return poissonFisherFactor(rates, jacobian, precision);
}

function initialPosition(d: number, random: () => number, fisher?: ReturnType<typeof preparePoissonFisher>) {
  if (!fisher) return Float64Array.from({ length: d }, () => 4 * random() - 2);
  const z = Float64Array.from({ length: d }, () => 0.5 * gaussianNoise(random));
  const q = solveFisherTranspose(fisher.factor, z);
  for (let i = 0; i < d; i++) q[i] += fisher.center[i];
  return q;
}

async function sampleFromStart<T>(target: Target, start: any, random: () => number,
  sample: (q: Float64Array) => T | Promise<T>, fisher?: ReturnType<typeof preparePoissonFisher>,
  candidate?: Target['valueGrad']): Promise<T> {
  const attempts = start == null ? 100 : 1;
  for (let attempt = 0; attempt < attempts; attempt++) {
    let q = start == null ? initialPosition(target.dimension, random, fisher)
      : target.unconstrain(start);
    if (!q.every(Number.isFinite)) continue;
    const { value, grad } = target.valueGrad(q);
    if (!Number.isFinite(value) || !grad.every(Number.isFinite)) continue;
    // A finite point deep in a tail can consume the whole warmup at the tree
    // depth limit. Rank a few independent starts within each chain.
    if (candidate && start == null) {
      let best = value;
      for (let i = 1; i < 8; i++) {
        const trial = initialPosition(target.dimension, random);
        const next = candidate(trial);
        if (next.value > best && Number.isFinite(next.value) && next.grad.every(Number.isFinite)) {
          best = next.value;
          q = trial;
        }
      }
    }
    try {
      return await sample(q);
    } catch (error) {
      if (!(error instanceof GradientInitializationError) || attempt + 1 === attempts) throw error;
    }
  }
  throw new Error('Inference needs an interior initial position with a finite log density and gradient.');
}

// The density here already includes the free chart's volume. If H = L Lᵀ
// is its negative Hessian, L⁻ᵀz has covariance H⁻¹ for z ~ N(0, I).
function sampleLaplace(prepared: any, valueGrad: import('./gradient-types').ValueGrad, initial: Float64Array,
    random: () => number, opts: any) {
  const { maximize, curvature } = require('./fit-mode.ts');
  const problem = { valueGrad, initial, maxIterations: opts.maxIterations,
    lower: initial.map(() => -Infinity), upper: initial.map(() => Infinity) };
  if (opts.backend === 'nested-laplace') {
    const { sampleNestedLaplace } = require('./fit-inla.ts');
    const { defaultLaplaceAxis } = require('./point-fit.ts');
    const axis = opts.laplaceAxis ?? defaultLaplaceAxis(prepared, problem);
    const result = sampleNestedLaplace(problem, undefined, axis, opts.draws ?? 2000, random);
    result.diagnostics.laplaceAxis = axis;
    return result;
  }
  const mode = maximize(problem);
  if (!mode.converged) throw new Error('Laplace mode search failed: ' + mode.status);
  const { factor } = curvature(problem, mode.position, false);
  const draws = Array.from({ length: opts.draws ?? 2000 }, () => {
    const delta = solveFisherTranspose(factor, initial.map(() => gaussianNoise(random)));
    return mode.position.map((x: number, i: number) => x + delta[i]);
  });
  return { draws, diagnostics: { approximate: true, iterations: mode.iterations, evaluations: mode.evaluations } };
}

async function sampleGradientChains(prepared: any, ids: number[] | AsyncIterable<number>, seed: number, opts: any,
  onProgress?: (id: number, frac: number, phase: string) => void, target: Target = compileInferenceTarget(prepared)) {
  if (opts.backend === 'mgvi' && opts.mgviMetric === 'lbfgs' && prepared.fisher) {
    throw new Error('Prepare the L-BFGS target in free coordinates without fisher: true.');
  }
  const nutsOrBalls = opts.backend === 'nuts' || opts.backend === 'balls';
  if (nutsOrBalls && opts.metric === 'priorFisher') {
    if (!prepared.fisher) throw new Error('Prepare the sampling target with fisher: true for prior coordinates.');
    opts = { ...opts, metric: 'fisher' };
  }
  const fisher = nutsOrBalls && opts.metric === 'fisher'
    ? opts.fisher ?? prepareFisher(prepared, opts.initPositions?.[0], seed) : undefined;
  const baseKey = engine.rng.keyFromSeed(seed);
  const blocks = opts.backend === 'balls' && usesLinkedBalls(target.dimension, opts) ? target.scaleBlocks() : [];
  const chains = [];
  for await (const chainId of ids) {
    const [a, b] = engine.rng.foldIn(baseKey, chainId);
    const state = engine.rng.stateFromKey(a, b);
    // Each BaLLS candidate consumes a full direction. Buffer the same Philox
    // stream in blocks instead of constructing a new state per coordinate.
    const random = opts.backend === 'balls'
      ? sampler.makeBulkUniformPrngAdapter(state, 1024) : sampler.makePhiloxPrngAdapter(state);
    const point = target.drawPoint ? (q: Float64Array) => target.drawPoint!(q, random) : target.constrain;
    if (opts.backend === 'inla') {
      if (!prepared.gaussianBlocks?.length) throw new Error('INLA needs a MAP target with a conditional Gaussian field.');
      const { fitMode } = require('./point-fit.ts');
      const { sampleInla } = require('./fit-inla.ts');
      const initial = opts.initPositions?.[chainId];
      const fit = fitMode(prepared, target, { start: initial == null ? undefined : target.unconstrain(initial),
        maxIterations: opts.maxIterations, uncertainty: 'inla', inlaCurvature: opts.inlaCurvature });
      const result = sampleInla(fit.problem, fit.mode, prepared.gaussianBlocks, opts.draws ?? 2000, random);
      chains.push({ chainId, points: result.draws.map(point),
        diagnostics: { ...result.diagnostics, evaluations: fit.evaluations } });
      onProgress?.(chainId, 1, 'approximation');
      continue;
    }
    const rejections = { count: 0, first: null as string | null };
    // After initialization, a parameter outside its declared set rejects
    // the proposal, as it does in the ordinary MCMC driver. An evaluation
    // failure outside the representable chart rejects too; failures at an
    // interior chart point remain model errors.
    const reject = (error: unknown, trial: Float64Array) => {
      const parameterError = isParameterDomainError(error);
      if (!parameterError) {
        let finiteChart: boolean;
        try { finiteChart = target.hasFiniteChart(trial); }
        catch { throw error; } // A failed chart query cannot classify the model error.
        if (finiteChart) throw error;
      }
      rejections.count++;
      rejections.first ??= parameterError ? (error as Error).message
        : 'Proposal is outside the representable model chart.';
      return -Infinity;
    };
    const scoreProposal = (trial: Float64Array) => {
      try { return target.score(trial); } catch (error) { return reject(error, trial); }
    };
    const valueGradProposal = (trial: Float64Array, borrow = false) => {
      try { return target.valueGrad(trial, borrow); } catch (error) {
        return { value: reject(error, trial), grad: new Float64Array(target.dimension).fill(NaN) };
      }
    };
    const progress = (p: any) => onProgress?.(chainId, p.iteration / p.total, p.phase);
    if (opts.backend === 'geovi' || (opts.backend === 'mgvi' && opts.mgviMetric !== 'lbfgs')) {
      const metric = compileFisher(prepared, reject);
      const center = priorCenter(prepared, opts.initPositions?.[chainId], random, 0.1);
      const fit = await sampleMgvi(valueGradProposal, metric, center, random, { ...opts, onProgress: progress }, scoreProposal);
      if (rejections.count) fit.diagnostics.parameterRejections = rejections;
      chains.push({ chainId, points: fit.draws.map(point), logWeights: fit.logWeights, diagnostics: fit.diagnostics });
      continue;
    }
    if (opts.backend === 'svgd') {
      // Each logical chain is one independent cloud from its own Pathfinder start,
      // run in coordinates whitened by that start.
      const start = svgdStart(valueGradProposal, scoreProposal, opts.particles ?? 100, target.dimension, random, opts.svgdPaths);
      const { wrap, toX, toZ, dense } = start.whitening;
      // A separate SVGD step key keeps the chain samplers' stepSize untouched.
      const cloud = await sampleSvgd(wrap(valueGradProposal), start.initial.map(toZ), random,
        { ...opts, stepSize: opts.svgdStep, onProgress: progress });
      cloud.diagnostics.denseWhitening = dense;
      if (rejections.count) cloud.diagnostics.parameterRejections = rejections;
      onProgress?.(chainId, 1, 'sampling');
      chains.push({ chainId, points: cloud.draws.map(toX).map(point), diagnostics: cloud.diagnostics });
      continue;
    }
    const laplace = opts.backend === 'laplace' || opts.backend === 'nested-laplace';
    const start = opts.initPositions?.[chainId];
    // Linked BaLLS compares the starts after refinement in its own warmup.
    const drawStart = opts.backend === 'balls' && start == null && usesLinkedBalls(target.dimension, opts)
      ? () => initialPosition(target.dimension, random) : undefined;
    const rankStarts = nutsOrBalls && !drawStart && opts.warmup > 0 && !fisher && opts.metric !== 'pathfinder';
    const result = await sampleFromStart(target, start, random, async q => {
      if (opts.backend === 'mgvi') {
        return sampleMgvi(valueGradProposal, null, q, random, { ...opts, onProgress: progress }, scoreProposal);
      }
      if (laplace) return sampleLaplace(prepared, valueGradProposal, q, random, opts);
      if (opts.backend === 'pathfinder') return samplePathfinder(valueGradProposal, q, random, opts, scoreProposal);
      if (opts.backend === 'mclmc') {
        return sampleMclmcChain(valueGradProposal, q, random, { ...opts, onProgress: progress });
      }
      const settings = { ...opts, fisherFactor: fisher?.factor, onProgress: progress };
      if (opts.metric === 'pathfinder') {
        // Fit each chain independently. The fitted covariance stays fixed.
        const fit = samplePathfinder(valueGradProposal, q, random,
          { ...opts, draws: 1, covariance: 'dense' }, scoreProposal);
        const d = target.dimension;
        settings.metric = 'fixed';
        settings.inverseMetric = Array.from({ length: d }, (_, i) =>
          Array.from(fit.diagnostics.covariance.subarray(i * d, (i + 1) * d)));
        q = fit.draws[0];
        const start = valueGradProposal(q);
        if (!Number.isFinite(start.value) || !start.grad.every(Number.isFinite)) {
          throw new GradientInitializationError('Pathfinder drew a non-finite initial position.');
        }
      }
      if (opts.backend === 'balls') return sampleBallsChain(valueGradProposal, scoreProposal, q, random, settings, drawStart, blocks);
      // NUTS and MALA copy or transform each score into their own trajectory
      // storage before the next evaluation. Other fits can retain the result.
      return sampleGradientChain(opts.backend, (x: Float64Array) => valueGradProposal(x, true), q, random, settings);
    }, fisher, rankStarts ? valueGradProposal : undefined);
    if (rejections.count) result.diagnostics.parameterRejections = rejections;
    onProgress?.(chainId, 1, laplace || ['pathfinder', 'mgvi'].includes(opts.backend) ? 'approximation' : 'sampling');
    chains.push({ chainId, points: result.draws.map(point), logWeights: result.logWeights, diagnostics: result.diagnostics });
  }
  return chains;
}

/**
 * Disagreement of two independent clouds on one axis: the mean gap in
 * pooled standard deviations, and the ratio of the larger to the smaller
 * standard deviation. Two clouds of the same law give a gap near zero and a ratio near one.
 */
function cloudSpread(axes: Float64Array[]) {
  const moments = axes.map(x => {
    let m = 0, m2 = 0;
    for (let i = 0; i < x.length; i++) { m += x[i]; m2 += x[i] * x[i]; }
    m /= x.length;
    return { mean: m, sd: Math.sqrt(Math.max(0, m2 / x.length - m * m)) };
  });
  const [a, b] = moments;
  return {
    cloudShift: Math.abs(a.mean - b.mean) / Math.sqrt((a.sd * a.sd + b.sd * b.sd) / 2),
    cloudSdRatio: Math.max(a.sd, b.sd) / Math.min(a.sd, b.sd),
  };
}

function summarizeGradientChains(method: string, chains: any[]) {
  chains.sort((a, b) => a.chainId - b.chainId);
  const n = chains[0].points.length;
  const measure = measureFromAtoms(chains.flatMap(c => c.points));
  // Importance-corrected approximations are a single fitted proposal.
  if (chains[0].logWeights) {
    measure.logWeights = chains[0].logWeights;
    measure.n_eff = chains[0].diagnostics.importanceEss;
  }
  const stats: any = { method, nSamples: n * chains.length };
  const variational = ['pathfinder', 'mgvi', 'geovi', 'laplace', 'nested-laplace', 'inla'].includes(method);
  if (variational) Object.assign(stats, chains[0].diagnostics);
  else if (method === 'svgd') {
    stats.approximate = true;
    stats.cloudStats = chains.map(({ chainId, diagnostics }) => ({ chainId, ...diagnostics }));
    stats.nonFiniteMoves = chains.reduce((s, c) => s + c.diagnostics.nonFiniteMoves, 0);
    stats.kernelSteinDiscrepancy = Math.max(...chains.map(c => c.diagnostics.kernelSteinDiscrepancy));
    stats.meanMove = Math.max(...chains.map(c => c.diagnostics.meanMove));
    stats.perParam = {};
  } else if (method === 'balls') {
    stats.chainStats = chains.map(({ chainId, diagnostics }) => ({ chainId, draws: n, ...diagnostics }));
    stats.moveRate = chains.reduce((s, c) => s + c.diagnostics.moveRate, 0) / chains.length;
    stats.perParam = {};
  } else if (method === 'mclmc') {
    stats.chainStats = chains.map(({ chainId, diagnostics: d }) => ({
      chainId, draws: n, stepSize: d.stepSize, momentumDecay: d.momentumDecay,
      warmup: d.warmup.iterations, warmupStats: d.warmup, energyErrorVariance: d.energyErrorVariance,
      energyErrorTuned: d.energyErrorTuned, nonFiniteSteps: d.nonFiniteSteps,
      gradientEvaluations: d.gradientEvaluations, inverseMetric: d.inverseMetric,
    }));
    stats.energyErrorTuned = stats.chainStats.reduce((s: number, c: any) => s + c.energyErrorTuned, 0) / chains.length;
    stats.nonFiniteSteps = stats.chainStats.reduce((s: number, c: any) => s + c.nonFiniteSteps, 0);
    // Chains retain equal draw counts, so the pooled mean is the chain mean.
    stats.energyErrorVariance = stats.chainStats.reduce((s: number, c: any) => s + c.energyErrorVariance, 0) / chains.length;
    stats.energyErrorTarget = chains[0].diagnostics.energyErrorTarget;
    stats.approximate = true;
    stats.perParam = {};
  } else {
    stats.chainStats = chains.map(({ chainId, diagnostics: d }) => ({
      chainId, acceptRate: d.retained.reduce((s: number, v: any) => s + v.acceptance, 0) / n,
      draws: n, stepSize: d.stepSize, integrator: d.integrator, warmup: d.warmup.iterations, warmupStats: d.warmup,
      divergences: d.retained.filter((x: any) => x.divergent).length,
      depthLimitHits: d.retained.filter((x: any) => x.depthLimitHit).length,
      gradientEvaluations: d.gradientEvaluations, inverseMetric: d.inverseMetric,
    }));
    stats.acceptRate = stats.chainStats.reduce((s: number, c: any) => s + c.acceptRate, 0) / chains.length;
    stats.samplingStats = chains.map(c => c.diagnostics.retained);
    stats.perParam = {};
  }
  const rejections = chains.map(c => c.diagnostics.parameterRejections).filter(Boolean);
  if (rejections.length) stats.parameterRejections = {
    count: rejections.reduce((sum, r) => sum + r.count, 0), first: rejections[0].first,
  };
  function summarize(m: any, name: string) {
    m.diagnostics = stats;
    if (m.fields) {
      for (const [k, part] of Object.entries(m.fields)) summarize(part, name ? name + '.' + k : k);
    } else if (!variational && m.samples instanceof Float64Array) {
      const stride = m.samples.length / stats.nSamples;
      for (let j = 0; j < stride; j++) {
        const key = m.dims ? `${name}[${j}]` : name;
        const summarizeAxis = (samples: Float64Array) => {
          const axis = chains.map((_, i) => stride === 1 ? samples.subarray(i * n, (i + 1) * n)
            : Float64Array.from({ length: n }, (_v, t) => samples[(i * n + t) * stride + j]));
          if (method !== 'svgd') return { rHat: splitRHat(axis), essBulk: essBulk(axis) };
          return chains.length > 1 ? cloudSpread(axis.slice(0, 2)) : {};
        };
        stats.perParam[key] = summarizeAxis(m.samples);
        if (m.imag) stats.perParam[key ? key + '.im' : 'im'] = summarizeAxis(m.imag);
      }
    }
  }
  summarize(measure, '');
  return measure;
}

module.exports = { query, evaluator, modelInput, compileInferenceTarget, compileLikelihood, compileFisher, prepareFisher, preparePoissonFisher, poissonFactorAt, sampleGradientChains, summarizeGradientChains, GRADIENT_METHODS };
