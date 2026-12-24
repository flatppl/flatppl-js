import { test } from 'node:test';
import assert from 'node:assert/strict';
import { createRequire } from 'node:module';
import { existsSync } from 'node:fs';
import { readFile } from 'node:fs/promises';

type Chain<Point> = { points: Point[]; diagnostics: Record<string, unknown> };

const require = createRequire(import.meta.url);
const { prepareSource, prepareInferenceTarget, orchestrator } = require('../../engine/index.ts');
const {
  compileInferenceTarget, prepareFisher, preparePoissonFisher, sampleGradientChains, summarizeGradientChains,
} = require('../../engine/gradient-inference.ts');
const glue = new URL('../dist/vendor/flatppl_wasm_api.js', import.meta.url);
const binary = new URL('../dist/vendor/flatppl_wasm_api_bg.wasm', import.meta.url);
const needsWasm = (!existsSync(glue) || !existsSync(binary)) && 'needs a web build with the WASM API';

const switchModel = `theta ~ Normal(0, 1)
k ~ Bernoulli(0.3)
y ~ Normal(theta + k, 1)
K = kernelof(record(y = y), theta = theta, k = k)
L = likelihoodof(K, record(y = 0.5))
prior = lawof(record(theta = theta, k = k))
posterior = bayesupdate(L, prior)
`;

test('the compiled marginal differentiates the joint sum and NUTS recovers the conditional switch', { skip: needsWasm }, async () => {
  const api = await import(glue.href);
  await api.default({ module_or_path: await readFile(binary) });
  const source = switchModel.replace('k ~', 'flag ~').replace('theta + k', 'ifelse(flag == 1, theta + 1.0, theta)')
    .replace(/k = k/g, 'k = flag');
  const input = prepareSource(source).execution.inferenceInput();
  const prepared = structuredClone(await prepareInferenceTarget(source, 'posterior', {}, async () => api, input));
  const target = compileInferenceTarget(prepared);
  assert.equal(target.dimension, 1);
  for (const x of [-0.8, 0, 1.3]) {
    const q = Float64Array.of(x);
    const p0 = 0.7 * Math.exp(-0.5 * (0.5 - x) ** 2);
    const p1 = 0.3 * Math.exp(-0.5 * (-0.5 - x) ** 2);
    const expected = Math.log(p0 + p1) - Math.log(2 * Math.PI) - x * x / 2;
    const { value, grad } = target.valueGrad(q);
    assert.ok(Math.abs(value - expected) < 1e-12);
    assert.ok(Math.abs(target.score(q) - expected) < 1e-12);
    assert.ok(Math.abs(grad[0] - (0.5 - 2 * x - p1 / (p0 + p1))) < 1e-12);
  }
  const opts = { backend: 'nuts', warmup: 200, draws: 1000 };
  const chains: Chain<{ k: number; theta: number }>[] = await sampleGradientChains(prepared, [0, 1], 11, opts);
  const draws = chains.flatMap(c => c.points);
  assert.ok(draws.every(p => p.k === 0 || p.k === 1));
  // Integrating theta gives y | k ~ Normal(k, sqrt(2)). Both states
  // have the same likelihood at y = 0.5, but opposite conditional means.
  for (const k of [0, 1]) {
    const group = draws.filter(p => p.k === k);
    assert.ok(Math.abs(group.length / draws.length - (k ? 0.3 : 0.7)) < 0.06);
    const mean = group.reduce((s, p) => s + p.theta, 0) / group.length;
    assert.ok(Math.abs(mean - (0.5 - k) / 2) < 0.1);
  }
  const [replay] = await sampleGradientChains(prepared, [1], 11, opts);
  assert.deepEqual(replay.points, chains[1].points);
});

test('a joint record keeps both continuous axes and excludes zero-mass states', { skip: needsWasm }, async () => {
  const api = await import(glue.href);
  await api.default({ module_or_path: await readFile(binary) });
  const source = switchModel.replace('k ~ Bernoulli(0.3)', 'eta ~ Normal(0, 1)\nk ~ Bernoulli(1.0)')
    .replace('theta + k', 'theta + eta + k').replace(/theta = theta, k = k/g, 'theta = theta, eta = eta, k = k');
  const prepared = await prepareInferenceTarget(source, 'posterior', {}, async () => api);
  const target = compileInferenceTarget(prepared);
  assert.deepEqual(target.valueGrad(Float64Array.of(0, 0)).grad, Float64Array.of(-0.5, -0.5));
  for (const backend of ['mclmc', 'mala', 'balls', 'pathfinder', 'svgd', 'laplace', 'nested-laplace', 'mgvi']) {
    const [{ points }]: Chain<{ k: number; theta: number; eta: number }>[] =
      await sampleGradientChains(prepared, [0], 11, { backend, warmup: 200, draws: 100, particles: 32, iterations: 20, mgviMetric: 'lbfgs' });
    assert.ok(points.length && points.every(p => p.k === 1 && Number.isFinite(p.theta + p.eta)), backend);
  }
  await assert.rejects(prepareInferenceTarget(switchModel.replace('Bernoulli', 'Poisson'), 'posterior', {}, async () => api),
    /integer updates/);
});

test('finite arrays retain their shape when sampling a bounded continuous parameter', { skip: needsWasm }, async () => {
  const api = await import(glue.href);
  await api.default({ module_or_path: await readFile(binary) });
  const source = switchModel.replace('Normal(0, 1)', 'Beta(2, 3)')
    .replace('Bernoulli(0.3)', 'iid(Bernoulli(theta), [2, 2])').replace('theta + k', 'theta + sum(k)');
  const prepared = await prepareInferenceTarget(source, 'posterior', {}, async () => api);
  const target = compileInferenceTarget(prepared);
  // At logit(theta)=0, the Beta prior plus the Jacobian has slope -1/2.
  // The binomial term contributes k-2 and the likelihood contributes -k/4.
  const w = [1, 4, 6, 4, 1].map((n, k) => n * Math.exp(-k*k/2));
  const mean = w.reduce((s, p, k) => s + p*k, 0) / w.reduce((s, p) => s+p);
  const q = Float64Array.of(0);
  assert.ok(Math.abs(target.valueGrad(q).grad[0] - (0.75 * mean - 2.5)) < 1e-12);
  const point = target.drawPoint(q, () => 0.5);
  assert.deepEqual(point.k.shape, [2, 2]);
  assert.equal(point.k.data.length, 4);
  assert.ok(point.k.data.every((x: number) => x === 0 || x === 1));
});

test('a compiled likelihood leaves the conditional prior and chart volume to the sampler', { skip: needsWasm }, async () => {
  const { compileLikelihood } = require('../../engine/gradient-inference.ts');
  const { buildLogPi } = require('../../engine/mcmc-density.ts');
  const api = await import(glue.href);
  await api.default({ module_or_path: await readFile(binary) });
  const source = `s ~ Exponential(1.0)
    scale = sqrt(s)
    x ~ Normal(0.0, scale)
    y ~ Normal(x, 1.0)
    L = likelihoodof(kernelof(y, s, x), 1.0)
    P = bayesupdate(L, lawof((s = s, x = x)))`;
  const target = await prepareInferenceTarget(source, 'P', { fit: 'mle' }, async () => api);
  const score = compileLikelihood(target, ['x', 's']);
  const ctx = orchestrator.buildDerivations(prepareSource(source).linkedBindings);
  const d = ctx.derivations.P;
  const scorer = await buildLogPi({ ...ctx, likelihoodTarget: target, likelihoodDerivation: d }, d);
  const points = [{ x: 2, s: 4 }, { x: -1, s: 0.5 }];
  const batch = scorer.priorLikBatch(points);
  for (const [i, p] of points.entries()) {
    const likelihood = -0.5 * (Math.log(2 * Math.PI) + (p.x - 1) ** 2);
    const prior = -p.s - 0.5 * (Math.log(2 * Math.PI * p.s) + p.x ** 2 / p.s);
    assert.ok(Math.abs(score(p) - likelihood) < 1e-12);
    assert.ok(Math.abs(batch.lik[i] - likelihood) < 1e-12);
    assert.ok(Math.abs(batch.prior[i] - prior) < 1e-12);
    assert.ok(Math.abs(scorer.logPi(p) - prior - likelihood) < 1e-12);
  }
});

test('INLA resolves a broad Poisson posterior whose MAP is next to a bound', { skip: needsWasm }, async () => {
  const api = await import(glue.href);
  await api.default({ module_or_path: await readFile(binary) });
  const source = `h ~ Uniform(interval(0.0, 1.0))
x ~ Normal(0.0, 1.0)
counts ~ Poisson.([0.999 + h, exp(x)])
L = likelihoodof(kernelof(counts, h, x), [1, 1])
P = bayesupdate(L, lawof((h = h, x = x)))`;
  const target = await prepareInferenceTarget(source, 'P', { fit: 'map', poissonFisher: true }, async () => api);
  const opts = { backend: 'inla', draws: 6000, inlaCurvature: 'poisson' };
  const chains = await sampleGradientChains(target, [0], 19, opts);
  const { points, diagnostics }: Chain<{ h: number; x: number }> = chains[0];
  assert.equal(diagnostics.fixedFisher, true);
  assert.equal(diagnostics.fieldSize, 1);
  const mean = (f: (p: typeof points[number]) => number) => points.reduce((s, p) => s + f(p), 0) / points.length;
  // Integrate (a + h) exp(−h) on [0,1]. Its mode is h = 0.001.
  const a = 0.999;
  const expected = (a + 2 - (2*a + 5)/Math.E) / (a + 1 - (a + 2)/Math.E);
  assert.ok(Math.abs(mean(p => p.h) - expected) < 0.02);
  assert.ok(Math.abs(mean(p => p.x ** 2) - 0.5) < 0.04);
  assert.equal(summarizeGradientChains('inla', chains).diagnostics.chainStats, undefined);
});

test('INLA Auto uses fixed information for large Poisson fields and respects explicit curvature', { skip: needsWasm }, async () => {
  const api = await import(glue.href);
  await api.default({ module_or_path: await readFile(binary) });
  const source = `x ~ iid(Normal(0.0, 1.0), 33)
y ~ Poisson.(exp.(x))
L = likelihoodof(kernelof(y, x), fill(1, 33))
P = bayesupdate(L, lawof((x = x)))`;
  const target = await prepareInferenceTarget(source, 'P', { fit: 'map', poissonFisher: true }, async () => api);
  const { runFit } = require('../../engine/point-fit.ts');
  for (const inlaCurvature of [undefined, 'observed', 'poisson']) {
    const [{ diagnostics }] = await sampleGradientChains(target, [0], 19, { backend: 'inla', draws: 200, inlaCurvature });
    const fit = runFit(target, { uncertainty: 'inla', inlaCurvature });
    assert.equal(diagnostics.fixedFisher, inlaCurvature !== 'observed');
    assert.equal(fit.fixedFisher, diagnostics.fixedFisher);
    // At x = 0 the prior and the unit Poisson rate each contribute unit precision.
    assert.ok(Math.abs(fit.curve.upper - 1.959963984540054 / Math.sqrt(2)) < 1e-6);
  }
  const fixed = Array(33).fill(false);
  fixed[32] = true;
  assert.equal(runFit(target, { uncertainty: 'inla', fixed }).fixedFisher, false);
});

test('Nested Laplace integrates a scale without a finite joint mode', { skip: needsWasm }, async () => {
  const api = await import(glue.href);
  await api.default({ module_or_path: await readFile(binary) });
  const source = `w ~ LogNormal(0.0, 0.2)
scale ~ Exponential(1.0)
b ~ iid(Normal(0.0, scale), 2)
y ~ Normal(log(w), 1.0)
L = likelihoodof(kernelof(y, w, scale, b), 0.0)
P = bayesupdate(L, lawof((w = w, scale = scale, b = b)))`;
  const target = await prepareInferenceTarget(source, 'P', {}, async () => api);
  const [{ diagnostics, points }]: Chain<{ scale: number; b: { data: Float64Array } }>[] = await sampleGradientChains(target, [0], 19, {
    backend: 'nested-laplace', draws: 4000, initPositions: [{ w: 1, scale: 1, b: [0, 0] }],
  });
  // The likelihood observes only w. Integrating out b must restore the scale prior.
  const mean = (f: (p: typeof points[number]) => number) => points.reduce((s, p) => s + f(p), 0) / points.length;
  assert.equal(diagnostics.laplaceAxis, 2);
  assert.ok(Math.abs(mean(p => p.scale) - 1) < 0.04);
  assert.ok(Math.abs(mean(p => (p.b.data[1] / p.scale) ** 2) - 1) < 0.06);
});

test('INLA integrates the free effects and restores the entire zero-sum field', { skip: needsWasm }, async () => {
  const api = await import(glue.href);
  await api.default({ module_or_path: await readFile(binary) });
  const source = `b ~ tilt(iid(Normal(0.0, 1.0), 3), Lebesgue(zerosum(3)))
y ~ Normal.(b, 1.0)
L = likelihoodof(kernelof(y, b), [1.0, -1.0, 0.0])
P = bayesupdate(L, lawof((b = b)))`;
  const target = await prepareInferenceTarget(source, 'P', { fit: 'map' }, async () => api);
  const { fitLayout, runFit } = require('../../engine/point-fit.ts');
  assert.deepEqual(fitLayout(target).map((c: { name: string }) => c.name), ['b[1]', 'b[2]']);
  const { point, curve } = runFit(target, { uncertainty: 'inla', mass: 0.95 });
  // The posterior has mean y/2 and covariance (I - 11ᵀ/3)/2.
  assert.equal(point.b.data.length, 3);
  assert.ok(Math.abs(point.b.data[1] + 0.5) < 1e-6);
  const radius = 1.959963984540054 / Math.sqrt(3);
  assert.ok(Math.abs(curve.lower - (0.5 - radius)) < 1e-6);
  assert.ok(Math.abs(curve.upper - (0.5 + radius)) < 1e-6);
  const [{ points, diagnostics }]: Chain<{ b: { data: Float64Array } }>[] = await sampleGradientChains(target, [0], 19, { backend: 'inla', draws: 6000 });
  assert.equal(diagnostics.fieldSize, 2);
  const mean = (f: (b: Float64Array) => number) => points.reduce((s, p) => s + f(p.b.data), 0) / points.length;
  assert.ok(points.every(({ b: { data: [x, y, z] } }) => x + y + z === 0));
  assert.ok(Math.abs(mean(b => b[2] ** 2) - 1/3) < 0.02);
  assert.ok(Math.abs(mean(b => b[1] * b[2]) + 1/6) < 0.02);
});

test('the provisioned WASM expands a derivative into executable JS-engine source', {
  skip: needsWasm,
}, async () => {
  const api = await import(glue.href);
  await api.default({ module_or_path: await readFile(binary) });
  const source = 'x = 3.0\nresult = gradient(x * x, rate = x).rate';
  const model = await prepareSource(source, {}, async () => api);
  assert.deepEqual(model.diagnostics.filter((diagnostic: { severity: string }) => diagnostic.severity === 'error'), []);
  const state = orchestrator.buildDerivations(model.linkedBindings);
  assert.equal(state.fixedValues.get('result'), 6); // d(x²)/dx = 2x at x = 3.
});

test('a gradient target retains an imported data file and differentiates the chart volume', { skip: needsWasm }, async () => {
  const api = await import(glue.href);
  await api.default({ module_or_path: await readFile(binary) });
  const source = 'm=load_module("sub/model.flatppl")\nselected=m.prior';
  const opts = { path: 'example/main.flatppl', bundle: {
    sources: { 'example/sub/model.flatppl': 'rate=load_data("rate.json",posreals)\nprior=Exponential(rate)' },
    files: { 'example/sub/rate.json': new TextEncoder().encode('2.5') },
  } };
  let preparations = 0;
  const t = compileInferenceTarget(await prepareInferenceTarget(source, 'selected', opts, async () => {
    preparations++; return api;
  }));
  for (const z of [-0.5, 0.4]) {
    const q = Float64Array.of(z), x = Math.exp(z), result = t.valueGrad(q);
    assert.ok(Math.abs(result.value - (Math.log(2.5) - 2.5 * x + z)) < 1e-12);
    assert.ok(Math.abs(result.grad[0] - (1 - 2.5 * x)) < 1e-12);
    assert.equal(t.constrain(q), x);
    assert.ok(Math.abs(t.unconstrain(x)[0] - z) < 1e-12);
  }
  assert.equal(preparations, 1);
  const bounded = await prepareInferenceTarget('hi=load_data("sub/rate.json",posreals)\nP=Uniform(interval(0.0,hi))',
    'P', opts, async () => api);
  assert.deepEqual(bounded.domain, { set: 'interval', lo: 0, hi: 2.5 });
  assert.equal(compileInferenceTarget(bounded).constrain(Float64Array.of(0)), 1.25);
  const inline = await prepareInferenceTarget('P=Uniform(interval(0.0,2.0*load_data("sub/rate.json",posreals)))',
    'P', opts, async () => api);
  assert.equal(compileInferenceTarget(inline).constrain(Float64Array.of(0)), 2.5);
});

test('a joint target uses indexed data bounds and a table-derived Normal mean', { skip: needsWasm }, async () => {
  const api = await import(glue.href);
  await api.default({ module_or_path: await readFile(binary) });
  const source = `settings=load_data("settings.json",cartprod(limits=cartpow(reals,2)))
rows=load_data("rows.csv",cartpow(cartprod(v=reals),2))
P=joint(x=Uniform(interval(settings.limits[1],settings.limits[2])),z=Normal(sum(rows.v),1.0))`;
  const opts = { path: 'main.flatppl', bundle: { sources: {
    'settings.json': '{"limits":[1,4]}', 'rows.csv': 'v\n2\n3\n',
  } } };
  const t = compileInferenceTarget(await prepareInferenceTarget(source, 'P', opts, async () => api));
  const q = new Float64Array(2);
  assert.equal(t.constrain(q).x, (1 + 4) / 2);
  assert.equal(t.valueGrad(q).grad[1], 2 + 3);
});

test('constrained vector targets round-trip through their charts', { skip: needsWasm }, async () => {
  const api = await import(glue.href);
  await api.default({ module_or_path: await readFile(binary) });
  for (const [source, dimension, invalid = [2, 4, 0]] of [
    ['P=Dirichlet([2.0,3.0,4.0])', 2],
    ['P=tilt(iid(Normal(0.0,1.0),3),Lebesgue(zerosum(3)))', 2],
    ['P=tilt(iid(Normal(0.0,1.0),3),Lebesgue(ordered(3)))', 3],
    ['P=Lebesgue(cartpow(stdsimplex(3),2))', 4, [[0.2, 0.3, 0.4], [0.2, 0.3, 0.5]]],
  ] as const) {
    const target = compileInferenceTarget(await prepareInferenceTarget(source, 'P', {}, async () => api));
    assert.equal(target.dimension, dimension);
    const q = new Float64Array(dimension).fill(0.3);
    assert.ok(target.unconstrain(target.constrain(q)).every((x: number, i: number) => Math.abs(x - q[i]) < 1e-12));
    assert.throws(() => target.unconstrain(invalid), /requires a value in/);
    const grad = target.valueGrad(q).grad;
    for (let i = 0; i < dimension; i++) {
      const step = q.slice();
      step[i] += 1e-5; const plus = target.valueGrad(step).value;
      step[i] -= 2e-5; const minus = target.valueGrad(step).value;
      assert.ok(Math.abs(grad[i] - (plus - minus) / 2e-5) < 1e-7);
    }
  }
});

test('Poisson Fisher uses the origin or an explicit start regardless of P_input', { skip: needsWasm }, async () => {
  const api = await import(glue.href);
  await api.default({ module_or_path: await readFile(binary) });
  const source = `x ~ Normal(0.0, 1.0)
counts ~ Poisson.([exp(x), 2 * exp(x)])
P = restrict(lawof((x=x, counts=counts)), (counts=[0, 1]))
P_input = (x=log(2.0))`;
  const plain = await prepareInferenceTarget(source, 'P', {}, async () => api);
  const prepared = await prepareInferenceTarget(source, 'P', { poissonFisher: true }, async () => api);
  assert.equal(plain.poissonFisher, undefined);
  assert.equal(prepared.source, plain.source);
  // In log coordinates each rate contributes itself, the Normal prior adds one.
  const origin = preparePoissonFisher(prepared);
  assert.equal(origin.center[0], 0);
  assert.ok(Math.abs(origin.factor[0] ** 2 - (1 + 2 + 1)) < 1e-8);
  const explicit = preparePoissonFisher(prepared, { x: Math.log(2) });
  assert.equal(explicit.center[0], Math.log(2));
  assert.ok(Math.abs(explicit.factor[0] ** 2 - (2 + 4 + 1)) < 1e-8);
});

test('MGVI and NUTS use the same Gaussian prior coordinates and return model points', { skip: needsWasm }, async () => {
  const api = await import(glue.href);
  await api.default({ module_or_path: await readFile(binary) });
  const source = `x ~ Normal(1.0, 2.0)
y ~ Normal(x, 1.0)
P = bayesupdate(likelihoodof(kernelof(y, x), 6.0), lawof((x=x)))
P_input = (x=3.0)`;
  const prepared = await prepareInferenceTarget(source, 'P', { fisher: true }, async () => api);
  const renamed = await prepareInferenceTarget(source.replace('P_input', 'example'), 'P', { fisher: true }, async () => api);
  assert.deepEqual(prepareFisher(prepared), prepareFisher(renamed));
  const { center, factor } = prepareFisher(prepared, { x: 3 });
  // x = 1 + 2z. The standardized posterior has precision 1 + 2².
  assert.equal(center[0], 1);
  assert.ok(Math.abs(factor[0] ** 2 - 5) < 1e-10);
  for (const opts of [{ backend: 'mgvi', solver: 'cg' }, { backend: 'nuts', metric: 'priorFisher', warmup: 100 }]) {
    const chains = await sampleGradientChains(prepared, [0], 19, { ...opts, draws: 1000 });
    const { points } = chains[0];
    const mean = points.reduce((s: number, p: { x: number }) => s + p.x, 0) / points.length;
    assert.ok(Math.abs(mean - 5) < 0.2); // (1/4 + 6) / (1/4 + 1)
    const { diagnostics } = summarizeGradientChains(opts.backend, chains);
    if (opts.backend === 'mgvi') {
      assert.equal(diagnostics.approximate, true);
      assert.equal(diagnostics.chainStats, undefined);
    }
  }
});

test('a score-only observation needs explicit selection of approximate curvature', { skip: needsWasm }, async () => {
  const api = await import(glue.href);
  await api.default({ module_or_path: await readFile(binary) });
  const source = `x ~ Normal(0, 2)
w = logweighted(-0.5 * (x - 3)^2, Dirac(0))
P = bayesupdate(likelihoodof(functionof(w, x), 0), lawof((x=x)))
P_input = (x=2.4)`;
  await assert.rejects(prepareInferenceTarget(source, 'P', { fisher: true }, async () => api), /Fisher/);
  const p = await prepareInferenceTarget(source, 'P', {}, async () => api);
  const opts = { backend: 'mgvi', mgviMetric: 'lbfgs', draws: 4000 };
  const chains = await sampleGradientChains(p, [0], 19, opts);
  const { points } = chains[0], { diagnostics } = summarizeGradientChains('mgvi', chains);
  assert.equal(diagnostics.solver, 'lbfgs');
  // The precision is 1/4 + 1 and the likelihood contributes 3 to the linear term.
  const mean = points.reduce((s: number, p: { x: number }) => s + p.x, 0) / points.length;
  const variance = points.reduce((s: number, p: { x: number }) => s + (p.x - mean) ** 2, 0) / points.length;
  assert.ok(Math.abs(mean - 2.4) < 0.08);
  assert.ok(Math.abs(variance - 0.8) < 0.1);
});

test('Fisher propagates a positive power through a conditional prior', { skip: needsWasm }, async () => {
  const api = await import(glue.href);
  await api.default({ module_or_path: await readFile(binary) });
  const source = `v ~ InverseGamma(1, 1)
s = sqrt(v)
x ~ Normal(0, s)
y ~ Normal(x, s)
P = bayesupdate(likelihoodof(kernelof(y, s, x), 1.0), lawof((s=s, x=x)))`;
  const p = await prepareInferenceTarget(source, 'P', { fisher: true }, async () => api);
  const t = compileInferenceTarget(p);
  // 1/v is standard Exponential, so its median is log(2).
  const q = Float64Array.of(0, 0.5), point = t.constrain(q);
  assert.ok(Math.abs(point.s - 1 / Math.sqrt(Math.LN2)) < 1e-9);
  assert.ok(Math.abs(point.x - point.s / 2) < 1e-9);
  const back = t.unconstrain(point), { grad } = t.valueGrad(q);
  for (let i = 0; i < q.length; i++) {
    assert.ok(Math.abs(back[i] - q[i]) < 1e-9);
    const lo = q.slice(), hi = q.slice();
    lo[i] -= 1e-5;
    hi[i] += 1e-5;
    assert.ok(Math.abs(grad[i] - (t.score(hi) - t.score(lo)) / 2e-5) < 1e-7);
  }
});

test('Fisher counts multinomial trials after the truncated Cauchy transform', { skip: needsWasm }, async () => {
  const api = await import(glue.href);
  await api.default({ module_or_path: await readFile(binary) });
  const source = `x ~ normalize(truncate(Cauchy(0, 2), interval(0, inf)))
y ~ Multinomial(9, [x / (1 + x), 1 / (1 + x)])
P = bayesupdate(likelihoodof(kernelof(y, x), [6, 3]), lawof((x=x)))`;
  const p = await prepareInferenceTarget(source, 'P', { fisher: true }, async () => api);
  const { center, factor } = prepareFisher(p, { x: 2 });
  // At the median dx/dz = sqrt(2π). Nine trials contribute
  // 9 (dp/dz)² / (p (1-p)) = π, with p = 2/3 and dp/dx = 1/9.
  assert.ok(Math.abs(center[0]) < 1e-10);
  assert.ok(Math.abs(factor[0] ** 2 - (1 + Math.PI)) < 1e-9);
  assert.ok(Math.abs(compileInferenceTarget(p).valueGrad(center).grad[0]) < 1e-10);
});

test('Fisher sums over all categories of every broadcast observation', { skip: needsWasm }, async () => {
  const api = await import(glue.href);
  await api.default({ module_or_path: await readFile(binary) });
  for (const [law, data] of [['Categorical', [1, 3]], ['Categorical0', [0, 2]]]) {
    const source = `x ~ Normal(0, 1)
rating(z) = ${law}([invlogit(z), 0.5 * invlogit(-z), 0.5 * invlogit(-z)])
y ~ rating.([1, 2] .* x)
P = bayesupdate(likelihoodof(kernelof(y, x), [${data}]), lawof((x=x)))`;
    const p = await prepareInferenceTarget(source, 'P', { fisher: true }, async () => api);
    const { factor } = prepareFisher(p, { x: 0 });
    // At zero p = (1/2, 1/4, 1/4), dp/dz = (1/4, -1/8, -1/8).
    // The two predictors have slopes 1 and 2.
    assert.ok(Math.abs(factor[0] ** 2 - (1 + (1 + 4) / 4)) < 1e-10);
  }
});

test('Fisher combines a simplex and truncated priors with a shared NB2 shape', { skip: needsWasm }, async () => {
  const api = await import(glue.href);
  await api.default({ module_or_path: await readFile(binary) });
  const source = `s = elementof(posreals)
w = elementof(stdsimplex(3))
r = elementof(interval(0, 3))
y ~ NegativeBinomial2.(r .* w, 1 / s^2)
prior = joint(s=truncate(Normal(0, 1), posreals), w=Dirichlet([1.0, 2.0, 2.0]),
              r=truncate(LogNormal(0, 1), interval(0, 3)))
P = bayesupdate(likelihoodof(kernelof(y, s, w, r), [1, 2, 0]), prior)
P_domain = cartprod(s=posreals, w=stdsimplex(3), r=interval(0, 3))`;
  const p = await prepareInferenceTarget(source, 'P', { fisher: true }, async () => api);
  const t = compileInferenceTarget(p);
  assert.equal(t.dimension, 4);
  const q = new Float64Array(4), x = t.constrain(q);
  // The first split has law Beta(1,4). The remaining split is symmetric.
  assert.ok(Math.abs(x.w.data[0] - (1 - 0.5 ** 0.25)) < 1e-10);
  assert.ok(Math.abs(x.w.data[1] - x.w.data[2]) < 1e-10);
  assert.ok(x.r > 0 && x.r < 3 && x.s > 0);
  const back = t.unconstrain(x), { grad } = t.valueGrad(q);
  const { factor } = prepareFisher(p, x);
  assert.ok(factor.every(Number.isFinite));
  for (let i = 0; i < q.length; i++) {
    assert.ok(Math.abs(back[i]) < 1e-9);
    const lo = q.slice(), hi = q.slice();
    lo[i] -= 1e-5;
    hi[i] += 1e-5;
    assert.ok(Math.abs(grad[i] - (t.score(hi) - t.score(lo)) / 2e-5) < 1e-7);
  }
});

test('Fisher uses the Poisson mean curvature for fractional counts and iid Uniform priors', { skip: needsWasm }, async () => {
  const api = await import(glue.href);
  await api.default({ module_or_path: await readFile(binary) });
  const source = `hep=standard_module("particle-physics", "0.1")
limits=interval(0.0, 2.0)
x~iid(Uniform(limits), 2)
K=functionof(hep.ContinuedPoisson.(x),x)
P=bayesupdate(likelihoodof(K,[0.5, 1.5]), lawof((x=x)))`;
  const p = await prepareInferenceTarget(source, 'P', { fisher: true }, async () => api);
  const { center, factor } = prepareFisher(p, { x: [1, 1] });
  // At z = 0, rate = 1 and d(rate)/dz = 2/sqrt(2*pi).
  assert.ok(Math.abs(factor[0] ** 2 - (1 + 2 / Math.PI)) < 1e-10);
  const { grad } = compileInferenceTarget(p).valueGrad(center);
  assert.ok(Math.abs(grad[0] + 1 / Math.sqrt(2 * Math.PI)) < 1e-10);
  assert.ok(Math.abs(grad[1] + grad[0]) < 1e-10);
});

test('Fisher initialization avoids a zero observation scale at the prior origin', { skip: needsWasm }, async () => {
  const api = await import(glue.href);
  await api.default({ module_or_path: await readFile(binary) });
  const source = `x ~ Normal(0.0, 1.0)
y ~ Normal(0.0, abs(x))
P = bayesupdate(likelihoodof(kernelof(y, x), 1.0), lawof((x=x)))`;
  const prepared = await prepareInferenceTarget(source, 'P', { fisher: true }, async () => api);
  const fit = prepareFisher(prepared, undefined, 73);
  assert.deepEqual(fit, prepareFisher(prepared, undefined, 73));
  assert.ok(Number.isFinite(fit.factor[0]));
  assert.notEqual(fit.center[0], 0);
});

test('a Beta prior and an inferred Normal scale give the standardized score and Fisher', { skip: needsWasm }, async () => {
  const api = await import(glue.href);
  await api.default({ module_or_path: await readFile(binary) });
  const source = `s ~ Beta(2.0, 3.0)
y ~ Normal(0.0, s)
P = bayesupdate(likelihoodof(kernelof(y, s), 0.5), lawof((s=s)))`;
  const prepared = await prepareInferenceTarget(source, 'P', { fisher: true }, async () => api);
  const t = compileInferenceTarget(prepared);
  const q = Float64Array.of(-0.4), h = 1e-5;
  const s = t.constrain(q), lo = Float64Array.of(q[0] - h), hi = Float64Array.of(q[0] + h);
  const ds = (t.constrain(hi).s - t.constrain(lo).s) / (2 * h);
  const { center, factor } = prepareFisher(prepared, s);
  assert.ok(Math.abs(center[0] - q[0]) < 1e-9);
  assert.ok(Math.abs(factor[0] ** 2 - (1 + 2 * (ds / s.s) ** 2)) < 1e-7);
  assert.ok(Math.abs(t.valueGrad(q).grad[0] - (t.score(hi) - t.score(lo)) / (2 * h)) < 1e-7);
});

test('conditional prior coordinates differentiate through both distribution parameters', { skip: needsWasm }, async () => {
  const api = await import(glue.href);
  await api.default({ module_or_path: await readFile(binary) });
  for (const prior of ['Gamma', 'Beta']) {
    const source = `a ~ LogNormal(1.0, 0.2)
b ~ LogNormal(0.5, 0.3)
x ~ ${prior}(a, b)
y ~ Normal(x, 1.3)
P = bayesupdate(likelihoodof(kernelof(y, a, b, x), 1.0), lawof((a=a, b=b, x=x)))`;
    const prepared = await prepareInferenceTarget(source, 'P', { fisher: true }, async () => api);
    const t = compileInferenceTarget(prepared);
    const q = Float64Array.of(-0.25, 0.25, -0.1);
    const { grad } = t.valueGrad(q);
    const back = t.unconstrain(t.constrain(q));
    for (let i = 0; i < q.length; i++) {
      assert.ok(Math.abs(q[i] - back[i]) < 1e-9);
      const lo = q.slice(), hi = q.slice();
      lo[i] -= 1e-5;
      hi[i] += 1e-5;
      assert.ok(Math.abs(grad[i] - (t.score(hi) - t.score(lo)) / 2e-5) < 1e-7);
    }
  }
});

test('fixed Gaussian table rows use QR only for a well-conditioned design', { skip: needsWasm }, async () => {
  const api = await import(glue.href);
  await api.default({ module_or_path: await readFile(binary) });
  const source = `d=load_data("rows.csv",cartpow(cartprod(x=reals,z=reals,y=reals),12))
a ~ Normal(0.0,1.0)
b ~ Normal(0.0,1.0)
y ~ Normal.(d.x .* a .+ d.z .* b, 1.0)
K=kernelof(record(y=y),a=a,b=b)
P=bayesupdate(likelihoodof(K,record(y=d.y)),lawof(record(a=a,b=b)))`;
  for (const regular of [true, false]) {
    const rows = Array.from({ length: 12 }, (_, i) => {
      const x = i - 5, z = regular ? i * i % 7 - 3 : 2 * x + 1e-12 * (i % 3);
      return [x, z, i * 13 % 5 - 2];
    });
    const csv = ['x,z,y', ...rows.map(row => row.join(','))].join('\n');
    const opts = { path: 'model.flatppl', bundle: { sources: { 'rows.csv': csv } } };
    const prepared = await prepareInferenceTarget(source, 'P', opts, async () => api);
    assert.equal(prepared.source.includes('qr('), regular);
    const target = compileInferenceTarget(prepared);
    for (const [a, b] of [[-0.4, 0.6], [2, 1.75]]) {
      const residual = rows.map(([x, z, y]) => y - a * x - b * z);
      const value = -7 * Math.log(2 * Math.PI) - (a * a + b * b + residual.reduce((s, r) => s + r * r, 0)) / 2;
      const result = target.valueGrad(Float64Array.of(a, b));
      assert.ok(Math.abs(result.value - value) < 1e-9);
      assert.ok(Math.abs(result.grad[0] - residual.reduce((g, r, i) => g + r * rows[i][0], -a)) < 1e-9);
      assert.ok(Math.abs(result.grad[1] - residual.reduce((g, r, i) => g + r * rows[i][1], -b)) < 1e-9);
    }
  }
});

test('large finite Gaussian predictors remain finite through QR', { skip: needsWasm }, async () => {
  const api = await import(glue.href);
  await api.default({ module_or_path: await readFile(binary) });
  const source = `x=[1.0,-1.0,1.0,-1.0,1.0,-1.0,1.0,-1.0,1.0,-1.0,1.0,-1.0,1.0,-1.0,1.0,-1.0]
obs=[-1.0,0.0,1.0,-1.0,0.0,1.0,-1.0,0.0,1.0,-1.0,0.0,1.0,-1.0,0.0,1.0,-1.0]
a=elementof(reals)
y~Normal.(x .* a,1e307)
K=kernelof(record(y=y),a=a)
P=bayesupdate(likelihoodof(K,record(y=obs)),Lebesgue(cartprod(a=reals)))`;
  const prepared = await prepareInferenceTarget(source, 'P', {}, async () => api);
  assert.ok(prepared.source.includes('qr('));
  // Every row is six standard deviations from the mean. The unscaled
  // design norm times a is 4 * 6e307 and overflows before standardization.
  const result = compileInferenceTarget(prepared).valueGrad(Float64Array.of(6e307));
  assert.ok(Math.abs(result.value - 16 * (-Math.log(1e307) - Math.log(2 * Math.PI) / 2 - 18)) < 1e-8);
  assert.ok(Math.abs(result.grad[0] / 1e-306 + 9.6) < 1e-11);
});

test('the WASM gradient target differentiates a scan with record state', { skip: needsWasm }, async () => {
  const api = await import(glue.href);
  await api.default({ module_or_path: await readFile(binary) });
  const source = `step(s, t, a) = record(x = s.x + a * t)
weight(a) = sum(scan(step, record(x = a), [1.0, 2.0], a).x)
P = logweighted(weight, Normal(0.0, 1.0))`;
  const target = compileInferenceTarget(await prepareInferenceTarget(source, 'P', {}, async () => api));
  // The two states are 2a and 4a. Their sum tilts the Normal log density by 6a.
  for (const a of [-1, 0, 1.5, 6]) {
    const { value, grad } = target.valueGrad(Float64Array.of(a));
    assert.ok(Math.abs(value - (6 * a - a * a / 2 - Math.log(2 * Math.PI) / 2)) < 1e-12);
    assert.ok(Math.abs(grad[0] - (6 - a)) < 1e-12);
  }
});

test('Fisher preserves the Jacobian of a scaled t prior and a repeated half t', { skip: needsWasm }, async () => {
  const api = await import(glue.href);
  await api.default({ module_or_path: await readFile(binary) });
  const source = `x ~ locscale(StudentT(1), 2, 3)
s ~ iid(normalize(truncate(StudentT(1), interval(0,inf))),2)
y ~ Normal(x + sum(s),1.0)
P=bayesupdate(likelihoodof(kernelof(y,x,s),5.0),lawof((x=x,s=s)))`;
  const prepared = await prepareInferenceTarget(source, 'P', { fisher: true }, async () => api);
  const target = compileInferenceTarget(prepared);
  const { center } = prepareFisher(prepared, { x: 2, s: [1, 1] });
  const { grad } = target.valueGrad(center);
  // At their medians both standard Cauchy and half-Cauchy have dx/dz = π φ(0).
  for (const [i, scale] of [3, 1, 1].entries()) {
    assert.ok(Math.abs(center[i]) < 1e-10);
    assert.ok(Math.abs(grad[i] - scale * Math.sqrt(Math.PI / 2)) < 1e-8);
  }
});

test('the half Student prior chart keeps both tails inside its support', { skip: needsWasm }, async () => {
  const api = await import(glue.href);
  await api.default({ module_or_path: await readFile(binary) });
  const source = `x ~ normalize(truncate(locscale(StudentT(3), 0, 36), interval(0, inf)))
y ~ Normal(x, 1)
P = bayesupdate(likelihoodof(kernelof(y, x), 1.0), lawof((x=x)))`;
  const target = compileInferenceTarget(await prepareInferenceTarget(source, 'P', { fisher: true }, async () => api));
  for (const z of [-8.6, 8.6]) {
    const q = Float64Array.of(z);
    const point = target.constrain(q);
    assert.ok(point.x > 0 && Number.isFinite(point.x));
    assert.ok(Math.abs(target.unconstrain(point)[0] - z) < 1e-10);
    assert.ok(Number.isFinite(target.valueGrad(q).grad[0]));
  }
  assert.ok(!Number.isFinite(target.unconstrain({ x: -1 })[0]));
});

test('the Student t metric includes the cross term between log scale and degrees of freedom', { skip: needsWasm }, async () => {
  const api = await import(glue.href);
  await api.default({ module_or_path: await readFile(binary) });
  const source = `x ~ Normal(0.0,1.0)
y ~ iid(locscale(StudentT(1+exp(x)),0.0,exp(x)),3)
P=bayesupdate(likelihoodof(kernelof(y,x),[0.0,1.0,2.0]),lawof((x=x)))`;
  const p = await prepareInferenceTarget(source, 'P', { fisher: true }, async () => api);
  const { factor } = prepareFisher(p, { x: 0 });
  // nu = 2. Integrate the squared directional score using its quantile.
  // U = |Y|/sqrt(2 + Y²) is uniform by the t(2) CDF.
  const { integral } = require('../../engine/scalar-quadrature.ts');
  const expected = integral((t: number) => {
    const u = -Math.expm1(-t);
    const scale = 3 * u * u - 1;
    const nu = 0.75 - Math.LN2 + (Math.log1p(u) - t) / 2 + 0.75 * u * u;
    return Math.exp(-t) * (scale + nu) ** 2;
  }, 0, 48, 6);
  assert.ok(Math.abs(factor[0] ** 2 - (1 + 3 * expected)) < 1e-10);
});

test('mixture information marginalizes coincident zeros and ignores a common weight scale', { skip: needsWasm }, async () => {
  const api = await import(glue.href);
  await api.default({ module_or_path: await readFile(binary) });
  const source = `x ~ Normal(0,1)
p = invlogit(x)
M = normalize(superpose(weighted(2*p,Binomial(1,0.5)),weighted(2*(1-p),Dirac(0))))
y ~ iid(M,3)
P = bayesupdate(likelihoodof(kernelof(y,x),[0,1,1]),lawof((x=x)))`;
  const p = await prepareInferenceTarget(source, 'P', { fisher: true }, async () => api);
  const { factor } = prepareFisher(p, { x: 0 });
  // P(Y=1) = p/2 = 1/4, with derivative 1/8.
  assert.ok(Math.abs(factor[0] ** 2 - 1.25) < 1e-10);
});

test('the Fisher integral uses overlap between Normal components', { skip: needsWasm }, async () => {
  const api = await import(glue.href);
  await api.default({ module_or_path: await readFile(binary) });
  const source = `w ~ Dirichlet([1.0,1.0])
y ~ iid(ksuperpose(Normal,w,table(mu=[-1.0,1.0],sigma=[1.0,1.0])),2)
P = bayesupdate(likelihoodof(kernelof(y,w),[-2.0,1.0]),lawof((w=w)))`;
  const p = await prepareInferenceTarget(source, 'P', { fisher: true }, async () => api);
  const { factor } = prepareFisher(p, { w: [0.5, 0.5] });
  // The weight score at equal weights is -2 tanh(y). The first weight is Φ(z).
  const { integral } = require('../../engine/scalar-quadrature.ts');
  const moment = integral((y: number) => Math.tanh(y) ** 2 * Math.exp(-0.5 * (y - 1) ** 2), -11, 11, 8);
  assert.ok(Math.abs(factor[0] ** 2 - (1 + 8 * moment / (2 * Math.PI) ** 1.5)) < 1e-8);
});

test('geoVI uses the same Bernoulli information in probability and logit coordinates', { skip: needsWasm }, async () => {
  const api = await import(glue.href);
  await api.default({ module_or_path: await readFile(binary) });
  for (const law of ['Bernoulli.(invlogit.([x]))', 'reg.BernoulliLogitGLM(array([1.0],[1,1],[1,2]), x, [0.0])']) {
    const source = `reg = standard_module("regression","0.1")
x ~ Normal(0.0,1.0)
y ~ ${law}
P = bayesupdate(likelihoodof(kernelof(y,x),[1]),lawof((x=x)))`;
    const prepared = await prepareInferenceTarget(source, 'P', { fisher: true, geometric: true }, async () => api);
    const { factor } = prepareFisher(prepared, { x: 0 });
    // Prior precision 1 plus p(1-p) at p = 1/2.
    assert.ok(Math.abs(factor[0] ** 2 - 1.25) < 1e-10, law + ' ' + factor[0] ** 2);
  }
});

test('geoVI and Gaussian importance proposals return model draws in the original chart', { skip: needsWasm }, async () => {
  const api = await import(glue.href);
  await api.default({ module_or_path: await readFile(binary) });
  const source = `x ~ Normal(1.0,2.0)
y ~ Normal(x,1.0)
P=bayesupdate(likelihoodof(kernelof(y,x),6.0),lawof((x=x)))`;
  // N(5, 0.8) in model coordinates. Each fit gives the exact Gaussian here.
  for (const [backend, importance] of [['geovi', false], ['geovi', true], ['mgvi', true], ['pathfinder', true]]) {
    const prepared = await prepareInferenceTarget(source, 'P',
      { fisher: backend !== 'pathfinder', geometric: backend === 'geovi' }, async () => api);
    const chains = await sampleGradientChains(prepared, [0], 73, { backend, importance, draws: 1000 });
    const { diagnostics } = summarizeGradientChains(backend, chains);
    const mean = chains[0].points.reduce((s: number, p: { x: number }) => s + p.x / 1000, 0);
    assert.ok(Math.abs(mean - 5) < 0.15);
    assert.equal(diagnostics.chainStats, undefined);
    if (importance) assert.ok(Math.abs(diagnostics.importanceEss - 1000) < 1e-8);
    else assert.equal(diagnostics.importanceEss, undefined);
    if (backend === 'geovi') assert.ok(diagnostics.maxResidual < 1e-10);
  }
});
