'use strict';

const { test } = require('node:test');
const assert = require('node:assert/strict');
const { compileInferenceTarget, preparePoissonFisher, sampleGradientChains, summarizeGradientChains } = require('../gradient-inference.ts');
const { prepareInferenceTarget, prepareSource } = require('../index.ts');
const { inBothModes } = require('./_perf-helpers.ts');

const target = {
  dimension: 2, input: 'q', outputs: { value: 'value', gradient: 'grad', point: 'point' },
  domain: { set: 'record', fields: [{ name: 'shift', set: { set: 'reals' } }, { name: 'scale', set: { set: 'posreals' } }] },
  source: `q = elementof(cartpow(reals, 2))
inputs = q
shift = q[1]
scale = exp(q[2])
energy = (shift^2 + scale^2) / 2.0
lp = q[2] - energy
g = [-shift, 1.0 - scale^2]
point = (shift=shift, scale=scale)
outputs = (value=lp, grad=g, point=point)`,
  inverse: { input: 'point', source: `point = elementof(cartprod(shift=reals, scale=posreals))
inputs = point
outputs = [point.shift, log(point.scale)]` },
};

inBothModes('a checked target retains the condition on every projection', 'evaluate.numericPrograms', () => {
  const source = target.source.replace('outputs = ', 'outputs = checked(checked(') + ', shift > 0.0), shift < 2.0)';
  const compiled = compileInferenceTarget({ ...target, source });
  const q = Float64Array.of(1, 0);
  assert.equal(compiled.score(q), -1);
  assert.deepEqual([...compiled.valueGrad(q).grad], [-1, 0]);
  assert.equal(compiled.constrain(q).scale, 1);
  for (const x of [0, 2]) {
    const bad = Float64Array.of(x, 0);
    assert.throws(() => compiled.score(bad), /assertion failed/);
    assert.throws(() => compiled.valueGrad(bad), /assertion failed/);
    assert.throws(() => compiled.constrain(bad), /assertion failed/);
  }
  assert.equal(compiled.valueGrad(q).value, -1);
});

test('preparation supplies the typed data at each original inline call', async () => {
  const source = '% 📐\nflags=load_data("flags.json",cartpow(booleans,2))\nP=Uniform(interval(0.0,2.0*load_data("hi.json",posreals)))';
  const opts = { path: 'example/model.flatppl', bundle: { sources: {
    'example/flags.json': '[true,false]', 'example/hi.json': '4.0',
  } } };
  const wasm = async () => ({
    prepare_inference_target(text: string) {
      const { fixedCalls } = JSON.parse(text);
      return JSON.stringify({ sources: {}, fixedCalls });
    },
  });
  const direct = await prepareInferenceTarget(source, 'P', opts, wasm);
  assert.deepEqual(direct.fixedCalls[opts.path], { [source.indexOf('load_data')]: [true, false],
    [source.lastIndexOf('load_data')]: 4 });
  const { execution } = prepareSource(source, opts);
  const input = execution.inferenceInput();
  assert.equal(execution.inferenceInput(), input);
  assert.deepEqual(await prepareInferenceTarget(source, 'P', opts, wasm, input), direct);
  opts.bundle.sources['example/hi.json'] = '7.0';
  const updated = prepareSource(source, opts).execution.inferenceInput();
  assert.equal(updated.fixedCalls[opts.path][source.lastIndexOf('load_data')], 7);
});

test('a binding named after the target does not supply an initial position', async () => {
  const source = 'P = Normal(0.0, 1.0)\nP_input = 17.0';
  const prepared = await prepareInferenceTarget(source, 'P', {}, async () => ({
    prepare_inference_target: () => JSON.stringify({ sources: {}, fisher: {} }),
  }));
  assert.equal(prepared.fisher.point, undefined);
});

inBothModes('Poisson Fisher combines correlated rate information and the residual curvature', 'evaluate.numericPrograms', () => {
  const prepared = { ...target, poissonFisher: {
    source: `q = elementof(cartpow(reals, 2))
inputs = q
rates = [exp(q[1] + 2.0 * q[2]), exp(q[1] - q[2])]
residual = -0.5 * (q[1]^2 + q[2]^2)
outputs = (rates=rates, residual=residual, residualGradient=[-q[1], -q[2]])`,
  } };
  // X has rows (1, 2), (1, -1). At the free-coordinate origin P = I + XᵀX.
  const { center, factor: L } = preparePoissonFisher(prepared);
  assert.deepEqual(center, Float64Array.of(0, 0));
  assert.ok(Math.abs(L[0] ** 2 - 3) < 1e-8);
  assert.ok(Math.abs(L[0] * L[2] - 1) < 1e-8);
  assert.ok(Math.abs(L[2] ** 2 + L[3] ** 2 - 6) < 1e-8);
  const explicit = preparePoissonFisher(prepared, { shift: 0, scale: 2 });
  assert.ok(Math.abs(explicit.factor[0] ** 2 - (1 + 4 + 0.5)) < 1e-8);
  assert.throws(() => preparePoissonFisher(target), /independent Poisson/);
});

test('Poisson Fisher retains the Gamma posterior in the original positive chart', async () => {
  // Gamma(2, 1) prior, one count of 4. In q = log(rate) the chart adds q.
  const prepared = { ...target, dimension: 1, domain: { set: 'posreals' },
    source: `q = elementof(cartpow(reals, 1))
inputs = q
rate = exp(q[1])
outputs = (value=6 * q[1] - 2 * rate, grad=[6 - 2 * rate], point=rate)`,
    poissonFisher: { source: `q = elementof(cartpow(reals, 1))
inputs = q
rate = exp(q[1])
outputs = (rates=[rate], residual=2 * q[1] - rate, residualGradient=[2 - rate])` },
  };
  const { factor } = preparePoissonFisher(prepared);
  assert.ok(Math.abs(factor[0] ** 2 - 2) < 1e-8);
  const opts = { backend: 'nuts', metric: 'fisher', warmup: 200, draws: 1000 };
  const chains = await sampleGradientChains(prepared, [0, 1], 17, opts);
  const result = summarizeGradientChains('nuts', chains);
  const mean = result.samples.reduce((a: number, x: number) => a + x, 0) / result.samples.length;
  // Gamma(6, 2) has mean 3 and variance 1.5.
  assert.ok(Math.abs(mean - 3) < 5 * Math.sqrt(1.5 / result.diagnostics.perParam[''].essBulk));
  for (const chain of result.diagnostics.chainStats) assert.equal(chain.divergences, 0);
});

test('one dynamic score and gradient share the model chart', () => {
  const compiled = compileInferenceTarget(target);
  for (const q of [Float64Array.of(0.7, -0.5), Float64Array.of(-1.3, 0.6)]) {
    const r = compiled.valueGrad(q);
    const s = Math.exp(q[1]);
    assert.ok(Math.abs(r.value - (q[1] - (q[0] ** 2 + s * s) / 2)) < 1e-14);
    assert.equal(compiled.score(q), r.value);
    assert.deepEqual(r.grad, Float64Array.of(-q[0], 1 - s * s));
    const p = compiled.constrain(q);
    assert.deepEqual(p, { shift: q[0], scale: s });
    const z = compiled.unconstrain(p);
    assert.ok(Math.abs(z[1] - q[1]) < 1e-15);
    assert.equal(z[0], q[0]);
  }
});

inBothModes('a named scan callback reads its fixed record fields in a gradient target', 'evaluate.numericPrograms', () => {
  const compiled = compileInferenceTarget({ ...target, dimension: 1, source: `
q = elementof(cartpow(reals, 1))
inputs = q
f(t) = record(x = t + t, c = 2.0)
r = scan((s, t) -> f(s.x + t), record(x = q[1], c = 1.0), [1.0, 2.0])
value = sum(r.x) + sum(r.c)
outputs = record(value = value, grad = [6.0], point = q[1])` });
  for (const a of [-1, 3]) {
    const q = Float64Array.of(a);
    assert.equal(compiled.score(q), 6 * a + 14);
    assert.deepEqual(compiled.valueGrad(q), { value: 6 * a + 14, grad: Float64Array.of(6) });
  }
});

test('the score and gradient reuse a scan across bindings at each new point', (t: import('node:test').TestContext) => {
  const compiled = compileInferenceTarget({ ...target, dimension: 1, source: `
q = elementof(cartpow(reals, 1))
inputs = q
step(s, x) = s + x
lp = sum(scan(step, q[1], [1.0, 2.0]).^2) / 2.0
g = [sum(scan(step, q[1], [1.0, 2.0]))]
outputs = (value=lp, grad=g, point=q)` });
  const scan = t.mock.method(require('../ops.ts').lookup('scan'), 'logical');
  for (const x of [3, 5]) {
    const r = compiled.valueGrad(Float64Array.of(x));
    assert.equal(r.value, ((x + 1) ** 2 + (x + 3) ** 2) / 2);
    assert.deepEqual(r.grad, Float64Array.of(2 * x + 4));
  }
  assert.ok(scan.mock.callCount() <= 2);
});

inBothModes('compiled inference keeps dynamic aggregate lengths and values per point', 'aggregate.profileShape', () => {
  const compiled = compileInferenceTarget({ ...target, dimension: 1, source: `
q = elementof(cartpow(reals, 1))
inputs = q
keep(v, p) = v < p
xs = filter(keep, [1.0, 2.0, 3.0], q[1])
lp = aggregate(sum, [], q[1] * xs[.i]^2)
g = [aggregate(sum, [], xs[.i]^2)]
outputs = (value=lp, grad=g, point=q[1])` });
  for (const x of [0.5, 2.5, 1.5, 4.0, 0.5]) {
    const q = Float64Array.of(x);
    const slope = [1, 2, 3].filter(v => v < x).reduce((sum, v) => sum + v * v, 0);
    assert.deepEqual(compiled.valueGrad(q), { value: x * slope, grad: Float64Array.of(slope) });
    assert.equal(compiled.score(q), x * slope);
  }
});

test('Pathfinder evaluates Gaussian probes without their gradients', async (t: any) => {
  const sech = {
    dimension: 1, input: 'q', outputs: target.outputs, domain: { set: 'reals' },
    source: `q = elementof(cartpow(reals, 1))
inputs = q
x = q[1]
outputs = (value=-log(cosh(x)), grad=[-tanh(x)], point=x)`,
    inverse: { input: 'x', source: 'x = elementof(reals)\ninputs = x\noutputs = [x]' },
  };
  const score = t.mock.method(Math, 'cosh');
  const gradient = t.mock.method(Math, 'tanh');
  const opts = { backend: 'pathfinder', draws: 4, elboDraws: 9, maxIterations: 2, initPositions: [1] };
  const [chain] = await sampleGradientChains(sech, [0], 1, opts);
  assert.equal(chain.diagnostics.iterations, opts.maxIterations);
  assert.ok(gradient.mock.callCount() > 0);
  assert.equal(score.mock.callCount() - gradient.mock.callCount(), opts.elboDraws * opts.maxIterations);
});

for (const mode of ['random', 'supplied']) {
  test(`NUTS with ${mode} starts preserves draws and diagnostics across worker partitions`, async () => {
    const initPositions = mode === 'supplied' ? Array(4).fill({ shift: 0.0, scale: 1.0 }) : undefined;
    const opts = { backend: 'nuts', metric: 'gradient', draws: 30, warmup: 60, initPositions };
    const serial = await sampleGradientChains(target, [0, 1, 2, 3], 12, opts);
    const { createWorkerHandler } = require('../worker.ts');
    const worker = createWorkerHandler();
    const separate = await Promise.all([3, 1, 0, 2].map(async id => {
      const reply = await worker.handle({ type: 'gradientChains', target, ids: [id], seed: 12, opts });
      assert.equal(reply.type, 'gradientChains');
      return reply.chains;
    }));
    const combined = summarizeGradientChains('nuts', separate.flat());
    assert.deepEqual(combined, summarizeGradientChains('nuts', serial));
    const { port1, port2 } = new MessageChannel();
    const [lead, peer] = await Promise.all([
      worker.handle({ type: 'gradientChains', ids: [0, 2], seed: 12, opts, chainInputs: [port1] }),
      createWorkerHandler().handle({ type: 'gradientChains', target, ids: [1, 3], seed: 12, opts, chainOutput: port2 }),
    ]);
    assert.deepEqual(lead.measure, combined);
    assert.equal(peer.chains, undefined);
    const repeat = await worker.handle({ type: 'gradientChains', ids: [0], seed: 13, opts });
    assert.deepEqual(repeat.chains, await sampleGradientChains(target, [0], 13, opts));
    assert.equal(combined.diagnostics.nSamples, 120);
    assert.equal(combined.fields.scale.samples.length, 120);
    assert.ok(combined.fields.scale.samples.every((x: number) => x > 0));
    assert.ok(Number.isFinite(combined.diagnostics.perParam.scale.rHat));
    assert.equal(combined.diagnostics.samplingStats[0].length, 30);
  });
}

test('batched Fisher products and gradients give the serial MGVI draws and diagnostics', async () => {
  const { createWorkerHandler } = require('../worker.ts');
  const direction = { direction: 'v', source: `q = elementof(cartpow(reals, 2))
v = elementof(cartpow(reals, 2))
inputs = (q, v)
outputs = [v[1], v[2]]` };
  const prepared = { ...target, fisher: { jvp: direction, vjp: direction,
    weights: { source: 'q = elementof(cartpow(reals, 2))\ninputs = q\noutputs = [1.0, 2.0]' },
  } };
  const opts = { backend: 'mgvi', draws: 30, residualPairs: 3, mgviSteps: 3 };
  const serial = await sampleGradientChains(prepared, [0], 12, opts);
  const request = { type: 'gradientChains', target: prepared, seed: 12, opts, batchFit: true };
  const { port1, port2 } = new MessageChannel();
  const [lead, peer] = await Promise.all([
    createWorkerHandler().handle({ ...request, ids: [0], chainInputs: [port1] }),
    createWorkerHandler().handle({ ...request, ids: [], chainOutput: port2 }),
  ]);
  assert.equal(peer.type, 'gradientChains');
  assert.deepEqual(lead.measure, summarizeGradientChains('mgvi', serial));
});

test('a rounded singular covariance rejects a trial, while an invalid start fails', async () => {
  const covarianceTarget = {
    dimension: 1, input: 'q', outputs: target.outputs, domain: { set: 'reals' },
    source: `q = elementof(cartpow(reals, 1))
inputs = q
x = q[1]
s = exp(x)
covariance = rowstack([[2.0 + s, 2.0], [2.0, 2.0 + s]])
lp = builtin_logdensityof(MvNormal, record(mu = zeros(2), cov = covariance), zeros(2)) - 20.0 * (x + 1.0)^2
g = [-s * trace(inv(covariance)) / 2.0 - 40.0 * (x + 1.0)]
outputs = (value = lp, grad = g, point = x)`,
    inverse: { input: 'x', source: 'x = elementof(reals)\ninputs = x\noutputs = [x]' },
  };
  // The covariance eigenvalues are s and 4+s. At x=0 both the score
  // and its derivative are finite; at x=-50, 2+exp(x) rounds to 2.
  const start = compileInferenceTarget(covarianceTarget).valueGrad(Float64Array.of(0));
  assert.ok(Math.abs(start.value + Math.log(2 * Math.PI) + Math.log(5) / 2 + 20) < 1e-13);
  assert.ok(Math.abs(start.grad[0] + 40.6) < 1e-13);
  for (const backend of ['mala', 'nuts']) {
    const options = { backend, initPositions: [0], stepSize: 2, warmup: 60, draws: 20 };
    const chains = await sampleGradientChains(covarianceTarget, [0], 1, options);
    const result = summarizeGradientChains(backend, chains);
    assert.ok(result.diagnostics.parameterRejections?.count > 0, backend);
    assert.match(result.diagnostics.parameterRejections.first, /MvNormal: parameter 'cov'/);
    assert.ok(result.samples.every(Number.isFinite) && new Set(result.samples).size > 1, backend);
  }
  await assert.rejects(sampleGradientChains(covarianceTarget, [0], 1,
    { backend: 'nuts', initPositions: [-50], draws: 1 }), /MvNormal: parameter 'cov'/);

  // The optimizer goes from 0.03 to zero. Only its Gaussian probes can leave
  // the interval where this covariance is positive definite.
  const narrow = { ...covarianceTarget, source: `q = elementof(cartpow(reals, 1))
inputs = q
x = q[1]
cov = diagmat([ifelse(abs(x) < 0.25, 1.0, 0.0)])
lp = builtin_logdensityof(MvNormal, record(mu = zeros(1), cov = cov), [x])
outputs = (value = lp, grad = [-x], point = x)` };
  await assert.rejects(sampleGradientChains(narrow, [0], 1,
    { backend: 'pathfinder', initPositions: [0.03], maxIterations: 1, draws: 1 }), /no Gaussian with a finite estimated ELBO/);

  const singularSolve = { ...covarianceTarget, source: `q = elementof(cartpow(reals, 1))
inputs = q
x = q[1]
lp = -20.0 * (x + 1.0)^2
g = linsolve(diagmat([ifelse(x < -1.0, 0.0, 1.0)]), [-40.0 * (x + 1.0)])
outputs = (value = lp, grad = g, point = x)` };
  await assert.rejects(sampleGradientChains(singularSolve, [0], 1,
    { backend: 'mala', initPositions: [0], stepSize: 2, warmup: 0, draws: 1 }), /linsolve: .*singular/);
});

inBothModes('gradient proposals reject an unrepresentable chart without hiding model errors', 'evaluate.numericPrograms', async () => {
  const positive = {
    dimension: 1, input: 'q', outputs: target.outputs, domain: { set: 'posreals' },
    source: `special = standard_module("special-functions", "0.1")
q = elementof(cartpow(reals, 1))
inputs = q
x = exp(q[1])
# Q(x,0)=1 for every positive x, so this is a narrow Normal score in x.
lp = q[1] - (x-1.0)^2 / 0.0002 + log(special.gammaincc(x, 0.0))
g = [1.0 - (x-1.0)*x / 0.0001]
outputs = (value=lp, grad=g, point=x)`,
    inverse: { input: 'x', source: 'x = elementof(posreals)\ninputs = x\noutputs = [log(x)]' },
  };
  const compiled = compileInferenceTarget(positive);
  assert.throws(() => compiled.valueGrad(Float64Array.of(-1000)), /Incomplete gamma/);
  const options = { backend: 'nuts', initPositions: [1.5], stepSize: 1, warmup: 50, draws: 8 };
  const [chain] = await sampleGradientChains(positive, [0], 1, options);
  assert.ok(chain.diagnostics.parameterRejections.count > 0);
  assert.ok(chain.points.every((x: number) => Number.isFinite(x) && x > 0));
  assert.ok(new Set(chain.points).size > 1);

  // A finite chart does not make an invalid special-function argument valid.
  const invalid = { ...positive, source: positive.source.replace(
    'gammaincc(x, 0.0)', 'gammaincc(x, ifelse(x < 1.0, -1.0, 0.0))') };
  await assert.rejects(sampleGradientChains(invalid, [0], 1, options), /Incomplete gamma/);
});

test('gradient methods redraw an unusable automatic start and honor an explicit start', async () => {
  const steep = {
    dimension: 1, input: 'q', outputs: { value: 'value', gradient: 'grad', point: 'point' },
    domain: { set: 'reals' },
    source: `q = elementof(cartpow(reals, 1))
inputs = q
z = q[1]
wall = exp(-120.0 * z)
outputs = (value=-0.5 * z^2 - wall, grad=[120.0 * wall - z], point=z)`,
    inverse: { input: 'z', source: 'z = elementof(reals)\ninputs = z\noutputs = [z]' },
  };
  // Seed 1 starts at -1.14, where the finite gradient exceeds 10^60.
  for (const backend of ['mala', 'nuts', 'pathfinder']) {
    const opts = { backend, warmup: 60, draws: 10 };
    const [chain] = await sampleGradientChains(steep, [0], 1, opts);
    assert.equal(chain.points.length, opts.draws);
    assert.ok(chain.points.every(Number.isFinite));
    assert.ok(new Set(chain.points).size > 1);
    if (backend === 'pathfinder') {
      const [explicit] = await sampleGradientChains(steep, [0], 1, { ...opts, initPositions: [-1.14] });
      assert.ok(explicit.points.every((x: number) => Number.isFinite(x) && x > -1));
    } else {
      await assert.rejects(sampleGradientChains(steep, [0], 1, { ...opts, initPositions: [-1.14] }), /step size/);
    }
  }
});

test('a failed step-size search after metric adaptation does not restart warmup', async () => {
  const broad = { ...target, source: `q = elementof(cartpow(reals, 2))
inputs = q
outputs = (value=-0.5e-100 * sum(q .* q), grad=-1e-100 .* q, point=(shift=q[1], scale=exp(q[2])))` };
  const opts = { backend: 'mala', stepSize: 1, warmup: 20, draws: 1, progressInterval: 1 };
  let firstIterations = 0;
  await assert.rejects(sampleGradientChains(broad, [0], 1, opts, (_id: number, fraction: number) => {
    if (fraction === 1 / (opts.warmup + opts.draws)) firstIterations++;
  }), /finite gradient-sampler step size/);
  assert.equal(firstIterations, 1);
});

for (const backend of ['mclmc', 'balls']) {
  test(`${backend} recovers a positive scale through the chart and its Jacobian`, async () => {
    // scale has density proportional to exp(-scale^2/2) on (0, inf): the
    // half-normal, with mean sqrt(2/pi). The chart is log(scale); the score adds q[2].
    const opts = { backend, warmup: 1500, draws: 4000, energyErrorTarget: 1e-5 };
    const chains = await sampleGradientChains(target, [0, 1, 2, 3], 5, opts);
    const result = summarizeGradientChains(backend, chains);
    const { essBulk } = require('../diagnostics.ts');
    const series = chains.map((c: any) => Float64Array.from(c.points, (p: any) => p.scale));
    const all = series.flatMap((s: Float64Array) => Array.from(s));
    const mean = all.reduce((a: number, b: number) => a + b, 0) / all.length;
    const sd = Math.sqrt(all.reduce((a: number, b: number) => a + (b - mean) ** 2, 0) / (all.length - 1));
    // Five standard errors: p = 5.7e-7 for a two-sided z-test.
    assert.ok(Math.abs(mean - Math.sqrt(2 / Math.PI)) <= 5 * sd / Math.sqrt(essBulk(series)), `mean ${mean}`);
    assert.ok(all.every((x: number) => x > 0));
    assert.equal(result.diagnostics.method, backend);
    if (backend === 'mclmc') {
      assert.equal(result.diagnostics.approximate, true);
      assert.equal(result.diagnostics.energyErrorTarget, 1e-5);
      assert.ok(Number.isFinite(result.diagnostics.energyErrorVariance));
    } else {
      assert.ok(!result.diagnostics.approximate);
      assert.ok(result.diagnostics.moveRate > 0 && result.diagnostics.moveRate < 1);
      for (const chain of result.diagnostics.chainStats) {
        assert.ok(chain.candidateEss > 1 && chain.candidateEss <= chain.candidates + 1);
      }
    }
    assert.ok(result.diagnostics.perParam.scale.rHat < 1.01);
    assert.ok(result.diagnostics.perParam.scale.essBulk > 400);
  });

  test(`seeded ${backend} chains have the same draws under different worker partitions`, async () => {
    const opts = { backend, draws: 30, warmup: 60, initPositions: Array(3).fill({ shift: 0.0, scale: 1.0 }) };
    const serial = await sampleGradientChains(target, [0, 1, 2], 4, opts);
    const { createWorkerHandler } = require('../worker.ts');
    const worker = createWorkerHandler();
    const separate = await Promise.all([2, 0, 1].map(async id =>
      (await worker.handle({ type: 'gradientChains', target, ids: [id], seed: 4, opts })).chains));
    assert.deepEqual(summarizeGradientChains(backend, separate.flat()), summarizeGradientChains(backend, serial));
    assert.equal(serial[0].points.length, 30);
  });
}

test('SVGD recovers a positive scale through the chart', async () => {
  // Half-normal scale, mean sqrt(2/pi). Two clouds of 100. Five iid
  // standard errors: p = 5.7e-7, two-sided.
  const { moments } = require('./_gradient-targets.ts');
  const chains = await sampleGradientChains(target, [0, 1], 6, { backend: 'svgd', iterations: 800 });
  const result = summarizeGradientChains('svgd', chains);
  const scale = result.fields.scale.samples;
  const m = moments(scale);
  assert.ok(Math.abs(m.mean - Math.sqrt(2 / Math.PI)) <= 5 * m.se, `${m.mean} se ${m.se}`);
  assert.ok(scale.every((x: number) => x > 0));
  assert.equal(result.logWeights, null);
  assert.equal(result.diagnostics.method, 'svgd');
  assert.equal(result.diagnostics.approximate, true);
  assert.equal(result.diagnostics.nSamples, 200);
  assert.equal(result.diagnostics.nonFiniteMoves, 0);
  assert.ok(result.diagnostics.kernelSteinDiscrepancy > 0 && Number.isFinite(result.diagnostics.meanMove));
  for (const key of ['shift', 'scale']) {
    const spread = result.diagnostics.perParam[key];
    assert.ok(spread.cloudShift >= 0 && spread.cloudSdRatio >= 1, key);
  }
});

test('seeded SVGD clouds are the same under different worker partitions', async () => {
  const { createWorkerHandler } = require('../worker.ts');
  const worker = createWorkerHandler();
  const opts = { backend: 'svgd', particles: 12, iterations: 15 };
  const serial = await sampleGradientChains(target, [0, 1], 4, opts);
  const separate = await Promise.all([1, 0].map(async id =>
    (await worker.handle({ type: 'gradientChains', target, ids: [id], seed: 4, opts })).chains));
  assert.deepEqual(summarizeGradientChains('svgd', separate.flat()), summarizeGradientChains('svgd', serial));
});

test('Pathfinder supplies a fixed covariance and a start for each gradient chain', async () => {
  for (const backend of ['nuts', 'mala']) {
    const opts = { backend, metric: 'pathfinder', warmup: 250, draws: 1500 };
    const chains = await sampleGradientChains(target, [0, 1], 24, opts);
    const results = summarizeGradientChains(backend, chains);
    for (const { inverseMetric } of results.diagnostics.chainStats) {
      assert.equal(inverseMetric.length, 2);
      assert.ok(inverseMetric[0][0] > 0 && inverseMetric[1][1] > 0);
      assert.equal(inverseMetric[0][1], inverseMetric[1][0]);
    }
    const scale = results.fields.scale.samples;
    const mean = scale.reduce((s: number, x: number) => s + x, 0) / scale.length;
    assert.ok(Math.abs(mean - Math.sqrt(2 / Math.PI)) < 0.1);
  }
});

test('nested Laplace integrates log scale and returns reproducible half-normal draws', async () => {
  const opts = { backend: 'nested-laplace', draws: 3000, initPositions: [{ shift: 0, scale: 1 }] };
  const [chain] = await sampleGradientChains(target, [0], 42, opts);
  assert.equal(chain.diagnostics.laplaceAxis, 2);
  const [again] = await sampleGradientChains(target, [0], 42, { ...opts, laplaceAxis: 2, draws: 2 });
  assert.deepEqual(chain.points.slice(0, 2), again.points);
  const mean = chain.points.reduce((s: number, p: any) => s + p.scale, 0) / opts.draws;
  assert.ok(Math.abs(mean - Math.sqrt(2 / Math.PI)) < 0.04);
  assert.equal(summarizeGradientChains(opts.backend, [chain]).diagnostics.chainStats, undefined);
});

inBothModes('Laplace draws in the free chart and returns the model coordinates', 'evaluate.numericPrograms', async () => {
  // At (0,0) in this chart, the two log-density curvatures are 1 and 2.
  const [chain] = await sampleGradientChains(target, [0], 42, {
    backend: 'laplace', draws: 6000, initPositions: [{ shift: 0, scale: 1 }],
  });
  const q = chain.points.map((p: any) => Math.log(p.scale));
  const avg = (xs: number[]) => xs.reduce((a, b) => a + b) / xs.length;
  assert.ok(Math.abs(avg(q)) < 0.035);
  assert.ok(Math.abs(avg(q.map((x: number) => x * x)) - 0.5) < 0.04);
  const measure = summarizeGradientChains('laplace', [chain]);
  assert.equal(measure.diagnostics.approximate, true);
  assert.equal(measure.diagnostics.chainStats, undefined);
});
