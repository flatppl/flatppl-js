// @ts-nocheck — browser globals and the worker transport are controlled here.
import { registerHooks, createRequire } from 'node:module';
import { test } from 'node:test';
import assert from 'node:assert/strict';

registerHooks({
  resolve(specifier, context, nextResolve) {
    if (specifier.endsWith('.js') && context.parentURL?.includes('/packages/viewer/src/')) {
      return nextResolve(specifier.slice(0, -3) + '.ts', context);
    }
    return nextResolve(specifier, context);
  },
});
const { sendWorker, cancelAllSampling, runMcmcPool, columnSender } = await import('./worker.ts');
const { getMeasure } = await import('./engine-facade.ts');
const { engineBundle } = await import('./bundle-context.ts');
const require = createRequire(import.meta.url);
const engine = require('../../engine/index.ts');
const { createWorkerHandler } = require('../../engine/worker.ts');
const turn = () => new Promise(resolve => setImmediate(resolve));
async function until(predicate, wait = turn) {
  for (let i = 0; i < 20 && !predicate(); i++) await wait();
  assert.ok(predicate(), 'expected worker message was not sent');
}

function transport(t, blocked = false) {
  const saved = { Worker: globalThis.Worker, fetch: globalThis.fetch, FlatPPLEngine: globalThis.FlatPPLEngine };
  const wire = { blocked, workers: [], fetches: [] };
  globalThis.FlatPPLEngine = engine;
  globalThis.fetch = () => new Promise(resolve => wire.fetches.push(resolve));
  globalThis.Worker = class {
    constructor(url) {
      if (wire.blocked && !url.startsWith('blob:')) throw new Error('blob fallback');
      this.listeners = new Map();
      this.messages = [];
      this.terminated = false;
      wire.workers.push(this);
    }
    addEventListener(type, fn) { this.listeners.set(type, fn); }
    postMessage(msg) { this.messages.push(msg); }
    terminate() { this.terminated = true; }
    reply(msg, payload) { this.listeners.get('message')({ data: { id: msg.id, ...payload } }); }
  };
  t.after(() => Object.assign(globalThis, saved));
  return wire;
}
const context = () => ({
  SAMPLER_WORKER_URL: 'worker.js', samplerWorker: null, samplerWorkerPromise: null,
  samplerReqId: 0, pendingRequests: new Map(), mcmcPool: [], SAMPLE_COUNT: 4,
  rootSeed: 1, REJECTION_BUDGET: 100, measureCache: new Map(),
  inferenceOpts: { backend: 'importance' }, currentSource: 'model',
});
const bundle = () => ({ ok: true, text: async () => '' });
const message = (w, type) => w.messages.find(m => m.type === type);
const measure = x => ({ shape: 'record', fields: { x: { samples: new Float64Array([x]) } } });
function setModel(ctx, source) {
  const result = engine.processSource(source);
  assert.deepEqual(result.diagnostics.filter(d => d.severity === 'error'), []);
  ctx.derivationsState = engine.orchestrator.buildDerivations(result.linkedBindings,
    { moduleRegistry: result.linkedModuleRegistry });
  ctx.currentSource = source;
  ctx.measureCache = new Map();
}

test('worker rejections preserve model and limitation metadata for callers', async t => {
  const wire = transport(t), ctx = context();
  for (const metadata of [
    { code: 'JOINT_FANOUT_INLINE_FN_COMPONENT' },
    { code: 'ENGINE_LIMITATION', limitation: { construct: 'projection mass', route: 'density' } },
  ]) {
    const pending = sendWorker(ctx, { type: 'evaluate' });
    const rejected = assert.rejects(pending, error => {
      assert.equal(error.message, 'request refused');
      assert.equal(error.stack, 'worker stack');
      assert.equal(error.code, metadata.code);
      assert.deepEqual(error.limitation, metadata.limitation);
      return true;
    });
    await until(() => wire.workers[0]?.messages.some(m => m.type === 'evaluate'));
    const w = wire.workers[0];
    const request = w.messages.find(m => m.type === 'evaluate');
    w.messages.splice(w.messages.indexOf(request), 1);
    w.reply(request, { type: 'error', message: 'request refused', stack: 'worker stack', ...metadata });
    await rejected;
  }
});

test('imported members share the worker request counter and Stop with the graph', async t => {
  const wire = transport(t), ctx = context();
  const first = sendWorker(ctx, { type: 'sampleN' });
  await until(() => wire.workers[0] && message(wire.workers[0], 'sampleN'));
  const worker = wire.workers[0];
  worker.reply(message(worker, 'sampleN'), {});
  await first;
  const member = { ...ctx, executionOwner: ctx };
  const profile = assert.rejects(sendWorker(member, { type: 'profileN' }), /cancelled/);
  const sample = assert.rejects(sendWorker(ctx, { type: 'density' }), /cancelled/);
  await until(() => message(worker, 'density'));
  assert.notEqual(message(worker, 'profileN').id, message(worker, 'density').id);
  cancelAllSampling(member);
  await Promise.all([profile, sample]);
  assert.equal(ctx.samplerWorker, null);
});

test('late materialization cannot overwrite the replacement model cache', async t => {
  const wire = transport(t), ctx = context();
  const handler = createWorkerHandler();
  setModel(ctx, 'x ~ Dirac(1)');
  const old = getMeasure(ctx, 'x');
  await until(() => wire.workers[0] && message(wire.workers[0], 'sampleN'));
  const w = wire.workers[0], oldMsg = message(w, 'sampleN');
  setModel(ctx, 'x ~ Dirac(2)');
  const fresh = getMeasure(ctx, 'x');
  await until(() => w.messages.filter(m => m.type === 'sampleN').length === 2);
  const freshMsg = w.messages.filter(m => m.type === 'sampleN')[1];
  w.reply(freshMsg, handler.handle(freshMsg));
  assert.equal((await fresh).samples[0], 2);
  w.reply(oldMsg, handler.handle(oldMsg));
  await old;
  assert.deepEqual(Array.from((await getMeasure(ctx, 'x')).samples), [2, 2, 2, 2]);
});

test('pooled inference reprocesses optimised archive imports with the original byte data', async t => {
  const wire = transport(t), ctx = context();
  const archive = require('../../engine/bundle.ts');
  const encode = text => new TextEncoder().encode(text);
  const packed = await archive.writeArchive({
    'main.flatppl': encode('m = load_module("helper.flatppl")\ntheta ~ Normal(0, 1)\n'
      + 'prior = lawof(record(theta = theta))\ny ~ Normal(theta, 1)\n'
      + 'K = kernelof(y, theta)\nL = likelihoodof(K, m.d)\npost = bayesupdate(L, prior)'),
    'helper.flatppl': encode('d = load_data("data.json", reals)'),
    'data.json': encode('2'),
  });
  const graph = await archive.resolveBundleBytes('model.zip', packed, async () => null);
  Object.assign(ctx, { currentSource: graph.primarySource, currentPath: graph.primaryPath,
    currentBundleSources: graph.sources, currentBundleFiles: graph.files,
    currentBundleResolutions: graph.resolutions });
  ctx.CONFIG = { wasmApiUrl: 'https://example.test/vendor/flatppl_wasm_api.js' };
  const compiled = engine.prepareSource(graph.primarySource, { path: graph.primaryPath,
    bundle: engineBundle({ bundleSources: graph.sources, bundleFiles: graph.files, bundleResolutions: graph.resolutions }) });
  ctx.currentExecution = compiled.execution;
  const result = runMcmcPool(ctx, 'post', { backend: 'slice', chains: 1, warmup: 4, draws: 8, seed: 12 });
  await until(() => wire.workers[0] && message(wire.workers[0], 'optimiseSource'));
  const optimiser = wire.workers[0], optimisation = message(optimiser, 'optimiseSource');
  const imported = optimisation.request.resolutions[graph.primaryPath].modules['helper.flatppl'];
  assert.deepEqual(Object.keys(optimisation.request), ['source', 'path', 'sources', 'resolutions']);
  assert.ok(optimisation.request.resolutions[imported].data['data.json']);
  const rewritten = 'data = load_data("data.json", reals)\nd = data';
  optimiser.reply(optimisation, { rewrite: { source: graph.primarySource, sources: { [imported]: rewritten } } });
  await until(() => wire.workers[1] && message(wire.workers[1], 'mcmcRun'),
    () => new Promise(resolve => setTimeout(resolve, 0)));
  const worker = wire.workers[1], request = message(worker, 'mcmcRun');
  assert.equal('model.zip' in request.processOpts.bundle.files, false, 'compressed archives never enter the worker');
  assert.equal(request.processOpts.bundle.sources[imported], rewritten);
  const handler = createWorkerHandler();
  worker.reply(request, await handler.handle(structuredClone(request)));
  const draws = (await result).fields.theta.samples;
  assert.ok(draws.length > 0 && Array.from(draws).every(Number.isFinite));
  // Reuse the prepared compilation inputs, even when both entry and imports
  // differ from the original text still shown in the editor.
  ctx.currentSource = 'post = gradient(y, theta)';
  ctx.currentBundleSources = {};
  worker.messages.length = 0;
  const prepared = runMcmcPool(ctx, 'post', { backend: 'slice', chains: 1, warmup: 4, draws: 8, seed: 12 });
  await until(() => message(worker, 'mcmcRun'));
  const nextRequest = message(worker, 'mcmcRun');
  handler.handle(message(worker, 'init'));
  worker.reply(nextRequest, await handler.handle(structuredClone(nextRequest)));
  assert.deepEqual((await prepared).fields.theta.samples, draws);
  cancelAllSampling(ctx);
  assert.ok(wire.workers.every(w => w.terminated));
});

for (const backend of ['mh', 'ram', 'slice', 'elliptical-slice-sampler']) {
  test(backend + ' pools diagnostics across uneven worker groups without resampling the chains', async t => {
    const wire = transport(t), ctx = context();
    ctx.CONFIG = { retainDraws: true };
    setModel(ctx, 'theta ~ Normal(0, 1)\nprior = lawof(record(theta = theta))\ny ~ Normal(theta, 1)\n'
      + 'K = kernelof(y, theta)\nL = likelihoodof(K, 2.0)\npost = bayesupdate(L, prior)');
    const result = runMcmcPool(ctx, 'post', { backend, chains: 3, parallel: 2, warmup: 15, draws: 32 });
    await until(() => wire.workers[0] && message(wire.workers[0], 'mcmcRun'));
    const [first, second] = wire.workers;
    const lead = createWorkerHandler();
    if (backend !== 'slice') {
      const warmup = message(first, 'mcmcRun');
      first.reply(warmup, await lead.handle(warmup));
      await until(() => message(second, 'mcmcRun'));
    }
    const a = first.messages.at(-1), b = second.messages.at(-1);
    const [one, two] = await Promise.all([lead.handle(a), createWorkerHandler().handle(b)]);
    for (const reply of [one, two]) {
      assert.equal(reply.type, 'mcmcResult', reply.message);
      for (const { measure } of reply.runs) assert.equal(measure.diagnostics.rawChains, undefined);
    }
    first.reply(a, one);
    second.reply(b, two);
    const { diagnostics, fields } = await result;
    const { splitRHat, essBulk } = require('../../engine/diagnostics.ts');
    assert.equal(fields.theta.samples.length, 96);
    assert.equal(diagnostics.chainCount, 3);
    const chains = [0, 32, 64].map(start => fields.theta.samples.subarray(start, start + 32));
    assert.deepEqual(diagnostics.perParam.theta, { rHat: splitRHat(chains), essBulk: essBulk(chains) });
  });
}

for (const backend of ['amis', 'smc', 'demcz', 'emcee']) {
  test(backend + ' scores one population across workers in seeded proposal order', async t => {
    const wire = transport(t), ctx = context();
    t.mock.getter(navigator, 'hardwareConcurrency', () => 3);
    ctx.CONFIG = { retainDraws: true };
    ctx.SAMPLE_COUNT = 120;
    setModel(ctx, 'x ~ Normal(0, 1)\ny ~ Normal(x, 1)\n'
      + 'L = likelihoodof(kernelof(y, x), 1.0)\npost = bayesupdate(L, lawof((x = x)))');
    const result = runMcmcPool(ctx, 'post', { backend, walkers: 70, warmup: 3, draws: 8,
      amisSamples: 135, amisIters: 4, smcParticles: 540, smcSteps: 4, seed: 12 });
    await until(() => wire.workers[2] && message(wire.workers[2], 'mcmcRun'));
    const requests = wire.workers.map(w => message(w, 'mcmcRun'));
    const [main] = requests;
    assert.equal(main.chainInputs.length, 2);
    const serial = await createWorkerHandler().handle({ ...main, batchScores: false, chainInputs: undefined });
    assert.equal(serial.type, 'mcmcResult', serial.message);
    await Promise.all(requests.map(async (request, i) => {
      const reply = await createWorkerHandler().handle(request);
      wire.workers[i].reply(request, reply);
    }));
    assert.deepEqual(await result, serial.measure);
  });
}

test('generated columns keep fixed inputs and aligned rows in a partial last batch', async t => {
  const wire = transport(t), ctx = context();
  t.mock.getter(navigator, 'hardwareConcurrency', () => 3);
  const send = columnSender(ctx, () => true, 'evaluateN');
  const fixed = send({ type: 'setEnv', env: { b: 2 }, merge: true });
  await until(() => wire.workers[0] && message(wire.workers[0], 'setEnv'));
  const worker = wire.workers[0];
  worker.reply(message(worker, 'setEnv'), { type: 'ok' });
  await fixed;
  const count = 5011;
  const samples = Float64Array.from({ length: count }, (_, i) => i);
  const ir = { kind: 'call', op: 'add', args: ['x', 'b'].map(name => ({ kind: 'ref', ns: 'self', name })) };
  const result = send({ type: 'evaluateN', count, ir, refArrays: { x: { data: samples, shape: [count] } } });
  await until(() => wire.workers[3] && message(wire.workers[3], 'setEnv'));
  for (const w of wire.workers.slice(1).reverse()) {
    const handler = createWorkerHandler();
    for (const job of w.messages) w.reply(job, handler.handle(job));
    await until(() => message(w, 'evaluateN'));
    const job = message(w, 'evaluateN');
    w.reply(job, handler.handle(job));
  }
  assert.deepEqual((await result).samples, samples.map(x => x + 2));
});

test('independent chains use all reported cores and a failed peer releases the pool', async t => {
  const wire = transport(t), ctx = context();
  t.mock.getter(navigator, 'hardwareConcurrency', () => 12);
  setModel(ctx, 'target = Normal(0.0,1.0)');
  ctx.CONFIG = { wasmApiUrl: 'https://example.test/vendor/flatppl_wasm_api.js' };
  const failed = assert.rejects(runMcmcPool(ctx, 'target', { backend: 'nuts', chains: 17 }), /peer failed/);
  await until(() => wire.workers[0] && message(wire.workers[0], 'prepareInferenceTarget'));
  const leader = wire.workers[0];
  leader.reply(message(leader, 'prepareInferenceTarget'), { target: { source: 'prepared', dimension: 1 } });
  await until(() => message(leader, 'gradientChains'));
  assert.equal(wire.workers.length, 12);
  const jobs = wire.workers.map(w => message(w, 'gradientChains'));
  assert.equal(jobs[0].chainInputs.length, 11);
  assert.deepEqual(jobs.flatMap(job => job.ids), Array.from({ length: 12 }, (_, i) => i));
  // One worker finishes repeatedly while the others are still busy.
  for (const expected of [12, 13, 14, 15, 16, null]) {
    const queue = jobs[2].queue;
    const id = new Promise(resolve => { queue.onmessage = event => resolve(event.data); });
    queue.postMessage(null);
    assert.equal(await id, expected);
  }
  wire.workers[1].reply(jobs[1], { type: 'error', message: 'peer failed' });
  await failed;
  assert.equal(ctx.pendingRequests.size, 0);
  assert.ok(wire.workers.every(w => w.terminated));
});

for (const [dimension, auto] of [[1, 'diagonal'], [2, 'dense'], [32, 'dense'], [33, 'diagonal']]) {
  test(`gradient methods reuse the prepared target and choose ${auto} for ${dimension} coordinates`, async t => {
    const wire = transport(t), ctx = context();
    setModel(ctx, 'w(x) = -0.5 * (x-2)^2\ntarget = logweighted(w, Normal(0.0,1.0))');
    ctx.CONFIG = { wasmApiUrl: 'https://example.test/vendor/flatppl_wasm_api.js' };
    ctx.currentExecution = engine.prepareSource(ctx.currentSource).execution;
    for (const [run, [backend, metric]] of [['mala', 'diagonal'], ['nuts', 'gradient'], ['nuts', 'auto'], ['balls', 'auto']].entries()) {
      ctx.measureCache = new Map();
      ctx.inferenceOpts = { backend, metric, chains: 4, parallel: 2, seed: 1 };
      const result = getMeasure(ctx, 'target');
      if (run === 0) {
        await until(() => wire.workers[0] && message(wire.workers[0], 'prepareInferenceTarget'));
        const request = message(wire.workers[0], 'prepareInferenceTarget');
        assert.equal(request.name, 'target');
        assert.equal(request.input.source, ctx.currentSource);
        assert.equal(request.wasmApiUrl, ctx.CONFIG.wasmApiUrl);
        wire.workers[0].reply(request, { target: { source: 'prepared', dimension } });
      }
      await until(() => wire.workers[1] && message(wire.workers[1], 'gradientChains'));
      for (let i = 0; i < 2; i++) {
        const w = wire.workers[i], request = message(w, 'gradientChains');
        assert.deepEqual(request.ids, [i]);
        assert.ok(request.queue);
        assert.equal(request.target?.source, run === 0 ? 'prepared' : undefined);
        assert.equal(request.opts.metric, backend === 'nuts' && metric === 'auto' ? auto : metric);
        assert.equal(ctx.inferenceOpts.metric, metric);
        assert.equal(request.opts.targetAcceptance, backend === 'nuts' ? 0.9 : backend === 'mala' ? 0.7 : undefined);
        if (i === 0) {
          assert.equal(request.chainInputs.length, 1);
          w.reply(request, { measure: { samples: [1, 2] } });
        } else {
          assert.ok(request.chainOutput);
          w.reply(request, {});
        }
      }
      assert.equal(message(wire.workers[0], 'gradientResult'), undefined);
      assert.deepEqual((await result).samples, [1, 2]);
      for (const w of wire.workers) w.messages = w.messages.filter(m => m.type === 'prepareInferenceTarget');
    }
    assert.equal(wire.workers.length, 2);
    assert.equal(wire.workers.flatMap(w => w.messages).filter(m => m.type === 'prepareInferenceTarget').length, 1);
    ctx.inferenceTargets = new Map([['target', Promise.resolve({ source: 'updated', dimension })]]);
    const updated = runMcmcPool(ctx, 'target', ctx.inferenceOpts);
    const stopped = assert.rejects(updated, /cancelled/);
    await until(() => message(wire.workers[1], 'gradientChains'));
    for (const w of wire.workers) assert.equal(message(w, 'gradientChains').target.source, 'updated');
    cancelAllSampling(ctx);
    await stopped;
    assert.ok(wire.workers.every(w => w.terminated));
  });
}

for (const backend of ['nuts', 'balls']) for (const metric of ['fisher', 'priorFisher']) {
  test(`${backend} shares one ${metric} factor across workers at the first user point`, async t => {
    const wire = transport(t), ctx = context();
    ctx.CONFIG = { wasmApiUrl: 'https://example.test/vendor/flatppl_wasm_api.js' };
    setModel(ctx, 'target = Normal(0.0,1.0)');
    ctx.inferenceTargets = new Map([['target', Promise.resolve({ source: 'ordinary' })]]);
    const result = runMcmcPool(ctx, 'target', { backend, metric, chains: 2, parallel: 2, initPositions: [2, 3] });
    const stopped = assert.rejects(result, /cancelled/);
    await until(() => wire.workers[0] && message(wire.workers[0], 'prepareInferenceTarget'));
    const [first, second] = wire.workers;
    const request = message(first, 'prepareInferenceTarget');
    assert.equal(request.processOpts.poissonFisher, metric === 'fisher');
    assert.equal(request.processOpts.fisher, metric === 'priorFisher');
    first.reply(request, { target: { source: 'with Fisher' } });
    await until(() => message(first, 'prepareFisher'));
    const prepare = message(first, 'prepareFisher');
    assert.equal(prepare.start, 2);
    const fisher = { center: Float64Array.of(2), factor: Float64Array.of(1) };
    first.reply(prepare, { fisher });
    await until(() => message(second, 'gradientChains'));
    assert.equal(message(second, 'prepareFisher'), undefined);
    for (const w of wire.workers) assert.deepEqual(message(w, 'gradientChains').opts.fisher, fisher);
    cancelAllSampling(ctx);
    await stopped;
  });
}

test('INLA prepares a single MAP target and leaves the NUTS metric alone', async t => {
  const wire = transport(t), ctx = context();
  ctx.CONFIG = { wasmApiUrl: 'https://example.test/vendor/flatppl_wasm_api.js' };
  setModel(ctx, 'target = Normal(0.0,1.0)');
  const result = runMcmcPool(ctx, 'target', { backend: 'inla', chains: 4 });
  const stopped = assert.rejects(result, /cancelled/);
  await until(() => wire.workers[0] && message(wire.workers[0], 'prepareInferenceTarget'));
  const [worker] = wire.workers;
  assert.equal(wire.workers.length, 1);
  const request = message(worker, 'prepareInferenceTarget');
  assert.equal(request.processOpts.fit, 'map');
  assert.equal(request.processOpts.poissonFisher, true);
  worker.reply(request, { target: { source: 'prepared' } });
  await until(() => message(worker, 'gradientChains'));
  assert.equal(message(worker, 'prepareFisher'), undefined);
  assert.deepEqual(message(worker, 'gradientChains').ids, [0]);
  cancelAllSampling(ctx);
  await stopped;
});

for (const [backend, mgviMetric] of [['mgvi'], ['mgvi', 'lbfgs'], ['geovi']]) {
  test(backend + ' prepares one fit for ' + (mgviMetric ?? 'prior Fisher'), async t => {
    const wire = transport(t), ctx = context();
    ctx.CONFIG = { wasmApiUrl: 'https://example.test/vendor/flatppl_wasm_api.js' };
    setModel(ctx, 'target = Normal(0.0,1.0)');
    const result = runMcmcPool(ctx, 'target', { backend, mgviMetric, chains: 4, parallel: 4 });
    const stopped = assert.rejects(result, /cancelled/);
    await until(() => wire.workers[0] && message(wire.workers[0], 'prepareInferenceTarget'));
    const [worker] = wire.workers;
    assert.equal(wire.workers.length, 1);
    const request = message(worker, 'prepareInferenceTarget');
    assert.equal(!!request.processOpts.fisher, mgviMetric === undefined);
    assert.equal(!!request.processOpts.geometric, backend === 'geovi');
    worker.reply(request, { target: { source: 'prepared' } });
    await until(() => message(worker, 'gradientChains'));
    assert.equal(message(worker, 'prepareFisher'), undefined);
    assert.deepEqual(message(worker, 'gradientChains').ids, [0]);
    assert.equal(message(worker, 'gradientChains').opts.mgviMetric, mgviMetric);
    cancelAllSampling(ctx);
    await stopped;
  });
}

test('a webview that restricts worker imports uses the host compiler', async t => {
  const wire = transport(t), ctx = context();
  ctx.CONFIG = { wasmApiUrl: 'https://example.test/vendor/flatppl_wasm_api.js', workerModuleImports: false };
  const prepare = t.mock.method(engine, 'prepareInferenceTarget', async () => ({ source: 'prepared' }));
  setModel(ctx, 'target = Normal(0.0,1.0)');
  const stopped = assert.rejects(runMcmcPool(ctx, 'target', { backend: 'nuts', chains: 1 }), /cancelled/);
  await until(() => wire.workers[0] && message(wire.workers[0], 'gradientChains'));
  assert.equal(prepare.mock.calls.length, 1);
  assert.equal(message(wire.workers[0], 'gradientChains').target.source, 'prepared');
  cancelAllSampling(ctx);
  await stopped;
});

test('Stop cancels gradient compilation and the next run prepares a new target', async t => {
  const wire = transport(t), ctx = context();
  ctx.CONFIG = { wasmApiUrl: 'https://example.test/vendor/flatppl_wasm_api.js' };
  setModel(ctx, 'target = Normal(0.0,1.0)');
  const start = () => runMcmcPool(ctx, 'target', { backend: 'nuts', chains: 1 });
  const stopped = assert.rejects(start(), /cancelled/);
  await until(() => wire.workers[0] && message(wire.workers[0], 'prepareInferenceTarget'));
  cancelAllSampling(ctx);
  await stopped;
  assert.ok(wire.workers[0].terminated);
  const retry = assert.rejects(start(), /cancelled/);
  await until(() => wire.workers[1] && message(wire.workers[1], 'prepareInferenceTarget'));
  cancelAllSampling(ctx);
  await retry;
});

test('recursive materialization refuses to cross a model replacement', async t => {
  transport(t);
  const ctx = context();
  setModel(ctx, 'outer = 1\nchild = 2');
  let resume;
  const gate = new Promise(resolve => { resume = resolve; });
  const materialise = engine.materialiser.materialiseMeasure;
  t.mock.method(engine.materialiser, 'materialiseMeasure', async (name, snapshot) => {
    if (name !== 'outer') return materialise(name, snapshot);
    await gate;
    return snapshot.getMeasure('child');
  });
  const old = getMeasure(ctx, 'outer');
  setModel(ctx, 'outer = 3\nchild = 4');
  resume();
  await assert.rejects(old);
});

test('late pooled inference cannot overwrite the replacement cache', async t => {
  const wire = transport(t), ctx = context();
  ctx.inferenceOpts = { backend: 'nested' };
  ctx.derivationsState = { derivations: { post: { kind: 'bayesupdate' } } };
  const old = getMeasure(ctx, 'post');
  await until(() => wire.workers[0] && message(wire.workers[0], 'mcmcRun'));
  ctx.measureCache = new Map();
  const fresh = getMeasure(ctx, 'post');
  await until(() => wire.workers[1] && message(wire.workers[1], 'mcmcRun'));
  wire.workers[1].reply(message(wire.workers[1], 'mcmcRun'), { type: 'mcmcResult', measure: measure(2) });
  const current = await fresh;
  wire.workers[0].reply(message(wire.workers[0], 'mcmcRun'), { type: 'mcmcResult', measure: measure(1) });
  await old;
  assert.equal(await getMeasure(ctx, 'post'), current);
});

test('Stop rejects pending startup promptly and a later request restarts', async t => {
  const wire = transport(t, true), ctx = context();
  const old = sendWorker(ctx, { type: 'sampleN' });
  const rejected = assert.rejects(old);
  cancelAllSampling(ctx);
  await rejected; // bundle fetch is still pending
  const fresh = sendWorker(ctx, { type: 'sampleN' });
  wire.fetches[1](bundle());
  await until(() => wire.workers[0] && message(wire.workers[0], 'sampleN'));
  const w = wire.workers[0];
  w.reply(message(w, 'sampleN'), { type: 'samples', samples: [2] });
  assert.deepEqual((await fresh).samples, [2]);
  wire.fetches[0](bundle());
  await turn();
  assert.equal(wire.workers.length, 1);
  assert.equal(w.terminated, false);
  cancelAllSampling(ctx);
});

test('Stop before direct startup dispatch terminates the worker without sampling', async t => {
  const wire = transport(t), ctx = context();
  const request = sendWorker(ctx, { type: 'sampleN' });
  const rejected = assert.rejects(request);
  cancelAllSampling(ctx);
  await rejected;
  await turn();
  assert.equal(wire.workers[0].terminated, true);
  assert.equal(message(wire.workers[0], 'sampleN'), undefined);
});

test('Stop while reading the worker bundle body prevents construction', async t => {
  const wire = transport(t, true), ctx = context();
  let finishBody;
  const request = sendWorker(ctx, { type: 'sampleN' });
  const rejected = assert.rejects(request);
  wire.fetches[0]({ ok: true, text: () => new Promise(resolve => { finishBody = resolve; }) });
  await until(() => !!finishBody);
  cancelAllSampling(ctx);
  await rejected;
  finishBody('');
  await turn();
  assert.equal(wire.workers.length, 0);
});

test('failed worker startup rejects its requests and permits retry', async t => {
  const wire = transport(t, true), ctx = context();
  t.mock.method(console, 'error', () => {});
  const failed = sendWorker(ctx, { type: 'sampleN' });
  const rejected = assert.rejects(failed);
  wire.fetches[0]({ ok: false, status: 500 });
  await rejected;
  wire.blocked = false;
  const retry = sendWorker(ctx, { type: 'sampleN' });
  await until(() => wire.workers[0] && message(wire.workers[0], 'sampleN'));
  wire.workers[0].reply(message(wire.workers[0], 'sampleN'), { type: 'samples', samples: [3] });
  assert.deepEqual((await retry).samples, [3]);
});

test('cancelled pool startup cannot replace or dispatch through a newer pool', async t => {
  const wire = transport(t, true), ctx = context();
  const old = runMcmcPool(ctx, 'post', { backend: 'emcee', parallel: 2 });
  const rejected = assert.rejects(old);
  wire.fetches[0](bundle());
  await until(() => wire.workers.length === 1);
  cancelAllSampling(ctx);
  wire.blocked = false;
  const fresh = runMcmcPool(ctx, 'post', { backend: 'nested' });
  await until(() => wire.workers[1] && message(wire.workers[1], 'mcmcRun'));
  wire.fetches[1](bundle());
  await rejected;
  assert.equal(wire.workers[0].terminated, true);
  assert.equal(message(wire.workers[0], 'mcmcRun'), undefined);
  assert.equal(wire.workers[1].terminated, false);
  wire.workers[1].reply(message(wire.workers[1], 'mcmcRun'), { type: 'mcmcResult', measure: measure(2) });
  assert.equal((await fresh).fields.x.samples[0], 2);
});

test('pool startup failure terminates late siblings without inference dispatch', async t => {
  const wire = transport(t, true), ctx = context();
  const request = runMcmcPool(ctx, 'post', { backend: 'emcee', parallel: 2 });
  const rejected = assert.rejects(request);
  wire.fetches[0]({ ok: false, status: 500 });
  await rejected;
  wire.fetches[1](bundle());
  await until(() => wire.workers.length === 1);
  await turn();
  assert.equal(wire.workers[0].terminated, true);
  assert.equal(message(wire.workers[0], 'mcmcRun'), undefined);
});

test('population samplers share the likelihood program and can run without it', async t => {
  const wire = transport(t), ctx = context();
  ctx.CONFIG = { wasmApiUrl: 'https://example.test/vendor/flatppl_wasm_api.js' };
  setModel(ctx, `data = zeros(200)
    x ~ Normal(0, 1)
    y ~ iid(Normal(x, 1), 200)
    L = likelihoodof(kernelof(y, x), data)
    post = bayesupdate(L, lawof((x = x)))`);
  ctx.currentExecution = engine.prepareSource(ctx.currentSource).execution;
  ctx.optimisedModel = null;
  for (const [i, backend] of ['amis', 'smc', 'demcz'].entries()) {
    const request = runMcmcPool(ctx, 'post', { backend, parallel: 1 });
    if (i < 2) {
      await until(() => wire.workers[0] && message(wire.workers[0], 'prepareInferenceTarget'));
      const prepare = message(wire.workers[0], 'prepareInferenceTarget');
      assert.equal(prepare.processOpts.fit, 'mle');
      if (i === 0) wire.workers[0].reply(prepare, { type: 'error', message: 'No derivative' });
      else wire.workers[0].reply(prepare, { target: { source: 'likelihood' } });
    }
    await until(() => wire.workers[1] && message(wire.workers[1], 'mcmcRun'));
    const worker = wire.workers[1], run = message(worker, 'mcmcRun');
    assert.equal(run.likelihood?.source, i === 0 ? undefined : 'likelihood');
    worker.reply(run, { type: 'mcmcResult', measure: measure(i) });
    await request;
    wire.workers[0].messages.length = 0;
    worker.messages.length = 0;
  }
});

test('one ensemble or population runs by default regardless of core count', async t => {
  const wire = transport(t), ctx = context();
  // Only the three counts reach the likelihood, even with a long source vector.
  setModel(ctx, `data = zeros(200)
    x ~ Normal(0, 1)
    y ~ iid(Normal(x, 1), 3)
    L = likelihoodof(kernelof(y, x), [sum(data), 0.0, 1.0])
    post = bayesupdate(L, lawof((x = x)))`);
  ctx.currentExecution = engine.prepareSource(ctx.currentSource).execution;
  ctx.optimisedModel = null;
  for (const backend of ['amis', 'smc', 'demcz', 'emcee']) {
    const request = runMcmcPool(ctx, 'post', { backend });
    await until(() => wire.workers.some(w => !w.terminated && message(w, 'mcmcRun')));
    const active = wire.workers.filter(w => !w.terminated);
    assert.equal(active.filter(w => !message(w, 'mcmcRun').chainOutput).length, 1);
    for (const w of active) {
      const job = message(w, 'mcmcRun');
      w.reply(job, { type: 'mcmcResult', measure: job.chainOutput ? undefined : measure(0) });
      w.messages.length = 0;
    }
    await request;
  }
});

test('AMIS pool reports the Kish ESS of equally weighted normalized workers', async t => {
  const wire = transport(t), ctx = context();
  // Explicit weights give an oracle independent of the pooling formula. The
  // second case is the equal-ESS baseline, where summing happens to be valid.
  for (const weights of [[[0.5, 0.5], [0.9, 0.1]], [[0.5, 0.5], [0.5, 0.5]]]) {
    const start = wire.workers.length;
    const request = runMcmcPool(ctx, 'post', { backend: 'amis', parallel: 2 });
    await until(() => wire.workers[start + 1] && message(wire.workers[start + 1], 'mcmcRun'));
    for (let i = 0; i < weights.length; i++) {
      const w = wire.workers[start + i], msg = message(w, 'mcmcRun');
      assert.equal(msg.sampleCount, 2);
      const ess = 1 / weights[i].reduce((s, x) => s + x * x, 0);
      const m = measure(i);
      m.fields.x.samples = new Float64Array(msg.sampleCount).fill(i);
      m.diagnostics = { method: 'amis', ess, nSamples: weights[i].length,
        perParam: { x: { rHat: NaN, essBulk: ess } } };
      w.reply(msg, { type: 'mcmcResult', measure: m });
    }
    const pooled = await request;
    const expected = 1 / weights.flatMap(ws => ws.map(x => x / weights.length))
      .reduce((s, x) => s + x * x, 0);
    assert.ok(Math.abs(pooled.diagnostics.ess - expected) < 1e-12);
    assert.equal(pooled.diagnostics.essFrac, pooled.diagnostics.ess / 4);
    assert.equal(pooled.diagnostics.perParam.x.essBulk, pooled.diagnostics.ess);
    assert.equal(pooled.fields.x.diagnostics, pooled.diagnostics);
    assert.deepEqual(Array.from(pooled.fields.x.samples), [0, 0, 1, 1]);
  }
});

test('AMIS pool cannot report positive ESS when a worker ESS is missing', async t => {
  const wire = transport(t), ctx = context();
  const request = runMcmcPool(ctx, 'post', { backend: 'amis', parallel: 2 });
  await until(() => wire.workers[1] && message(wire.workers[1], 'mcmcRun'));
  for (let i = 0; i < 2; i++) {
    const w = wire.workers[i], m = measure(i);
    m.diagnostics = { method: 'amis', nSamples: 2,
      perParam: { x: { rHat: NaN, essBulk: 2 } } };
    if (i === 0) m.diagnostics.ess = 2;
    w.reply(message(w, 'mcmcRun'), { type: 'mcmcResult', measure: m });
  }
  const pooled = await request;
  assert.equal(pooled.diagnostics.ess, 0);
  assert.equal(pooled.diagnostics.essFrac, 0);
  assert.equal(pooled.diagnostics.perParam.x.essBulk, 0);
});

test('selecting AMIS dispatches logweighted targets to workers and pools their atoms', async t => {
  const wire = transport(t), ctx = context();
  ctx.inferenceOpts = { backend: 'amis', amisIters: 2, amisSamples: 20, parallel: 2 };
  for (const [i, source] of [
    'w(x) = -0.5 * (x-2)^2\npost = logweighted(w, Normal(0, 1))',
    'x ~ Normal(0,1)\nw(p) = -0.5 * (p.x-2)^2\npost = logweighted(w, lawof((x=x)))',
  ].entries()) {
    setModel(ctx, source);
    const pending = getMeasure(ctx, 'post');
    const start = i * 2;
    await until(() => wire.workers[start + 1] && message(wire.workers[start + 1], 'mcmcRun'));
    for (const w of wire.workers.slice(start)) {
      const msg = message(w, 'mcmcRun');
      w.reply(msg, await createWorkerHandler().handle(structuredClone(msg)));
    }
    const m = await pending;
    assert.equal(m.diagnostics.method, 'amis');
    assert.equal(m.diagnostics.nSamples, 80);
    const samples = (i === 0 ? m : m.fields.x).samples;
    assert.equal(samples.length, ctx.SAMPLE_COUNT);
    assert.ok(samples.every(Number.isFinite));
  }
});
