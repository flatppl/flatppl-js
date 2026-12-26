// @ts-check
// @flatppl/viewer — sampler-worker subsystem —
//
// Spawns the Web Worker from ctx.SAMPLER_WORKER_URL on first use,
// multiplexes requests by id through ctx.pendingRequests, and
// surfaces a Promise-based sendWorker API the engine-facade and
// renderers use. cancelAllSampling tears the worker down and
// rejects every in-flight request — used by the Stop button and
// when SAMPLE_COUNT / REJECTION_BUDGET change.

/**
 * Asynchronously spawn the sampler worker, caching the result.
 * Returns a Promise<Worker> so callers can await spawn completion.
 *
 * Why blob-URL? VS Code webviews are sandboxed iframes whose CSP and
 * cross-origin posture refuses 'new Worker(webview-uri)' in some
 * VS Code versions. The reliable workaround is to fetch the bundle
 * text via the webview URI (which IS allowed by connect-src) and
 * spawn the worker from a same-origin blob: URL. This pattern is
 * also documented in the official VS Code webview samples.
 */
import type { Ctx } from './types';
import { engineBundle } from './bundle-context.js';
import { mathWasmUrl } from './math-view.js';
import { loadWasmApi } from './render-math.js';
import { errorFromReply } from '../../engine/worker-errors.js';
import { defaultAcceptance, GRADIENT_BACKENDS } from './util.js';

export function ensureSamplerWorker(ctx: Ctx): Promise<any> {
  if (ctx.samplerWorker) return Promise.resolve(ctx.samplerWorker);
  if (ctx.samplerWorkerPromise) return ctx.samplerWorkerPromise;

  const generation = ctx.samplingGeneration || 0;
  const startup = spawnWorker(ctx, 1, generation).then(function(w) {
    if ((ctx.samplingGeneration || 0) !== generation) {
      w.terminate();
      throw new Error('cancelled');
    }
    ctx.samplerWorker = w;
    // The latest per-rebuild env reset (derivations.ts), ahead of any request.
    if (ctx.workerEnvReset) sendWorkerNow(ctx, w, { type: 'setEnv', env: ctx.workerEnvReset, merge: false });
    return w;
  });
  ctx.samplerWorkerPromise = startup;

  startup.catch(function(err: any) {
    // A cancelled startup must not clear a later worker's startup promise.
    if (ctx.samplerWorkerPromise !== startup) return;
    ctx.samplerWorkerError = err;
    ctx.samplerWorkerPromise = null;
    console.error('FlatPPL: sampler worker unavailable:', err);
  });

  return startup;
}

export function wireWorker(ctx: Ctx, w: any) {
  w.addEventListener('message', function(ev: any) {
    const reply = ev.data;
    if (!reply || reply.id == null) return;
    const p = ctx.pendingRequests.get(reply.id);
    if (!p) return;
    // Progress messages stream mid-run: notify, but keep the request pending
    // (the final mcmcResult/error reply is what resolves it).
    if (reply.type === 'mcmcProgress') { if (p.onProgress) p.onProgress(reply); return; }
    ctx.pendingRequests.delete(reply.id);
    if (reply.type === 'error') p.reject(errorFromReply(reply));
    else p.resolve(reply);
  });
  w.addEventListener('error', function(e: any) {
    // A top-level worker error fails every outstanding request — there's
    // no way to know which request the error pertains to, and the worker
    // may be dead. Reject all and reset so a future request can retry
    // the spawn.
    console.error('FlatPPL sampler worker error:', e.message || e);
    for (const entry of ctx.pendingRequests.values()) entry.reject(new Error(e.message || 'worker crashed'));
    ctx.pendingRequests.clear();
    if (ctx.idlePool?.workers.includes(w)) releaseIdlePool(ctx);
    try { w.terminate(); } catch (_) {}
    if (ctx.samplerWorker === w) {
      ctx.samplerWorker = null;
      ctx.samplerWorkerPromise = null;
    }
  });
}

export function sendWorkerNow(ctx: Ctx, w: any, msg: any) {
  const id = ++ctx.samplerReqId;
  w.postMessage(Object.assign({ id: id }, msg));
}

// An imported member has a temporary view. Its requests must use the same
// counter, pending map and worker lifetimes as the owning graph.
export function sendWorker(view: Ctx, msg: any) {
  const ctx = view.executionOwner ?? view;
  if (ctx.bundleVersion !== view.bundleVersion) return Promise.reject(new Error('model changed'));
  const id = ++ctx.samplerReqId;
  const requests = ctx.pendingRequests;
  // Register before awaiting startup so Stop can reject this request even
  // while the bundle fetch is pending, or before a direct spawn settles.
  return new Promise(function(resolve, reject) {
    requests.set(id, { resolve, reject });
    ensureSamplerWorker(ctx).then(function(w: any) {
      if (!requests.has(id)) return;
      w.postMessage(Object.assign({ id }, msg));
    }).catch(function(err: any) {
      if (requests.delete(id)) reject(err);
    });
  });
}

/** Clear fixed references cached by the previous execution graph. */
export function resetWorkerEnv(ctx: Ctx, moduleRegistry?: Record<string, any>) {
  releaseIdlePool(ctx);
  const env = moduleRegistry && Object.keys(moduleRegistry).length
    ? { __moduleRegistry: moduleRegistry } : {};
  ctx.workerEnvReset = env;
  if (!ctx.samplerWorker && !ctx.samplerWorkerPromise && ctx.currentBindings?.size === 0) return;
  ensureSamplerWorker(ctx).then(w => {
    sendWorkerNow(ctx, w, { type: 'setEnv', env, merge: false });
  }).catch(error => console.error('FlatPPL: setEnv reset failed:', error));
}

/** Optimize a prepared model on demand. Share the result across bindings and
 * pooled workers. Gradient targets perform their own Rust optimization. */
export function prepareOrdinaryExecution(ctx: Ctx): Promise<void> | undefined {
  // The graph uses a temporary plot context for an imported member.
  // Prepare and reset the worker through its owning viewer.
  const owner = ctx.executionOwner;
  if (owner) {
    if (owner.bundleVersion !== ctx.bundleVersion) return Promise.reject(new Error('model changed'));
    const adopt = () => {
      if (owner.bundleVersion !== ctx.bundleVersion) throw new Error('model changed');
      ctx.derivationsState = owner.derivationsState;
      ctx.optimisedModel = owner.optimisedModel;
    };
    const pending = prepareOrdinaryExecution(owner);
    if (pending) return pending.then(adopt);
    adopt();
    return;
  }
  if (ctx.pendingSourceUpdate) return;
  if (ctx.optimisedModel !== undefined) return;
  if (ctx.optimisingExecution) return ctx.optimisingExecution;
  const execution = ctx.currentExecution;
  const wasmApiUrl = mathWasmUrl(ctx.CONFIG, typeof document === 'undefined' ? undefined : document.baseURI);
  if (!execution?.optimise || !wasmApiUrl) return;
  const version = ctx.bundleVersion;
  const generation = ctx.samplingGeneration;
  const checkCurrent = () => {
    if (ctx.disposed || ctx.bundleVersion !== version || ctx.currentExecution !== execution) throw new Error('model changed');
    if (ctx.samplingGeneration !== generation) throw new Error('cancelled');
  };
  const pause = execution.opts?.bundle?.files && Object.keys(execution.opts.bundle.files).length ? async () => {
    await new Promise<void>(resolve => setTimeout(resolve, 0));
    checkCurrent();
  } : undefined;
  const rewrite = ctx.CONFIG.workerModuleImports === false
    ? (request: any) => FlatPPLEngine.optimiseSource(request, () => loadWasmApi(ctx))
    : (request: any) => sendWorker(ctx, { type: 'optimiseSource', request, wasmApiUrl }).then((reply: any) => reply.rewrite);
  const pending = execution.optimise(rewrite, pause).then(async model => {
    checkCurrent();
    if (model) {
      const state = await FlatPPLEngine.orchestrator.buildDerivations(
        model.linkedBindings, { moduleRegistry: model.linkedModuleRegistry }, pause);
      checkCurrent();
      ctx.derivationsState = state;
      resetWorkerEnv(ctx, state.moduleRegistry);
    }
    ctx.optimisedModel = model;
  }).finally(() => {
    if (ctx.optimisingExecution === pending) ctx.optimisingExecution = undefined;
  });
  ctx.optimisingExecution = pending;
  return pending;
}

// Sampling charts, posterior modes and likelihoods have different objectives.
// Only reuse a prepared query within the same model and coordinate system.
async function prepareTarget(ctx: Ctx, worker: Worker, targets: Map<string, Promise<any>>,
  key: string, name: string, source: string | null, processOpts: any) {
  const cached = targets.get(key);
  if (cached) return cached;
  const wasmApiUrl = mathWasmUrl(ctx.CONFIG, typeof document === 'undefined' ? undefined : document.baseURI);
  if (!wasmApiUrl) throw new Error('Graph derivatives need the bundled WASM API.');
  const input = ctx.currentExecution?.inferenceInput?.();
  const request: Promise<any> = ctx.CONFIG.workerModuleImports === false
    ? FlatPPLEngine.prepareInferenceTarget(source, name, processOpts, () => loadWasmApi(ctx), input)
    : sendTo(ctx, worker, { type: 'prepareInferenceTarget', source, name, processOpts, wasmApiUrl, input })
      .then(reply => reply.target);
  targets.set(key, request);
  try { return await request; }
  catch (error) {
    if (targets.get(key) === request) targets.delete(key);
    throw error;
  }
}

function fitRequest(name: string, opts: any, fit: string, fisher: boolean, poissonFisher: boolean) {
  const metric = poissonFisher ? 'poisson' : fisher ? 'fisher' : 'observed';
  return { key: name + ':fit:' + fit + ':' + metric, requestOpts: { ...opts, fit, fisher, poissonFisher } };
}

// Count the data the likelihood actually scores. A large input table can
// reduce to just a handful of counts, cheaper to score in a batch.
function observationCount(value: any): number {
  if (value == null) return 0;
  if (typeof value !== 'object') return 1;
  if (FlatPPLEngine.value.isValue(value)) return value.data.length;
  if (value.__table__) return value.nrows;
  if (ArrayBuffer.isView(value)) return (value as Float64Array).length;
  return Object.values(value).reduce<number>((n, field) => n + observationCount(field), 0);
}

function largeLikelihood(state: Ctx['derivationsState'], name: string) {
  const d = state?.derivations[name];
  if (!state || d?.kind !== 'bayesupdate') return false;
  const { bindings, fixedValues } = state;
  return (d.subs ?? [d]).some((term: typeof d) => term.obsIR && observationCount(
    FlatPPLEngine.orchestrator.resolveIRToValue(term.obsIR, bindings, fixedValues, true)) >= 32);
}

export async function pointFit(view: Ctx, name: string, fit: string, fisher: boolean, options?: any) {
  const ctx = view.executionOwner ?? view;
  if (ctx.bundleVersion !== view.bundleVersion) throw new Error('model changed');
  const generation = ctx.samplingGeneration || 0;
  const targets = ctx.inferenceTargets ??= new Map();
  const execution = ctx.currentExecution;
  const processOpts = execution?.opts ?? {
    bundle: engineBundle({ bundleSources: ctx.currentBundleSources,
      bundleFiles: ctx.currentBundleFiles, bundleResolutions: ctx.currentBundleResolutions }),
    path: ctx.currentPath || undefined,
  };
  const worker = await ensureSamplerWorker(ctx);
  const poisson = options?.uncertainty === 'inla' && options.inlaCurvature !== 'observed';
  const { key, requestOpts } = fitRequest(name, processOpts, fit, fisher, poisson);
  const target = await prepareTarget(ctx, worker, targets, key, name, execution?.source ?? ctx.currentSource, requestOpts);
  if ((ctx.samplingGeneration || 0) !== generation || ctx.inferenceTargets !== targets) throw new Error('cancelled');
  const reply = await sendTo(ctx, worker, { type: 'pointFit', target, options });
  return { ...reply, charted: target.charted, gaussianBlocks: target.gaussianBlocks };
}

/**
 * Cancel any in-flight sample requests by terminating the worker
 * and rejecting every pending promise. The main-thread sample
 * cache is preserved, so bindings that finished before the cancel
 * stay available — only the in-flight request is dropped.
 *
 * The next sendWorker() call will lazily re-spawn the worker via
 * ensureSamplerWorker().
 */
export function cancelAllSampling(view: Ctx) {
  const ctx = view.executionOwner ?? view;
  ctx.samplingGeneration = (ctx.samplingGeneration || 0) + 1;
  releaseIdlePool(ctx);
  ctx.samplerWorkerPromise = null;
  if (ctx.samplerWorker) {
    try { ctx.samplerWorker.terminate(); } catch (_) {}
    ctx.samplerWorker = null;
  }
  for (const w of (ctx.mcmcPool || [])) { try { w.terminate(); } catch (_) {} }
  ctx.mcmcPool = [];
  const requests = ctx.pendingRequests;
  ctx.pendingRequests = new Map();
  for (const entry of requests.values()) {
    try { entry.reject(new Error('cancelled')); } catch (_) {}
  }
  requests.clear();
}

function releaseIdlePool(ctx: Ctx) {
  if (!ctx.idlePool) return;
  for (const w of ctx.idlePool.workers) w.terminate();
  ctx.idlePool = undefined;
}

// Spawn ONE fresh worker (direct, blob fallback), wired to ctx.pendingRequests
// and initialised. Shared by the regular sampler and the MCMC pool so both
// respect Stop while the bundle fetch or body read is pending.
async function spawnWorker(ctx: Ctx, seed: number, generation: number): Promise<any> {
  let w: any = null;
  try { w = new Worker(ctx.SAMPLER_WORKER_URL); } catch (_) { /* blob fallback */ }
  if (!w) {
    const resp = await fetch(ctx.SAMPLER_WORKER_URL);
    if ((ctx.samplingGeneration || 0) !== generation) throw new Error('cancelled');
    if (!resp.ok) throw new Error('failed to fetch worker bundle: ' + resp.status);
    const src = await resp.text();
    if ((ctx.samplingGeneration || 0) !== generation) throw new Error('cancelled');
    const url = URL.createObjectURL(new Blob([src], { type: 'application/javascript' }));
    w = new Worker(url);
    // Keep the URL alive until the worker has had time to parse its source.
    setTimeout(function () { try { URL.revokeObjectURL(url); } catch (_) {} }, 5000);
  }
  wireWorker(ctx, w);
  sendWorkerNow(ctx, w, { type: 'init', seed });
  return w;
}

// Own the pool before construction starts. Stop or a failed sibling startup
// invalidates that ownership; late arrivals then terminate instead of joining
// a newer run. Preserve seed order even when fetches finish out of order.
async function spawnPool(ctx: Ctx, seeds: number[], workers: Worker[] = []): Promise<Worker[]> {
  const generation = ctx.samplingGeneration || 0;
  const offset = workers.length;
  // Mark the pool busy before awaiting a blob URL. A second projection
  // requested at the same time must not take over a starting pool.
  workers.length += seeds.length;
  ctx.mcmcPool = workers;
  try {
    await Promise.all(seeds.map(async (seed, i) => {
      const w = await spawnWorker(ctx, seed, generation);
      if (ctx.mcmcPool !== workers || (ctx.samplingGeneration || 0) !== generation) {
        w.terminate();
        throw new Error('cancelled');
      }
      workers[offset + i] = w;
    }));
    if (ctx.mcmcPool !== workers) throw new Error('cancelled');
    return workers;
  } catch (err) {
    for (const w of workers) { try { w.terminate(); } catch (_) {} }
    if (ctx.mcmcPool === workers) ctx.mcmcPool = [];
    throw err;
  }
}

function sendTo(ctx: Ctx, w: Worker, msg: any, onProgress?: (m: any) => void, ports: MessagePort[] = []): Promise<any> {
  const id = ++ctx.samplerReqId;
  return new Promise(function (resolve, reject) {
    ctx.pendingRequests.set(id, { resolve, reject, onProgress, worker: w });
    w.postMessage(Object.assign({ id }, msg), ports);
  });
}

function availableCores() {
  return (typeof navigator !== 'undefined' && navigator.hardwareConcurrency) || 4;
}

function cleanupPool(ctx: Ctx, workers: Worker[]) {
  if (ctx.idlePool?.workers === workers) return;
  // A failed peer can leave the summarizing worker waiting for its chains.
  // Drop only requests owned by the pool we are about to terminate.
  for (const [id, request] of ctx.pendingRequests) {
    if (request.worker && workers.includes(request.worker)) {
      ctx.pendingRequests.delete(id);
      request.reject(new Error('cancelled'));
    }
  }
  for (const w of workers) { try { w.terminate(); } catch (_) { /* already gone */ } }
  // Only clear the shared pool if it still points at OUR workers — a run
  // cancelled while a later run already started must not wipe the live pool.
  if (ctx.mcmcPool === workers) ctx.mcmcPool = [];
}

/** Assign independent prior batches or aligned columns in draw order.
 * Borrow idle sampler workers so projections can use the compiled pool
 * without invalidating it. Each batch carries its own inputs and key. */
export async function drawBatches<T>(view: Ctx, count: number,
  compute: (index: number, send: (msg: any) => Promise<any>) => Promise<T>): Promise<T[]> {
  const ctx = view.executionOwner ?? view;
  const idle = ctx.idlePool;
  const size = Math.min(count, idle?.workers.length ?? availableCores());
  const generation = ctx.samplingGeneration;
  const execution = ctx.currentExecution;
  const results = new Array<T>(count);
  let next = 0;
  async function run(send: (message: any) => Promise<any>) {
    while (next < count) {
      if (generation !== ctx.samplingGeneration) throw new Error('cancelled');
      const index = next++;
      results[index] = await compute(index, send);
    }
  }
  if (size < 2 || ctx.mcmcPool?.length || !ctx.SAMPLER_WORKER_URL) {
    await run(m => sendWorker(view, m));
    return results;
  }
  const workers = idle?.workers ?? await spawnPool(ctx, Array(size).fill(ctx.rootSeed));
  ctx.idlePool = undefined;
  ctx.mcmcPool = workers;
  try {
    await Promise.all(workers.slice(0, size).map(worker => {
      sendWorkerNow(ctx, worker, { type: 'setEnv', env: ctx.workerEnvReset, merge: false });
      return run(m => sendTo(ctx, worker, m));
    }));
    if (execution && execution === ctx.currentExecution && ctx.mcmcPool === workers) {
      ctx.idlePool = idle ?? { workers, execution };
      ctx.mcmcPool = [];
    }
    return results;
  } finally {
    cleanupPool(ctx, workers);
  }
}

/** Fixed observations and environment entries are shared across the draw
 * axis. Monte Carlo marginalization needs one uninterrupted random stream. */
export function columnSender(ctx: Ctx, isCurrent: () => boolean, type: 'evaluateN' | 'logDensityN') {
  const env = {};
  return async (msg: any) => {
    if (!isCurrent()) throw new Error('model changed');
    if (msg.type === 'setEnv') Object.assign(env, msg.env);
    const single = () => sendWorker(ctx, msg);
    if (msg.type !== type || msg.pointsBatched || msg.mcSeed != null || msg.mcMarginalizationCount != null
        || (type === 'logDensityN' && msg.tally !== 'clamped')) return single();
    const n = msg.count;
    const owner = ctx.executionOwner ?? ctx;
    const width = Math.min(availableCores(), Math.ceil(n / (type === 'evaluateN' ? 2048 : 16384)));
    if (width < 2 || owner.mcmcPool?.length || owner.idlePool?.workers.length === 1) return single();
    const refs = Object.entries<any>(msg.refArrays ?? {});
    // Preserve structured, oriented and complex cells on their existing path.
    if (!refs.length || !refs.every(([, v]) => v instanceof Float64Array ? v.length === n
      : v?.shape?.[0] === n && v.data instanceof Float64Array && !v.t && !v.im && !v.strides)) return single();
    const parts = await drawBatches(ctx, width, async (i, send) => {
      if (!isCurrent()) throw new Error('model changed');
      const start = Math.floor(n * i / width), end = Math.floor(n * (i + 1) / width);
      const refArrays = Object.fromEntries(refs.map(([key, v]) => {
        if (v instanceof Float64Array) return [key, v.slice(start, end)];
        const stride = v.data.length / n;
        return [key, { ...v, shape: [end - start, ...v.shape.slice(1)], data: v.data.slice(start * stride, end * stride) }];
      }));
      await send({ type: 'setEnv', merge: true, env });
      return send({ ...msg, count: end - start, refArrays });
    });
    const first = parts[0];
    if (parts.some(p => !(p.samples instanceof Float64Array) || p.imag || String(p.dims) !== String(first.dims))) return single();
    const samples = new Float64Array(parts.reduce((sum, p) => sum + p.samples.length, 0));
    let offset = 0;
    for (const p of parts) { samples.set(p.samples, offset); offset += p.samples.length; }
    return { ...first, samples };
  };
}

// One link from each peer to the first worker, scoped to this request.
// The renderer sees progress and the final results, never the raw chain pool.
function runChains(ctx: Ctx, workers: Worker[], request: (i: number) => any,
  report: (i: number, message: any) => void, chainCount = 0) {
  const links = workers.slice(1).map(() => new MessageChannel());
  // Free workers claim the next independent chain. Chain IDs determine the
  // random stream and output order, regardless of worker speed or tree depth.
  let next = workers.length;
  const queued = workers.length > 1 && chainCount > workers.length;
  return Promise.all(workers.map((worker, i) => {
    const ports = i === 0 ? links.map(link => link.port1) : [links[i - 1].port2];
    const route = i === 0 ? { chainInputs: ports.slice() } : { chainOutput: ports[0] };
    const msg = { ...request(i), ...route };
    msg.ids = workers.length === 1 ? Array.from({ length: chainCount }, (_, id) => id) : i < chainCount ? [i] : [];
    if (queued) {
      const { port1, port2 } = new MessageChannel();
      port1.onmessage = () => port1.postMessage(next < chainCount ? next++ : null);
      msg.queue = port2;
      ports.push(port2);
      return sendTo(ctx, worker, msg, m => report(i, m), ports).finally(() => port1.close());
    }
    return sendTo(ctx, worker, msg, m => report(i, m), ports);
  }));
}

// Concatenate per-worker posterior measures (each a record of scalar/array
// field measures) into one, and combine diagnostics: acceptRate averaged,
// per-parameter R̂ taken as the worst (conservative) across the independent
// runs, bulk-ESS summed (ESS is additive across independent chains/ensembles).
function poolMeasures(measures: any[], globalPerParam?: any): any {
  if (measures.length === 1) {
    // Single worker: its diagnostics already span its chains. Drop the raw-chain
    // payload (only the pool needs it) before the measure reaches the renderer;
    // fields share this diagnostics object by reference, so one delete suffices.
    const m = measures[0];
    if (m && m.diagnostics && m.diagnostics.rawChains) delete m.diagnostics.rawChains;
    return m;
  }
  const first = measures[0];
  const cat = (key: string, arrs: Float64Array[]) => {
    let n = 0; for (const a of arrs) n += a.length;
    const out = new Float64Array(n); let o = 0;
    for (const a of arrs) { out.set(a, o); o += a.length; }
    return out;
  };
  // True total draws across the pooled runs (each worker reports its own count),
  // surfaced in the combined diagnostics so the viewer shows real draws, not the
  // atom count after a display resample.
  let nSamp = 0; for (const m of measures) nSamp += ((m.diagnostics || {}).nSamples || 0);
  const fields: any = {};
  // A scalar or an array is one sampled field, with no public field label.
  const record = first.shape === 'record';
  for (const fn of record ? Object.keys(first.fields) : ['value']) {
    const parts = measures.map((m) => record ? m.fields[fn] : m);
    const samples = cat(fn, parts.map((p: any) => p.samples));
    if (parts[0].shape === 'array') {
      const dims = parts[0].dims;
      const stride = dims.reduce((a: number, b: number) => a * b, 1);
      fields[fn] = { shape: 'array', dims, samples, logWeights: null, logTotalmass: 0,
        n_eff: samples.length / stride, value: { shape: [samples.length / stride].concat(dims), data: samples } };
    } else {
      fields[fn] = { samples, logWeights: null, logTotalmass: 0, n_eff: samples.length,
        value: { shape: [samples.length], data: samples } };
    }
    if (parts[0].imag) {
      fields[fn].imag = cat(fn, parts.map((p:any) => p.imag));
      fields[fn].value.im = fields[fn].imag;
      fields[fn].dtype = 'complex';
    }
  }
  // Combine diagnostics.
  let accSum = 0; const perParam: any = {};
  for (const m of measures) {
    const dg = m.diagnostics || {};
    accSum += (dg.acceptRate || 0);
    for (const k of Object.keys(dg.perParam || {})) {
      const e = dg.perParam[k];
      if (!perParam[k]) perParam[k] = { rHat: 0, essBulk: 0 };
      perParam[k].rHat = Math.max(perParam[k].rHat, e.rHat || 0);
      perParam[k].essBulk += (e.essBulk || 0);
    }
  }
  const totalN = fields[Object.keys(fields)[0]].n_eff;
  // Independent AMIS fits have equal mass. Preserve each fit's relative
  // weights when combining proposals, even if their normalizers differ.
  const logWeights = first.logWeights ? cat('weights', measures.map(m => {
    const lw: Float64Array = m.logWeights;
    const max = lw.reduce((a,b) => Math.max(a,b), -Infinity);
    const logSum = Math.log(lw.reduce((s,v) => s + Math.exp(v - max), 0)) + Math.log(measures.length);
    return lw.map(v => (v - max) - logSum);
  })) : null;
  // Freeze-then-parallel (mh) distributes full-length chains across the pool, so
  // split-R̂ / bulk-ESS must be computed once over ALL chains — `globalPerParam`,
  // computed by an engine worker over the concatenated raw chains. The per-worker
  // max-R̂ / sum-ESS aggregation above is the fallback (ensemble backends, or a
  // pool whose workers did not ship raw chains).
  const pp = globalPerParam || perParam;
  // Per-method combined diagnostics. nSamples is ALWAYS the summed TRUE draw
  // count (`nSamp`), never `totalN` — the latter is the concatenated atom count
  // (= pool size × sampleCount), which would mislabel the run with ~10^5.
  let diag: any;
  if (first.diagnostics?.method === 'enumeration') {
    diag = { method: 'enumeration', nSamples: nSamp, perParam: pp };
  } else if (first.diagnostics && first.diagnostics.method === 'ess-slice') {
    // Elliptical slice: chains pooled like MH (R̂ worst, ESS summed via perParam
    // above), but keep the ess-slice tag + mode + mean shrinks for the readout.
    let shr = 0, k = 0; for (const m of measures) { const d = m.diagnostics || {}; if (Number.isFinite(d.meanShrinks)) { shr += d.meanShrinks; k++; } }
    diag = { method: 'ess-slice', mode: first.diagnostics.mode, meanShrinks: k > 0 ? shr / k : NaN, perParam: pp, nSamples: nSamp };
  } else if (first.diagnostics && first.diagnostics.method === 'smc') {
    // Independent SMC runs each give an unbiased estimate Ẑ_r of the evidence;
    // the pooled unbiased estimate is their ARITHMETIC mean, reported as its log
    // (= log-sum-exp(logZ_r) − log k). Worst-case rung count, mean acceptance.
    let mx = -Infinity; for (const m of measures) { const z = (m.diagnostics || {}).logZ; if (Number.isFinite(z) && z > mx) mx = z; }
    let s = 0, k = 0, accS = 0, rMax = 0;
    for (const m of measures) { const d = m.diagnostics || {}; if (Number.isFinite(d.logZ)) { s += Math.exp(d.logZ - mx); k++; } accS += (d.acceptRate || 0); rMax = Math.max(rMax, d.rungs || 0); }
    const logZ = k > 0 ? mx + Math.log(s / k) : NaN;
    diag = { method: 'smc', logZ, rungs: rMax, acceptRate: accS / measures.length, nSamples: nSamp };
  } else if (first.diagnostics && first.diagnostics.method === 'amis') {
    // Each worker contributes mass 1/R, so the combined
    // weight-concentration ESS is R² / Σ_r(1/ESS_r), not Σ_r ESS_r. Missing or
    // invalid worker ESS cannot certify positive pooled weight ESS.
    let inverseEss = 0, kMax = 0;
    for (const m of measures) {
      const dg = m.diagnostics || {};
      inverseEss += Number.isFinite(dg.ess) && dg.ess > 0 ? 1 / dg.ess : Infinity;
      kMax = Math.max(kMax, dg.K || 0);
    }
    const ess = measures.length * measures.length / inverseEss;
    for (const k of Object.keys(perParam)) perParam[k].essBulk = ess;
    // Pool evidence estimates on the original scale, then take the logarithm.
    // Adaptive reuse/mixture approximation need not give unbiased estimates.
    let mxZ = -Infinity; for (const m of measures) { const z = (m.diagnostics || {}).logZ; if (Number.isFinite(z) && z > mxZ) mxZ = z; }
    let sZ = 0, kZ = 0; for (const m of measures) { const z = (m.diagnostics || {}).logZ; if (Number.isFinite(z)) { sZ += Math.exp(z - mxZ); kZ++; } }
    const amisLogZ = kZ > 0 ? mxZ + Math.log(sZ / kZ) : NaN;
    diag = { method: 'amis', logZ: amisLogZ, ess, essFrac: nSamp > 0 ? ess / nSamp : 0, K: kMax, nSamples: nSamp, perParam };
  } else if (first.diagnostics && first.diagnostics.method === 'nested') {
    // Nested currently always runs as a single share (see runMcmcPool's
    // else-branch below), so this is unreachable in practice — poolMeasures
    // returns measures[0] as-is via the length===1 fast path above, which
    // already carries logTotalmass = logZ (set in mat-density.ts). Kept for
    // parity with the other methods / in case nested ever gets pooled.
    diag = { method: 'nested', logZ: first.diagnostics.logZ, logZerr: first.diagnostics.logZerr,
      nLive: first.diagnostics.nLive, efficiency: first.diagnostics.efficiency,
      ess: first.diagnostics.ess, perParam: pp, nSamples: nSamp };
  } else {
    diag = { acceptRate: accSum / measures.length, perParam: pp, nSamples: nSamp };
    if (first.diagnostics?.method === 'ram' || first.diagnostics?.method === 'slice') diag.method = first.diagnostics.method;
  }
  if (first.diagnostics?.retained) {
    diag.retained = true;
    if (first.diagnostics.chainCount) diag.chainCount = measures.reduce((sum,m) => sum + m.diagnostics.chainCount, 0);
  }
  // Attach to the record AND every field measure: the viewer renders a single
  // field on its own and reads its diagnostics for the draw-count label.
  for (const fn in fields) { if (fields[fn]) fields[fn].diagnostics = diag; }
  // Nested's evidence readout is the record's logTotalmass (mirrors the
  // single-worker measure, which mat-density.ts sets directly) — without this
  // a pooled nested run would show logTotalmass=0 in the evidence badge.
  const logTotalmass = diag.method === 'nested' && Number.isFinite(diag.logZ) ? diag.logZ : 0;
  const n_eff = logWeights ? diag.ess : totalN;
  if (!record) return { ...fields.value, shape: first.shape, logTotalmass, logWeights, n_eff };
  return { shape: 'record', fields, logWeights, logTotalmass, n_eff, diagnostics: diag };
}

/** Run each independent chain, cloud or requested replica once. Keep
 * adaptation, live points and population updates together within a fit. */
export async function runMcmcPool(view: Ctx, name: string, opts: any): Promise<any> {
  const ctx = view.executionOwner ?? view;
  if (ctx.bundleVersion !== view.bundleVersion) throw new Error('model changed');
  if (ctx.CONFIG?.retainDraws) opts = { ...opts, retainDraws: true };
  const gradient = GRADIENT_BACKENDS.includes(opts.backend);
  if (!gradient) {
    const pending = prepareOrdinaryExecution(ctx);
    if (pending) await pending;
  }
  const activeExecution = () => (gradient ? null : ctx.optimisedModel?.execution) ?? ctx.currentExecution;
  const execution = activeExecution();
  const source = execution?.source ?? ctx.currentSource;
  // Each worker re-processes `source` to build a self-contained ctx; for a
  // multi-file model (spec §04 load_module) it must carry the bundle + path,
  // else the worker's graph leaves `mod.member` refs unresolved and the
  // posterior has no derivation. Single-file models pass an empty bundle.
  const processOpts: any = execution?.opts ?? {
    bundle: engineBundle({ bundleSources: ctx.currentBundleSources,
      bundleFiles: ctx.currentBundleFiles, bundleResolutions: ctx.currentBundleResolutions }),
    path: ctx.currentPath || undefined,
  };
  const sampleCount = ctx.SAMPLE_COUNT;
  const baseSeed = (opts.seed ?? ctx.rootSeed ?? 1) | 0;
  const hw = availableCores();
  const cap = opts.parallel ?? hw;
  if (!Number.isSafeInteger(cap) || cap < 1) throw new Error('Choose a positive whole number of workers.');
  // Keep one pool for the current graph. Ordinary workers keep their parsed
  // model across init, which resets the random stream and the environment.
  // Gradient requests carry their own seeds and share only compiled queries.
  const reuse = (size: number) => {
    const idle = ctx.idlePool;
    if (!idle) return;
    if (idle.execution !== execution || idle.workers.length !== size || !!idle.target !== gradient) {
      releaseIdlePool(ctx);
      return;
    }
    ctx.idlePool = undefined;
    ctx.mcmcPool = idle.workers;
    if (!gradient) idle.workers.forEach((w, i) => sendWorkerNow(ctx, w, { type: 'init', seed: baseSeed + i * 7919 }));
    return idle;
  };
  const finish = (workers: Worker[], measure: any, target?: object) => {
    if (execution && ctx.mcmcPool === workers && execution === activeExecution()) {
      ctx.mcmcPool = [];
      ctx.idlePool = { workers, execution, target };
    }
    return measure;
  };

  if (gradient) {
    // The settings panel retains each method's controls between runs.
    if (opts.backend === 'mclmc') {
      opts = { ...opts, metric: opts.mclmcMetric, stepSize: opts.mclmcStep, integrator: opts.mclmcIntegrator };
    } else if (['unit', 'fisher', 'priorFisher', 'pathfinder'].includes(opts.metric)) {
      opts = { ...opts, inverseMetric: undefined };
    }
    // Resolve a blank target on the worker request, keeping the saved options intact.
    if (opts.targetAcceptance == null && (opts.backend === 'nuts' || opts.backend === 'mala')) {
      opts = { ...opts, targetAcceptance: defaultAcceptance(opts.backend) };
    }
    // SVGD runs two independent clouds, whose disagreement is its diagnostic.
    const particles = opts.backend === 'svgd';
    const singleFit = ['pathfinder', 'mgvi', 'geovi', 'laplace', 'nested-laplace', 'inla'].includes(opts.backend);
    const count = singleFit ? 1 : particles ? 2 : (opts.chains ?? 4);
    if (!Number.isInteger(count) || count < 1) throw new Error('Choose at least one chain.');
    if (!particles && opts.draws != null && (!Number.isInteger(opts.draws) || opts.draws < 1)) throw new Error('Choose at least one retained draw.');
    if (!particles && opts.initPositions != null && opts.initPositions.length !== count) {
      throw new Error(`Supply one initial position per ${singleFit ? 'fit' : 'chain'} (${count} total).`);
    }
    const generation = ctx.samplingGeneration || 0;
    const targets = ctx.inferenceTargets ??= new Map();
    const batchFit = (opts.backend === 'geovi' || (opts.backend === 'mgvi' && opts.mgviMetric !== 'lbfgs'))
      && opts.solver !== 'cg' && cap > 1;
    const size = Math.min(count, cap);
    const idle = reuse(batchFit ? ctx.idlePool?.workers.length ?? size : size);
    const workers = idle?.workers ?? await spawnPool(ctx, Array(size).fill(baseSeed));
    const progress = Array(count).fill(0);
    try {
      const nutsOrBalls = opts.backend === 'nuts' || opts.backend === 'balls';
      const poissonFisher = nutsOrBalls && opts.metric === 'fisher';
      const priorFisher = nutsOrBalls && opts.metric === 'priorFisher';
      const geometric = opts.backend === 'geovi';
      const fisher = geometric || priorFisher || (opts.backend === 'mgvi' && opts.mgviMetric !== 'lbfgs');
      const { key, requestOpts } = opts.backend === 'inla'
        ? fitRequest(name, processOpts, 'map', false, opts.inlaCurvature !== 'observed')
        : {
          key: geometric ? name + ':geovi' : fisher ? name + ':priorFisher' : poissonFisher ? name + ':fisher' : name,
          requestOpts: fisher || poissonFisher ? { ...processOpts, poissonFisher, fisher, geometric } : processOpts,
        };
      const target = await prepareTarget(ctx, ctx.samplerWorker ?? workers[0], targets, key, name, source, requestOpts)
        .catch(error => {
          if (opts.backend === 'mgvi' && fisher && error.message !== 'cancelled') {
            throw new Error(error.message + ' For an approximate metric, select L-BFGS in the MGVI settings.');
          }
          throw error;
        });
      if ((ctx.samplingGeneration || 0) !== generation || ctx.inferenceTargets !== targets) throw new Error('cancelled');
      if (nutsOrBalls && opts.metric === 'auto') {
        // BaLLS selects its geometry and transition together in the engine.
        const metric = target.dimension >= 2 && target.dimension <= 32 ? 'dense' : 'diagonal';
        opts = { ...opts, metric: opts.backend === 'balls' ? 'auto' : metric, inverseMetric: undefined };
      }
      // The first initial point can change between runs. Factor once for all
      // chains, off the UI thread, after retrieving the cached query.
      if (poissonFisher || priorFisher) {
        const { fisher } = await sendTo(ctx, workers[0], { type: 'prepareFisher', target, start: opts.initPositions?.[0], seed: baseSeed });
        if ((ctx.samplingGeneration || 0) !== generation || ctx.inferenceTargets !== targets) throw new Error('cancelled');
        opts = { ...opts, fisher };
      }
      // A dense variational fit has one optimizer. Batch its independent
      // Fisher products after preparation reveals the coordinate count.
      const fitSize = batchFit && target.fisher && (opts.solver === 'dense' || target.dimension <= 256)
        ? Math.min(cap, Math.max(1, Math.ceil(target.dimension / 16))) : 1;
      const previous = idle?.target === target ? workers.length : 0;
      if (batchFit) {
        for (const w of workers.splice(fitSize)) w.terminate();
        if (fitSize > workers.length) await spawnPool(ctx, Array(fitSize - workers.length).fill(baseSeed), workers);
      }
      const [reply] = await runChains(ctx, workers, i => ({
        type: 'gradientChains', target: i < previous ? undefined : target, seed: baseSeed, opts,
        batchFit: fitSize > 1,
      }), (_, m) => {
        progress[m.chainId] = m.frac;
        ctx.onSamplingProgress?.(progress.reduce((sum, p) => sum + p, 0) / count, m.phase);
      }, count);
      return finish(workers, reply.measure, target);
    } finally {
      cleanupPool(ctx, workers);
    }
  }

  // Share one fit query across workers. They only need the scalar likelihood.
  let likelihood: unknown;
  if (ctx.currentExecution && largeLikelihood(ctx.derivationsState, name)) {
    const targets = ctx.inferenceTargets ??= new Map();
    const generation = ctx.samplingGeneration || 0;
    const original = ctx.currentExecution;
    const { key, requestOpts } = fitRequest(name, original.opts, 'mle', false, false);
    const worker = await ensureSamplerWorker(ctx);
    // A sampler can use a density even if the fit compiler cannot differentiate it.
    likelihood = await prepareTarget(ctx, worker, targets, key, name, original.source, requestOpts)
      .catch(() => undefined);
    if ((ctx.samplingGeneration || 0) !== generation || ctx.inferenceTargets !== targets) throw new Error('cancelled');
  }
  // Gradient starts are in model coordinates. Worker continuations below
  // supply their own positions in unconstrained coordinates.
  if (opts.initPositions) opts = { ...opts, initPositions: undefined };
  const spawnOrdinary = (size: number) => spawnPool(ctx, Array.from({ length: size }, (_, i) => baseSeed + i * 7919));
  // Adaptive chains share one warmup. ESS shares the Gaussian fitted to
  // the full warmup population. Ordinary slice needs no shared state.
  const ellipse = opts.backend === 'elliptical-slice-sampler';
  if (ellipse || ['mh', 'ram', 'slice'].includes(opts.backend)) {
    const count = opts.walkers ?? opts.chains ?? 4;
    if (!Number.isSafeInteger(count) || count < 1) throw new Error('Choose at least one chain.');
    const size = Math.min(cap, count);
    const workers = reuse(size)?.workers ?? await spawnOrdinary(size);
    const common = { type: 'mcmcRun', source, name, processOpts, likelihood };
    let seed = baseSeed, settings = opts, warmFraction = 0;
    try {
      if (opts.backend === 'mh' || opts.backend === 'ram' || (ellipse && count > 1)) {
        const warmup = opts.warmup ?? 1000;
        warmFraction = warmup / (warmup + (opts.draws ?? 1000));
        const warm = await sendTo(ctx, workers[0], {
          ...common, seed, sampleCount: ellipse ? sampleCount : 1,
          inferenceOpts: { ...opts, seed, chains: count, walkers: count, mcmcPhase: 'warmup', draws: 1 },
        }, m => ctx.onSamplingProgress?.(warmFraction * m.frac, 'warmup'));
        const { endPositions, ...initAdapt } = warm.measure.diagnostics.warmup;
        settings = { ...opts, mcmcPhase: 'sample', warmup: 0, initAdapt, initPositions: endPositions };
        seed += 104729;
      }
      const request = {
        ...common, sampleCount: Math.ceil(sampleCount / count), seed,
        inferenceOpts: { ...settings, seed, chains: 1, walkers: 1 },
      };
      const progress = Array(count).fill(0);
      const report = (m: any) => {
        progress[m.chainId ?? 0] = m.frac;
        const fraction = progress.reduce((sum, p) => sum + p, 0) / count;
        ctx.onSamplingProgress?.(warmFraction + (1 - warmFraction) * fraction, m.phase);
      };
      if (count === 1) {
        const reply = await sendTo(ctx, workers[0], request, report);
        return finish(workers, poolMeasures([reply.measure]));
      }
      const replies = await runChains(ctx, workers, () => request, (_, m) => report(m), count);
      const runs = replies.flatMap(r => r.runs).sort((a, b) => a.chainId - b.chainId);
      return finish(workers, poolMeasures(runs.map(r => r.measure), replies[0].perParam));
    } finally {
      cleanupPool(ctx, workers);
    }
  }

  // A population shares adaptation and weights. Explicit replicas are full
  // runs. Queue them by replica ID without multiplying the requested work.
  const replicated = ['emcee', 'demcz', 'amis', 'smc'].includes(opts.backend);
  const runs = replicated ? opts.parallel ?? 1 : 1;
  if (replicated && opts.parallel == null && hw > 1) {
    // Split only the proposals that can be scored against the same
    // population. Never turn walkers, particles or draws into extra runs.
    // Tiny half-ensembles spend more time messaging than scoring. Use
    // the prepared likelihood dimension when the walker count is automatic.
    const dimension = (likelihood as { dimension?: number } | undefined)?.dimension ?? 0;
    const walkers = opts.walkers ?? (opts.backend === 'emcee' ? 2 * dimension + 2 : 2 * dimension);
    const batches = opts.backend === 'smc'
      ? (opts.smcParticles ?? opts.particles ?? 2000) / Math.max(2, opts.smcSteps ?? 12) / 64
      : opts.backend === 'amis' ? (opts.amisSamples ?? Math.min(500, (opts.draws ?? 1000) / 4)) / 64
      : walkers / (opts.backend === 'emcee' ? 2 : 1) / 16;
    const size = Math.min(hw, Math.ceil(batches));
    if (size > 1) {
      const workers = reuse(size)?.workers ?? await spawnOrdinary(size);
      try {
        const [reply] = await runChains(ctx, workers, () => ({
          type: 'mcmcRun', source, name, processOpts, likelihood, seed: baseSeed, sampleCount,
          inferenceOpts: { ...opts, seed: baseSeed }, batchScores: true,
        }), (_, m) => ctx.onSamplingProgress?.(m.frac, m.phase));
        return finish(workers, reply.measure);
      } finally {
        cleanupPool(ctx, workers);
      }
    }
  }
  const size = Math.min(hw, runs);
  const workers = reuse(size)?.workers ?? await spawnOrdinary(size);
  const progress = Array(runs).fill(0);
  const measures = new Array(runs);
  let next = 0;
  try {
    await Promise.all(workers.map(async worker => {
      while (next < runs) {
        const i = next++, seed = baseSeed + i * 7919;
        const reply = await sendTo(ctx, worker, {
          type: 'mcmcRun', source, name, processOpts, likelihood, seed,
          inferenceOpts: { ...opts, seed }, sampleCount: Math.ceil(sampleCount / runs),
        }, m => {
          progress[i] = m.frac;
          ctx.onSamplingProgress?.(progress.reduce((sum, p) => sum + p, 0) / runs, m.phase);
        });
        measures[i] = reply.measure;
      }
    }));
    return finish(workers, poolMeasures(measures));
  } finally {
    cleanupPool(ctx, workers);
  }
}
