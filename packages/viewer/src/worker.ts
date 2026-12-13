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
async function spawnPool(ctx: Ctx, seeds: number[]): Promise<any[]> {
  const generation = ctx.samplingGeneration || 0;
  const workers: any[] = [];
  ctx.mcmcPool = workers;
  try {
    await Promise.all(seeds.map(async (seed, i) => {
      const w = await spawnWorker(ctx, seed, generation);
      if (ctx.mcmcPool !== workers || (ctx.samplingGeneration || 0) !== generation) {
        w.terminate();
        throw new Error('cancelled');
      }
      workers[i] = w;
    }));
    if (ctx.mcmcPool !== workers) throw new Error('cancelled');
    return workers;
  } catch (err) {
    for (const w of workers) { try { w.terminate(); } catch (_) {} }
    if (ctx.mcmcPool === workers) ctx.mcmcPool = [];
    throw err;
  }
}

function sendTo(ctx: Ctx, w: any, msg: any, onProgress?: (m: any) => void): Promise<any> {
  const id = ++ctx.samplerReqId;
  return new Promise(function (resolve, reject) {
    ctx.pendingRequests.set(id, { resolve, reject, onProgress });
    w.postMessage(Object.assign({ id }, msg));
  });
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
  if (first.diagnostics && first.diagnostics.method === 'ess-slice') {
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
    if (first.diagnostics?.method === 'ram') diag.method = 'ram';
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

// Run an MCMC posterior off the main thread, parallelised across a worker pool.
// `name` is the bayesupdate binding; `opts` is ctx.inferenceOpts.
//  • emcee / demcz / amis / smc — one run, or pool explicit parallel replicates.
//  • mh — FREEZE-THEN-PARALLEL: adapt once on a single worker (full sequential
//    warmup → the exact single-worker proposal), then run each FULL-length,
//    independent chain on its own worker under that frozen proposal. Same chains,
//    same proposal, same length as a single-worker run — identical quality — with
//    the sampling phase spread across cores. split-R̂ / bulk-ESS recomputed once
//    over all chains globally.
//  • elliptical-slice / nested / other — single worker: elliptical-slice has
//    no adapted proposal to freeze; nested is a single sequential live-point
//    run (not parallel across independent chains), so pooling it would just
//    fragment one run into smaller, less-live-point-rich sub-runs.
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
  const hw = (typeof navigator !== 'undefined' && (navigator as any).hardwareConcurrency) || 4;
  const cap = Math.max(1, Math.min(opts.parallel || hw, 8));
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
  const cleanup = (workers: any[]) => {
    if (ctx.idlePool?.workers === workers) return;
    for (const w of workers) { try { w.terminate(); } catch (_) { /* already gone */ } }
    // Only clear the shared pool if it still points at OUR workers — a run
    // cancelled while a later run already started must not wipe the live pool.
    if (ctx.mcmcPool === workers) ctx.mcmcPool = [];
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
    const size = Math.min(count, cap);
    const idle = reuse(size);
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
      const groups: number[][] = workers.map(() => []);
      for (let id = 0; id < count; id++) groups[id % workers.length].push(id);
      const replies = await Promise.all(groups.map((ids, i) => sendTo(ctx, workers[i], {
        type: 'gradientChains', target: idle?.target === target ? undefined : target, ids, seed: baseSeed, opts,
      }, (m: any) => {
        progress[m.chainId] = m.frac;
        ctx.onSamplingProgress?.(progress.reduce((sum, p) => sum + p, 0) / count, m.phase);
      })));
      const reply: any = await sendTo(ctx, workers[0], { type: 'gradientResult', method: opts.backend,
        chains: replies.flatMap(r => r.chains) });
      return finish(workers, reply.measure, target);
    } finally {
      cleanup(workers);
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
  // ---- mh: freeze-then-parallel ------------------------------------------
  if (opts.backend === 'mh' || opts.backend === 'ram') {
    const nChains = Math.max(1, (opts.walkers ?? opts.chains ?? 4) | 0);
    const P = Math.max(1, Math.min(cap, nChains));
    const workers = reuse(P)?.workers ?? await spawnOrdinary(P);
    // Two-phase progress: warmup fills [0, wFrac] (one worker), sampling fills
    // the rest (all workers, mean). Monotonic — no reset between phases.
    const W = (opts.warmup ?? 1000) | 0, D = (opts.draws ?? 1000) | 0;
    const wFrac = (W + D) > 0 ? W / (W + D) : 0.5;
    let inSample = false;
    const sfracs = new Array(P).fill(0);
    const report = (i: number, m: any) => {
      if (!ctx.onSamplingProgress) return;
      if (!inSample) { ctx.onSamplingProgress(wFrac * (m.frac || 0), 'warmup'); return; }
      sfracs[i] = m.frac || 0;
      let s = 0; for (const f of sfracs) s += f;
      ctx.onSamplingProgress(wFrac + (1 - wFrac) * (s / P), 'sample');
    };
    try {
      // Phase 1 — full warmup on ONE worker over all chains (draws:1 is a
      // throwaway; we harvest the tuned proposal + warmed chain positions).
      const warm: any = await sendTo(ctx, workers[0], {
        type: 'mcmcRun', source, name, processOpts, likelihood,
        inferenceOpts: Object.assign({}, opts, { seed: baseSeed, mcmcPhase: 'warmup', chains: nChains, walkers: nChains, draws: 1 }),
        sampleCount: 1, seed: baseSeed,
      }, (m: any) => report(0, m));
      const wd = warm.measure.diagnostics.warmup;   // { L, scale, endPositions[nChains] }
      const frozen = { L: wd.L, scale: wd.scale };
      // Distribute the warmed chains round-robin across the workers.
      const assign: Float64Array[][] = Array.from({ length: P }, () => []);
      for (let c = 0; c < nChains; c++) assign[c % P].push(wd.endPositions[c]);
      inSample = true;
      // Phase 2 — each worker samples its chain subset for the FULL draws under
      // the shared frozen proposal (no re-adaptation), resuming warmed positions.
      const sampReplies = await Promise.all(assign.map((positions, i) =>
        positions.length === 0 ? Promise.resolve(null)
          : sendTo(ctx, workers[i], {
            type: 'mcmcRun', source, name, processOpts, likelihood,
            inferenceOpts: Object.assign({}, opts, {
              seed: baseSeed + 104729 + i * 7919, mcmcPhase: 'sample', warmup: 0,
              chains: positions.length, walkers: positions.length, initAdapt: frozen, initPositions: positions,
            }),
            sampleCount: Math.ceil(sampleCount / P), seed: baseSeed + 104729 + i * 7919,
          }, (m: any) => report(i, m))));
      const measures = sampReplies.filter(Boolean).map((r: any) => r.measure);
      // Global split-R̂ / bulk-ESS over ALL chains (each worker holds a subset).
      let globalPerParam: any = null;
      if (measures.length > 1 && measures.every((m: any) => m && m.diagnostics && m.diagnostics.rawChains)) {
        const names = Object.keys(measures[0].diagnostics.rawChains);
        const chains: any = {};
        for (const nm of names) {
          chains[nm] = [];
          for (const m of measures) for (const c of m.diagnostics.rawChains[nm]) chains[nm].push(c);
        }
        const dg: any = await sendTo(ctx, workers[0], { type: 'poolDiagnostics', chains });
        globalPerParam = dg.perParam;
      }
      return finish(workers, poolMeasures(measures, globalPerParam));
    } finally {
      cleanup(workers);
    }
  }

  // ---- slice: distribute independent full-length chains across the pool -----
  // Slice has no adaptation, so each chain is independent from step 1 — split the
  // nChains chains across workers for multicore parallelism (each worker runs its
  // subset, and its kernel batches that subset's per-round logπ scoring across
  // chains), then recompute split-R̂ / bulk-ESS ONCE over all chains globally (a
  // worker holding a subset can't pool them itself). No freeze phase.
  if (opts.backend === 'slice') {
    const nChains = Math.max(1, (opts.walkers ?? opts.chains ?? 4) | 0);
    const P = Math.max(1, Math.min(cap, nChains));
    const workers = reuse(P)?.workers ?? await spawnOrdinary(P);
    const counts = Array.from({ length: P }, (_, i) => Math.floor(nChains / P) + (i < nChains % P ? 1 : 0));
    const sfracs = new Array(P).fill(0);
    const report = (i: number, m: any) => {
      if (!ctx.onSamplingProgress) return;
      sfracs[i] = m.frac || 0; let s = 0; for (const f of sfracs) s += f;
      ctx.onSamplingProgress(s / P, m.phase || 'sample');
    };
    try {
      const replies = await Promise.all(counts.map((cnt, i) =>
        cnt === 0 ? Promise.resolve(null)
          : sendTo(ctx, workers[i], {
            type: 'mcmcRun', source, name, processOpts, likelihood,
            inferenceOpts: Object.assign({}, opts, { seed: baseSeed + i * 7919, chains: cnt, walkers: cnt }),
            sampleCount: Math.ceil(sampleCount / P), seed: baseSeed + i * 7919,
          }, (m: any) => report(i, m))));
      const measures = replies.filter(Boolean).map((r: any) => r.measure);
      let globalPerParam: any = null;
      if (measures.length > 1 && measures.every((m: any) => m && m.diagnostics && m.diagnostics.rawChains)) {
        const names = Object.keys(measures[0].diagnostics.rawChains);
        const chains: any = {};
        for (const nm of names) { chains[nm] = []; for (const m of measures) for (const c of m.diagnostics.rawChains[nm]) chains[nm].push(c); }
        const dg: any = await sendTo(ctx, workers[0], { type: 'poolDiagnostics', chains });
        globalPerParam = dg.perParam;
      }
      return finish(workers, poolMeasures(measures, globalPerParam));
    } finally {
      cleanup(workers);
    }
  }

  // ---- emcee / demcz / amis / smc (pooled) + elliptical-slice / other (single) ---
  const shares: any[] = [];
  if (opts.backend === 'emcee' || opts.backend === 'demcz' || opts.backend === 'amis' || opts.backend === 'smc') {
    // Each worker repeats the full sampling budget. Only replicate on request.
    const P = opts.parallel == null ? 1 : cap;
    for (let i = 0; i < P; i++) {
      shares.push({ inferenceOpts: Object.assign({}, opts, { seed: baseSeed + i * 7919 }),
        sampleCount: Math.ceil(sampleCount / P) });
    }
  } else {
    // elliptical-slice (and any other chain backend): all chains in ONE worker —
    // it has no adapted proposal to freeze, so there is nothing to parallelise
    // without splitting chains (which degenerates split-R̂ / bulk-ESS).
    shares.push({ inferenceOpts: Object.assign({}, opts, { seed: baseSeed }), sampleCount });
  }

  const workers = reuse(shares.length)?.workers ?? await spawnOrdinary(shares.length);
  const fracs = new Array(shares.length).fill(0);
  let lastPhase = 'warmup';
  const report = (i: number, m: any) => {
    fracs[i] = m.frac || 0; lastPhase = m.phase || lastPhase;
    if (ctx.onSamplingProgress) {
      let s = 0; for (const f of fracs) s += f;
      ctx.onSamplingProgress(s / fracs.length, lastPhase);
    }
  };
  try {
    const replies = await Promise.all(shares.map((s, i) =>
      sendTo(ctx, workers[i], {
        type: 'mcmcRun', source, name, processOpts, likelihood,
        inferenceOpts: s.inferenceOpts, sampleCount: s.sampleCount, seed: s.inferenceOpts.seed,
      }, (m: any) => report(i, m))));
    return finish(workers, poolMeasures(replies.map((r: any) => r.measure)));
  } finally {
    cleanup(workers);
  }
}
