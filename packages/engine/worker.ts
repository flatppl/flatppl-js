'use strict';

// FlatPPL sampler-worker message handler.
//
// The worker is a *stateless math kernel*: given a distribution IR or
// arithmetic IR plus arrays of upstream samples (one entry per Monte
// Carlo draw), it produces an output sample array. It owns no model
// state — the main thread holds the binding graph, the sample cache,
// and the RNG seeding policy. This separation is deliberate:
//
//   * The cache lives where the model lives. Main-thread cache is
//     resilient to worker restarts, can be shared across workers (if
//     we ever parallelise), and is naturally invalidated by source
//     edits.
//   * The worker becomes a small, testable surface — three primitive
//     ops cover everything the Plot panel needs.
//   * Future ports (Rust, Wasm) implement the same primitive set
//     without inheriting JS-specific session state.
//
// Why is this module factored as createWorkerHandler() rather than a
// top-level message listener?
//   * Tests can drive `handle(msg)` synchronously without a Worker
//     constructor or postMessage round-trip.
//   * The same handler can run in-process on the main thread as a
//     fallback if the worker bundle hasn't loaded yet.
//   * worker-entry.js is the thin shim that wires either a Web Worker
//     or Node worker_threads transport to the handler.
//
// Message protocol — request 'type' → reply 'type':
//
//   sample   { ir, env?, count }
//        → samples { samples: Float64Array }
//        Single-distribution sampling with a flat env. Used by tests
//        and the legacy direct-density path.
//
//   density  { ir, env?, opts? }
//        → density { xs, ys, support, reference }
//        Analytical PDF/PMF via stdlib.
//
//   evaluate { ir, env? }
//        → value { value }
//        Single-shot scalar eval — used by tests.
//
//   sampleN { distIR, count, refArrays?, seed? }
//        → samples { samples: Float64Array | any[] }
//        N-sample draw with per-i env: each row of refArrays supplies
//        the ref values for one Monte Carlo draw. The orchestrator's
//        sample-step IRs feed into here. `seed` (if provided) re-keys
//        Philox before drawing so per-binding seeding is deterministic.
//        Non-real Dirac atoms stay whole in an array until materialisation.
//
//        `seed` accepts either a uint32 (legacy hosts) or a uint32-pair
//        `[k0, k1]` PhiloxKey (post commit 2). The handler routes both
//        through `_stateFromSeed`; uint32 inputs are mixed via
//        `rng.keyFromSeed` to avoid the unmixed-lane key shape that
//        single-arg `stateFromKey(seed)` would otherwise produce.
//
//   evaluateN { ir, count, refArrays }
//        → samples { samples: Float64Array }
//        Element-wise deterministic compute. Used for binding RHSs
//        like 's = mu + 1' where mu's samples are passed as refArrays.mu.
//
//   logDensityN { ir, count, refArrays?, observed?, tally?, seed? }
//        → samples { samples: Float64Array, logWeights: null }
//        Per-i density evaluation via density.ts (logDensityConsumeN —
//        the single consume/rest density implementation; the old
//        tally/score sample-walker protocol was retired into density.ts
//        long ago). `tally` selects the mode ('all' for full joint
//        log-density of a sampled trace, 'clamped' for likelihood /
//        bayesupdate scoring). The reply's
//        `samples` array carries one log-density per outer atom — we
//        reuse the 'samples' reply shape so the main-thread cache and
//        zero-copy transfer logic don't need a new path.
//
//        `observed` (optional) is a JSON-encoded value-shape mirroring
//        the measure IR: a number for a leaf, a plain object keyed by
//        field name for joint/record, an array for iid. `null` /
//        `undefined` at any site means "not observed at this site"
//        (sample fresh; needed only when tally='all'). For uniform
//        observation across atoms (e.g. bayesupdate with a single obs
//        record), `observed` is shared across all i. For per-i
//        observed values, callers should pass them via refArrays and
//        reference them inside the IR.
//
//        Used by the orchestrator's bayesupdate / likelihoodof paths
//        to construct importance log-weights for posterior samples,
//        and by future diagnostics that want per-trace joint logp.
//
//   init { seed?, env? }                  → ready    (resets state — kept for compat)
//   setSeed { seed }                      → ok       (resets RNG only)
//   setEnv  { env, merge? }               → ok       (legacy session env)
//   dispose {}                            → (no reply)
//
// Every request may carry an `id`; the reply echoes it. Errors come
// back as `{ type: 'error', id, message, stack? }`.

const rngLib = require('./rng.ts');
const samplerLib = require('./sampler.ts');
const densityLib = require('./density.ts');
const irShared = require('./ir-shared.ts');
const valueLib = require('./value.ts');
const { errorReply, errorFromReply } = require('./worker-errors.ts');
const { isEngineLimitation } = require('./limitations.ts');

// A profile point that throws is a gap: the body is undefined there (spec
// `checked`). A sweep with no defined point has no curve, so it reports the
// first cause. An engine limitation is never a gap.
class ProfileGaps {
  count = 0;
  first: any = null;
  gap(err: any): number {
    if (isEngineLimitation(err)) throw err;
    this.count++;
    if (!this.first) this.first = err;
    return NaN;
  }
  check(sweepName: string, points: number): void {
    if (points > 0 && this.count === points) {
      throw new Error(`profile over '${sweepName}' failed at every point: `
        + (this.first?.message ?? String(this.first)));
    }
  }
}

// Resolve a `truncate(M, S)` set IR to a structural descriptor for
// density.walkTruncate (`opts.parseSet`). The dumb worker has no `bindings`
// (so it can't call orchestrator/parseSetIR with the binding map the main
// thread uses), but the set forms that reach density are simple: a named set
// (`posreals`, `unitinterval`, …) or `interval(lo, hi)`. ir-shared.parseSetIR
// handles named sets + literal-bound intervals with no bindings; for an
// interval whose bounds are env-resolved refs (a fixed const folded to a
// session-env value), fall back to evaluating the bounds against the worker
// env. Returns null for set forms we can't reduce → walkTruncate's `inSet`
// treats null as no constraint (matching the pre-existing non-throwing intent
// for unrecognised sets, just without the hard crash).
function makeParseSet(env: any) {
  return (setIR: any) => {
    if (setIR && setIR.kind === 'call' && setIR.op === 'let') setIR = require('./let-view.ts').letView(setIR).top();
    const d = irShared.parseSetIR(setIR, null);
    if (d) return d;
    if (setIR && setIR.kind === 'call' && setIR.op === 'interval'
        && Array.isArray(setIR.args) && setIR.args.length === 2) {
      try {
        const lo = +samplerLib.evaluateExpr(setIR.args[0], env);
        const hi = +samplerLib.evaluateExpr(setIR.args[1], env);
        if (Number.isFinite(lo) || Number.isFinite(hi)) return { kind: 'interval', lo, hi };
      } catch (_) { /* fall through to null */ }
    }
    return null;
  };
}

// Scalar real columns can use the legacy Float64Array representation.
// Vector/matrix and complex columns retain their Value metadata so each
// parameter environment receives a whole atom, including indexed refs.
function _unwrapRefArrays(refArrays: any) {
  if (!refArrays) return refArrays;
  let needsCopy = false;
  for (const k in refArrays) {
    const v = refArrays[k];
    if (v && Array.isArray(v.shape)
        && v.data && v.data.BYTES_PER_ELEMENT !== undefined) {
      needsCopy = true;
      break;
    }
  }
  if (!needsCopy) return refArrays;
  const out: any = {};
  for (const k in refArrays) {
    const v = refArrays[k];
    // Complex shape=[N] refs must stay whole: unwrapping to v.data
    // would silently drop the imaginary buffer. The complex-aware
    // per-atom accessor (sampler._cxArgAccessor) consumes the Value
    // object directly, so leave it intact.
    const isComplex = v && v.dtype === 'complex'
      && v.im && v.im.BYTES_PER_ELEMENT !== undefined;
    out[k] = (!isComplex && v && Array.isArray(v.shape)
              && v.data && v.data.BYTES_PER_ELEMENT !== undefined
              && v.shape.length === 1)
      ? v.data
      : v;
  }
  return out;
}

function _refAtomAccessor(column: any): (i: number) => any {
  if (!valueLib.isValue(column)) return (i: number) => column[i];
  // Resolve views once per column, not once per atom. Dense columns are
  // borrowed; row slices retain the trailing shape and complex buffers.
  const dense = valueLib._logicalDense(column);
  return (i: number) => valueLib._sliceRow(dense, i);
}

// A Philox key as exchanged across the worker boundary: a uint32 pair.
// Pre-commit-2 callers passed a single uint32 (the per-binding nameSeed
// hash); migrated callers pass `[k0, k1]`. `_stateFromSeed` accepts
// either shape so the protocol is forward-compatible if a host pre-
// dates the migration.
type SeedLike = number | [number, number] | undefined | null;

function _stateFromSeed(seed: SeedLike): any {
  if (seed == null) return rngLib.stateFromKey(0, 0);
  if (typeof seed === 'number') {
    // Legacy single-uint32 seed. Mix it into a two-lane key via
    // rng.keyFromSeed so the seed isn't fed into Philox with lane 1
    // left at 0 (the unmixed-key shape that motivated commit 2).
    const k = rngLib.keyFromSeed(seed | 0);
    return rngLib.stateFromKey(k[0], k[1]);
  }
  // PhiloxKey: [k0, k1] uint32 pair.
  return rngLib.stateFromKey(seed[0], seed[1]);
}

// Maglev OSR miscompile, nodejs/node#66457, fixed in V8 15.2.
function truncatedReply(id: any, samples: Float64Array, logMasses: any, logShift: number, n_eff: number) {
  const reply: any = { type: 'samples', id, samples, logWeights: null };
  if (logMasses !== undefined) reply.logMasses = logMasses;
  reply.logShift = logShift;
  reply.n_eff = n_eff;
  return reply;
}

function createWorkerHandler(opts: { seed?: SeedLike; env?: Record<string, unknown> } = {}) {
  // Session RNG state: used by the legacy `sample` / chain primitives
  // when no explicit seed is passed. The new sampleN path takes a per-
  // call seed and doesn't touch this.
  let philox: any = _stateFromSeed(opts.seed);
  let env: Record<string, unknown> | null = { ...(opts.env ?? {}) };
  let retainedBuffers = new WeakSet<ArrayBufferLike>();
  // One batched evaluateN result as a `samples` reply: scalar atoms, a
  // vector-atom buffer with its dims and levels, and complex planes.
  function packN(result: any, count: number): any {
    let out, dims, imag, levels;
    if (result && result.BYTES_PER_ELEMENT !== undefined
        && result.length === count) {
      out = result;  // Float64Array(count) — happy path
    } else if (typeof result === 'number' || typeof result === 'boolean') {
      // Atom-independent scalar — broadcast to the batch.
      out = new Float64Array(count);
      out.fill(+result);
    } else if (result && Array.isArray(result.shape) && result.data
               && result.data.BYTES_PER_ELEMENT !== undefined) {
      // Complex Value: carry the imaginary buffer alongside the
      // real samples so the main thread can build a complex
      // Measure (planar re/im preserved across postMessage —
      // structured clone copies both Float64Arrays).
      if (result.dtype === 'complex'
          && result.im && result.im.BYTES_PER_ELEMENT !== undefined) {
        imag = result.im;
      }
      // Value result (shape-tagged). Atom-batched
      // scalar (shape=[N]) returns the data buffer; vector-atom
      // (shape=[N, k]) returns the flat data + dims so the
      // materialiser can mark the resulting Measure as
      // vector-atom (matEvaluate threads dims into arrayMeasure).
      if (result.shape.length === 0) {
        // A fixed scalar law can retain its atom-independent Value
        // through arithmetic. Expand that scalar just like a number.
        out = new Float64Array(count).fill(result.data[0]);
        if (imag) {
          const parts = require('./value.ts').readComplex(result);
          imag = new Float64Array(count).fill(parts.im[0]);
        }
      } else if (result.shape.length === 1 && result.shape[0] === count) {
        out = result.data;
      } else if (result.shape.length >= 2 && result.shape[0] === count) {
        out = result.data;
        dims = result.shape.slice(1);
        // A nested cell (§03 an array of arrays) keeps its levels.
        levels = valueLib.levelAxesOf(result);
      } else {
        throw new Error('evaluateN: Value result has unexpected shape ['
          + result.shape.join(',') + '] for count=' + count);
      }
    } else if (Array.isArray(result) && result.length === count
        && result.every((v: any) => v && typeof v === 'object' && !ArrayBuffer.isView(v))) {
      // §03 structured values retain whole atoms when numeric packing cannot
      // express their shape, including tables and oriented vector cells.
      return { type: 'samples', samples: result, logWeights: null };
    } else {
      throw new Error('evaluateN: expression produced non-scalar per-atom '
        + 'result (got ' + (typeof result) + '); only scalar exprs are '
        + 'supported on this path');
    }
    // transferablesOf moves the result buffer out of this worker. A
    // borrowed env result must own a copy before that move, or the next
    // request observes detached fixed data. Fresh results stay zero-copy.
    if (retainedBuffers.has(out.buffer)) out = out.slice();
    const reply: any = { type: 'samples', samples: out, logWeights: null };
    if (dims) reply.dims = dims;
    if (levels && levels.length > 0) reply.levels = levels;
    if (imag) reply.imag = imag;
    return reply;
  }
  // Values, records and tables may alias storage (including subarray views).
  // Index buffers when inputs enter the session; replying needs only an O(1)
  // ownership check. Never walk numeric elements or rescan the merged env.
  function retainBuffers(value: any, seen = new WeakSet<object>()) {
    if (!value || typeof value !== 'object' || seen.has(value)) return;
    seen.add(value);
    if (ArrayBuffer.isView(value)) {
      retainedBuffers.add(value.buffer);
    } else if (value instanceof ArrayBuffer) {
      retainedBuffers.add(value);
    } else {
      for (const child of Object.values(value)) retainBuffers(child, seen);
    }
  }
  retainBuffers(env);
  // Optional progress channel: worker-entry wires this to postMessage so a
  // long mcmcRun can stream {type:'mcmcProgress', id, frac, phase} to the host
  // mid-computation (Web Workers deliver these while the handler is still busy).
  let progressSink: ((m: any) => void) | null = null;
  // Built-model cache keyed by (source, processOpts). A freeze-then-parallel run
  // hits this worker twice (warmup phase, then sampling phase) with the same
  // model; caching the parse + derivation build keeps the second phase from
  // paying the (often dominant) build cost again. Per handler, so each pool
  // worker keeps its own cache.
  const modelCache = new Map<string, any>();
  // Only the compiled query survives a repeat run. The seed, chain states and
  // adaptation belong to the incoming request.
  let gradient: { prepared: any; compiled?: any; response?: any } | undefined;

  async function loadWasm(url: string) {
    const wasm = await import(url);
    await wasm.default();
    return wasm;
  }

  function chainDiagnostics(raw: Record<string, Float64Array[]>) {
    const diagnostics = require('./diagnostics.ts');
    const perParam: Record<string, any> = {};
    for (const nm of Object.keys(raw || {})) {
      const chains = raw[nm];
      perParam[nm] = { rHat: diagnostics.splitRHat(chains), essBulk: diagnostics.essBulk(chains) };
    }
    return perParam;
  }

  /** Each port carries one peer's results for this run only. */
  function receiveChains(port: MessagePort) {
    return new Promise<any[]>((resolve, reject) => {
      port.onmessage = event => { port.close(); resolve(event.data); };
      port.onmessageerror = () => { port.close(); reject(new Error('Could not read sampler chains')); };
    });
  }

  /** Only request another chain after the previous chain is complete. */
  async function* claimChains(ids: number[], queue?: MessagePort) {
    yield* ids;
    if (!queue) return;
    for (;;) {
      const id = await new Promise<number | null>(resolve => {
        queue.onmessage = event => resolve(event.data);
        queue.postMessage(null);
      });
      if (id === null) { queue.close(); return; }
      yield id;
    }
  }

  /** Keep chain seeds, starts and diagnostics in logical order even when
   * one worker runs several chains. Send the full columns only to the lead. */
  async function runIndependent(msg: any, sample: (seed: number, opts: any, id: number) => Promise<any>) {
    const runs = [], columns = [];
    for await (const chainId of claimChains(msg.ids, msg.queue)) {
      const seed = msg.seed + chainId * 7919;
      const opts = { ...msg.inferenceOpts, seed };
      if (opts.initPositions) opts.initPositions = [opts.initPositions[chainId]];
      const measure = await sample(seed, opts, chainId);
      const raw = measure.diagnostics?.rawChains;
      if (raw) delete measure.diagnostics.rawChains;
      columns.push({ chainId, raw });
      runs.push({ chainId, measure });
    }
    const reply = { type: 'mcmcResult', id: msg.id, runs };
    if (msg.chainOutput) {
      msg.chainOutput.postMessage(columns);
      msg.chainOutput.close();
      return reply;
    }
    const all = columns.concat(...await Promise.all(msg.chainInputs.map(receiveChains)));
    all.sort((a, b) => a.chainId - b.chainId);
    if (!all.every(entry => entry.raw)) return reply;
    const chains = Object.fromEntries(Object.keys(all[0].raw).map(key => [key, all.flatMap(entry => entry.raw[key])]));
    return { ...reply, perParam: chainDiagnostics(chains) };
  }

  // Evaluate scores in fit order. Replay a failed score on the fitting
  // worker so its usual rejection handling and diagnostics apply.
  function scoreBatch(target: any, trials: Float64Array[]) {
    return trials.map(trial => {
      try { return target.valueGrad(trial); }
      catch { return null; }
    });
  }

  /** Helpers evaluate independent products at a fixed point. The optimizer,
   * adaptation, accumulation order and RNG stay on the first worker. */
  function serveBatches(port: MessagePort, evaluate: (request: any) => any) {
    return new Promise<void>((resolve, reject) => {
      port.onmessage = ({ data }) => {
        if (data === null) { port.close(); resolve(); return; }
        try { port.postMessage(evaluate(data)); }
        catch (error) { reject(error); }
      };
      port.onmessageerror = () => reject(new Error('Could not read sampler batch'));
    });
  }

  function finishBatches(ports: MessagePort[]) {
    for (const port of ports) { port.postMessage(null); port.close(); }
  }

  /** One contiguous range per worker. Successive steps depend on the
   * previous step, so a port has at most one outstanding batch. */
  async function distribute<T>(ports: MessagePort[], n: number, request: (start: number, end: number) => any,
    local: (end: number) => T): Promise<T[]> {
    const count = Math.min(ports.length + 1, n);
    if (count < 2) return [local(n)];
    const offset = (i: number) => Math.floor(n * i / count);
    const pending = ports.slice(0, count - 1).map((port, i) => new Promise<T>((resolve, reject) => {
      port.onmessage = ({ data }) => resolve(data);
      port.onmessageerror = () => reject(new Error('Could not read sampler scores'));
      port.postMessage(request(offset(i + 1), offset(i + 2)));
    }));
    return [local(offset(1)), ...await Promise.all(pending)];
  }

  function fitBatches(ports: MessagePort[], target: any) {
    const { fisherProducts } = require('./fisher.ts');
    return {
      basisBatch: async (a: import('./gradient-types').Response, center: Float64Array) =>
        (await distribute(ports, Math.min(a.dimension, a.observations), (start, end) => ({ center, start, end }),
          end => fisherProducts(a, 0, end))).flat(),
      gradientBatch: async (trials: Float64Array[]) =>
        (await distribute(ports, trials.length, (start, end) => ({ trials: trials.slice(start, end) }),
          end => scoreBatch(target, trials.slice(0, end)))).flat(),
    };
  }

  /** The leader generates every proposal in order. Only the scores for
   * frozen proposals cross ports. Replay a failed range locally so the
   * kernel handles domain errors and counts rejections in the same order. */
  function populationBatches(msg: any) {
    const split = ['amis', 'smc'].includes(msg.inferenceOpts.backend);
    if (msg.chainOutput) return {
      serveScores: (mv: any) => serveBatches(msg.chainOutput, points => {
        try { return split ? mv.logPriorLikBatch(points) : mv.logPosteriorBatch(points); }
        catch { return null; }
      }),
    };
    return {
      async scoreBatch(points: Float64Array[], local: (points: Float64Array[]) => any) {
        const n = points.length, ports = msg.chainInputs;
        const parts = await distribute(ports, n, (start, end) => points.slice(start, end),
          end => local(points.slice(0, end)));
        const join = (key?: string) => {
          const values = new Float64Array(n);
          for (let i = 0; i < parts.length; i++) {
            const start = Math.floor(n * i / parts.length);
            parts[i] ??= local(points.slice(start, Math.floor(n * (i + 1) / parts.length)));
            values.set(key ? parts[i][key] : parts[i], start);
          }
          return values;
        };
        return split ? { prior: join('prior'), lik: join('lik') } : join();
      },
    };
  }

  let inspection: Promise<(request: any) => Promise<any>> | undefined;
  function handle(msg: any) {
    const id = msg.id;
    // Normalise refArrays at the worker boundary: shape=[N] Values
    // unwrap to bare Float64Arrays so handler hot loops stay simple.
    // This is the boundary between the engine's internal
    // Value contract and the worker's bytes-friendly index path.
    if (msg && msg.refArrays) msg = { ...msg, refArrays: _unwrapRefArrays(msg.refArrays) };
    try {
      switch (msg.type) {
        case 'init': {
          gradient = undefined;
          philox = _stateFromSeed(msg.seed);
          env = { ...(msg.env ?? {}) };
          retainedBuffers = new WeakSet();
          retainBuffers(env);
          return { type: 'ready', id };
        }
        case 'optimiseSource': {
          const { optimiseSource } = require('./index.ts');
          return optimiseSource(msg.request, () => loadWasm(msg.wasmApiUrl))
            .then((rewrite: any) => ({ type: 'optimiseSource', id, rewrite }), (e: any) => errorReply(e, id));
        }
        case 'inspect': {
          const { createInspector } = require('./inspection.ts');
          return Promise.resolve().then(async () => {
            if (msg.model) inspection = createInspector(msg.model, () => loadWasm(msg.wasmApiUrl));
            if (!inspection) throw new Error('Open a model to inspect.');
            return { type: 'inspect', id, result: await (await inspection)(msg.request) };
          }).catch(e => errorReply(e, id));
        }
        case 'prepareInferenceTarget': {
          const { prepareInferenceTarget } = require('./index.ts');
          return prepareInferenceTarget(msg.source, msg.name, msg.processOpts, () => loadWasm(msg.wasmApiUrl), msg.input)
            .then((target: any) => ({ type: 'prepareInferenceTarget', id, target }), (e: any) => errorReply(e, id));
        }
        case 'pointFit': {
          const { fitLayout, runFit } = require('./point-fit.ts');
          return msg.options ? { type: 'pointFit', id, result: runFit(msg.target, msg.options) }
            : { type: 'pointFit', id, layout: fitLayout(msg.target) };
        }
        case 'prepareFisher': {
          const { prepareFisher } = require('./gradient-inference.ts');
          return { type: 'prepareFisher', id, fisher: prepareFisher(msg.target, msg.start, msg.seed) };
        }
        case 'gradientChains': {
          const { compileInferenceTarget, compileFisher, sampleGradientChains, summarizeGradientChains } = require('./gradient-inference.ts');
          if (msg.target) gradient = { prepared: msg.target };
          if (!gradient) throw new Error('No gradient target in this worker.');
          gradient.compiled ??= compileInferenceTarget(gradient.prepared);
          if (msg.batchFit && msg.chainOutput) {
            gradient.response ??= compileFisher(gradient.prepared);
            const { fisherProducts } = require('./fisher.ts');
            const { response, compiled } = gradient;
            return serveBatches(msg.chainOutput, data => data.trials ? scoreBatch(compiled, data.trials)
              : fisherProducts(response(data.center), data.start, data.end)).then(
              () => ({ type: 'gradientChains', id }), error => errorReply(error, id));
          }
          const opts = msg.batchFit ? { ...msg.opts, ...fitBatches(msg.chainInputs, gradient.compiled) } : msg.opts;
          const ids = msg.queue ? claimChains(msg.ids, msg.queue) : msg.ids;
          return sampleGradientChains(gradient.prepared, ids, msg.seed, opts,
            (chainId: number, frac: number, phase: string) => progressSink?.({ type: 'mcmcProgress', id, chainId, frac, phase }),
            gradient.compiled)
            .then(async (chains: any[]) => {
              if (msg.chainOutput) {
                msg.chainOutput.postMessage(chains);
                msg.chainOutput.close();
                return { type: 'gradientChains', id };
              }
              if (!msg.chainInputs) return { type: 'gradientChains', id, chains };
              // Messages queue on the ports while this worker samples its own
              // chains. A single worker has no peers and summarizes locally.
              if (msg.batchFit) finishBatches(msg.chainInputs);
              const peers = msg.batchFit ? [] : await Promise.all(msg.chainInputs.map(receiveChains));
              const measure = summarizeGradientChains(msg.opts.backend, chains.concat(...peers));
              return { type: 'gradientChains', id, measure };
            }).catch((e: any) => errorReply(e, id));
        }
        case 'gradientResult': {
          const { summarizeGradientChains } = require('./gradient-inference.ts');
          return { type: 'gradientResult', id, measure: summarizeGradientChains(msg.method, msg.chains) };
        }
        case 'mcmcRun': {
          // Run a whole MCMC posterior IN the worker (off the UI thread). The
          // main thread sends the model SOURCE + inference options + the
          // chain/walker share + seed for THIS worker; we rebuild a
          // self-contained ctx and materialise the named posterior, whose
          // matBayesupdate MH/emcee branch runs runMcmc here. Returns a
          // PROMISE — the entry shim awaits it before postMessage. Each worker
          // runs only its assigned chains (parallel pool); the main thread
          // pools the per-chain stats + concatenates the draws.
          const idx = require('./index.ts');
          const orchestratorLib = require('./orchestrator.ts');
          const materialiserLib = require('./materialiser.ts');
          // Reuse the parse + derivation build across a freeze-then-parallel run's
          // two phases (same source hits this worker twice); rebuild only on a miss.
          const cacheKey = msg.source + ' ' + JSON.stringify(msg.processOpts || {});
          let cachedModel = modelCache.get(cacheKey);
          if (!cachedModel) {
            const proc0 = idx.processSource(msg.source, msg.processOpts || {});
            // Multi-file (spec §04 load_module): build from the LINKED graph so a
            // cross-module bayesupdate posterior is derivable (the primary graph
            // leaves `mod.member` refs unresolved). `processOpts.bundle` (shipped
            // by runMcmcPool) is what makes linkedBindings cross-module-complete;
            // single-file models have linkedBindings === bindings.
            const built0 = orchestratorLib.buildDerivations(proc0.linkedBindings || proc0.bindings,
              { moduleRegistry: proc0.linkedModuleRegistry });
            cachedModel = { proc: proc0, built: built0 };
            modelCache.set(cacheKey, cachedModel);
          }
          const proc = cachedModel.proc;
          const built = cachedModel.built;
          const sample = (seed: number, inferenceOpts: any, chainId?: number) => {
            const cache = new Map();
            const subCtx: any = {
              derivations: built.derivations,
              bindings: built.bindings,
              fixedValues: built.fixedValues || new Map(),
              sampleCount: msg.sampleCount,
              // rootSeed only — `_ensureRootKey` derives the two-lane PhiloxKey.
              // The uint32 this also passed as `rootKey` pre-empted that and keyed
              // every in-worker prior pool from [0, 0], for any seed.
              rootSeed: seed,
              moduleRegistry: built.moduleRegistry,
              inferenceOpts,
              likelihoodTarget: msg.likelihood,
              poolChainDiagnostics: !!msg.ids?.length,
              likelihoodDerivation: built.derivations[msg.name],
              // Streamed to the host as mcmcProgress; the samplers call it with
              // (frac in [0,1], phase). No-op when no sink is wired (tests).
              onProgress(frac: number, phase: string) {
                if (progressSink) progressSink({ type: 'mcmcProgress', id, chainId, frac, phase });
              },
              getMeasure(n: string) {
                if (cache.has(n)) return cache.get(n);
                const m = materialiserLib.materialiseMeasure(n, subCtx);
                cache.set(n, m);
                return m;
              },
              sendWorker(m: any) {
                return Promise.resolve(handle(m)).then((r: any) => {
                  if (r?.type === 'error') throw errorFromReply(r);
                  return r;
                });
              },
            };
            const ctx = msg.batchScores ? { ...subCtx, ...populationBatches(msg) } : subCtx;
            return Promise.resolve(materialiserLib.materialiseMeasure(msg.name, ctx, inferenceOpts));
          };
          if (msg.ids?.length) return runIndependent(msg, sample).catch(error => errorReply(error, id));
          return sample(msg.seed, msg.inferenceOpts).then(measure => {
            if (msg.batchScores && msg.chainInputs) finishBatches(msg.chainInputs);
            return { type: 'mcmcResult', id, measure };
          }, error => errorReply(error, id));
        }
        case 'poolDiagnostics': {
          // Combine the per-chain draws gathered from every sampling worker into
          // ONE split-R̂ / bulk-ESS per parameter. `msg.chains` maps each parameter
          // name to the full list of chains (a Float64Array per chain) across all
          // workers. The canonical engine diagnostics own the formulae, so the
          // pooled numbers match a single-worker run over the same chains.
          const perParam = chainDiagnostics(msg.chains);
          return { type: 'poolDiagnostics', id, perParam };
        }
        case 'setEnv': {
          env = msg.merge === false ? { ...(msg.env ?? {}) } : { ...env, ...(msg.env ?? {}) };
          if (msg.merge === false) retainedBuffers = new WeakSet();
          retainBuffers(msg.env);
          return { type: 'ok', id };
        }
        case 'setSeed': {
          philox = _stateFromSeed(msg.seed);
          return { type: 'ok', id };
        }
        case 'sample': {
          const callEnv = msg.env ? { ...msg.env, ...env } : env;
          const count = msg.count | 0;
          if (count <= 0) throw new Error(`sample.count must be positive integer (got ${msg.count})`);
          const out = new Float64Array(count);
          for (let i = 0; i < count; i++) {
            const [v, next] = samplerLib.rand(philox, msg.ir, callEnv);
            philox = next;
            out[i] = v;
          }
          return { type: 'samples', id, samples: out };
        }
        case 'density': {
          const callEnv = msg.env ? { ...msg.env, ...env } : env;
          const d = samplerLib.density(msg.ir, callEnv, msg.opts ?? {});
          return { type: 'density', id, ...d };
        }
        case 'evaluate': {
          const callEnv = msg.env ? { ...msg.env, ...env } : env;
          const value = samplerLib.evaluateExpr(msg.ir, callEnv);
          return { type: 'value', id, value };
        }
        case 'sampleN': {
          // Per-binding sampling primitive. distIR may have refs in
          // its kwargs; refArrays maps each ref-name to a pre-computed
          // sample column with leading axis `count`. For draw i,
          // env[k] is the entire ith atom, scalar or array-valued.
          //
          // `seed` re-keys Philox locally for this call, so the same
          // (distIR, refArrays, seed) always produce the same output.
          // Per-binding seeding is the main thread's job — this just
          // honours whatever seed it sends.
          //
          // `repeat: k` (optional, default 1) draws k iid samples per
          // outer atom — the iid(M, k) sampling primitive. Output is
          // length `count * repeat`, atom-major (atom i's slot is
          // [i*repeat, (i+1)*repeat)). When repeat===1 the layout
          // collapses to today's flat samples array.
          //
          // PERF: there are two paths.
          //   * static-params (refArrays empty) — kwargs resolve to
          //     literals so the stdlib factory is constant. Build it
          //     once via samplerLib.makeSampler() and call its
          //     `draw()` count*repeat times. This avoids ~N factory
          //     allocations and brings 1M Normal draws from ~10s down
          //     to ~tens of ms; the factory build is by far the
          //     dominant cost.
          //   * per-i-params (refArrays non-empty) — at least one
          //     kwarg references an upstream sample, so params change
          //     per outer atom. randNFn dists fold onto the single
          //     batched leaf math (makeBulkSampler perI mode: one
          //     philoxN* draw + per-element transform over per-atom
          //     param columns). Everything else falls back to ONE
          //     parametric sampler (factory closure, prng bound /
          //     params unbound) called .drawWith(env) per atom — the
          //     stdlib `factory(opts)` form accepts params per call so
          //     the expensive factory setup runs once instead of N
          //     times. For repeat>1, atom i's k inner draws share
          //     atom i's env. See the branch below for the dispatch.
          const count  = msg.count  | 0;
          const repeat = (msg.repeat | 0) || 1;
          if (count  <= 0) throw new Error(`sampleN.count must be positive integer (got ${msg.count})`);
          if (repeat <= 0) throw new Error(`sampleN.repeat must be positive integer (got ${msg.repeat})`);
          const refArrays = msg.refArrays || {};
          const refKeys = Object.keys(refArrays);
          let state = msg.seed != null ? _stateFromSeed(msg.seed) : philox;
          const total = count * repeat;
          // §08 vector events keep their final axis within each draw.
          if (require('./ir-shared.ts').VECTOR_SAMPLE_N.has(msg.ir.op)) {
            const drawEnv = { ...env };
            const accessors = refKeys.map(k => _refAtomAccessor(refArrays[k]));
            let width = 0, samples!: Float64Array;
            for (let i = 0; i < total; i++) {
              for (let k = 0; k < refKeys.length; k++) drawEnv[refKeys[k]] = accessors[k](Math.floor(i / repeat));
              const draw = samplerLib.walk(state, msg.ir, drawEnv);
              state = draw.state;
              if (!i) {
                width = draw.value.data.length;
                samples = new Float64Array(width * total);
              }
              if (draw.value.data.length !== width) throw Error(msg.ir.op + ': event length changed');
              samples.set(draw.value.data, i * width);
            }
            if (msg.seed == null) philox = state;
            return { type: 'samples', id, samples, dims: [width], logWeights: null };
          }
          // A Dirac's atom need not be a real scalar. The parametric path
          // preserves whole values; the static sampler selects its own buffer.
          let out: any = msg.ir.op === 'Dirac' && refKeys.length
            ? new Array(total) : new Float64Array(total);

          if (refKeys.length === 0) {
            // Static-params fast path. Commit 3 (RNG split, Option C)
            // routes this through `makeBulkSampler`:
            //
            //   * If the dist has an explicit `randNFn` (Normal /
            //     LogNormal via Box-Muller; Uniform / Exponential via
            //     vectorised transforms over philoxNUniform), one
            //     batched call fills `out` directly — no per-atom JS
            //     dispatch, single cipher amortization.
            //
            //   * Otherwise the scalar randFn loop runs as before but
            //     is fed by a bulk-uniform PRNG adapter (N*4 uniforms
            //     pre-filled in one cipher batch). Variable-rejection
            //     dists (Gamma, Beta, …) work transparently: the
            //     adapter refills on demand and returns the residual
            //     state via getState().
            //
            // Pass session env so measures whose params reference
            // fixed-phase bindings (e.g. `Normal(mean(random_data),
            // 1)`) resolve at param-resolution time rather than failing
            // as unbound.
            const r = samplerLib.makeBulkSampler(state, msg.ir, env, total, out);
            out = r.samples;
            state = r.state;
          } else {
            // Per-i-params path: at least one kwarg references an upstream
            // sample, so params change per outer atom.
            //
            // randNFn dists fold onto the single batched leaf math:
            // makeBulkSampler's perI mode resolves each param into a
            // per-atom column (resolveParamsN over the SAME refArrays) and
            // runs ONE philoxN* draw + the per-element transform, writing
            // `out` in place — no per-draw stdlib factory dispatch, the SAME
            // leaf realisation as the static path (engine-concepts §11, Q2
            // fold). Uniform/Exponential stay bit-exact to the old per-draw
            // scalar loop (same uniform stream + transform, atom-major
            // order); Normal/LogNormal shift ziggurat→Box-Muller
            // (distribution preserved), matching the static path and the
            // stage-4 value-position fold.
            //
            // Everything else uses the per-draw makeParametricSampler loop:
            // no randNFn (Dirac/Gamma/Beta/Weibull/…), or a
            // Uniform whose support isn't interval(lo, hi). One factory
            // closure (prng bound, params unbound), .drawWith(per-atom env).
            // One endpoint, not one algorithm: ziggurat/rejection survive
            // here. drawEnv merges session env with the per-atom refArrays
            // slice — refArrays wins, same precedence as resolveParamsN.
            let handled = false;
            if (samplerLib.hasRandNFn(msg.ir)) {
              const r = samplerLib.makeBulkSampler(
                state, msg.ir, env, total, out, { refArrays, count, repeat });
              if (!r.unhandled) {
                out = r.samples;
                state = r.state;
                handled = true;
              }
            }
            if (!handled) {
              const s = samplerLib.makeParametricSampler(state, msg.ir);
              const drawEnv = { ...env };
              const accessors = refKeys.map(k => _refAtomAccessor(refArrays[k]));
              if (repeat === 1) {
                for (let i = 0; i < count; i++) {
                  for (let k = 0; k < refKeys.length; k++) drawEnv[refKeys[k]] = accessors[k](i);
                  out[i] = s.drawWith(drawEnv);
                }
              } else {
                for (let i = 0; i < count; i++) {
                  for (let k = 0; k < refKeys.length; k++) drawEnv[refKeys[k]] = accessors[k](i);
                  const base = i * repeat;
                  for (let j = 0; j < repeat; j++) out[base + j] = s.drawWith(drawEnv);
                }
              }
              state = s.getState();
            }
          }

          // Only update session RNG if no explicit seed was given. Per-
          // binding seeded calls leave the session state alone so the
          // calls are independent of arrival order.
          if (msg.seed == null) philox = state;
          // EmpiricalMeasure shape: samples + logWeights. Variates and
          // independent draws come back unweighted (null = uniform 1/N);
          // weighted operations attach explicit per-atom weights later.
          return { type: 'samples', id, samples: out, logWeights: null };
        }
        case 'evaluateN': {
          // Element-wise deterministic compute. Thin wrapper around
          // sampler.evaluateExprN — the single batched-evaluation
          // primitive. Scalar-arith ops dispatch through ARITH_OPS_N
          // (one Float64Array result for the whole batch); non-scalar
          // ops fall back to per-atom dispatch internally.
          //
          // Env precedence at refs: refArrays (per-atom) > baseEnv
          // (session). Same layering as the old hand-coded loop —
          // expressions like `mean(random_data)` resolve `random_data`
          // through baseEnv when refArrays doesn't carry it.
          const count = msg.count | 0;
          if (count <= 0) throw new Error(`evaluateN.count must be positive integer (got ${msg.count})`);
          const refArrays = msg.refArrays || null;
          // A record-valued body (with its leading `let`s evaluated once)
          // replies one packed result per field.
          const fields = samplerLib.evaluateFieldsN(msg.ir, refArrays, count, env);
          if (fields) {
            const packed: Record<string, any> = {};
            for (const name of Object.keys(fields)) packed[name] = packN(fields[name], count);
            return { type: 'samples', id, fields: packed, logWeights: null };
          }
          return { ...packN(samplerLib.evaluateExprN(msg.ir, refArrays, count, env), count), id };
        }
        case 'logDensityN': {
          // Batched density evaluation — thin shell around
          // density.logDensityBatch (the single density implementation
          // for the whole engine; see density.js for the consume/rest
          // primitive and batch loop). The worker hosts this so the
          // main-thread cache and postMessage protocol stay stable
          // even though density is pure: future parallelisation, or
          // running density across multiple workers, only changes
          // this handler.
          //
          // `observed` is shared across atoms (typical bayesupdate /
          // likelihoodof case: one obs, N prior atoms). Per-atom
          // variation comes from `refArrays` — the prior's per-atom
          // value-position refs.
          //
          // Reply uses the 'samples' shape so the main-thread cache
          // and zero-copy transfer logic don't need a new path; the
          // numbers are log-densities, not draws.
          const count = msg.count | 0;
          if (count <= 0) throw new Error(`logDensityN.count must be positive integer (got ${msg.count})`);
          // Monte-Carlo marginalising-pushforward density (density.walkMc-
          // Marginal, spec §06 case-3 opt-in) draws latents IN-WORKER. Thread
          // a dedicated RNG state (re-keyed from msg.mcSeed when supplied so a
          // profile sweep can reuse common random numbers for a smooth curve;
          // else the session philox) plus the marginalisation count. Pure
          // closed-form density paths ignore both.
          const mcRng = msg.mcSeed != null ? _stateFromSeed(msg.mcSeed) : philox;
          const logps = densityLib.logDensityN(
            msg.ir,
            msg.observed,
            msg.refArrays || null,
            count,
            { baseEnv: env, pointsBatched: !!msg.pointsBatched,
              parseSet: makeParseSet(env),
              mcRng, mcMarginalizationCount: (msg.mcMarginalizationCount | 0) || 100 });
          return { type: 'samples', id, samples: logps, logWeights: null };
        }
        case 'truncateSampleN': {
          // Truncated sampling (spec §06). Registered CDFs use stable interval
          // masses and conditional quantiles. Raw parameter slices retain
          // their own logMasses; normalized slices omit that factor.
          // Other parametric laws use one proposal plus an indicator for
          // raw truncation, or bounded rejection for normalized truncation.
          // Fixed laws retain the stdlib CDF/rejection fallback and logShift.
          //
          // setDescr is the structural set descriptor from orchestrator's
          // parseSetIR (`{ kind: 'interval', lo, hi }` etc.). Anything
          // we can't map to numeric (lo, hi) bounds becomes a worker
          // error — the materialiser handles fallback decisions.
          const count   = msg.count   | 0;
          // `repeat: k` (optional, default 1) draws k iid truncated samples per
          // outer atom, atom-major (atom a's slot is [a*repeat, (a+1)*repeat)),
          // mirroring sampleN. Per-atom refArray params are indexed by the ATOM
          // (a), shared across the atom's k replicates — so `iid(truncate(M), k)`
          // with per-atom params feeds every replicate atom a's params instead
          // of over-indexing a length-`count` column past its end (which read
          // undefined → NaN). Output length is count*repeat.
          const repeat  = (msg.repeat | 0) || 1;
          const seed    = msg.seed;
          const setDescr = msg.setDescr || null;
          const mode    = msg.mode    || 'rejection';
          if (count <= 0) throw new Error(`truncateSampleN.count must be positive integer (got ${msg.count})`);
          if (repeat <= 0) throw new Error(`truncateSampleN.repeat must be positive integer (got ${msg.repeat})`);
          if (!setDescr && !msg.setIR) throw new Error('truncateSampleN requires a set');
          const boundsAt = (drawEnv: any) => {
            const bounds = setBoundsFor(setDescr || makeParseSet(drawEnv)(msg.setIR));
            if (!(bounds.hi >= bounds.lo)) {
              throw new Error('truncate: degenerate set bounds [' + bounds.lo + ', ' + bounds.hi + ']');
            }
            return bounds;
          };
          let state = seed != null ? _stateFromSeed(seed) : philox;
          const total = count * repeat;
          const out = new Float64Array(total);
          const refArrays = msg.refArrays || {};
          const refKeys = Object.keys(refArrays);
          const accessors = refKeys.map(k => _refAtomAccessor(refArrays[k]));
          const forwardCdf = require('./forward-cdf.ts');

          // §06 truncate retains each parameter slice's mass. Conditioning
          // every slice by rejection and pooling attempts loses those masses.
          if (forwardCdf.hasCdf(msg.ir.op)) {
            const entry = samplerLib.lookupDistribution(msg.ir);
            const drawEnv = { ...env, ...(msg.env || {}) };
            const logMasses = refKeys.length > 0 && !msg.normalized
              ? new Float64Array(count) : null;
            let params: any, logMass = -Infinity, lo = 0, hi = 0, integer = false;
            let valid = 0;
            for (let a = 0; a < count; a++) {
              for (let k = 0; k < refKeys.length; k++) drawEnv[refKeys[k]] = accessors[k](a);
              if (a === 0 || refKeys.length > 0) {
                ({ lo, hi, integer } = boundsAt(drawEnv));
                const values = samplerLib.resolveParams(msg.ir, entry, drawEnv);
                params = msg.ir.op === 'Uniform'
                  ? { lo: values[0], hi: values[1] }
                  : Object.fromEntries(entry.params.map((key: string, i: number) => [key, values[i]]));
                // A CDF row is a continuous law, which puts no mass on the integers.
                // Both Normal and its exponential image have a conditional
                // inverse below the range of ordinary probabilities.
                logMass = integer ? -Infinity : msg.ir.op === 'Normal' || msg.ir.op === 'LogNormal'
                  ? forwardCdf.logIntervalProbability(msg.ir.op, params, lo, hi)
                  : Math.log(forwardCdf.intervalProbability(msg.ir.op, params, lo, hi));
              }
              if (msg.normalized && !Number.isFinite(logMass)) {
                throw new Error('normalize(truncate): zero mass at atom ' + a);
              }
              if (logMasses) logMasses[a] = repeat * logMass;
              for (let r = 0; r < repeat; r++) {
                if (!Number.isFinite(logMass)) { out[a * repeat + r] = NaN; continue; }
                const pair = rngLib.nextUniform(state);
                state = pair[1];
                out[a * repeat + r] = forwardCdf.truncatedQuantile(msg.ir.op, pair[0], params, lo, hi);
                valid++;
              }
            }
            if (seed == null) philox = state;
            return truncatedReply(id, out, logMasses, !msg.normalized && refKeys.length === 0
              ? logMass : 0, valid);
          }

          if (mode === 'cdf') {
            // Inverse-CDF path. Build the analytical distribution once
            // (static params required — refArrays not supported here),
            // pre-compute F(lo) and F(hi), then per-draw Q(F(lo) + u·Δ).
            const callEnv = msg.env ? { ...env, ...msg.env } : env;
            const bounds = boundsAt(callEnv);
            const { lo, hi } = bounds;
            const dist = samplerLib.makeAnalytical(msg.ir, callEnv);
            // A discrete law counts the atoms S contains (forward-cdf.discreteSetEnds).
            const discrete = samplerLib.lookupDistribution(msg.ir).discrete;
            const ends = discrete
              ? require('./forward-cdf.ts').discreteSetEnds(bounds) : { below: lo, upTo: hi };
            const Flo = isFinite(lo) ? dist.cdf(ends.below) : 0;
            const Fhi = isFinite(hi) ? dist.cdf(ends.upTo) : 1;
            // A continuous law puts no mass on the integers.
            const dF = bounds.integer && !discrete ? 0 : Fhi - Flo;
            if (!(dF > 0)) {
              // Empty intersection M ∩ S: every atom NaN, mass shift = -Inf.
              for (let i = 0; i < total; i++) out[i] = NaN;
              if (seed == null) philox = state;
              return truncatedReply(id, out, undefined, -Infinity, 0);
            }
            for (let i = 0; i < total; i++) {
              const pair = rngLib.nextUniform(state);
              state = pair[1];
              const x = dist.quantile(Flo + pair[0] * dF);
              // u = 0, or p rounding onto F(below), returns the excluded atom
              // below. The +0 drops the -0 stdlib returns for the atom at 0.
              out[i] = discrete ? Math.min(Math.max(x, ends.below + 1), ends.upTo) + 0 : x;
            }
            if (seed == null) philox = state;
            return truncatedReply(id, out, undefined, Math.log(dF), total);
          }

          // Rejection-redraw path. Build one sampler (static or
          // per-i parametric) and loop per atom, redrawing until the
          // value lands in [lo, hi] or the per-atom budget is spent.
          const budget = Math.max(1, msg.budget | 0);
          const logMasses = refKeys.length > 0 && !msg.normalized
            ? new Float64Array(count) : null;
          let totalDraws = 0;
          let n_eff = 0;
          const drawEnv = { ...env };
          const leaf = samplerLib.isKnownDistribution(msg.ir.op);
          const fixedSampler = leaf && !refKeys.length ? samplerLib.makeSampler(state, msg.ir, drawEnv) : null;
          const paramSampler = leaf && refKeys.length ? samplerLib.makeParametricSampler(state, msg.ir) : null;
          const draw = fixedSampler ? () => fixedSampler.draw()
            : paramSampler ? () => paramSampler.drawWith(drawEnv) : () => {
              const result = samplerLib.walk(state, msg.ir, drawEnv);
              state = result.state;
              if (typeof result.value !== 'number') throw new Error('truncate: expected a scalar proposal');
              return result.value;
            };
          const fixedBounds = refKeys.length ? null : boundsAt(drawEnv);
          for (let a = 0; a < count; a++) {
            for (let k = 0; k < refKeys.length; k++) drawEnv[refKeys[k]] = accessors[k](a);
            const bounds = fixedBounds || boundsAt(drawEnv);
            for (let r = 0; r < repeat; r++) {
              let v = NaN;
              // A single proposal with an indicator retains the mass of each
              // parameter slice. Normalized slices use rejection sampling.
              for (let t = 0; t < (logMasses ? 1 : budget); t++) {
                const candidate = draw();
                totalDraws++;
                if (irShared.inSetBounds(candidate, bounds)) { v = candidate; n_eff++; break; }
              }
              if (msg.normalized && Number.isNaN(v)) {
                throw new Error('normalize(truncate): rejection budget exhausted at atom ' + a);
              }
              out[a * repeat + r] = v;
              if (logMasses && Number.isNaN(v)) logMasses[a] = -Infinity;
            }
          }
          if (leaf) state = (fixedSampler || paramSampler).getState();
          if (seed == null) philox = state;
          // Empirical acceptance probability → log-mass shift. When no
          // atom accepted (n_eff == 0), report -Infinity so downstream
          // sees zero truncated mass cleanly.
          const logShift = n_eff > 0
            ? Math.log(n_eff / totalDraws)
            : -Infinity;
          return truncatedReply(id, out, logMasses, logMasses || msg.normalized ? 0 : logShift, n_eff);
        }
        case 'profileN': {
          // Profile-plot evaluator. Sweeps a single scalar input over
          // a [lo, hi] range at N evenly-spaced points, with all other
          // inputs held at their fixed values. Two evaluation modes:
          //
          //   'function'   — out[i] = evaluateExpr(ir, env_i)
          //                  for fn / functionof bindings. ir is the
          //                  reified body. env_i = fixedEnv with the
          //                  swept axis name set to the i-th sample.
          //   'logdensity' — out[i] = density.logDensity(ir, observed,
          //                  env_i) for kernelof / likelihoodof bindings.
          //                  Density routes through density.js (the
          //                  single density implementation); we pass
          //                  the swept axis as a length-N refArray and
          //                  the surrounding fixedEnv as baseEnv, then
          //                  scatter the result through a per-atom
          //                  try/catch so domain-of-definition errors
          //                  become NaN gaps instead of aborting.
          //
          // %local refs in reified bodies look up via the same env as
          // 'self' refs (sampler.evaluateExpr handles both namespaces
          // uniformly), so populating env keyed by param name works
          // for both reified-function and measure paths.
          const count = msg.count | 0;
          if (count <= 0) throw new Error(`profileN.count must be positive integer (got ${msg.count})`);
          const range = msg.range || [0, 1];
          const lo = +range[0], hi = +range[1];
          if (!Number.isFinite(lo) || !Number.isFinite(hi)) {
            throw new Error(`profileN.range must be finite numbers, got [${range[0]}, ${range[1]}]`);
          }
          const sweepName = msg.sweepName;
          if (!sweepName) throw new Error('profileN.sweepName is required');
          const fixedEnv = msg.fixedEnv || {};
          const mode     = msg.mode     || 'function';
          const out      = new Float64Array(count);
          // Layer the message's per-call fixedEnv over the session env
          // (fixed-phase module bindings pushed via setEnv). Per-call
          // values win, so a sweep can locally override a module
          // binding without mutating session state.
          const baseEnv = Object.assign({}, env, fixedEnv);
          if (mode === 'function') {
            const evalEnv = Object.assign({}, baseEnv);
            // Compile the body ONCE for the whole sweep, then call it per
            // point (sampler-profile-compile.ts). The interpreted path
            // re-walked the tree every point; on an inlined amplitude body
            // that is thousands of node visits of which only a couple of
            // hundred are structurally distinct.
            const prog = samplerLib.compileProfileBody(msg.ir);
            // The aggregate lowering re-enters the evaluator a few hundred
            // times per point; `__bodyEval` routes those re-entries back
            // into this program so a repeated subtree inside an aggregate
            // body shares the outer body's memo slots.
            evalEnv.__bodyEval = prog.bodyEval;
            evalEnv.__aggregateShapeScope = {};
            const gaps = new ProfileGaps();
            for (let i = 0; i < count; i++) {
              const t = count === 1 ? 0 : i / (count - 1);
              evalEnv[sweepName] = lo + t * (hi - lo);
              prog.nextPoint();
              try {
                out[i] = prog.evalPoint(evalEnv);
              } catch (err) {
                out[i] = gaps.gap(err);
              }
            }
            gaps.check(sweepName, count);
          } else if (mode === 'logdensity' && msg.mcSeed != null) {
            // MC marginalising-pushforward profile (density.walkMcMarginal,
            // spec §06 case-3). The viewer sets mcSeed only when it rewrote
            // msg.ir through buildMcMarginalForm into `iid(mcmarginal,…)`.
            // walkMcMarginal is atom-independent (it fans one estimate to all
            // atoms) and rejects a per-atom marginal refArray, so the swept
            // axis CANNOT ride refArrays — it must vary through the ENV, one
            // logDensityN(count=1) per point. For a record-valued parameter
            // axis (e.g. pars.mu) the viewer sends an `mcSweep` descriptor
            // {recordName, field, template} and we vary that one field;
            // otherwise we vary the scalar external `sweepName` directly.
            //
            // COMMON RANDOM NUMBERS: re-key a FRESH RNG from the SAME mcSeed
            // at EACH point so every point draws the identical M-latent stream
            // (a smooth curve — adjacent-point differences come from the swept
            // parameter, not RNG jitter). walkMcMarginal MUTATES opts.mcRng, so
            // a hoisted state would desync the stream across points.
            const mcMarg = (msg.mcMarginalizationCount | 0) || 100;
            const mcSweep = msg.mcSweep || null;
            const callEnv = Object.assign({}, baseEnv);
            const gaps = new ProfileGaps();
            for (let i = 0; i < count; i++) {
              const t = count === 1 ? 0 : i / (count - 1);
              const x = lo + t * (hi - lo);
              if (mcSweep && mcSweep.recordName) {
                callEnv[mcSweep.recordName] =
                  Object.assign({}, mcSweep.template, { [mcSweep.field]: x });
              } else {
                callEnv[sweepName] = x;
              }
              try {
                const mcRng = _stateFromSeed(msg.mcSeed);   // re-keyed per point (CRN)
                out[i] = densityLib.logDensityN(
                  msg.ir, msg.observed, null, 1,
                  { baseEnv: callEnv, mcRng, mcMarginalizationCount: mcMarg })[0];
              } catch (err) {
                out[i] = gaps.gap(err);
              }
            }
            gaps.check(sweepName, count);
          } else if (mode === 'logdensity') {
            // Build a per-atom refArray for the swept axis and call
            // density.logDensityN once for the whole sweep. Per-atom
            // domain errors become NaN: density.logDensityN throws on
            // the whole batch if any atom hits an unrecoverable error,
            // so we fall back to per-atom calls when the batch throws.
            const sweepArr = new Float64Array(count);
            for (let i = 0; i < count; i++) {
              const t = count === 1 ? 0 : i / (count - 1);
              sweepArr[i] = lo + t * (hi - lo);
            }
            const refArrays = { [sweepName]: sweepArr };
            try {
              const logps = densityLib.logDensityN(
                msg.ir, msg.observed, refArrays, count, { baseEnv });
              out.set(logps);
            } catch (batchErr) {
              if (isEngineLimitation(batchErr)) throw batchErr;
              // Per-atom fallback for NaN-gap behaviour.
              const callEnv = Object.assign({}, baseEnv);
              const gaps = new ProfileGaps();
              for (let i = 0; i < count; i++) {
                callEnv[sweepName] = sweepArr[i];
                try {
                  out[i] = densityLib.logDensity(msg.ir, msg.observed, callEnv);
                } catch (err) {
                  out[i] = gaps.gap(err);
                }
              }
              gaps.check(sweepName, count);
            }
          } else {
            throw new Error(`profileN.mode must be 'function' or 'logdensity' (got '${mode}')`);
          }
          return { type: 'samples', id, samples: out, logWeights: null };
        }
        case 'dispose': {
          philox = null;
          env = null;
          return null;
        }
        default:
          throw new Error(`unknown message type: ${msg.type}`);
      }
    } catch (err: any) {
      return errorReply(err, id);
    }
  }

  // Test-only inspector. Not part of the production surface.
  function _inspect() {
    return { philox, env };
  }

  function setProgressSink(fn: ((m: any) => void) | null) { progressSink = fn; }

  return { handle, _inspect, setProgressSink };
}

// Map a structural set descriptor (orchestrator.parseSetIR shape) to
// numeric [lo, hi] bounds suitable for interval membership tests and
// CDF clipping. ±Infinity is allowed for half-open / unbounded sets.
// Throws on shapes that don't reduce to an interval surface (e.g.
// integer / boolean sets — those defer to a discrete-aware path).
function setBoundsFor(setDescr: any) {
  if (!setDescr || typeof setDescr !== 'object') {
    throw new Error('setBoundsFor: missing set descriptor');
  }
  const bounds = irShared.scalarSetBounds(setDescr);
  if (!bounds) throw new Error('setBoundsFor: unsupported set kind \'' + setDescr.kind + '\'');
  return bounds;
}

// Helper: collect transferable buffers in a reply. The browser shim
// uses this to populate postMessage's transferList so large sample
// arrays move zero-copy across the worker boundary.
function transferablesOf(reply: any) {
  if (!reply) return [];
  if (reply.type === 'samples') {
    const out: ArrayBuffer[] = [];
    if (reply.samples    instanceof Float64Array) out.push(reply.samples.buffer);
    // logWeights is null for unweighted measures (which is everything
    // until the weighted-ops land). When it becomes a typed array,
    // ship its buffer too so weighted draws stay zero-copy.
    if (reply.logWeights instanceof Float64Array) out.push(reply.logWeights.buffer);
    return out;
  }
  if (reply.type === 'density') {
    const out: ArrayBuffer[] = [];
    if (reply.xs instanceof Float64Array) out.push(reply.xs.buffer);
    if (reply.ys instanceof Float64Array) out.push(reply.ys.buffer);
    return out;
  }
  return [];
}

module.exports = {
  createWorkerHandler,
  transferablesOf,
};
