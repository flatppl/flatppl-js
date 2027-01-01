'use strict';

// Shared helpers for the per-binding materialiser. Owns the
// EmpiricalMeasure shape builders (scalarMeasureN, measureFromValue,
// measureFromReply), the refArrays plumbing trio
// (measureToRefValue / collectRefArrays / prepareDensityRefs /
// pushFixedEnv — engine-concepts §17.1), the fixed-phase →
// EmpiricalMeasure adapter (fixedValueToMeasure), the structured-set
// → numeric-bounds map (setBoundsForMat), and the small RNG /
// function-binding utilities every mat* handler uses.
//
// See engine/materialiser.ts for the per-kind handlers and
// KIND_HANDLERS dispatch.

const empirical    = require('./empirical.ts');
const orchestrator = require('./orchestrator.ts');
const rng          = require('./rng.ts');
const valueLib     = require('./value.ts');
const { identifierBoundParams } = require('./ir-walk.ts');
const { foldLogProbability } = require('./weight-algebra.ts');

// =====================================================================
// Helpers
// =====================================================================

/**
 * Derive a per-binding Philox key from `rootKey` and the binding's
 * name. Gives each binding its own deterministic, well-mixed RNG
 * stream for sampleN — order-independent so two unrelated bindings
 * stay independent regardless of which the user materialises first.
 *
 * Migration history (commit 2, 2026-05-30): the old shape was an
 * FNV-1a-32 hash of `name` XOR'd against a single-uint32 rootSeed,
 * returning one uint32 the worker fed into `stateFromKey(seed, 0)` —
 * an unmixed key with all entropy in lane 0. We now thread a
 * full 64-bit Philox key (`[k0, k1]`) end-to-end: rootKey is built
 * once at the orchestrator boundary via `rng.keyFromSeed(rootSeed)`,
 * and per-binding keys come from `foldIn(rootKey, xxhash32(name))`.
 * xxhash32 has much better avalanche than FNV-1a-32 on short
 * structured names (the bulk of our `name` domain — '%select_ir:b'+bi,
 * 'name:jc'+i+'$'+li, etc.), and `foldIn` keeps the two-lane key
 * fully mixed.
 */
function nameSeed(name: string, rootKey: [number, number]): [number, number] {
  return rng.foldIn(rootKey, rng.xxhash32(name));
}

/**
 * Wrap a Philox state in a closure returning U(0,1) uniforms — the
 * shape empirical.systematicResample / multinomialResample expect.
 * One closure per call; the state mutates internally.
 *
 * Post-commit-2: takes a full `PhiloxKey` (`[k0, k1]`) rather than a
 * single uint32. The old single-arg `stateFromKey(seed)` call passed
 * `k1=undefined` (silently coerced to 0), producing a one-lane key.
 * We now spread both lanes explicitly so both halves of the Philox
 * key carry the caller's entropy.
 */
function makeMainThreadPrng(key: [number, number]) {
  let state = rng.stateFromKey(key[0], key[1]);
  return function () {
    const pair = rng.nextUniform(state);
    state = pair[1];
    return pair[0];
  };
}

// Callable-layer bindings (fn / functionof / kernelof / bijection /
// fchain — engine-concepts §19) aren't materialisable as values —
// they're consulted by name at density / sample dispatch time.
// matLogdensityof / matBayesupdate / classifyProfileSelfRefs use this
// to filter such refs out of their "materialise the parents" pre-pass;
// the parents that ARE values still need materialising.
//
// The type catalogue is `ir-shared.isCallableLikeBindingType` (the
// one owner at the dependency root, shared with derivations and
// mc-recipe); this is its binding-level wrapper.
//
// Phase 2 will add `'kernel-chain'` (kernel-first jointchain/kchain)
// to this set; at that point the by-tag enumeration here is
// supplemented (not replaced) by the type-driven predicate
// `isCallableLayerBinding(b)` which reads `b.inferredType.kind ∈
// {'func', 'kernel'}` — same answer, two source-of-truth angles.
function isFunctionLikeBinding(binding: any) {
  if (!binding) return false;
  return require('./ir-shared.ts').isCallableLikeBindingType(binding.type);
}

/**
 * Type-driven callable-layer predicate (engine-concepts §19). Reads
 * `inferredType.kind ∈ {'function', 'kernel'}` — function-layer and
 * kernel-layer bindings sit in the "callable layer" (consulted by
 * name at dispatch time, not materialised as a value or measure).
 *
 * Use this when the caller has `inferredType` available (post-
 * typeinfer, which is all materialiser / sampler / viewer paths).
 * Use `isFunctionLikeBinding(binding)` when only the producer-tag is
 * available (pre-typeinfer in the analyzer). Both predicates should
 * agree on every binding by construction; this is a property test
 * worth adding.
 */
function isCallableLayerBinding(binding: any): boolean {
  if (!binding || !binding.inferredType) return false;
  const k = binding.inferredType.kind;
  return k === 'function' || k === 'kernel';
}

/**
 * Convert a single materialised parent measure into the Value the
 * worker's refArrays / per-atom evaluator expects. Shared by every
 * site that builds a refArrays entry from a parent's Measure — keeps
 * the (scalar-leaf vs vector-leaf) dispatch in one place so it can't
 * drift between callers.
 *
 * Scalar-leaf measures (`.samples` Float64Array(N)) wrap as a Value
 * shape=[N]; vector-leaf measures already carry the Value shape=[N, k]
 * (or higher rank) in `.value`. Hand-crafted Measure inputs in tests
 * that omit `.value` fall through the Float64Array branch via
 * batchedScalar so they keep working unchanged. Record measures use the
 * existing per-atom record representation consumed by field access.
 */
function measureToRefValue(m: any, name: string, label: string) {
  if (m == null) {
    throw new Error(label + ': measure for "' + name + '" is null/undefined');
  }
  const fixed = m[FIXED_ATOM];
  if (fixed && fixed.value && fixed.value.__table__) return new Array(fixed.count).fill(fixed.value);
  if (fixed) return measureToRefValue(materialiseFixedAtoms(m), name, label);
  // An iid record product supplies one sampled table, including when it has
  // no rows. Pass it as one atom, as for the fixed tables above.
  if (m.value?.__table__) return [m.value];
  if (m.value) return m.value;
  if (m.samples && m.samples.BYTES_PER_ELEMENT !== undefined) {
    return valueLib.batchedScalar(m.samples);
  }
  if (m.fields) return measureToPerAtomRecords(m, name, label);
  // A positional `joint(D1, D2)` materialises as a tuple of scalar
  // components; its variate is the [N, D] vector they form (§06).
  if (Array.isArray(m.elems) && m.elems.length > 0) return measureToParamValue(m, name, label);
  throw new Error(label + ': measure for "' + name +
    '" has no .value, .samples, .fields, or .elems');
}

/**
 * Convert a materialised measure to an atom-batched `[N, D]` Value for
 * use as a per-atom parameter (Phase 5.1 Session 5f-2). Handles three
 * shapes a vector-valued binding can take:
 *   - `m.value` (already a shape-tagged Value, e.g. an iid / pushfwd
 *     output `[N, D]`) — returned as-is.
 *   - composite `m.elems` (a tuple / array measure, e.g. `muv = [m1, m2]`
 *     or a positional `joint` of scalar or vector laws) — each atom's
 *     component values are CONCATENATED in component order into an
 *     atom-major `[N, D]` buffer, D the sum of the component widths.
 *   - scalar `m.samples` ([N] batched scalar) — wrapped as `[N]`.
 *
 * Unlike `measureToRefValue`, this knows how to flatten a composite
 * vector variate into the contiguous `[N, D]` storage the bijection
 * registry's atom-batched param contract expects. Throws for shapes it
 * can't flatten (ragged or record elems).
 */
// One component of a composite measure as atom-major per-atom vectors: a
// scalar component (`samples` [N], or a `value` of shape [N]) has width 1, a
// vector component (`value` [N, d]) width d. Null for any other shape.
function compositePartPerAtom(e: any): { N: number; d: number; data: ArrayLike<number> } | null {
  if (e && e.value && Array.isArray(e.value.shape)
      && (e.value.shape.length === 1 || e.value.shape.length === 2)) {
    const v = valueLib._logicalDense(e.value);
    return { N: v.shape[0], d: v.shape.length === 2 ? v.shape[1] : 1, data: v.data };
  }
  if (e && e.samples && e.samples.BYTES_PER_ELEMENT !== undefined) {
    return { N: e.samples.length, d: 1, data: e.samples };
  }
  return null;
}

function measureToParamValue(m: any, name: string, label: string) {
  if (m == null) {
    throw new Error(label + ': param measure for "' + name + '" is null/undefined');
  }
  if (m.value && Array.isArray(m.value.shape)) return m.value;
  const parts = Array.isArray(m.elems) && m.elems.length > 0
    ? m.elems.map((e: any) => compositePartPerAtom(e.elems
      ? { value: measureToParamValue(e, name, label) } : e)) : null;
  if (parts && parts.every(Boolean)) {
    // §06: a positional `joint` concatenates its components' variates (`cat`),
    // so each atom's vector is its components' per-atom values in component
    // order — the order the density path consumes them in.
    const N = parts[0].N;
    parts.forEach((p: any, k: number) => {
      if (p.N !== N) {
        throw new Error(label + ': ragged composite param measure for "'
          + name + '" (component ' + k + ' has ' + p.N + ' atoms ≠ ' + N + ')');
      }
    });
    const D = parts.reduce((s: number, p: any) => s + p.d, 0);
    const data = new Float64Array(N * D);
    let offset = 0;
    for (const p of parts) {
      for (let n = 0; n < N; n++) {
        for (let j = 0; j < p.d; j++) data[n * D + offset + j] = p.data[n * p.d + j];
      }
      offset += p.d;
    }
    return valueLib.batchOf({ shape: [N, D], data }, []);
  }
  if (m.samples && m.samples.BYTES_PER_ELEMENT !== undefined) {
    return valueLib.batchedScalar(m.samples);
  }
  throw new Error(label + ': param measure for "' + name
    + '" is not a vector-valued shape this path can flatten to [N, D] '
    + '(needs .value, scalar-component .elems, or scalar .samples)');
}

/**
 * Convert a RECORD-shaped measure (`m.fields = {a, b, …}`, each a per-atom
 * sub-measure) into a plain JS array of `N` per-atom record objects:
 * `out[i] = { a: <atom-i of field a>, b: …, … }`.
 *
 * This is the density-side feeding shape for a reified kernel whose SINGLE
 * parametric input is a whole record (the transport `pars` case): the prior
 * is `record(a, b, mu)` and the kernel body field-accesses `pars.a` / `.b` /
 * `.mu`. Fed as `refArrays[<param>]`, the density per-atom accessor returns
 * `arr[i]` — the record object — so `get_field(pars, "a")` resolves per atom
 * (audit §3 / H1 record-param case). Unlike `measureToRefValue`, which only
 * handles scalar/Value leaves, this descends the record structure:
 *   - scalar field (`.samples`)         → `samples[i]` (a number)
 *   - nested record field (`.fields`)   → recurse (a per-atom object)
 *   - vector field (`.value`, rank ≥ 1) → the atom-`i` leading-axis slice
 *
 * Per-atom objects (not typed-array columns + IR substitution like the
 * sampling-side `matJointchain.bindLeaf`) are chosen for correctness and
 * generality: a whole-record reference, not just `record.field`, just works,
 * and structuredClone carries plain number objects across the worker
 * boundary. The cost is `N` small allocations — acceptable for a one-shot
 * posterior materialisation.
 */
function measureToPerAtomRecords(m: any, name: string, label: string): any[] {
  if (m == null || !m.fields) {
    throw new Error(label + ': record measure for "' + name
      + '" has no .fields to expand into per-atom objects');
  }
  const fixed = m[FIXED_ATOM];
  if (fixed) return new Array(fixed.count).fill(fixed.value);
  const fnames = Object.keys(m.fields);
  // N (atom count) is taken from the first field that exposes a length — a
  // scalar leaf (.samples), a vector field (.value), OR a nested-record field
  // (its per-atom length). A record-of-records (every top-level field a
  // record) exposes a length only through the nested-record arm; scanning for
  // .samples/.value alone left N=0 and returned an empty per-atom array.
  let N = 0, fixedCount = 0;
  // Per-field per-atom accessor, precomputed so the N-loop stays tight.
  const access = fnames.map((f) => {
    const fm = m.fields[f];
    const fixed = fm && fm[FIXED_ATOM];
    if (fixed) {
      fixedCount = fixed.count;
      return () => fixed.value;
    }
    if (fm && !fm.value && fm.samples && fm.samples.BYTES_PER_ELEMENT !== undefined) {
      const s = fm.samples;
      if (N === 0 && typeof s.length === 'number') N = s.length;
      return (i: number) => s[i];
    }
    if (fm && fm.fields) {
      const sub = measureToPerAtomRecords(fm, name + '.' + f, label);
      if (N === 0) N = sub.length;
      return (i: number) => sub[i];
    }
    if (fm && fm.value && Array.isArray(fm.value.shape)) {
      const v = valueLib._logicalDense(fm.value);
      if (N === 0) N = v.shape[0];
      return (i: number) => valueLib._sliceRow(v, i);
    }
    if (fm && Array.isArray(fm.value)) {
      if (N === 0) N = fm.value.length;
      return (i: number) => fm.value[i];
    }
    throw new Error(label + ': record field "' + name + '.' + f
      + '" is neither scalar (.samples), record (.fields), nor vector (.value)');
  });
  if (N === 0) N = fixedCount;
  const out = new Array(N);
  for (let i = 0; i < N; i++) {
    const o: Record<string, any> = {};
    for (let j = 0; j < fnames.length; j++) o[fnames[j]] = access[j](i);
    out[i] = o;
  }
  return out;
}

// Repeat each per-atom block `k` times into a fresh contiguous buffer:
// `dst[(i*k + j)*blockLen + l] = src[i*blockLen + l]`. The constructor
// is reused so dtype is preserved (Float64Array / Int32Array / …).
function _tileAtomMajor(src: any, N: number, k: number, blockLen: number): any {
  const dst = new src.constructor(N * k * blockLen);
  for (let i = 0; i < N; i++) {
    const sOff = i * blockLen;
    for (let j = 0; j < k; j++) {
      const dOff = (i * k + j) * blockLen;
      for (let l = 0; l < blockLen; l++) dst[dOff + l] = src[sOff + l];
    }
  }
  return dst;
}

/**
 * Repeat each atom's draw `k` times, atom-major, producing an
 * `N·k`-atom measure where atom `i·k + j == atom i` for every
 * `j ∈ [0, k)`. Copies all other fields through unchanged.
 *
 * This realises the **repeat axis** for the matIid composite fallback
 * (engine-concepts §20.1 / §22.4 — the `iid` entry that
 * `dissolver.propagateAxisStack` records). When `iid(M, k)` over a
 * composite `M` is materialised by inflating `M` to `N·k` atoms, the
 * atom-level VALUE draws `M` conditions on (e.g. a per-atom `psi`) must
 * stay CONSTANT across the `k` inner draws — spec §06's within-atom
 * conditional independence: "draw `psi_i` per atom, then `k` iid draws
 * from `M` *at that `psi_i`*". Tiling the parent's `N`-atom value to
 * `N·k` makes the inflated dispatch reuse `psi_i` for atom `i`'s `k`
 * inner positions, while `M`'s measure structure (branch selection,
 * leaf draws) redraws freshly per position. The caller's `[N, k]`
 * reshape is row-major, so the repeat is atom-major (block `i·k+j` ←
 * block `i`).
 *
 * Only the per-atom payloads a refArray param can carry are tiled
 * (`.samples` / `.value` (+ `.im`) / `.logWeights` / `.elems` / `.fields`); a no-op
 * when `k <= 1` or the leading axis isn't `N` (rank-0 constants ride
 * the fixedValues path and never reach here).
 */
function tileMeasureAtomMajor(m: any, N: number, k: number): any {
  if (!m || k <= 1) return m;
  const fixed = m[FIXED_ATOM];
  const out = Object.assign({}, m);
  if (fixed) out[FIXED_ATOM] = { value: fixed.value, count: N * k };
  if (Array.isArray(m.value) && m.value.length === N) {
    out.value = _tileAtomMajor(m.value, N, k, 1);
  }
  if (m.samples && m.samples.BYTES_PER_ELEMENT !== undefined
      && m.samples.length === N) {
    out.samples = _tileAtomMajor(m.samples, N, k, 1);
  }
  if (m.value && Array.isArray(m.value.shape) && m.value.shape[0] === N
      && m.value.data && m.value.data.BYTES_PER_ELEMENT !== undefined) {
    const inner = m.value.shape.slice(1);
    const blockLen = inner.reduce((a: number, b: number) => a * b, 1);
    const nv = Object.assign({}, m.value);
    nv.shape = [N * k].concat(inner);
    nv.data = _tileAtomMajor(m.value.data, N, k, blockLen);
    if (m.value.im && m.value.im.BYTES_PER_ELEMENT !== undefined) {
      nv.im = _tileAtomMajor(m.value.im, N, k, blockLen);
    }
    out.value = nv;
  }
  if (m.logWeights && m.logWeights.BYTES_PER_ELEMENT !== undefined
      && m.logWeights.length === N) {
    out.logWeights = _tileAtomMajor(m.logWeights, N, k, 1);
  }
  if (Array.isArray(m.elems)) {
    out.elems = m.elems.map((e: any) => tileMeasureAtomMajor(e, N, k));
  }
  if (m.fields) {
    out.fields = Object.fromEntries(Object.entries(m.fields)
      .map(([name, field]) => [name, tileMeasureAtomMajor(field, N, k)]));
  }
  return out;
}

/**
 * Resolve every value-position self-ref in `ir` to its parent's
 * Value, returning a refName→Value map for the worker primitives'
 * refArrays. Fixed-phase refs are auto-pushed into the worker
 * session env via `pushFixedEnv` (setEnv merge), so each caller's
 * subsequent sendWorker call sees them automatically — no caller
 * needs to remember the setEnv step.
 *
 * Signature: `collectRefArrays(ir, ctx)`. `ctx` is the materialiser
 * context — must carry `fixedValues` (the orchestrator's pre-eval
 * map), `getMeasure(name)` (parent-measure lookup), and `sendWorker`
 * (for the fixedEnv push). The legacy 3-arg form
 * `(ir, fixedValues, getMeasure)` was retired 2026-05-29 after every
 * in-engine caller migrated to ctx-form; eight callers each
 * remembering setEnv-merge was exactly the distributed-responsibility
 * anti-pattern engine-concepts §11 calls out.
 */
// A built-in reducer or broadcast kernel names a callable, not a value.
function _callableHeadNames(ir: any, into?: Set<string>): Set<string> {
  const out = into || new Set<string>();
  if (!ir || typeof ir !== 'object') return out;
  if (Array.isArray(ir)) { ir.forEach((n) => _callableHeadNames(n, out)); return out; }
  if (ir.kind === 'call' && (ir.op === 'aggregate' || ir.op === 'broadcast')
      && Array.isArray(ir.args) && ir.args.length > 0) {
    const head = ir.args[0];
    if (head && head.kind === 'ref' && head.name) out.add(head.name);
  }
  for (const k in ir) _callableHeadNames(ir[k], out);
  return out;
}

function collectRefArrays(ir: any, ctx: any, outParents?: any[], fixedEnv: Record<string, any> = {}) {
  const refs = orchestrator.collectSelfRefs(ir);
  const callableHeadNames = _callableHeadNames(ir);
  const names: string[] = [];
  let anyFixed = false;
  const fixedValues = ctx && ctx.fixedValues;
  const extra = ctx && ctx._extraRefArrays;
  refs.forEach((n: string) => {
    // A ref the CLM boundary feed already supplies (ctx._extraRefArrays) is
    // taken from the overlay, NOT re-materialised via getMeasure — this both
    // avoids the boundary-conflation re-draw (audit §3) and lets SYNTHETIC
    // history-variate names (s0, s1, … — not bindings) resolve without a
    // "no derivation" throw.
    if (extra && extra[n] != null) return;
    // Phase-4 safety net (audit §3 #3): a ref the enclosing feed DECLARED
    // a boundary but did NOT cover via the overlay must fail loud here —
    // resolving it via getMeasure would silently re-materialise the
    // like-named module binding (the boundary-conflation bug class).
    if (ctx && ctx._boundaryNames && ctx._boundaryNames.has(n)) {
      throw new Error("collectRefArrays: '" + n + "' is a declared reified-"
        + 'boundary input but no fed column covers it — boundary inputs are '
        + 'fed by the caller (spec §04), never re-materialised via getMeasure '
        + '(audit §3); this is a feed gap in the enclosing materialiser');
    }
    if (fixedValues && fixedValues.has(n)) {
      fixedEnv[n] = fixedValues.get(n);
      anyFixed = true;
      return;
    }
    // Built-in heads such as sum or Poisson reach collectSelfRefs as refs.
    // The evaluator resolves them directly, as in derivationRefsValid.
    // Narrowed to heads that name NO binding on purpose: a name carrying a
    // derivation but no binding is a synthetic CLM step variate (s0, s1, …)
    // that must still be materialised.
    if (callableHeadNames.has(n)
        && !(ctx && ctx.bindings && ctx.bindings.has(n))) return;
    names.push(n);
  });
  const preFlight = anyFixed ? pushFixedEnv(ctx, fixedEnv) : Promise.resolve();
  return preFlight
    .then(() => Promise.all(names.map(ctx.getMeasure)))
    .then((measures: any[]) => {
      const out: any = {};
      for (let i = 0; i < names.length; i++) {
        out[names[i]] = measureToRefValue(measures[i], names[i], 'collectRefArrays');
      }
      // `measureToRefValue` keeps only the per-atom POSITIONS; a parameter
      // measure that represents its law by importance weights carries the rest
      // of the law in `logWeights`, which the caller needs to propagate (§06
      // bind integrates the kernel against the parameter measure itself, not
      // against its proposal). Hand the measures back so the caller can.
      if (outParents) for (const m of measures) outParents.push(m);
      // CLM boundary feed (measure-lowering unification Phase 4). matClm feeds
      // a lowered body's boundary inputs via feedInputs (the ONE feeding
      // contract sample + density share) and threads the columns through
      // `ctx._extraRefArrays`. These cover refs `collectSelfRefs` does NOT
      // see — crucially the kernel's `%local`-namespaced param refs (a NAMED
      // record-base kchain kernel keeps `ref(%local, t1)`, which the worker
      // resolves by bare name from refArrays). They override the getMeasure
      // results so the body conditions on the FED prior, not a re-materialised
      // like-named binding (the boundary-conflation bug, audit §3).
      if (ctx && ctx._extraRefArrays) {
        for (const k in ctx._extraRefArrays) {
          if (ctx._extraRefArrays[k] != null) out[k] = ctx._extraRefArrays[k];
        }
      }
      return out;
    });
}

/**
 * Single owner of the (collectSelfRefs → filter → split → materialise
 * → build refArrays + fixedEnv) plumbing the worker-bound density /
 * evaluate paths need. Replaces the bespoke per-call-site logic in
 * matBayesupdate / matLogdensityof / matEvaluate that all drifted
 * subtly (scalar-only guards, missing setEnv for fixedRefs, missing
 * built-in-name gates).
 *
 * Filters:
 *  - function-like bindings (fn / functionof / kernelof / bijection) —
 *    these are consulted by name at density / sample dispatch time;
 *    they don't materialise as values.
 *  - refs that name neither a binding nor a fixed value — built-in
 *    distribution kernel names (`Normal`, `MvNormal`, …) and synthetic
 *    joint step-variate names introduced by expandMeasureIR's
 *    jointchain canonicalisation. Density-walker env-threading or
 *    closed-form classification owns those; they must not become
 *    refArrays entries (getMeasure would fail with 'no derivation').
 *
 * Returns:
 *  - `refArrays`   — { name → Value } for per-atom parent measures.
 *  - `fixedEnv`    — { name → JS value } for fixed-phase refs. The
 *    caller pushes this via `setEnv merge:true` before its
 *    logDensityN / evaluateN message; helpers fixedRefsToSetEnv /
 *    pushFixedEnv expose the canonical pattern.
 *  - `perAtomNames` — the names behind `refArrays`, in order.
 *  - `parents`     — the materialised measures behind `refArrays`, in the
 *    same order. `measureToRefValue` keeps only the per-atom POSITIONS, so a
 *    parameter measure that represents its law by importance weights carries
 *    the rest of the law in `logWeights` and the caller needs the measure
 *    itself to propagate them (§06 bind integrates the kernel against the
 *    parameter measure, not against the proposal its atoms came from). Handed
 *    back rather than re-fetched so a caller cannot re-materialise a parent
 *    and pair one draw's positions with another draw's weights.
 */
// Walk an IR expression and substitute every `self`-ref to a
// callable binding (fn / functionof / kernelof / bijection — see
// `isFunctionLikeBinding`) with the binding's inline `functionof` IR.
// Used at materialiser → worker hand-off so the worker's `_resolveFn`
// sees inline `functionof` shapes directly (the
// `_resolveFn` `self`-ref branch requires `env.__resolveFnBody`,
// which the worker's session env doesn't carry).
//
// Returns the (possibly new) IR; mutates nothing on the input.
// Bounded recursion — callable bindings can't form cycles per
// FlatPPL spec §04 (modules are DAGs).
function inlineCallableRefs(ir: any, bindings: any): any {
  if (!ir || typeof ir !== 'object') return ir;
  // Self-ref to a callable binding → splice in its `functionof` IR.
  if (ir.kind === 'ref' && ir.ns === 'self' && bindings && bindings.get) {
    const b = bindings.get(ir.name);
    if (isFunctionLikeBinding(b) && b.ir
        && b.ir.kind === 'call' && b.ir.op === 'functionof') {
      // Recurse into the inlined body too — a callable can reference
      // other callables. Cycles can't form (spec §04 DAG).
      return inlineCallableRefs(b.ir, bindings);
    }
    return ir;
  }
  if (ir.kind !== 'call') return ir;
  let changed = false;
  let newArgs: any[] | null = null;
  if (Array.isArray(ir.args)) {
    newArgs = new Array(ir.args.length);
    for (let i = 0; i < ir.args.length; i++) {
      const w = inlineCallableRefs(ir.args[i], bindings);
      newArgs[i] = w;
      if (w !== ir.args[i]) changed = true;
    }
  }
  let newKwargs: Record<string, any> | null = null;
  if (ir.kwargs && typeof ir.kwargs === 'object') {
    newKwargs = {};
    for (const k in ir.kwargs) {
      const w = inlineCallableRefs(ir.kwargs[k], bindings);
      newKwargs[k] = w;
      if (w !== ir.kwargs[k]) changed = true;
    }
  }
  let newBody = ir.body;
  if (ir.body) {
    newBody = inlineCallableRefs(ir.body, bindings);
    if (newBody !== ir.body) changed = true;
  }
  let newFields: any[] | null = null;
  if (Array.isArray(ir.fields)) {
    newFields = new Array(ir.fields.length);
    for (let i = 0; i < ir.fields.length; i++) {
      const f = ir.fields[i];
      const wv = inlineCallableRefs(f && f.value, bindings);
      newFields[i] = (wv === f.value) ? f : { ...f, value: wv };
      if (wv !== f.value) changed = true;
    }
  }
  if (!changed) return ir;
  const walked: any = { ...ir };
  if (newArgs) walked.args = newArgs;
  if (newKwargs) walked.kwargs = newKwargs;
  if (newBody !== ir.body) walked.body = newBody;
  if (newFields) walked.fields = newFields;
  return walked;
}

// Transitive boundary substitution (audit §3 #4, fixes H5 + H3's
// derived-parameter case). A reified kernel's distribution parameters often
// reach the boundary inputs through DERIVED value bindings — e.g. a kernel
// with boundaries `theta1`/`theta2` whose body is `iid(Normal(mu = a,
// sigma = b), 10)` with `a = 5*theta2`, `b = abs(theta1)*theta2`. The density
// side must score against the FED boundary atoms, but `a`/`b` are value
// bindings (no measure derivation), so prepareDensityRefs would try to
// getMeasure them → "no derivation for 'a'".
//
// This walk inlines evaluable VALUE bindings (recursively), except prepared
// fixed tensors that cannot depend on the boundary, so the
// dist-params end up expressed in the boundary inputs, which it keeps as
// `self` refs (NOT %local) so the caller's fed-column overlay + the
// per-atom accessor — both keyed by bare self-ref name — still resolve them.
// Measures / draws carry a derivation and are left as refs for the density
// walker; boundary inputs are stopped before inlining. Cycle-guarded.
// With `opts.letForm`, an evaluable value binding read more than once is bound
// once in a `let` around the result and its refs stay refs, so it is
// evaluated once rather than copied into every use. A binding read once is
// inlined as before. Function bodies take this form.
// `opts.valueLets` applies it to each value-position subtree of a measure IR
// (a kernel body), keeping the measure structure the density walkers read.
function inlineBoundaryDerivations(ir: any, boundarySet: Set<string>, ctx: any,
    opts?: { letForm?: boolean; valueLets?: boolean; plainMemo?: Map<any, any> }): any {
  if (opts && opts.valueLets) return _valueLets(ir, boundarySet, ctx, opts.plainMemo);
  return _inlineBoundary(ir, boundarySet, ctx, !!(opts && opts.letForm));
}

function _inlineBoundary(ir: any, boundarySet: Set<string>, ctx: any, letForm: boolean, shared?: Map<any, any>): any {
  const memo = shared ?? new Map();
  const assigns: Array<{ name: string; value: any }> = [];
  const letBound = new Set<string>();
  const leafBound = new Map<string, any>();
  // Reads per binding over the whole expansion, from a first counting pass.
  const reads = new Map<string, number>();
  let counting = false;
  const bindings = ctx && ctx.bindings;
  const derivations = ctx && ctx.derivations;
  // Fixed values belong to this initialized context (§04 phases). An explicit
  // boundary can override a fixed ancestor through arbitrarily many bindings
  // or named callables. Keep the existing expansion for that whole query.
  const preserveFixed = ctx?.fixedValues
    && !Array.from(boundarySet).some(name => ctx.fixedValues.has(name));
  let resolveFixed;
  const visiting = new Set<string>();
  function isReferenceAlgebra(name: string, seen = new Set<string>()): boolean {
    if (seen.has(name)) return false;
    seen.add(name);
    const drv = derivations?.[name];
    if (!drv) return false;
    if (drv.kind === 'lebesgue' || drv.kind === 'lebesguebox'
        || bindings?.get(name)?.ir?.op === 'Lebesgue') return true;
    return ['alias', 'weighted', 'truncate', 'normalize'].includes(drv.kind)
      && typeof drv.from === 'string' && isReferenceAlgebra(drv.from, seen);
  }
  // Distinct refs to the same deterministic binding share its completed
  // expansion. Record recurrences otherwise expand the same DAG as a tree.
  // A cycle leaves refs dependent on the active stack, so never cache an
  // expansion that encountered one. Boundaries remain fixed for this call.
  const completedBindings = new Map<string, any>();
  let uncached = 0;
  // Identity-preserving rebuild plus a node-identity memo. The lowered IR is a
  // DAG — on the Dalitz amplitude fixture this walk receives 787 distinct
  // objects reached 40 102 times — and the previous unconditional
  // `{...}`-per-node rebuild un-shared it into 42 411 fresh objects on every
  // call. Returning `node` unchanged when no child changed (the contract
  // `ir-walk.mapIR` already follows) keeps the input's sharing, and the memo
  // collapses the repeated visits to one per object.
  //
  // Only cache complete expansions. A cycle leaves a reference to the
  // active binding, and a let can shadow a name in its body.
  const letScope = new Set<string>();
  function walkLet(node: any): any {
    const added: string[] = [];
    let changed = false;
    const inner = (node.assigns || []).map((a: any) => {
      const value = walk(a.value);
      if (!letScope.has(a.name)) { letScope.add(a.name); added.push(a.name); }
      if (value !== a.value) changed = true;
      return value === a.value ? a : { ...a, value };
    });
    const body = walk(node.body);
    for (const n of added) letScope.delete(n);
    return changed || body !== node.body ? { ...node, assigns: inner, body } : node;
  }
  function walk(node: any): any {
    // A literal contains no binding references, even when its value is a
    // large tensor. Keep the payload and its annotations opaque.
    if (node == null || typeof node !== 'object' || node.kind === 'lit') return node;
    const memoable = letScope.size === 0;
    if (memoable && memo.has(node)) return memo.get(node);
    const before = uncached;
    const result = node.kernelInput
      ? { ...walkNode(node), kernelInput: node.kernelInput } : walkNode(node);
    if (memoable && before === uncached) memo.set(node, result);
    return result;
  }
  function walkNode(node: any): any {
    if (Array.isArray(node)) {
      let changed = false;
      const out = new Array(node.length);
      for (let i = 0; i < node.length; i++) {
        out[i] = walk(node[i]);
        if (out[i] !== node[i]) changed = true;
      }
      return changed ? out : node;
    }
    if (node.kind === 'call' && node.op === 'let') return walkLet(node);
    // A reification cuts the graph at its own inputs (§04). In particular,
    // a derived value may be free here and bound inside the callable. Keep
    // its memo and any shared assignments on the correct side of the cut.
    const params = identifierBoundParams(node);
    if (params && node.body) {
      const cut = new Set([...boundarySet, ...letScope, ...params]);
      const body = _inlineBoundary(node.body, cut, ctx, letForm);
      return body === node.body ? node : { ...node, body };
    }
    // §06: bijection annotates a function. Its forward slot needs only
    // the underlying function, not another inverse and volume at each link.
    if (node.kind === 'call' && node.op === 'bijection' && !node.target && node.args?.length === 3) {
      let forward = node.args[0];
      const seen = new Set();
      while (forward && !seen.has(forward)) {
        seen.add(forward);
        let inner = forward;
        if (inner.kind === 'ref' && inner.ns === 'self') {
          if (boundarySet.has(inner.name) || letScope.has(inner.name) || visiting.has(inner.name)) break;
          inner = bindings?.get(inner.name)?.ir;
        }
        if (inner?.op !== 'bijection' || inner.target || inner.args?.length !== 3) break;
        forward = inner.args[0];
      }
      if (forward !== node.args[0]) node = { ...node, args: [forward, ...node.args.slice(1)] };
    }
    if (node.kind === 'ref' && node.ns === 'self' && node.name) {
      const name = node.name;
      const decl = bindings?.get(name)?.ir;
      if (decl?.op === 'elementof' && !letScope.has(name)) {
        return { ...node, kernelInput: { name, domain: decl.args[0]?.name } };
      }
      if (boundarySet.has(name)) return node;
      if (letScope.has(name)) return node;        // bound by an enclosing let
      if (ctx?.lawBoundary) {
        const boundary = ctx.lawBoundary(name);
        if (boundary !== name) return { ...node, name: boundary };
      }
      if (visiting.has(name)) { uncached++; return node; }
      // Callable bodies can change during self-containment. Keep their
      // callers out of the plain memo shared by that pass.
      if (shared && bindings?.get(name)?.type === 'functionof') uncached++;
      if (letScope.size === 0 && completedBindings.has(name)) return completedBindings.get(name);
      const drv = derivations && Object.prototype.hasOwnProperty.call(derivations, name)
        ? derivations[name] : null;
      const score = boundarySet.size && (drv?.kind === 'likelihood_density' || drv?.kind === 'joint_likelihood_density'
        || drv?.kind === 'logdensityof' && drv.measureName && !boundarySet.has(drv.measureName))
        ? require('./clm.ts').nestedLikelihoodScore(drv, ctx) : null;
      // §06. A reified mass is a scalar expression of the boundary. Expose
      // the law before walking it so its parameters also see the supplied point.
      const mass = boundarySet.size && drv?.kind === 'totalmass'
        ? require('./derivations.ts').inlineDensityMeasures(decl, derivations, visiting, bindings) : null;
      const target = score || mass ? { ir: score || mass } : bindings && bindings.get(name);
      // Evaluable value binding: an 'evaluate' derivation, or no derivation
      // with a call-shaped ir (a pruned computed value like `a = 5*theta2`).
      // Measures / draws carry a sample/iid/record/… derivation and are NOT
      // inlined — they stay refs the density walker resolves per-atom.
      // Parametric/input LEAVES (`elementof` / `external` — spec §04's
      // unresolved values) are NOT computed values: inlining their RHS
      // would bake a never-evaluable op into the body AND hide the ref
      // from the clm input enumeration + ⊆ check (the binding would look
      // self-contained while being unmaterialisable). They stay refs —
      // fed when they are declared boundaries (caught above), surfaced as
      // unresolvable inputs when they are not.
      const isInputLeaf = !drv && target && target.ir
        && target.ir.kind === 'call'
        && (target.ir.op === 'elementof' || target.ir.op === 'external');
      // Exact quadrature matches the full normalize/truncate/weighted
      // algebra over Lebesgue. Keep that IR visible when native reference
      // derivations exist; materializing an unbounded reference is invalid.
      const isReferenceMeasure = isReferenceAlgebra(name);
      // Value containers also carry tuple/record derivations. Inline their
      // constructors so deterministic fields depend on the fed boundary.
      // Draw refs stay refs. Measure constructors such as joint(...) stay refs.
      const isContainerValue = drv && target && target.ir && target.ir.kind === 'call'
        && ((drv.kind === 'tuple' && target.ir.op === 'vector')
          || (drv.kind === 'record' && target.ir.op === 'record'));
      const isEvaluableValue = !isInputLeaf
        && ((drv && drv.kind === 'evaluate')
          || score
          || mass
          || isReferenceMeasure
          || isContainerValue
          || (!drv && target && target.ir && target.ir.kind === 'call'));
      if (isEvaluableValue && target && target.ir) {
        if (preserveFixed && !isReferenceMeasure && ctx.fixedValues.has(name)) {
          const value = ctx.fixedValues.get(name);
          // Exact normalizers still need scalar and set expressions expanded.
          // A categorical score may need the logits when a probability rounds
          // to zero. Keep the link visible but leave its tensor data prepared.
          const link = target.ir.op === 'softmax'
            || (target.ir.op === 'broadcast' && target.ir.args[0]?.body?.op === 'softmax');
          if (!link && valueLib.isValue(value) && value.shape.length > 0) return node;
        }
        // A broadcast can reuse a callable, but a worker let binds values.
        // Keep the callable at each use so the sampler can apply its body.
        const bindValue = letForm && !isReferenceMeasure && target.ir.op !== 'functionof';
        if (bindValue && counting) {
          const n = (reads.get(name) || 0) + 1;
          reads.set(name, n);
          if (n === 1) {
            visiting.add(name);
            walk(target.ir);
            visiting.delete(name);
          }
          return node;
        }
        if (bindValue && (reads.get(name) || 0) > 1) {
          if (leafBound.has(name)) return leafBound.get(name);
          if (!letBound.has(name)) {
            visiting.add(name);
            const value = walk(target.ir);
            visiting.delete(name);
            // Copying a leaf duplicates no work, and a recognizer reads a
            // literal bound where it stands.
            if (isLeafIR(value)) { leafBound.set(name, value); return value; }
            letBound.add(name);
            assigns.push({ name, value });
          }
          return node;
        }
        const before = uncached;
        visiting.add(name);
        const sub = walk(target.ir);
        visiting.delete(name);
        if (letScope.size === 0 && uncached === before) completedBindings.set(name, sub);
        return sub;
      }
      return node;
    }
    let out: Record<string, any> | null = null;
    for (const k in node) {
      if ((k === 'loc' || k === 'meta') && typeof node.kind === 'string') continue;
      const walked = walk(node[k]);
      if (walked === node[k]) continue;
      if (!out) { out = {}; for (const key in node) out[key] = node[key]; }
      out[k] = walked;
    }
    const result = out || node;
    const container = result.args?.[0];
    // Scalar selections remain visible to exact normalizers and mixture plans,
    // while the source tensor stays shared through the fixed-value channel.
    if (preserveFixed && result.kind === 'call' && !result.target
        && (result.op === 'get' || result.op === 'get0') && result.args.length >= 2
        && container?.kind === 'ref' && container.ns === 'self'
        && result.args.slice(1).every((arg: any) => arg.kind === 'lit' && typeof arg.value === 'number')) {
      const value = ctx.fixedValues.get(container.name);
      if (valueLib.isValue(value) && value.shape.length > 0) {
        resolveFixed ??= require('./fixed-eval.ts').makeResolver();
        const selected = resolveFixed({ ...result,
          args: [{ kind: 'lit', value }, ...result.args.slice(1)] });
        if (typeof selected === 'number') return { kind: 'lit', value: selected, loc: result.loc };
      }
    }
    return result.kind === 'call' ? foldLogProbability(result) : result;
  }
  if (letForm) {
    counting = true;
    const expanded = walk(ir);
    if (!reads.size) return expanded;
    counting = false;
    memo.clear();
    completedBindings.clear();
  }
  const root = walk(ir);
  return assigns.length ? { kind: 'call', op: 'let', assigns, body: root, loc: ir && ir.loc } : root;
}

// Measure ops and distributions whose arguments are value positions.
function _isMeasureNode(node: any, ctx: any): boolean {
  if (!node || node.kind !== 'call' || node.target) return false;
  const { DISTRIBUTIONS, MEASURE_OPS } = require('./builtins.ts');
  return DISTRIBUTIONS.has(node.op) || MEASURE_OPS.has(node.op)
    || !!require('./derivations.ts').LEAF_DISTRIBUTION_KINDS[node.op];
}

// `inlineBoundaryDerivations(…, {valueLets})` for a measure IR (a kernel
// body): measure nodes keep their structure and a ref to a measure binding is
// expanded as before, while each value-position subtree (a distribution
// parameter, an iid size, a weight expression) takes the let form, so
// sharing inside a parameter expression is evaluated once.
// A pure value expression: no measure, callable or law node anywhere in it,
// and no distribution named as a callee (`Normal.(m, 1)` is a measure).
function isPureValueIR(ir: any, ctx?: any): boolean {
  const { forEachIRChild } = require('./ir-walk.ts');
  const { DISTRIBUTIONS, FLATPDL_KERNEL_TAGS } = require('./builtins.ts');
  const { standardModuleBinding } = require('./standard-modules.ts');
  const { LEAF_DISTRIBUTION_KINDS } = require('./derivations.ts');
  const NOT_VALUE = new Set(['functionof', 'kernelof', 'lawof', 'draw', 'bijection']);
  const checked = new Map<any, boolean>();
  function isValue(n: any): boolean {
    if (!n || typeof n !== 'object') return true;
    if (checked.has(n)) return checked.get(n)!;
    // A qualified distribution head makes its broadcast a measure too.
    const distributionRef = n.kind === 'ref' && (n.ns === 'self'
      ? DISTRIBUTIONS.has(n.name) || LEAF_DISTRIBUTION_KINDS[n.name]
      : ctx?.bindings && FLATPDL_KERNEL_TAGS.has(n.name)
        && standardModuleBinding({ kind: 'call', target: n }, ctx.bindings, 'ir')?.kind === 'distribution');
    let ok = !distributionRef && !(n.kind === 'call' && (_isMeasureNode(n, ctx) || NOT_VALUE.has(n.op)));
    if (ok) forEachIRChild(n, (c: any) => { if (ok && !isValue(c)) ok = false; });
    checked.set(n, ok);
    return ok;
  }
  return isValue(ir);
}

// A literal (a negative one lowers to `neg(lit)`), a constant or a reference:
// a value whose copies cost nothing to evaluate, so it is never let-bound.
function isLeafIR(n: any): boolean {
  if (!n || typeof n !== 'object') return true;
  if (n.kind === 'lit' || n.kind === 'const' || n.kind === 'ref') return true;
  return n.kind === 'call' && n.op === 'neg' && n.args?.length === 1 && n.args[0]?.kind === 'lit';
}

// The keys mapIRChildren rewrites. Any other key (a pushforward's
// `bijection`) is inlined as a whole, from the node's plain form.
const _MAPPED_CHILD_KEYS = new Set(['callee', 'args', 'kwargs', 'fields', 'assigns', 'body',
  'branches', 'selector', 'logweights', 'loc', 'meta']);

function _valueLets(ir: any, boundarySet: Set<string>, ctx: any, plainMemo = new Map<any, any>()): any {
  const { mapIRChildren } = require('./ir-walk.ts');
  function structural(n: any, plain: any): any {
    // Keep a rewritten logweighted head and its log weight together.
    if (plain.op !== n.op) return plain;
    let out = mapIRChildren(n, rec);
    for (const k in n) {
      if (_MAPPED_CHILD_KEYS.has(k) || plain[k] === n[k]) continue;
      if (out === n) out = { ...n };
      out[k] = plain[k];
    }
    return out;
  }
  function rec(n: any): any {
    if (!n || typeof n !== 'object') return n;
    const params = identifierBoundParams(n);
    if (params && n.body) {
      const body = _valueLets(n.body, new Set([...boundarySet, ...params]), ctx);
      return body === n.body ? n : { ...n, body };
    }
    // Every child has already been expanded by its parent. The let-form
    // counting and binding passes still need their own per-position state.
    const plain = _inlineBoundary(n, boundarySet, ctx, false, plainMemo);
    if (n.kind === 'call' && _isMeasureNode(n, ctx)) return structural(n, plain);
    // A record of measures, or a broadcast of a distribution: its value
    // positions take the let form one by one. A `let` stays whole, so its
    // names keep their scope.
    if (!isPureValueIR(plain, ctx)) {
      // A function inlined by name keeps the let form in its body too.
      if (n.kind === 'ref' && plain !== n && plain?.kind === 'call' && plain.op === 'functionof') {
        const target = ctx?.bindings?.get?.(n.name);
        if (target?.ir?.kind === 'call' && target.ir.op === 'functionof') return rec(target.ir);
      }
      return n.kind === 'ref' || (n.kind === 'call' && n.op === 'let') ? plain : structural(n, plain);
    }
    return inlineBoundaryDerivations(n, boundarySet, ctx, { letForm: true });
  }
  return rec(ir);
}

function prepareDensityRefs(ir: any, ctx: any, label: string) {
  const refs = orchestrator.collectSelfRefs(ir);
  // Reified-kernel boundary inputs are FED by the caller (the prior's atoms
  // in bayesupdate, the integration variable in kchain), per the spec
  // lowering — never re-materialised via getMeasure (audit §3 / H1). The ONE
  // feeding channel is the CLM contract (clm.feedInputs → ctx._extraRefArrays):
  // matClm threads the fed boundary columns through `ctx._extraRefArrays`, the
  // overlay `collectRefArrays` already honours (above). Honour it here too so
  // the density / evaluate ref-prep reached from a CLM-fed child ctx (the
  // Smell A materialiser merge) conditions on the FED prior, not a
  // re-materialised like-named binding (audit §3): skip getMeasure for a
  // supplied ref, then overlay the columns at the end. (A per-call
  // `boundRefArrays` parameter was the pre-CLM legacy boundary channel; it
  // ended with zero callers once every feeder routed through feedInputs and
  // was deleted in the Phase-6 cleanup.)
  const extra = ctx && ctx._extraRefArrays && typeof ctx._extraRefArrays === 'object'
    ? ctx._extraRefArrays : null;
  // Bijection bindings reachable from `ir` carry their registry
  // parameters (affine's mu/cov → {b, L} paramIRs) in a side-channel on
  // `binding.bijection`, NOT in the walked IR tree — so collectSelfRefs
  // can't see them, and the bijection binding itself is skipped below as
  // function-like. The density walker's registry fast path (walkPushfwd)
  // evaluates those paramIRs and needs their upstream refs in the eval
  // env. Without this, a lifted MvNormal whose cov/mu is a NAMED REF
  // (e.g. `cov = sigma` where `sigma = rowstack(...)`, enabled by the
  // 5f-1 gate widening) throws "unbound self reference 'sigma'" at
  // density time. Gather those refs so they flow into fixedEnv /
  // perAtom alongside the rest. (The sample side avoids this because
  // matPushfwd resolves paramIRs on the main thread via
  // resolveIRToValue, which has the binding map.)
  const paramIRRefs = new Set<string>();   // refs sourced from bijection paramIRs
  for (const n of Array.from(refs)) {
    const b = ctx.bindings && ctx.bindings.get(n);
    if (b && b.bijection && b.bijection.paramIRs) {
      for (const k of Object.keys(b.bijection.paramIRs)) {
        for (const r of orchestrator.collectSelfRefs(b.bijection.paramIRs[k])) {
          refs.add(r);
          paramIRRefs.add(r);
        }
      }
    }
  }
  // 5f-2 / adversarial-verify Issue 2: a per-atom (stochastic) ref
  // sourced from a bijection's paramIRs means a marginal density of a
  // hierarchical pushfwd (per-atom mean/scale) — a Monte Carlo estimate
  // the closed-form single-observation density walker can't compute.
  // Detect it HERE and emit the actionable deferred diagnostic, rather
  // than letting the composite param measure crash `measureToRefValue`
  // below with a confusing "neither .value nor .samples". (Sampling such
  // models works via matPushfwd; only the closed-form density defers.)
  for (const n of paramIRRefs) {
    const isFixed = !!(ctx.fixedValues && ctx.fixedValues.has(n));
    const isBinding = !!(ctx.bindings && ctx.bindings.has(n));
    if (isBinding && !isFixed
        && !isFunctionLikeBinding(ctx.bindings.get(n))) {
      throw new Error(label + ": pushfwd bijection has an atom-dependent "
        + "registry param (per-atom mean/scale via '" + n + "'); the "
        + "marginal density of a hierarchical pushfwd is a Monte Carlo "
        + "estimate not supported on the closed-form path (deferred — "
        + "sampling such models works via matPushfwd)");
    }
  }
  const perAtomNames: string[] = [];
  const fixedEnv: Record<string, any> = {};
  refs.forEach((n: any) => {
    // Boundary inputs the caller fed (the CLM overlay) take precedence over
    // any like-named module binding — do NOT getMeasure them (that is the
    // conflation bug).
    if (extra && extra[n] != null) return;
    // Phase-4 safety net (audit §3 #3): a DECLARED boundary input the
    // feed did not cover must fail loud — getMeasure would silently
    // re-materialise the like-named module binding (conflation class).
    if (ctx && ctx._boundaryNames && ctx._boundaryNames.has(n)) {
      throw new Error(label + ": '" + n + "' is a declared reified-boundary "
        + 'input but no fed column covers it — boundary inputs are fed by '
        + 'the caller (spec §04), never re-materialised via getMeasure '
        + '(audit §3); this is a feed gap in the enclosing materialiser');
    }
    if (isFunctionLikeBinding(ctx.bindings && ctx.bindings.get(n))) return;
    const isBinding = !!(ctx.bindings && ctx.bindings.has(n));
    const isFixed   = !!(ctx.fixedValues && ctx.fixedValues.has(n));
    if (!isBinding && !isFixed) return;
    if (isFixed) {
      fixedEnv[n] = ctx.fixedValues.get(n);
      return;
    }
    perAtomNames.push(n);
  });
  return Promise.all(perAtomNames.map(ctx.getMeasure)).then((measures: any[]) => {
    const refArrays: Record<string, any> = {};
    for (let i = 0; i < perAtomNames.length; i++) {
      refArrays[perAtomNames[i]] =
        measureToRefValue(measures[i], perAtomNames[i], label);
    }
    if (extra) for (const k in extra) { if (extra[k] != null) refArrays[k] = extra[k]; }
    return { refArrays, fixedEnv, perAtomNames, parents: measures };
  });
}

/**
 * Pure / synchronous classifier sibling of `prepareDensityRefs` for the
 * profile-plot path. Returns the names of value-typed, random-phase
 * self-refs whose materialised parent measure the caller should fetch
 * to construct a single representative value for `fixedEnv`.
 *
 * The viewer's profile-plot path (`render-profile.ts`) needs the same
 * filtering as `prepareDensityRefs` — drop function-like bindings, drop
 * built-in distribution names and other unbound refs, drop fixed-phase
 * refs — but NOT the async per-atom measure-fetch. (Demand-driven, §17.1:
 * fixed-phase refs are no longer pre-loaded by a bulk setEnv push;
 * render-profile now pushes THIS profile body's own fixed refs to the
 * worker session env on demand before the profileN call. The filter
 * logic here is unchanged — still correct, just for that new reason.)
 * `profileN` doesn't accept refArrays;
 * non-swept random-phase parents need a single first-cut value, not a
 * per-atom slice.
 *
 * Centralising the classification here keeps the filter rules in one
 * place. Without this, render-profile.ts duplicated the loop by hand
 * and got it wrong: feeding built-in names through `tryGetMeasure`,
 * and clobbering fixed-phase array values (`x_data = [...]`) with the
 * `samples[0]` of a materialised constant-atom measure.
 */
function classifyProfileSelfRefs(
  ir: any, bindings: any, fixedValues: any
): { perAtomNames: string[] } {
  const refs = orchestrator.collectSelfRefs(ir);
  const perAtomNames: string[] = [];
  refs.forEach((n: any) => {
    if (isFunctionLikeBinding(bindings && bindings.get(n))) return;
    if (fixedValues && fixedValues.has(n)) return;
    if (!bindings || !bindings.has(n)) return;
    perAtomNames.push(n);
  });
  return { perAtomNames };
}

/**
 * Push a `fixedEnv` map onto the worker session env via setEnv merge.
 * Returns a Promise that resolves once the merge has been applied;
 * companion to prepareDensityRefs. Empty maps short-circuit.
 *
 * Single responsibility: this helper covers ONLY fixed-phase
 * pre-evaluated bindings (the `fixedValues` channel). The module
 * registry is pushed separately via `pushModuleRegistry(ctx)` —
 * see that helper for the rationale.
 */
function pushFixedEnv(ctx: any, fixedEnv: Record<string, any>) {
  for (const _k in fixedEnv) {
    return ctx.sendWorker({ type: 'setEnv', env: fixedEnv, merge: true });
  }
  return Promise.resolve();
}

/**
 * Push `ctx.moduleRegistry` (alias → {stdName, stdCompat}) onto the
 * worker session env as `__moduleRegistry`, idempotent per ctx.
 *
 * Cross-module call dispatch (sampler.ts `_evaluateStandardModuleCall`)
 * reads `env.__moduleRegistry` to resolve `(call target=({ns:
 * <alias>, name: X}) ...)` to the standard-modules.ts registry's
 * descriptor. The push happens ONCE per materialiser ctx — guarded
 * by a `_moduleRegistryPushed` flag on the ctx itself so repeated
 * calls short-circuit. Hosts that maintain their own setEnv plumbing
 * (the viewer's `rebuildDerivations`) push it directly; this helper
 * covers tests and any path that materialises through `matSession`-
 * style entry points.
 *
 * Empty registries short-circuit. Idempotent: safe to call from
 * every materialiser entry point as a defensive precondition.
 */
function pushModuleRegistry(ctx: any) {
  if (!ctx || !ctx.moduleRegistry || ctx._moduleRegistryPushed) {
    return Promise.resolve();
  }
  const reg = ctx.moduleRegistry;
  // Empty registry → nothing to push.
  let empty = true;
  for (const _k in reg) { empty = false; break; }
  if (empty) {
    ctx._moduleRegistryPushed = true;
    return Promise.resolve();
  }
  ctx._moduleRegistryPushed = true;
  return ctx.sendWorker({
    type: 'setEnv',
    env: { __moduleRegistry: reg },
    merge: true,
  });
}

const FIXED_ATOM = Symbol('fixedAtom');

/** Turn fixed display storage into a law's whole atoms before measure algebra. */
function materialiseFixedAtoms(m: any): any {
  const fixed = m && m[FIXED_ATOM];
  if (!fixed) return m;
  // Fixed table measures already retain one whole table and its columns.
  if (fixed.value && fixed.value.__table__) return m;
  const extras = { logWeights: m.logWeights, logTotalmass: m.logTotalmass, n_eff: m.n_eff };
  if (m.rank0 && m.samples.length === fixed.count) {
    const value = m.imag ? valueLib.complexValue(m.samples, m.imag, [fixed.count])
      : valueLib.batchedScalar(m.samples);
    return measureFromValue(value, extras);
  }
  return measureFromAtoms(new Array(fixed.count).fill(fixed.value), extras);
}

/**
 * Convert a JS value (from the orchestrator's fixedValues map) to a
 * Measure record. Scalars broadcast across N atoms; numeric arrays
 * are flat samples; records and tuples recurse field-/element-wise.
 * Returns null for shapes we can't surface (rngstate, opaque
 * objects); the caller falls through to derivation-based dispatch.
 */
function fixedValueToMeasure(v: any, sampleCount: any): any {
  const measure = fixedValueToMeasureImpl(v, sampleCount);
  // §03 fixed record fields keep their whole value across atoms. The
  // display adapter's flattened samples cannot encode that distinction.
  if (measure) {
    measure[FIXED_ATOM] = { value: v, count: sampleCount };
    measure.n_eff = sampleCount;
  }
  return measure;
}

function fixedValueToMeasureImpl(v: any, sampleCount: any): any {
  // A record can mix sampled values with fixed string or Boolean call arguments.
  if (typeof v === 'string' || typeof v === 'boolean') {
    return measureFromAtoms(new Array(sampleCount).fill(v));
  }
  // A rank-0 Value is a scalar (spec §03 has no rank-0 array): a row-vector
  // times column-vector product, or `trace`, returns one. Read it as one, so
  // it is not surfaced as a one-element vector.
  if (valueLib.isValue(v) && v.shape.length === 0) {
    if (v.im instanceof Float64Array) return fixedValueToMeasure({ re: v.data[0], im: v.im[0] }, sampleCount);
    return fixedValueToMeasure(v.data[0], sampleCount);
  }
  // ±Infinity is a legitimate deterministic scalar — a log-density outside a
  // truncate's support is log 0 = −∞, which the determiniser emits as the
  // else-branch of `ifelse(in(v, S), density, neg(inf))`. Accept any number
  // except NaN (NaN signals an actual numeric error, not a value); rejecting
  // ±inf here dropped the measure and surfaced as a spurious "no derivation".
  if (typeof v === 'number' && !Number.isNaN(v)) {
    // engine-concepts §20.2 / TODO Phase 1: a fixed-phase scalar is a
    // rank-0 Value (`{shape: [], data: Float64Array([v])}`); broadcasting
    // against atom-batched operands happens lazily in valueOps via
    // stride-0 reads on the rank-0 side. The canonical `.value` field
    // is what consumers should read; `.samples` is kept as a length-N
    // buffer transitionally so legacy histogram / viewer / per-atom
    // consumers continue to see the broadcast form until they migrate
    // to `valueOf(m)` reads.
    const arr = new Float64Array(sampleCount);
    arr.fill(v);
    const m = scalarMeasureN(arr,
      { logWeights: null, logTotalmass: 0, n_eff: sampleCount });
    m.value = valueLib.scalar(v);
    m.rank0 = true;
    return m;
  }
  // Shape-explicit Value (e.g. produced by `eye(n)`, `diagmat`,
  // transpose / lower_cholesky chains). A fixed-phase Value is ONE
  // value, not an atom-batched measure: shape=[3, 3] means "a single
  // 3x3 matrix", not "3 atoms of 3-vector". Flatten to a 1D scalar
  // measure (length = prod(shape)) so the viewer's array-mode step
  // plot renders the values. A proper rank-2+ heatmap renderer would
  // preserve the matrix structure visually — tracked as a follow-up.
  if (valueLib.isValue(v)) {
    // Logical entries: a transposed matrix keeps its storage order under a
    // view tag, and the flat samples below carry no tag.
    const dense = valueLib._logicalDense(v);
    const flat = dense.data instanceof Float64Array
      ? dense.data
      : Float64Array.from(dense.data);
    // A complex Value keeps its imaginary part: the flat measure is complex too
    // (`dtype`, `imag`), so a consumer sees both parts. A real-only copy showed
    // the real part of `M * 1i` as a matrix of zeros.
    const m: any = dense.im instanceof Float64Array
      ? measureFromValue(valueLib.complexValue(flat, dense.im, [flat.length]),
        { logWeights: null, logTotalmass: 0, n_eff: flat.length })
      : scalarMeasureN(flat, { logWeights: null, logTotalmass: 0, n_eff: flat.length });
    // Set `intrinsicShape` (the viewer's matrix-mode trigger) ONLY for
    // true matrices / tensors, NOT for nested-vector values. Spec §03:
    // a vec-of-vec is not a matrix; the viewer must not render it as
    // a heatmap. The user-facing type system already routes vec-of-vec
    // to the array-mode step plot via `inferredType.kind === 'array'`
    // with rank-1 elem-array; this is the runtime defense-in-depth.
    if (dense.shape.length >= 2 && !valueLib.isNestedVectorValue(dense)) {
      m.intrinsicShape = dense.shape.slice();
    }
    return m;
  }
  // Complex scalars have the same rank-zero/legacy-samples convention as
  // real scalars above; a one-element vector would imply one atom instead.
  if (v && typeof v === 'object'
      && typeof v.re === 'number' && typeof v.im === 'number'
      && Object.keys(v).length === 2) {
    const re = new Float64Array(sampleCount).fill(v.re);
    const im = new Float64Array(sampleCount).fill(v.im);
    const m = measureFromValue(valueLib.complexValue(re, im, [sampleCount]),
      { logWeights: null, logTotalmass: 0, n_eff: sampleCount });
    m.value = valueLib.complexValue([v.re], [v.im], []);
    m.rank0 = true;
    return m;
  }
  if (v instanceof Float64Array || v instanceof Int32Array || v instanceof Uint8Array) {
    const samples = Float64Array.from(v);
    return scalarMeasureN(samples,
      { logWeights: null, logTotalmass: 0, n_eff: samples.length });
  }
  if (Array.isArray(v)) {
    let allScalar = v.length > 0;
    for (let i = 0; allScalar && i < v.length; i++) {
      const t = typeof v[i];
      if (t === 'boolean') continue;
      if (t !== 'number' || Number.isNaN(v[i])) allScalar = false;
    }
    if (allScalar) {
      const samples = new Float64Array(v.length);
      for (let i = 0; i < v.length; i++) {
        samples[i] = v[i] === true ? 1 : v[i] === false ? 0 : v[i];
      }
      return scalarMeasureN(samples,
        { logWeights: null, logTotalmass: 0, n_eff: samples.length });
    }
    // Per spec §03: nested JS array reaching this branch is genuinely
    // vector-of-vectors. Recurse element-wise into the elems tuple.
    const elems = new Array(v.length);
    for (let ei = 0; ei < v.length; ei++) elems[ei] = fixedValueToMeasure(v[ei], sampleCount);
    return { elems: elems, logTotalmass: 0, n_eff: sampleCount };
  }
  // §03: a table is a value of its own, not a record of its internal
  // `columns` and `nrows`. Its law is the point mass at it (§06 Dirac): the
  // atom-independent table measure an iid of a record measure builds, whose
  // fields are the table's own columns.
  if (v && v.__table__ === true) {
    const fields: any = {};
    for (const k of Object.keys(v.columns)) {
      const sub = fixedValueToMeasure(v.columns[k], sampleCount);
      if (sub) fields[k] = sub;
    }
    return {
      shape: 'table', __table__: true, columns: v.columns, nrows: v.nrows,
      fields, value: v, logTotalmass: 0, n_eff: sampleCount,
    };
  }
  if (v && typeof v === 'object') {
    if (v.key && Array.isArray(v.key) && v.counter) return null;   // rngstate
    const fields: any = {};
    let anyOk = false;
    for (const k in v) {
      if (!Object.prototype.hasOwnProperty.call(v, k)) continue;
      const sub = fixedValueToMeasure(v[k], sampleCount);
      if (sub) { fields[k] = sub; anyOk = true; }
    }
    if (anyOk) return { fields: fields, logTotalmass: 0, n_eff: sampleCount };
  }
  return null;
}

/**
 * Top-level N for any Measure record, regardless of shape — top-level
 * `samples` for scalar measures, the first field's length for records,
 * the first element's length for tuples, 0 for empty. Used by per-kind
 * handlers that need to allocate a sibling array of the same length.
 */
function measureN(m: any): number {
  if (!m) return 0;
  if (m[FIXED_ATOM]) return m[FIXED_ATOM].count;
  if (m.value?.__table__) return 1;
  if (m.samples) {
    // Atom count = leading (atom) axis, NOT the flattened sample buffer:
    // a vector-atom leaf stores N*prod(dims) scalars with the per-atom
    // shape in `m.dims` (mirrors valueOf below). Dividing by prod(dims)
    // recovers N. Without this, a record whose FIRST field is a vector
    // atom (e.g. `theta ~ iid(Normal, K)` with no scalar field ahead of
    // it) reported N*K atoms — over-sizing every downstream per-atom array
    // (bayesupdate logWeights got N*K entries, N*(K-1) of them NaN, so
    // logTotalmass / n_eff came out NaN).
    const per = m.dims && m.dims.length
      ? m.dims.reduce((a: any, b: any) => a * b, 1) : 1;
    return per > 1 ? (m.samples.length / per) | 0 : m.samples.length;
  }
  if (m.fields) {
    const k = Object.keys(m.fields)[0];
    if (k != null) return measureN(m.fields[k]);
  }
  if (m.elems && m.elems.length > 0) return measureN(m.elems[0]);
  return 0;
}

/**
 * Return a Value view of a scalar-leaf measure. The Value's `data`
 * SHARES STORAGE with `m.samples` — no copy. Shape is computed from
 * the `.dims` suffix:
 *
 *   m.dims = undefined         → shape = [N]            (scalar atoms)
 *   m.dims = [k]               → shape = [N, k]         (k-vector atoms)
 *   m.dims = [m, n]            → shape = [N, m, n]      (matrix atoms)
 *
 * Returns `null` for measures without a top-level `.samples` field
 * (records / tuples — call `valueOf` on a field or element of those
 * instead). Prefers a pre-populated `m.value` if present.
 */
function valueOf(m: any) {
  if (!m) return null;
  if (m.value != null) return m.value;
  if (!m.samples) return null;
  const N = m.samples.length / (m.dims ? m.dims.reduce((a: any, b: any) => a * b, 1) : 1);
  const shape = m.dims ? [N | 0].concat(m.dims) : [m.samples.length];
  return { shape: shape, data: m.samples };
}

/**
 * Convenience: build a scalar-atom Measure from a Float64Array of
 * per-atom samples plus the metadata fields.
 */
function scalarMeasureN(samples: any, extras: any) {
  return measureFromValue(valueLib.batchedScalar(samples), extras);
}

/**
 * Build a Measure record from a Value plus the measure-metadata fields.
 * `v.data` becomes both `.samples` (legacy view) and `.value.data`
 * (shared storage; no copy).
 *
 *   measureFromValue({shape: [N], data: …})           → scalar-atom Measure
 *   measureFromValue({shape: [N, k], data: …})        → k-vector-atom Measure
 *   measureFromValue({shape: [N, m, n], data: …})     → matrix-atom Measure
 */
function measureFromValue(v: any, extras: any) {
  if (!valueLib.isValue(v)) {
    throw new Error('measureFromValue: argument is not a Value');
  }
  if (v.shape.length === 0) {
    throw new Error(
      'measureFromValue: scalar Value (shape=[]) has no atom axis; ' +
      'wrap into a batched scalar (shape=[N]) first');
  }
  // Every measure's batch carries its atom level (valueLib.batchOf).
  v = valueLib.withBatchLevel(v);
  const N = v.shape[0];
  const dims = v.shape.length > 1 ? v.shape.slice(1) : undefined;
  extras = extras || {};
  const m: any = {
    samples:      v.data,
    value:        v,
    logWeights:   extras.logWeights != null ? extras.logWeights : null,
    // `null` is a DELIBERATE uncertified mass and must survive; only an
    // absent field means 0.
    logTotalmass: extras.logTotalmass !== undefined ? extras.logTotalmass : 0,
    n_eff:        extras.n_eff != null ? extras.n_eff : N,
  };
  if (dims) {
    m.dims = dims;
    m.shape = 'array';
  }
  if (valueLib.isComplexValue(v)) {
    m.imag = v.im;
    m.dtype = 'complex';
  }
  return m;
}

/**
 * Build a Measure from a worker `evaluateN` reply, transparently
 * handling the real / complex and scalar-atom / vector-atom cases.
 */
function measureFromReply(reply: any, count: any, extras: any) {
  if (Array.isArray(reply.samples)) return measureFromAtoms(reply.samples, extras);
  const dims = reply.dims;
  const shape = dims ? [count | 0].concat(dims) : [reply.samples.length];
  const v = reply.imag
    ? valueLib.complexValue(reply.samples, reply.imag, shape)
    : { shape: shape, data: reply.samples };
  if (Array.isArray(reply.levels)) valueLib.setLevels(v, reply.levels);
  return measureFromValue(v, extras);
}

/** §06 Dirac samples whole atoms. Pack numeric cells with their intrinsic
 * shape, expose record fields, and retain other variates as per-atom values
 * for the evaluator (strings, tables and heterogeneous arrays are not f64).
 */
function measureFromAtoms(atoms: any[], extras: any = {}) {
  const cells = atoms.map(v => {
    if (valueLib.isValue(v)) {
      // A transposed vector is an oriented cell, not a matrix view that
      // can be replaced by a dense column vector (§03/§07).
      return v.shape.length === 1 && valueLib.isTransposeView(v) ? v : valueLib._logicalDense(v);
    }
    if (v && typeof v.re === 'number' && typeof v.im === 'number'
        && Object.keys(v).length === 2) return valueLib.asValue(v);
    return v;
  });
  const packed = require('./broadcast-shape.ts').tryStackBroadcastCells(cells, [atoms.length]);
  if (packed) {
    return measureFromValue(valueLib.batchOf(packed, valueLib.cellLevelsOf(cells[0])), extras);
  }
  const first = atoms[0];
  if (first && typeof first === 'object' && !Array.isArray(first)
      && !ArrayBuffer.isView(first) && !valueLib.isValue(first) && !first.__table__) {
    const fields: any = {};
    for (const key of Object.keys(first)) {
      fields[key] = measureFromAtoms(atoms.map(v => v[key]));
    }
    return Object.assign(empirical.recordMeasure(fields, extras.logWeights),
      { value: atoms, logTotalmass: 0, n_eff: atoms.length }, extras);
  }
  return { samples: atoms, value: atoms, logWeights: null,
    logTotalmass: 0, n_eff: atoms.length, ...extras };
}

/**
 * Map a structural set descriptor (orchestrator.parseSetIR shape) to numeric
 * bounds with endpoint openness. Returns null for set kinds the materialiser
 * doesn't yet support (booleans).
 */
function setBoundsForMat(setDescr: any) {
  return require('./ir-shared.ts').scalarSetBounds(setDescr);
}

/**
 * Resolve a function binding (fn / functionof / kernelof / bijection)
 * to its callable body + single-param name. Bijection bindings carry
 * their `f` component in `binding.bijection.fName`; we follow that ref
 * to the actual function binding's body. Returns { body, paramName }
 * or null when the binding isn't function-shaped.
 */
// Per-atom parameter-shape access for broadcast(K|Dist, …) and
// related N-atom × K-element materialiser paths.
//
// The shape contract in the engine's batched scalar/array storage
// (§2.1 leading-axis batch) admits four input shapes for a kernel
// parameter that's broadcast over K elements with N atoms each:
//
//   scalar             — same value at every (i, j)
//   shape=[K]          — varies along j (K elements), constant in i
//   shape=[N]          — varies along i (N atoms), constant in j
//   shape=[N, K]       — varies along both, atom-major row-major
//
// `elemScalarAtJ(v, j, N)` returns the value at element index j
// (the K-axis). Used when a parameter is atom-independent and the
// per-element scalar is enough to drive a single worker `sampleN`
// call. Size-1 axes broadcast by repetition.
//
// `perAtomColumnAtJ(v, j, N)` returns a length-N Float64Array
// holding the per-atom column at element index j. Used when a
// parameter genuinely varies per atom and needs to flow through
// the worker as a `refArrays` entry. Throws if the shape isn't
// one of the four supported above.
//
// These utilities used to live as closures inside `matKernelBroadcast`
// (mat-broadcast.ts); pulled here so other per-atom materialiser
// paths can share them and so the param-shape contract is in one
// documented place.
function elemScalarAtJ(v: any, j: number, _N: number): number {
  if (typeof v === 'number') return v;
  if (typeof v === 'boolean') return v ? 1 : 0;
  if (valueLib.isValue(v)) {
    const shape = v.shape;
    if (shape.length === 0) return v.data[0];
    if (shape.length === 1) {
      return v.data[shape[0] === 1 ? 0 : j];
    }
    // rank-≥2 atom-independent value (e.g. [G, K] or [d1, d2, …] grid):
    // the flat row-major element at index j. Mirrors collectionAxesOf
    // (which returns the full shape as collection axes for atom-indep vals).
    if (shape.length >= 2) {
      return v.data[j];
    }
  }
  if (v && v.BYTES_PER_ELEMENT !== undefined
      && typeof v.length === 'number') {
    return v[v.length === 1 ? 0 : j];
  }
  if (Array.isArray(v)) return +v[v.length === 1 ? 0 : j];
  throw new Error('broadcast: cannot scalarise atom-indep value at j=' + j);
}

function perAtomColumnAtJ(v: any, j: number, N: number): Float64Array {
  const col = new Float64Array(N);
  if (valueLib.isValue(v)) {
    const shape = v.shape;
    const data = v.data;
    if (valueLib.isAtomBatched(v, N) && shape.length === 1) {
      col.set(data);
    } else if (valueLib.isAtomBatched(v, N) && shape.length >= 2) {
      // [N, d1, …, dk] — atom-batched multi-axis param. Flatten trailing
      // (collection) axes into a single per-atom stride; flat row-major
      // cell offset `j` indexes into the trailing product.
      let stride = 1;
      for (let a = 1; a < shape.length; a++) stride *= shape[a];
      const off = stride === 1 ? 0 : j;
      for (let i = 0; i < N; i++) col[i] = data[i * stride + off];
    } else {
      throw new Error('broadcast: unexpected per-atom shape '
        + JSON.stringify(shape));
    }
  } else if (v && v.BYTES_PER_ELEMENT !== undefined && v.length === N) {
    col.set(v);
  } else {
    throw new Error('broadcast: per-atom param has unexpected type '
      + (typeof v));
  }
  return col;
}

// Phase 4.1 extension — per-atom slice at cell (j, r) for the
// vector-per-cell broadcast shape contract.
//
// In matKernelBroadcast's iid-composite path, a broadcast arg may
// itself be rank-2 atom-indep `[K, D]` (e.g. `x_per_group` in the
// random-intercepts regression) or rank-3 atom-batched `[N, K, D]`.
// The K axis is the outer kernel-broadcast cell axis; the D axis is
// the INNER iid axis (matches the composite kernel body's `iid(M, n)`
// count). Iterating (j, r) reduces such a value to a per-atom scalar.
//
// `elemScalarAtJR` returns the atom-indep scalar at (j, r). Handles
// scalar / [K] / [K, D]; size-1 axes broadcast by repetition.
//
// `perAtomColumnAtJR` returns the per-atom column at (j, r). Handles
// atom-batched [N] / [N, K] / [N, K, D]; size-1 inner axes broadcast.
function elemScalarAtJR(
  v: any, j: number, r: number, _N: number,
): number {
  if (typeof v === 'number') return v;
  if (typeof v === 'boolean') return v ? 1 : 0;
  if (valueLib.isValue(v)) {
    const shape = v.shape;
    if (shape.length === 0) return v.data[0];
    if (shape.length === 1) {
      // [K] axis only; index j (size-1 broadcasts).
      return v.data[shape[0] === 1 ? 0 : j];
    }
    if (shape.length === 2) {
      // [K, D] atom-indep, row-major.
      const K = shape[0], D = shape[1];
      const jj = K === 1 ? 0 : j;
      const rr = D === 1 ? 0 : r;
      return v.data[jj * D + rr];
    }
  }
  if (v && v.BYTES_PER_ELEMENT !== undefined
      && typeof v.length === 'number') {
    return v[v.length === 1 ? 0 : j];
  }
  if (Array.isArray(v)) return +v[v.length === 1 ? 0 : j];
  throw new Error('broadcast: cannot scalarise atom-indep value at (j='
    + j + ',r=' + r + ')');
}

function perAtomColumnAtJR(
  v: any, j: number, r: number, N: number,
): Float64Array {
  const col = new Float64Array(N);
  if (valueLib.isValue(v)) {
    const shape = v.shape;
    const data = v.data;
    if (valueLib.isAtomBatched(v, N) && shape.length === 1) {
      // [N] — atom-batched scalar; same per-atom for all (j, r).
      col.set(data);
    } else if (valueLib.isAtomBatched(v, N) && shape.length === 2) {
      // [N, K] — atom-batched scalar-per-cell; index j.
      const K = shape[1];
      const off = K === 1 ? 0 : j;
      for (let i = 0; i < N; i++) col[i] = data[i * K + off];
    } else if (valueLib.isAtomBatched(v, N) && shape.length === 3) {
      // [N, K, D] — atom-batched vector-per-cell; index (j, r).
      const K = shape[1], D = shape[2];
      const jj = K === 1 ? 0 : j;
      const rr = D === 1 ? 0 : r;
      const stride2 = K * D;
      for (let i = 0; i < N; i++) col[i] = data[i * stride2 + jj * D + rr];
    } else {
      throw new Error('broadcast: unexpected per-atom shape '
        + JSON.stringify(shape) + ' at (j=' + j + ',r=' + r + ')');
    }
  } else if (v && v.BYTES_PER_ELEMENT !== undefined && v.length === N) {
    col.set(v);
  } else {
    throw new Error('broadcast: per-atom param has unexpected type '
      + (typeof v) + ' at (j=' + j + ',r=' + r + ')');
  }
  return col;
}

// Broadcast (grid) axes of a resolved arg: its value shape with the leading
// atom batch axis removed when atom-batched, [] for a scalar. Returns null for
// a non-numeric/uninterpretable value. Arbitrary rank (spec §04 N-D grids).
// NOTE: for a SCALAR-output distribution every non-atom axis is a grid axis.
// Vector-PARAM dists (MvNormal mu, Dirichlet alpha) would carry a trailing
// EVENT axis that is NOT a grid axis — out of scope for v1 (see plan Scope).
function collectionAxesOf(v: any, N: number, usesAtom: boolean): number[] | null {
  if (typeof v === 'number' || typeof v === 'boolean') return [];
  // §03 tables have one collection axis. Row extraction keeps each field whole.
  if (v?.__table__ === true) return [v.nrows];
  // Structured table samples travel as one table object per atom.
  if (usesAtom && Array.isArray(v) && v.length === N && v[0]?.__table__ === true) {
    return [v[0].nrows];
  }
  let shape: number[];
  if (valueLib.isValue(v)) shape = v.shape;
  else if (v && v.BYTES_PER_ELEMENT !== undefined && typeof v.length === 'number') shape = [v.length];
  else if (Array.isArray(v)) shape = [v.length];
  else return null;
  if (shape.length === 0) return [];
  const atomBatched = usesAtom && valueLib.isAtomBatched(v, N);
  return atomBatched ? shape.slice(1) : shape.slice();
}

// Classify a broadcast-arg or param Value's shape relative to atom N
// AND a known set of atom-batched ref names. Returns one of:
//
//   { kind: 'scalar' }                  — rank-0 / number / boolean
//   { kind: 'K',   K }                  — atom-indep, rank-1 [K]
//   { kind: 'KD',  K, D }               — atom-indep, rank-2 [K, D]
//   { kind: 'N' }                       — atom-batched scalar [N]
//   { kind: 'NK',  K }                  — atom-batched scalar-per-cell [N, K]
//   { kind: 'NKD', K, D }               — atom-batched vec-per-cell [N, K, D]
//
// `usesAtom` is the disambiguator for rank-1 [N]: a stand-alone
// length-N vector that DOESN'T reference any atom-batched ref is
// treated as `K = N` (a real length-N collection arg), not as
// `kind: 'N'`. Mirrors mat-broadcast's existing per-param classifier.
function classifyBroadcastArg(
  v: any, N: number, usesAtom: boolean,
): { kind: string; K?: number; D?: number } {
  if (typeof v === 'number' || typeof v === 'boolean') return { kind: 'scalar' };
  if (valueLib.isValue(v)) {
    const shape = v.shape;
    if (shape.length === 0) return { kind: 'scalar' };
    if (shape.length === 1) {
      if (usesAtom && valueLib.isAtomBatched(v, N)) return { kind: 'N' };
      return { kind: 'K', K: shape[0] };
    }
    if (shape.length === 2) {
      if (valueLib.isAtomBatched(v, N)) return { kind: 'NK', K: shape[1] };
      return { kind: 'KD', K: shape[0], D: shape[1] };
    }
    if (shape.length === 3) {
      if (valueLib.isAtomBatched(v, N)) {
        return { kind: 'NKD', K: shape[1], D: shape[2] };
      }
    }
    return { kind: 'unsupported' };
  }
  if (v && v.BYTES_PER_ELEMENT !== undefined
      && typeof v.length === 'number') {
    if (usesAtom && v.length === N) return { kind: 'N' };
    return { kind: 'K', K: v.length };
  }
  if (Array.isArray(v)) return { kind: 'K', K: v.length };
  return { kind: 'unsupported' };
}

function resolveFnBody(binding: any, bindings: any): any {
  if (!binding) return null;
  if (binding.type === 'bijection') {
    if (!binding.bijection || !binding.bijection.fName) return null;
    const fwd = bindings.get(binding.bijection.fName);
    return resolveFnBody(fwd, bindings);
  }
  if (binding.type !== 'fn' && binding.type !== 'functionof'
      && binding.type !== 'kernelof') {
    return null;
  }
  if (!binding.ir || binding.ir.kind !== 'call'
      || binding.ir.op !== 'functionof' || !binding.ir.body) {
    return null;
  }
  const params = binding.ir.params || [];
  if (params.length === 0) return null;
  // `paramName` is the single-param convenience (the common case);
  // `params` carries the full list for multi-input callables — the
  // caller decides how to bind them (matPushfwd auto-splats a record
  // base by field name, spec §04).
  return { body: binding.ir.body, paramName: params[0], params,
    paramKwargs: binding.ir.paramKwargs, orderedInputs: binding.ir.orderedInputs };
}

/** §06. Aliases and normalization preserve the sampling target. Density
 * queries also need to know whether to divide by the terminal mass. */
function peelAliasNormalize(name: string, derivations: any) {
  const path = new Set<string>();
  let terminal = derivations[name], normalized = false;
  while ((terminal?.kind === 'alias' || terminal?.kind === 'normalize') && !path.has(terminal.from)) {
    normalized ||= terminal.kind === 'normalize';
    name = terminal.from;
    path.add(name);
    terminal = derivations[name];
  }
  return { name, terminal, normalized, path };
}

// =====================================================================
// Uncertified mass (`logTotalmass === null`)
// =====================================================================
//
// A measure's `logTotalmass` is a number, absent (meaning 0, mass 1), or
// NULL — which means the engine could not certify the mass at all. Null is
// NOT zero: reading it as 0 answers `totalmass` with a confident 1, which is
// a WRONG scalar rather than a missing one (`matIid`'s composite product mass
// is the case that produces it).
//
// So every reader that DERIVES one measure's mass from another goes through
// these two helpers. `massOf` distinguishes "absent, so 0" from "null, so
// unknown"; `addMass` keeps a sum unknown as soon as one term is. A reader
// that needs a plain number for SAMPLING must not consult the mass at all.
// Only `mat-density.matTotalmass` turns the unknown into a refusal, so an
// uncertified mass costs the mass query and nothing else.

/** A parent's log mass for deriving another measure's: null = uncertified. */
function massOf(m: any): number | null {
  if (!m) return 0;
  if (m.logTotalmass === null) return null;
  return typeof m.logTotalmass === 'number' ? m.logTotalmass : 0;
}

/** Sum of log masses, unknown (null) as soon as any term is unknown. */
function addMass(a: number | null, b: number | null): number | null {
  return (a === null || b === null) ? null : a + b;
}

/** Carry captured parameter laws through a conditional operation (§04 captured
 * draws, §06 reweighting/pushforward). Shared weighting events enter once. */
function withParameterWeights(measure: any, parents: any[]) {
  const weights = empirical.propagateLogWeights([measure, ...parents]);
  if (weights === measure.logWeights || (!weights && !measure.logWeights)) return measure;
  const previous = measure.logWeights ? empirical.logSumExp(measure.logWeights) : 0;
  const mass = empirical.logSumExp(weights);
  return Object.assign({}, measure, {
    logWeights: weights,
    logTotalmass: mass === -Infinity ? -Infinity : addMass(massOf(measure), mass - previous),
    n_eff: empirical.effectiveSampleSize({ logWeights: weights }),
  });
}

/** Attach conditional truncation masses to their own outer atoms. */
function withSliceMasses(measure: any, logMasses: Float64Array | null) {
  if (!logMasses) return measure;
  const base = empirical.materialiseUniform(measure).logWeights;
  const weights = Float64Array.from(base, (w: number, i: number) => w + logMasses[i]);
  const lineage = require('./weight-lineage.ts');
  lineage.derive(weights, base, [lineage.newEvent(logMasses)]);
  const mass = empirical.logSumExp(weights);
  return Object.assign({}, measure, {
    logWeights: weights,
    logTotalmass: mass === -Infinity ? -Infinity
      : addMass(massOf(measure), mass - empirical.logSumExp(base)),
    n_eff: empirical.effectiveSampleSize({ logWeights: weights }),
  });
}

/** §06. A negative or NaN weight invalidates the measure. Treat this as a
 * model error even when encountered at a proposal or quadrature node. */
function checkWeight(w: number): void {
  if (w >= 0) return;
  const err: any = new Error('weighted: the weight evaluated to ' + w
    + ', but §06 requires a non-negative weight');
  err.modelRefusal = true;
  throw err;
}

module.exports = {
  checkWeight,
  peelAliasNormalize,
  inlineCallableRefs,
  nameSeed,
  makeMainThreadPrng,
  isFunctionLikeBinding,
  isCallableLayerBinding,
  measureToRefValue,
  measureToParamValue,
  measureToPerAtomRecords,
  inlineBoundaryDerivations,
  isPureValueIR,
  isLeafIR,
  tileMeasureAtomMajor,
  collectRefArrays,
  prepareDensityRefs,
  classifyProfileSelfRefs,
  pushFixedEnv,
  pushModuleRegistry,
  fixedValueToMeasure,
  materialiseFixedAtoms,
  measureN,
  valueOf,
  scalarMeasureN,
  measureFromValue,
  measureFromReply,
  measureFromAtoms,
  setBoundsForMat,
  elemScalarAtJ,
  perAtomColumnAtJ,
  elemScalarAtJR,
  perAtomColumnAtJR,
  collectionAxesOf,
  classifyBroadcastArg,
  resolveFnBody,
  massOf,
  addMass,
  withParameterWeights,
  withSliceMasses,
};
