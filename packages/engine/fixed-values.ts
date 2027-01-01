'use strict';

// =====================================================================
// fixed-values.ts — demand-driven fixed-phase VALUE resolver.
// =====================================================================
//
// Engine-concepts §17.1 ("demand-driven on both sides"). A fixed-phase
// binding is compile-time determinate, so its value CAN be computed
// without sampling. The question is WHEN. Historically `buildDerivations`
// ran an eager `while (progress) { for (binding of bindings) … }` fixpoint
// that evaluated EVERY fixed-phase binding up front into a plain
// `Map<name, value>`. That violates the demand-driven discipline the
// inference side already follows (fixed-eval.ts): it computes values no
// consumer may ever ask for (e.g. `A = load_huge_matrix(); B = f(A)` that
// is never plotted).
//
// `FixedValues` replaces the eager Map with a LAZY, MEMOIZED,
// CYCLE-GUARDED resolver that computes a binding's value only on first
// demand and caches it. The per-binding evaluation logic is the SAME as
// the old loop body (moved here verbatim into `_compute`); only the
// trigger changed from eager-sweep to first-demand, and the value-ref
// gate recurses on demand instead of reading a pre-populated map.
//
// Map-compatible surface. The resolver exposes `.has` / `.get` / `.set`
// plus iteration so the ~100 sites that consume `fixedValues` as a
// `Map` are untouched:
//   - `has(name)`  ≡ "is this resolvable to a concrete fixed value" —
//                    exactly the question every call site asks. It
//                    resolves (and memoises) en route, so a following
//                    `get` is free.
//   - `get(name)`  → the value, or `undefined` when not resolvable
//                    (matching `Map.get` for an absent key). A binding
//                    whose evaluation failed is not absent: `get` throws
//                    the failure, which names the binding and the cause.
//                    `has` stays a probe and returns false.
//   - `set(name,v)`→ writes the cache (kept for parity with the plain
//                    Map some tests inject, and for any warm-cache path).
//
// **iterate-forces-all (load-bearing).** `size` / `forEach` / `keys` /
// `values` / `entries` / `[Symbol.iterator]` FORCE-RESOLVE every
// fixed-phase binding, then delegate to the cache. Iteration means "give
// me ALL fixed values", which cannot be answered lazily. No production
// hot path iterates after the stage-3 re-plumbing (the viewer's bulk
// `setEnv` push and the mat-density full-map copy were the only two, both
// removed); the remaining iterators are test harnesses that mirror the
// old bulk push, and force-resolve-on-iterate keeps them byte-for-byte
// green. Do NOT "optimise" iteration to be cache-only — that silently
// breaks those harnesses and any future bulk consumer.
//
// **No negative cache (load-bearing).** A name that resolves to
// UNRESOLVED is NOT remembered as failed. The old fixpoint let a binding
// that gave up in round N succeed in round N+1 once a sibling resolved;
// a persistent failure set would break that and would permanently
// poison a binding that was only transiently UNRESOLVED because a
// dependency was mid-resolution (a cycle frame). So: cache on success
// only; recompute on each demand for a not-yet-resolved name. Cost is
// re-walking a genuinely-unresolvable binding per demand — bounded, and
// no worse than the old loop's repeated passes.
//
// Reproducibility. Same evaluator (`samplerLib.evaluateExpr`), same
// state-threading resolver (`localResolveValueRef`), same rand seeds,
// raw value cached (never coerced) — byte-identical to the old loop.
//
// Dependency injection. The class takes everything the old loop closed
// over as constructor deps. Fixed-input validation imports only the leaf
// value-set vocabulary (no evaluator cycle).

const { resolveFixedVectorSet, validateFixedVectorInput } = require('./fixed-inputs.ts');
const { MEASURE_PRODUCING } = require('./builtins.ts');
const { foldLogProbability } = require('./weight-algebra.ts');
const { mapIRScoped } = require('./ir-walk.ts');

// Module-private sentinel: "this name has no fixed value". A unique
// symbol so it can never collide with a real value (a fixed value may
// legitimately be 0 / null / false / undefined-in-a-record). Never
// exported across the Map surface; never stored in the cache.
const UNRESOLVED: unique symbol = Symbol('flatppl.fixed.unresolved');

// Marks a thrown Error as "this ref/expression is not (yet) a value" —
// a ref to an unknown or unexpandable binding, or an IR shape that is
// structurally a measure/kernel construction rather than a value (the
// disintegrate/lift-anon category error). These stay silently UNRESOLVED:
// they are not a claim that anything is wrong, only that no value exists
// here (yet, or ever, by construction). Any OTHER thrown error reaching
// `_compute`'s catch — a domain refusal (e.g. var/std over one element),
// or a genuine internal bug — is a REAL evaluation failure and becomes a
// diagnostic instead of vanishing. No existing error class distinguishes
// these (checked: no `modelRefusal` tag, no `.loc`-carrying Error anywhere
// in the engine); this marker is the smallest boundary that keeps the
// three known-benign throw shapes quiet without swallowing everything.
function unresolvableRefError(message: string): Error {
  const err: any = new Error(message);
  err.flatpplUnresolvedRef = true;
  return err;
}

// A dependent records the failure of the binding whose own expression threw,
// so a read of any binding downstream names that binding and the cause. The
// dependent itself may be a lift anon with no source name.
function failureMessage(name: string, cause: string): string {
  return `Fixed-phase binding '${name}' failed to evaluate: ${cause}`;
}

// The binding whose expression threw, and the cause. A lift anon is not the
// user's binding, so the first user binding that reads it becomes the root.
interface Failure { root: string; cause: string }

// A read of a failed binding rejects with this. The message names the root
// binding, so the materialiser does not name the binding again.
function fixedFailureError(message: string): Error {
  const err: any = new Error(message);
  err.flatpplFixedFailure = message;
  return err;
}

interface FixedValuesDeps {
  bindings: any;            // Map<name, BindingInfo>
  derivations: any;         // name → Derivation (the in-progress table)
  resolveMeasureRef: any;   // (name) → measure IR | null
  isMeasureBinding: any;    // (binding) → boolean
  samplerLib: any;          // require('./sampler.ts')
  expandMeasureIR: any;     // (name, derivations) → IR | null
  collectSelfRefs: any;     // (ir) → Set<name>
  lowerExpr: any;           // (ast) → IR
  diagnostics?: any[];      // shared build-time diagnostics array (optional: tests may omit it)
  bindingLoc?: any;         // (name) → source loc | undefined
  moduleRegistry?: Record<string, any>; // alias → module descriptor from lowering
}

class FixedValues {
  _deps: FixedValuesDeps;
  _cache: Map<string, any>;
  _inProgress: Set<string>;
  _diagnosed: Set<string>;
  _failures: Map<string, Failure>;
  _anonDiagnostics: Map<string, any>;

  constructor(deps: FixedValuesDeps) {
    this._deps = deps;
    this._cache = new Map();        // name → resolved value (success only)
    // Names already given a real-evaluation-failure diagnostic. No-negative-
    // cache (see header) means a genuinely-failing binding is re-attempted
    // on every demand; without this set a hot name (`.has` called from
    // several sites) would push a duplicate diagnostic per demand. This set
    // only suppresses the DUPLICATE MESSAGE, not the retry — a later demand
    // that happens to succeed still returns the value normally.
    this._diagnosed = new Set();
    this._inProgress = new Set();   // current resolution stack (cycle guard)
    // name → the failure of it or of its failed dependency. Not a negative cache: the name is
    // still recomputed on each demand, and a success removes the entry.
    this._failures = new Map();
    // anon root → its diagnostic, moved to the first user binding that reads it.
    this._anonDiagnostics = new Map();
  }

  // ---- Map-compatible public surface -------------------------------

  /** A support proof can need the defining arithmetic before rounding. */
  expression(name: string): any {
    return this.has(name) ? this._deps.bindings.get(name)?.ir : undefined;
  }

  get(name: string): any {
    const v = this._resolve(name);
    if (v !== UNRESOLVED) return v;
    const failure = this._failures.get(name);
    if (failure) throw fixedFailureError(failureMessage(failure.root, failure.cause));
    return undefined;
  }

  has(name: string): boolean {
    return this._resolve(name) !== UNRESOLVED;
  }

  set(name: string, value: any): this {
    this._validateInput(name, value);
    this._cache.set(name, value);
    return this;
  }

  delete(name: string): boolean {
    return this._cache.delete(name);
  }

  // Why `name` has no fixed value, when the reason is a real evaluation
  // failure of it or of a binding it depends on. `undefined` when it has a
  // value or has none by construction.
  failure(name: string): string | undefined {
    if (this._resolve(name) !== UNRESOLVED) return undefined;
    const f = this._failures.get(name);
    return f && failureMessage(f.root, f.cause);
  }

  _isSynthetic(name: string): boolean {
    return !!this._deps.bindings.get(name)?.synthetic;
  }

  // `name` reads a failed binding. A failure rooted at an anon is re-rooted
  // at `name`, and the anon's diagnostic moves with it.
  _inherit(name: string, f: Failure): void {
    if (!this._isSynthetic(f.root) || this._isSynthetic(name)) {
      this._failures.set(name, f);
      return;
    }
    this._failures.set(name, { root: name, cause: f.cause });
    const diag = this._anonDiagnostics.get(f.root);
    if (diag && !this._diagnosed.has(name)) {
      this._anonDiagnostics.delete(f.root);
      this._diagnosed.add(name);
      const { bindingLoc } = this._deps;
      diag.message = failureMessage(name, f.cause);
      diag.loc = bindingLoc ? bindingLoc(name) : undefined;
    }
  }

  // iterate-forces-all (see header) ----------------------------------
  get size(): number { this._forceAll(); return this._cache.size; }
  forEach(cb: any, thisArg?: any): void { this._forceAll(); this._cache.forEach(cb, thisArg); }
  keys(): IterableIterator<string> { this._forceAll(); return this._cache.keys(); }
  values(): IterableIterator<any> { this._forceAll(); return this._cache.values(); }
  entries(): IterableIterator<[string, any]> { this._forceAll(); return this._cache.entries(); }
  [Symbol.iterator](): IterableIterator<[string, any]> {
    this._forceAll();
    return this._cache[Symbol.iterator]();
  }

  // ---- internals ---------------------------------------------------

  // Force-resolve every fixed-phase (or lift-anon, phase==null) binding
  // so iteration can answer "all fixed values". Mirrors the old eager
  // sweep — but only ever reached through an explicit iterate/size call.
  _forceAll(): void {
    const { bindings } = this._deps;
    for (const [name, b] of bindings) {
      if (!b || b.phase == null || b.phase === 'fixed') this._resolve(name);
    }
  }

  // The lazy core. Returns the value or the UNRESOLVED sentinel.
  _resolve(name: string): any {
    if (this._cache.has(name)) return this._cache.get(name);
    const binding = this._deps.bindings.get(name);
    // Phase gate. Only fixed-phase bindings — plus lift-synthesised
    // anonymous bindings (phase == null), which carry lifted *value*
    // expressions — can have a fixed value. A parametric/stochastic
    // binding never does; reject cheaply so demand can't cascade into
    // the stochastic graph. (Mirrors the old loop's line-308 guard.)
    if (binding && binding.phase != null && binding.phase !== 'fixed') return UNRESOLVED;
    // A callable has no fixed value. `g = f` over a function `f` types as a
    // function but carries the producer tag of a plain call, so the tag alone
    // let it reach evaluateExpr and report a spurious failure.
    const k = binding?.inferredType?.kind;
    if (k === 'function' || k === 'kernel') return UNRESOLVED;
    // Cycle gate. Return UNRESOLVED WITHOUT caching — the outer frame
    // owns the verdict (matches resolveConstant's cycle-as-non-constant,
    // and the old fixpoint's "deps not ready this round" retry).
    if (this._inProgress.has(name)) return UNRESOLVED;
    this._inProgress.add(name);
    try {
      const value = this._compute(name, binding);
      if (value === UNRESOLVED) return UNRESOLVED;   // uncached → retried on next demand
      this._validateInput(name, value);
      this._cache.set(name, value);
      this._failures.delete(name);
      return value;
    } finally {
      this._inProgress.delete(name);
    }
  }

  // §04 externals may be supplied by the host or forwarded by load_module.
  // Check once before caching, preserving both the value and its source dtype.
  _validateInput(name: string, value: any): void {
    const { bindings, lowerExpr } = this._deps;
    const binding = bindings.get(name);
    const node = binding?.node;
    if (!node?.fixedInputSet && node?.value?.callee?.name !== 'external') return;
    const set = node.fixedInputSet ? lowerExpr(node.fixedInputSet) : lowerExpr(node.value).args[0];
    const domain = resolveFixedVectorSet(set,
      (ir: any) => this._compute(name, { ir }),
      (ref: string) => {
        const b = bindings.get(ref);
        return b?.ir || (b?.node && lowerExpr(b.effectiveValue || b.node.value));
      });
    if (domain) validateFixedVectorInput(name, value, domain);
  }

  // Per-binding evaluation — the old `buildDerivations` loop body
  // (derivations.ts ~lines 310-503) moved here verbatim, with two lazy
  // adaptations marked [LAZY]. Returns the value or UNRESOLVED.
  _compute(name: string, binding: any): any {
    const self = this;
    const {
      bindings, derivations, resolveMeasureRef, isMeasureBinding,
      samplerLib, expandMeasureIR, collectSelfRefs, lowerExpr,
    } = this._deps;
    if (!binding) return UNRESOLVED;

    // Use the post-lift cached IR if present (set by the lift pass);
    // fall back to lowering on demand for bindings the lift never touched.
    let ir = binding.ir
      || (function () {
        try { return lowerExpr(binding.effectiveValue || binding.node.value); }
        catch (_) { return null; }
      })();
    if (!ir) return UNRESOLVED;

    // This evaluation is the binding's only route to a value unless it has a
    // derivation other than `evaluate`: a measure, or a value the
    // materialiser computes another way (a closed-form pushfwd density, a
    // `rand` it refuses with its own message). Only a sole route fails.
    const kind = derivations[name]?.kind;
    // A named §06 mass has a full measure derivation, including marginal
    // and posterior integrals unavailable to the scalar callback evaluator.
    if (kind === 'totalmass') return UNRESOLVED;
    const sole = kind === undefined || kind === 'evaluate';

    // Collect self-refs into TWO buckets based on where they're reached:
    // "value-context" refs that must resolve before we can evaluate (the
    // classic gate), and "measure-context" refs reached through a measure
    // subtree (e.g. `rand(ref d, rstate)` where d's expansion has
    // `Normal(mu = ref a, sigma = ref b)`). The latter never block — they
    // are resolved lazily at evaluation time via __resolveValueRef, which
    // threads rng state through any stochastic ancestor sampling. This is
    // what makes `data, _ = rand(lawof(obs), rstate)` resolve even when
    // obs's distribution params depend on stochastic ancestors.
    // §04 qualified calls use the module's registry in fixed evaluation too.
    const env: any = { __resolveMeasureRef: resolveMeasureRef,
      __moduleRegistry: this._deps.moduleRegistry };
    const seenMeasure = new Set();
    const valueRefs = new Set<string>();
    const deferredRefs = new Set();
    let hasLink = false;

    function collectFor(walkIr: any, inMeasureContext: any, bound?: Set<string>) {
      const refs = collectSelfRefs(walkIr);
      for (const r of refs) {
        // A functionof PARAMETER (a boundary bound per-call by the
        // applying op — `_broadcastApply` binds it into elemEnv) is not a
        // value to resolve globally. Skip it: an implicit-boundary body
        // like `pow(x, 2)` (from `f = functionof(y)`, `y = x^2`) references
        // its boundary `x`, a parametric `elementof` leaf that would
        // otherwise make the value-ref gate declare the whole binding
        // UNRESOLVED — silently blocking the fixed-phase fold of `f.(X)`.
        if (bound && bound.has(r)) continue;
        if (!bindings.has(r)) continue;
        const dep = bindings.get(r);
        if (walkIr === ir && (dep?.ir?.op === 'invlogit' ||
          (dep?.ir?.op === 'sub' && dep.ir.args[0]?.value === 1))) hasLink = true;
        // Function-typed bindings (fn / functionof / kernelof) aren't
        // looked up as values during evaluation — they get resolved via
        // env.__resolveFnBody at the call site. Skip them from the
        // value-ref gate (they never get a value), but recurse into a
        // functionof BODY since it may close over fixed-phase values.
        // The body's own params are bound per-call, so add them to `bound`
        // before recursing (a self-contained implicit-boundary body refers
        // to them directly).
        if (dep && (dep.type === 'fn' || dep.type === 'functionof'
                    || dep.type === 'kernelof')) {
          if (dep.ir && dep.ir.kind === 'call'
              && dep.ir.op === 'functionof' && dep.ir.body) {
            const inner = Array.isArray(dep.ir.params) && dep.ir.params.length
              ? new Set([...(bound || []), ...dep.ir.params]) : bound;
            collectFor(dep.ir.body, inMeasureContext, inner);
          }
          continue;
        }
        // A bijection is applied by the measure walker (pushfwd) through
        // env.__resolveBijection. It never has a value.
        if (dep && dep.type === 'bijection') continue;
        // A binding classified as a measure derivation: recurse through
        // the canonical sampleable expansion (what the measure walker
        // sampler.walk walks at runtime) and mark everything beyond it as
        // measure-context.
        if (derivations[r]) {
          if (seenMeasure.has(r)) continue;
          seenMeasure.add(r);
          const expanded = expandMeasureIR(r, derivations);
          if (expanded) { collectFor(expanded, true); continue; }
        }
        if (dep && isMeasureBinding(dep)) {
          // Synthetic anon with measure-construction IR but no derivation
          // entry: recurse through the raw IR hoping params reach value
          // bindings we can resolve.
          if (seenMeasure.has(r)) continue;
          seenMeasure.add(r);
          if (dep.ir) collectFor(dep.ir, true);
          continue;
        }
        if (inMeasureContext) deferredRefs.add(r);
        else                  valueRefs.add(r);
      }
    }
    collectFor(ir, false);
    if (hasLink) ir = mapIRScoped(ir, (n: any, bound: Set<string>) => {
      if (n?.op !== 'log' || bound.size) return n;
      const folded = foldLogProbability(n, bindings);
      // The logit may read inputs the original probability reference hid.
      if (folded !== n) collectFor(folded, false);
      return folded;
    });

    // [LAZY] value-ref gate. The old loop required each value-context ref
    // to already be in the populated map (`if (!fixedValues.has(r))
    // depsReady=false`), retrying on the next fixpoint round. Here we
    // resolve each on demand: an UNRESOLVED dep means this binding isn't
    // (yet) a fixed value — return UNRESOLVED uncached so a later demand
    // retries (no-negative-cache). The dep-phase fast pre-check is kept
    // to preserve the exact reject ordering.
    for (const r of valueRefs) {
      const dep = bindings.get(r);
      if (dep && dep.phase != null && dep.phase !== 'fixed') return UNRESOLVED;
      const rv = self._resolve(r);
      if (rv === UNRESOLVED) {
        const f = this._failures.get(r);
        if (f && sole) this._inherit(name, f);
        return UNRESOLVED;
      }
      env[r] = rv;
    }

    // §06 constructors describe a measure. Keep failures of their value
    // dependencies above, but skip a guaranteed non-value evaluation.
    if (ir.kind === 'call' && !ir.target && MEASURE_PRODUCING.has(ir.op)) return UNRESOLVED;

    // State-threading resolver closed over the local env and the binding
    // graph. Called from the measure walker (via evaluateRand →
    // opts.resolveValueRef) whenever a measure-context ref isn't already
    // in env. env is the SAME
    // object the outer evaluateExpr consults, so resolved values cache
    // implicitly — two refs to the same name share one draw.
    function localResolveValueRef(refName: any, state: any, scope: any = env): any {
      if (scope[refName] !== undefined) return [scope[refName], state];
      // [LAZY] cross-binding memo via the resolver itself: a fixed-phase
      // dep is computed once and cached (was: a `fixedValues.has/get`
      // check that only hit if a prior fixpoint round had cached it). A
      // stochastic/cyclic dep returns UNRESOLVED and falls through to the
      // sampling path below, exactly as before.
      const cached = self._resolve(refName);
      if (cached !== UNRESOLVED) {
        scope[refName] = cached;
        return [scope[refName], state];
      }
      // Re-evaluating a failed dependency inline below would report its
      // cause against this binding instead of the dependency.
      const failed = self._failures.get(refName);
      if (failed) {
        const err: any = new Error(failureMessage(failed.root, failed.cause));
        err.flatpplFixedRecord = failed;
        throw err;
      }
      const dep = bindings.get(refName);
      if (!dep) throw unresolvableRefError(`resolveValueRef: unknown binding '${refName}'`);
      const d = derivations[refName];
      if (d && (d.kind === 'sample' || d.kind === 'alias'
                || d.kind === 'iid' || d.kind === 'record'
                || d.kind === 'weighted')) {
        const measureIR = (dep.ir?.op === 'draw' || dep.ir?.op === 'lawof' || dep.ir?.op === 'record')
          ? dep.ir : expandMeasureIR(refName, derivations);
        if (!measureIR) {
          throw unresolvableRefError(`resolveValueRef: cannot expand measure for '${refName}'`);
        }
        // samplerLib.walk is the in-module measure walker (was
        // traceeval.walk; relocated into sampler.ts in stage 4). It
        // dispatches a bare leaf → walkLeaf → sampleLeafN, iid(<leaf>,n)
        // → walkIid → sampleLeafN, lawof/draw → unwrap, and a genuine
        // composite (joint/record/iid-of-composite/weighted) → its
        // recursive walkers — exactly as before, byte-identical.
        const r = samplerLib.walk(state, measureIR, scope, {
          resolveMeasureRef,
          resolveValueRef: localResolveValueRef,
        });
        scope[refName] = r.value;
        return [r.value, r.state];
      }
      // Deterministic binding (evaluate-kind, lifted anon, …): walk its
      // own refs through this resolver first, then evaluate.
      const innerIR = (d && d.kind === 'evaluate' && d.ir) || dep.ir;
      if (!innerIR) {
        throw unresolvableRefError(`resolveValueRef: no IR for '${refName}'`);
      }
      const inner = collectSelfRefs(innerIR);
      for (const n of inner) {
        if (scope[n] !== undefined) continue;
        const sub = localResolveValueRef(n, state, scope);
        state = sub[1];
      }
      const v = samplerLib.evaluateExpr(innerIR, scope);
      scope[refName] = v;
      return [v, state];
    }
    env.__resolveValueRef = localResolveValueRef;

    // filter(pred, data) walks pred's body per element of data. The
    // sampler's evaluateCall uses this hook to resolve a binding name to
    // its (body IR + parameter name) when the binding is a unary
    // fn / functionof / kernelof.
    env.__resolveFnBody = require('./ir-shared.ts').fnBodyResolver(bindings);

    // pushfwd(<bijection binding>, M) in the measure walker needs the
    // forward map. A registry bijection's fn(_) stubs are placeholders, so
    // the walker reads `registryName` + `paramIRs` from this metadata.
    env.__resolveBijection = function (bname: any) {
      const bb = bindings.get(bname);
      return (bb && bb.bijection) || null;
    };

    // The synthesised disintegrate effectiveValue can be a measure
    // expression (e.g. `lawof(...)`); evaluating that as a value is a
    // category error — sampler.ts's evaluateCall throws "not evaluable
    // in sampler context" for exactly this shape (marked via
    // unresolvableRefError below, at the throw site inside sampler.ts).
    // Same for the three localResolveValueRef throws above (unknown
    // binding / unexpandable measure / no IR): all mean "this name isn't
    // a value here", not "evaluation is broken". Those stay silently
    // UNRESOLVED. Anything else that reaches here — a domain refusal
    // (e.g. var/std over one element) or a genuine internal bug — is a
    // REAL failure: surface it as a diagnostic instead of vanishing, and
    // still return UNRESOLVED (the binding still has no fixed value).
    // A failure is also kept in `_failures`, so a later read of this
    // binding or a dependent reports the cause, not a missing value. A
    // dependency's failure already has its diagnostic at the root binding.
    try {
      return samplerLib.evaluateExpr(ir, env);
    } catch (err: any) {
      if (err && err.flatpplFixedRecord) {
        if (sole) this._inherit(name, err.flatpplFixedRecord);
      } else if (sole && (!err || !err.flatpplUnresolvedRef)) {
        const cause = err && err.message ? err.message : String(err);
        this._failures.set(name, { root: name, cause });
        const { diagnostics, bindingLoc } = this._deps;
        if (diagnostics && !this._diagnosed.has(name)) {
          this._diagnosed.add(name);
          const diag = {
            severity: 'error',
            message: failureMessage(name, cause),
            loc: bindingLoc ? bindingLoc(name) : undefined,
          };
          diagnostics.push(diag);
          if (this._isSynthetic(name)) this._anonDiagnostics.set(name, diag);
        }
      }
      return UNRESOLVED;
    }
  }
}

module.exports = { FixedValues, UNRESOLVED, fixedFailureError };
