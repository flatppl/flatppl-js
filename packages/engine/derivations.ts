'use strict';

// derivations.js — the per-binding derivation builder + classifiers.
// =====================================================================
// Derivations: a per-binding description of how to compute its samples.
//
// Where buildSampleChain produces a topologically-ordered execution
// plan for a single target, buildDerivations produces a *dictionary*
// covering every binding the orchestrator can sample. The main thread
// uses it to back a content-addressed sample cache: when the user
// clicks a node, we recursively materialise its samples (and cache
// them), reusing cached arrays for any deps already computed.
//
// Derivation kinds:
//   { kind: 'sample',   distIR }           — sample N from distIR per i
//                                            (kwargs may have refs to
//                                             other binding names —
//                                             those are resolved via
//                                             the cache at compute time)
//   { kind: 'alias',    from: '<name>' }   — resolve another binding.
//                                            Renames and lawof retain its
//                                            trace; draw bindings create a
//                                            fresh coordinate at materialisation.
//   { kind: 'evaluate', ir }               — element-wise deterministic
//                                            compute, e.g. s = mu + 1
//
// `theta1 = draw(theta1_dist)` records alias→theta1_dist, but the draw's
// binding type tells the materialiser to own a new coordinate. Reification
// and plain aliases instead preserve cached samples and weight identity.
//
// Bindings that can't be derived (reified scopes, modules, multivariate
// laws like lawof(record(...)), unsupported distributions) are omitted
// from the result. The visualizer treats absence of a derivation as
// "not plottable".
// =====================================================================

// Leaf w.r.t. the orchestrator core: this cluster never calls back
// into buildSampleChain / classifyForChain / resolveMeasure. Its
// cross-module deps are all leaves (lower, analyzer, builtins,
// ir-shared, lift, signatures), so the orchestrator's facade
// re-bind is a one-way edge.

import type {
  BindingInfo,
  Derivation,
  DerivationAlias,
  DerivationArray,
  DerivationBase,
  DerivationBayesupdate,
  DerivationBroadcastLogdensity,
  DerivationEvaluate,
  DerivationIid,
  DerivationJointchain,
  DerivationKernelBroadcast,
  DerivationLikelihoodDensity,
  DerivationLogdensityof,
  DerivationMvNormal,
  DerivationNormalize,
  DerivationPushfwd,
  DerivationRecord,
  DerivationRelabel,
  DerivationSample,
  DerivationSelect,
  DerivationSuperpose,
  DerivationTotalmass,
  DerivationTruncate,
  DerivationTuple,
  DerivationWeighted,
  IRLet,
  IRNode,
} from './engine-types';

const { lowerExpr } = require('./lower.ts');
const { isMeasureExpr, computePhases } = require('./analyzer.ts');
const { MEASURE_PRODUCING, ALL_KNOWN, SET_CONSTRUCTORS, DISTRIBUTIONS, MEASURE_OPS, BUILTIN_FUNCTIONS } = require('./builtins.ts');
const { isEvaluable, liftInlineSubexpressions, classifyRandTuple } = require('./lift.ts');
const { dissolveBindings } = require('./dissolver.ts');
const { signatureOf } = require('./signatures.ts');
const { FixedValues } = require('./fixed-values.ts');
const { runPreparation } = require('./preparation.ts');
const { forEachIRChild } = require('./ir-walk.ts');
const {
  collectSelfRefs,
  broadcastLikelihoodLimitation,
  isCallOp,
  isSelfRef,
  resolveConstant,
  resolveIRToValue,
  resolveMeasureBaseName,
  parseSetIR,
  normalizeMeasureIR,
  SAMPLEABLE_DISTRIBUTIONS,
  VECTOR_OUTPUT_DISTRIBUTIONS,
  VECTOR_SAMPLE_N,
  DISCRETE_DISTRIBUTIONS,
} = require('./ir-shared.ts');

/**
 * Build a derivation dictionary for every chainable binding.
 *
 * @param {Map<string, BindingInfo>} bindings  from analyzer.analyze()
 * @returns {{
 *   derivations: { [name: string]: object },  // alias / sample / evaluate
 *   discrete:    { [name: string]: boolean },  // resolved-leaf discreteness
 * }}
 */
// ---------------------------------------------------------------------
// Callable-like binding-type predicate.
//
// Every classifier site that needs to recognise "this binding holds a
// function-like callable" consults this predicate instead of inlining
// its own `b.type === 'fn' || b.type === 'functionof' || ...` chain.
// Without a single source of truth the sets drifted across sites:
// fchain was missing from every callable-acceptance check, bijection
// was missing from some, etc.
//
// The catalogue itself now lives at the dependency ROOT
// (`ir-shared.isCallableLikeBindingType` — included: fn / functionof /
// kernelof / bijection / fchain; excluded: any binding type whose
// value is a measure or a non-callable object) so the materialiser
// layer and mc-recipe consume the same list without importing this
// module. Re-exported here unchanged for the existing consumers. The
// `isKernel` predicate elsewhere is intentionally narrower
// (kernel-producing only) and stays separate.
const { isCallableLikeBindingType } = require('./ir-shared.ts');
const { engineLimitation, unsupportedRoute } = require('./limitations.ts');

// A distribution outside the worker's scalar sampleN registry, by the
// derivation kind whose handler draws it: the multivariate kinds give vector
// or matrix atoms, and PoissonProcess gives ragged point sets (§2.3). Named
// bindings and inline measure IR (materialiser bridge) both read this table.
// `mvnormal` is the refusal channel for an MvNormal the lift did not lower to
// `pushfwd(affine, iid(Normal, D))`.
const LEAF_DISTRIBUTION_KINDS: Record<string, string> = {
  ...Object.fromEntries([...require('./regression.ts').NAMES].map((name: string) => [name, 'regression'])),
  MvNormal: 'mvnormal',
  Dirichlet: 'dirichlet',
  Multinomial: 'multinomial',
  Wishart: 'wishart',
  InverseWishart: 'inversewishart',
  LKJCholesky: 'lkjcholesky',
  LKJ: 'lkj',
  BinnedPoissonProcess: 'binnedpoissonprocess',
  PoissonProcess: 'poissonprocess',
};

// Smell D — propagate phase to lift-introduced anons.
//
// `liftInlineSubexpressions` runs AFTER analyzer.computePhases, so the
// synthetic anons it hoists (composite pieces, inner draws, MvNormal
// bijection/iid bases, metricsum cascades) carry NO phase. Consumers that read
// a binding's phase — the cascade-prune resolvability check, the CLM input
// classifier, the viewer's is-fixed-phase signals — otherwise have to
// special-case null (the bayesupdate cascade-prune `|| rb.phase == null` skip).
// Re-run the phase pass over the post-lift bindings so every anon gets a REAL
// phase, propagated from its IR refs.
//
// computePhases reads `node.value` (AST) + `deps`. A synthetic anon carries its
// lifted AST as node.value but `deps: []`; populate deps from the anon's IR
// self-refs so the phase propagates through the lifted DAG. Originals keep
// their analyzer-computed deps + unchanged AST (lift preserves node.value), so
// computePhases recomputes their phases identically — we apply the result ONLY
// to the phase-less anons, leaving originals byte-identical (zero blast radius
// on the established bindings).
//
// A callable application copies the callee's closure with the call's arguments
// substituted. Inside a lambda those arguments read the lambda's placeholder
// inputs, so a copy can depend on a free `%local` ref and on no binding at all.
// Spec §04 treats each boundary input as an `elementof` node in the reified
// graph. Model each free placeholder that way, so the copy is parametric,
// not fixed. A fixed copy would be pre-evaluated as a constant and fail.
const _PLACEHOLDER_INPUT = 'placeholder input';
const _placeholderLeaf = {
  synthetic: true, deps: [],
  node: { value: { type: 'CallExpr', callee: { type: 'Identifier', name: 'elementof' }, args: [] } },
};
function _hasFreeLocalRef(node: any, bound: string[]): boolean {
  if (!node || typeof node !== 'object') return false;
  if (node.kind === 'ref') return node.ns === '%local' && !bound.includes(node.name);
  const inner = Array.isArray(node.params) && node.body ? bound.concat(node.params) : bound;
  const { bijection } = node;
  if (bijection) {
    for (const key of ['fForward', 'fInv', 'logVolume']) {
      const fn = bijection[key];
      if (fn?.body && _hasFreeLocalRef(fn.body, fn.paramName ? inner.concat(fn.paramName) : inner)) {
        return true;
      }
    }
    for (const key in bijection.paramIRs || {}) {
      if (_hasFreeLocalRef(bijection.paramIRs[key], inner)) return true;
    }
    node = { ...node, bijection: undefined };
  }
  let found = false;
  forEachIRChild(node, (child: any) => { found = found || _hasFreeLocalRef(child, inner); });
  return found;
}

function _propagateLiftedPhases(bindings: Map<string, any>): Map<string, any> {
  let any = false;
  const withDeps = new Map<string, any>();
  for (const [name, b] of bindings) {
    if (b && b.synthetic && b.phase == null && b.ir) {
      any = true;
      // Lowered affine measures retain explicit constructor parameters even
      // when their generated callable hides those parameters from phase flow.
      const deps = new Set([...(b.deps || []), ...collectSelfRefs(b.ir)]);
      if (_hasFreeLocalRef(b.ir, [])) {
        deps.add(_PLACEHOLDER_INPUT);
        withDeps.set(_PLACEHOLDER_INPUT, _placeholderLeaf);
      }
      withDeps.set(name, { ...b, deps: Array.from(deps) });
    } else {
      withDeps.set(name, b);
    }
  }
  if (!any) return bindings;
  const phases = computePhases(withDeps);
  const out = new Map<string, any>();
  for (const [name, b] of withDeps) {
    if (b === _placeholderLeaf) continue;
    if (b && b.synthetic && b.phase == null && phases.has(name)) {
      out.set(name, { ...b, phase: phases.get(name) });
    } else {
      out.set(name, b);
    }
  }
  return out;
}

// Fold `V[k]` to V's k-th element when V is a STOCHASTIC-phase array literal
// (`wp = [psi, 1.0 - psi]` with `psi` latent).
//
// Spec §04 "Variates and measures" — "arithmetic on variates" — makes such an
// array a DETERMINISTIC node whose value is built from its elements' variates,
// so `wp[1]` denotes the element expression. A fixed-phase array literal
// already reads that way: the fixed-value pre-eval resolves the whole array and
// `wp[1]` is a real number. A stochastic one had no value path at all. `vector`
// is deliberately absent from EVALUABLE_OPS — an array of stochastic refs does
// not fit the worker's scalar-per-atom contract — so a stochastic array literal
// falls to the array-literal classifier branch, which accepts only
// all-numeric-literal elements (`kind:'array'`) or all-self-ref elements
// (`kind:'tuple'`, a positional joint measure built for plotting). `[psi, 1.0 -
// psi]` is neither, so it classified as nothing and the cascade-prune silently
// took every measure above it down; the all-self-ref spelling classified as
// `tuple` and then died in feedInputs, because a value consumer asking for
// `wp[1]` finds a measure with no per-atom samples.
//
// Substituting the element IR puts the weight (or distribution parameter) back
// on the ordinary scalar value path — the same IR the working
// `q = 1.0 - psi; weighted(q, …)` spelling produces — so no evaluator learns a
// new shape and the scalar-per-atom contract holds. V's own binding is left
// alone, so plotting the array through `kind:'tuple'` is unaffected.
//
// Fixed-phase arrays are excluded on purpose: they already resolve, and
// rewriting them would move working models onto a different path for nothing.
function foldStochasticVectorGets(bindings: Map<string, BindingInfo>) {
  // The elements of `name` if it is a stochastic-phase array literal.
  function vectorElems(name: string): any[] | null {
    const b: any = bindings.get(name);
    if (!b || b.phase !== 'stochastic') return null;
    const ir = b.ir;
    if (!ir || ir.kind !== 'call' || ir.op !== 'vector') return null;
    // The caller indexes the result and tests the element, so a `vector` with
    // no positional args needs no separate guard here.
    return ir.args;
  }

  // `seen` carries the array bindings already substituted on THIS path, so a
  // self-referential array (`wp = [wp[1], …]`) cannot loop. Siblings each get a
  // fresh branch, so one array can be indexed many times in one expression.
  // Rebuild only what changes: this runs over every binding's IR, and few
  // contain such a read. A substituted element is copied whole (`copy`), so the
  // use site shares no node with the array's own IR.
  function fold(ir: any, seen: Set<string>, copy = false): any {
    if (!ir || typeof ir !== 'object') return ir;
    if (Array.isArray(ir)) {
      let out: any[] | null = copy ? ir.slice() : null;
      for (let i = 0; i < ir.length; i++) {
        const r = fold(ir[i], seen, copy);
        if (r !== ir[i]) (out || (out = ir.slice()))[i] = r;
      }
      return out || ir;
    }
    if (ir.kind === 'call' && ir.op === 'get'
        && Array.isArray(ir.args) && ir.args.length === 2) {
      const target = ir.args[0], index = ir.args[1];
      if (target && target.kind === 'ref' && target.ns === 'self'
          && !seen.has(target.name)
          && index && index.kind === 'lit' && Number.isInteger(index.value)) {
        const elems = vectorElems(target.name);
        // Spec §03: `get` on an array is 1-indexed.
        const elem = elems && elems[index.value - 1];
        if (elem) {
          const next = new Set(seen);
          next.add(target.name);
          return fold(elem, next, true);
        }
      }
    }
    let out: any = copy ? { ...ir } : null;
    for (const k in ir) {
      const r = fold(ir[k], seen, copy);
      if (r !== ir[k]) (out || (out = { ...ir }))[k] = r;
    }
    return out || ir;
  }

  for (const [, b] of bindings) {
    if (b && (b as any).ir) (b as any).ir = fold((b as any).ir, new Set());
  }
  return bindings;
}

// Inline a fixed-phase named SET into its use sites. A set constructor
// (`interval`, `cartprod`, …) is not value-evaluable — `resolveIRToValue` /
// the sampler's evaluator reject it ("the orchestrator should pre-resolve
// this") — so a binding like `S = interval(0.1, 20)` produces neither a
// derivation nor a fixedValues entry. Any draw that uses it as a distribution
// support (`sigma ~ Uniform(S)`) therefore has an unsatisfiable dep and gets
// cascade-pruned, taking the whole posterior down silently. Inlining the set's
// AST into each `S` reference makes the named form identical to the working
// inline form (`Uniform(interval(0.1, 20))`) for every downstream consumer
// (classifier, cascade-prune, sampler support, MCMC constraining transform).
// Value refs are `Identifier` AST nodes; keyword-arg / record-field names are
// plain strings, and a FieldAccess `.field` is an accessor name, not a ref — so
// substituting by Identifier name (skipping FieldAccess accessors) is safe.
function inlineNamedSetBindings(bindings: Map<string, BindingInfo>) {
  const setDefs = new Map<string, any>();
  for (const [name, b] of bindings) {
    if (!b || b.phase !== 'fixed' || !b.node || !b.node.value) continue;
    const v = b.node.value;
    if (v.type === 'CallExpr' && v.callee && v.callee.type === 'Identifier'
        && SET_CONSTRUCTORS.has(v.callee.name)) {
      setDefs.set(name, v);
    }
  }
  if (setDefs.size === 0) return;

  function subst(node: any, active: Set<string>): any {
    if (node == null || typeof node !== 'object') return node;
    if (Array.isArray(node)) return node.map((n) => subst(n, active));
    if (node.type === 'Identifier' && !active.has(node.name) && setDefs.has(node.name)) {
      // Product fields may themselves name sets. Expand them before the
      // lift splits the product into separate Lebesgue measures.
      active.add(node.name);
      const set = subst(setDefs.get(node.name), active);
      active.delete(node.name);
      return set;
    }
    if (node.type === 'FieldAccess') {
      return { ...node, object: subst(node.object, active) };  // leave .field accessor
    }
    const out: Record<string, any> = {};
    for (const k in node) out[k] = subst(node[k], active);
    return out;
  }

  for (const [name, b] of bindings) {
    if (!b || !b.node || !b.node.value) continue;
    b.node.value = subst(b.node.value, new Set([name]));
  }
}

// Is a pushfwd's M-slot argument something that can ONLY ever be a plain
// VALUE function — never a measure or a kernel? Used by buildDerivations'
// reversed-pushfwd diagnostic to tell a genuinely swapped pushfwd(M, f)
// apart from the spec §06 "Uniform kernel extension" (`pushfwd(f, K)`
// denotes θ ↦ pushfwd(f, κ(θ)); a kernel is a legal M) — a false positive
// there would hand the user an invalid rewrite AND delete the honest
// "engine gap" message the unimplemented kernel-M path emits today
// (typeinfer.ts:2469, TODO-flatppl-js.md).
//
//   - unbound name: only a bare BUILTIN_FUNCTIONS identifier is
//     unambiguous (can never denote a measure); anything else (an
//     undefined variable) is the analyzer's problem, not ours.
//   - `kernelof`: ALWAYS produces a kernel when called, by spec
//     construction (§sec:kernelof requires kernelof's own body to be a
//     plain value, not a measure — kernelof reifies "the law of that
//     value", which the call site sees as a measure). So it is never
//     function-shaped here, unconditionally, regardless of its body.
//   - `fn` / `functionof`: can go either way (§04) — a measure-bodied
//     one (e.g. `fn(Normal(mu = _, sigma = 1.0))`) is a legal kernel M; a
//     value-bodied one (e.g. `fn(2.0 * _)`) is not. Check the reified
//     body with `isMeasureExpr`, the same predicate analyzer.ts's own
//     kernelof-vs-functionof disambiguation (`kernelTypeForPlan`) uses.
//   - `bijection` / `fchain`: can never return a measure (they
//     compose/annotate plain value transforms), so both stay
//     unconditionally function-shaped.
//   - anything else (not callable-like at all): unaffected, same as
//     before — never function-shaped.
function _mSlotIsFunctionShaped(mIR: IRNode, bindings: Map<string, BindingInfo>): boolean {
  const mBound = bindings.get(mIR.name);
  if (!mBound) return BUILTIN_FUNCTIONS.has(mIR.name);
  // Read through `string | undefined` (not the narrower BindingType) —
  // `isCallableLikeBindingType` does the same, since BindingType's
  // declared union is missing 'fchain' (a real runtime tag; see
  // analyzer.ts classifyStatement) and a direct literal comparison
  // against the declared type would be a compile error.
  const mType: string | undefined = mBound.type;
  if (!isCallableLikeBindingType(mType)) return false;
  if (mType === 'kernelof') return false;
  if (mType === 'bijection' || mType === 'fchain') return true;
  // fn / functionof: measure-bodied ⇒ a legal kernel M.
  const wrapper = mBound.effectiveValue || (mBound.node && mBound.node.value);
  const bodyAst = wrapper && wrapper.type === 'CallExpr'
    && Array.isArray(wrapper.args) && wrapper.args[0];
  if (bodyAst && isMeasureExpr(bodyAst, bindings)) return false;
  return true;
}

function buildDerivations(bindings: Map<string, BindingInfo>,
  options: { moduleRegistry?: Record<string, any> } = {}, pause?: () => Promise<void>) {
  return runPreparation(deriveSteps(bindings, options), pause);
}

function* deriveSteps(bindings: Map<string, BindingInfo>, options: { moduleRegistry?: Record<string, any> }) {
  // Inline named set bindings (Uniform(S) → Uniform(interval(…))) before the
  // lift/classify passes so a set used as a distribution support survives the
  // cascade-prune instead of dropping its dependent posterior silently.
  inlineNamedSetBindings(bindings);

  // Pre-pass: lift inline subexpressions so every measure-arg position
  // is a bare ref and every value-arg is evaluable. After lifting, the
  // classifier below handles all forms uniformly — there's no special
  // case for inline weighted/normalize/superpose/draw inside another
  // measure expression.
  let hasDeferredCalls = false;
  bindings = liftInlineSubexpressions(bindings, () => { hasDeferredCalls = true; });
  yield;

  // Smell D: give the lift-introduced anons real phases (they're created after
  // analyzer.computePhases, so they'd otherwise carry phase == null).
  bindings = _propagateLiftedPhases(bindings);

  // Post-lift, pre-classify: fold `V[k]` over a stochastic array literal to its
  // k-th element, so an indexed latent weight / parameter reaches the ordinary
  // scalar value path. Needs the phases the pass above just filled in.
  bindings = foldStochasticVectorGets(bindings);

  // Post-lift: dissolve broadcast / aggregate constructs whose body is
  // an inherently-batched single op (engine-concepts §20 / Phase 2 of
  // the dissolution migration). The dissolver rewrites
  //   broadcast(functionof(<safe_op>(_, _, …)), args…)
  // to a direct `<safe_op>(args…)` call. Downstream classifiers and
  // evaluators see the dissolved form, so dotted-binary surfaces
  // (`A .+ B`, `A .* B`, `.exp(X)`, …) bypass per-cell iteration and
  // route through ARITH_OPS_N's batched-broadcast path. Non-dissolvable
  // broadcasts (kernel-broadcast, table row-dispatch, recursive user-
  // fns) stay as-is — the existing `_broadcastApply` cold path handles
  // them unchanged.
  bindings = dissolveBindings(bindings);
  yield;

  // After the lift, record bijection metadata on bijection-typed
  // bindings. The classifier and downstream code (matPushfwd's
  // resolveFnBody, density.walkPushfwd) consult
  // `binding.bijection = { fName, fInvName, logVolume }`. fName /
  // fInvName point at lifted function bindings; logVolume is either
  // `{ kind: 'fn', name }` (function binding) or `{ kind: 'scalar',
  // value }` (literal scalar — for volume-preserving maps).
  for (const [, binding] of bindings) {
    if (binding.type !== 'bijection') continue;
    const ast = binding.node && binding.node.value;
    if (!ast || ast.type !== 'CallExpr' || !Array.isArray(ast.args)
        || ast.args.length !== 3) continue;
    const fA = ast.args[0], fIA = ast.args[1], lvA = ast.args[2];
    if (!fA || fA.type !== 'Identifier') continue;
    if (!fIA || fIA.type !== 'Identifier') continue;
    let logVolume;
    if (lvA.type === 'Identifier') {
      logVolume = { kind: 'fn', name: lvA.name };
    } else if (lvA.type === 'NumberLiteral') {
      logVolume = { kind: 'scalar', value: +lvA.value };
    } else {
      // inlineBijectionLift should have lifted any non-trivial shape;
      // unrecognised shape leaves the bijection without metadata and
      // density-side dispatch reports a clear error.
      continue;
    }
    binding.bijection = { fName: fA.name, fInvName: fIA.name, logVolume } as {
      fName: string; fInvName: string; logVolume: any;
      registryName?: string;
      paramIRs?: Record<string, any>;
      stubForward?: boolean;
      label?: string;
    };
    // Phase 5.1 Session 5e — synthetic MvNormal-lowering marker.
    //
    // `lift.inlineMvNormalLift` rewrites `MvNormal(mu, cov)` IR to
    // `pushfwd(<bij>, <iid>)` and emits a synthetic bijection binding
    // marked via `__mvnormalLowering = {muIR, covIR}`. The loop above
    // populates the AST-path metadata (fName / fInvName / logVolume)
    // from the synthetic `bijection(fn(_), fn(_), 0.0)` stubs as for
    // any user-written bijection; THIS block layers the §22 registry
    // contract on top — additively, per the load-bearing invariant
    // documented in resolveBijectionMeta (line ~2090).
    //
    // The marker is the single source of truth: lift recognises the
    // MvNormal shape and attaches __mvnormalLowering; the construction
    // loop here forwards it into binding.bijection.{registryName,
    // paramIRs} without itself trying to recognise MvNormal patterns.
    // Loose coupling: lift owns AST recognition, derivations owns the
    // registry-binding contract.
    //
    // Fixed factors use the ordinary lazy value resolver once per context.
    // Keep parameter-dependent covariance on its existing inline path and
    // remove the unused candidate before classification can consume it.
    if ((binding as any).__mvnormalLowering) {
      const m = (binding as any).__mvnormalLowering;
      const factor = m.factorName && bindings.get(m.factorName);
      const fixedFactor = factor && factor.phase === 'fixed';
      if (factor && !fixedFactor) bindings.delete(m.factorName);
      binding.bijection.registryName = 'affine';
      // The fn(_) forward is a placeholder: only the registry map is real.
      binding.bijection.stubForward = true;
      binding.bijection.paramIRs = {
        L: fixedFactor
          ? { kind: 'ref', ns: 'self', name: m.factorName }
          : { kind: 'call', op: 'lower_cholesky', args: [m.covIR] },
        b: m.muIR,
      };
    }
    // Synthetic affine-pushforward marker (P3). Two lifts attach it:
    // `lift.inlineLocscaleAffineLift` for `locscale(base, shift, scale)` with
    // a matrix scale, and `lift.inlinePushfwdAffineLift` for the explicit
    // `pushfwd(x -> L * x + b, base)` spelling. Both rewrite to
    // `pushfwd(<bij>, base)` and mark the synthetic bijection with
    // `{LIR, bIR}`. Unlike MvNormal (given `cov`, so L = lower_cholesky(cov)),
    // both are given the affine matrix DIRECTLY, so paramIRs.L = LIR with no
    // cholesky wrap. b is the shift vector.
    const affineLowering = (binding as any).__locscaleAffineLowering
      || (binding as any).__pushfwdAffineLowering;
    if (affineLowering) {
      binding.bijection.registryName = 'affine';
      binding.bijection.stubForward = true;
      binding.bijection.paramIRs = { L: affineLowering.LIR, b: affineLowering.bIR };
    }
    // Keep a coordinatewise affine map outside its base measure's trace.
    // Scalar parameters avoid constructing a dense diagonal matrix per atom.
    const diagonalLowering = (binding as any).__pushfwdDiagonalAffineLowering;
    if (diagonalLowering) {
      binding.bijection.registryName = 'diagonal_affine';
      binding.bijection.paramIRs = diagonalLowering.shiftVectorIR
        ? { scale: diagonalLowering.scaleIR, shiftVector: diagonalLowering.shiftVectorIR,
          size: diagonalLowering.sizeIR }
        : { scale: diagonalLowering.scaleIR, shift: diagonalLowering.shiftIR,
          size: diagonalLowering.sizeIR };
      if (diagonalLowering.label) binding.bijection.label = diagonalLowering.label;
    }
  }

  const derivations = Object.create(null);

  // Initial classification — every binding considered independently.
  // We resolve cross-binding ref validity in a follow-up pass so a
  // dropped derivation can cascade: if A depends on B and B becomes
  // unsupported, A also drops.
  for (const [name, binding] of bindings) {
    // fixedValues hasn't been populated yet — pass undefined so
    // classifyDerivation falls back to its legacy AST-walk for
    // constant resolution. A second classification pass below
    // re-tries unclassified bindings with the populated fixedValues
    // so classifiers like classifyIid can pick up binding-ref size
    // arguments.
    const d = classifyDerivation(binding, bindings);
    if (d) {
      derivations[name] = d;
    }
  }

  yield;
  // Self-contain reified `functionof` bodies over their implicit
  // boundaries. `functionof(<expr>)` auto-promotes the free `elementof`
  // leaves of <expr> to its parameters (lift.canonicalizeImplicitBoundaries),
  // but the stored body may still reference the INTERMEDIATE deterministic
  // value bindings between the body root and those leaves — e.g.
  // `f = functionof(y)` with `y = x^2` stores body = `ref y`, boundary = {x}.
  // Every consumer that APPLIES the function binds only the boundary params,
  // then evaluates the body: the fixed-phase folder (fixed-values
  // `__resolveFnBody` → sampler `_broadcastApply`) and the materialiser
  // (`inlineCallableRefs` → `matEvaluate`). A bare `ref y` is unresolvable
  // there — fixed phase gives up SILENTLY (the binding is then misclassified
  // and crashes at materialise), and the materialiser throws "no derivation
  // for 'y'". Inline the intermediate value bindings down to the boundary
  // set now, exactly as a reified kernel inlines its derived distribution
  // parameters to its boundaries (materialiser-shared.inlineBoundaryDerivations).
  // The inliner's guard leaves elementof/external leaves (the boundaries) and
  // any stochastic / measure-derivation ref as refs — only deterministic
  // value bindings inline — so a self-contained body results without baking
  // in an unevaluable input or a draw. Placeholder-param functionofs (user
  // `(a, b) -> …` fns) carry `%local` body refs and no binding-sourced
  // boundary, so they are skipped. Lazy require avoids the derivations →
  // materialiser-shared → orchestrator → derivations CJS cycle.
  {
    const { inlineBoundaryDerivations } = require('./materialiser-shared.ts');
    const inlineCtx = { bindings, derivations };
    const inputMemo = new Map();
    const selfContained = new Set<string>();
    for (const [fnName, binding] of bindings) {
      // Only `functionof` bindings. A `kernelof` also lowers to an
      // `ir.op === 'functionof'` reified scope, but a reified kernel keeps
      // its body a bare ref by design — its boundaries are fed and its
      // derived params inlined LATE by the density walker / matClm, and the
      // generative-kernel recogniser reads the bare-ref body. Inlining here
      // would corrupt that path (see generative-kernel-broadcast tests).
      if ((binding as any).type !== 'functionof') continue;
      const ir = binding.ir;
      if (!ir || ir.kind !== 'call' || ir.op !== 'functionof') continue;
      if (!Array.isArray(ir.params) || !Array.isArray(ir.paramSources) || !ir.body) continue;
      const boundary = new Set<string>();
      for (let i = 0; i < ir.paramSources.length; i++) {
        const s = ir.paramSources[i];
        if (s && s.kind === 'binding') boundary.add(ir.params[i]);
      }
      if (boundary.size === 0) {
        // Placeholder params (a user `(a, b) -> …`) normally leave `%local`
        // refs in the body, so there is nothing to self-contain. The one
        // exception is a body whose ROOT is a hoisted ref:
        // `pw(mass, cost) = f(mass, cost)` stores body = `ref __anonK` with
        // `__anonK = f(_mass_, _cost_)`, so the formals sit behind the ref and
        // a consumer that binds them in the BODY (density.ts's walkWeighted)
        // substitutes nothing and is left evaluating a bare measure-shaped
        // ref. Unwrap the root ref chain, then inline the refs BELOW the root
        // that likewise carry a formal — a nested reification's applied body
        // arrives as a tree of such clones, none of which resolves standalone
        // (see `_inlineFormalCarryingRefs`). Refs carrying no formal are left
        // alone, so no standalone-resolvable subgraph is spliced in.
        const formals = new Set<string>(ir.params);
        const mentionsFormal = _makeMentionsFormal(formals, bindings);
        const newLocalBody = _inlineFormalCarryingRefs(
          _unwrapHoistedFormalRoot(ir.body, formals, bindings, derivations, mentionsFormal),
          bindings, mentionsFormal);
        if (newLocalBody !== ir.body) {
          binding.ir = Object.assign({}, ir, { body: newLocalBody });
          selfContained.add(fnName);
        }
        continue;
      }
      // An input leaf stops expansion even when absent from the cut.
      // Functions cutting only such leaves share one expansion context.
      // A boundary on a computed binding must get a private expansion.
      const inputsOnly = [...boundary].every(name => {
        const input = bindings.get(name)?.ir;
        return !derivations[name] && input?.kind === 'call'
          && (input.op === 'elementof' || input.op === 'external');
      });
      const newBody = inlineBoundaryDerivations(ir.body, boundary, inlineCtx,
        { valueLets: true, plainMemo: inputsOnly ? inputMemo : undefined });
      if (newBody !== ir.body) {
        binding.ir = Object.assign({}, ir, { body: newBody });
        selfContained.add(fnName);
      }
    }

    // A user call a body still holds (lift keeps one whose shared argument
    // reads the function's own input) is reduced here by the IR inliner, its
    // shared arguments in a `let`, once every callee body is self-contained.
    // Every reader of a function body, scan and broadcast callables included,
    // then meets no named call, which the worker could not resolve.
    const inlineCalls = _userCallInliner(bindings);
    for (const [fnName, binding] of bindings) {
      if ((binding as any).type !== 'functionof') continue;
      const ir = binding.ir;
      if (!ir || ir.kind !== 'call' || ir.op !== 'functionof' || !ir.body) continue;
      const body = inlineCalls(ir.body);
      if (body !== ir.body) {
        binding.ir = Object.assign({}, ir, { body });
        selfContained.add(fnName);
      }
    }

    // A lambda used directly as a callback has no binding of its own.
    // Once lift has left a call for the IR inliner, also close those
    // callbacks before their enclosing derivations reach the evaluator.
    if (hasDeferredCalls) {
      const { mapIR } = require('./ir-walk.ts');
      for (const [name, binding] of bindings) {
        const ir = binding.ir;
        if (ir?.kind !== 'call' || binding.type === 'functionof') continue;
        const closed = mapIR(ir, (n: any) => {
          if (n?.op !== 'functionof' || !n.body || !n.params?.length
              || n.paramSources?.some((s: any) => s.kind === 'binding')) return n;
          const body = _inlineUserCalls(n.body, bindings);
          return body === n.body ? n : { ...n, body };
        });
        if (closed === ir) continue;
        binding.ir = closed;
        const d = classifyDerivation(binding, bindings);
        if (d) derivations[name] = d;
      }
    }

    // Re-classify the reweighting bindings that read a body this pass just
    // rewrote. Spec §06 lets `weighted`'s weight be "a function of the variate
    // x of M", and spec §04 makes a reified `functionof` such a function — but
    // the classification loop above ran BEFORE the inlining, so
    // `_classifyWeightedByFunction` snapshotted the pre-inlining body. For a
    // reified weight that body is a bare `ref <intermediate>` (e.g.
    // `functionof(y, x = x)` with `y = x^2` stores `ref y`), so the parameter
    // substitution matched nothing and the weight kept a ref to an
    // intermediate whose own derivation the cascade-prune then dropped for
    // referencing the parametric boundary — taking the weighted binding and
    // every measure above it down with it. Re-classifying against the now
    // self-contained body yields the same weightIR a user-authored
    // `weighted(x -> …, M)` produces.
    if (selfContained.size > 0) {
      for (const [name, binding] of bindings) {
        const ir = binding.ir;
        if (!ir || ir.kind !== 'call') continue;
        if (ir.op !== 'weighted' && ir.op !== 'logweighted') continue;
        const w = Array.isArray(ir.args) && ir.args[0];
        // A weight lambda that calls a rewritten function snapshotted its
        // pre-inlining body too (lift leaves a call whose shared arguments
        // read the lambda's input to the IR inliner).
        const reads = w && w.kind === 'ref' && w.ns === 'self' ? selfContained.has(w.name)
          : w && w.kind === 'call' && w.op === 'functionof' && _callsAny(w.body, selfContained);
        if (!reads) continue;
        const d = classifyDerivation(binding, bindings);
        if (d) derivations[name] = d;
      }
    }
  }

  // Fixed-phase value resolution is DEMAND-DRIVEN (engine-concepts §17.1).
  // `fixedValues` is a lazy, memoised, cycle-guarded resolver (FixedValues
  // — see fixed-values.ts), NOT an eager map. A binding's fixed value is
  // computed only when a consumer first asks for it — a shape const-eval
  // during pass-2 classification, the dead-end diagnostic below, or a
  // worker-env push at materialise time — then cached. The per-binding
  // evaluation logic (formerly the eager `while (progress)` sweep here)
  // lives verbatim in FixedValues._compute. `fixedValues` exposes a
  // Map-compatible surface (.has / .get / iterate) so the ~100 downstream
  // consumers that read it as a Map are untouched; only WHEN values are
  // computed changed (eager-sweep → first-demand).
  //
  // `resolveMeasureRef` and `isMeasureBinding` are defined / available
  // here (they also consult `derivations` / `expandMeasureIR`) and are
  // injected into the resolver below.
  const samplerLib = require('./sampler.ts');
  // resolveMeasureRef closure threaded through evaluateExpr → evaluateRand
  // → the measure walker (sampler.walk). When the walker hits a
  // `(ref self <name>)` for a measure operand it consults this to recover
  // the measure IR.
  //
  // Two paths here. For named bindings that classify as a measure
  // derivation (sample / record / iid / weighted / alias), use
  // expandMeasureIR — this canonicalises through the derivation
  // graph, turning e.g. `prior = lawof(record(theta1=draw(M1),
  // theta2=draw(M2)))` into the sampleable `joint(theta1=M1,
  // theta2=M2)` shape that the walker can sample directly. For
  // anonymous lift-introduced bindings or any case expandMeasureIR
  // can't resolve, fall back to the raw lowered IR — those tend to
  // already be primitive distribution calls that the walker handles.
  function resolveMeasureRef(refName: any) {
    const b = bindings.get(refName);
    // Sampling a reified value needs its graph, including repeated draws.
    // The density expander erases these scopes when it builds product factors.
    if (b?.ir && (b.ir.kind === 'ref'
        || ['lawof', 'draw', 'record', 'vector', 'joint', 'iid',
          'weighted', 'logweighted', 'normalize'].includes(b.ir.op))) return b.ir;
    const expanded = expandMeasureIR(refName, derivations);
    if (expanded) return expanded;
    return (b && b.ir) || null;
  }

  // Declared here (ahead of its other push sites below) so FixedValues
  // can share it: a real evaluation throw (domain refusal, engine bug)
  // becomes a diagnostic on the binding instead of a silent UNRESOLVED.
  const diagnostics: any[] = [];
  function bindingLoc(name: any) {
    const b = bindings.get(name);
    return (b && b.node && b.node.loc) || undefined;
  }

  const fixedValues = new FixedValues({
    bindings,
    derivations,
    resolveMeasureRef,
    isMeasureBinding,
    samplerLib,
    expandMeasureIR,
    collectSelfRefs,
    lowerExpr,
    diagnostics,
    bindingLoc,
    moduleRegistry: options.moduleRegistry,
  });

  // Second classification pass. Classifiers that depend on
  // constant-resolution of a fixed-phase binding (e.g. classifyIid
  // resolving `iid(M, n)` where `n = lengthof(data)` is a fixed-phase
  // binding) can succeed here even though the first pass ran with the
  // derivations table still incomplete: `fixedValues` is the lazy
  // resolver (FixedValues), so `resolveConstant(n, …, fixedValues)`
  // computes `n` (and only `n`'s subgraph) ON DEMAND now that pass-1
  // derivations exist. Only re-classify bindings that didn't already get
  // a derivation in pass 1 — a pass-1 classification may be load-bearing
  // (e.g. a `vector(...)`
  // sample call to an `array` kind), which we don't want to clobber.
  for (const [name, binding] of bindings) {
    if (derivations[name]) continue;
    const d = classifyDerivation(binding, bindings, fixedValues);
    if (d) derivations[name] = d;
  }

  yield;
  // Every classification pass has run, so a product base's coordinate or step
  // structure is available to lower a projection over it, and a dropped
  // component's derivation exists so its total mass can be certified.
  _projectProductBases(bindings, derivations);
  _carryProjectionDroppedMass(bindings, derivations);

  // Classification diagnostics. "No derivation" is a heavily
  // overloaded state — inputs (`elementof`), callables (`functionof`,
  // `kernelof`, `bijection`), likelihood objects, and parametric-
  // /stochastic-phase variates all legitimately have none, and the
  // cascade-prune below routinely (by design) drops parametric
  // stochastic derivations that the viewer then re-plots via the
  // implicit-`kernelof` escape hatch. So a "dropped derivation" is
  // NOT a failure signal — testing proved it false-positives on every
  // ordinary `x ~ Normal(mu = elementof, …)` model.
  //
  // The one UNAMBIGUOUS silent-failure mode is the fixed-phase dead
  // end: a fixed-phase VALUE computation that ends with neither a
  // fixedValues entry (pre-eval gave up) nor a derivation (classifier
  // gave up). A deterministic expression that produces nothing is an
  // engine gap, not a modelling choice. (Fixed phase rules out draws;
  // callable / measure-object binding types are excluded — those are
  // legitimately underived.) This precisely names the root cause —
  // e.g. `vadd = broadcasted(add)` in the explicit-`broadcasted` +
  // `disintegrate` model whose whole downstream graph silently
  // vanished — instead of the user hitting a confusing plot-time
  // error far from the cause. The broader stochastic-side overloading
  // is real debt tracked for the derivation-kind unification refactor.
  // (`diagnostics` declared above, ahead of `fixedValues`.)
  // Binding types that are "legitimately underived" — they hold
  // first-class objects (callables, measures, likelihoods, raw
  // inputs) whose value isn't a sample-able derivation. The
  // dead-end check below skips these. Callable types route through
  // `isCallableLikeBindingType` so adding a new callable producer
  // (e.g. a future first-class `fchain`-via-aggregate combinator)
  // updates one place, not seven.
  function _isObjectBindingType(t: string): boolean {
    // 'module': a `standard_module(...)` / `load_module(...)` binding is a
    // namespace handle (spec §11), never a value. Without it every model
    // that names a standard module drew a spurious "produced no value —
    // this is an engine gap" error.
    if (t === 'input' || t === 'data' || t === 'lawof' || t === 'likelihood' || t === 'module') return true;
    return isCallableLikeBindingType(t);
  }
  // (`bindingLoc` declared above, ahead of `fixedValues`.)

  // Spec §06 `ksuperpose`: N "need not be statically known". The analyzer's
  // AST rewrite needs N while it runs, so it leaves a runtime-N mixture
  // standing; this is the first point where the weight vector's VALUE — hence
  // its length — exists, because `fixedValues` is now built. The pass
  // synthesises the same component graph the static rewrite writes, so
  // density, mass, `normalize` and the per-output-index component draw are
  // the reviewed ones (see ksuperpose-runtime.ts). It runs BEFORE the
  // cascade-prune so its synthesised bindings are pruned like any other, and
  // a third classification pass follows for the wrappers above the mixture
  // (`normalize`, `weighted`) that could not classify while it had none.
  const ksRuntime = require('./ksuperpose-runtime.ts').expandRuntimeKsuperpose(
    bindings, derivations, fixedValues, diagnostics);
  if (ksRuntime.changed) {
    for (const [name, binding] of bindings) {
      if (derivations[name]) continue;
      const d = classifyDerivation(binding, bindings, fixedValues);
      if (d) derivations[name] = d;
    }
  }
  // Roots refused with a located diagnostic. Bindings that reach one skip the
  // catch-all messages below.
  const refusedNames = new Set<string>(ksRuntime.refused);

  // Cascade-prune: drop any derivation whose refs aren't satisfiable.
  // Runs AFTER pre-eval so refs to fixed-phase value bindings (whose
  // derivations were dropped because the value is opaque / a record)
  // count as resolvable through fixedValues — without this, a
  // sample derivation like `Normal(mu=get_field(ref(rp), "theta1"))`
  // gets pruned the moment pre-eval drops rp's derivation.
  // The input each pruned derivation could not feed, for its diagnostic.
  const unresolvedInput = new Map<string, string>();
  let changed = true;
  while (changed) {
    changed = false;
    for (const name of Object.keys(derivations)) {
      yield;
      if (!derivationRefsValid(derivations[name], derivations, bindings, fixedValues, name, unresolvedInput)) {
        delete derivations[name];
        changed = true;
      }
    }
  }

  // Cycle detection over the derivation dependency graph. FlatPPL modules
  // are DAGs (spec §04): a binding may not depend on itself. A cyclic
  // deterministic derivation — `f = f` (alias whose `from` is `f`),
  // `f = f + 1` (evaluate whose IR refs `f`), a mutual `a = b; b = a` —
  // otherwise survives classification and makes the materialiser recurse
  // without bound: matAlias returns getMeasure(self) synchronously (stack
  // overflow) and matEvaluate self-chains a promise ("Chaining cycle
  // detected"). Drop every derivation on a cycle and emit an actionable
  // diagnostic instead of shipping a non-terminating derivation. Edges run
  // only to names that themselves carry a derivation — callables, boundary
  // inputs and draws have none, so they can't close a cycle and the ordinary
  // DAG is left untouched (an over-prune would surface as a lost derivation
  // in the suite).
  function _derivationDepNames(d: any): string[] {
    const deps = new Set<string>();
    const addName = (n: any) => { if (typeof n === 'string') deps.add(n); };
    const addIR = (ir: any) => { if (ir) for (const r of collectSelfRefs(ir)) deps.add(r); };
    addName(d.from); addName(d.measureName); addName(d.bodyName);
    if (Array.isArray(d.fromNames)) d.fromNames.forEach(addName);
    if (Array.isArray(d.elems)) d.elems.forEach(addName);
    if (d.fields) for (const k in d.fields) addName(d.fields[k]);
    if (Array.isArray(d.branches)) for (const b of d.branches) if (b && b.ref != null) addName(b.ref);
    addIR(d.ir); addIR(d.distIR); addIR(d.weightIR); addIR(d.obsIR); addIR(d.pointIR); addIR(d.bodyIR);
    if (Array.isArray(d.argIRs)) for (const ir of d.argIRs) addIR(ir);
    if (d.kwargIRs) for (const k in d.kwargIRs) addIR(d.kwargIRs[k]);
    return Array.from(deps).filter(
      (n) => Object.prototype.hasOwnProperty.call(derivations, n));
  }
  const cyclicNames = new Set<string>();
  {
    const GREY = 1, BLACK = 2;
    const color: Record<string, number> = Object.create(null);
    const onCycle = cyclicNames;
    const stack: string[] = [];
    const dfs = (nm: string): void => {
      color[nm] = GREY; stack.push(nm);
      for (const dep of _derivationDepNames(derivations[nm])) {
        if (color[dep] === GREY) {
          // Back-edge: the stack from `dep` to the top is a cycle.
          for (let i = stack.length - 1; i >= 0; i--) {
            onCycle.add(stack[i]);
            if (stack[i] === dep) break;
          }
        } else if (color[dep] !== BLACK) {
          dfs(dep);
        }
      }
      stack.pop(); color[nm] = BLACK;
    };
    for (const name of Object.keys(derivations)) if (!color[name]) dfs(name);
    for (const name of onCycle) {
      delete derivations[name];
      diagnostics.push({
        severity: 'error',
        message: `Binding '${name}' is part of a dependency cycle — it depends on `
          + `itself, directly or transitively. FlatPPL modules are acyclic `
          + `(spec §04); a binding may not be defined in terms of itself. Break `
          + `the cycle. Plotting '${name}' or anything depending on it will fail.`,
        loc: bindingLoc(name),
      });
    }
  }

  // An iid size computed from fixed data that does not fold to a constant
  // drops the iid and every binding above it. Name the binding and its size
  // here. The posterior catch-all would otherwise blame the prior's shape.
  for (const [name, b] of bindings) {
    const iidIR = b?.ir;
    if (derivations[name] || !iidIR || !isCallOp(iidIR, 'iid', null) || iidIR.args.length < 2) continue;
    if (iidDims(iidIR, bindings, fixedValues)) continue;
    const sizeIRs = iidIR.args.slice(1);
    const sizeRefs = sizeIRs.flatMap((a: any) => [...collectSelfRefs(a)]);
    // A size over inputs or draws is legitimately open (a kernel's boundary).
    // A failed or refused dependency already carries its own diagnostic.
    if (!sizeRefs.every((r: string) => bindings.get(r)?.phase === 'fixed'
        && !fixedValues.failure(r) && !refusedNames.has(r))) continue;
    let shown = name;
    for (const [n, d] of bindings) {
      if (d?.ir?.op === 'draw' && isSelfRef(d.ir.args?.[0]) && d.ir.args[0].name === name) {
        shown = n;
        break;
      }
    }
    const { renderExprShort } = require('./dag.ts');
    const sizeAst = b.node?.value?.args?.length === iidIR.args.length
      ? b.node.value.args.slice(1) : null;
    const sizeText = sizeAst ? sizeAst.map((a: any) => renderExprShort(a, 80)).join(', ') : '';
    refusedNames.add(name);
    diagnostics.push({
      severity: 'error',
      message: `Binding '${shown}' has no value: its iid size`
        + (sizeText ? ` \`${sizeText}\`` : '')
        + ` does not resolve to a constant non-negative integer. Plotting `
        + `'${shown}' or anything depending on it will fail.`,
      loc: bindingLoc(shown),
    });
  }

  // A score can still have a fixed value after pruning. Only diagnose
  // unsupported queries once both routes have declined them.
  for (const [name, b] of bindings) {
    if (derivations[name] || b?.phase !== 'fixed' || _isObjectBindingType(b.type) || refusedNames.has(name)) continue;
    const limitation = likelihoodScoreLimitation(b.ir, bindings);
    if (!limitation || fixedValues.has(name) || fixedValues.failure(name)) continue;
    refusedNames.add(name);
    diagnostics.push({ severity: 'error', message: limitation.message, loc: bindingLoc(name) });
  }

  // A refused root takes every binding above it down with it: the
  // cascade-prune above has just dropped their derivations. Each would then
  // draw a catch-all message below on top of the located refusal that already
  // names the cause. This runs AFTER the prune because a wrapper still HELD
  // its derivation when the root was refused, and a pre-prune walk would
  // therefore skip it.
  if (refusedNames.size > 0) {
    let grew = true;
    while (grew) {
      grew = false;
      for (const [name, b] of bindings) {
        if (refusedNames.has(name) || !b || !b.ir || derivations[name]) continue;
        for (const r of collectSelfRefs(b.ir)) {
          if (refusedNames.has(r)) { refusedNames.add(name); grew = true; break; }
        }
      }
    }
  }

  // Loud-fail a pruned posterior. A `bayesupdate` binding left without a
  // derivation was cascade-pruned because its prior is not the law of the
  // likelihood's boundary draws — the H1 boundary-conflation scar zone
  // (ARCHITECTURE.md "Measure-algebra scar zones"). The engine materialises only
  // `bayesupdate(L, lawof(draws))` and the disintegration idiom; a hand-built
  // `joint` prior over free `elementof` params (the spec's own
  // 06-measure-algebra.md "Posterior construction" example) otherwise vanishes
  // SILENTLY. Surface it rather than drop it (TODO-flatppl-js §06). Unlike the
  // routinely-pruned parametric stochastic variates, a top-level posterior
  // disappearing is never an intended modelling outcome.
  for (const [name, b] of bindings) {
    if (!b || b.type !== 'bayesupdate') continue;
    if (derivations[name]) continue;
    if (refusedNames.has(name)) continue;
    const input = unresolvedInput.get(name);
    if (input != null) {
      diagnostics.push({
        severity: 'error',
        message: `Posterior '${name}' (bayesupdate) could not be materialised: its likelihood `
          + `reads '${input}', which the engine can neither feed from the prior nor evaluate.`,
        loc: bindingLoc(name),
      });
      continue;
    }
    diagnostics.push({
      severity: 'error',
      message: `Posterior '${name}' (bayesupdate) could not be materialised: its `
        + `prior is not the law of the likelihood's boundary draws. The engine `
        + `supports bayesupdate(L, lawof(draws)) and the disintegration idiom `
        + `(jointchain → disintegrate → likelihoodof → bayesupdate), but not a `
        + `hand-built joint prior over free elementof parameters (see `
        + `flatppl-design 06-measure-algebra.md "Posterior construction"; `
        + `measure-algebra audit, 2026-06, H1). Rebuild the posterior via disintegration.`,
      loc: bindingLoc(name),
    });
  }

  // Malformed pushfwd (arguments reversed). "No derivation" is
  // legitimately silent for a bare non-pushfwd shape — classifyPushfwd
  // returns null for plenty of not-this-op inputs. But a pushfwd(f, M)
  // whose two named arguments are BOTH self-refs, with M resolving to
  // something that can only ever be a VALUE function (never a measure or
  // kernel), can never classify — spec §06's table gives pushfwd's
  // arguments as `f, M`, a function first and the measure second
  // (06-measure-algebra.md). That shape is unambiguously reversed, not
  // merely unsupported, so it gets a named diagnostic instead of the
  // binding surfacing the generic (and here misleading) "engine gap"
  // dead-end message below. A legal-but-not-callable f paired with a REAL
  // measure M (mLooksLikeFunction false) is untouched here — same
  // fall-through classifyPushfwd already gives it. So is the spec-legal
  // "uniform kernel extension" (§06: "pushfwd(f, K) denotes θ ↦
  // pushfwd(f, κ(θ))" — a kernel is itself a valid M) — see
  // `_mSlotIsFunctionShaped` for how that's told apart from a genuine
  // value function. Names flagged here are recorded in
  // `malformedPushfwdNames` so the generic fixed-phase dead-end check
  // below (which would otherwise ALSO fire, with a misleading "engine
  // gap" message for what is really a swapped-argument typo) skips
  // them — same pattern as `cyclicNames`.
  const malformedPushfwdNames = new Set<string>();
  for (const [name, b] of bindings) {
    if (!b || !b.ir || b.ir.kind !== 'call' || b.ir.op !== 'pushfwd') continue;
    if (derivations[name]) continue;
    if (!Array.isArray(b.ir.args) || b.ir.args.length !== 2) continue;
    const [fIR, mIR] = b.ir.args;
    if (!isSelfRef(fIR) || !isSelfRef(mIR)) continue;
    if (!_mSlotIsFunctionShaped(mIR, bindings)) continue;
    malformedPushfwdNames.add(name);
    // Display the user's own spelling, not a lift-synthesized anon
    // binding name — `inlinePushfwdLift` desugars a bare builtin f
    // (e.g. `exp`) to a `fn(exp(_))` anon binding and tags it with
    // `builtinSourceName` for exactly this.
    const displayName = (ref: any) => {
      const rb = bindings.get(ref.name);
      return (rb && rb.builtinSourceName) || ref.name;
    };
    const fDisplay = displayName(fIR);
    const mDisplay = displayName(mIR);
    diagnostics.push({
      severity: 'error',
      message: `Binding '${name}' calls pushfwd(${fDisplay}, ${mDisplay}), but `
        + `pushfwd's arguments are (f, M) — a function first, the measure `
        + `second (spec §06). '${mDisplay}' is function-shaped here, not a `
        + `measure or kernel, so the arguments look reversed. Did you mean `
        + `pushfwd(${mDisplay}, ${fDisplay})?`,
      loc: bindingLoc(name),
    });
  }

  // Fixed-phase dead end (mode b). A fixed-phase value computation
  // must end up either resolvable (fixedValues) or classified
  // (derivations); neither means the engine silently gave up on a
  // deterministic computation.
  //
  // Demand-driven note (§17.1): with the lazy resolver this `.has(name)`
  // is the ONE intentional bounded forcing point. It resolves only
  // bindings that are fixed-phase AND not object-typed AND have no
  // derivation — exactly the set the old eager sweep would have left
  // without a value (an engine gap). Bindings with a derivation are
  // skipped above, so this never force-resolves the common case. The
  // headline laziness win (`A = load_huge_matrix(); B = expensive(A)`
  // never displayed) holds whenever A/B carry a derivation or are
  // object-typed; a *bare* underived fixed-phase value binding is still
  // resolved here, same as before. Fully eliminating that residual would
  // need a reachability-from-plotted-target gate not available at build
  // time — deferred (TODO §06).
  for (const [name, b] of bindings) {
    if (!b || b.phase !== 'fixed') continue;
    if (_isObjectBindingType(b.type)) continue;         // legit underived
    // An alias of a callable or likelihood is consulted by name like
    // the original object. Only the bare reference qualifies. A computed
    // kernel such as `pushfwd(exp, K)` is a real classification gap.
    if (b.ir?.kind === 'ref'
        && (b.inferredType?.kind === 'function' || b.inferredType?.kind === 'kernel'
          || b.inferredType?.kind === 'likelihood')) continue;
    // A joint of kernels is applied by name (§06), with no value of its own.
    if (isKernelJoint(b, bindings)) continue;
    // Sets are first-class metadata, not sampled values. Only builtin calls
    // qualify; a user callable shadowing a set constructor still needs a value.
    if (b.ir?.kind === 'call' && !b.ir.target && !b.ir.callee
        && SET_CONSTRUCTORS.has(b.ir.op)) continue;
    if (derivations[name]) continue;
    if (cyclicNames.has(name)) continue;                // already flagged as a cycle, not an engine gap
    if (malformedPushfwdNames.has(name)) continue;      // already flagged as reversed pushfwd args
    if (refusedNames.has(name)) continue;               // already flagged at a refused root
    if (fixedValues.has(name)) continue;
    // The failed binding at the root already carries the located cause.
    if (fixedValues.failure(name)) continue;
    diagnostics.push({
      severity: 'error',
      message: `Fixed-phase binding '${name}' produced no value: the engine `
        + `could neither evaluate it (pre-eval) nor classify it `
        + `(derivation). This is an engine gap — the expression is `
        + `deterministic but unsupported. Plotting '${name}' or anything `
        + `depending on it will fail.`,
      loc: bindingLoc(name),
    });
  }

  // Spec §06 `markovchain` / `kscan`: a step kernel outside the
  // scalar-distribution scope this engine lowers is a located refusal, not a
  // binding that quietly gets no derivation. Runs here rather than in the
  // analyzer because it shares its shape reader (`describeStepKernel`) with
  // `classifyMarkovchain` / `classifyKscan` above, and that reader needs the
  // POST-LIFT bindings' IR — so the message and the classification cannot
  // disagree about what is lowerable.
  for (const d of require('./markovchain.ts')
    .checkTrajectoryKernels(bindings, fixedValues)) {
    diagnostics.push(Object.assign({ loc: bindingLoc(d.name) }, d));
  }

  // Same discipline for `broadcast(<jointchain-bodied kernel>, …)`: a step
  // spelling the recogniser declines otherwise leaves the binding classified
  // as a plain value evaluation and crashes inside the materialiser.
  for (const d of _kernelBroadcastShape.checkJointChainKernelSteps(bindings)) {
    diagnostics.push(Object.assign({ loc: bindingLoc(d.name) }, d));
    // The refused broadcast fell through every kernel-broadcast classifier
    // into a plain value evaluation, which materialises to an undefined
    // reply. Drop it so the refusal above is the only thing the user sees.
    delete derivations[d.name];
  }

  // Discrete map: walk through aliases to find each binding's leaf
  // sample step. evaluate-only bindings inherit the discreteness of
  // their inputs naively, but we treat them as continuous — arithmetic
  // on integer-valued samples produces fractional values via mul/div,
  // and even when it doesn't (a + 1) the user usually wants continuous
  // FD bins for a generic "transformed" view. Toggle-ability via opts
  // is a future refinement.
  const discrete = Object.create(null);
  for (const name of Object.keys(derivations)) {
    discrete[name] = isDiscreteAt(name, derivations);
  }

  // Expose the post-lift bindings alongside derivations so consumers
  // (the viewer's profile-plot path) can call signatureOf without
  // re-running the lift pass. Backward-compatible: existing callers
  // that destructure just { derivations, discrete } are unaffected.
  return { derivations, discrete, bindings, fixedValues, diagnostics,
    moduleRegistry: options.moduleRegistry };
}

/**
 * Classify a single binding into one of the three derivation kinds,
 * or null if it isn't sample-able under our current support set.
 *
 * The 'draw' case is the interesting one: it can resolve to either an
 * inline distribution call or an alias to another binding (the
 * underlying measure). A ref records an alias edge. The materialiser reads
 * the binding's draw type to distinguish a fresh coordinate from a rename.
 */
function classifyDerivation(
  binding: BindingInfo, bindings: Map<string, BindingInfo>, fixedValues?: any,
): Derivation | null {
  if (!binding || !binding.node || !binding.node.value) return null;

  // Read the lowered IR cached by liftInlineSubexpressions. The IR is
  // the canonical "what does this binding compute?" view — surface
  // forms like kernelof and fn have already been lowered to
  // functionof, so the classifier reads one shape per construct
  // instead of pattern-matching every surface variant.
  //
  // The legacy AST is still kept on the binding (binding.node.value
  // and binding.effectiveValue) for source-located helpers that need
  // language-level type judgements (isMeasureExpr,
  // resolveMeasureBaseName) and for things like rename refactoring.
  const rhsIR = binding.ir;
  const rhsAst = binding.effectiveValue || binding.node.value;
  if (!rhsIR) return null;

  if (binding.type === 'draw') {
    if (!rhsIR || rhsIR.kind !== 'call' || rhsIR.op !== 'draw') return null;
    const inner = normalizeMeasureIR((rhsIR.args && rhsIR.args[0]) || null, bindings);
    if (!inner) return null;
    // draw(<ref>): resolve the measure by name in a draw-owned context.
    if (inner.kind === 'ref' && inner.ns === 'self') {
      if (!bindings.has(inner.name)) return null;
      return { kind: 'alias', from: inner.name };
    }
    // draw(<inline-dist-call>): treat the inline dist as if it were
    // a freshly-named anonymous measure binding. We sample directly.
    if (inner.kind === 'call' && inner.op
        && SAMPLEABLE_DISTRIBUTIONS.has(inner.op)) {
      return { kind: 'sample', distIR: inner };
    }
    return null;
  }

  // 'bayesupdate' produces an importance-reweighted version of the
  // prior: posterior atoms ARE the prior atoms, with logWeights
  // shifted by per-atom log-likelihood. Per spec §sec:bayesupdate,
  //   bayesupdate(L, prior)  ≡  logweighted(fn(logdensityof(L, _)), prior)
  // and per spec §sec:likelihoodof,
  //   logdensityof(likelihoodof(K, obs), theta)  ≡  logdensityof(K(theta), obs)
  // So per atom i: logw_i = logdensityof(K_body[θ_i], obs), evaluated
  // by density.ts (logDensityConsumeN) on K's body with env carrying the
  // prior's atom (tally='clamped'). We carry that out at materialise time
  // rather than synthesising an intermediate logweighted IR — density.ts
  // already implements the lowered primitive.
  if (binding.type === 'bayesupdate') {
    return classifyBayesupdate(binding, bindings);
  }

  // 'lawof' is the dual of 'draw' for our purposes: lawof(<ref>) is
  // the measure that ref's variate is drawn from, so its samples
  // coincide with the ref's samples.
  //
  // The binding.type === 'lawof' tag identifies surface-level
  // lawof(...) bindings AND `disintegrate(...)` result prior bindings
  // (the analyzer tags both with type='lawof' in pass 3). The
  // disintegrate-result prior's effective RHS may be a non-lawof
  // measure expression — e.g. `joint(inner = inner)` synthesised
  // by the joint-shape decomposition. So when the IR isn't a
  // straight lawof, fall through to the MEASURE_OP_CLASSIFIERS
  // dispatch (joint, jointchain, etc.) below so the prior gets the
  // appropriate derivation kind.
  if (binding.type === 'lawof') {
    if (rhsIR && rhsIR.kind === 'call' && rhsIR.op === 'lawof'
        && rhsIR.args && rhsIR.args.length === 1) {
      const arg = rhsIR.args[0];
      if (arg.kind === 'ref' && arg.ns === 'self' && bindings.has(arg.name)) {
        return { kind: 'alias', from: arg.name };
      }
      // lawof(<non-ref>) — falls through to the generic dispatch.
    }
    // Fall through to MEASURE_OP_CLASSIFIERS for non-lawof IR shapes
    // produced by disintegrate's effective-value rewrite.
  }

  if (binding.type === 'call' || binding.type === 'literal' || binding.type === 'lawof') {
    // Canonicalise lawof / positional-Dirac before the SAMPLEABLE
    // check, so e.g. `m = Dirac(observed_data)` (positional) and
    // `m = lawof(some_value_binding)` (with value_binding fixed)
    // both classify on Dirac(value=...) — the engine's single
    // canonical form for point-mass measures.
    const normalizedRhsIR = normalizeMeasureIR(rhsIR, bindings);
    // Measure construction: call to a sampleable distribution.
    if (normalizedRhsIR && normalizedRhsIR.kind === 'call' && normalizedRhsIR.op
        && SAMPLEABLE_DISTRIBUTIONS.has(normalizedRhsIR.op)) {
      return { kind: 'sample', distIR: normalizedRhsIR };
    }

    // Multivariate sampleable distributions go through dedicated kind
    // handlers (matDirichlet etc.) — they produce vector atoms
    // (shape=[N, n]) rather than scalar atoms, and use closed-form
    // density walkers instead of the per-leaf logpdf dispatch in
    // walkLeaf.
    //
    // Post-5h-A, every lowerable `MvNormal` is rewritten at lift time to
    // its §22 decomposition `pushfwd(affine, iid(Normal, D))` — static
    // AND dynamic D (lengthof count-expr), positional and kwarg form —
    // so no MvNormal node survives to classification unless the gate
    // POSITIVELY refused it (matrix-form mean per spec §08; formals
    // outside a recognized composite). `kind='mvnormal'` is the clean
    // REFUSAL channel for those: matMvNormal (mat-multivariate.ts) is a
    // thin per-binding error, not a materialiser.
    const leafKind = normalizedRhsIR && normalizedRhsIR.kind === 'call'
      && LEAF_DISTRIBUTION_KINDS[normalizedRhsIR.op];
    if (leafKind) return { kind: leafKind, distIR: normalizedRhsIR } as Derivation;

    // Measure-algebra ops dispatch through MEASURE_OP_CLASSIFIERS
    // below. Each entry is one tightly-scoped handler that decides the
    // derivation kind (or returns null). New ops add one entry — no
    // edits to this dispatch loop.
    //
    // Operand type-checking still uses the original AST via
    // isMeasureExpr, since "this expression denotes a measure" isn't
    // determinable from bare IR shape (lawof / draw / certain
    // combinators are involved). The lowered IR tells us *which* op
    // we're matching; the AST tells us which operands are measures.
    const ast = binding.node.value;
    // Safety net: a non-scalar locscale that passed the analyzer pre-pass
    // (iid base) but that lift's affine gate could NOT route (dynamic D,
    // non-square scale, mismatched shift) survives here as an unrouted
    // `op:'locscale'` call. classifyDerivation reaches this point only AFTER
    // liftInlineSubexpressions, so a routed locscale is already a `pushfwd`
    // — anything still tagged `locscale` is genuinely unhandled. Fail loudly
    // with a locscale-tagged message rather than returning null (which would
    // silently drop the binding and surface a cryptic downstream error).
    if (rhsIR && rhsIR.kind === 'call' && rhsIR.op === 'locscale') {
      throw new Error(
        'locscale: could not statically determine the scale shape to lower this '
        + 'affine pushforward — use a nonzero scalar scale with a shift of the '
        + "variate's length, or an iid(<dist>, D) base with a static [D,D] scale "
        + 'and a length-D shift, or use pushfwd directly (spec §06)');
    }
    if (rhsIR && rhsIR.kind === 'call' && rhsIR.op != null
        && (MEASURE_OP_CLASSIFIERS as any)[rhsIR.op]) {
      const result = (MEASURE_OP_CLASSIFIERS as any)[rhsIR.op](
        rhsIR, ast, bindings, fixedValues);
      if (result) return result;
    }
    // Numeric array literal: lowered to (call vector lit lit ...).
    // Treated as static data, not samples — the cache stores the
    // values verbatim (length = array length, not SAMPLE_COUNT) and
    // the plot panel renders an index/value step plot rather than a
    // histogram. We accept only the simplest shape (every entry a
    // numeric lit) to keep the typing trivial; deeper shapes (nested
    // arrays, refs, computed entries) can be added later.
    if (rhsIR && rhsIR.kind === 'call' && rhsIR.op === 'vector'
        && Array.isArray(rhsIR.args) && rhsIR.args.length > 0) {
      const values: any[] = [];
      let allNumericLits = true;
      for (const a of rhsIR.args) {
        if (a && a.kind === 'lit' && typeof a.value === 'number') {
          values.push(a.value);
        } else {
          allNumericLits = false;
          break;
        }
      }
      if (allNumericLits) return { kind: 'array', values };

      // §03/§04: mixed/computed scalar entries still make one array value.
      // The evaluator packs numeric scalar cells as [samples, length].
      // Fixed scalar densities use materialisation rather than fixedValues;
      // arrays containing them need this same value route. Stochastic
      // reference-only vectors keep their joint derivation for law expansion.
      const t = binding.inferredType;
      if ((binding.phase === 'fixed' || binding.phase === 'stochastic')
          && t?.kind === 'array' && t.rank === 1
          && t.elem?.kind === 'scalar' && ['boolean', 'integer', 'real', 'complex'].includes(t.elem.prim)
          && (binding.phase === 'fixed'
            || rhsIR.args.some((a: any) => a.kind !== 'ref' || a.ns !== 'self'))
          && rhsIR.args.every((a: any) => isEvaluable(a, bindings))) {
        return { kind: 'evaluate', ir: rhsIR };
      }

      // Array literal whose elements are all self-refs to other
      // bindings — typically the result of liftInlineSubexpressions
      // turning `[draw(M_a), draw(M_b)]` into `[__anon_a, __anon_b]`.
      // Per spec §03/§06, this represents a value of array type whose
      // law is the array-shaped joint of the components' measures —
      // we materialise it as a tuple measure (struct-of-arrays
      // analogue of recordMeasure, but positional). Each ref must
      // have a derivation.
      let allRefs = true;
      const elems: any[] = [];
      for (const a of rhsIR.args) {
        if (a && a.kind === 'ref' && a.ns === 'self') {
          elems.push(a.name);
        } else {
          allRefs = false;
          break;
        }
      }
      if (allRefs && elems.length > 0) return { kind: 'tuple', elems };
    }
    // Bare ref to another binding: alias. Common after liftInline
    // hoists a measure-typed RHS into an anon and the user binding
    // becomes `name = ref(__anonN)` (e.g. `expected_obs =
    // forward_kernel(rand_pars)` lifts the substituted joint body
    // out, leaving expected_obs as a bare ref to the joint anon).
    // Without this, the evaluable fallthrough below mis-classifies it
    // as kind:'evaluate' and the per-atom evaluator chokes when the
    // ref target is a measure rather than a value.
    if (rhsIR && rhsIR.kind === 'ref' && rhsIR.ns === 'self'
        && bindings.has(rhsIR.name)) {
      return { kind: 'alias', from: rhsIR.name };
    }
    // `samples, _ = rand(iid(<composite M>, n), state)` destructures to
    // `tuple_get(<rand>, 0)`. The DRAW of a forward composite measure
    // (lawof of a broadcast/aggregate, a pushfwd, …) can't be sampled by
    // the per-draw measure walker (sampler.walk), but the batched materialiser can —
    // so route it there on demand (engine-concepts §11 (demand-driven composite rand)). Leaf
    // rand stays on the existing batched-leaf path (sampleLeafN via
    // pre-eval); the gate lives in classifyRandSample. Checked before the
    // generic `evaluate` fallback below (tuple_get is otherwise evaluable).
    {
      const randSample = classifyRandSample(rhsIR, bindings, fixedValues);
      if (randSample) return randSample;
    }
    // Deterministic arithmetic on cached samples.
    if (isEvaluable(rhsIR, bindings)) {
      return { kind: 'evaluate', ir: rhsIR };
    }
    return null;
  }

  // Reifications, modules, inputs, joints, likelihoods, bayesupdate: unsupported.
  return null;
}

// Unwrap the ROOT of a placeholder-param `functionof` body when
// liftInlineSubexpressions hoisted that root to an anonymous binding —
// `pw(mass, cost) = f(mass, cost)` stores body = `ref __anonK`. A consumer that
// binds the function's formals in the body (density.ts's walkWeighted) needs
// them visible there, so replace the root ref with its binding's IR.
//
// Only the root ref chain is unwrapped here; `_inlineFormalCarryingRefs` then
// handles the refs BELOW the root, under the same carries-a-formal test.
function _makeMentionsFormal(formals: Set<string>, bindings: any) {
  const carries = new Map<string, boolean>();
  function mentionsFormal(name: string, seen: Set<string>): boolean {
    if (carries.has(name)) return carries.get(name)!;
    if (seen.has(name)) return false;
    seen.add(name);
    const b = bindings && bindings.get(name);
    if (!b || !b.ir) return false;
    let found = false;
    (function scan(n: any): void {
      if (found || n == null || typeof n !== 'object') return;
      if (Array.isArray(n)) { n.forEach(scan); return; }
      if (n.kind === 'ref' && n.ns === '%local' && formals.has(n.name)) { found = true; return; }
      if (n.kind === 'ref' && n.ns === 'self' && n.name) {
        if (mentionsFormal(n.name, seen)) found = true;
        return;
      }
      for (const k in n) scan(n[k]);
    })(b.ir);
    carries.set(name, found);
    return found;
  }
  return (name: string) => mentionsFormal(name, new Set());
}

function _unwrapHoistedFormalRoot(
  ir: any, formals: Set<string>, bindings: any, derivations: any,
  mentionsFormal?: (name: string) => boolean,
): any {
  if (!mentionsFormal) mentionsFormal = _makeMentionsFormal(formals, bindings);
  let node = ir;
  const seenRoots = new Set<string>();
  while (node && node.kind === 'ref' && node.ns === 'self' && node.name) {
    const name = node.name;
    if (seenRoots.has(name)) break;             // cycle guard
    seenRoots.add(name);
    const drv = derivations
      && Object.prototype.hasOwnProperty.call(derivations, name) ? derivations[name] : null;
    // A measure or draw derivation must stay a ref for the density walker.
    if (drv && drv.kind !== 'evaluate') break;
    const target = bindings && bindings.get(name);
    if (!target || !target.ir || target.ir.kind !== 'call') break;
    if (target.ir.op === 'elementof' || target.ir.op === 'external') break;
    if (!mentionsFormal(name)) break;
    node = target.ir;
  }
  return node;
}

// Complete the body of a placeholder-param `functionof` by inlining every ref
// BELOW its root that names a formal-carrying binding.
//
// A weight function whose reified body applies a SECOND reification is the
// motivating shape (the amplitude-analysis spelling: `intensity_fn` traces a
// subgraph that applies `angular_tensors`). Spec §04 "Specifying reification
// boundaries" gives the applied semantics — "A specified boundary node `a` can
// be thought of as being substituted with a new node, generated via
// `elementof(valueset(a))`, in the reified graph" — and the lift already
// performs that substitution, hoisting the substituted CLONES of the inner
// traced graph to anonymous bindings. Those clones reference this function's
// `%local` formals, so they are inert standalone: a clone like `[_q_^2, _p_]`
// classifies as no derivation (a `vector` with computed elements is neither an
// all-literal array nor an all-ref tuple nor `isEvaluable`) and `fixedValues`
// cannot evaluate it either. Left as bare refs they make the body unresolvable,
// the cascade-prune drops the weight, and every measure above it goes with it.
//
// CARRYING A FORMAL is the whole criterion, and it is what makes this walk
// sound where an unguarded one is not. A binding that transitively mentions a
// formal has no meaning outside this body, so inlining it is forced and cannot
// expose anything new; a binding that carries none is resolvable on its own and
// stays a ref, so no reified callable's own traced subgraph gets spliced in
// (the failure mode #184 hit). No name is ever rewritten: the arguments were
// substituted by the lift, which is why a PERMUTED composition
// (`f(x, y) = g(b = x, a = y)`) reduces correctly.
//
// Draws and reified laws stay refs for the density walker. Value compositions
// and explicit measure constructors carrying a formal must inline: a lifted
// `weighted(p, Dirac(0))` has no standalone meaning while p is a local input.
// Callable bindings stay refs, preserving their separate reification scopes.
//
// The memo returns one shared node per binding, so a diamond in the graph stays
// a diamond rather than expanding exponentially.
function _inlineFormalCarryingRefs(
  ir: any, bindings: any, mentionsFormal: (name: string) => boolean,
): any {
  // As materialiser-shared.inlineBoundaryDerivations: a binding read more
  // than once is let-bound, but only around a value, never a measure root.
  const shared = require('./materialiser-shared.ts');
  const graph = _inlineFormalCarryingRefsAs(ir, bindings, mentionsFormal, true);
  if (graph && graph.op === 'let' && !shared.isPureValueIR(graph.body, { bindings })) {
    return _inlineFormalCarryingRefsAs(ir, bindings, mentionsFormal, false);
  }
  return graph;
}

function _inlineFormalCarryingRefsAs(
  ir: any, bindings: any, mentionsFormal: (name: string) => boolean, useLets: boolean,
): any {
  const memo = new Map<string, any>();
  const active = new Set<string>();
  // A value binding read more than once is bound once in a `let` around the
  // result and its refs stay refs; one read once is inlined as before (see
  // materialiser-shared.inlineBoundaryDerivations, letForm). A measure
  // constructor still inlines: density walkers read its structure.
  const assigns: Array<{ name: string; value: any }> = [];
  const reads = new Map<string, number>();
  let counting = false;

  // Names bound by a `let` already in the input stay refs inside its scope.
  const letScope = new Set<string>();

  function inlinedBinding(name: string): any | null {
    if (letScope.has(name)) return null;
    if (memo.has(name)) return memo.get(name);
    if (active.has(name)) return null;              // cycle guard
    const target = bindings && bindings.get(name);
    if (!target || !target.ir || target.ir.kind !== 'call') return null;
    if (target.type === 'draw') return null;
    if (isMeasureBinding(target)
        && !DISTRIBUTIONS.has(target.ir.op) && !MEASURE_OPS.has(target.ir.op)) return null;
    if (target.ir.op === 'elementof' || target.ir.op === 'external') return null;
    if (!mentionsFormal(name)) return null;
    if (counting && !isMeasureBinding(target)) {
      const n = (reads.get(name) || 0) + 1;
      reads.set(name, n);
      if (n === 1) {
        active.add(name);
        walk(target.ir);
        active.delete(name);
      }
      return null;
    }
    active.add(name);
    const inlined = walk(target.ir);
    active.delete(name);
    if (isMeasureBinding(target) || (reads.get(name) || 0) < 2
        || require('./materialiser-shared.ts').isLeafIR(inlined)) {
      memo.set(name, inlined);
      return inlined;
    }
    const ref = { kind: 'ref', ns: 'self', name };
    assigns.push({ name, value: inlined });
    memo.set(name, ref);
    return ref;
  }

  function walk(n: any): any {
    if (n == null || typeof n !== 'object') return n;
    if (Array.isArray(n)) {
      let changed = false;
      const out = n.map((e) => { const w = walk(e); if (w !== e) changed = true; return w; });
      return changed ? out : n;
    }
    if (n.kind === 'ref' && n.ns === 'self' && n.name) {
      const inlined = inlinedBinding(n.name);
      return inlined == null ? n : inlined;
    }
    if (n.kind === 'call' && n.op === 'let') {
      const added: string[] = [];
      let letChanged = false;
      const inner = (n.assigns || []).map((a: any) => {
        const value = walk(a.value);
        if (!letScope.has(a.name)) { letScope.add(a.name); added.push(a.name); }
        if (value !== a.value) letChanged = true;
        return value === a.value ? a : { ...a, value };
      });
      const body = walk(n.body);
      for (const name of added) letScope.delete(name);
      return letChanged || body !== n.body ? { ...n, assigns: inner, body } : n;
    }
    let changed = false;
    const out: any = {};
    for (const k in n) {
      const w = walk(n[k]);
      if (w !== n[k]) changed = true;
      out[k] = w;
    }
    return changed ? out : n;
  }

  if (useLets) {
    counting = true;
    walk(ir);
    counting = false;
  }
  const root = walk(ir);
  if (!assigns.length) return root;
  const graph: IRLet = { kind: 'call', op: 'let', assigns, body: root, loc: ir && ir.loc };
  return graph;
}

// =====================================================================
// Measure-algebra op classifiers
// =====================================================================
//
// One handler per IR op whose classification is non-trivial (the
// distribution leaves go through the `sample` shortcut above). Each
// handler receives:
//   irCall    — the binding's lowered IR (a call node with the matching op)
//   ast       — the original RHS AST (for isMeasureExpr operand checks)
//   bindings  — the post-lift bindings map
// and returns a derivation record `{ kind, ... }` or `null` for "not
// classifiable in this shape — fall through to the next attempt".
//
// Adding a new measure op (pushfwd, truncate, relabel, …) is one entry
// in MEASURE_OP_CLASSIFIERS plus the corresponding handler function;
// no edits to the dispatch loop in classifyDerivation.

function classifyWeighted(
  rhsIR: IRNode, ast: any, bindings: any, fixedValues?: any,
): DerivationWeighted | null {
  if (!Array.isArray(rhsIR.args) || rhsIR.args.length !== 2) return null;
  const weightAst = ast.args[0];
  const baseAst   = ast.args[1];
  // After liftInlineSubexpressions the weight slot is either a literal,
  // a ref, or an evaluable arithmetic tree; inline draws have been
  // lifted to synthetic anonymous variates already.
  const weightExpr = rhsIR.args[0];
  const baseName = resolveMeasureBaseName(baseAst, bindings);
  if (baseName == null) return null;
  if (isMeasureExpr(weightAst, bindings)) return null;
  const w = resolveConstant(weightExpr, bindings, new Set(), fixedValues);
  if (w != null) {
    if (w < 0 || !Number.isFinite(w)) return null;
    return { kind: 'weighted', from: baseName, logShift: Math.log(w) };
  }
  // Spec §06: `weighted(weight, base)` accepts a FUNCTION of the
  // variate as weight. Check this BEFORE the evaluable-arith fall-
  // through — a self-ref to a function-typed binding is
  // syntactically evaluable but semantically a callable (no
  // per-atom value to read); we need to substitute the function's
  // parameter with the base ref so the body evaluates per atom.
  const fnDeriv = _classifyWeightedByFunction(weightExpr, baseName, bindings);
  if (fnDeriv) return fnDeriv;
  if (isEvaluable(weightExpr)) {
    return { kind: 'weighted', from: baseName, weightIR: weightExpr, isLog: false };
  }
  return null;
}

// Recognise a function-of-variate weight: weightExpr is a self-ref
// to a callable-layer binding whose functionof body has a SINGLE
// parameter (the variate). Returns a synthesised weightIR with the
// parameter substituted by `(%ref self <baseName>)`. Returns null
// when the shape doesn't match.
//
// Why single-parameter: spec §06 says weight is "a function of the
// variate x of M". Multi-parameter functions imply additional inputs
// the engine doesn't have a binding source for in this context;
// they're out of scope for now (could be lifted to additional
// per-atom refs in a follow-up).
function _classifyWeightedByFunction(
  weightExpr: any, baseName: string, bindings: any, isLog?: boolean,
): DerivationWeighted | null {
  let fnIR: any = null;
  if (weightExpr && weightExpr.kind === 'call' && weightExpr.op === 'functionof') {
    // INLINE lambda / fn(...) weight (audit M6(3)): the lowered functionof
    // IR sits directly in the weight slot — callables are not lifted, so
    // there is no binding (and no inferredType) to consult. A reified
    // function is a callable by construction. Previously this shape fell
    // through every branch and the binding was silently dropped.
    fnIR = weightExpr;
  } else if (weightExpr && weightExpr.kind === 'ref' && weightExpr.ns === 'self') {
    const fnBinding = bindings.get(weightExpr.name);
    if (!fnBinding) return null;
    fnIR = fnBinding.ir;
    if (!fnIR || fnIR.kind !== 'call' || fnIR.op !== 'functionof') return null;
    // Callable-layer check (function-layer or kernel-layer per engine-
    // concepts §19). Aliases to standard-module functions pass too
    // — the alias-resolution pass canonicalises their RHS to a module-
    // namespaced ref, and the inferred function type is set by typeinfer's
    // cross-module-ref resolution.
    const ic = fnBinding.inferredType && fnBinding.inferredType.kind;
    if (ic !== 'function' && ic !== 'kernel') return null;
  } else {
    return null;
  }
  if (!Array.isArray(fnIR.params) || fnIR.params.length === 0 || !fnIR.body) return null;
  // Inline lambdas do not pass through the named-function self-containment
  // pass. Expose formals behind derived reification clones before replacing
  // them, or those clones keep references to the lambda's unbound parameter.
  const body = _inlineUserCalls(_inlineFormalCarryingRefs(fnIR.body, bindings,
    _makeMentionsFormal(new Set(fnIR.params), bindings)), bindings);
  // The weight is `f(x)` for the variate x (§04 "Explicit callback
  // parameters"). A one-input f receives x whole. A several-input f receives
  // a record variate by auto-splatting (§04 "Calling conventions"): each
  // input reads the field of its own name, which typeinfer has checked.
  // Each formal reads the variate (one input) or its field of the same name
  // (several inputs), substituted in place so the weight keeps the shape the
  // normaliser and integral recognisers read. The substitution is scoped: a
  // `let` that rebinds a formal's name hides it below.
  const variate = { kind: 'ref', ns: 'self', name: baseName, loc: weightExpr.loc };
  const surface: string[] = fnIR.paramKwargs || fnIR.params;
  const valueOf = new Map<string, any>(fnIR.params.map((p: string, i: number) => [p,
    fnIR.params.length === 1 ? variate
      : { kind: 'call', op: 'get_field', args: [variate, { kind: 'lit', value: surface[i] }] }]));
  const { mapIRScoped } = require('./ir-walk.ts');
  const synth = mapIRScoped(body, (n: any, shadowed: Set<string>) =>
    (n && n.kind === 'ref' && (n.ns === '%local' || n.ns === 'self')
      && valueOf.has(n.name) && !shadowed.has(n.name)) ? valueOf.get(n.name) : n);
  return {
    kind: 'weighted', from: baseName, weightIR: synth,
    isLog: !!isLog, isVariateWeight: true,
  };
}

// Does `ir` call a user function named in `names`?
function _callsAny(ir: any, names: Set<string>): boolean {
  const { walkIR } = require('./ir-walk.ts');
  let found = false;
  walkIR(ir, (n: any) => {
    if (!found && n && n.kind === 'call' && !n.op && n.target?.ns === 'self' && names.has(n.target.name)) found = true;
  });
  return found;
}

// Beta-reduce calls of user functions in a weight body. The worker has no
// function bindings, so `row_max(X)[.t]` inside an aggregate, or a helper
// called on aggregate cells, must reach it as the function's body. A call
// becomes a `let` of its arguments, each evaluated once, when the body reads a
// parameter more than once or binds names of its own (a substituted argument
// there could read the callee's binding of a caller name). Otherwise each
// argument is substituted into the body, as before.
function _inlineUserCalls(ir: any, bindings: any): any {
  return _userCallInliner(bindings)(ir);
}

// Does a call of `body` need a `let`: a parameter read more than once, or a
// `let` in the body that a substituted argument could be read under?
function _needsCallLet(body: any, params: Map<string, any>): boolean {
  const reads = new Map<string, number>();
  let hasLet = false;
  (function go(n: any) {
    if (hasLet || !n || typeof n !== 'object') return;
    if (Array.isArray(n)) { n.forEach(go); return; }
    if (n.kind === 'call' && (n.op === 'functionof' || n.op === 'kernelof')) return;
    if (n.kind === 'call' && n.op === 'let') { hasLet = true; return; }
    if (n.kind === 'ref' && (n.ns === '%local' || n.ns === 'self') && params.has(n.name)) {
      reads.set(n.name, (reads.get(n.name) || 0) + 1);
      return;
    }
    for (const k in n) if (k !== 'loc' && k !== 'meta') go(n[k]);
  })(body);
  return hasLet || [...reads.values()].some((c) => c > 1);
}

function _userCallInliner(bindings: any, active = new Set<string>()) {
  const { createIRMapper, mapIR } = require('./ir-walk.ts');
  return createIRMapper((n: any) => {
    if (n?.kind !== 'call' || n.op || n.target?.ns !== 'self' || active.has(n.target.name)) return n;
    const fnIR = bindings.get(n.target.name)?.ir;
    if (fnIR?.kind !== 'call' || fnIR.op !== 'functionof' || !fnIR.body
        || !Array.isArray(fnIR.params)) return n;
    const params: string[] = fnIR.params;
    const surface: string[] = fnIR.paramKwargs || params;
    const positional = n.args || [];
    const kwargs = n.kwargs || {};
    // A sole record argument may splat by name (§04); leave that call whole.
    if (positional.length + Object.keys(kwargs).length !== params.length) return n;
    const argFor = new Map<string, any>();
    for (let i = 0; i < params.length; i++) {
      const arg = i < positional.length ? positional[i] : kwargs[surface[i]] ?? kwargs[params[i]];
      if (arg === undefined) return n;
      argFor.set(params[i], arg);
    }
    active.add(n.target.name);
    // The recursion guard changes the transform inside a callee.
    const body = _userCallInliner(bindings, active)(fnIR.body);
    active.delete(n.target.name);
    // §04: a nested callable binds its own inputs and cannot capture
    // this invocation's placeholders. Keep it intact even if it uses
    // the same name. Sequential let bindings shadow later reads.
    function substitute(values: Map<string, any>) {
      const { mapIRChildren, mapLetChildren } = require('./ir-walk.ts');
      const scopes = new Map<Set<string>, Map<any, any>>();
      function replace(m: any, hidden: Set<string>): any {
        if (!m || typeof m !== 'object') return m;
        if (m.kind === 'ref' && (m.ns === '%local' || m.ns === 'self')
            && !hidden.has(m.name) && values.has(m.name)) return values.get(m.name);
        if (m?.op === 'functionof' || m?.op === 'kernelof') return m;
        let memo = scopes.get(hidden);
        if (!memo) { memo = new Map(); scopes.set(hidden, memo); }
        if (memo.has(m)) return memo.get(m);
        const result = m.op === 'let' ? mapLetChildren(m, hidden, replace)
          : mapIRChildren(m, (child: any) => replace(child, hidden));
        memo.set(m, result);
        return result;
      }
      return replace(body, new Set<string>());
    }
    if (!_needsCallLet(body, argFor)) return substitute(argFor);
    // Each argument is bound once, in the caller's scope, under a fresh name
    // that the body reads in place of the parameter. No parameter name is
    // rebound, so `f(y, x)` for `f(x, y)` reads the caller's values, and a
    // parameter named like the caller's variate does not shadow it.
    // A literal argument is copied in place, as it costs nothing to evaluate
    // and reads no caller name.
    const call = _userCallCount++;
    const temps: Array<{ name: string; value: any }> = [];
    const tempFor = new Map<string, any>();
    params.forEach((p: string, i: number) => {
      const arg = argFor.get(p);
      if (arg?.kind === 'lit' || arg?.kind === 'const'
          || (arg?.kind === 'call' && arg.op === 'neg' && arg.args?.[0]?.kind === 'lit')) {
        tempFor.set(p, arg);
        return;
      }
      temps.push({ name: '%arg:' + call + ':' + i, value: arg });
      tempFor.set(p, { kind: 'ref' as const, ns: '%local', name: '%arg:' + call + ':' + i });
    });
    const reads = substitute(tempFor);
    if (temps.length === 0) return reads;
    const graph: IRLet = { kind: 'call', op: 'let', assigns: temps, body: reads, loc: n.loc };
    return graph;
  });
}
let _userCallCount = 0;

function classifyLogWeighted(
  rhsIR: IRNode, ast: any, bindings: any, fixedValues?: any,
): DerivationWeighted | null {
  if (!Array.isArray(rhsIR.args) || rhsIR.args.length !== 2) return null;
  const weightAst = ast.args[0];
  const baseAst   = ast.args[1];
  const lwExpr = rhsIR.args[0];
  const baseName = resolveMeasureBaseName(baseAst, bindings);
  if (baseName == null) return null;
  if (isMeasureExpr(weightAst, bindings)) return null;
  const lw = resolveConstant(lwExpr, bindings, new Set(), fixedValues);
  if (lw != null) {
    if (!Number.isFinite(lw) && lw !== -Infinity) return null;
    return { kind: 'weighted', from: baseName, logShift: lw };
  }
  // Spec §06: the log-weight is "a constant OR a function of the variate"
  // — the function form is the exact lowering target for bayesupdate /
  // restrict (audit H9). Same branch (and same ordering rationale: a
  // function-typed self-ref is syntactically evaluable but semantically
  // a callable) as classifyWeighted, with the weight kept in log space.
  // The consumers (matWeighted, walkLogWeighted, expandMeasureIR) already
  // handle weightIR + isLog:true.
  const fnDeriv = _classifyWeightedByFunction(lwExpr, baseName, bindings, true);
  if (fnDeriv) return fnDeriv;
  if (isEvaluable(lwExpr)) {
    return { kind: 'weighted', from: baseName, weightIR: lwExpr, isLog: true };
  }
  return null;
}

function classifyNormalize(rhsIR: IRNode, ast: any, bindings: any): DerivationNormalize | null {
  if (!Array.isArray(rhsIR.args) || rhsIR.args.length !== 1) return null;
  const baseAst = ast.args[0];
  const baseName = resolveMeasureBaseName(baseAst, bindings);
  if (baseName == null) return null;
  return { kind: 'normalize', from: baseName };
}

function classifySuperpose(rhsIR: IRNode, ast: any, bindings: any): DerivationSuperpose | null {
  if (!Array.isArray(rhsIR.args) || rhsIR.args.length < 1) return null;
  const fromNames: any[] = [];
  for (let i = 0; i < rhsIR.args.length; i++) {
    const baseName = resolveMeasureBaseName(ast.args[i], bindings);
    if (baseName == null) return null;
    fromNames.push(baseName);
  }
  return { kind: 'superpose', fromNames };
}

// A normalised constant weight cancels for every outcome. A draw from
// any other unresolved law cannot supply its own marginal probabilities.
function selectorLaw(ir: any, bindings: any) {
  const seen = new Set<string>();
  let sampled = false, normalized = false;
  while (ir) {
    if (ir.kind === 'ref' && ir.ns === 'self' && !seen.has(ir.name)) {
      seen.add(ir.name);
      ir = bindings.get(ir.name)?.ir;
    } else if (['draw','lawof','normalize'].includes(ir.op)) {
      sampled ||= ir.op === 'draw';
      normalized ||= ir.op === 'normalize';
      ir = ir.args[0];
    } else if (normalized && (ir.op === 'weighted' || ir.op === 'logweighted')) {
      const w = require('./ir-shared.ts').resolveConstant(ir.args[0], new Map(), new Set());
      if (!Number.isFinite(w) || (ir.op === 'weighted' && w <= 0)) break;
      ir = ir.args[1];
    } else break;
  }
  return { ir, sampled };
}

// The realised inputs of a stochastic selector are valid only when
// the enclosing joint supplies them in the observation.
function stochasticInputs(expr: any, bindings: any): string[] | undefined {
  const inputs = [...collectSelfRefs(expr)].filter(n => bindings.get(n)?.phase === 'stochastic');
  return inputs.length ? inputs : undefined;
}

// Trace a condition through intermediate bindings to the draws still hidden
// behind the kernel cut. A joint can supply them as observed fields.
function selectorParents(names: string[] | undefined, ctx: any): string[] {
  const parents: string[] = [];
  const seen = new Set<string>();
  function trace(name: string) {
    if (seen.has(name) || ctx.selectorBoundaries?.has(name)) return;
    seen.add(name);
    const b = ctx.bindings?.get(name);
    if (!b?.ir || b.type === 'draw' || b.ir.op === 'draw') {
      parents.push(name);
      return;
    }
    for (const dep of stochasticInputs(b.ir, ctx.bindings) ?? []) trace(dep);
  }
  for (const name of names ?? []) trace(name);
  return parents;
}

function resolveCategoricalP(ir: any, bindings: any) {
  const { ir: law } = selectorLaw(ir, bindings);
  if (law?.op !== 'Categorical' && law?.op !== 'Categorical0') return null;
  const pIR = law.kwargs?.p ?? law.args?.[0];
  return pIR ? { pIR, base: law.op === 'Categorical' ? 1 : 0 } : null;
}

// Stochastic-phase array indexing — the draw-style spelling of a
// discrete mixture (engine-concepts §11):
//
//   i  ~ Categorical(w)
//   xs = [draw(M1), draw(M2), …]      # a `tuple` of variates
//   x  = xs[i]                         # get(xs, i), i stochastic
//
// is exactly the K-branch select: branches = xs's component measures,
// selector = i, weight_k = w_k. Recognised here so it rides the SAME
// core as ifelse/superpose/mixture (no parallel path). Declines
// (null) unless the container is a vector/tuple of self-refs AND the
// index resolves to a closed-form Categorical — plain deterministic
// `xs[k]` indexing is untouched.
function classifyStochasticIndex(rhsIR: IRNode, ast: any, bindings: any): DerivationSelect | null {
  if (rhsIR.op !== 'get' || !Array.isArray(rhsIR.args)
      || rhsIR.args.length !== 2) return null;
  const containerIR = rhsIR.args[0];
  const indexIR = rhsIR.args[1];
  if (!containerIR || containerIR.kind !== 'ref' || containerIR.ns !== 'self') {
    return null;
  }
  const cb = bindings.get(containerIR.name);
  if (!cb || !cb.ir || cb.ir.kind !== 'call' || cb.ir.op !== 'vector'
      || !Array.isArray(cb.ir.args) || cb.ir.args.length === 0) return null;
  const branches: any[] = [];
  for (const el of cb.ir.args) {
    if (!el || el.kind !== 'ref' || el.ns !== 'self') return null;
    branches.push({ ref: el.name });
  }
  const cat = resolveCategoricalP(indexIR, bindings);
  if (!cat) return null;
  // `get` is 1-based, so a 0-based selector would pair branch k with
  // P(i = k - 1) and silently score a shifted mixture.
  if (cat.base === 0) {
    throw new Error('a Categorical0 selector is 0-based; index the tuple with get0');
  }
  const K = branches.length;
  const selectorRef = (indexIR.kind === 'ref' && indexIR.ns === 'self')
    ? indexIR.name : null;
  // Per-branch log-weights from the Categorical pmf. A literal weight
  // vector folds to per-element log lits; otherwise index the weight
  // IR per branch. The weight vector is a plain FlatPPL vector, so `get`
  // on it is 1-based.
  const pIR = cat.pIR;
  const litVec = (pIR.kind === 'call' && pIR.op === 'vector'
    && Array.isArray(pIR.args) && pIR.args.length === K) ? pIR.args : null;
  const logweightIRs: any[] = [];
  for (let k = 0; k < K; k++) {
    const elem = litVec
      ? litVec[k]
      : { kind: 'call', op: 'get',
          args: [pIR, { kind: 'lit', value: 1 + k }] };
    logweightIRs.push({ kind: 'call', op: 'log', args: [elem] });
  }
  return {
    kind: 'select',
    branches,
    logweightIRs,
    selectorRef,
    selectorBase: cat.base,
    selectorInputs: stochasticInputs(pIR, bindings),
    marginalize: true,
    mode: 'mixture',
  };
}

// ifelse(cond, a, b) over MEASURES — the 2-branch discrete-selector
// mixture (engine-concepts §11). Classifies to the shared `select`
// kind: branch a is taken when cond is true (prob p), b when false
// (prob 1−p), so the marginal (selector-anonymous) density is the
// exact mixture logsumexp([log p + logp_a, log(1−p) + logp_b]).
//
// Scope (first pass): branches must be NAMED measure bindings (the
// canonical `a = Normal(…); b = Normal(…); m = ifelse(c, a, b)`
// form) and the condition must resolve to a Bernoulli probability
// (closed-form weight). Inline-measure branches and non-closed-form
// conditions are documented deferrals; classifyIfelse returns null
// for them, so value-valued ifelse stays on the evaluator path
// untouched.
// The value of an ifelse condition that reads only fixed-phase bindings, or
// null. A condition on a draw or a parameter is per atom and stays the
// selector's business; only a fixed one is evaluated here.
function _fixedCondition(ir: any, bindings: any): boolean | null {
  for (const name of collectSelfRefs(ir) as Set<string>) {
    const b = bindings.get(name);
    if (!b || b.phase !== 'fixed') return null;
  }
  let v: any;
  try { v = resolveIRToValue(ir, bindings, new Map(), true); } catch (_) { return null; }
  return typeof v === 'boolean' ? v : null;
}

function classifyIfelse(rhsIR: IRNode, ast: any, bindings: any): DerivationSelect | null {
  if (!Array.isArray(rhsIR.args) || rhsIR.args.length !== 3) return null;
  if (!ast || !Array.isArray(ast.args) || ast.args.length !== 3) return null;
  // A branch is either a NAMED measure binding (resolveMeasureBaseName)
  // or an INLINE sampleable-distribution leaf call — the common
  // `ifelse(c, Normal(0,1), Normal(5,1))` form. Inline *composite*
  // measures stay unsupported here (use named bindings for those);
  // value-valued ifelse resolves to null on both and stays on the
  // evaluator path. Unified branch shape: { ref } | { ir }.
  const resolveBranch = (astArg: any, irArg: any) => {
    const nm = resolveMeasureBaseName(astArg, bindings);
    if (nm != null) return { ref: nm };
    // An inline measure: a distribution leaf or a composite measure call,
    // which walkSelect walks through walkAcc like any other branch.
    if (irArg && irArg.kind === 'call'
        && (SAMPLEABLE_DISTRIBUTIONS.has(irArg.op) || MEASURE_OPS.has(irArg.op))) return { ir: irArg };
    return null;
  };
  const aB = resolveBranch(ast.args[1], rhsIR.args[1]);
  const bB = resolveBranch(ast.args[2], rhsIR.args[2]);
  if (!aB || !bB) return null;
  const call = (op: any, args: any): IRNode => ({ kind: 'call', op, args });
  const lit1 = { kind: 'lit', value: 1 };
  // §07: ifelse(cond, a, b) "returns a if cond is true, b otherwise". A
  // condition that folds to a constant selects its branch outright: the other
  // branch carries log-weight -inf, so neither density nor sampling sees it.
  const fixedCond = _fixedCondition(rhsIR.args[0], bindings);
  if (fixedCond != null) {
    const pick = fixedCond ? 0 : 1;
    return {
      kind: 'select',
      branches: [aB, bB],
      logweightIRs: [0, 1].map((k) => ({ kind: 'lit', value: k === pick ? 0 : -Infinity })),
      // The same constant weights drive sampling (matSelect's synthesized selector).
      synthWeights: [0, 1].map((k) => (k === pick ? 1 : 0)),
      selectorRef: null,
      marginalize: true,
      mode: 'mixture',
    } as DerivationSelect;
  }
  // Realised selector for SAMPLING (matSelect): the condition binding
  // — a {0,1} Bernoulli variate. Density only needs the per-branch
  // log-weights (selector marginalised); generation needs the
  // per-atom realised condition. When the condition isn't a bare
  // self-ref, selectorRef is null → no materialisable selector.
  const cond = rhsIR.args[0];
  const selectorRef = (cond && cond.kind === 'ref' && cond.ns === 'self')
    ? cond.name : null;
  const { ir: law, sampled } = selectorLaw(cond, bindings);
  const pIR = law?.op === 'Bernoulli' ? law.kwargs?.p ?? law.args[0] : null;
  if (pIR == null) {
    // Non-closed-form condition (comparisons of continuous RVs,
    // arbitrary boolean expressions, …): the selector is DETERMINISTIC
    // given the ensemble (c_i = cond(θ_i) is a {0,1} value per atom),
    // so the per-atom branch weights are EXACT indicators — log(c_i) is
    // 0 for the selected branch and −inf for the other. Emit them as
    // value IRs over the selector ref, evaluated per atom by walkSelect
    // exactly like the closed-form parametric-p weights (booleans
    // promote to 0/1 in arithmetic per spec §03). This replaces the
    // former pooled estimate (P̂(true) = ensemble frequency, an
    // atom-INDEPENDENT constant — audit M2: scoring a mixture over a
    // non-marginalised stochastic/parametric selector at atom i used the
    // pooled marginal instead of the conditional p(x | θ_i), off by the
    // full branch separation). Sampling never needed P(true) at all
    // (matSelect gathers by the realised condition). Without a
    // materialisable {0,1} self-ref we decline, so value-valued ifelse
    // and opaque conditions stay on the evaluator path untouched.
    if (selectorRef == null) return null;
    const condRef = { kind: 'ref', ns: 'self', name: selectorRef };
    return {
      kind: 'select',
      branches: [aB, bB],
      conditionalOnly: sampled,
      computedSelector: !sampled,
      selectorInputs: stochasticInputs(law, bindings),
      // Branch 0 = the TRUE branch (matching matSelect's sel?0:1 gather):
      // logw_0 = log(c), logw_1 = log(1 − c) — per-atom indicators.
      logweightIRs: [
        call('log', [condRef]),
        call('log', [call('sub', [lit1, condRef])]),
      ],
      selectorRef,
      marginalize: true,
      mode: 'mixture',
    };
  }
  return {
    kind: 'select',
    branches: [aB, bB],
    selectorInputs: stochasticInputs(pIR, bindings),
    // log P(true)=log p ; log P(false)=log(1−p). Constant in the
    // observation point; walkSelect evaluates these per atom.
    logweightIRs: [
      call('log', [pIR]),
      call('log', [call('sub', [lit1, pIR])]),
    ],
    selectorRef,
    marginalize: true,
    mode: 'mixture',
  };
}

// `record` builds a record-typed value; `joint` builds a measure over
// a record. Both share IR shape (call with `fields:[{name,value},…]`)
// and the same SoA empirical-measure layout downstream — typeinfer
// records the value-vs-measure distinction, the derivation kind unifies.
//
// Positional joint (`joint(M1, M2, ...)`) is the same measure-algebra
// construction (independent product) but produces a positional shape
// rather than a named-field record. Per spec §06: "all components
// must have the same shape class — all scalars yields a vector, all
// vectors yields a concatenated vector, all records (with distinct
// fields) yields a merged record." Today we map all-scalar positional
// joint to the same `tuple` derivation kind used for array literals
// of measure refs; downstream matTuple materialises a positional
// EmpiricalMeasure (SoA across the components).
function classifyRecordOrJoint(rhsIR: any, ast?: any, bindings?: any, _opts?: any, seen = new Set<string>()): DerivationRecord | DerivationTuple | null {
  if (Array.isArray(rhsIR.fields) && rhsIR.fields.length > 0) {
    const fields: Record<string, any> = {};
    for (const f of rhsIR.fields) {
      if (!f.value || f.value.kind !== 'ref' || f.value.ns !== 'self') return null;
      fields[f.name] = f.value.name;
    }
    return { kind: 'record', fields };
  }
  if (Array.isArray(rhsIR.args) && rhsIR.args.length > 0) {
    // Positional joint: every arg must already be a self-ref to a
    // measure binding (liftInlineSubexpressions lifts inline measure
    // expressions into anon bindings before classification).
    const elems: any[] = [];
    for (const a of rhsIR.args) {
      if (!a || a.kind !== 'ref' || a.ns !== 'self') return null;
      elems.push(a.name);
    }
    const fields: Record<string, string> = {};
    const recordComponent = (ir: any, path: Set<string>): DerivationRecord | null => {
      if (ir?.kind === 'ref' && ir.ns === 'self' && !path.has(ir.name)) {
        return recordComponent(bindings?.get(ir.name)?.ir, new Set([...path, ir.name]));
      }
      if (ir?.op === 'lawof' && ir.args?.length === 1) return recordComponent(ir.args[0], path);
      if (ir?.op !== 'joint' && ir?.op !== 'record') return null;
      const component = classifyRecordOrJoint(ir, null, bindings, undefined, path);
      return component?.kind === 'record' ? component : null;
    };
    let allRecords = true;
    for (const name of elems) {
      const component = recordComponent({ kind: 'ref', ns: 'self', name }, seen);
      if (!component) { allRecords = false; break; }
      for (const [label, source] of Object.entries(component.fields)) {
        if (Object.prototype.hasOwnProperty.call(fields, label)) return null;
        fields[label] = source;
      }
    }
    if (allRecords) return { kind: 'record', fields };
    // Named-form desugaring (spec §06): `joint(name=M, …) ≡
    // joint(relabel(M, ["name"]), …)`. When EVERY positional component
    // is itself a single-name relabel of its base — the exact shape the
    // desugaring produces — the positional joint IS the kwarg joint, so
    // it must classify to the same record-variate shape (fields split
    // by relabel name), not a bare positional tuple: `bayesupdate` /
    // `jointchain` resolve a record prior by field name, and a `tuple`
    // has none. A partially-labeled joint (some args relabeled, some
    // not) has no equivalent kwarg form; it falls through to the plain
    // tuple below, unchanged.
    if (bindings && elems.length > 0) {
      const labels: string[] = [];
      let allLabeled = true;
      for (const name of elems) {
        const label = _singleRelabelName(name, bindings);
        if (label == null) { allLabeled = false; break; }
        labels.push(label);
      }
      if (allLabeled) {
        const fields: Record<string, string> = {};
        for (let i = 0; i < elems.length; i++) {
          const relabel = classifyRelabel(bindings.get(elems[i]).ir, null, bindings);
          if (!relabel || relabel.kind !== 'record') return null;
          fields[labels[i]] = relabel.fields[labels[i]];
        }
        return { kind: 'record', fields };
      }
    }
    return { kind: 'tuple', elems };
  }
  return null;
}

// =====================================================================
// #260 (d): record-field diagonal-bijection pushforward recognition
// =====================================================================
//
// `lawof(record(f_1 = t_1, ..., f_n = t_n))` is a DENSITY pushforward
// exactly when the field-map ancestors→fields is a bijection with a
// DIAGONAL Jacobian: each field is either a bare measure ref (already
// handled — the ordinary `expandMeasureIR` path below) or a straight-
// line known-bijection transform (`bijection-registry.invertExpr`,
// oracle-verified in #260 (b)/(c) — reused here, not re-derived) of
// EXACTLY ONE stochastic ancestor, every ancestor used by AT MOST ONE
// field, and #fields == #distinct ancestors. Refuse-don't-mislower for
// anything else (shared ancestor, ≥2-latent transform, non-invertible
// chain, off-domain per (c)'s pushfwd domain guards) — a wrong Jacobian
// is a silently wrong density, so every failure mode throws a targeted
// diagnostic rather than falling through to density's generic
// "unsupported measure op" error.

// Follow an 'alias' derivation chain to its terminal binding name — the
// canonical identity used for the shared-ancestor check (so `record(a =
// x, b = sqrt(y))` with `y = x` a pure alias still detects the shared
// ancestor). Cycle-guarded defensively; buildDerivations already breaks
// alias cycles elsewhere, so the guard is never expected to fire.
function _resolveAliasRoot(name: string, derivations: any): string {
  let n = name;
  let guard = 0;
  while (derivations && derivations[n] && derivations[n].kind === 'alias' && guard++ < 64) {
    n = derivations[n].from;
  }
  return n;
}

// A user-facing name for an alias root, for error messages only (#311's
// gap-refuse diagnostic). `~`-draws commonly lower to an anonymous sample
// binding (`__anon0`) with the user's own name as a pure alias TO it — so
// the alias root a stochastic-ancestry walk lands on is often the
// internal name, not the one the user wrote. Reverse-search `derivations`
// for a non-synthetic name that alias-resolves to `root`; falls back to
// `root` itself when none exists (a genuinely anonymous intermediate).
function _displayNameForRoot(root: string, derivations: any): string {
  if (!root.startsWith('__anon') && !root.startsWith('%')) return root;
  if (!derivations) return root;
  for (const nm of Object.keys(derivations)) {
    if (nm.startsWith('__anon') || nm.startsWith('%')) continue;
    const d = derivations[nm];
    if (d && d.kind === 'alias' && _resolveAliasRoot(nm, derivations) === root) return nm;
  }
  return root;
}

// The transitive set of stochastic bindings a stochastic ancestor's LAW
// depends on (its alias root included). The identity for each collected
// binding is its alias root (so `a` and a pure alias of it dedupe). Used
// below (#311) to build the per-field ancestor dependency graph: a shared
// entry between two fields' ancestry sets means either one ancestor's law
// references the other (direct hierarchy, e.g. `b ~ Normal(a, 1)` — now
// THREADED, not refused) or both transitively touch a stochastic name that
// is nobody's field ancestor (a common un-exposed hyperparameter, or a
// hidden intermediate in a longer chain — still REFUSED, threading needs
// an OBSERVED inverse image which an un-exposed latent doesn't have).
// Walks laws by expanding each stochastic binding's measure IR + collecting
// its self-refs; recurses only through stochastic bindings (a shared FIXED
// value does not create dependence, so it is never followed). Cycle-guarded.
function _stochasticAncestryRoots(startRoot: string, derivations: any, bindings: any): Set<string> {
  const isStochastic = (nm: string): boolean => {
    const b = bindings && bindings.get ? bindings.get(nm) : null;
    return !!(b && b.phase === 'stochastic');
  };
  const roots = new Set<string>();
  const seen = new Set<string>();
  const queue: string[] = [startRoot];
  while (queue.length > 0) {
    const r = queue.shift() as string;
    if (seen.has(r)) continue;
    seen.add(r);
    // A deterministic expression of draws adds no latent to integrate out.
    // Trace its operands to the draws observed by the retained record.
    const expr = derivations[r];
    if (expr?.kind !== 'evaluate') roots.add(r);
    const law = expr?.kind === 'evaluate' ? expr.ir
      : expandMeasureIR(r, derivations, new Set(), bindings);
    if (!law) continue;
    for (const ref of collectSelfRefs(law)) {
      // A law's value-position refs (a distribution's location/scale, a
      // derived intermediate) name USER bindings; check stochasticity on the
      // ref name (the user binding carries the phase; a lifted anon may read
      // as fixed), and canonicalise to the alias root for set identity.
      if (!isStochastic(ref)) continue;
      const root = _resolveAliasRoot(ref, derivations);
      if (!seen.has(root)) queue.push(root);
    }
  }
  return roots;
}

// Recognise + build the pushfwd-annotated field list for a record whose
// fields mix plain measure refs with deterministic-transform fields.
// Returns the `fields` array `_expandByName`'s 'record' case wraps into
// `{kind:'call', op:'joint', fields}` — OR throws a targeted refusal
// (never returns null / silently falls through, per refuse-don't-
// mislower: the caller has no better fallback than density's generic
// "unsupported measure op" error, which is exactly what this replaces).
function _recognizeDiagonalPushforwardFields(
  fieldsMap: Record<string, string>, derivations: any, bindings: any, visited: Set<string>,
): any[] {
  const fieldNames = Object.keys(fieldsMap);
  const perField: Array<{
    name: string; bindingName: string; ancestor: string; ancestorDisplay: string; bijMeta: any | null;
  }> = [];
  for (const name of fieldNames) {
    const bindingName = fieldsMap[name];
    const dd = derivations && derivations[bindingName];
    if (dd && dd.kind === 'evaluate') {
      const ir = dd.ir;
      // The stochastic ancestors this field's deterministic transform
      // actually depends on (per the phase analysis, spec §04) — the
      // set the diagonal-bijection contract requires to have exactly
      // one member.
      const refs = collectSelfRefs(ir);
      const stochasticAncestors: string[] = [];
      for (const r of refs) {
        const b = bindings && bindings.get ? bindings.get(r) : null;
        if (b && b.phase === 'stochastic') stochasticAncestors.push(r);
      }
      if (stochasticAncestors.length === 0) {
        throw new Error("density: record field '" + name + "' is a deterministic "
          + 'transform of only fixed/parametric values, not of a stochastic '
          + 'ancestor — it has no measure to push forward (refuse, not mislower)');
      }
      if (stochasticAncestors.length > 1) {
        throw new Error("density: record field '" + name + "' depends on "
          + stochasticAncestors.length + ' stochastic ancestors or derived bindings ('
          + stochasticAncestors.join(', ') + '). Scoring a multi-argument transform of ≥2 latents '
          + 'or their derived values in a record field is unsupported.');
      }
      const freeName = stochasticAncestors[0];
      const ancestor = _resolveAliasRoot(freeName, derivations);
      const FINV_PARAM = '__pf_' + name;
      const bijReg = require('./bijection-registry.ts');
      const inv = bijReg.invertExpr({
        outputExpr: ir,
        freeRef: { name: freeName },
        // MUST be ns:'%local' — the CLM subset invariant (ir-walk.ts,
        // .bijection descent) treats formal-parameter refs as '%local';
        // mirrors the annotation-free `pushfwd` synthesis above (#260).
        outputValue: { kind: 'ref', ns: '%local', name: FINV_PARAM },
      });
      if (!inv) {
        throw new Error("density: record field '" + name + "' = <transform of '"
          + freeName + "'> is not a recognized straight-line known-bijection "
          + '(spec §06 known-bijection registry) — refuse, not mislower');
      }
      const failure = require('./typeinfer.ts').mapDomainError(
        { op:'functionof', params:[freeName], body:ir },
        () => expandMeasureIR(ancestor, derivations, new Set(visited), bindings),
        (id:string) => bindings?.get(id)?.ir);
      if (failure) {
        if (!failure.direct || failure.unsupported) throw new Error("density: record field '" + name + "': " + failure.message);
        throw new Error("density: record field '" + name + "' uses '" + failure.op
          + "', which requires the support of ancestor '" + freeName + "' to be " + failure.label);
      }
      perField.push({
        name, bindingName, ancestor, ancestorDisplay: freeName,
        bijMeta: {
          fForward: { body: require('./ir-walk.ts').mapIR(ir, (n: any) => n?.kind === 'ref' && n.name === freeName
            ? { ...n, ns: '%local' } : n), paramName: freeName },
          fInv: { body: inv.inverseIR, paramName: FINV_PARAM },
          logVolume: { kind: 'fn', body: inv.ladjIR, paramName: freeName,
            scales: inv.scales, products: inv.products, singular: inv.singular },
        },
      });
    } else {
      // Bare measure ref (the pre-existing, always-supported shape:
      // sample/alias/iid/…). Its identity for the shared-ancestor check
      // is its own alias-resolved binding name; `bindingName` itself
      // (the field's un-resolved ref) is the user-facing display name.
      perField.push({
        name, bindingName,
        ancestor: _resolveAliasRoot(bindingName, derivations),
        ancestorDisplay: bindingName,
        bijMeta: null,
      });
    }
  }
  // Diagonal-bijection invariant: every ancestor used by AT MOST ONE
  // field, and #fields == #distinct ancestors (spec §06 "Engine contract
  // for pushfwd density evaluation" — a shared ancestor collapses the
  // record onto a lower-dimensional manifold with no Lebesgue density on
  // the record space).
  const ancestorCounts = new Map<string, number>();
  for (const pf of perField) {
    ancestorCounts.set(pf.ancestor, (ancestorCounts.get(pf.ancestor) || 0) + 1);
  }
  const shared = perField.filter((pf) => (ancestorCounts.get(pf.ancestor) as number) > 1);
  if (shared.length > 0) {
    throw new Error('density: record fields [' + shared.map((pf) => pf.name).join(', ')
      + "] share the ancestor '" + shared[0].ancestorDisplay + "' — the field-map is not "
      + 'a diagonal bijection (two fields of one ancestor collapse onto a '
      + 'lower-dimensional manifold; no Lebesgue density on the record space; '
      + 'refuse, not mislower)');
  }

  // Hierarchical-base invariant (spec §06 dependent-threaded joint; #311
  // follow-up to #260 (d)). This recognition assembles the base as a joint
  // over one factor per field's ancestor. When the ancestors are mutually
  // INDEPENDENT that joint is the plain product `joint(law(anc_1), …,
  // law(anc_n))` (unchanged from #260 (d)). When a field's ancestor's own
  // law directly references ANOTHER field's ancestor (`b ~ Normal(a, 1)`
  // with both `a` and `b` exposed as record fields — a HIERARCHICAL base),
  // the true joint has a cross-factor conditional term `p(a)·p(b|a)`. The
  // field-map's Jacobian stays DIAGONAL (each field still consumes exactly
  // one ancestor's own inverse image, Σ logvol_i unchanged) — the ONLY
  // change from the independent case is that `b`'s law (`Normal(a, 1)`,
  // UNCHANGED — no IR rewriting) must see `a`'s OBSERVED inverse image
  // `t_k^{-1}(y_k)` when it is scored. Sibling laws are left completely
  // untouched deliberately: an earlier version of this code substituted a
  // synthetic self-ref into the sibling's law IR, but that self-ref names
  // neither a real binding nor a declared boundary, and CLM's `lowerMeasure`
  // ⊆-invariant check (`_clmRefsValid`, run at build time for validation)
  // rejects it as an uncoverable reference (a build-time regression this
  // very recognition would otherwise cause — verified while implementing
  // #311, see the report). Instead
  // `a`'s inverse image is THREADED, under `a`'s own real binding name,
  // into `walkJointFieldsOrPositional`'s (density.ts) overlay — the exact
  // mechanism the pre-existing ALL-BARE-REF hierarchical record path
  // already rides (there a field's "inverse image" IS its own observed
  // value, already threaded by name; here field `m`'s pushfwd node also
  // carries `threadAs: 'a'` so the walker additionally threads `a`'s
  // inverse image once it has scored `m`). Since `a`'s own law is never
  // rewritten, this is invisible to CLM's static analysis — `a` resolves
  // exactly as it does in the bare-ref case. Ordering matters: a dependent
  // field must be scored (hence threaded) AFTER the sibling ancestor(s) its
  // law references, so the fields are re-emitted below in a topological
  // order over that dependency — `consumeField` (density.ts) is by-name,
  // so reordering the `fields` array changes nothing else observable.
  //
  // Still REFUSE (loud, not a silent marginalization):
  //   (a) a field's ancestor's law transitively touches a stochastic name
  //       that is NOT itself one of THIS record's fields — a common
  //       un-exposed hyperparameter (`a, b ~ Normal(h, 1)` with `h` not a
  //       field) or a hidden intermediate in a longer chain that skips a
  //       field. Threading needs that name's OBSERVED inverse image, which
  //       doesn't exist for an un-exposed latent — scoring it would need
  //       true marginalization, a different (and unimplemented) rule.
  //   (b) a genuine cycle in the per-field ancestor dependency graph.
  //       Structurally this shouldn't arise from valid source (a binding
  //       cycle — incl. a mutual stochastic cycle — is already dropped
  //       with a diagnostic well before any derivation is buildable, see
  //       `self-referential-derivation.test.ts`); guarded here defensively
  //       so a violation surfaces as a targeted refusal, never silent
  //       wrong output or infinite recursion.
  const ancestrySets = perField.map(
    (pf) => _stochasticAncestryRoots(pf.ancestor, derivations, bindings));
  const ancestorToFieldIdx = new Map<string, number>();
  perField.forEach((pf, idx) => ancestorToFieldIdx.set(pf.ancestor, idx));
  const dependsOn: number[][] = perField.map(() => []);
  for (let i = 0; i < perField.length; i++) {
    for (const root of ancestrySets[i]) {
      if (root === perField[i].ancestor) continue;
      const k = ancestorToFieldIdx.get(root);
      if (k !== undefined) {
        dependsOn[i].push(k);
        continue;
      }
      throw new Error("density: record field '" + perField[i].name + "' ancestor '"
        + perField[i].ancestorDisplay + "' depends on stochastic '"
        + _displayNameForRoot(root, derivations)
        + "', which is not itself one of this record's fields — the base is a "
        + 'proper hierarchical joint requiring marginalization over an unobserved '
        + 'latent, not a diagonal inverse-image substitution (refuse, not mislower)');
    }
  }
  // Topological order (dependencies first) via post-order DFS over
  // `dependsOn`; a back-edge (a node revisited while still 'in progress')
  // means the ancestor graph is cyclic, not a DAG.
  const fieldCount = perField.length;
  const visitState = new Array(fieldCount).fill(0); // 0 unvisited, 1 in-progress, 2 done
  const order: number[] = [];
  const visitField = (i: number): void => {
    if (visitState[i] === 2) return;
    if (visitState[i] === 1) {
      throw new Error('density: record-field pushforward ancestor dependency is '
        + 'cyclic (not a DAG) — refuse, not mislower');
    }
    visitState[i] = 1;
    for (const j of dependsOn[i]) visitField(j);
    visitState[i] = 2;
    order.push(i);
  };
  for (let i = 0; i < fieldCount; i++) visitField(i);

  const out: any[] = [];
  for (const idx of order) {
    const pf = perField[idx];
    const inner = expandMeasureIR(
      pf.bijMeta ? pf.ancestor : pf.bindingName, derivations, new Set(visited), bindings);
    if (!inner) {
      throw new Error("density: record field '" + pf.name + "': ancestor '"
        + (pf.bijMeta ? pf.ancestor : pf.bindingName) + "' has no expandable measure law");
    }
    if (pf.bijMeta) {
      out.push({
        name: pf.name,
        value: {
          kind: 'call', op: 'pushfwd',
          args: [{ kind: 'ref', ns: 'self', name: pf.bindingName }, inner],
          bijection: pf.bijMeta,
        },
        source: pf.bindingName,
        // #311: this field's ancestor's own OBSERVED inverse image, under
        // its real binding name — density.ts's walkJointFieldsOrPositional
        // threads it into the overlay (alongside the existing name/source
        // keys) once this field is scored, so a later sibling field whose
        // law self-refs `pf.ancestorDisplay` directly (UNCHANGED IR) sees
        // the observed value instead of falling through to refArrays/
        // baseEnv. Harmless when no sibling references it.
        threadAs: pf.ancestorDisplay,
      });
    } else {
      out.push({ name: pf.name, value: inner, source: pf.bindingName });
    }
  }
  return out;
}

// Whether a named measure binding's variate is record-valued (a `joint`/
// `record`, inline or via inferredType) — mirrors `_baseRecordFields`'s
// ref-branch recognition, boolean-only. Used by `classifyIid` to route a
// derived size of 0 to the §06 refusal rather than the empty-product path.
function _isRecordValuedMeasureBase(baseName: string, bindings: any): boolean {
  const b = bindings.get(baseName);
  if (!b) return false;
  const t = b.inferredType;
  if (t && t.kind === 'measure' && t.domain && t.domain.kind === 'record'
      && t.domain.fields) {
    return true;
  }
  // Fallback for a lifted inline base (no inferredType yet): its raw IR is
  // the record/joint call itself.
  return !!(b.ir && b.ir.kind === 'call'
    && (b.ir.op === 'joint' || b.ir.op === 'record')
    && Array.isArray(b.ir.fields));
}

// The axis sizes of `iid(M, size)`: size is a non-negative int or a vector of
// them, and the legacy form takes variadic ints. A `vector(...)` size is one
// int per axis. resolveConstant reads `fixedValues`, so a binding ref like
// `n = lengthof(data)` resolves. Null when a size is not a non-negative int.
function iidDims(iidIR: any, bindings: any, fixedValues?: any): number[] | null {
  if (!iidIR || !Array.isArray(iidIR.args) || iidIR.args.length < 2) return null;
  const tail = iidIR.args.slice(1);
  const nodes: IRNode[] = (tail.length === 1 && tail[0]?.kind === 'call'
    && tail[0].op === 'vector' && Array.isArray(tail[0].args)) ? tail[0].args : tail;
  const dims: number[] = [];
  for (const node of nodes) {
    const n = resolveConstant(node, bindings, new Set(), fixedValues);
    if (n == null || !Number.isInteger(n) || n < 0) return null;
    dims.push(n);
  }
  return dims;
}

function classifyIid(
  rhsIR: IRNode, ast: any, bindings: any, fixedValues?: any,
): DerivationIid | null {
  if (!Array.isArray(rhsIR.args) || rhsIR.args.length < 2) return null;
  const baseName = resolveMeasureBaseName(ast.args[0], bindings);
  if (baseName == null) return null;
  const dims = iidDims(rhsIR, bindings, fixedValues);
  if (dims == null) return null;
  // §06 iid: a derived-zero record product has an empty table variate.
  // Scalar empty-product classification remains separate from the table path.
  if (dims.length === 1 && dims[0] === 0) {
    if (!_isRecordValuedMeasureBase(baseName, bindings)) return null;
    return { kind: 'iid', from: baseName, dims };
  }
  if (dims.some((n) => n === 0)) return null;
  return { kind: 'iid', from: baseName, dims };
}

// Demand-driven composite `rand` draw (engine-concepts §11 (demand-driven composite rand)).
//
// `samples, _ = rand(iid(M, count), state)` lowers (multi-LHS) to
// `samples = tuple_get(%mlhs, 0)` / `_ = tuple_get(%mlhs, 1)` with
// `%mlhs = rand(iid(M, count), state)`. This classifier intercepts the
// DRAW half — `tuple_get(<rand>, 0)` — and, when `M` is a COMPOSITE
// measure, routes it to the batched materialiser (kind `randsample`)
// instead of the per-draw measure walker (sampler.walk) that `evaluate`
// would use.
//
// Why: the walker can sample leaf distributions and simple measure
// algebra, but not a forward composite like `lawof(<broadcast over a
// stochastic iid vector>)` — it has no walker for `aggregate` /
// arbitrary value ops in measure position. The materialiser already
// samples such a measure correctly (it materialises the whole ancestor
// DAG); we just need `count` independent draws, which is exactly
// "materialise M at sampleCount = count" (each atom = one iid draw).
//
// Leaf gate: a single known-distribution inner stays on the existing
// path (pre-eval computes it via the batched `sampleLeafN`, preserving
// the bit-for-bit `builtin_sample ≡ rand+iid` invariant from stage 1).
// The fixedValues short-circuit in the materialiser keeps that path
// authoritative even if a randsample derivation were also present, but
// gating here keeps intent honest and avoids dead derivations.
//
// Scope: the DRAW half (index 0). The composite STATE half
// (`tuple_get(…,1)` — a successor rngstate for chaining a second rand) is
// handled UPSTREAM by lift's `rewriteCompositeRandSucc`, which rewrites the
// binding IR to the value-domain `rand_succ` op (so it arrives here as an
// ordinary evaluable, classified `kind:'evaluate'`); the leaf state half
// stays threaded via sampleLeafN. The decompose + leaf gate is the shared
// `classifyRandTuple` (lift.ts) so the draw and successor halves can't drift.
function classifyRandSample(
  rhsIR: IRNode, bindings: any, fixedValues?: any,
): any {
  const t = classifyRandTuple(rhsIR, bindings, 0);   // 0 = the DRAW half
  if (!t || !t.isComposite) return null;             // leaf draw stays on the batched path
  // Resolve the iid count (literal, or a fixed-phase binding ref via the
  // pre-eval cache). Null until fixedValues is populated → returning
  // null defers classification to the post-pre-eval pass.
  const count = resolveConstant(t.countIR, bindings, new Set(), fixedValues);
  if (count == null || !Number.isInteger(count) || count <= 0) return null;

  return { kind: 'randsample', from: t.fromIR.name, count, stateIR: t.stateIR };
}

// Stochastic kernel-broadcast: `broadcast(K, c1, c2, …)` where K is a
// distribution kernel → array-valued independent-product measure
// (spec §04). v1 scope: arg0 is a sampleable-distribution constructor
// used directly as the kernel (`broadcast(Normal, means, sigmas)`);
// the collection args bind to the distribution's parameters,
// positionally or by kwarg. The deterministic value-broadcast
// (`broadcast(f, …)` with f a function) returns null here and is
// handled as an ordinary value binding, not a measure.
//
// `fn(Dist(…))` / `kernelof` / multi-axis collections are documented
// follow-ups (TODO §04). Per-element shape resolution + sampling
// happens in matKernelBroadcast (length K is data-driven, resolved at
// materialise time — unlike iid's static integer dims).
function classifyKernelBroadcast(rhsIR: IRNode, ast: any, bindings: any): DerivationKernelBroadcast | null {
  if (!Array.isArray(rhsIR.args) || rhsIR.args.length < 1) return null;
  const k = rhsIR.args[0];
  const moduleKernel = k?.kind === 'ref' && require('./standard-modules.ts').standardModuleBinding(
    { kind: 'call', target: k }, bindings, 'ir');
  if (moduleKernel?.kind === 'distribution'
      && (require('./regression.ts').NAMES.has(moduleKernel.op) || SAMPLEABLE_DISTRIBUTIONS.has(moduleKernel.op))) {
    return { kind: 'kernelbroadcast', distOp: moduleKernel.op,
      argIRs: rhsIR.args.slice(1), kwargIRs: rhsIR.kwargs || null };
  }
  if (!k || k.kind !== 'ref' || k.ns !== 'self') return null;
  // Bare distribution-constructor kernel, not shadowed by a binding.
  const isBareDist = (SAMPLEABLE_DISTRIBUTIONS.has(k.name) || VECTOR_SAMPLE_N.has(k.name)) && !bindings.has(k.name);
  // MvNormal uses the materialiser's per-cell bijection path instead.
  const isBareVectorDist = VECTOR_OUTPUT_DISTRIBUTIONS.has(k.name)
    && !bindings.has(k.name);
  // Composite kernel-of-iid binding — fusion (b) Phase F shape.
  // Recognise broadcast(<user-kernel-binding>, …) when the binding
  // is `kernelof(iid(<BuiltinDist>, n), kw)` (lowered to
  // `functionof(lawof(iid(<BuiltinDist>, n)), kw)`). The runtime
  // (matKernelBroadcast) detects and handles this case.
  const isIidComposite = !isBareDist && !isBareVectorDist
    && _isIidCompositeKernelBinding(k.name, bindings);
  // Phase 4.2: joint-bodied user kernels — body shape is
  // `lawof(joint(<components>))` (positional or keyword), with each
  // component an anon-ref to a sampleable distribution. matKernel-
  // Broadcast dispatches to `_executeJointComposite` via the
  // COMPOSITE_BODY_RECOGNIZERS table.
  const isJointComposite = !isBareDist && !isBareVectorDist && !isIidComposite
    && _isJointCompositeKernelBinding(k.name, bindings);
  // Phase 4.3: jointchain-bodied user kernels — body shape is
  // `lawof(jointchain(<base>, <K_1>, …))`. Markov chain where each
  // step depends on the previous step's variate. matKernelBroadcast
  // dispatches to `_executeJointChainComposite` via the
  // COMPOSITE_BODY_RECOGNIZERS table.
  const isJointChainComposite = !isBareDist && !isBareVectorDist
    && !isIidComposite && !isJointComposite
    && _isJointChainCompositeKernelBinding(k.name, bindings);
  // Phase 4.4: nested-broadcast-bodied user kernels — body shape is
  // `lawof(broadcast(<bare_dist>, <kwargs>))`. Outer kernel-broadcast
  // dispatches to `_executeNestedBroadcastComposite`.
  const isNestedBroadcastComposite = !isBareDist && !isBareVectorDist
    && !isIidComposite && !isJointComposite && !isJointChainComposite
    && _isNestedBroadcastCompositeKernelBinding(k.name, bindings);
  // engine-concepts §21 5th kind: generative-bodied user kernels — body
  // shape is `lawof(<value-expr>)` where the value-expr closes over an
  // internal draw (a hoisted `draw(<DistCall>)` that isn't a boundary).
  // Tried LAST (most permissive) so it never shadows the four measure-
  // construction recognisers. matKernelBroadcast dispatches to
  // `_executeGenerativeComposite` via the COMPOSITE_BODY_RECOGNIZERS table.
  // Without this gate the binding falls through to the silent `null` below
  // (no derivation → the variate never materialises).
  // Measure-ALGEBRA-bodied user kernels — body shape is a §06 algebra
  // call (`normalize` / `superpose` / `weighted` / `logweighted` /
  // `truncate`), e.g. the §06 mixture spelling `p -> normalize(superpose(
  // weighted(p, M1), weighted(1 - p, M2)))`. Per §04 a `functionof` over a
  // measure node IS a kernel, so this broadcast is §04's independent
  // product measure. matKernelBroadcast dispatches to
  // `_executeMeasureAlgebraComposite` via COMPOSITE_BODY_RECOGNIZERS.
  // Without this gate the binding fell through to the value `evaluate`
  // classification below and the sampler hit the composite op in VALUE
  // position ("call op 'normalize' not evaluable in sampler context").
  const isMeasureAlgebraComposite = !isBareDist && !isBareVectorDist
    && !isIidComposite && !isJointComposite && !isJointChainComposite
    && !isNestedBroadcastComposite
    && _isMeasureAlgebraCompositeKernelBinding(k.name, bindings);
  const isGenerativeComposite = !isBareDist && !isBareVectorDist
    && !isIidComposite && !isJointComposite && !isJointChainComposite
    && !isNestedBroadcastComposite && !isMeasureAlgebraComposite
    && _isGenerativeCompositeKernelBinding(k.name, bindings);
  if (!isBareDist && !isBareVectorDist && !isIidComposite && !isJointComposite
      && !isJointChainComposite && !isNestedBroadcastComposite
      && !isMeasureAlgebraComposite && !isGenerativeComposite) return null;
  const argIRs = rhsIR.args.slice(1);
  const kwargIRs = rhsIR.kwargs ? Object.assign({}, rhsIR.kwargs) : null;
  if (argIRs.length === 0 && (!kwargIRs || Object.keys(kwargIRs).length === 0)) {
    return null;   // no parameter inputs → not a broadcast
  }
  return { kind: 'kernelbroadcast', distOp: k.name, argIRs: argIRs, kwargIRs: kwargIRs };
}

// Delegate to the shared classifier in `kernel-broadcast-shape.ts`.
// P7 (LANDED 2026-05-30) hoisted the structural recognition into a
// single source of truth; both classify-time (`derivations`) and
// runtime (`mat-broadcast`) consumers share it.
const _kernelBroadcastShape = require('./kernel-broadcast-shape.ts');
function _isIidCompositeKernelBinding(name: string, bindings: any): boolean {
  return _kernelBroadcastShape.isIidCompositeKernelBinding(name, bindings);
}
function _isJointCompositeKernelBinding(name: string, bindings: any): boolean {
  return _kernelBroadcastShape.isJointCompositeKernelBinding(name, bindings);
}
function _isJointChainCompositeKernelBinding(name: string, bindings: any): boolean {
  return _kernelBroadcastShape.isJointChainCompositeKernelBinding(name, bindings);
}
function _isNestedBroadcastCompositeKernelBinding(name: string, bindings: any): boolean {
  return _kernelBroadcastShape.isNestedBroadcastCompositeKernelBinding(name, bindings);
}
function _isGenerativeCompositeKernelBinding(name: string, bindings: any): boolean {
  return _kernelBroadcastShape.isGenerativeCompositeKernelBinding(name, bindings);
}

function _isMeasureAlgebraCompositeKernelBinding(name: string, bindings: any): boolean {
  return _kernelBroadcastShape.isMeasureAlgebraCompositeKernelBinding(name, bindings);
}

// broadcast(logdensityof, M, points) — evaluate a measure's density
// at MANY points. Reference (eager, per-point) realisation: the
// abstract lowering says logdensityof(M,_) is a batched closed-form
// expression in the point and broadcast maps it; flatppl-js is the
// EAGER engine (engine-concepts §11), so we map the trusted
// single-point logdensityof over the points — tractable M ⇒ no
// sampling. The principled FlatPIR-codegen path can later replace
// this with tests + this reference under it.
function classifyBroadcastLogdensity(rhsIR: IRNode, ast: any, bindings: any): DerivationBroadcastLogdensity | null {
  if (rhsIR.op !== 'broadcast' || !Array.isArray(rhsIR.args)
      || rhsIR.args.length !== 3) return null;
  const fIR = rhsIR.args[0];
  const mIR = rhsIR.args[1];
  const pIR = rhsIR.args[2];
  // First arg must be the bare `logdensityof` builtin (not a
  // user-shadowed binding).
  if (!fIR || fIR.kind !== 'ref' || fIR.ns !== 'self'
      || fIR.name !== 'logdensityof' || bindings.has('logdensityof')) {
    return null;
  }
  if (!isSelfRef(mIR) || !bindings.has(mIR.name)) return null;
  return { kind: 'broadcast_logdensity', measureName: mIR.name, pointsIR: pIR };
}

// broadcast(fn(logdensityof(M, _)), pts) — the idiomatic broadcasting
// surface (and its dot-sugar fn(logdensityof(M,_)).(pts)) for grid
// density evaluation. Lowers to a 2-arg broadcast whose head is an
// inline functionof of one parameter whose body is EXACTLY
// logdensityof(<self-measure>, <that param>). Recognise that precise
// shape and emit the SAME broadcast_logdensity derivation the bare
// 3-arg broadcast(logdensityof, M, pts) form produces, so it reuses
// matBroadcastLogdensity verbatim. Anything richer (a transformed
// point, a scaled/offset density, multiple params) does NOT match and
// falls through unchanged.
function classifyBroadcastFnLogdensity(
  rhsIR: IRNode, ast: any, bindings: any,
): DerivationBroadcastLogdensity | null {
  if (rhsIR.op !== 'broadcast' || !Array.isArray(rhsIR.args)
      || rhsIR.args.length !== 2) return null;
  const headIR: any = rhsIR.args[0];
  const pIR: any = rhsIR.args[1];
  // Head: inline functionof with exactly one parameter.
  if (!headIR || headIR.kind !== 'call' || headIR.op !== 'functionof'
      || !Array.isArray(headIR.params) || headIR.params.length !== 1) {
    return null;
  }
  const paramName = headIR.params[0];
  const body: any = headIR.body;
  // Body: exactly logdensityof(<measure>, <param>).
  if (!body || body.kind !== 'call' || body.op !== 'logdensityof'
      || !Array.isArray(body.args) || body.args.length !== 2) {
    return null;
  }
  const mIR: any = body.args[0];
  const xIR: any = body.args[1];
  if (!isSelfRef(mIR) || !bindings.has(mIR.name)) return null;
  // The point must be the functionof's own parameter, untouched — not
  // a transformed expression. Match by name (ns is the local param ns).
  if (!xIR || xIR.kind !== 'ref' || xIR.name !== paramName) return null;
  return { kind: 'broadcast_logdensity', measureName: mIR.name, pointsIR: pIR };
}

// `broadcast` is overloaded: stochastic kernel-broadcast
// (broadcast(Normal, mus, sigmas)) vs. broadcast(logdensityof, M,
// pts). Try the logdensity form first; fall back to kernel-broadcast
// (which only matches a bare SAMPLEABLE head, so the two never
// collide).
function classifyBroadcast(rhsIR: IRNode, ast: any, bindings: any): DerivationBroadcastLogdensity | DerivationKernelBroadcast | null {
  return classifyBroadcastLogdensity(rhsIR, ast, bindings)
      || classifyBroadcastFnLogdensity(rhsIR, ast, bindings)
      || classifyKernelBroadcast(rhsIR, ast, bindings);
}

// `logdensityof(M, x)` — per spec §sec:posterior, evaluate M's
// log-density at x. Result is REAL (a value, not a measure), but the
// classifier dispatch lives here uniformly: the materialiser computes
// per-prior-atom values via density.ts (logDensityConsumeN, tally='clamped'), so each
// prior atom θ_i contributes logp = logdensityof(M[θ_i], x). This is
// the same primitive that drives bayesupdate's reweight, just exposed
// as a scalar binding rather than folded into a posterior.
//
// Supported shape:
//   - M is a self-ref to a measure binding (sample / record / iid /
//     algebraic combinator chain — anything expandMeasureIR handles).
//   - x is resolvable to a concrete JS value (literal, array binding,
//     record literal, …) via resolveIRToValue. Variate observations
//     (x is itself a variate) are deferred — they require encoding
//     the observation into refArrays per atom, an extra path the
//     materialiser doesn't yet take.
function classifyLogdensityof(rhsIR: IRNode, ast: any, bindings: any): DerivationLogdensityof | DerivationLikelihoodDensity | null {
  if (!Array.isArray(rhsIR.args) || rhsIR.args.length !== 2) return null;
  const Mref   = rhsIR.args[0];
  const obsIR  = rhsIR.args[1];
  if (!isSelfRef(Mref)) return null;
  if (!bindings.has(Mref.name)) return null;
  // Standalone likelihood density (spec §06, audit H2):
  // `logdensityof(L, θ)` with L = likelihoodof(K, obs) is the kernel
  // scored at the GIVEN θ against the FIXED obs — pdf(κ(θ), obs) —
  // the spec's primary likelihood extraction. L is not a measure (no
  // derivation of its own), so the generic measure shape below can't
  // serve it; unwrap the L→K chain instead (the same resolution
  // bayesupdate uses) and carry θ as pointIR. matLikelihoodDensity
  // feeds the kernel's parametric inputs EXPLICITLY from θ.
  // `densityof(L, θ)` rides for free — it lowers to
  // `exp(<anon logdensityof>)`.
  const lk = _resolveLikelihood(Mref, bindings);
  if (lk) {
    return { kind: 'likelihood_density', ...lk, pointIR: obsIR };
  }
  // `logdensityof(bayesupdate(L, prior), θ)`: score a posterior at θ (#309).
  // Per spec §06 `bayesupdate(L, prior) ≡ logweighted(fn(logdensityof(L, _)),
  // prior)`, so the log-density at θ is `logdensityof(L, θ) + logdensityof(
  // prior, θ)`. Recognise it here and lower to the SUM of the two already-
  // supported scores (likelihood-density for L, generic logdensityof for the
  // prior). Without this the generic `logdensityof` fallthrough below tries to
  // materialise the posterior MEASURE, whose CLM feeds the prior measure as a
  // fed VALUE — but a measure has no .value/.samples, so feedInputs throws.
  const Mbind = bindings.get(Mref.name) as any;
  if (Mbind && isCallOp(Mbind.ir, 'bayesupdate', 2)) {
    const Lref = Mbind.ir.args[0];
    const priorRef = Mbind.ir.args[1];
    if (isSelfRef(priorRef) && bindings.has(priorRef.name)) {
      const plk = _resolveLikelihood(Lref, bindings);
      if (plk) {
        return { kind: 'posterior_density', priorName: priorRef.name, ...plk, pointIR: obsIR } as any;
      }
      // The L of a bayesupdate may itself be a `joint_likelihood` (spec §06
      // "Combining likelihoods"), which `_resolveLikelihood` declines — it
      // resolves one `likelihoodof` term. Fold the terms the same way the
      // standalone joint score does and carry them beside the prior, so the
      // posterior at θ is Σᵢ logdensityof(Lᵢ, θ) + logdensityof(prior, θ).
      const jsubs = _resolveJointLikelihoodTerms(Lref, bindings);
      if (jsubs) {
        return {
          kind: 'posterior_density',
          priorName: priorRef.name,
          subs: jsubs,
          pointIR: obsIR,
        } as any;
      }
    }
    // A bayesupdate whose L→K chain or prior doesn't resolve: fall through to
    // the generic path, keeping its loud materialise-time error (refuse-don't-
    // mislower) rather than silently producing a wrong number.
  }
  // `logdensityof(joint_likelihood(L1, …, Lk), θ)`: a joint likelihood is
  // the product of independent terms (spec §06), so its log-density folds
  // to the SUM of the per-term log-densities. Each term is itself a
  // `likelihoodof(K, obs)` — a self-ref to an L binding or an inline call
  // (the form the pyhf/HS3 importer emits). All terms must resolve, else
  // we can't honour the whole joint and defer (return null).
  const jointSubs = _resolveJointLikelihoodTerms(Mref, bindings);
  if (jointSubs) {
    return { kind: 'joint_likelihood_density', subs: jointSubs, pointIR: obsIR } as any;
  }
  // A measure built by weighted / logweighted / superpose over a NAMED
  // posterior (`weighted(2.0, post)`): its density at θ is closed form in the
  // components' densities (§06 — weighted adds log w, logweighted adds g,
  // superpose sums densities), and a posterior component scores like the
  // `logdensityof(post, θ)` case above. The density walker cannot score a
  // posterior inline (its likelihood is a separate scoring pass), so the
  // tree is carried here and combined per atom at materialise time.
  const tree = _posteriorDensityTree(Mref, bindings);
  if (tree && tree.needsTree) {
    return { kind: 'posterior_density_tree', tree: tree.node, pointIR: obsIR } as any;
  }
  // Hold the obs IR — the materialiser resolves it to a concrete JS
  // value at sample time, consulting fixedValues for any binding
  // refs. Classification cares only that an obs argument exists in
  // a recognisable shape; eager value resolution at classify time
  // forces a pre-eval-vs-classify ordering dance that we no longer
  // need.
  return { kind: 'logdensityof', measureName: Mref.name, obsIR };
}

/**
 * Classify `totalmass(M)` (spec §06) as a derivation that surfaces
 * the measure's tracked totalmass as a per-atom scalar value. The
 * materialiser reads M's `logTotalmass` and broadcasts `exp(...)` to
 * N atoms. Supported when M is a self-ref to a measure binding the
 * orchestrator can materialise (anything expandMeasureIR handles).
 */
// The density tree of a measure over named posteriors, or null when some
// node is outside weighted / logweighted / superpose / posterior / plain
// measure binding. `needsTree` also handles maps over record measures.
function _posteriorDensityTree(ir: any, bindings: any, path = new Set<string>()): { node: any; needsTree: boolean } | null {
  if (!ir) return null;
  if (isSelfRef(ir)) {
    const b = bindings.get(ir.name) as any;
    if (!b || !b.ir) return null;
    if (isCallOp(b.ir, 'bayesupdate', 2)) {
      const Lref = b.ir.args[0], priorRef = b.ir.args[1];
      if (!isSelfRef(priorRef) || !bindings.has(priorRef.name)) return null;
      const plk = _resolveLikelihood(Lref, bindings);
      if (plk) return { node: { op: 'posterior', priorName: priorRef.name, ...plk }, needsTree: true };
      const subs = _resolveJointLikelihoodTerms(Lref, bindings);
      if (subs) return { node: { op: 'posterior', priorName: priorRef.name, subs }, needsTree: true };
      return null;
    }
    if (isCallOp(b.ir, 'pushfwd', 2)) {
      const [map, base] = b.ir.args;
      const fn = bindings.get(map.name)?.ir;
      if (fn?.body?.op === 'record' && fn.params?.length === 1) {
        const inner = _posteriorDensityTree(base, bindings, path);
        if (inner) {
          return { node: { op: 'pushfwd', map: fn, inner: inner.node }, needsTree: true };
        }
      }
    }
    if (isCallOp(b.ir, 'weighted', 2) || isCallOp(b.ir, 'logweighted', 2) || (b.ir.kind === 'call' && b.ir.op === 'superpose')) {
      if (path.has(ir.name)) return null;
      path.add(ir.name);
      const inner = _posteriorDensityTree(b.ir, bindings, path);
      path.delete(ir.name);
      return inner;
    }
    return { node: { op: 'measure', name: ir.name }, needsTree: false };
  }
  if (isCallOp(ir, 'weighted', 2) || isCallOp(ir, 'logweighted', 2)) {
    const inner = _posteriorDensityTree(ir.args[1], bindings, path);
    if (!inner) return null;
    return { node: { op: ir.op, weightIR: ir.args[0], inner: inner.node }, needsTree: inner.needsTree };
  }
  if (ir.kind === 'call' && ir.op === 'superpose' && Array.isArray(ir.args) && ir.args.length > 0) {
    const parts = ir.args.map((a: any) => _posteriorDensityTree(a, bindings, path));
    if (parts.some((p: any) => !p)) return null;
    return { node: { op: 'superpose', parts: parts.flatMap((p: any) => p.node.op === 'superpose' ? p.node.parts : [p.node]) }, needsTree: parts.some((p: any) => p.needsTree) };
  }
  return null;
}

function classifyTotalmass(rhsIR: IRNode, ast: any, bindings: any): DerivationTotalmass | null {
  if (!Array.isArray(rhsIR.args) || rhsIR.args.length !== 1) return null;
  const Mref = rhsIR.args[0];
  if (!isSelfRef(Mref)) return null;
  if (!bindings.has(Mref.name)) return null;
  return { kind: 'totalmass', measureName: Mref.name };
}

/**
 * Classify `truncate(M, S)` (spec §06): restricts the support of
 * measure M to set S, with ν(A) = M(A ∩ S). Per spec, truncate does
 * NOT normalize — the resulting measure carries M(S) as its
 * totalmass, which the materialiser surfaces via logTotalmass.
 *
 * Supported shape:
 *   - M is a self-ref to a measure binding (anything resolveMeasureBaseName
 *     accepts; the materialiser walks the parent measure for samples).
 *   - S is a set expression parseSetIR can lift to a structural
 *     descriptor: interval(lo, hi) with fixed bounds, or one of the
 *     named real / integer / boolean sets. An interval with live bounds keeps
 *     its IR for per-atom membership and normalization.
 */
function classifyTruncate(rhsIR: IRNode, ast: any, bindings: any, fixedValues?: any): DerivationTruncate | null {
  if (!Array.isArray(rhsIR.args) || rhsIR.args.length !== 2) return null;
  const baseName = resolveMeasureBaseName(ast.args[0], bindings);
  if (baseName == null) return null;
  const setDescr = parseSetIR(rhsIR.args[1], bindings, fixedValues);
  if (setDescr == null) {
    const setIR = rhsIR.args[1];
    // A record restricts each field. Keep a positional product inline
    // for per-point integration unless its fixed mass factors exactly.
    if (setIR?.kind === 'call' && setIR.op === 'cartprod') {
      if (!setIR.fields?.length) {
        const base = bindings.get(baseName)?.ir;
        const cut = { ...rhsIR, args: [base, setIR] };
        if (!base || require('./normalize-mass.ts').productBoxLogMass(cut, { bindings, fixedValues }) == null) return null;
      }
    } else if (!isCallOp(setIR, 'interval', 2)) return null;
    return { kind: 'truncate', from: baseName, setDescr: null, setIR, supportIR: setIR };
  }
  return { kind: 'truncate', from: baseName, setDescr, supportIR: rhsIR.args[1] };
}

// pushfwd(f, M) — first-class measure-op classifier. Per spec §06:
// pushforward of measure M through function f. The result is a measure
// whose variate is `f(x)` for x ~ M.
//
// Sampling (matPushfwd): one batched call to evaluateExprN over M's
// per-atom samples. Density (density.walkPushfwd): score M at
// f_inv(y), subtract logvolume(f_inv(y)) — requires the f arg to be
// a `bijection(...)` annotation (otherwise density isn't tractable in
// general and we throw a clear error).
//
// Supported f bindings: fn / functionof / kernelof / bijection. The
// pushfwd's f-position lift signature (see signatureOf) lifts inline
// fn / functionof shapes to anon bindings, so by the time we classify
// here both args are self-refs.
// The literal field names of a `get` selector IR: a single string literal
// (`get(_, "a")`) → ['a']; a `vector` of string literals
// (`get(_, ["a", "c"])`) → ['a','c']. Integer-index selectors (positional
// projection of an iid/array measure) return null — a documented follow-up
// (spec §06 case-2 lists iid, but its closed-form needs a positional rewrite
// + the H7 reused-factor re-seed; the named-product case is the common one).
function _selectorNames(sel: any): string[] | null {
  if (!sel) return null;
  if (sel.kind === 'lit' && typeof sel.value === 'string') return [sel.value];
  if (sel.kind === 'call' && sel.op === 'vector' && Array.isArray(sel.args)) {
    const names: string[] = [];
    for (const a of sel.args) {
      if (!a || a.kind !== 'lit' || typeof a.value !== 'string') return null;
      names.push(a.value);
    }
    return names.length > 0 ? names : null;
  }
  return null;
}

// The component map { fieldName → component binding ref } of a measure
// binding whose IR is an explicit NAMED product (`joint`/`record` with
// `fields`), following plain aliases and `lawof`. Returns null for any other
// shape (positional joint, iid, relabel, distribution, …). Mirrors
// classifyRecordOrJoint's named-field extraction so the projected derivation
// references the exact same sub-bindings the base uses.
//
// `lawof` is transparent here in both of its readings, and the projection
// identity holds for each. On a MEASURE argument `lawof` is the identity
// (spec §04 "Reification to measures"), so the base is the product itself.
// On a record VALUE — `lawof(record(c = a, d = b))`, whose components are
// draw bindings rather than sub-measures — the argument reifies to "the
// total law of the recorded variates" (§04), and a law pushed forward
// through a deterministic map is the law of the mapped value. Projecting to
// a field subset is therefore the law of the retained subrecord, which is
// the same `record` derivation over the same component bindings. Both
// readings collapse to dropping the un-selected components.
function _namedProductComponents(
  name: string, bindings: any, seen: Set<string>,
): Record<string, string> | null {
  if (!name || seen.has(name)) return null;
  seen.add(name);
  const b = bindings.get(name);
  if (!b || !b.ir) return null;
  const ir = b.ir;
  if (ir.kind === 'ref' && ir.ns === 'self') {
    return _namedProductComponents(ir.name, bindings, seen);
  }
  if (ir.kind === 'call' && ir.op === 'lawof' && Array.isArray(ir.args)
      && ir.args.length === 1 && isSelfRef(ir.args[0])) {
    return _namedProductComponents(ir.args[0].name, bindings, seen);
  }
  if (ir.kind === 'call' && (ir.op === 'joint' || ir.op === 'record')
      && Array.isArray(ir.fields) && ir.fields.length > 0) {
    const comp: Record<string, string> = {};
    for (const f of ir.fields) {
      if (!f.value || f.value.kind !== 'ref' || f.value.ns !== 'self') return null;
      comp[f.name] = f.value.name;
    }
    return comp;
  }
  return null;
}

// Spec §06 case-2 detector. `pushfwd(fn(get(_, S)), M)` where M is an
// explicit named product is the closed-form marginal over the selected
// components. Returns a `record` derivation (multi-name S) or an `alias`
// derivation (single-name S — the bare component), or null when this is not
// a structural projection of a named product (→ the bijection path).
//
// The returned derivation carries `projectionDropped`: every component
// binding the projection integrates out, at every level of a nested path.
// §06's pushfwd is mass-preserving — `(f_*M)(Y) = M(f^{-1}(Y))` gives
// `(π₁* M)(A) = M₁(A)·M₂(Ω₂)` — so those components contribute a scalar mass
// factor to the marginal, NOT nothing. `_carryProjectionDroppedMass` resolves
// the factor once classification is complete.
function _detectStructuralProjection(
  fnRef: string, baseRef: string, bindings: any,
): DerivationRecord | DerivationAlias | null {
  const fb = bindings.get(fnRef);
  const sel = fieldProjectionSelector(fb && fb.ir);
  if (!sel) return null;
  return _projectNamedProduct(sel, _namedProductComponents(baseRef, bindings, new Set<string>()), bindings);
}

// The projection of a named product with component map `comp` onto the fields
// `sel` selects, or null when `sel` does not name its fields.
function _projectNamedProduct(
  sel: { prefix: string[]; names: string[]; bare: boolean },
  comp: Record<string, string> | null, bindings: any,
): DerivationRecord | DerivationAlias | null {
  const dropped: string[] = [];
  // Each `prefix` step descends one level into a nested named product, so a
  // record of records projects field-by-field (`fn(_.a.x)`). The siblings
  // passed over at EVERY level are integrated out, so each level's
  // un-descended components join the dropped set.
  for (const nm of sel.prefix) {
    if (!comp || !Object.prototype.hasOwnProperty.call(comp, nm)) return null;
    for (const other of Object.keys(comp)) {
      if (other !== nm) dropped.push(comp[other]);
    }
    comp = _namedProductComponents(comp[nm], bindings, new Set<string>());
  }
  if (!comp) return null;
  for (const nm of sel.names) {
    if (!Object.prototype.hasOwnProperty.call(comp, nm)) return null;
  }
  const kept = new Set<string>(sel.names);
  for (const other of Object.keys(comp)) {
    if (!kept.has(other)) dropped.push(comp[other]);
  }
  // Single-name selector → the bare component value (a scalar measure): an
  // alias to that sub-measure. Multi-name → the projected record.
  if (sel.bare) {
    return { kind: 'alias', from: comp[sel.names[0]], projectionDropped: dropped };
  }
  const fields: Record<string, string> = {};
  for (const nm of sel.names) fields[nm] = comp[nm]; // selector order (get semantics)
  return { kind: 'record', fields, projectionDropped: dropped };
}

// The scalar mass factor §06's mass-preserving pushforward leaves on a
// structural projection's marginal: `weighted(Z_dropped, marginal)` with
// `Z_dropped = ∏ totalmass(dropped_k)`. Runs after classification because
// certifying a dropped component's mass needs its EXPANDED measure IR, hence
// its derivation.
//
// `Z_dropped = 1` needs no wrapper (`weighted(1, M) ≡ M`), so a projection
// whose dropped components are all probability measures keeps exactly the
// derivation it had.
//
// `closedFormLogTotalmass` is the certificate, with its `truncate` arm on: a
// dropped `truncate`'s mass is the exact CDF difference over the interval, and
// the engine's own tracked mass for one is an accept-rate ESTIMATE that would
// make a closed-form marginal density depend on the sampler's seed. The
// certificate still declines a latent-dependent weight (whose "mass" is not a
// scalar at all) and a truncation with no closed-form CDF, so an uncertified
// factor is tagged for refusal rather than guessed: a marginal wrong by an
// unknown factor is worse than no marginal.
//
// `projectionDroppedIR` carries the same certification for a dropped
// `jointchain` transition, whose mass belongs to a KERNEL BODY rather than to
// a binding, so there is nothing for `expandMeasureIR` to expand.
function _carryProjectionDroppedMass(bindings: any, derivations: any): void {
  const CERT = { truncate: true };
  for (const name of Object.keys(derivations)) {
    const d: any = derivations[name];
    const dropped: string[] | undefined = d && d.projectionDropped;
    const droppedIR: { label: string; ir: any }[] | undefined
      = d && d.projectionDroppedIR;
    if (!dropped && !droppedIR) continue;
    delete d.projectionDropped;
    delete d.projectionDroppedIR;
    let logZ = 0;
    let uncertified: string | null = null;
    for (const ref of (dropped || [])) {
      const ir = expandMeasureIR(ref, derivations, undefined, bindings);
      const z = ir == null ? null : closedFormLogTotalmass(ir, bindings, CERT);
      if (z == null || !Number.isFinite(z)) { uncertified = ref; break; }
      logZ += z;
    }
    for (const e of (uncertified == null ? (droppedIR || []) : [])) {
      // A kernel body reaches its own sub-measures by ref, so expand the
      // measure positions first — the certificate reads structure, and a bare
      // ref would decline a mass that is closed-form one hop away.
      const ir = expandMeasureRefsInIR(e.ir, derivations, undefined, bindings);
      const z = ir == null ? null : closedFormLogTotalmass(ir, bindings, CERT);
      if (z == null || !Number.isFinite(z)) { uncertified = e.label; break; }
      logZ += z;
    }
    if (uncertified != null) {
      d.uncertifiedDroppedMass = uncertified;
      continue;
    }
    if (logZ === 0) continue;
    // An `alias` marginal already names a binding, so `weighted` can wrap it
    // directly. Any other marginal is a fresh measure with no name of its
    // own, so it moves to a synthetic binding for `weighted.from` to point at.
    if (d.kind === 'alias') {
      derivations[name] = { kind: 'weighted', from: d.from, logShift: logZ };
      continue;
    }
    const inner = '%projmarginal:' + name;
    bindings.set(inner, _syntheticMeasureBinding(inner, d));
    derivations[inner] = d;
    derivations[name] = { kind: 'weighted', from: inner, logShift: logZ };
  }
}

// A binding for a marginal derivation that has no name of its own, so that
// `weighted.from` can point at it. The derivation is set alongside, so nothing
// re-classifies the binding; the IR mirrors the derivation only for consumers
// that read a binding's own RHS.
function _syntheticMeasureBinding(inner: string, d: any): any {
  let deps: string[] = [];
  let ir: any = null;
  const selfRef = (n: string) => ({ kind: 'ref', ns: 'self', name: n });
  if (d.kind === 'record') {
    deps = Object.keys(d.fields).map((f: string) => d.fields[f]);
    ir = {
      kind: 'call', op: 'joint',
      fields: Object.keys(d.fields).map((f: string) => (
        { name: f, value: selfRef(d.fields[f]) })),
    };
  } else if (d.kind === 'iid') {
    deps = [d.from];
    ir = {
      kind: 'call', op: 'iid',
      args: [selfRef(d.from), { kind: 'lit', value: d.dims[0] }],
    };
  } else {
    // jointchain. Each step is a base or kernel binding ref, or an inline
    // kernel, which is how the surface spells the chain's own arguments.
    const argOf = (st: any) => (st.ref != null ? selfRef(st.ref) : st.kernelIR);
    deps = d.steps.filter((st: any) => st.ref != null).map((st: any) => st.ref);
    ir = d.labels
      ? {
        kind: 'call', op: 'jointchain',
        fields: d.steps.map((st: any, i: number) => (
          { name: d.labels[i], value: argOf(st) })),
      }
      : { kind: 'call', op: 'jointchain', args: d.steps.map(argOf) };
  }
  return {
    name: inner,
    names: [inner],
    line: 0,
    rhs: null,
    type: 'call',
    deps,
    callDeps: [],
    bodyDeps: [],
    paramSourceDeps: [],
    // No AST: the caller sets the derivation, so nothing re-classifies it.
    node: { value: null, loc: null },
    nameLoc: null,
    // Keeps the synthetic binding out of the fixed-phase dead-end sweep.
    phase: null,
    inferredType: null,
    ir,
  };
}

// The integer-index selection a callable performs when it is a PURE index
// projection of its lone parameter — §07's 1-based array and tuple selectors
// inside §06 case-2's `pushfwd(fn(get(_, [...])), M)`. `bare` marks the
// element-access spelling `get(_, 1)`, whose result is the coordinate's own
// value rather than a one-element array.
//
// The name-selector sibling `fieldProjectionSelector` reads a nested path; this
// one refuses any nesting. An `iid` coordinate and a chain step are whole
// factors of the product being projected, not containers to descend into, so a
// second `get` on the way in is a different operation with a different answer.
function _indexProjectionSelector(
  ir: any,
): { indices: number[]; bare: boolean } | null {
  if (!ir || ir.op !== 'functionof') return null;
  const params: any[] = Array.isArray(ir.params) ? ir.params : [];
  if (params.length !== 1) return null;
  const node = ir.body;
  if (!node || node.kind !== 'call' || node.op !== 'get'
      || !Array.isArray(node.args) || node.args.length !== 2) return null;
  const inner = node.args[0];
  if (!inner || inner.kind !== 'ref'
      || (inner.ns !== '%local' && inner.ns !== 'self')
      || inner.name !== params[0]) return null;
  const sel = node.args[1];
  if (!sel) return null;
  if (sel.kind === 'lit' && Number.isInteger(sel.value)) {
    return { indices: [sel.value], bare: true };
  }
  if (sel.kind === 'call' && sel.op === 'vector'
      && Array.isArray(sel.args) && sel.args.length > 0) {
    const indices: number[] = [];
    for (const a of sel.args) {
      if (!a || a.kind !== 'lit' || !Number.isInteger(a.value)) return null;
      indices.push(a.value);
    }
    return { indices, bare: false };
  }
  return null;
}

// The closed-form marginal of a structural projection onto k coordinates of a
// positional `iid(M, n)`, or null when this is not that projection.
//
// §06 case 2: "Engines must support projections onto whole factors of
// independent `joint` or `iid` products … Omitted factors contribute their
// total masses." An `iid`'s coordinates are independent and IDENTICALLY
// distributed, so which k of them the selector keeps does not matter: the
// marginal is `iid(M, k)` and the dropped n − k coordinates contribute
// `totalmass(M)^(n−k)`. Repeating M's ref once per dropped coordinate is how
// that power reaches `_carryProjectionDroppedMass`, which multiplies the list.
function _iidFactorProjection(fIR: any, base: any): any {
  // A multi-axis `iid` is a product over a shape, not a flat coordinate list,
  // so an integer selector does not name one of its factors.
  if (!Array.isArray(base.dims) || base.dims.length !== 1) return null;
  const n = base.dims[0];
  const sel = _indexProjectionSelector(fIR);
  if (!sel) return null;
  const kept = new Set<number>();
  for (const i of sel.indices) {
    // Out of range, or the same coordinate twice: not a projection onto whole
    // distinct factors. Leave it to the general pushfwd path.
    if (i < 1 || i > n || kept.has(i)) return null;
    kept.add(i);
  }
  const dropped: string[] = [];
  for (let j = kept.size; j < n; j++) dropped.push(base.from);
  if (sel.bare) {
    return { kind: 'alias', from: base.from, projectionDropped: dropped };
  }
  return { kind: 'iid', from: base.from, dims: [kept.size], projectionDropped: dropped };
}

// The `functionof` IR of a kernel step held as a binding ref, mirroring the
// fallback in `expandMeasureIR`'s jointchain case.
function _kernelFunctionIR(ref: any, bindings: any): any {
  const b = ref == null ? null : bindings && bindings.get(ref);
  const ir = b && b.ir;
  return (ir && ir.kind === 'call' && ir.op === 'functionof') ? ir : null;
}

// The closed-form marginal of a structural projection onto a PREFIX of a
// `jointchain`, or null when this is not that projection.
//
// §06 case 2: "Engines must also support `jointchain` prefix projections when
// the omitted transitions are normalized and the retained prefix density is
// supported." Only a dependency-respecting prefix is closed form. The chain's
// density is `p(a)·p(b|a)·p(c|a,b)` (§06 `jointchain`), so integrating the LAST
// transitions out leaves `∫p(c|a,b) dc = totalmass(K(a,b))` as a factor on the
// retained prefix — the general mass rule, not a normalization assumption, so
// an unnormalized dropped transition scales the prefix instead of refusing.
// Integrating out an EARLY step instead leaves a genuine integral over that
// step's variate, which §06 sends to the composed-measure rules and their
// refusals: this returns null there and the projection keeps the general
// pushfwd path.
//
// The factor is a scalar only when a dropped transition's mass does not move
// with the retained variates. The certificate reads the kernel BODY, where
// those variates appear as `%local` refs that `resolveConstant` cannot resolve,
// so a mass that depends on them declines and the projection refuses.
function _chainPrefixProjection(fIR: any, base: any, bindings: any, derivations: any): any {
  // `kchain` marginalizes the intermediate variate, so its variate is the last
  // step alone and a prefix selector does not name a factor of it.
  if (base.marginalize) return null;
  const steps: any[] = Array.isArray(base.steps) ? base.steps : [];
  if (steps.length < 2) return null;
  const labels: string[] | null = base.labels || null;
  const sel = fieldProjectionSelector(fIR);
  let keep: number;
  let bare: boolean;
  if (labels) {
    if (!sel || sel.prefix.length > 0) return null;
    keep = sel.names.length;
    for (let i = 0; i < keep; i++) if (sel.names[i] !== labels[i]) return null;
    bare = sel.bare;
  } else if (sel) {
    // A chain of record-valued steps has the merged record as its variate
    // (§06 `cat`), so a name selector keeps the steps whose fields it lists.
    return _recordChainPrefixProjection(sel, steps, bindings, derivations);
  } else {
    const sel = _indexProjectionSelector(fIR);
    if (!sel) return null;
    keep = sel.indices.length;
    for (let i = 0; i < keep; i++) if (sel.indices[i] !== i + 1) return null;
    bare = sel.bare;
  }
  // Nothing dropped is the identity map, which needs no rewrite.
  if (keep < 1 || keep >= steps.length) return null;
  const droppedIR = _droppedChainSteps(steps, keep, bindings);
  if (keep > 1) {
    return {
      kind: 'jointchain',
      marginalize: false,
      labels: labels ? labels.slice(0, keep) : null,
      steps: steps.slice(0, keep),
      projectionDroppedIR: droppedIR,
    };
  }
  // A one-step prefix is the base measure itself. A bare selector yields its
  // own value; a one-name keyword selector yields a one-field record over it.
  // A one-element POSITIONAL selector would yield a one-element tuple, a shape
  // this rewrite has no derivation for, so it declines.
  const b0 = steps[0];
  if (b0.kernel || b0.ref == null) return null;
  if (bare) return { kind: 'alias', from: b0.ref, projectionDroppedIR: droppedIR };
  if (!labels) return null;
  return {
    kind: 'record',
    fields: { [labels[0]]: b0.ref },
    projectionDroppedIR: droppedIR,
  };
}

// The dropped transitions of a chain prefix that keeps `keep` steps.
function _droppedChainSteps(steps: any[], keep: number, bindings: any): { label: string; ir: any }[] {
  const droppedIR: { label: string; ir: any }[] = [];
  for (let j = keep; j < steps.length; j++) {
    const f = steps[j].kernelIR || _kernelFunctionIR(steps[j].ref, bindings);
    droppedIR.push({ label: steps[j].var, ir: (f && f.body) || null });
  }
  return droppedIR;
}

// The prefix projection of a chain of record-valued steps. The selector must
// list the fields of the first `keep` steps in chain order: those fields are
// the prefix's own variate. A bare one-name selector also needs the first
// step to be a record of draws, so the kept field has its own component.
function _recordChainPrefixProjection(
  sel: { prefix: string[]; names: string[]; bare: boolean },
  steps: any[], bindings: any, derivations: any,
): any {
  if (sel.prefix.length > 0) return null;
  const fields: string[] = [];
  let keep = 0;
  while (keep < steps.length && fields.length < sel.names.length) {
    const own = _chainStepFields(steps[keep], bindings, derivations);
    if (!own) return null;
    fields.push(...own);
    keep++;
  }
  if (keep >= steps.length || fields.length !== sel.names.length) return null;
  for (let i = 0; i < fields.length; i++) if (fields[i] !== sel.names[i]) return null;
  const droppedIR = _droppedChainSteps(steps, keep, bindings);
  if (keep > 1) {
    if (sel.bare) return null;
    return {
      kind: 'jointchain', marginalize: false, labels: null,
      steps: steps.slice(0, keep), projectionDroppedIR: droppedIR,
    };
  }
  const b0 = steps[0];
  if (b0.kernel || b0.ref == null) return null;
  if (!sel.bare) return { kind: 'alias', from: b0.ref, projectionDroppedIR: droppedIR };
  const d0 = derivations[_aliasRoot(b0.ref, derivations)];
  const from = d0 && d0.kind === 'record' && d0.fields[sel.names[0]];
  return from ? { kind: 'alias', from, projectionDroppedIR: droppedIR } : null;
}

function _aliasRoot(name: string, derivations: any): string {
  let n = name;
  for (let guard = 0; guard < 64 && derivations[n] && derivations[n].kind === 'alias'; guard++) {
    n = derivations[n].from;
  }
  return n;
}

// The field names a record-valued chain step adds to the chain's variate, in
// order, or null when the step's variate is not a record of known fields.
function _chainStepFields(step: any, bindings: any, derivations: any): string[] | null {
  let ref: string | null = step.ref == null ? null : step.ref;
  const body = step.kernelIR && step.kernelIR.body;
  if (body) {
    // An inline step's body is `lawof(<record value>)`.
    if (body.kind !== 'call' || body.op !== 'lawof' || !isSelfRef(body.args && body.args[0])) return null;
    ref = body.args[0].name;
  }
  if (ref == null) return null;
  const d = derivations[_aliasRoot(ref, derivations)];
  if (d && d.kind === 'record' && d.fields) return Object.keys(d.fields);
  // A named kernel or measure carries its variate in its inferred type.
  const t = bindings.get(ref)?.inferredType;
  const m = t && t.kind === 'kernel' ? t.result : t;
  const dom = m && m.kind === 'measure' ? m.domain : null;
  return dom && dom.kind === 'record' && dom.fields ? Object.keys(dom.fields) : null;
}

// Spec §06 case-2 for the product bases `_namedProductComponents` cannot
// reach: a positional `iid`, a `jointchain`, and a `record` reached through
// `relabel`. Both were classified as a
// general `pushfwd`, whose density then demanded a bijection annotation for a
// marginal §06 requires an engine to support.
//
// Runs after classification, because the base's step or coordinate structure
// lives in ITS derivation, and before the cascade-prune, because that prune
// drops a `logdensityof` over a projection `pushfwd` — a rewrite after it would
// come too late for the density query to survive.
function _projectProductBases(bindings: any, derivations: any): void {
  for (const name of Object.keys(derivations)) {
    const d: any = derivations[name];
    if (!d || d.kind !== 'pushfwd' || d.from == null || d.fnRef == null) continue;
    const base: any = derivations[d.from];
    if (!base) continue;
    // A base that is ITSELF a marginal still owes a mass factor that this pass
    // has not resolved. Reading its structure would build a marginal carrying
    // only the second projection's dropped mass, low by the first's, so leave
    // the projection on the general path instead.
    if (base.projectionDropped || base.projectionDroppedIR) continue;
    const fb = bindings.get(d.fnRef);
    const fIR = fb && fb.ir;
    // A `record` base reached here through a shape the classifier's own
    // product reader does not follow, such as `relabel(joint(...), names)`.
    const sel = base.kind === 'record' ? fieldProjectionSelector(fIR) : null;
    const marginal = base.kind === 'iid' ? _iidFactorProjection(fIR, base)
      : base.kind === 'jointchain' ? _chainPrefixProjection(fIR, base, bindings, derivations)
        : sel ? _projectNamedProduct(sel, base.fields, bindings)
          : null;
    if (marginal) derivations[name] = marginal;
  }
}

// Refuse a structural projection whose dropped components' total mass the
// engine cannot certify. Called from the two derivation dispatch points —
// the materialiser's kind dispatch and `_expandByName` — so neither the
// sampled measure nor the scored density can answer past the gap.
function assertProjectionMassCertified(name: string, d: any): void {
  const ref = d && d.uncertifiedDroppedMass;
  if (!ref) return;
  throw engineLimitation(
    'a structural projection over a component with an uncertified mass',
    'sampling and density',
    "'" + name + "' marginalises '" + ref + "', whose total mass this engine "
    + 'does not certify. §06 makes pushfwd mass-preserving, so the marginal '
    + "carries that component's mass as a factor — normalize the component to "
    + 'make the factor 1');
}

// The field selection a callable's IR performs when it is a PURE record
// projection of its lone parameter — spec §06 case-2's
// `fn(get(_, [...]))` — else null.
//
// `names` are the fields the LAST `get` selects, and `bare` marks the
// single-name spelling `get(_, "a")`, spec §07's element access, whose result
// is the field's own value rather than a one-field sub-record. `prefix` holds
// the intermediate field names of a nested path — `fn(_.a.x)`, which §07
// lowers to `get(get(_, "a"), "x")`. Note that §07's array selector is
// SUBSET SELECTION within one record, so `get(_, ["a", "x"])` names two
// fields of the SAME record and is not a path; a path is spelled as nested
// `get`s. Every intermediate step must be element access, since a subset
// selection mid-path would select from several sub-records at once.
//
// Shared by the classifier (which rewrites a projection of an explicit named
// product to the projected product) and by matPushfwd (which projects an
// already-materialised record base by selecting its columns). Both must agree
// on what counts as a projection, or one path rewrites a shape the other
// evaluates.
function fieldProjectionSelector(
  ir: any,
): { prefix: string[]; names: string[]; bare: boolean } | null {
  // An `fn(...)` projection lowers to a `functionof` IR but carries binding
  // type 'fn', so gate on the IR op, not the type label.
  if (!ir || ir.op !== 'functionof') return null;
  const params: any[] = Array.isArray(ir.params) ? ir.params : [];
  if (params.length !== 1) return null;
  // Peel the `get` chain from the outside in, so the last step read is the
  // innermost one — the one applied to the parameter.
  const steps: { names: string[]; bare: boolean }[] = [];
  let node = ir.body;
  for (;;) {
    // A pure projection: `get(<selectable>, <name selector>)`, bottoming out
    // at the lone param. §07 makes dot access the same construct —
    // "`r.a` ≡ `get(r, "a")`" — and the lowerer spells the sugar `get_field`,
    // so both ops select here or `fn(_.a)` would lose the closed-form
    // marginal that `fn(get(_, "a"))` gets.
    if (!node || node.kind !== 'call'
        || (node.op !== 'get' && node.op !== 'get_field')
        || !Array.isArray(node.args) || node.args.length !== 2) return null;
    const names = _selectorNames(node.args[1]);
    if (!names) return null;
    steps.push({ names, bare: node.args[1].kind === 'lit' });
    const inner = node.args[0];
    // The lone param ref: `%local` (fn-hole / placeholder form) or a
    // `self` ref of the param's name (identifier-bound boundary form,
    // spec-shaped bodies §11 — `functionof(get(x, [...]), x = x)`).
    if (inner && inner.kind === 'ref'
        && (inner.ns === '%local' || inner.ns === 'self')
        && inner.name === params[0]) break;
    node = inner;
  }
  const last = steps[0];
  const prefix: string[] = [];
  for (let i = steps.length - 1; i >= 1; i--) {
    if (!steps[i].bare) return null;
    prefix.push(steps[i].names[0]);
  }
  return { prefix, names: last.names, bare: last.bare };
}

// The ordered component list of a measure IR that is an explicit product
// (`joint`/`record`), following self-refs — generalises
// `_namedProductComponents` to ALSO cover POSITIONAL products (`.args`,
// no field names) and to accept an INLINE product call directly (not
// just a ref to a binding holding one). `name` is the field name for a
// named component, or null for a positional one; `ref` is always a
// binding name (every product component's value is a self-ref after
// lift — liftMeasure hoists inline sub-measures for joint's positional /
// named-field slots). Returns null for any non-product shape (a bare
// distribution call, a scalar-measure ref, iid, jointchain, …) — the
// caller (classifyRelabel) falls back to its scalar-rename path.
function _productComponents(
  ir: any, bindings: any, seen: Set<string>,
): { name: string | null; ref: string }[] | null {
  if (!ir) return null;
  if (ir.kind === 'ref' && ir.ns === 'self') {
    if (seen.has(ir.name)) return null;
    seen.add(ir.name);
    const b = bindings.get(ir.name);
    if (!b || !b.ir) return null;
    return _productComponents(b.ir, bindings, seen);
  }
  if (ir.kind === 'call' && (ir.op === 'joint' || ir.op === 'record')) {
    if (Array.isArray(ir.fields) && ir.fields.length > 0) {
      const out: { name: string | null; ref: string }[] = [];
      for (const f of ir.fields) {
        if (!f.value || f.value.kind !== 'ref' || f.value.ns !== 'self') return null;
        out.push({ name: f.name, ref: f.value.name });
      }
      return out;
    }
    if (Array.isArray(ir.args) && ir.args.length > 0) {
      const out: { name: string | null; ref: string }[] = [];
      for (const a of ir.args) {
        if (!a || a.kind !== 'ref' || a.ns !== 'self') return null;
        out.push({ name: null, ref: a.name });
      }
      return out;
    }
  }
  return null;
}

// Whether binding `name`'s own RHS is `relabel(<base>, [singleName])` —
// the shape the named-form desugaring (spec §06 `joint(name=M, …) ≡
// joint(relabel(M, ["name"]), …)`) produces for one positional joint
// component. Returns the single name, or null when `name` isn't a
// single-name relabel binding. Consumed by `classifyRecordOrJoint` to
// recognise an all-relabeled positional joint as the kwarg-equivalent
// record shape rather than a bare tuple.
function _singleRelabelName(name: string, bindings: any): string | null {
  const b = bindings.get(name);
  if (!b || !b.ir) return null;
  const ir = b.ir;
  if (ir.kind !== 'call' || ir.op !== 'relabel'
      || !Array.isArray(ir.args) || ir.args.length !== 2) return null;
  const names = _selectorNames(ir.args[1]);
  if (!names || names.length !== 1) return null;
  return names[0];
}

// relabel(M, names) — first-class measure-op classifier (spec §04 / §06
// named-form desugaring: `joint(name=M, …) ≡ joint(relabel(M, ["name"]),
// …)`, equivalently `relabel(M,names) ≡ pushfwd(fn(relabel(_,names)),M)`).
// Two shapes, mirroring classifyPushfwd's structural-projection split:
//
//   - M is itself an explicit product (positional or named joint/record,
//     possibly through a chain of self-refs): `names` relabels M's
//     components positionally — a `record` derivation whose fields are
//     `names[i] → component_i`'s binding ref. This is case-B of the
//     desugaring: `relabel(joint(A, B), ["a","b"])`.
//   - M has one coordinate and `names` has one name: preserve the base
//     under that record field. Lift supplies a binding for an inline leaf.
//     classifyRecordOrJoint unwraps these fields when named components are
//     combined, preserving the same shape as the keyword spelling.
// Other bases retain one joint atom and rename its components at materialisation.
function classifyRelabel(rhsIR: IRNode, ast: any, bindings: any): DerivationRecord | DerivationRelabel | null {
  if (!Array.isArray(rhsIR.args) || rhsIR.args.length !== 2) return null;
  const baseIR = rhsIR.args[0];
  const names = _selectorNames(rhsIR.args[1]);
  if (!names || names.length === 0) return null;

  const comps = _productComponents(baseIR, bindings, new Set<string>());
  if (comps) {
    if (comps.length !== names.length) return null;
    const fields: Record<string, string> = {};
    for (let i = 0; i < names.length; i++) fields[names[i]] = comps[i].ref;
    return { kind: 'record', fields };
  }

  if (baseIR.kind === 'ref' && baseIR.ns === 'self') {
    const base = bindings.get(baseIR.name);
    if (!base) return null;
    // A lifted inline law need not carry the source binding's type.
    const domain = base.inferredType?.domain?.kind;
    if (names.length === 1 && (domain === 'scalar' ||
        (!domain && require('./density.ts').hasScalarDensityFootprint(base.ir)))) {
      return { kind: 'record', fields: { [names[0]]: baseIR.name } };
    }
    if (!isMeasureBinding(bindings.get(baseIR.name))) return null;
    return { kind: 'relabel', from: baseIR.name, names };
  }
  return null;
}

function classifyPushfwd(rhsIR: IRNode, ast: any, bindings: any): DerivationPushfwd | DerivationRecord | DerivationAlias | null {
  if (!Array.isArray(rhsIR.args) || rhsIR.args.length !== 2) return null;
  const fIR = rhsIR.args[0];
  const mIR = rhsIR.args[1];
  if (!isSelfRef(fIR) || !isSelfRef(mIR)) return null;
  const fBinding = bindings.get(fIR.name);
  const mBinding = bindings.get(mIR.name);
  if (!fBinding || !mBinding) return null;
  // f must be a function-typed binding so matPushfwd can find a body
  // to evaluate. bijection-annotated functions are themselves
  // functionof-shaped (the underlying f's body); they classify here
  // identically and density-side dispatch reads the bijection metadata
  // separately via opts.resolveBijection.
  // Callable-like binding-type check via the canonical predicate.
  // pushfwd(f, M) accepts every function-like callable producer
  // (fn / functionof / kernelof / bijection / fchain) — fchain
  // bindings as the map were missing before the consolidation;
  // routing through the predicate closes the gap.
  if (!isCallableLikeBindingType(fBinding.type)) {
    return null;
  }
  // Spec §06 case-2: the non-bijective projection pattern
  // `pushfwd(fn(get(_, [...])), M)` on a measure with explicit named
  // product structure (joint / record) is a MARGINALIZATION whose
  // marginal density is closed-form — the product over the SELECTED
  // components (the un-selected ones integrate to 1 since independent).
  // Rather than special-case it in walkPushfwd AND matPushfwd, rewrite it
  // to the projected product here: a multi-name selector → a `record`
  // derivation over the selected fields, a single-name selector → the bare
  // component (`alias`). Both sides then route through the existing
  // record/alias handlers — sampling drops the marginalized fields (same
  // sub-measure refs ⇒ same per-binding atoms, so it is the exact
  // projection of M's joint draw), density scores Σ_{k∈S} logp_{M_k}. A
  // non-projection f, or a base without explicit named product structure
  // (positional iid + integer indices, jointchain), returns null and falls
  // to the bijection-required `pushfwd` path (follow-ups in TODO §06).
  const proj = _detectStructuralProjection(fIR.name, mIR.name, bindings);
  if (proj) return proj;
  return { kind: 'pushfwd', from: mIR.name, fnRef: fIR.name };
}

// ---------------------------------------------------------------------
// jointchain / kchain first-class derivation kind (consume/rest
// consolidation — flatppl-dev TODO §06). This is the ONLY path: the
// legacy `inlineChainOps` AST-rewrite and the transitional migration
// flag have been deleted. jointchain/kchain IR always reaches
// `classifyJointchain` → `kind:'jointchain'`, materialised by
// `matJointchain` and scored via `expandMeasureIR`'s jointchain case
// on the proven consume/rest spine.

/**
 * Classify `jointchain(...)` / `kchain(...)` into a first-class
 * `kind:'jointchain'` derivation with an EXPLICIT step structure —
 * no AST rewrite, no surface-kwarg-name matching (the fragility class
 * `inlineChainOps` suffers from).
 *
 *   { kind:'jointchain',
 *     marginalize: bool,                 // kchain ⇒ true (keep last only)
 *     labels: [string]|null,             // kwarg form ⇒ record-shaped
 *     steps: [
 *       { var, role:'base',   ref, kernel:bool },   // step 0 (M, or
 *                                                   //   kernel-first)
 *       { var, role:'kernel', ref, inputs:[var…] }, // step i≥1: K_i on
 *       … ] }                                       //   cat(prior vars)
 *
 * Mirrors the spec stochastic-node equivalence
 * `a~M1; b~K2(a); c~K3([a,b])` (§06). Kernel application is recorded
 * structurally (`ref` + `inputs`), never by inlining K's body.
 *
 * Covers positional (2-arg, N-ary), kwarg, kernel-first, record-prior
 * multi-param (auto-splat), and inline-functionof kernels. Returns
 * null only for genuinely unsupported shapes (a clear "cannot
 * classify" → the binding surfaces an error rather than being
 * silently mis-handled).
 */
/**
 * Static field labels of a jointchain/kchain BASE measure when it is a
 * record/joint (the cat-arity its kernel steps splat over), or null for
 * a scalar / opaque / unknown base. Two sources, in order:
 *   1. inline record/joint `measureIR` → its `fields` names;
 *   2. a ref to a measure binding → the record domain of its
 *      `inferredType` (typeinfer runs before derivation classification,
 *      so this is populated). Field order is declaration order in both
 *      sources, matching runtime `M0.fields` key order and density-side
 *      `spreadFields` — so the recorded labels, the sample-side splat and
 *      the density-side splat all agree.
 * `desc` is a `describe()` result: `{ref}` | `{measureIR}` | `{kernelIR}`.
 */
function _baseRecordFields(desc: any, bindings: any): string[] | null {
  if (desc.measureIR && desc.measureIR.kind === 'call'
      && (desc.measureIR.op === 'joint' || desc.measureIR.op === 'record')
      && Array.isArray(desc.measureIR.fields)) {
    return desc.measureIR.fields.map((f: any) => f.name);
  }
  if (desc.ref != null && bindings && bindings.has(desc.ref)) {
    const b = bindings.get(desc.ref);
    const t = b.inferredType;
    if (t && t.kind === 'measure' && t.domain && t.domain.kind === 'record'
        && t.domain.fields) {
      return Object.keys(t.domain.fields);
    }
    // Fallback for a lifted inline base: the hoisted anon binding is
    // created after typeinfer (no inferredType), but its raw IR is the
    // record/joint call — read the field labels directly. (A wrapped or
    // aliased base without a record inferredType falls through to null →
    // runtime M0.fields, as today.)
    if (b.ir && b.ir.kind === 'call'
        && (b.ir.op === 'joint' || b.ir.op === 'record')
        && Array.isArray(b.ir.fields)) {
      return b.ir.fields.map((f: any) => f.name);
    }
  }
  return null;
}

// `markovchain(kernel, init, n)` (spec §06 dependent composition). Three
// distinguished positional inputs (spec §04). The step kernel's structure and
// both execution paths live in markovchain.ts; this only resolves `n` and
// records the descriptor. A shape markovchain.ts declines classifies to null,
// so the binding surfaces as "no derivation" rather than mis-lowering — the
// analyzer reports the reason (`markovchainRefusals`).
function classifyMarkovchain(
  rhsIR: any, ast: any, bindings?: any, fixedValues?: any,
): any {
  if (!rhsIR || rhsIR.kind !== 'call' || rhsIR.op !== 'markovchain') return null;
  const args = Array.isArray(rhsIR.args) ? rhsIR.args : [];
  if (args.length < 3) return null;
  const extras = { args: args.slice(3), kwargs: rhsIR.kwargs || {} };
  const step = require('./markovchain.ts').describeStepKernel(args[0], bindings, 'markovchain', extras);
  if (!step || step.reason) return null;
  const n = resolveConstant(args[2], bindings, new Set(), fixedValues);
  if (n == null || !Number.isInteger(n) || n <= 0) return null;
  return { kind: 'markovchain', step, initIR: args[1], n };
}

// `kscan(kernel, init, xs)` (spec §06 dependent composition) — markovchain
// with one exogenous column threaded through the steps. Same descriptor plus
// the sequences `xs`, and the length is the common sequence length (§04: length-one
// inputs repeat) rather than a literal `n`.
function classifyKscan(
  rhsIR: any, ast: any, bindings?: any, fixedValues?: any,
): any {
  if (!rhsIR || rhsIR.kind !== 'call' || rhsIR.op !== 'kscan') return null;
  const args = Array.isArray(rhsIR.args) ? rhsIR.args : [];
  if (args.length < 2) return null;
  const mc = require('./markovchain.ts');
  const extras = { args: args.slice(2), kwargs: rhsIR.kwargs || {} };
  const step = mc.describeStepKernel(args[0], bindings, 'kscan', extras);
  if (!step || step.reason) return null;
  // §04: the sequences are traversed together; length-one inputs repeat.
  const xs = step.xSequences.map((sequence: any) => ({ ...sequence,
    length: mc.resolveXsLength(sequence.ir, bindings, fixedValues) }));
  if (xs.some((sequence: any) => sequence.length == null)) return null;
  const longer = Array.from(new Set(xs.map((sequence: any) => sequence.length).filter((m: number) => m !== 1)));
  if (longer.length > 1) return null;
  const n = longer.length ? longer[0] as number : 1;
  return { kind: 'kscan', step, initIR: args[1], xs, n };
}

function classifyJointchain(rhsIR: any, ast: any, bindings?: any, opts?: any): DerivationJointchain | null {
  if (!rhsIR || rhsIR.kind !== 'call'
      || (rhsIR.op !== 'jointchain' && rhsIR.op !== 'kchain')) return null;
  const marginalize = (rhsIR.op === 'kchain');

  // IR-driven (not AST/ref-only). Each component is uniformly one of:
  //   - a self-ref to a measure or kernel binding, or
  //   - an INLINE callable IR — `functionof` (a kernel; `fn`/`kernelof`
  //     lower to functionof) which the lift leaves in place because it
  //     contains a hole (liftMeasure:989), or an inline measure call
  //     (op ∈ MEASURE_PRODUCING). Reading the IR resolves the
  //     `liftMeasure` hole asymmetry that left the kernel inline while
  //     the measure was hoisted to a ref (the `kchain(Exponential(1),
  //     fn(Normal(0,_)))` case).
  // Kwarg form lowers to `fields:[{name,value}]` (FIELD_FORMS);
  // positional to `args:[…]`.
  let comps, labels;
  if (Array.isArray(rhsIR.fields) && rhsIR.fields.length >= 2) {
    labels = rhsIR.fields.map((f: any) => f.name);
    comps = rhsIR.fields.map((f: any) => f.value);
  } else if (Array.isArray(rhsIR.args) && rhsIR.args.length >= 2) {
    labels = null;
    comps = rhsIR.args;
  } else {
    return null;
  }

  // Classify one component IR into a node descriptor:
  //   { ref, isKernel }            self-ref to a binding
  //   { kernelIR }                 inline functionof
  //   { measureIR }                inline measure call
  // or null if it's none of these.
  const describe = (ir: any) => {
    if (!ir) return null;
    if (ir.kind === 'ref' && ir.ns === 'self' && bindings.has(ir.name)) {
      const b = bindings.get(ir.name);
      // Kernel detection by producer tag (functionof/kernelof/fn) OR
      // by inferredType (a kernel-first jointchain/kchain binding
      // whose inferred type is kernelType). Engine-concepts §19 +
      // §19: the layer is read from the type system; the producer
      // tag's traditional set isn't authoritative for ordinary-call
      // bindings that produce a kernel-typed value.
      const isKernel = !!b && (
        b.type === 'functionof' || b.type === 'kernelof' || b.type === 'fn'
        || (b.inferredType && b.inferredType.kind === 'kernel'));
      const isMeasure = !isKernel && (
        (b && b.ir && b.ir.kind === 'call' && MEASURE_PRODUCING.has(b.ir.op))
        || isMeasureExpr(b && b.node && b.node.value, bindings));
      if (!isKernel && !isMeasure) return null;
      return { ref: ir.name, isKernel };
    }
    if (ir.kind === 'call' && ir.op === 'functionof') return { kernelIR: ir };
    if (ir.kind === 'call' && MEASURE_PRODUCING.has(ir.op)) {
      return { measureIR: ir };
    }
    return null;
  };

  const steps: any[] = [];
  for (let i = 0; i < comps.length; i++) {
    const d = describe(comps[i]);
    if (!d) return null;                            // shape not covered
    const v = labels ? labels[i] : ('s' + i);
    const isKernelComp = !!(d.kernelIR || d.isKernel);
    if (i === 0) {
      // A selector-driven select base was FENCED OFF here for one PR, because
      // the chain body lost the base's weights and the chain answered totalmass
      // 1 against the exact 2.75. The loss was the bridge peeling each branch's
      // constant weight into `synthWeights`, which an external selector then
      // ignored; with that fixed the chain reports the exact mass and the fence
      // is gone. `test/select-derivation.test.ts` now guards the other sign —
      // that the shape classifies and answers — so the fence cannot come back
      // unnoticed.
      // Base: a measure, or (kernel-first) a kernel.
      const step: any = { var: v, role: 'base', kernel: isKernelComp };
      if (d.ref != null) step.ref = d.ref;
      else if (d.kernelIR) step.kernelIR = d.kernelIR;
      else step.measureIR = d.measureIR;
      // Record the static field decomposition of a record/joint base —
      // the cat-arity the kernel steps splat over (PRIOR(j) columns).
      // Recorded HERE so the CLM lowering enumerates one boundary input
      // per field and feedInputs builds the splat from these SAME labels
      // at runtime (from M0.fields), instead of the sample side
      // (matJointchain.bindLeaf, runtime priorVars.length) and density
      // side (expandMeasure's rewireHole, expand-time spreadFields) each
      // deriving cat-arity independently and drifting
      // (the CLM unification's critique A). Additive — null /
      // absent ⇒ scalar or opaque base (single column), today's behaviour.
      if (!isKernelComp) {
        const bf = _baseRecordFields(d, bindings);
        if (bf) step.baseFields = bf;
      }
      steps.push(step);
    } else {
      if (!isKernelComp) return null;               // K_i must be a kernel
      const step: any = { var: v, role: 'kernel', inputs: steps.map((s) => s.var) };
      if (d.ref != null) step.ref = d.ref;
      else step.kernelIR = d.kernelIR;
      steps.push(step);
    }
  }
  return { kind: 'jointchain', marginalize, labels, steps };
}

// Lebesgue(support = interval(a, b)) — the canonical continuous
// reference measure restricted to a finite interval. Spec §06: total
// mass equals the support's Lebesgue measure (= b − a for a 1-D
// interval). Sampling shape coincides with `Uniform(support =
// interval(a, b))` (same atom positions), so the derivation reuses
// the standard 'sample' kind with a synthetic Uniform distIR — but
// carries the correct `logTotalmass = log(b − a)` so a downstream
// `totalmass(M)` reads the spec-canonical value, not 1. `normalize`
// consumers cancel it out; `weighted(<function>, Lebesgue(...))`
// composes it with the per-atom function weights.
//
// Only fixed finite bounds admit this sampling representation. Dynamic and
// improper intervals keep their original reference IR so density evaluation
// never substitutes a normalized Uniform or freezes a parameter's bounds.
//
// N-D box supports (`cartprod(interval, …)` positional, `cartpow(interval,
// n)`) classify as `kind:'lebesguebox'` instead — see classifyLebesgue below.
function classifyLebesgueInterval(rhsIR: IRNode, ast: any, bindings: any, fixedValues?: any): any {
  void ast;
  // Both argument spellings preserve the reference IR in boundary expansion;
  // the exact weighted-density normalizer must still see Lebesgue itself.
  const support = _lebesgueSupportIR(rhsIR, bindings);
  const bounds = require('./transforms.ts').regionBounds(support,
    (x: any) => resolveConstant(x, bindings, new Set(), fixedValues));
  if (!bounds) return null;
  const [aVal, bVal] = bounds;
  if (typeof aVal !== 'number' || typeof bVal !== 'number'
      || !Number.isFinite(aVal) || !Number.isFinite(bVal) || !(bVal > aVal)) return null;
  // Synthetic Uniform sample distIR — same atom positions as
  // Lebesgue, the (b − a) factor lives in the derivation's
  // logTotalmass.
  const distIR = {
    kind: 'call', op: 'Uniform',
    kwargs: { support },
    loc: rhsIR.loc,
  };
  return { kind: 'sample', distIR, discrete: false, logTotalmass: Math.log(bVal - aVal) };
}

// The support set IR of a `Lebesgue(...)` / `Counting(...)` call. Falls back to
// a lone positional argument, per §04's calling convention.
//
// No self-ref resolution here, deliberately. `Lebesgue(support = square)` with
// `square = cartprod(...)` bound elsewhere — the spelling the Dalitz example
// uses — arrives with the set already INLINED into the Lebesgue call, so a
// ref-following loop was dead on every producer: made to throw, it fired zero
// times across the whole 5507-test suite while all the box tests (the named-set
// spelling included) stayed green. If a producer ever does hand this reader a
// bare set ref, the box classifier declines and the binding surfaces as
// underivable rather than being silently mis-typed — a visible failure, not a
// wrong number.
function _lebesgueSupportIR(rhsIR: any, bindings: any): any {
  let support = rhsIR.kwargs && rhsIR.kwargs.support;
  if (!support && Array.isArray(rhsIR.args) && rhsIR.args.length === 1) {
    support = rhsIR.args[0];
  }
  const seen = new Set();
  while (support?.kind === 'ref' && support.ns === 'self' && bindings?.has(support.name)) {
    if (seen.has(support.name)) return null;
    seen.add(support.name);
    support = bindings.get(support.name)?.ir;
  }
  return support;
}

// Lebesgue over an N-D BOX support — spec §06 "Fundamental measures":
// "`S` may be any FlatPPL set: one-dimensional …, a Cartesian power (e.g.
// `cartpow(reals, n)`), a record-structured product … and so on", and "For
// full-dimensional subsets of Euclidean or product spaces this is the ordinary
// Lebesgue measure on the ambient space".
//
// Recognised spellings, both carrying an ARRAY variate per §03 ("The resulting
// set is a set of arrays, not a set of tuples"):
//   - positional `cartprod(interval(a₁,b₁), …, interval(a_k,b_k))`
//   - `cartpow(interval(a,b), k)` — the homogeneous case, same axes repeated
//
// The measure is the product of its per-axis Lebesgue measures, so:
//   - sampling is independent uniform per axis (matLebesgueBox), and
//   - logTotalmass = Σᵢ log(bᵢ − aᵢ), the log of the box volume.
//
// REFUSALS, all "refuse-don't-mislower":
//   - any non-interval factor, or a non-literal bound → decline (no derivation)
//   - an unbounded axis → decline: the box mass is infinite and §06 leaves
//     normalize/totalmass undefined there, so inventing a side length would be
//     a silently wrong number
//   - the keyword form `cartprod(a = S1, …)` → decline: §03 gives it a RECORD
//     variate with no positional axis order, which the axis-to-weight-parameter
//     binding below depends on. Tracked as a follow-up in TODO-flatppl-js.md.
//
// A ONE-axis box is a box, not the scalar case. §03 makes a cartprod member the
// `cat` of one element per component and §07 `cat(x)` is `vector(x)` for a
// scalar, so `cartprod(interval(a,b))` — and `cartpow(interval(a,b), 1)`, which
// §03 already gave a length-1 array — carry a length-1 VECTOR variate. Both
// classify here. The scalar classifier above still owns the bare
// `interval(a,b)` support, which is the only spelling with a scalar variate.
function classifyLebesgueBox(rhsIR: IRNode, ast: any, bindings: any, fixedValues?: any): any {
  void ast;
  const support = _lebesgueSupportIR(rhsIR, bindings);
  if (!support || support.kind !== 'call') return null;
  let factors: any[];
  if (support.op === 'cartprod') {
    if (Array.isArray(support.fields) && support.fields.length > 0) return null;
    if (!Array.isArray(support.args)) return null;
    factors = support.args;
  } else if (support.op === 'cartpow') {
    if (!Array.isArray(support.args) || support.args.length !== 2) return null;
    const n = resolveConstant(support.args[1], bindings, new Set(), fixedValues);
    if (!Number.isInteger(n) || n < 1 || n > LEBESGUE_BOX_DIM_CAP) return null;
    factors = new Array(n).fill(support.args[0]);
  } else {
    return null;
  }
  if (factors.length < 1 || factors.length > LEBESGUE_BOX_DIM_CAP) return null;
  const axes: { lo: number; hi: number }[] = [];
  for (const f of factors) {
    if (!f || f.kind !== 'call' || f.op !== 'interval'
        || !Array.isArray(f.args) || f.args.length !== 2) return null;
    const lo = resolveConstant(f.args[0], bindings, new Set(), fixedValues);
    const hi = resolveConstant(f.args[1], bindings, new Set(), fixedValues);
    if (typeof lo !== 'number' || typeof hi !== 'number') return null;
    if (!Number.isFinite(lo) || !Number.isFinite(hi) || !(hi > lo)) return null;
    axes.push({ lo, hi });
  }
  let logTotalmass = 0;
  for (const a of axes) logTotalmass += Math.log(a.hi - a.lo);
  return { kind: 'lebesguebox', axes, logTotalmass, discrete: false };
}

// Axis cap for a box support. Sampling itself is dimension-agnostic, but the
// density walk consumes one scalar per axis and the viewer plots at most a
// plane, so a runaway `cartpow(interval, 10000)` is refused rather than
// silently building a 10000-wide variate. Mirrors mat-density.ts's
// TRUNCATE_DIM_CAP in spirit; kept separate because it caps a different
// consumer (sampling/density, not quadrature).
const LEBESGUE_BOX_DIM_CAP = 8;

// Lebesgue on a set of n-vectors that is not a bounded box: a §03 vector set
// (`stdsimplex(n)`, `ordered(n)`, `zerosum(n)`) or `cartpow(S, n)` over an
// unbounded scalar `S` (`reals`, `posreals`, `nonnegreals`, a half-bounded
// interval). §06 makes it the coordinate measure of the set's free
// coordinates, so its density with respect to itself is 1 on the set. Most of
// these sets have infinite mass, so the derivation scores densities and
// refuses to draw.
function classifyLebesgueVectorSet(rhsIR: IRNode, ast: any, bindings: any, fixedValues?: any): any {
  void ast;
  const support = _lebesgueSupportIR(rhsIR, bindings);
  if (!support || support.kind !== 'call' || !Array.isArray(support.args)) return null;
  if (support.op === 'cartpow' && support.args.length === 2) {
    const elem = parseSetIR(support.args[0], bindings, fixedValues);
    if (!elem || !_isUnboundedReal(elem)) return null;
    const n = resolveConstant(support.args[1], bindings, new Set(), fixedValues);
    if (!Number.isInteger(n) || n < 1) return null;
    return { kind: 'lebesguevecset', set: 'cartpow', n, elem, logTotalmass: null, discrete: false };
  }
  if (!VECTOR_SETS.has(support.op) || support.args.length !== 1) return null;
  const n = resolveConstant(support.args[0], bindings, new Set(), fixedValues);
  if (!Number.isInteger(n) || n < 1) return null;
  return { kind: 'lebesguevecset', set: support.op, n, logTotalmass: null, discrete: false };
}

// A scalar set descriptor with at least one infinite end. A bounded interval is
// a box axis instead (classifyLebesgueBox).
function _isUnboundedReal(d: any): boolean {
  if (d.kind === 'reals' || d.kind === 'posreals' || d.kind === 'nonnegreals') return true;
  return d.kind === 'interval' && (!Number.isFinite(+d.lo) || !Number.isFinite(+d.hi));
}

const VECTOR_SETS = new Set(['stdsimplex', 'ordered', 'zerosum']);

// `Lebesgue(support = S)`: the 1-D interval reading first (unchanged scalar
// path), then the N-D box, then the §03 vector sets.
function classifyLebesgue(rhsIR: IRNode, ast: any, bindings: any, fixedValues?: any): any {
  return classifyLebesgueInterval(rhsIR, ast, bindings, fixedValues)
      || classifyLebesgueBox(rhsIR, ast, bindings, fixedValues)
      || classifyLebesgueVectorSet(rhsIR, ast, bindings, fixedValues)
      || { kind: 'lebesgue', measureIR: rhsIR };
}

const MEASURE_OP_CLASSIFIERS = {
  weighted:     classifyWeighted,
  logweighted:  classifyLogWeighted,
  normalize:    classifyNormalize,
  tilt:         (ir: any) => ({ kind: 'tilt', measureIR: ir }),
  superpose:    classifySuperpose,
  ifelse:       classifyIfelse,
  get:          classifyStochasticIndex,
  record:       classifyRecordOrJoint,
  joint:        classifyRecordOrJoint,
  iid:          classifyIid,
  broadcast:    classifyBroadcast,
  logdensityof: classifyLogdensityof,
  totalmass:    classifyTotalmass,
  truncate:     classifyTruncate,
  pushfwd:      classifyPushfwd,
  relabel:      classifyRelabel,
  jointchain:   classifyJointchain,
  kchain:       classifyJointchain,
  markovchain:  classifyMarkovchain,
  kscan:        classifyKscan,
  Lebesgue:     classifyLebesgue,
};

/**
 * Whether a derivation's outgoing references are satisfiable —
 * i.e. every 'self' ref it contains points at a binding that itself
 * has a derivation. Aliases / weighted / normalize just check the
 * target.
 */
// True when a binding's value is a measure (not a plottable value).
// One owner, two consumers: the fixed-value resolver (so measure-context
// recursion never treats a measure as a value ref) and cascade-prune (a
// measure binding is resolvable downstream only via a derivation, never
// as a fixed value). Two ways to know: typeinfer's inferredType, or a
// lift-introduced synthetic anon whose IR head is measure-producing (the
// `MEASURE_PRODUCING` set the surface analyzer uses, reused rather than
// maintaining a parallel list).
function isMeasureBinding(b: any): boolean {
  if (!b) return false;
  const t = b.inferredType;
  if (t && (t.kind === 'measure' || t.kind === 'function' || t.kind === 'kernel')) return true;
  if (b.synthetic && b.ir && b.ir.kind === 'call' && b.ir.op
      && (MEASURE_PRODUCING.has(b.ir.op) || b.ir.moduleDistribution)) return true;
  return false;
}

// §04 / §07 higher-order operations whose first argument is a callable.
const CALLABLE_HEAD_OPS = new Set(['broadcast', 'aggregate', 'scan', 'reduce', 'filter']);

function derivationRefsValid(d: DerivationBase, derivations: any, bindings: Map<string, BindingInfo>, fixedValues: any, name?: string, unresolved?: Map<string, string>) {
  // A name is "resolvable downstream" if there's a derivation for it
  // (the materialiser knows how to compute samples) OR it is a
  // fixed-phase VALUE the worker resolves through its session env.
  // The viewer's collectRefArrays already drops fixed-phase refs from
  // refArrays, so a binding whose only deps are fixed values can
  // still sample correctly via session env. Without this, a Normal(
  // mu=get_field(ref(rp), "theta1"), …) classified as 'sample' would
  // cascade-prune the moment the orchestrator dropped rp's
  // derivation (it's a record, not numeric — pre-eval drops those).
  //
  // Demand-driven (§17.1), but FAITHFUL to the old prune. Three cases:
  //   1. Has a derivation → resolvable (the materialiser computes it).
  //      First, and cheapest — no value resolution. This is the headline
  //      laziness win: a never-displayed `B = expensive(A)` where A/B
  //      carry derivations returns here WITHOUT resolving A.
  //   2. A measure binding with no derivation → NOT resolvable (measures
  //      are resolvable only via a derivation, so dropping one must
  //      cascade to dependents).
  //   3. A NON-measure fixed-phase / lift-anon binding with no derivation
  //      → confirm it actually HAS a value (`fixedValues.has`, which
  //      resolves on demand). This restores the old behavior exactly: a
  //      dependent of an UNEVALUABLE fixed binding (an engine-gap dead
  //      end) still cascade-prunes rather than surviving to fail at
  //      materialise. The forcing is bounded — underived fixed bindings
  //      are the same small set the dead-end diagnostic resolves anyway —
  //      so it costs no laziness beyond what's already paid, while a
  //      derivation-having (case 1) binding is never resolved here.
  function resolvable(name: any) {
    if (Object.prototype.hasOwnProperty.call(derivations, name)) return true;
    const b = bindings.get(name);
    if (!b || isMeasureBinding(b)) return false;
    if (b.phase != null && b.phase !== 'fixed') return false;
    return !!(fixedValues && fixedValues.has(name));
  }

  // Refs in CALLABLE-HEAD positions (args[0] of broadcast / aggregate
  // / pushfwd / etc.) are resolved at evaluation time via the env's
  // `__resolveFnBody` hook, NOT through derivations / fixedValues —
  // so they're "resolvable" via a different mechanism. Collect these
  // separately so the IR-refs walk below can skip them.
  //
  // Without this, an `evaluate`-classified `broadcast(<user-fn-ref>,
  // …)` (e.g. `Y = polyeval.([C], X)`) would be pruned the moment
  // the refs-valid sweep walked `<user-fn-ref>` and found polyeval
  // missing from both derivations and fixedValues. The materialiser's
  // broadcast handler resolves it correctly at evaluation time; the
  // cascade-prune sweep just needs to know.
  //
  // Narrow to: refs of a callable BINDING (fn / functionof /
  // kernelof / bijection) USED in a callable-head IR position. We
  // can't use type alone (a kernelof binding is also legitimately
  // used as a measure source in `logdensityof(k, x)` — see the
  // orchestrator test for that case, which must still cascade-prune
  // when k isn't materialisable as a measure).
  function _collectCallableHeadRefs(ir: any, seen?: Set<string>, visited = new Set<object>()): Set<string> {
    if (!seen) seen = new Set();
    if (!ir || typeof ir !== 'object') return seen;
    // Lifted IR is a DAG. Each node contributes the same names on every
    // visit, so scan it once per query without caching across binding edits.
    if (visited.has(ir)) return seen;
    visited.add(ir);
    if (ir.kind === 'call' && ir.op && CALLABLE_HEAD_OPS.has(ir.op)
        && Array.isArray(ir.args) && ir.args.length > 0) {
      const head = ir.args[0];
      if (head && head.kind === 'ref' && head.ns === 'self') {
        const b = bindings.get(head.name);
        // Callable-like binding-type check via the canonical
        // predicate — recognises every function/kernel-like
        // callable producer (fn / functionof / kernelof / bijection
        // / fchain) as a legitimate head ref. Adding fchain here
        // surfaces `broadcast(myFchain, xs)` and similar correctly.
        // The builtin density head also dispatches as a callable; its
        // measure operand is checked separately as a real dependency.
        if ((b && isCallableLikeBindingType(b.type)) || (!b && head.name === 'logdensityof')) {
          seen.add(head.name);
        }
        // Aggregate's first arg is the REDUCER (sum / mean / prod /
        // …) — a builtin reducer reference rather than a user binding.
        // Builtins aren't in `bindings`, so the `b` check above
        // wouldn't have added them; but the cascade-prune sweep would
        // still see the ref via `collectSelfRefs` and try to resolve
        // it. Skip unconditionally for aggregate heads — the reducer
        // is resolved by the aggregate evaluator at run time, not by
        // a binding lookup.
        if (ir.op === 'aggregate') seen.add(head.name);
      }
    }
    // Recurse — broadcasts can nest inside other expression trees.
    if (ir.args)    for (const a of ir.args)            _collectCallableHeadRefs(a, seen, visited);
    if (ir.kwargs)  for (const k in ir.kwargs)          _collectCallableHeadRefs(ir.kwargs[k], seen, visited);
    if (Array.isArray(ir.fields)) for (const f of ir.fields) _collectCallableHeadRefs(f && f.value, seen, visited);
    if (Array.isArray(ir.assigns)) for (const a of ir.assigns) _collectCallableHeadRefs(a && a.value, seen, visited);
    if (ir.body)                                        _collectCallableHeadRefs(ir.body, seen, visited);
    return seen;
  }

  // The self-refs an IR depends on. A callable binding in a callable-head
  // position (`broadcast(g, z)`) is dispatched by name at evaluation, not
  // computed, so it is no dependency. Every arm below uses this one rule.
  function dependencyRefs(ir: any): string[] {
    const heads = _collectCallableHeadRefs(ir);
    return Array.from(collectSelfRefs(ir) as Set<string>).filter((r: string) => !heads.has(r));
  }

  // ── Smell C: the canonical lowering as the plottability authority ──────
  // For the measure kinds whose ref-validity used to be a hand-rolled body
  // walk with a drift-prone skip-list (the bayesupdate parametric/
  // stochastic skip — each new measure shape needed a new skip), ask the
  // materialiser's own lowering instead:
  //   lowerMeasure THROWS (the Phase-6 ⊆ check) → not self-contained →
  //     prune;
  //   a clm node → leaf-check its DECLARED INPUTS — boundary inputs are
  //     fed from `from` (which must itself be resolvable), shared refs
  //     need a derivation/value, fixed refs need a value. The structural
  //     classification subsumes the phase heuristic: derived value
  //     bindings are inlined down to the boundary set by the lowering,
  //     and stochastic internals surface as derivation-backed shared
  //     refs;
  //   null (a shape the lowering can't express) → fall through to the
  //     legacy per-kind walk below, so such bindings keep their LOUD
  //     materialise-time error instead of going silently un-plottable.
  // Probed 2026-06-12 across the fixture corpus: zero over-prunes; keep
  // verdicts identical to the legacy walk (the 3 keeps that fail at
  // materialise are pre-existing engine gaps both verdicts keep).
  function _clmRefsValid(): boolean | null {
    let input: any;
    let opts: any;
    if (d.kind === 'bayesupdate' || d.kind === 'likelihood_density') {
      // The prior (bayesupdate) and a NAMED kernel body must themselves be
      // derivable — the lowering refines the body analysis but does not
      // replace the named-target gates (a callable-layer binding in a
      // measure position must keep pruning: expandMeasure would happily
      // peel through a kernelof, hiding the layer violation).
      if (d.kind === 'bayesupdate' && !resolvable((d as any).from)) return false;
      if ((d as any).bodyName && !_bodyNameResolvable((d as any).bodyName, bindings, resolvable)) return false;
      input = (d as any).bodyIR || (d as any).bodyName;
      opts = { derivation: d };
    } else if (d.kind === 'logdensityof') {
      // Named-target gate. A measure binding without a derivation of its own,
      // such as an iid over a relabel or a §04 multi-name relabel, still
      // scores: matLogdensityof lowers it structurally and walks it, so the
      // lowering below decides.
      // A callable (functionof, kernelof) in the measure position keeps pruning:
      // only a measure binding takes this path. A binding lift hoisted carries
      // no inferred type, so its IR decides.
      const mName = (d as any).measureName;
      const mb: any = bindings.get(mName);
      const measureTyped = mb && (mb.inferredType
        ? mb.inferredType.kind === 'measure'
        : isMeasureBinding(mb) && !(mb.ir && mb.ir.kind === 'call' && mb.ir.op === 'functionof'));
      if (!resolvable(mName) && !measureTyped) return false;
      input = mName;                                  // mirrors matLogdensityof
    } else if (d.kind === 'jointchain') {
      if (name == null) return null;                  // caller didn't pass a name
      input = name;
      opts = { derivation: d };
    } else {
      return null;                                    // not a lowering-routed kind
    }
    if (input == null) return null;
    // Lazy require — derivations → clm → orchestrator → derivations would
    // otherwise be a top-level CJS cycle.
    const clmMod = require('./clm.ts');
    let node: any;
    try { node = clmMod.lowerMeasure(input, { derivations, bindings, fixedValues }, opts); }
    catch (e: any) {
      // Only the ⊆ violation is the authoritative not-self-contained
      // verdict; any OTHER lowering throw is a shape the pass mishandles —
      // fall back to the legacy walk so the binding keeps its loud
      // materialise-time error instead of going silently un-plottable.
      if (e && e.code === 'CLM_SUBSET_VIOLATION') return false;
      return null;
    }
    if (!node) return null;             // not lowerable → legacy walk decides
    for (const inp of node.inputs || []) {
      const src = inp.source || {};
      if (src.kind === 'shared' && !resolvable(src.ref)) {
        if (unresolved && name != null) unresolved.set(name, src.ref);
        return false;
      }
      if (src.kind === 'boundary' && src.from != null && !resolvable(src.from)) return false;
      if (src.kind === 'fixed' && !(fixedValues && fixedValues.has(src.ref))) return false;
    }
    // The observed / point expressions resolve at materialise time via
    // resolveIRToValue — their own refs still need values/derivations.
    for (const ir of [(d as any).obsIR, (d as any).pointIR]) {
      if (!ir) continue;
      for (const r of dependencyRefs(ir)) {
        if (!resolvable(r)) return false;
      }
    }
    return true;
  }
  const viaClm = _clmRefsValid();
  if (viaClm != null) return viaClm;

  if (d.kind === 'tilt') {
    return (d as any).measureIR.args.every((ir: any) =>
      ir.kind === 'ref' && resolvable(ir.name));
  }
  if (d.kind === 'alias' || d.kind === 'normalize') {
    return resolvable(d.from);
  }
  if (d.kind === 'weighted') {
    if (!resolvable(d.from)) return false;
    // Per-atom path also depends on every binding referenced by its
    // weight expression — those need derivations of their own so the
    // visualPanel can build refArrays for evaluateN. An aggregate's reducer
    // (`sum`) and a broadcast head are callable heads, which `dependencyRefs`
    // leaves out: a reified weight body that contracts an index carries one.
    if (d.weightIR) {
      for (const r of dependencyRefs(d.weightIR)) {
        if (!resolvable(r)) return false;
      }
    }
    return true;
  }
  // Superpose: every component must be resolvable.
  if (d.kind === 'superpose') {
    for (const n of d.fromNames) {
      if (!resolvable(n)) return false;
    }
    return true;
  }
  // Select (ifelse / mixture): every NAMED branch must be resolvable;
  // inline-IR branches ({ ir }) are self-contained.
  if (d.kind === 'select') {
    if (!Array.isArray(d.branches) || d.branches.length === 0) return false;
    for (const b of d.branches) {
      if (b && b.ref != null && !resolvable(b.ref)) return false;
    }
    return true;
  }
  // Record: every field's source binding must be resolvable.
  if (d.kind === 'record') {
    for (const k in d.fields) {
      if (!resolvable(d.fields[k])) return false;
    }
    return true;
  }
  // Tuple: every positional element binding must be resolvable.
  if (d.kind === 'tuple') {
    for (const n of d.elems) {
      if (!resolvable(n)) return false;
    }
    return true;
  }
  // iid: the inner measure must be resolvable.
  if (d.kind === 'iid') {
    return resolvable(d.from);
  }
  // markovchain / kscan: no inner measure binding — the step kernel is inlined
  // as a distribution call. What must resolve is every self-ref its `init`
  // expression, its `xs` (kscan) and its step parameters reach.
  if (d.kind === 'markovchain' || d.kind === 'kscan') {
    const dd: any = d;
    const irs = [dd.initIR].concat((dd.xs || []).map((sequence: any) => sequence.ir))
      .concat(Object.keys(dd.step.distKwargs)
        .map((pn: string) => dd.step.distKwargs[pn]));
    for (const ir of irs) {
      for (const r of dependencyRefs(ir)) {
        // The step's own params are bound per step, never fed.
        if (r === dd.step.inputParam || dd.step.xParams.includes(r)) continue;
        // A boundary input of the kernel that scores the trajectory (`elementof`) is fed from the
        // scored point, as for the other measure bodies above: it is no reason to drop the
        // derivation, which would leave the density walker with a bare `kscan`.
        if (bindings.get(r)?.phase === 'parametric') continue;
        if (!resolvable(r)) return false;
      }
    }
    return true;
  }
  // kernelbroadcast: every self-ref in the parameter inputs must be
  // resolvable (the distribution kernel itself is a builtin).
  if (d.kind === 'kernelbroadcast') {
    const irs = (d.argIRs || []).concat(
      d.kwargIRs ? Object.keys(d.kwargIRs).map((k) => d.kwargIRs[k]) : []);
    for (const ir of irs) {
      for (const r of dependencyRefs(ir)) {
        if (!resolvable(r)) return false;
      }
    }
    return true;
  }
  // Cascade-prune verdict for ONE resolved likelihood term — the `bodyName` /
  // `bodyIR` rule the standalone likelihood density uses, shared by the
  // per-term arms of the joint and posterior scores.
  function _likelihoodBodyRefsValid(sub: any): boolean {
    if (sub.bodyName) return _bodyNameResolvable(sub.bodyName, bindings, resolvable);
    if (!sub.bodyIR) return false;
    for (const r of dependencyRefs(sub.bodyIR)) {
      const rb = bindings.get(r);
      // A body's parametric / stochastic internals are fed from the scored
      // point by the materialiser, not through a derivation.
      if (rb && (rb.phase === 'parametric' || rb.phase === 'stochastic')) continue;
      // Builtin distribution / op heads resolve by name at dispatch, as clm
      // `_enumerateInputs` treats them.
      if (ALL_KNOWN.has(r)) continue;
      if (!resolvable(r)) return false;
    }
    return true;
  }
  // broadcast(logdensityof, M, pts): the measure must be resolvable
  // (the points expression is a fixed-phase value resolved at
  // materialise time).
  if (d.kind === 'broadcast_logdensity') {
    return resolvable(d.measureName);
  }
  // pushfwd: the base measure must be resolvable. f is a function
  // binding referenced by name; we trust the binding map.
  if (d.kind === 'pushfwd' || d.kind === 'relabel') {
    return resolvable(d.from);
  }
  // NOTE: bayesupdate / likelihood_density / logdensityof / jointchain
  // normally take the `_clmRefsValid` route above (Smell C); the branches
  // below survive ONLY as the lowerMeasure-returns-null fallback, keeping
  // un-lowerable shapes on their loud materialise-time error.
  if (d.kind === 'bayesupdate') {
    if (!resolvable(d.from)) return false;
    // A joint_likelihood L carries per-term bodies in `subs`; each obeys the
    // single-term rule below.
    if (Array.isArray((d as any).subs)) {
      for (const sub of (d as any).subs) {
        if (!_likelihoodBodyRefsValid(sub)) return false;
      }
      return true;
    }
    if (d.bodyName) {
      if (!resolvable(d.bodyName)) return false;
      return true;
    }
    if (d.bodyIR) {
      for (const r of dependencyRefs(d.bodyIR)) {
        // The kernel body's PARAMETRIC / STOCHASTIC internals — the variate
        // draw (`obs`), the reified boundary inputs (`theta1`/`theta2`), and
        // the value bindings derived from them (`a = 5*theta2`) — are resolved
        // by the bayesupdate materialiser (fed from the prior's atoms, then
        // inlined to the boundaries), NOT via a derivation / fixedValue. Only a
        // FIXED external dependency (e.g. a constant `sigma`) must resolve here.
        // Without this skip, a prior + likelihood defined fully separately
        // (boundaries = `elementof`, so the body's internals are parametric)
        // gets its whole posterior cascade-pruned → "Not plottable", even
        // though it materialises correctly.
        const rb = bindings.get(r);
        // Body-internal lift anons (a generative-composite measure
        // `zs = post.(transport.(…))`, an inner draw) are now carried with REAL
        // phases by `_propagateLiftedPhases` (Smell D) — parametric/stochastic
        // exactly like the hand-written internals above — so the former
        // `|| rb.phase == null` lift-anon skip is gone. A genuinely missing dep
        // has NO binding → rb is null → still pruned below; a real fixed external
        // dep keeps phase 'fixed' → still validated.
        if (rb && (rb.phase === 'parametric' || rb.phase === 'stochastic')) continue;
        if (!resolvable(r)) return false;
      }
      return true;
    }
    return false;
  }
  // Static array literals carry no refs by construction.
  if (d.kind === 'array') return true;
  if (d.kind === 'logdensityof') {
    return resolvable(d.measureName);
  }
  // Standalone likelihood density: same body-ref rules as bayesupdate
  // (the kernel body's parametric/stochastic internals are fed by the
  // materialiser — here from the given point θ — not via derivations),
  // plus the point expression's own refs must be resolvable.
  if (d.kind === 'likelihood_density') {
    for (const r of dependencyRefs(d.pointIR)) {
      if (!resolvable(r)) return false;
    }
    if (d.bodyName) return _bodyNameResolvable(d.bodyName, bindings, resolvable);
    if (d.bodyIR) {
      for (const r of dependencyRefs(d.bodyIR)) {
        const rb = bindings.get(r);
        if (rb && (rb.phase === 'parametric' || rb.phase === 'stochastic')) continue;
        if (!resolvable(r)) return false;
      }
      return true;
    }
    return false;
  }
  // Joint likelihood density: valid iff every sub-term is (same body-ref
  // rules as the standalone case) and the point θ's refs are resolvable.
  if ((d as any).kind === 'joint_likelihood_density') {
    for (const r of dependencyRefs((d as any).pointIR)) {
      if (!resolvable(r)) return false;
    }
    for (const sub of ((d as any).subs || [])) {
      if (!_likelihoodBodyRefsValid(sub)) return false;
    }
    return true;
  }
  // Posterior density (#309): valid iff the prior is derivable, the point θ's
  // refs resolve, and the likelihood body's fixed deps resolve (its
  // parametric/stochastic internals are fed from θ by the materialiser, same
  // rule as likelihood_density). This kind never lowers to a single measure, so
  // _clmRefsValid returns null for it and this legacy branch is authoritative.
  if ((d as any).kind === 'posterior_density') {
    if (!resolvable((d as any).priorName)) return false;
    for (const r of dependencyRefs((d as any).pointIR)) {
      if (!resolvable(r)) return false;
    }
    // A joint_likelihood L carries per-term bodies in `subs`; each obeys the
    // single-term rule above.
    if (Array.isArray((d as any).subs)) {
      for (const sub of (d as any).subs) {
        if (!_likelihoodBodyRefsValid(sub)) return false;
      }
      return true;
    }
    if ((d as any).bodyName) {
      return _bodyNameResolvable((d as any).bodyName, bindings, resolvable);
    }
    if ((d as any).bodyIR) {
      for (const r of dependencyRefs((d as any).bodyIR)) {
        const rb = bindings.get(r);
        if (rb && (rb.phase === 'parametric' || rb.phase === 'stochastic')) continue;
        if (!resolvable(r)) return false;
      }
      return true;
    }
    return false;
  }
  // Posterior density tree: every leaf obeys its own rule (a posterior leaf the
  // posterior_density rule above, a measure leaf resolvability), and weights
  // and the point θ must resolve.
  if ((d as any).kind === 'posterior_density_tree') {
    for (const r of dependencyRefs((d as any).pointIR)) if (!resolvable(r)) return false;
    const ok = (node: any): boolean => {
      if (node.op === 'posterior') {
        return derivationRefsValid({ ...node, kind: 'posterior_density', pointIR: (d as any).pointIR } as any,
          derivations, bindings, fixedValues, name);
      }
      if (node.op === 'measure') return resolvable(node.name);
      if (node.op === 'weighted' || node.op === 'logweighted') {
        return Array.from(dependencyRefs(node.weightIR)).every(resolvable) && ok(node.inner);
      }
      if (node.op === 'pushfwd') return ok(node.inner);
      return node.parts.every(ok);
    };
    return ok((d as any).tree);
  }
  if (d.kind === 'totalmass') {
    return resolvable(d.measureName);
  }
  if (d.kind === 'truncate') {
    return resolvable(d.from) && Array.from(dependencyRefs(d.setIR)).every(resolvable);
  }
  const ir = d.kind === 'sample' ? d.distIR : d.ir;
  for (const r of dependencyRefs(ir)) {
    if (!resolvable(r)) return false;
  }
  return true;
}

function isDiscreteAt(name: any, derivations: any, visited?: any) {
  visited = visited || new Set();
  if (visited.has(name)) return false; // cycle guard
  visited.add(name);
  const d = derivations[name];
  if (!d) return false;
  if (d.kind === 'alias')     return isDiscreteAt(d.from, derivations, visited);
  if (d.kind === 'weighted')  return isDiscreteAt(d.from, derivations, visited);
  if (d.kind === 'normalize') return isDiscreteAt(d.from, derivations, visited);
  if (d.kind === 'sample')    return DISCRETE_DISTRIBUTIONS.has(d.distIR.op);
  if (d.kind === 'superpose') {
    // A superposition is discrete only if every component is. Mixed
    // discrete/continuous superpositions don't have a clean
    // histogram representation; treating them as continuous (FD
    // bins) is the safer default.
    if (d.fromNames.length === 0) return false;
    for (const n of d.fromNames) {
      if (!isDiscreteAt(n, derivations, new Set(visited))) return false;
    }
    return true;
  }
  if (d.kind === 'select') {
    // Same rule as superpose: a mixture/ifelse is discrete only if
    // every branch is (mixed support ⇒ treat as continuous). Named
    // branch ⇒ recurse; inline-IR leaf branch ⇒ check the dist op.
    if (!Array.isArray(d.branches) || d.branches.length === 0) return false;
    for (const b of d.branches) {
      if (!b) return false;
      if (b.ref != null) {
        if (!isDiscreteAt(b.ref, derivations, new Set(visited))) return false;
      } else if (b.ir) {
        if (!DISCRETE_DISTRIBUTIONS.has(b.ir.op)) return false;
      } else return false;
    }
    return true;
  }
  return false; // evaluate — see comment in buildDerivations.
}

/**
 * Walk through alias chains to find the underlying sample step's IR.
 * Used to surface the analytical density opportunity for measure
 * bindings: if a binding's leaf step is a sample step with all-literal
 * kwargs, the analytical PDF/PMF from stdlib is callable on that IR.
 *
 * Returns null if the chain doesn't bottom out on a sample step
 * (e.g. it's an evaluate-only binding) or if a cycle is hit.
 */
function leafSampleIR(name: any, derivations: any, visited: any) {
  visited = visited || new Set();
  if (visited.has(name)) return null;
  visited.add(name);
  const d = derivations[name];
  if (!d) return null;
  if (d.kind === 'alias')   return leafSampleIR(d.from, derivations, visited);
  if (d.kind === 'sample')  return d.distIR;
  return null;
}

/**
 * Expand a binding's derivation into a self-contained measure IR
 * suitable for the measure walker (sampler.walk). Walks the derivation graph,
 * substituting measure refs with their referenced derivations until
 * every internal ref points at a value (not a measure) — those value
 * refs are the names callers need to populate refArrays for during
 * the walk.
 *
 * Used by the visualPanel's bayesupdate materialiser: the kernel
 * body of a likelihood (e.g. `obs_dist`) typically has been lifted
 * by liftInlineSubexpressions into a chain of anonymous measure
 * bindings (record → iid → leaf-distribution). For density
 * evaluation we don't want to materialise samples for each anon —
 * we want one self-contained IR the walker can recurse into. This
 * function does that reconstruction by reading the derivation graph
 * (which already encodes structure of joint/iid/weighted/sample/
 * alias measures) and emitting the corresponding IR call shape.
 *
 * Returns null if the derivation chain hits an unsupported kind
 * (e.g. evaluate, normalize, superpose) — a measure needs to bottom
 * out at sample / alias / sample-via-alias for density evaluation
 * to work today. evaluate-typed bindings are deterministic
 * transforms (no density without a Jacobian, see project notes).
 */
/**
 * Resolve a bijection binding's metadata into call-ready form for
 * density.walkPushfwd. Reads the f_inv and logvolume bindings to
 * extract their body+paramName (or, for a scalar logvolume, the
 * literal value). Returns null when the metadata can't be resolved
 * (missing binding, non-functionof IR) — callers treat null as "not
 * available, density not tractable for this binding".
 */
/**
 * The density metadata of `pushfwd(f, M)` for the function binding `fnRef`:
 * its `bijection(...)` annotation, else a §06 case-1 inversion of a plain
 * `fn`. Null when neither applies. Both the by-name `pushfwd` derivation and
 * an inline `pushfwd` in a kernel body attach it.
 */
function pushfwdBijectionMeta(fnRef: string, bindings: any): any {
  const fBinding = bindings.get(fnRef);
  let bijMeta = fBinding && fBinding.bijection
    ? resolveBijectionMeta(fBinding.bijection, bindings) : null;
  // Spec §06 "Engine contract for pushfwd density evaluation", case 1
  // (known-bijection registry): exp/log, affine from add/sub/neg/mul/
  // divide (positive scaling), pow with literal exponent — a conforming
  // engine MUST evaluate these analytically WITHOUT a bijection(...)
  // annotation. When f is a plain `fn` (no annotation), try to invert
  // its straight-line body symbolically (bijection-registry.invertExpr,
  // the same machinery mc-recipe uses). Success → synthesise the same
  // { fInv, logVolume } metadata an explicit annotation would produce,
  // so density.walkPushfwd scores it; failure (non-elementary, or the
  // free var appears more than once) leaves bijMeta null → walkPushfwd
  // raises the case-3 "requires a bijection annotation" static error.
  return bijMeta ?? derivedBijection(fBinding?.ir);
}

function derivedBijection(ir: any) {
  let bijMeta = null;
  if (ir && ir.kind === 'call'
      && ir.op === 'functionof'
      && Array.isArray(ir.params) && ir.params.length === 1
      && ir.body) {
    const holeName = ir.params[0];
    const FINV_PARAM = '__pf_y';
    const bijReg = require('./bijection-registry.ts');
    const inv = bijReg.invertExpr({
      outputExpr: ir.body,
      freeRef: { name: holeName },
      // FINV_PARAM is the synthesized inverse's formal parameter (= y).
      // It MUST be ns:'%local' — the CLM subset invariant (ir-walk.ts,
      // .bijection descent) treats formal-parameter refs as '%local';
      // an ns:'self' ref reads as an unresolved module binding, trips
      // CLM_SUBSET_VIOLATION, and the logdensityof derivation is then
      // silently cascade-pruned ("no derivation") — #260.
      outputValue: { kind: 'ref', ns: '%local', name: FINV_PARAM },
    });
    if (inv) {
      // fInv body is in terms of FINV_PARAM (= y); logVolume (forward
      // LADJ) is in terms of holeName (= the preimage x). A chain of
      // scalar ops gives a per-cell LADJ, which density.pushfwdLogVolume
      // sums over an array variate. A broadcast on the path gives the
      // LADJ of the whole map.
      bijMeta = {
        fForward: { body: ir.body, paramName: holeName },
        fInv: { body: inv.inverseIR, paramName: FINV_PARAM },
        logVolume: { kind: 'fn', body: inv.ladjIR, cells: inv.cells, scales: inv.scales, products: inv.products, singular: inv.singular, monotone: inv.monotone, paramName: holeName, elementwise: !inv.wholeMap },
        // The engine derived this inverse; no annotation states the volume.
        derived: true,
      };
    }
  }
  return bijMeta;
}

function resolveBijectionMeta(bij: any, bindings: any) {
  // Read body + paramName from a functionof binding. arity=1 returns
  // a fn-with-param; arity=0 returns a fn-with-null-paramName (a
  // closed-form constant — `fn(log(2.0))` is the canonical example).
  function fnBodyOf(bindingName: any, allowConst: any) {
    const b = bindings.get(bindingName);
    if (!b || !b.ir) return null;
    // A fixed scalar value such as `log(2.0)` (§06: "a function or a
    // scalar value") is the constant body itself.
    // A lifted anon has no inferredType yet, so test the kinds it must not be.
    const kind = b.inferredType?.kind;
    if (allowConst && b.phase === 'fixed'
        && !['fn', 'functionof', 'kernelof', 'bijection'].includes(b.type)
        && kind !== 'function' && kind !== 'kernel' && kind !== 'measure'
        && !(b.ir.kind === 'call' && b.ir.op === 'functionof')) {
      return { body: b.ir, paramName: null };
    }
    if (b.ir.kind !== 'call' || b.ir.op !== 'functionof') return null;
    const params = b.ir.params || [];
    if (!b.ir.body) return null;
    if (params.length === 1) return { body: b.ir.body, paramName: params[0] };
    if (params.length === 0 && allowConst) return { body: b.ir.body, paramName: null };
    return null;
  }
  // f_inv must be a true 1-arg function — y is its input.
  const fInv = fnBodyOf(bij.fInvName, false);
  if (!fInv) return null;
  let logVolume;
  if (bij.logVolume.kind === 'scalar') {
    logVolume = { kind: 'scalar', value: bij.logVolume.value };
  } else {
    // logvolume may be a function of x OR a constant (per spec §06).
    const lvBody = fnBodyOf(bij.logVolume.name, true);
    if (!lvBody) return null;
    logVolume = { kind: 'fn', body: lvBody.body, paramName: lvBody.paramName };
  }
  // Phase 5.1 Sessions 5c+5d — additive registry-driven fast path.
  //
  // Engine-concepts §22 architectural reframe: multivariate dists
  // decompose as `pushfwd(known_bijection, iid(scalar, D))`. When the
  // forward / inverse / logvolume functions of a bijection binding
  // implement a closed-form transform that's also in the open
  // bijection-registry (`bijection-registry.ts`), the producer marks
  // the binding with two parallel additive fields:
  //
  //   - `binding.bijection.registryName = '<name>'` — the registry-entry
  //     key (e.g. 'affine'). Session 5c (`188ffb5`) added forwarding.
  //   - `binding.bijection.paramIRs = { <name>: <IRNode>, ... }` — the
  //     parameter IRs the registry entry consumes at materialise time
  //     (e.g. `{L: <chol-IR>, b: <mu-IR>}` for 'affine'). Session 5d
  //     adds forwarding.
  //
  // Downstream consumers (Session 5d) read `ir.bijection.registryName`
  // and `ir.bijection.paramIRs` together to dispatch through the
  // registry's atom-batched fast paths. matPushfwd vector-base resolves
  // each paramIR via orchestrator.resolveIRToValue, then calls
  // entry.atomBatchedForward; walkPushfwd vector-base does the same on
  // entry.atomBatchedInverse + entry.logDetJ.
  //
  // Invariant: registryName + paramIRs are PURELY ADDITIVE. `fName` /
  // `fInvName` / `logVolume` MUST remain present and valid even when
  // registryName is set — the registry path is an OPTIMISATION over the
  // AST path, not a REPLACEMENT. matPushfwd's existing resolveFnBody →
  // fName walk continues to resolve a callable body for every bijection
  // binding regardless of registryName presence. This eliminates the
  // "degenerate binding" risk surface: callers that don't opt into the
  // registry path continue to work identically to pre-§22.
  // Exception: the lifted MvNormal and affine bijections set `stubForward`.
  // Their fn(_) forward, fn(_) inverse and zero logvolume are placeholders,
  // so every consumer must take the registry path for them or refuse.
  //
  // Producer contract (Session 5e+): when `registryName` is set,
  // `paramIRs` MUST also be set. Consumers reject loudly if registryName
  // is present without paramIRs — that's a caller bug. The two fields
  // are emitted together by the lift-time MvNormal lowering pass.
  //
  // Plumbing: bij is binding.bijection (built in buildDerivations'
  // construction loop at lines 159-179); we forward registryName +
  // paramIRs here so they reach ir.bijection via expandMeasureIR (call
  // site in the pushfwd case, search the file for
  // `out.bijection = bijMeta`) and become visible to density.walkPushfwd.
  const out: any = { fInv, logVolume };
  // A placeholder forward never reaches IR consumers such as the
  // linear-Gaussian recogniser, which read fForward without the registry.
  const fForward = bij.stubForward ? null : fnBodyOf(bij.fName, false);
  if (fForward) out.fForward = fForward;
  if (bij.registryName) out.registryName = bij.registryName;
  if (bij.paramIRs)     out.paramIRs    = bij.paramIRs;
  if (bij.label)        out.label       = bij.label;
  return out;
}

// Closed-form total mass (in log) of an already-expanded measure IR,
// or null when it isn't closed-form here (data-dependent weights,
// truncate, …). Mirrors the measure-algebra mass rules and
// is used to lower `normalize(M)` to `logweighted(−log Z, M)` so the
// normalized-mixture density needs no opts/worker plumbing and reuses
// walkLogWeighted (engine-concepts §11; "totalmass is a first-class
// node concern"). All stdlib leaf distributions are normalized (unit
// mass); weighted/superpose/iid compose multiplicatively/additively.
//
// `opts.truncate` adds the `truncate` arm. It is OPT-IN because the two
// callers want different answers for the same node. The structural-projection
// certificate wants the exact CDF difference, which is the only deterministic
// mass a dropped `truncate` has. The `normalize` lowering must keep declining,
// so that a `normalize(truncate(…))` stays on its `massFrom` route: the
// runtime helpers there own the discrete-base and multivariate-set refusals,
// and mcmc-density re-resolves a latent-dependent truncation per density call.
// Turning the arm on for `normalize` would pre-empt all of that.
function closedFormLogTotalmass(ir: any, bindings: any, opts?: any): any {
  if (!ir || ir.kind !== 'call') return null;
  const op = ir.op;
  if (op === 'Lebesgue') {
    const support = require('./reference-support.ts');
    const resolved = support.resolveSupport(support.supportArg(ir),
      (n: any) => resolveConstant(n, bindings || new Map(), new Set()),
      (n: any) => bindings?.get(n.name)?.ir);
    return resolved ? support.logVolume(resolved) : null;
  }
  if (op === 'superpose' && ir.args?.length === 0) return -Infinity;
  if (op === 'MvNormal' || SAMPLEABLE_DISTRIBUTIONS.has(op)
      || require('./regression.ts').NAMES.has(op)) return 0;
  if (require('./normalize-mass.ts').isProbabilityBroadcast(ir)) return 0;
  if (op === 'normalize' || op === 'tilt') return 0;
  // The image of the whole target space has the base measure's mass,
  // regardless of whether the forward map is injective or has a density.
  if (op === 'pushfwd' && Array.isArray(ir.args) && ir.args.length === 2) {
    return closedFormLogTotalmass(ir.args[1], bindings, opts);
  }
  // §06 A function integrates to zero on an empty restriction of a
  // continuous law, including a cut retaining only a single endpoint.
  if ((op === 'weighted' || op === 'logweighted') && ir.args[0]?.op === 'functionof'
      && ir.args[1]?.op === 'truncate') {
    const { scalarInterval } = require('./normalize-mass.ts');
    const interval = scalarInterval(ir.args[1]);
    if (interval && interval.lo >= interval.hi) {
      // Only the restriction may be empty, never the source of a Uniform.
      if (interval.leaf.op === 'Uniform') {
        const { lo, hi } = scalarInterval(interval.leaf);
        require('./reference-support.ts').uniformLogVolume({kind:'interval', lo, hi});
      }
      return -Infinity;
    }
  }
  if (op === 'logweighted') {
    const g = resolveConstant(ir.args[0], bindings || new Map(), new Set());
    if (g == null || !Number.isFinite(g)) return null;
    const b: any = closedFormLogTotalmass(ir.args[1], bindings, opts);
    return b == null ? null : g + b;
  }
  if (op === 'weighted') {
    const w = resolveConstant(ir.args[0], bindings || new Map(), new Set());
    if (w == null || !(w > 0) || !Number.isFinite(w)) return null;
    const b: any = closedFormLogTotalmass(ir.args[1], bindings, opts);
    return b == null ? null : Math.log(w) + b;
  }
  // §06 "Support restriction": `ν(A) = M(A ∩ S)`, so mass(truncate(M, S)) is
  // M(S) — the CDF difference over the interval, NOT 1 and not the sampler's
  // accept-rate estimate. `normalize-mass.truncateMassLit` is the one place
  // that computes it, and it accepts only a constant-parameter continuous
  // scalar leaf over a constant `interval`.
  if (op === 'truncate' && opts && opts.truncate
      && Array.isArray(ir.args) && ir.args.length === 2) {
    // A constant scalar weight outside the restriction factors through it:
    // truncate(logweighted(ℓ, M), S) has mass exp(ℓ)·M(S), since restricting
    // the support does not touch the weight. Peeling it here is what lets
    // `truncateMassLit` see the bare leaf it requires. An expanded `weighted`
    // derivation always carries its constant shift as `logweighted` (the
    // derivation's pre-computed `logShift`), so that one op covers both
    // spellings; a non-constant weight declines below and refuses.
    let base = ir.args[0];
    let logW = 0;
    while (base && base.kind === 'call' && base.op === 'logweighted'
           && Array.isArray(base.args) && base.args.length === 2) {
      const g = resolveConstant(base.args[0], bindings || new Map(), new Set());
      if (g == null || !Number.isFinite(g)) return null;
      logW += g;
      base = base.args[1];
    }
    const { truncateMassLit } = require('./normalize-mass.ts');
    const logMass = truncateMassLit(base, ir.args[1], true);
    return logMass == null ? null : logW + logMass.value;
  }
  if (op === 'select') {
    // A conditional selector chooses a branch; it is not the additive
    // superposition represented by an unselected branch list. Its slice
    // mass needs the selector context, which this scalar helper lacks.
    if (ir.selectorName != null) return null;
    const br = ir.branches || [];
    if (br.length === 0) return null;
    const terms: any[] = [];
    for (let k = 0; k < br.length; k++) {
      const b = closedFormLogTotalmass(br[k], bindings, opts);
      if (b == null) return null;
      let lw = 0;
      if (ir.logweights) {
        lw = resolveConstant(ir.logweights[k], bindings || new Map(), new Set());
        if (lw == null || !Number.isFinite(lw)) return null;
      }
      terms.push(lw + b);
    }
    let m = -Infinity;
    for (const t of terms) if (t > m) m = t;
    if (!Number.isFinite(m)) return m;
    let s = 0;
    for (const t of terms) s += Math.exp(t - m);
    return m + Math.log(s);
  }
  if (op === 'joint' || op === 'record') {
    const comps = Array.isArray(ir.fields) ? ir.fields.map((f: any) => f.value)
      : (Array.isArray(ir.args) ? ir.args : null);
    if (!comps) return null;
    let acc = 0;
    for (const c of comps) {
      const t = closedFormLogTotalmass(c, bindings, opts);
      if (t == null) return null;
      acc += t;
    }
    return acc;
  }
  if (op === 'iid' && Array.isArray(ir.args) && ir.args.length === 2) {
    const inner: any = closedFormLogTotalmass(ir.args[0], bindings, opts);
    if (inner == null) return null;
    const n = resolveConstant(ir.args[1], bindings || new Map(), new Set());
    if (n == null || !Number.isFinite(n)) return null;
    return n * inner;
  }
  // jointchain / unknown — not closed-form here, and neither is `truncate`
  // unless `opts.truncate` turned its arm on above.
  return null;
}

/**
 * Splice nested-chain steps into a flat step list (lowering-time; the home
 * of the retired `matJointchain._flattenNestedChainSteps`). When a step's
 * `ref` is itself a jointchain/kchain (kernel-first inner chain), replace it
 * with the inner's steps so the positional jointchain expansion covers the
 * combined sequence — spec §06 cat-of-variates / flat retention. Outer step 0
 * (the base) is never spliced; non-chain steps pass through. Inner step vars
 * get an `<outer-var>__` prefix to avoid collision (expandMeasure names
 * positionally, so the rename is cosmetic there, but kept for any var-keyed
 * consumer). Throws on a marginalize-mismatch (inner retain vs outer marginal
 * or vice-versa) — that needs per-atom delegation, a documented follow-up.
 */
function _flattenNestedChainSteps(steps: any[], outerMarginalize: boolean, ctx: any): any[] {
  const out: any[] = [];
  for (let i = 0; i < steps.length; i++) {
    const s = steps[i];
    const innerDeriv = s.ref != null && ctx && ctx.derivations
      ? ctx.derivations[s.ref] : null;
    const isNested = !!innerDeriv && innerDeriv.kind === 'jointchain'
      && Array.isArray(innerDeriv.steps);
    if (i === 0 || !isNested) { out.push(s); continue; }
    const innerMarginalize = !!innerDeriv.marginalize;
    if (innerMarginalize !== outerMarginalize) {
      throw new Error(
        `jointchain: step ${i} ref '${s.ref}' has marginalize=${innerMarginalize} `
        + `while outer has marginalize=${outerMarginalize}; mixed-marginalize `
        + `nested chains need per-atom delegation, a runtime follow-up. The `
        + `same-marginalize case (both retain or both marginal) flattens `
        + `correctly today; spell out the chain explicitly as a workaround.`);
    }
    const priorVars = out.map((p) => p.var);
    const renamePrefix = s.var + '__';
    const innerVarMap = new Map<string, string>();
    for (const is of innerDeriv.steps) innerVarMap.set(is.var, renamePrefix + is.var);
    const inner0 = innerDeriv.steps[0];
    out.push({
      var: innerVarMap.get(inner0.var), role: 'kernel', inputs: priorVars.slice(),
      ref: inner0.ref, kernelIR: inner0.kernelIR,
    });
    for (let j = 1; j < innerDeriv.steps.length; j++) {
      const isj = innerDeriv.steps[j];
      out.push({
        var: innerVarMap.get(isj.var), role: 'kernel',
        inputs: (isj.inputs || []).map((n: string) => innerVarMap.get(n) || n),
        ref: isj.ref, kernelIR: isj.kernelIR,
      });
    }
  }
  return out;
}

/**
 * Unified measure-IR expansion (engine-concepts §11, one-owner mechanisms).
 *
 * Single canonical entry point. Replaces the four-way maze of
 * `expandMeasureIR` (by-name) + `expandMeasureRefsInIR` (by-IR) +
 * `_expandMeasureIRStructural` (binding-IR fallback) +
 * `expandMeasurePos` (dispatcher) — each of which handled overlapping
 * but subtly-different cases with optional `bindings` plumbing that
 * was load-bearing for correctness.
 *
 * Dispatch rules:
 *  - `input` is a **string** or **ref node** → look up the binding by
 *    name. Dispatch per derivation kind; if no derivation case fires,
 *    structurally walk binding.ir (the safety net for bindings that
 *    were pruned out of the derivation graph — e.g. depending on a
 *    parametric ancestor).
 *  - `input` is a **call node** → walk structurally: peel `draw` /
 *    `lawof`, recurse on measure-position slots (joint fields, iid
 *    inner, weighted base, jointchain fields), pass through
 *    distribution leaves and unknown ops verbatim. Refs encountered
 *    during the walk recurse via the by-name path.
 *
 * `ctx` carries the lookup tables. `bindings` is required for
 * structural fallback (a binding whose derivation was pruned) to
 * fire — callers that have access to `bindings` should always pass
 * it. The backwards-compatible shims `expandMeasureIR` /
 * `expandMeasureRefsInIR` accept the old positional argument shape.
 */
function expandMeasure(input: any, ctx: any, visited?: Set<string>): IRNode | null {
  visited = visited || new Set<string>();
  if (input == null) return null;
  if (typeof input === 'string') {
    return _expandByName(input, ctx, visited);
  }
  if (input.kind === 'ref' && input.ns === 'self') {
    return _expandByName(input.name, ctx, visited);
  }
  if (input.kind !== 'call') return input;
  return _expandStructural(input, ctx, visited);
}

// A projection from a reified record or vector observes the selected
// coordinate. Its siblings are draws, so integrating them costs no mass.
function projectedDraw(name: string, derivations: any, bindings: any, seen?: Set<string>): string {
  const projection = derivations[name]?.ir;
  if (!['get_field','get','get0'].includes(projection?.op)) return name;
  const [base, key] = projection.args;
  if (base.ns !== 'self' || key.kind !== 'lit') return name;
  const source = derivations[_resolveAliasRoot(base.name, derivations)];
  const field = projection.op === 'get_field';
  const index = field ? key.value : key.value - Number(projection.op === 'get');
  const iid = !field && source?.kind === 'iid' && source.dims?.length === 1
    && Number.isInteger(index) && index >= 0 && index < source.dims[0];
  const child = iid ? source.from : field ? source?.fields?.[index] : source?.elems?.[index];
  if (!bindings?.has(child)) return name;
  if (bindings.get(child).type !== 'draw') {
    // Constructor factors of a product are independent coordinates even
    // when several positions name the same measure. Dropped factors must
    // integrate to one.
    const factors = iid ? [child] : Object.values<string>(source.fields ?? source.elems);
    if (!factors.every(n =>
      closedFormLogTotalmass(bindings.get(_resolveAliasRoot(n, derivations))?.ir, bindings) === 0)) return name;
  }
  const id = JSON.stringify([base.name, bindings.get(child).type === 'draw' ? child : index]);
  if (seen?.has(id)) throw new Error('density: repeated projection of the same draw is not an independent coordinate');
  seen?.add(id);
  return child;
}

/**
 * Resolve a binding by name → its canonical measure IR. Walks the
 * derivation graph by kind; falls back to structurally walking
 * `binding.ir` when no derivation case fires (or no derivation
 * exists). Maintains a `visited` set keyed by binding name to break
 * cycles.
 */
function _expandByName(name: string, ctx: any, visited: Set<string>): IRNode | null {
  if (visited.has(name)) return null;
  const next = new Set(visited); next.add(name);
  const derivations = ctx && ctx.derivations;
  const bindings = ctx && ctx.bindings;
  const d = derivations && derivations[name];
  if (d) {
    // Follow consecutive fixed weights and maps without copying the
    // visited set or spending a stack frame on each named binding.
    const wrapper = (x: any) => x?.kind === 'pushfwd' || (x?.kind === 'weighted' && !x.weightIR);
    if (wrapper(d)) {
      const chain = [];
      let step = d;
      while (true) {
        assertProjectionMassCertified(name, step);
        chain.push(step);
        name = step.from;
        if (next.has(name)) return null;
        step = derivations[name];
        if (!wrapper(step)) break;
        next.add(name);
      }
      let inner: any = _expandByName(name, ctx, next);
      if (!inner) return null;
      for (const layer of chain.reverse()) {
        if (layer.kind === 'weighted') {
          // Consecutive constant weights multiply. Keep the sum in log
          // space so later walks need only one frame for the product.
          if (inner.op === 'logweighted' && inner.args[0]?.kind === 'lit' && !inner.fromNormalize
              && Number.isFinite(inner.args[0].value + layer.logShift)) {
            inner = { ...inner, args: [{ kind: 'lit', value: inner.args[0].value + layer.logShift }, inner.args[1]] };
          } else {
            inner = { kind: 'call', op: 'logweighted', args: [{ kind: 'lit', value: layer.logShift }, inner] };
          }
        } else {
          const fn = { kind: 'ref', ns: 'self', name: layer.fnRef };
          inner = { kind: 'call', op: 'pushfwd', args: [fn, inner] };
          const bijection = bindings && pushfwdBijectionMeta(layer.fnRef, bindings);
          if (bijection) inner.bijection = bijection;
        }
      }
      return inner;
    }
    assertProjectionMassCertified(name, d);
    switch (d.kind) {
      case 'truncate': {
        // Preserve the resolved size even in a bindings-free rand walk.
        if (d.setDescr?.set !== 'ordered') break;
        const source = _expandByName(d.from, ctx, next);
        if (!source) break;
        const support = { kind: 'call', op: 'ordered', args: [{ kind: 'lit', value: d.setDescr.n }] };
        return { kind: 'call', op: 'truncate', args: [source, support] } as IRNode;
      }
      case 'tilt': return _expandStructural((d as any).measureIR, ctx, next);
      case 'alias': {
        // Sampling can alias a Dirac's value, but density must retain the
        // point-mass constructor rather than reinterpret that value as a law.
        const point = bindings?.get(name)?.ir;
        // §04: reifying a draw of Dirac(v) absorbs v. The resulting law
        // is that of v, even when the conditional point came from a kernel.
        if (point?.op === 'lawof') {
          let draw = d.from;
          while (bindings.get(draw)?.type === 'draw' && !next.has(draw)) {
            const measure = derivations[derivations[draw]?.from]?.distIR;
            const value = measure?.op === 'Dirac' && measure.kwargs?.value;
            if (value?.ns !== 'self' || bindings.get(value.name)?.type !== 'draw') break;
            next.add(draw);
            draw = value.name;
          }
          if (draw !== d.from) return _expandByName(draw, { ...ctx, reifiedLaw: true }, next);
        }
        // A fixed value also defines a Dirac (§04). Follow a draw to its
        // own measure so a kernel retains its full reference (§06).
        if (point?.op === 'Dirac' || (point?.op === 'lawof' && bindings.get(d.from)?.type !== 'draw')) {
          const law = normalizeMeasureIR(point, bindings);
          if (law?.op === 'Dirac') return _expandStructural(law, ctx, next);
        }
        // §04 lawof reifies a value transform. An alias through draw(M)
        // can reach it outside a record field, so use the same inverse/Jacobian
        // recognition here rather than emitting arithmetic as a measure op.
        const root = _resolveAliasRoot(d.from, derivations);
        const child = projectedDraw(root, derivations, bindings);
        if (child !== root) return _expandByName(child, ctx, next);
        // A deterministic output is a point given its inputs. CLM
        // marginalises any hidden draws in that point, while leaving
        // the supplied kernel arguments fixed.
        if (bindings?.get(name)?.appliedLaw && derivations[root]?.kind === 'evaluate') {
          return { kind: 'call', op: 'Dirac', kwargs: { value: derivations[root].ir } };
        }
        if (bindings && bindings.get(name)?.type === 'draw'
            && derivations[root]?.kind === 'evaluate' && bindings.get(root)?.phase !== 'fixed') {
          const law = _recognizeDiagonalPushforwardFields(
            { value: root }, derivations, bindings, next)[0].value;
          const param = law.bijection.logVolume.paramName;
          // The forward map belongs to this fresh law. Retaining a ref to
          // the original transformed value would leak its absorbed ancestor
          // into CLM's external-input analysis.
          law.args[0] = {
            kind: 'call', op: 'functionof', params: [param], paramKwargs: [param],
            body: require('./ir-walk.ts').mapIR(derivations[root].ir, (n: any) =>
              n.kind === 'ref' && n.ns === 'self' && n.name === param
                ? { ...n, ns: '%local' } : n),
          };
          return law;
        }
        // A conditional measure scores each supplied draw. A reified
        // law must integrate any stochastic input absent from the point.
        return _expandByName(d.from, point?.op === 'lawof' ? { ...ctx, reifiedLaw:true } : ctx, next);
      }
      case 'sample':
        // Leaf distribution call — return the distIR verbatim. Refs
        // in its kwargs are value refs (per-i params).
        //
        // EXCEPT: `classifyLebesgueInterval` lowers a bounded
        // `Lebesgue(support=interval(a,b))` to a synthetic
        // `Uniform(support=interval(a,b))` sample distIR (same atom
        // positions) plus an explicit `logTotalmass = log(b-a)`
        // annotation — Lebesgue MEASURE (not the normalized Uniform
        // PROBABILITY density) is the true target. Density-walking the
        // bare Uniform distIR scores the NORMALIZED pdf (−log(b−a)),
        // not Lebesgue's own density (≡ 1) — a −log(b−a) deficit a
        // materialised weighted/normalize's Z (mat-density's matWeighted,
        // which DOES read this same `logTotalmass` via
        // `parent.logTotalmass`) does not share, so numerator and Z
        // disagree by exactly a factor of (b−a) whenever a
        // function-of-variate weight forces the runtime (non-closed-form)
        // Z path (#307 — masked at b−a=1). Restore parity: wrap the
        // verbatim distIR in a `logweighted(log(b-a), …)` shift so the
        // density walker adds the SAME compensation matWeighted's Z
        // already includes.
        if (typeof d.logTotalmass === 'number' && Number.isFinite(d.logTotalmass)
            && d.logTotalmass !== 0) {
          return {
            kind: 'call', op: 'logweighted',
            args: [{ kind: 'lit', value: d.logTotalmass }, d.distIR],
          };
        }
        return d.distIR;
      case 'lebesguebox': {
        // N-D box Lebesgue. Unlike the 1-D case above there is NO synthetic
        // Uniform to compensate for: this node's density IS Lebesgue's own
        // (≡ 1), so `walkLebesgue` contributes 0 and no `logweighted` volume
        // shift belongs here. Adding one would report log(volume) instead of
        // 0 for `logdensityof(Lebesgue(box), x)`.
        //
        // Preserve both argument spellings for the shared support resolver;
        // boxAxes remains available to the existing box consumers.
        const b = bindings && bindings.get(name);
        return {
          ...b?.ir,
          kind: 'call', op: 'Lebesgue',
          kwargs: (b && b.ir && b.ir.kwargs) || {},
          boxAxes: d.axes,
          loc: b && b.ir && b.ir.loc,
        } as any;
      }
      case 'lebesguevecset': {
        // Keep the original support alongside the existing vector metadata.
        const b = bindings && bindings.get(name);
        return {
          ...b?.ir,
          kind: 'call', op: 'Lebesgue',
          kwargs: (b && b.ir && b.ir.kwargs) || {},
          vectorSet: { set: d.set, n: d.n, elem: d.elem },
          loc: b && b.ir && b.ir.loc,
        } as any;
      }
      case 'lebesgue': return d.measureIR;
      case 'mvnormal':
      case 'regression':
        // Multivariate sampleable distribution. Same
        // treatment as 'sample': return the IR verbatim; the density
        // walker has a dedicated handler keyed on the op name
        // (walkMvNormal in density.js OP_HANDLERS).
        return d.distIR;
      case 'markovchain':
      case 'kscan':
        // §06: the n transition densities, as a POSITIONAL joint whose step j
        // reads `s{j-1}` — the previous OBSERVED element. `init` enters step 1
        // as a value and contributes no density term of its own. A kscan step
        // also reads `xs[j]`, which is exogenous data, not a variate.
        return require('./markovchain.ts').densityIR(d);
      case 'iid': {
        const inner: any = expandMeasureIR(d.from, derivations, next, bindings);
        if (!inner) return null;
        const size = d.dims.length === 1 ? { kind: 'lit', value: d.dims[0] }
          : { kind: 'call', op: 'vector', args: d.dims.map((n: number) => ({ kind: 'lit', value: n })) };
        return {
          kind: 'call', op: 'iid',
          args: [inner, size],
        };
      }
      case 'record': {
        // #260 (d): diagonal-bijection pushforward recognition. A field
        // whose OWN binding classified 'evaluate' (a deterministic value
        // transform lifted out by liftInlineSubexpressions, e.g. `sigma =
        // sqrt(sigma2)`) is not a plain measure ref; naively expanding it
        // (the loop below, via expandMeasureIR's structural fallback)
        // leaks the raw arithmetic op into density's dispatcher as an
        // "unsupported measure op" error. When such a field is a
        // straight-line known-bijection transform of EXACTLY ONE
        // stochastic ancestor, and the whole record's field-map is a
        // DIAGONAL bijection (every ancestor used by at most one field,
        // #fields == #distinct ancestors — so the Jacobian is diagonal),
        // the record is an implicit pushforward: synthesise the same
        // bijMeta the explicit `pushfwd` case below attaches, per field.
        // Only entered when at least one field needs it — a record whose
        // fields are all plain measure refs (the pre-existing, always-
        // supported shape) takes the untouched loop unchanged.
        const sources: Record<string, string> = {};
        const seen = new Set<string>();
        for (const k in d.fields) sources[k] = projectedDraw(d.fields[k], derivations, bindings, seen);
        const hasEvaluateField = Object.keys(sources).some((k) => {
          const dd = derivations && derivations[sources[k]];
          return !!(dd && dd.kind === 'evaluate');
        });
        // Gate on `bindings` being present: recognition needs phase info
        // (bindings.get(name).phase) to tell a stochastic ancestor from a
        // fixed/parametric one. Some callers walk the derivation graph
        // WITHOUT bindings (e.g. fixed-values.ts's demand-driven fixed-
        // phase probe, `expandMeasureIR(name, derivations)` — no
        // `bindings` arg) purely to check resolvability; that probe
        // context must degrade to the pre-existing null-propagating
        // behaviour, NOT throw a refusal (a hard throw here would abort
        // ordinary fixed-phase / sampling-path bookkeeping for any model
        // with such a field, which is exactly the regression the sampling
        // path must not suffer). Once `bindings` IS present, this is a
        // genuine attempt to expand for density, and a shape violation
        // throws a targeted diagnostic rather than falling through to the
        // per-field loop below (which would hit the SAME raw-op leak this
        // recognition exists to fix).
        if (hasEvaluateField && bindings) {
          const recognized = _recognizeDiagonalPushforwardFields(
            sources, derivations, bindings, next);
          return { kind: 'call', op: 'joint', fields: recognized };
        }
        const fields: any[] = [];
        for (const k in d.fields) {
          const inner = expandMeasureIR(sources[k], derivations, next, bindings);
          if (!inner) return null;
          // Attach the source binding name alongside the expanded
          // value. Density-side env-threading uses this as a second
          // env key so refs to the source binding (e.g. an anon
          // produced by kernel substitution) resolve to the OBSERVED
          // field value, not the per-atom prior sample. Without this,
          // jointchain rewrites whose substituted bodies ref the
          // source-binding anons (as opposed to the surface field
          // names) get the wrong density. See
          // flatppl-dev/flatppl-engine-concepts.md §5 (env-threading).
          fields.push({ name: k, value: inner, source: sources[k] });
        }
        // Use 'joint' op (the measure form). 'record' and 'joint'
        // share the IR shape and the walker treats them equivalently.
        return { kind: 'call', op: 'joint', fields };
      }
      case 'tuple': {
        // Positional joint(M1, M2, ...) — args = [inner_M1, inner_M2, ...].
        // Walker dispatches the positional-args branch of walkJoint.
        const argsIR: any[] = [];
        const seen = new Set<string>();
        for (const n of d.elems) {
          const source = projectedDraw(n, derivations, bindings, seen);
          const inner = expandMeasureIR(source, derivations, next, bindings);
          if (!inner) return null;
          // As for named fields, keep the observed draw's identity when
          // a sibling factor reads that draw in its own location.
          argsIR.push(source !== n && bindings?.get(source)?.type === 'draw'
            ? { ...inner, source } : inner);
        }
        return { kind: 'call', op: 'joint', args: argsIR };
      }
      case 'superpose': {
        // Additive superposition ν = Σ_k M_k (spec §06). Canonicalise
        // to the discrete-selector `select` IR (engine-concepts §11):
        // density = logsumexp_k logp_{M_k} = log Σ p_k — the *raw*
        // (un-normalised) sum, so `logweights:null` (each component
        // self-carries any weighted()/normalize() factor via its own
        // expanded sub-IR). All components share one variate space
        // (spec), so every branch consumes the same observation; the
        // walker asserts identical consumption. This is the discrete
        // sibling of the kchain MC marginal — but EXACT (no −logN).
        const branches: any[] = [];
        for (const n of d.fromNames) {
          const inner = expandMeasureIR(n, derivations, next, bindings);
          if (!inner) return null;
          branches.push(inner);
        }
        if (branches.length === 0) return { kind: 'call', op: 'superpose', args: [],
          zeroDomain: bindings?.get(name)?.inferredType?.domain } as any;
        return { kind: 'call', op: 'select', branches, logweights: null };
      }
      case 'select': {
        // Weighted discrete-selector mixture (ifelse today; explicit
        // mixture / xs[i] later). Same canonical `select` IR as the
        // superpose case, but with explicit per-branch log-weight
        // value-IRs (e.g. ifelse ⇒ [log p, log(1−p)] from the
        // Bernoulli condition). Marginalising selector ⇒ walkSelect
        // logsumexp_k(logw_k + logp_branch_k) — the exact mixture
        // density.
        const branches: any[] = [];
        for (const b of d.branches) {
          let inner = null;
          if (b && b.ref != null) {
            inner = _expandByName(b.ref, ctx, next);
          } else if (b && b.ir) {
            inner = _expandStructural(b.ir, ctx, next);
          }
          if (!inner) return null;
          branches.push(inner);
        }
        if (branches.length === 0) return null;
        const given = d.selectorRef && ctx.selectorBoundaries?.has(d.selectorRef);
        const hidden = ctx.reifiedLaw && !given && d.selectorRef
          ? selectorParents(d.selectorInputs, ctx) : undefined;
        // Keep a reified comparison intact for marginalization. If the
        // kernel or a joint supplies its inputs, it selects directly.
        const select = given || (d.computedSelector && hidden !== undefined);
        return {
          kind: 'call', op: 'select', branches,
          // Per-branch log-weight value IRs, evaluated per atom by
          // walkSelect. Closed-form selectors carry [log p, log(1−p)]
          // over the selector's parameter IR; deterministic-given-θ
          // selectors (comparison conditions) carry the EXACT per-atom
          // indicators [log c, log(1−c)] over the selector ref (audit
          // M2 — the former pooled-frequency runtime-weight spec is
          // retired).
          logweights: select ? null : d.logweightIRs || null,
          // Retain-mode hint (engine-concepts §11): the selector
          // binding name, plus its base (Categorical 1-based,
          // Categorical0 0-based; absent ⇒ Bernoulli/ifelse and the
          // walker uses sel?0:1). walkSelect checks the env overlay
          // at evaluation time: if the selector value is in scope
          // (because an enclosing joint already consumed it from
          // the observation and threaded it through), walkSelect
          // routes to the matching branch and scores `logw_k +
          // logp_branch_k` — the joint/retain density `log P(i=k) +
          // log p_{x|i}(x_obs | i=k)`. Absent in env ⇒ marginalising
          // mixture density (the current logsumexp behaviour); same
          // node, branch chosen by env-threading.
          selectorName: d.selectorRef || null,
          selector: select ? { kind: 'ref', ns: 'self', name: d.selectorRef } : undefined,
          conditionalOnly: !given && d.conditionalOnly,
          selectorInputs: hidden,
          selectorBase: (d.selectorBase != null) ? d.selectorBase : null,
        };
      }
      case 'jointchain': {
        // First-class jointchain/kchain (consume/rest consolidation,
        // steps 2c + 2b-ext). Canonicalise the EXPLICIT step structure
        // into the self-contained measure IR the proven env-threaded
        // walkJoint already scores — the structural, robust analogue
        // of what inlineChainOps did fragilely by surface-kwarg-name
        // matching. Left-associative per spec §06; the i-th kernel
        // takes the cat of all prior step variates as its single arg
        // (`b~K2(a)` for one prior, `c~K3([a,b])` for ≥2), realised by
        // rewiring the kernel's param ref to ref(prior_0) / vector(ref
        // prior_0, …) over the prior step-var names.
        //
        // Nested chains (`outer = jointchain(prior, inner)`, inner itself a
        // chain) are flattened FIRST — splice inner's steps into a flat list
        // (spec §06 cat-of-variates / flat retention) — so the positional
        // expansion below covers them. This is the lowering-time home of the
        // former materialise-time `matJointchain._flattenNestedChainSteps`
        // (retired with matJointchain). Throws on a marginalize-mismatch
        // nested chain (a clear follow-up diagnostic).
        const steps = _flattenNestedChainSteps(d.steps || [], !!d.marginalize, ctx);
        if (steps.length < 2) return null;
        const base = steps[0];
        if (base.kernel) return null;
        // Base is a binding ref (the common case) OR an inline CLOSED measure (a ref-less
        // `measureIR`). The marginal path below rewires a hole to base.ref, so an inline base is
        // only lowered here for the RETAIN path; a marginal chain with no base binding to feed
        // per-atom returns null (unimplemented — a clean lowering refusal). An applied chain
        // never reaches here: lift.ts inlineAppliedChain rewrites it to a closed-first chain
        // whose base is a binding.
        let baseIR: any;
        if (base.ref != null) {
          baseIR = expandMeasureIR(base.ref, derivations, next, bindings);
        } else if (base.measureIR && !d.marginalize) {
          baseIR = _expandStructural(base.measureIR, ctx, next);
        } else {
          return null;
        }
        if (!baseIR) return null;
        const vname = (i: any) => (d.labels && d.labels[i]) || ('s' + i);

        // Resolve a kernel step to { params, body } and EXPAND the
        // body. The "closure walk" the legacy inlineChainOps did by
        // hand IS just expandMeasureIR: when a `functionof` body is a
        // ref to a measure binding, expandMeasureIR follows it into
        // the self-contained measure IR where the kernel's boundary
        // params surface as leaf refs (e.g. `functionof(obs_dist,
        // theta1=theta1, theta2=theta2)` ⇒ body expands to
        // `joint(y = Normal(mu = ref theta1, sigma = ref theta2))`).
        // So kernel application = expand the body, then bind each
        // param to the prior variate: a NAMED param that matches a
        // prior field resolves for free by walkJoint's overlay
        // env-threading (its leaf ref already carries that name); a
        // lone HOLE/placeholder param (the `fn(…_…)` case, single
        // param, no matching prior field) is rewired to the prior cat.
        // §06 `joint(K1, K2, ...)` of kernels: one input fans out to every component, the inputs are
        // the union of the components' by name, and a component receives only the inputs it declares.
        // Expand it to one keyword-only kernel whose body is the joint of the component bodies, each
        // component's boundary params renamed to a single symbol per public input name. Measure
        // components ignore the input. Only record-shaped components (distinct field names) merge.
        const kernelExpandJoint = (jir: any): any => {
          if (!Array.isArray(jir.args) || jir.args.length < 2 || (jir.fields && jir.fields.length)) return null;
          const params: string[] = [], names: string[] = [], fields: any[] = [];
          for (const comp of jir.args) {
            if (comp.kind !== 'ref' || comp.ns !== 'self') return null;
            const cb = bindings && bindings.get(comp.name);
            let body: any, cparams: string[] = [], cnames: string[] = [];
            if (cb && cb.ir && cb.ir.kind === 'call' && cb.ir.op === 'functionof') {
              const ke = kernelExpand({ ref: comp.name });
              if (!ke) return null;
              ({ body, params: cparams, names: cnames } = ke);
            } else {
              body = expandMeasureIR(comp.name, derivations, next, bindings);
              if (!body) return null;
            }
            if (body.kind !== 'call' || (body.op !== 'joint' && body.op !== 'record')
                || !Array.isArray(body.fields)) return null;
            const rename = new Map<string, string>();
            cparams.forEach((p: string, i: number) => {
              let k = names.indexOf(cnames[i]);
              if (k < 0) { params.push(p); names.push(cnames[i]); k = names.length - 1; }
              rename.set(p, params[k]);
            });
            const renamed = require('./ir-walk.ts').mapIR(body, (n: any) =>
              n.kind === 'ref' && (n.ns === '%local' || n.ns === 'self') && rename.has(n.name)
                ? { ...n, name: rename.get(n.name) } : n);
            for (const fl of renamed.fields) {
              if (fields.some((g: any) => g.name === fl.name)) return null;
              fields.push(fl);
            }
          }
          if (params.length === 0) return null;
          return { params, names, orderedInputs: false,
            body: { kind: 'call', op: 'joint', fields } };
        };
        const kernelExpand = (kstep: any): any => {
          let f = kstep.kernelIR;
          if (!f && kstep.ref != null) {
            const kb = bindings && bindings.get(kstep.ref);
            if (kb && kb.ir && kb.ir.kind === 'call' && kb.ir.op === 'joint') {
              return kernelExpandJoint(kb.ir);
            }
            if (kb && kb.ir && kb.ir.kind === 'call'
                && kb.ir.op === 'functionof') f = kb.ir;
          }
          if (!f || !f.body || !Array.isArray(f.params)
              || f.params.length === 0) return null;
          let body = f.body;
          if (body.kind === 'ref' && body.ns === 'self') {
            body = expandMeasureIR(body.name, derivations, next, bindings);
            if (!body) return null;
          } else if (body.kind === 'call') {
            // Inline measure-call body: `kernelof` / `disintegrate` reify
            // `functionof(lawof(record(obs = obs)), theta = theta)` — the
            // body is an inline `lawof(record(field = <draw ref>))`, not a
            // binding ref. The same closure walk applies STRUCTURALLY:
            // peel lawof/draw, recurse record/joint fields, expand the
            // draw refs to their distIRs so the kernel's boundary params
            // surface as leaf refs (audit H6(b): without this the body
            // ships with bare draw refs and the walkers dead-end —
            // legacy: "'lawof' is not a known distribution"; CLM:
            // "non-call IR (kind 'ref')"). _expandStructural is identity
            // on already self-contained bodies (`fn(Normal(_, 1))`), so
            // the proven inline-fn path is untouched.
            body = _expandStructural(body, ctx, next);
            if (!body) return null;
          }
          return { params: f.params, names: f.paramKwargs || f.params,
            orderedInputs: f.orderedInputs, body };
        };
        // Spread a (record/joint) measure IR into its named field
        // descriptors (preserving `source` for env-threading); a
        // scalar measure IR contributes one field under `fallback`.
        //
        // LABELLED chains (spec §06 keyword form, as in the keyword form of `joint`): each name
        // holds its component's variate as it is, whether scalar, array or record, so a
        // record-valued component becomes a nested record under its name.
        const labelled = !!d.labels;
        const spreadFields = (ir: any, fallback: any, src: any) => {
          if (ir && ir.kind === 'call'
              && (ir.op === 'joint' || ir.op === 'record')
              && Array.isArray(ir.fields)) {
            if (labelled) return [{ name: fallback, value: ir, source: src }];
            return ir.fields.map((fl: any) => ({
              name: fl.name, value: fl.value,
              source: fl.source != null ? fl.source : fl.name,
            }));
          }
          return [{ name: fallback, value: ir, source: src }];
        };
        // Rewire a lone hole/placeholder param to the prior cat: one
        // prior ⇒ ref(prior_0); ≥2 ⇒ vector(ref prior_0, …).
        const rewireHole = (body: any, param: any, priorNames: any, record = false) => {
          const sub: any = (node: any) => {
            if (node == null || typeof node !== 'object') return node;
            if (Array.isArray(node)) return node.map(sub);
            if (node.kind === 'ref'
                && (node.ns === '%local' || node.ns === 'self')
                && node.name === param) {
              if (record) return { kind: 'call', op: 'record', fields: priorNames.map((name: string) => ({
                name, value: { kind: 'ref', ns: 'self', name, loc: node.loc },
              })) };
              if (priorNames.length === 1) {
                return { kind: 'ref', ns: 'self', name: priorNames[0],
                  loc: node.loc };
              }
              return { kind: 'call', op: 'vector',
                args: priorNames.map((nm: any) => ({ kind: 'ref', ns: 'self',
                  name: nm, loc: node.loc })) };
            }
            const out: Record<string, any> = {};
            for (const k in node) out[k] = sub(node[k]);
            // Applying a whole-record adapter introduces projections of this
            // literal record. Reduce those before marginal/affine recognition.
            if (out.op === 'get_field' && out.args?.[0]?.op === 'record'
                && out.args[1]?.kind === 'lit') {
              const field = out.args[0].fields?.find((f: any) => f.name === out.args[1].value);
              if (field) return field.value;
            }
            return out;
          };
          return sub(body);
        };
        // Normalise a kernel's MATCHED param ref to the `self`
        // namespace: a reified body may carry the param as
        // `ref(%local, p)` (lambda / inline-body forms), which the
        // density worker resolves by bare name from refArrays but the
        // SAMPLE-side dependent-threaded joint walk cannot —
        // collectSelfRefs only sees `self` refs, so the threaded prior
        // field was never requested and the leaf draw crashed on an
        // unbound ref (audit M5's opaque "reading 'length'"). As a
        // `self` ref it threads through BOTH walkers' name/source
        // overlays, and the ⊆ input invariant sees it.
        // Bind a kernel's expanded body to the available prior fields.
        // A param matching a prior field NAME (the chain label) or its
        // SOURCE (the original binding a renamed label rides on)
        // threads via the walkers' name/source overlay — normalised to
        // a `self` ref. A single unmatched param is a hole bound to
        // the prior cat; an unmatched param in a multi-param kernel is
        // unsupported (clean null).
        const recordFeed = labelled || !!base.baseFields || !!baseIR.fields;
        const bindKernel = (ke: any, priorNames: any, priorSources: any) => {
          let body = ke.body;
          if (require('./types.ts').acceptsPositional(ke, 1)) {
            return rewireHole(body, ke.params[0], priorNames, recordFeed);
          }
          for (let i = 0; i < ke.params.length; i++) {
            const p = ke.params[i], name = ke.names[i];
            if (priorNames.indexOf(name) >= 0
                || (priorSources && priorSources.indexOf(name) >= 0)) {
              body = rewireHole(body, p, [name]);
            } else {
              if (ke.params.length !== 1) return null;
              body = rewireHole(body, p, priorNames);
            }
          }
          return body;
        };

        // Flatten all step variates left-associatively into one joint.
        const outFields = spreadFields(baseIR, vname(0), base.ref);
        // A two-step marginal consumes the named base's materialised
        // variate. A wrapper such as bayesupdate has no structural fields
        // of its own, but the variate still has the declared record keys.
        const priorNames = d.marginalize && steps.length === 2 && base.baseFields?.length
          ? base.baseFields : outFields.map((f: any) => f.name);
        const priorSources = outFields
          .map((f: any) => f.source)
          .filter((s: any) => s != null && typeof s === 'string');

        if (d.marginalize) {
          // kchain: marginal of the LAST step's variate(s); the prior
          // is integrated out by matLogdensityof's isChain MC
          // (logsumexp−logN over the prior atoms).
          const ke = kernelExpand(steps[steps.length - 1]);
          if (!ke) return null;
          if (steps.length === 2) {
            // Proven 2-step path. A HOLE param binds to the BASE
            // BINDING ref — a single materialisable scalar prior that
            // matLogdensityof resolves per-atom (the synthetic spread
            // name `s0` is NOT a binding, so it must not be the
            // rewire target here). NAMED params (record-kchain,
            // matching a prior field name or its source) are fed by
            // matLogdensityof per-atom — normalised to `self` refs so
            // both walkers resolve them by bare name.
            let body = ke.body;
            if (require('./types.ts').acceptsPositional(ke, 1)) {
              return rewireHole(body, ke.params[0], recordFeed ? priorNames : [base.ref], recordFeed);
            }
            for (let i = 0; i < ke.params.length; i++) {
              const p = ke.params[i], name = ke.names[i];
              if (priorNames.indexOf(name) >= 0 || priorSources.indexOf(name) >= 0) {
                body = rewireHole(body, p, [name]);
              } else {
                if (ke.params.length !== 1) return null;
                body = rewireHole(body, p, [base.ref]);
              }
            }
            return body;
          }
          // N-ary (>2) chain-associativity recursion (engine-concepts
          // §6): kchain(M,K₁,…,K_{n-1}) ≡ a 2-step kchain whose prior
          // is the RETAINED (n−1)-joint history jointchain(M,K₁,…,
          // K_{n-2}). We return ONLY the final kernel body with its
          // hole rewired to the cat over that history's variate names
          // (`rewireHole`'s ≥2 vector branch — the SAME helper the
          // retain branch below uses, so marginalize/retain share one
          // hole-rewire path, no parallel logic). matLogdensityof
          // materialises that joint history ONCE and binds its variate
          // columns as the per-atom refArrays the cat consumes, then
          // logsumexp−logN — the SAME estimator as the 2-step case,
          // lifted to a joint prior. The prior-variate names are the
          // deterministic positional `vname(i)` (= `s{i}`, labels
          // null); matLogdensityof rebuilds the same names by position
          // from the materialised history (shared `vname` convention).
          // Labelled/record-prior N-ary stays a clean deferral.
          if (d.labels) return null;
          for (let i = 1; i < steps.length - 1; i++) {
            const ik = kernelExpand(steps[i]);
            if (!ik) return null;
            const ib = bindKernel(ik, priorNames.slice(), priorSources.slice());
            if (!ib) return null;
            const ifs = spreadFields(ib, vname(i), null);
            for (const fl of ifs) {
              outFields.push(fl);
              priorNames.push(fl.name);
            }
          }
          const kb = bindKernel(ke, priorNames.slice(), priorSources.slice());
          if (!kb) return null;
          return kb;
        }

        // jointchain: ∏ conditional densities. Record/labelled (or a
        // record-shaped base) ⇒ walkJoint `fields` + `source`/name
        // overlay env-threading. Positional scalar base
        // (tuple-observed) ⇒ walkJoint positional `args`, which
        // threads each consumed scalar under `s{i}` so the kernel
        // body's rewired `ref(s0)` / `vector(ref s0, ref s1, …)`
        // resolves to the observed prior. N-ary positional is just
        // the loop generalisation of the 2-step funnel form: each
        // kernel K_i takes the cat of prior variates [s0..s_{i-1}]
        // (spec §06 `c~K3([a,b])`), realised by `bindKernel`'s
        // existing rewireHole — single-prior collapses to `ref(s0)`,
        // ≥2 priors to a vector(ref s_k, …). The density walker's
        // positional loop (density.js walkJointFieldsOrPositional)
        // already iterates `ir.args.length` without bound, so this
        // commit just lifts the structural cap at the expand step.
        const baseIsRecord = baseIR.kind === 'call'
          && (baseIR.op === 'joint' || baseIR.op === 'record')
          && Array.isArray(baseIR.fields);
        if (!d.labels && !baseIsRecord) {
          const positionalArgs: any = [baseIR];
          const positionalPriorNames = ['s0'];
          for (let i = 1; i < steps.length; i++) {
            const ke = kernelExpand(steps[i]);
            if (!ke) return null;
            const kb = bindKernel(ke, positionalPriorNames.slice(), []);
            if (!kb) return null;
            positionalArgs.push(kb);
            positionalPriorNames.push('s' + i);
          }
          // `s{i}` names the chain's OWN i-th observed component, which
          // walkJointFieldsOrPositional threads into the overlay as it
          // consumes the value — there is nothing to feed. Declaring that on
          // the node (the same contract markovchain.densityIR uses) keeps the
          // CLM ⊆ check from classifying it as a boundary fed from the base
          // measure, which is what left `iid(<positional chain>, n)` with no
          // density path at all.
          return { kind: 'call', op: 'joint', args: positionalArgs,
                   selfThreaded: positionalPriorNames };
        }
        for (let i = 1; i < steps.length; i++) {
          const ke = kernelExpand(steps[i]);
          if (!ke) return null;
          const kb = bindKernel(ke, priorNames.slice(), priorSources.slice());
          if (!kb) return null;
          const kfs = spreadFields(kb, vname(i), null);
          for (const fl of kfs) {
            outFields.push(fl);
            priorNames.push(fl.name);
            if (fl.source != null && typeof fl.source === 'string') {
              priorSources.push(fl.source);
            }
          }
        }
        // The retained fields supply their observed values to later factors.
        // Density evaluation must not draw the base merely to feed names
        // that the joint walker already binds from the queried point.
        return { kind: 'call', op: 'joint', fields: outFields,
          selfThreaded: [...priorNames, ...priorSources] };
      }
      case 'weighted': {
        const inner: any = expandMeasureIR(d.from, derivations, next, bindings);
        if (!inner) return null;
        // Per-i weight expression — the walker resolves its refs
        // through env at evaluation time.
        //
        // A function-of-variate weight (`_classifyWeightedByFunction`,
        // named or inline) carries `(ref self <d.from>)` wherever the
        // weight function's own parameter occurred — standing for "the
        // value the base measure consumes at this atom" (its own name
        // was chosen deliberately: a synthetic anon binding name is
        // never otherwise referenced by user code). `inner` above just
        // inlined `d.from`'s own measure body in place, so that name no
        // longer denotes a live binding — a bare `(ref self <d.from>)`
        // reaching density.ts's walker would resolve via
        // refArrays/getMeasure and re-materialise an UNRELATED sample
        // of the base measure, not the point actually being scored
        // (#307's dropped/flat-density bug). Re-wrap: replace every
        // such self-ref with a fresh `%local` placeholder and wrap the
        // result in a one-parameter `functionof` — this reconstructs
        // the same inline-lambda shape a user-authored
        // `weighted(x -> w(x), M)` lowers to, which density.ts's
        // walkWeighted (and sampler-side walkers) already handle by
        // binding the parameter to the atom's consumed value.
        // Expand held measures first. In densityof(M, x) the measure
        // itself may be the base whose sampled value stands for x.
        let weightIRForWalk = d.isVariateWeight
          ? inlineDensityMeasures(d.weightIR, derivations, next, bindings) : d.weightIR;
        if (collectSelfRefs(weightIRForWalk).has(d.from)) {
          // An internal name: the weight's own `let` binds the callback's
          // inputs, and a user placeholder such as `_x_` would shadow it.
          const paramName = '%variate';
          const { mapIR } = require('./ir-walk.ts');
          const rewrapped = mapIR(weightIRForWalk, (n: any) =>
            (n && n.kind === 'ref' && n.ns === 'self' && n.name === d.from)
              ? { kind: 'ref', ns: '%local', name: paramName } : n);
          weightIRForWalk = {
            kind: 'call', op: 'functionof',
            params: [paramName], body: rewrapped,
          };
        }
        return {
          kind: 'call',
          op: d.isLog ? 'logweighted' : 'weighted',
          args: [weightIRForWalk, inner],
        };
      }
      case 'normalize': {
        // normalize(M) = M / totalmass(M). Lower to
        // logweighted(−log Z, expand(M)) when Z is closed-form (the
        // canonical normalized mixture
        // normalize(superpose(weighted(w_k, M_k))) has Z = Σ w_k, so
        // a probability mixture has Z=1 ⇒ a 0-shift no-op; an
        // unnormalized base shifts every atom by −log Z). Reuses
        // walkLogWeighted — no opts/worker plumbing, exact density.
        const inner: any = expandMeasureIR(d.from, derivations, next, bindings);
        if (!inner) return null;
        const ordered = require('./tilt.ts').orderedTruncation(inner);
        if (ordered) return ordered;
        const logZ = closedFormLogTotalmass(inner, bindings);
        if (logZ != null && Number.isFinite(logZ)) {
          return {
            kind: 'call', op: 'logweighted',
            args: [{ kind: 'lit', value: -logZ }, inner],
          };
        }
        // Z not closed-form here (truncate base, data-dependent
        // weights, …): emit the normalize IR carrying a massFrom spec —
        // the named inner measure whose TRACKED logTotalmass supplies
        // −log Z (truncate estimates it via accept-rate; weighted tracks
        // it algebraically). expandMeasureIR is pure (cannot materialise),
        // so the spec is resolved ONCE by the materialiser pre-scoring
        // (mat-density.resolveRuntimeWeights — the same pattern as select
        // runtime weights), which rewrites this node to the SAME
        // logweighted(−logZ, inner) form the closed-form branch emits
        // (audit M3: previously the bare node defaulted to a 0 shift —
        // silently unnormalized).
        return {
          kind: 'call', op: 'normalize', args: [inner],
          massFrom: { ref: d.from },
        };
      }
      case 'kernelbroadcast': {
        // broadcast(Dist, args…) — array-valued independent product
        // measure (spec §04 sec:higher-order). The density walker's
        // walkBroadcast handler scores the resulting independent
        // product as Σ_j logpdf(y[j]; params_j); we rebuild the
        // canonical broadcast IR shape here so density / sample
        // consumers see the same self-contained measure IR as for
        // any other measure-algebra op. Previously this case
        // fell through to the structural fallback below, which
        // worked only when callers passed `bindings` — a silent
        // dependency that bit kernel-broadcast expansion in
        // kernel-body density paths.
        const regression = require('./regression.ts');
        const names = regression.PARAMS[d.distOp];
        const head: any = names ? { kind: 'call', op: 'functionof', params: names, paramKwargs: names,
          body: { kind: 'call', op: d.distOp, moduleDistribution: true,
            args: names.map((name: string) => ({ kind: 'ref', ns: '%local', name })) } }
          : { kind: 'ref', ns: 'self', name: d.distOp };
        const ir: any = { kind: 'call', op: 'broadcast', args: [head] };
        if (d.kwargIRs && Object.keys(d.kwargIRs).length > 0) {
          ir.kwargs = Object.assign({}, d.kwargIRs);
        } else if (Array.isArray(d.argIRs)) {
          for (let i = 0; i < d.argIRs.length; i++) ir.args.push(d.argIRs[i]);
        }
        // A head naming a MEASURE-bodied kernel (§04 sec:functionof-measure)
        // carries measure refs inside that body — `bkg` / `sig` in the §06
        // mixture spelling. `_expandStructural`'s broadcast arm resolves
        // them to leaves, which the bindings-less density walker needs; for
        // a built-in distribution head it returns the IR unchanged.
        return _expandStructural(ir, ctx, next) || ir;
      }
      // evaluate / array / normalize / superpose / iid-of-iid / etc.
      // are not measures-with-densities we can score today.
    }
  }
  // Structural fallback: buildDerivations prunes any derivation whose
  // distIR depends on a parametric binding (so top-level plot of
  // an unbound parameter says "Not plottable" cleanly). The kernel-
  // sample path substitutes those parameters via env at materialise
  // time, so it still needs the structural shape. When the caller
  // passes `bindings`, walk binding.ir directly using the same
  // measure-shape vocabulary as the derivation-based path above.
  if (bindings) {
    const b = bindings.get(name);
    if (!b || !b.ir) return null;
    return _expandStructural(b.ir, ctx, next);
  }
  return null;
}

/**
 * Structural walk of a measure-position IR. Unifies the former
 * `_expandMeasureIRStructural` (binding-IR safety net) and
 * `expandMeasureRefsInIR` (inline kernel-body expansion) into one
 * walker — they handled overlapping cases with subtle differences
 * (lawof unwrap, jointchain field recursion, sampleable
 * pass-through) that drifted as the engine grew. Now they share a
 * single set of structural rules.
 *
 * Rules:
 *   - refs in measure position → `_expandByName(ref.name, ctx)`
 *   - `draw(M)` / `lawof(M)` → unwrap recursively
 *   - `record` / `joint` / `jointchain` with fields → recurse on each
 *     field value (preserving `source` for env-threading)
 *   - `iid(M, …)` → recurse on args[0]
 *   - `weighted(w, M)` / `logweighted(g, M)` → recurse on args[1]
 *   - everything else (sampleable distributions, select, broadcast,
 *     normalize, superpose, truncate, pushfwd, unknown ops) → return
 *     unchanged. Refs in their kwargs are value-position (per-i
 *     params resolved at materialise / density time).
 */
/**
 * Resolve measure-position self-refs nested inside a kernel-broadcast
 * head's `functionof` BODY — e.g. `weighted(p, bkg)`'s `bkg`.
 * Deliberately NARROWER than, and separate from, `_expandStructural`'s
 * general contract (several callers — e.g. orchestrator.test.ts "unknown
 * op is passed through unchanged" — rely on that function returning an
 * unrecognised op UNCHANGED, by reference, and on it NOT reconstructing a
 * `normalize` node it cannot score). This helper exists only to make a
 * kernel-broadcast body self-contained before it reaches the (bindings-
 * less, worker-side) density walker, and recurses through exactly the
 * composite-measure vocabulary a hand-written mixture kernel body uses:
 * normalize/truncate (peel the base), weighted/logweighted (peel the
 * base, leaving the weight expression alone — it is a VALUE, resolved
 * per-atom-cell by the density walker), superpose (peel every branch),
 * and a bare self-ref (resolve by name via `_expandByName`, the same
 * resolution a top-level measure's named components already get). Any
 * other shape (a distribution leaf's kwargs, an arithmetic sub-
 * expression) is left untouched — those are VALUE positions the density
 * walker's own per-atom-cell env resolves, not measure positions this
 * pass owns.
 */
function _expandKernelBodyMeasureRefs(ir: any, ctx: any, visited: Set<string>): any {
  if (!ir || typeof ir !== 'object') return ir;
  if (ir.kind === 'ref' && ir.ns === 'self') {
    const expanded = _expandByName(ir.name, ctx, visited);
    return expanded || ir;
  }
  if (ir.kind !== 'call') return ir;
  if ((ir.op === 'normalize' || ir.op === 'truncate' || ir.op === 'locscale' || ir.op === 'iid')
      && Array.isArray(ir.args) && ir.args.length >= 1) {
    const inner = _expandKernelBodyMeasureRefs(ir.args[0], ctx, visited);
    return { ...ir, args: [inner, ...ir.args.slice(1)] };
  }
  if ((ir.op === 'weighted' || ir.op === 'logweighted')
      && Array.isArray(ir.args) && ir.args.length === 2) {
    const inner = _expandKernelBodyMeasureRefs(ir.args[1], ctx, visited);
    return { ...ir, args: [ir.args[0], inner] };
  }
  if (ir.op === 'superpose' && Array.isArray(ir.args)) {
    return { ...ir, args: ir.args.map((a: any) => _expandKernelBodyMeasureRefs(a, ctx, visited)) };
  }
  if (ir.op === 'joint') {
    return Array.isArray(ir.fields)
      ? { ...ir, fields: ir.fields.map((f: any) => ({ ...f, value: _expandKernelBodyMeasureRefs(f.value, ctx, visited) })) }
      : { ...ir, args: (ir.args || []).map((a: any) => _expandKernelBodyMeasureRefs(a, ctx, visited)) };
  }
  return ir;
}

function _expandStructural(ir: any, ctx: any, visited: Set<string>): any {
  if (!ir) return null;
  if (ir.kind === 'ref' && ir.ns === 'self') {
    // A ref encountered structurally: try to expand by name; if no
    // expansion is available (no derivation case + no bindings
    // fallback), keep the ref unchanged. This is the by-IR
    // contract — the caller's IR stays well-formed even when some
    // refs can't be resolved (e.g. the kernel-sample path expects
    // refs to be substituted by inlineForProfile / substituteLocals
    // downstream, not by the expansion walker). The by-name path
    // (expandMeasure(name, …)) returns null instead — caller can
    // tell whether the binding was resolvable.
    const expanded = _expandByName(ir.name, ctx, visited);
    return expanded || ir;
  }
  if (ir.kind !== 'call') return ir;
  if ((ir.op === 'draw' || ir.op === 'lawof')
      && Array.isArray(ir.args) && ir.args.length === 1) {
    return _expandStructural(ir.args[0], ir.op === 'lawof' ? { ...ctx, reifiedLaw:true } : ctx, visited);
  }
  if (ir.op === 'checked' && ctx.reifiedLaw) {
    const draw = ir.kwargs?.value ?? ir.args[0];
    if (draw?.ns === 'self' && ctx.bindings?.get(draw.name)?.type === 'draw') {
      const condition = ir.kwargs?.condition ?? ir.args[1];
      const law = _expandStructural(draw, ctx, visited);
      return { kind: 'call', op: 'checked', args: [law, condition], variate: draw.name };
    }
  }
  if (ir.op === 'bayesupdate' && ir.args?.length === 2) {
    // The prior is a measure the density walker scores under the posterior's
    // logweighted rule, so it needs the same expansion as any measure operand.
    // The likelihood keeps its form for that rule to apply.
    return { ...ir, args: [ir.args[0], _expandStructural(ir.args[1], ctx, visited) || ir.args[1]] };
  }
  if (ir.op === 'tilt' && ir.args?.length === 2) {
    const expanded = { ...ir, args: ir.args.map((a: any) => _expandStructural(a, ctx, visited)) };
    // Dependency probes have no bindings for unresolved composite operands.
    // Keep the measure IR until the scoring/sampling expansion can resolve it.
    if (!ctx.bindings) return expanded;
    const tilt = require('./tilt.ts');
    const exact = tilt.exactLaw(expanded, (x: any) =>
      resolveConstant(x, ctx.bindings, new Set(), ctx.fixedValues));
    return exact ? { ...expanded, tiltLaw: exact } : tilt.definition(expanded);
  }
  if (ir.op === 'iid' && Array.isArray(ir.args) && ir.args.length >= 2) {
    const inner: any = _expandStructural(ir.args[0], ctx, visited);
    if (!inner) return null;
    return { ...ir, args: [inner].concat(ir.args.slice(1)) };
  }
  if (ir.op === 'pushfwd' && Array.isArray(ir.args) && ir.args.length === 2) {
    // A pushfwd inside a kernel body has no derivation of its own, so it
    // needs the same metadata the by-name `pushfwd` case attaches.
    const inner: any = _expandStructural(ir.args[1], ctx, visited);
    if (!inner) return null;
    const out: any = { ...ir, args: [ir.args[0], inner] };
    const f = ir.args[0];
    if (!ir.bijection && ctx.bindings && f?.kind === 'ref' && f.ns === 'self') {
      const bijMeta = pushfwdBijectionMeta(f.name, ctx.bindings);
      if (bijMeta) out.bijection = bijMeta;
    }
    return out;
  }
  if ((ir.op === 'record' || ir.op === 'joint' || ir.op === 'jointchain')
      && Array.isArray(ir.fields)) {
    const fields = ir.fields.map((f: any) => ({
      ...f, value: _expandStructural(f.value, ctx, visited),
      ...(ir.op === 'record' && f.value?.ns === 'self' ? { source: f.source ?? f.value.name } : {}),
    }));
    return { ...ir, fields };
  }
  if ((ir.op === 'weighted' || ir.op === 'logweighted')
      && Array.isArray(ir.args) && ir.args.length === 2) {
    const inner: any = _expandStructural(ir.args[1], ctx, visited);
    if (!inner) return null;
    return { ...ir, args: [ir.args[0], inner] };
  }
  if (ir.op === 'relabel' && Array.isArray(ir.args) && ir.args.length === 2) {
    // relabel(M, names) ≡ pushfwd(fn(relabel(_, names)), M) (§04): inline the
    // base measure, as for truncate, so the walker reaches it. The names stay.
    const inner: any = _expandStructural(ir.args[0], ctx, visited);
    if (!inner) return null;
    return { ...ir, args: [inner, ir.args[1]] };
  }
  if (ir.op === 'truncate' && Array.isArray(ir.args) && ir.args.length === 2) {
    // truncate(M, S): args[0] is the BASE MEASURE, args[1] the set. Inline
    // the base (it is commonly a hoisted anon binding, e.g.
    // `truncate(Normal(0,1), interval(-1,1))` → `truncate(ref __anon0, …)`)
    // so the density walker doesn't dead-end on a bare measure ref it can't
    // resolve (the dumb worker has no resolveMeasureRef). The set IR is left
    // verbatim for walkTruncate's parseSet.
    const inner: any = _expandStructural(ir.args[0], ctx, visited);
    if (!inner) return null;
    return { ...ir, args: [inner, ir.args[1]] };
  }
  if (ir.op === 'superpose' && Array.isArray(ir.args)) {
    // Expand each component's inner measure (e.g. weighted(w, ref shape) →
    // weighted(w, <leaf>)). Reached for a PoissonProcess `intensity =
    // superpose(...)`; the superposition-union sampler / mixture-density
    // walker need the component shapes resolved (the dumb worker has no
    // resolveMeasureRef). A NAMED superpose binding lowers to `select` via
    // _expandByName before reaching here, so this only fires for an inline
    // superpose (today: a PoissonProcess intensity).
    return { ...ir, args: ir.args.map((a: any) => _expandStructural(a, ctx, visited)) };
  }
  if (ir.op === 'BinnedPoissonProcess') {
    // A constructor joint is independent even when it reuses a measure;
    // stochastic record sources retain their ancestry and cannot use a
    // product of marginal rectangle masses.
    const expandIntensity = (node: any): any => {
      const expanded = _expandStructural(node, ctx, visited);
      const mark = (n: any): any => {
        if (!n || n.kind !== 'call') return n;
        const out = { ...n };
        if ((n.op === 'normalize' || n.op === 'truncate') && n.args?.length) {
          out.args = [expandIntensity(n.args[0]), ...n.args.slice(1)];
        } else if (n.args) out.args = n.args.map(mark);
        if (n.branches) out.branches = n.branches.map(mark);
        if (n.fields) out.fields = n.fields.map((f: any) => {
          const binding = f.source && ctx.bindings && ctx.bindings.get(f.source);
          const constructor = binding && binding.ir && MEASURE_PRODUCING.has(binding.ir.op);
          return { ...f, value: mark(f.value), source: constructor ? undefined : f.source };
        });
        return out;
      };
      return mark(expanded);
    };
    if (ir.kwargs && ir.kwargs.bins && ir.kwargs.intensity) {
      return { ...ir, kwargs: { ...ir.kwargs, intensity: expandIntensity(ir.kwargs.intensity) } };
    }
    if (Array.isArray(ir.args) && ir.args.length >= 2) {
      return { ...ir, args: [ir.args[0], expandIntensity(ir.args[1])] };
    }
  }
  if (ir.op === 'PoissonProcess' && !ir.kwargs && Array.isArray(ir.args) && ir.args.length === 1) {
    // The positional spelling: the same expansion, keyed as `intensity`.
    return _expandStructural({ ...ir, args: undefined, kwargs: { intensity: ir.args[0] } }, ctx, visited);
  }
  if (ir.op === 'PoissonProcess' && ir.kwargs && ir.kwargs.intensity) {
    // The `intensity` kwarg is a MEASURE (e.g. weighted(M, ref shape), or a
    // superpose of them). Expand it so inner shape refs resolve to leaves —
    // same reason as truncate above: walkPoissonProcess runs in the dumb
    // worker, which has no resolveMeasureRef. Keep as-is if unexpandable.
    const inner: any = _expandStructural(ir.kwargs.intensity, ctx, visited);
    if (!inner) return ir;
    return { ...ir, kwargs: { ...ir.kwargs, intensity: inner } };
  }
  if (ir.op === 'broadcast' && Array.isArray(ir.args) && ir.args.length >= 1
      && ctx && ctx.bindings) {
    // A kernel-broadcast head that names a user-defined `functionof` whose
    // BODY is DIRECTLY a composite MEASURE (normalize/superpose/weighted/…
    // of sampleable leaves — spec §04: such a functionof IS a Markov
    // kernel) needs the SAME by-name measure expansion any
    // top-level measure's components already get (the truncate/superpose/
    // PoissonProcess cases above) — e.g. `energy = p ->
    // normalize(superpose(weighted(p, bkg), weighted(1-p, sig)))`'s
    // `bkg`/`sig` refs. The kernel-broadcast head is reached STRUCTURALLY
    // (this function), never by name — so `_expandByName`'s superpose/
    // select/weighted cases, which only fire for a NAMED measure binding,
    // never see it. Left unresolved, `bkg` would reach the (worker-side,
    // bindings-less) density walker as a bare self-ref it can never
    // resolve.
    //
    // Gate on (DISTRIBUTIONS ∪ MEASURE_OPS), NOT the broader
    // MEASURE_PRODUCING (which also includes `lawof`) — deliberately
    // excluding `lawof`: a GENERATIVE value-expression body (§06 case 3 —
    // `lawof(<value-expr-with-internal-draw>)`, e.g. the `transport`
    // model's `lawof(y)` with `y = (x + delta_alpha)^3 * exp(x - b)`) IS
    // `MEASURE_PRODUCING` (lawof produces a measure) but is NOT a
    // composite of measure-algebra ops this expansion understands — its
    // value-expression argument must stay untouched for the generative-
    // kernel recognisers (detectGenerativeKernelBinding / mc-recipe) to
    // find `y` by name later. Mistakenly expanding it here (an earlier,
    // reverted version of this fix used MEASURE_PRODUCING and inlined
    // `transport`'s `y` prematurely) broke simple-transport1/2.flatppl
    // with "unbound %local reference" — the by-name mc-marginal /
    // generative-kernel machinery expects `transport` to still resolve as
    // a plain named ref at this stage, not a pre-spliced structural blob.
    const hd: any = ir.args[0];
    if (hd && hd.kind === 'ref' && hd.ns === 'self') {
      const b = ctx.bindings.get(hd.name);
      if (b && b.ir && b.ir.kind === 'call' && b.ir.op === 'functionof' && b.ir.body
          && b.ir.body.kind === 'call'
          && (DISTRIBUTIONS.has(b.ir.body.op) || MEASURE_OPS.has(b.ir.body.op))) {
        const expandedBody = _expandKernelBodyMeasureRefs(b.ir.body, ctx, visited);
        const newHead = { ...b.ir, body: expandedBody };
        return { ...ir, args: [newHead, ...ir.args.slice(1)] };
      }
    }
    return ir;
  }
  // Sampleable distribution / select / broadcast / superpose / etc.:
  // pass through unchanged. Their kwargs / args hold value-position
  // refs that the density / sample walker resolves per-atom; we
  // don't substitute those at expansion time.
  return ir;
}

/**
 * Synthesize a kernel signature for a stochastic binding whose
 * derivation was pruned because it depends on parametric
 * (elementof) ancestors. Conceptually: treat the user clicking on
 * `x` (a stochastic node with open inputs) as if they'd written
 * `kernelof(x)` with no boundary kwargs — per spec §04, that
 * reifies x as a kernel whose inputs are x's elementof leaves.
 *
 * Used by the viewer to surface an Inputs dropdown directly on a
 * stochastic binding rather than the current "Not plottable"
 * dead-end. The binding's type stays whatever it was (draw, …),
 * so colorForBinding keeps painting the node in its original
 * binding-type color.
 *
 * Returns a signature in the same shape as signatureOf would produce
 * for an explicit `kernelof` binding, or `null` when there are no
 * parametric ancestors (the regular plot path handles those).
 *
 * The body IR is recovered via expandMeasureIR with the bindings
 * fallback so it works even when the orchestrator pruned the chain.
 * Inputs are derived by walking the body's self-refs and keeping
 * the ones whose target binding has type='input' (elementof /
 * external).
 */
// Names to enqueue when the implicit-reification walk descends one binding.
//
// `collectSelfRefs` deliberately treats an identifier-bound boundary param of
// a reified callable as the callable's INPUT, not an outer dependency, so it
// reports nothing for a point-free `functionof(Normal(mu = mu, ...))` whose
// boundary shadows the module node it is fed from (spec §04). The feeding
// binding is named by `paramSources`, so follow those too — that is how
// signatureOf's auto-promote reaches the same leaves. Without it a posterior
// over `elementof` boundaries reached through a kernel surfaced no inputs and
// the viewer reported it unplottable.
function _implicitInputSeeds(binding: any): string[] {
  const out: string[] = Array.from(collectSelfRefs(binding.ir));
  const ir = binding.ir;
  if (ir && ir.kind === 'call' && Array.isArray(ir.paramSources)) {
    for (const src of ir.paramSources) {
      if (src && src.kind === 'binding' && typeof src.name === 'string') out.push(src.name);
    }
  }
  return out;
}

function implicitKernelSignature(name: any, bindings: any, derivations: any) {
  if (!bindings) return null;
  // Fire for anything that produces samples or measures: either
  // stochastic phase (a draw / iid draw whose value varies) or a
  // measure-typed binding with open parametric inputs (e.g.
  // `m = iid(Normal(mu, 1), 3)` — phase=parametric but the
  // binding itself IS a measure). Deterministic value bindings
  // (mu2 = mu^2) take the symmetric implicitFunctionSignature
  // path; without this gate, this helper would build a "kernel"
  // whose body is pow(mu, 2) and the kernel-sample sampler then
  // errors because pow isn't a distribution.
  const subject = bindings.get(name);
  if (!subject) return null;
  const isMeasureLike = subject.phase === 'stochastic'
    || (subject.inferredType && subject.inferredType.kind === 'measure');
  if (!isMeasureLike) return null;
  const body = expandMeasureIR(name, derivations, undefined, bindings);
  if (!body) return null;

  // BFS through the body's self-refs to find PARAMETRIC-phase leaves.
  // Per spec §04 sec:functionof: only elementof leaves (parametric
  // phase) become kernel inputs. external(...) / load_data(...) are
  // closed over despite sharing binding.type='input' with elementof.
  // We walk transitively because the body may refer to evaluable
  // intermediates (e.g. `resolution = 2.5 + 0.3 * mu`) that hide the
  // actual parametric leaf — same logic as signatureOf's auto-promote.
  const seen = new Set();
  const queue = Array.from(collectSelfRefs(body));
  const elementofRefs: any[] = [];
  while (queue.length > 0) {
    const refName = queue.shift();
    if (seen.has(refName)) continue;
    seen.add(refName);
    const target = bindings.get(refName);
    if (!target) continue;
    if (target.type === 'input' && target.phase === 'parametric') {
      elementofRefs.push(refName);
      continue;
    }
    // Non-leaf: descend into its IR. Fixed-phase input bindings
    // (external / load_data) have no .ir to walk, so they drop out
    // here silently — exactly the spec's "closed over" semantics.
    if (target.ir) {
      for (const inner of _implicitInputSeeds(target)) queue.push(inner);
    }
  }
  const inputs: any[] = [];
  for (const refName of elementofRefs) {
    const target = bindings.get(refName);
    inputs.push({
      paramName: refName,
      kwargName: refName,
      type: (target && target.inferredType) || null,
      source: { kind: 'binding', name: refName },
    });
  }
  if (inputs.length === 0) return null;

  return {
    kind: 'kernel',
    inputs,
    output: { type: null },
    body,
    // Tag for callers that want to render slightly differently
    // (current viewer doesn't — same kernel-sample render path).
    implicit: true,
  };
}

/**
 * Synthesize a function signature for a deterministic (parametric-
 * phase) binding whose derivation was pruned by buildDerivations.
 * The symmetric counterpart to implicitKernelSignature: that helper
 * reifies a stochastic binding as `kernelof(x)` with no boundary
 * kwargs (parametric leaves as inputs); this one reifies a value
 * binding as `functionof(v)` with the same auto-boundary semantics.
 *
 * Conceptually: clicking on `mu2 = mu^2` (with mu = elementof(reals))
 * is equivalent to plotting `functionof(mu2)` — a function whose
 * single input is the elementof leaf and whose body computes mu^2.
 * The viewer's profile-plot pipeline then evaluates the body at a
 * range of mu values.
 *
 * Returns null when the binding isn't a parametric-phase value
 * binding, has no .ir, or has no parametric ancestors (the regular
 * fixed-value or function-binding path handles those).
 */
function implicitFunctionSignature(name: any, bindings: any, derivations: any) {
  if (!bindings) return null;
  const subject = bindings.get(name);
  if (!subject || subject.phase !== 'parametric' || !subject.ir) return null;
  // Measure-typed parametric bindings go through implicitKernel
  // (they sample, not evaluate). This branch is only for value-
  // typed (scalar / array / record) bindings.
  if (subject.inferredType && subject.inferredType.kind === 'measure') return null;
  // No need to filter callables / elementof here:
  //   - Callables (functionof / kernelof / fn / likelihood) have
  //     phase='fixed', already excluded by the early phase check.
  //   - An elementof leaf (subject is `mu = elementof(reals)`) has
  //     phase='parametric' but its body has no parametric self-
  //     refs to surface, so the BFS below produces inputs.length===0
  //     and we return null naturally.

  // Body is the binding's lowered IR. Unlike the kernel path, we
  // don't call expandMeasureIR — value bindings aren't measure
  // expressions, and the profile evaluator walks the IR via
  // evaluateExpr (after inlineForProfile rewrites `ref self <input>`
  // → `ref %local <input>`).
  const body = subject.ir;

  // BFS for parametric leaves, same shape as implicitKernelSignature.
  const seen = new Set();
  const queue = Array.from(collectSelfRefs(body));
  const elementofRefs: any[] = [];
  while (queue.length > 0) {
    const refName = queue.shift();
    if (seen.has(refName)) continue;
    seen.add(refName);
    const target = bindings.get(refName);
    if (!target) continue;
    if (target.type === 'input' && target.phase === 'parametric') {
      elementofRefs.push(refName);
      continue;
    }
    if (target.ir) {
      for (const inner of _implicitInputSeeds(target)) queue.push(inner);
    }
  }
  const inputs: any[] = [];
  for (const refName of elementofRefs) {
    const target = bindings.get(refName);
    inputs.push({
      paramName: refName,
      kwargName: refName,
      type: (target && target.inferredType) || null,
      source: { kind: 'binding', name: refName },
    });
  }
  if (inputs.length === 0) return null;

  return {
    kind: 'function',
    inputs,
    output: { type: subject.inferredType || null },
    body,
    implicit: true,
  };
}

/**
 * Backwards-compatible shim. New code should use
 * `expandMeasure(input, ctx, visited)` directly. This wrapper exists
 * because the materialiser and a handful of tests call
 * `expandMeasureIR(name, derivations, visited, bindings)` with the
 * positional argument order — keeping it lets the unification be a
 * pure refactor with no API churn.
 *
 * Resolves a binding **by name** to its canonical measure IR.
 */
// Expand measure operands of density expressions, including nested row functions.
// The worker receives measure IR instead of sampling a held measure or trying
// to resolve its component references without the module's bindings.
function inlineDensityMeasures(ir: any, derivations: any, visited: any, bindings: any): any {
  const { mapIR } = require('./ir-walk.ts');
  return mapIR(ir, (n: any) => {
    if (n?.kind === 'ref' && n.ns === 'self' && !visited.has(n.name)) {
      const callable = bindings?.get(n.name)?.ir;
      if (callable?.op === 'functionof') {
        return inlineDensityMeasures(callable, derivations, new Set([...visited, n.name]), bindings);
      }
    }
    if (!n || n.kind !== 'call' || !Array.isArray(n.args)) return n;
    const head = n.args[0];
    const broadcast = n.op === 'broadcast' && head?.kind === 'ref'
      && head.ns === 'self' && head.name === 'logdensityof' && !bindings?.has(head.name);
    if (n.op !== 'logdensityof' && !broadcast) return n;
    const mi = broadcast ? 1 : 0;
    const m = n.args[mi];
    let expanded = _expandKernelBodyMeasureRefs(m, { derivations, bindings }, visited);
    // §04: a fixed law can absorb draws. Its density at the callback
    // point must integrate them out before the worker sees the operands.
    if (m?.ns === 'self' && bindings?.get(m.name)?.phase === 'fixed' && expanded !== m
        && [...collectSelfRefs(expanded)].some(ref => bindings.get(ref)?.phase === 'stochastic')) {
      const clm = require('./clm.ts');
      // A kernel application supplies its caller's draw at the boundary.
      // Keep that draw free inside the copied law.
      const scalars = new Set<string>();
      if (bindings.get(m.name).closureOf) {
        require('./ir-walk.ts').walkIR(expanded, (node: any) => {
          if (node.kernelInput) for (const ref of collectSelfRefs(node)) scalars.add(ref);
        });
      }
      const law = clm.lowerMeasure(m.name, { derivations, bindings }, {
        density: true, inputMarginal: { scalars },
      });
      if (!law || law.reduce || law.repeated || law.factors) {
        const marginal = clm.scalarMarginalIR(law?.reduce?.gaussian);
        if (!marginal) throw require('./limitations.ts').engineLimitation(
          'a density weight requiring an unresolved marginal', 'density', m.name);
        expanded = marginal;
      }
    }
    if (!expanded || expanded === m) return n;
    const args = n.args.slice();
    args[mi] = expanded;
    return { ...n, args };
  });
}

function expandMeasureIR(name: string, derivations: any, visited?: any, bindings?: any): IRNode | null {
  return expandMeasure(name, { derivations, bindings }, visited);
}

/**
 * Backwards-compatible shim. Walks an **inline measure-position IR**
 * via the same unified expander. Equivalent to the old
 * `expandMeasureRefsInIR` + `expandMeasurePos` + the
 * `_expandMeasureIRStructural` safety net, all collapsed into
 * `expandMeasure`'s call-IR branch.
 */
function expandMeasureRefsInIR(ir: IRNode | null, derivations: any, visited?: any, bindings?: any): IRNode | null {
  return expandMeasure(ir, { derivations, bindings }, visited);
}

// =====================================================================
// bayesupdate classification + obs-AST resolution
// =====================================================================
//
// bayesupdate(L, prior) is detected at the AST level. We resolve the
// chain L → likelihoodof(K, obs) → K → functionof(body, kw...) and
// build a derivation that carries:
//   - `from`:     prior's binding name (provides the atoms; their
//                 samples and shape are reused unchanged)
//   - `bodyName`: name of the kernel body's measure binding. The
//                 visualPanel uses expandMeasureIR(bodyName) to
//                 reconstruct a self-contained measure IR by
//                 walking that binding's derivation chain (record /
//                 iid / weighted / sample / alias).
//   - `obsIR`:    the obs argument's lowered IR. The viewer resolves
//                 it to a concrete JS value at materialise time via
//                 resolveIRToValue + fixedValues — same lookup the
//                 rest of the viewer uses for any binding ref, no
//                 separate eager-materialisation pass at classify
//                 time.
//
// The visualPanel materialiser uses this to issue one
// `worker.logDensityN` call: refArrays are populated from the prior's
// record fields plus any inner-binding samples the body refers to;
// observed comes from resolveIRToValue(d.obsIR, …); tally='clamped'. Per-atom log-likelihoods
// come back, and the posterior is a copy of the prior's empirical
// measure with logWeights += those log-likelihoods.
//
// Why classify here and not as an AST rewrite to logweighted? The
// spec lowering `bayesupdate(L, prior) → logweighted(fn(logdensityof(L, _)), prior)`
// works mathematically, but realising it as an IR would require
// extending the evaluator to call density.ts (logDensityConsumeN) for a
// `logdensityof` op inside a logweighted weightIR. Doing the
// dispatch at the derivation layer is the same in spirit (one
// primitive — the trace walker — handles all density evaluation),
// without introducing a new IR-evaluator call. Future work: lift
// this into a true AST rewrite once we have a worker primitive that
// directly evaluates `logdensityof` calls inside arithmetic IR.
// Resolve a likelihood ref `L → likelihoodof(K, obs) → K →
// functionof(body, kw=...)` at IR level into the payload both the
// bayesupdate classifier and the standalone likelihood-density
// classifier (audit H2) consume. The lowerer canonicalises kernelof →
// functionof and fn → functionof, so only op === 'functionof' needs
// checking regardless of which surface keyword the user wrote. The
// lowerer's _lowerReification stores the body as `Kir.body` (NOT
// `args[0]` — params/paramKwargs/body sit at the top of the IR node).
//
// The body has two shapes:
//   - (ref self <name>) → bodyName; expanded via expandMeasureIR.
//   - inline call IR → bodyIR; expanded via expandMeasureRefsInIR.
// Both converge on the same expanded measure IR for the walker; they
// differ only in WHERE the body roots in the binding graph.
//
// paramKwargs are the kernel's parametric-input call-site names (the
// reified boundary names) the caller feeds — bayesupdate from the
// prior's atoms, standalone density from the given point θ.
// A call of a named kernel whose boundaries are module bindings, with every
// boundary bound exactly once: keywords by input name, positional arguments by
// input order. Returns the kernel's body and the boundary → argument IR map.
function _singleKernelApplication(callIR: any, bindings: any): {
  body: any; boundaryArgs: Record<string, any>;
} | null {
  if (!callIR || callIR.kind !== 'call' || callIR.op || callIR.target?.ns !== 'self') return null;
  const K = bindings.get(callIR.target.name)?.ir;
  if (!K || K.kind !== 'call' || K.op !== 'functionof' || !K.body || !Array.isArray(K.params)
      || !K.paramSources?.every((s: any) => s?.kind === 'binding')) return null;
  const inputs: string[] = Array.isArray(K.paramKwargs) ? K.paramKwargs : K.params;
  const boundaryArgs: Record<string, any> = Object.create(null);
  const positional = callIR.args || [];
  if (positional.length && K.orderedInputs === false) return null;
  positional.forEach((arg: any, i: number) => {
    if (i < K.params.length) boundaryArgs[K.params[i]] = arg;
  });
  if (positional.length > K.params.length) return null;
  for (const [name, arg] of Object.entries(callIR.kwargs || {})) {
    const i = inputs.indexOf(name);
    if (i < 0 || K.params[i] in boundaryArgs) return null;
    boundaryArgs[K.params[i]] = arg;
  }
  if (!K.params.every((p: string) => p in boundaryArgs)) return null;
  return { body: K.body, boundaryArgs };
}

/** A lifted inline joint lacks the inferred type of a named joint (§06). */
function isKernelJoint(b: any, bindings: any): boolean {
  if (b?.ir?.op !== 'joint') return false;
  if (b.inferredType) return b.inferredType.kind === 'kernel';
  const components = b.ir.args || b.ir.fields?.map((field: any) => field.value) || [];
  return components.some((c: any) => isSelfRef(c) && bindings.get(c.name)?.inferredType?.kind === 'kernel');
}

/** Explain an unsupported §06 score after classification and fixed evaluation
 * have declined it. At build time each binding gets its own check. A query
 * also follows missing dependencies, including scores lifted out of arithmetic. */
function likelihoodScoreLimitation(ir: any, bindings: any, derivations?: any): Error | null {
  if (!ir || ir.op === 'functionof' || (!derivations && ir.kind !== 'call')) return null;
  const seen = new Set<string>();
  const active = new Set<any>();
  const definition = (n: any) => isSelfRef(n) ? bindings.get(n.name)?.ir : n;

  const terms = new Set<any>();
  function score(target: any, broadcast: boolean): Error | null {
    const term = definition(target);
    if (broadcast && (term?.op === 'likelihoodof' || term?.op === 'joint_likelihood'
        || (isSelfRef(target) && bindings.get(target.name)?.inferredType?.kind === 'likelihood'))) {
      return broadcastLikelihoodLimitation();
    }
    if (!term || terms.has(term)) return null;
    terms.add(term);
    if (term.op === 'joint_likelihood') {
      for (const arg of term.args) {
        const cause = score(arg, false);
        if (cause) return cause;
      }
    } else if (term.op === 'likelihoodof') {
      const kernel = term.args[0];
      if (isKernelJoint(isSelfRef(kernel) ? bindings.get(kernel.name) : { ir: kernel }, bindings)) {
        return unsupportedRoute('scoring a likelihood built from a joint of kernels', 'density');
      }
    }
    return null;
  }

  // §04 callbacks can take both the scoring operation and the likelihood
  // as arguments. Inspect an applied body only, never a callable passed unused.
  function visit(n: any, broadcast: boolean, inputs: Map<string, any>): Error | null {
    if (isSelfRef(n) && derivations && !inputs.has(n.name) && !derivations[n.name] && !seen.has(n.name)) {
      seen.add(n.name);
      return visit(definition(n), false, new Map());
    }
    if (n?.kind !== 'call' || n.op === 'functionof') return null;
    const argument = (arg: any) => arg?.kind === 'ref' && inputs.has(arg.name) ? inputs.get(arg.name) : arg;
    const grid = n.op === 'broadcast';
    const head = argument(grid ? n.args[0] : n.callee || n.target);
    const args = grid ? n.args.slice(1) : n.args;
    const op = isSelfRef(head) && !bindings.has(head.name) ? head.name : n.op;
    if ((op === 'densityof' || op === 'logdensityof') && args?.length === 2) {
      const cause = score(argument(args[0]), broadcast || grid);
      if (cause) return cause;
    }
    const fn = definition(head);
    if (fn?.op === 'functionof' && !active.has(fn)) {
      const values = new Map<string, any>();
      fn.params.forEach((p: string, i: number) => {
        values.set(p, argument(args?.[i] ?? n.kwargs?.[fn.paramKwargs?.[i] ?? p]));
      });
      active.add(fn);
      const cause = visit(fn.body, broadcast || grid, values);
      active.delete(fn);
      if (cause) return cause;
    }
    let cause: Error | null = null;
    forEachIRChild(n, (child: any) => { cause ??= visit(child, broadcast, inputs); });
    return cause;
  }
  return visit(ir, false, new Map());
}

function _resolveLikelihood(Lref: any, bindings: any): {
  bodyName: string | null; bodyIR: any; obsIR: any;
  paramKwargs: string[]; params: string[]; orderedInputs: boolean;
  boundaryArgs?: Record<string, any>;
} | null {
  if (!isSelfRef(Lref)) return null;
  const Lbinding = bindings.get(Lref.name);
  return _resolveLikelihoodIR(Lbinding && Lbinding.ir, bindings);
}

// Resolve a single likelihood term to its scoreable shape, given the
// `likelihoodof(K, obs)` IR directly. Used both for a top-level `L`
// binding (via `_resolveLikelihood`) and for each inline term of a
// `joint_likelihood(...)`. Returns null if K is neither an explicit
// kernel (Path A) nor a point-free measure with elementof params (Path B).
function _resolveLikelihoodIR(Lir: any, bindings: any): {
  bodyName: string | null; bodyIR: any; obsIR: any;
  paramKwargs: string[]; params: string[]; orderedInputs: boolean;
  boundaryArgs?: Record<string, any>;
} | null {
  if (!isCallOp(Lir, 'likelihoodof', 2)) return null;
  const Kref = Lir.args[0];
  const obsIR = Lir.args[1];

  // Path A — explicit kernel: K is a named `functionof` binding (surface
  // `kernelof`/`functionof` both lower to functionof). The kernel's
  // declared kwargs ARE the params θ feeds.
  if (isSelfRef(Kref)) {
    const Kbinding = bindings.get(Kref.name);
    const Kir = Kbinding && Kbinding.ir;
    if (Kir && Kir.kind === 'call' && Kir.op === 'functionof' && Kir.body) {
      // Lift leaves an adapter lambda that applies one kernel unexpanded.
      // Score the applied kernel's own body, with its boundaries bound to the
      // adapter's argument expressions (spec §04 boundary substitution).
      const applied = _singleKernelApplication(Kir.body, bindings);
      const bodyIRArg = applied ? applied.body : Kir.body;
      let bodyName = null;
      let bodyIR = null;
      if (isSelfRef(bodyIRArg)) {
        if (!bindings.has(bodyIRArg.name)) return null;
        bodyName = bodyIRArg.name;
      } else if (bodyIRArg && bodyIRArg.kind === 'call') {
        bodyIR = bodyIRArg;
      } else {
        return null;
      }
      return {
        bodyName,
        bodyIR,
        obsIR,
        paramKwargs: Array.isArray(Kir.paramKwargs) ? Kir.paramKwargs.slice()
          : (Array.isArray(Kir.params) ? Kir.params.slice() : []),
        params: Array.isArray(Kir.params) ? Kir.params.slice() : [],
        orderedInputs: Kir.orderedInputs !== false,
        ...(applied ? { boundaryArgs: applied.boundaryArgs } : {}),
      };
    }
  }

  // Path B — point-free: K is a measure (a self-ref to a measure binding,
  // or an inline measure call) that references free `elementof` params
  // directly, with no `kernelof` wrap — the form the pyhf/HS3 importer
  // emits. The params are the measure's parametric (elementof) leaves;
  // θ feeds them through the SAME explicit-boundary contract the kernel
  // path uses (clm `_enumerateInputs` source.kind:'explicit'). Callable Ks
  // are excluded (handled by Path A or not a measure at all).
  //
  // A NAMED measure becomes bodyName (the materialiser expands it via
  // clm.lowerMeasure → expandMeasureIR, robust even when the binding's `.ir`
  // was dropped — e.g. a measure body that calls a standard-module function
  // like `hepphys.interp_*`, which nulls `.ir`). An INLINE measure call is
  // its own bodyIR.
  let startRefs: string[];
  let bodyName: string | null = null;
  let bodyIR: any = null;
  if (isSelfRef(Kref)) {
    const Kbinding = bindings.get(Kref.name);
    if (!Kbinding || isCallableLikeBindingType(Kbinding.type)) return null;
    bodyName = Kref.name;
    startRefs = _measureRefSeeds(Kbinding);
  } else if (Kref && Kref.kind === 'call') {
    bodyIR = Kref;
    startRefs = Array.from(collectSelfRefs(Kref));
  } else {
    return null;
  }
  const params = _freeElementofParams(startRefs, bindings);
  if (params.length === 0) return null;
  return { bodyName, bodyIR, obsIR, paramKwargs: params, params, orderedInputs: false };
}

// Per-term resolutions of a `joint_likelihood(L1, …, Lk)` binding, else null.
// A joint likelihood is the product of independent terms (spec §06), so its
// log-density folds to the SUM of the per-term log-densities. Each term is
// itself a `likelihoodof(K, obs)` — a self-ref to an L binding or an inline
// call (the form the pyhf/HS3 importer emits). All terms must resolve, else
// the whole joint cannot be honoured and the caller defers.
function _resolveJointLikelihoodTerms(Lref: any, bindings: any): any[] | null {
  if (!isSelfRef(Lref)) return null;
  const Lir = (bindings.get(Lref.name) as any)?.ir;
  if (!Lir || Lir.kind !== 'call' || Lir.op !== 'joint_likelihood'
      || !Array.isArray(Lir.args) || Lir.args.length === 0) {
    return null;
  }
  const subs: any[] = [];
  for (const arg of Lir.args) {
    const sub = isSelfRef(arg)
      ? _resolveLikelihood(arg, bindings)
      : _resolveLikelihoodIR(arg, bindings);
    if (!sub) return null;
    subs.push(sub);
  }
  return subs;
}

// A point-free likelihood's measure `bodyName` is "resolvable" for cascade-
// pruning either when it has its own derivation/fixed value (resolvable), OR
// when it is a parametric/stochastic MEASURE binding — its open internals
// are fed from θ by matLikelihoodDensity (via clm.lowerMeasure), so it needs
// no derivation of its own (mirrors the bodyIR parametric-tolerant branch).
function _bodyNameResolvable(name: string, bindings: any, resolvable: (n: string) => boolean): boolean {
  if (resolvable(name)) return true;
  const b = bindings && bindings.get ? bindings.get(name) : null;
  return !!(b && (b.phase === 'parametric' || b.phase === 'stochastic'));
}

// Initial reference names to seed the elementof-param walk from a measure
// BINDING. Prefer the AST-derived `deps`/`bodyDeps` (always present, robust to
// a dropped `.ir`); fall back to the lowered IR's self-refs.
function _measureRefSeeds(binding: any): string[] {
  if (Array.isArray(binding.deps) && binding.deps.length) return binding.deps.slice();
  if (Array.isArray(binding.bodyDeps) && binding.bodyDeps.length) return binding.bodyDeps.slice();
  return binding.ir ? Array.from(collectSelfRefs(binding.ir)) : [];
}

// Collect the free `elementof` (parametric-phase input) leaves a measure
// transitively references — the implicit kernel inputs of a point-free
// likelihood (spec §04 sec:functionof: only parametric leaves become
// inputs; fixed-phase `external`/`load_data` are closed over). Walks binding
// `deps` (AST-derived, robust to dropped `.ir`); mirrors the leaf rule in
// `implicitKernelSignature`. Returns names in first-seen order.
function _freeElementofParams(startRefs: string[], bindings: any): string[] {
  if (!Array.isArray(startRefs) || !bindings || !bindings.get) return [];
  const seen = new Set<string>();
  const queue: string[] = startRefs.slice();
  const out: string[] = [];
  while (queue.length > 0) {
    const refName = queue.shift() as string;
    if (seen.has(refName)) continue;
    seen.add(refName);
    const target = bindings.get(refName);
    if (!target) continue;
    if (target.type === 'input' && target.phase === 'parametric') {
      out.push(refName);
      continue;
    }
    for (const inner of _measureRefSeeds(target)) queue.push(inner);
  }
  return out;
}

function classifyBayesupdate(binding: any, bindings: any): DerivationBayesupdate | null {
  const ir = binding.ir;
  if (!isCallOp(ir, 'bayesupdate', 2)) return null;
  const Lref = ir.args[0];
  const priorRef = ir.args[1];
  if (!isSelfRef(Lref) || !isSelfRef(priorRef)) return null;
  if (!bindings.has(priorRef.name)) return null;

  // Resolve the L→K chain (shared with the standalone likelihood-
  // density classifier — _resolveLikelihood holds the shape notes).
  const lk = _resolveLikelihood(Lref, bindings);
  if (!lk) {
    // The L may be a `joint_likelihood` (spec §06 "Combining likelihoods"),
    // which resolves per term rather than as one L→K chain. A joint is the
    // product of independent terms, so the per-atom log-weight is the SUM of
    // the terms' scores; carry them and let the materialiser add them up.
    const jsubs = _resolveJointLikelihoodTerms(Lref, bindings);
    if (!jsubs) return null;
    return { kind: 'bayesupdate', from: priorRef.name, subs: jsubs } as any;
  }

  // Hold the obs IR; resolution to a JS value happens at materialise
  // time via resolveIRToValue + fixedValues. The classifier cares
  // only about the structural shape — does this binding look like a
  // bayesupdate over a likelihood of a kernel? — not about WHAT the
  // observation is.
  // matBayesupdate must FEED the paramKwargs from the prior's atoms — per
  // the spec lowering bayesupdate(L,prior) = logweighted(fn(logdensityof(
  // L,_)),prior), the prior's variate IS the kernel's parametric input —
  // rather than let prepareDensityRefs re-materialise a like-named module
  // binding via getMeasure (the boundary-conflation bug, audit §3 / H1/H6).
  // paramKwargs are the call-site names the prior fields map onto.
  return { kind: 'bayesupdate', from: priorRef.name, ...lk };
}

module.exports = {
  buildDerivations,
  projectedDraw,
  derivedBijection,
  classifyDerivation,
  // Canonical callable-binding-type predicate — see comment at its
  // definition for the included / excluded set.
  isCallableLikeBindingType,
  classifyWeighted,
  classifyLogWeighted,
  _classifyWeightedByFunction,
  classifyNormalize,
  classifySuperpose,
  classifyRecordOrJoint,
  classifyIid,
  iidDims,
  LEAF_DISTRIBUTION_KINDS,
  inlineUserCalls: _inlineUserCalls,
  _isRecordValuedMeasureBase,
  classifyKernelBroadcast,
  classifyLogdensityof,
  likelihoodScoreLimitation,
  classifyTotalmass,
  classifyTruncate,
  classifyPushfwd,
  // Spec §06 case-2 projection-shape test, shared with matPushfwd.
  fieldProjectionSelector,
  indexProjectionSelector: _indexProjectionSelector,
  selectorNames: _selectorNames,
  // Refusal gate for a projection whose dropped mass is uncertified —
  // called from both derivation dispatch points.
  assertProjectionMassCertified,
  classifyJointchain,
  MEASURE_OP_CLASSIFIERS,
  derivationRefsValid,
  isDiscreteAt,
  leafSampleIR,
  resolveBijectionMeta,
  expandMeasure,
  expandMeasureIR,
  expandMeasureRefsInIR,
  inlineDensityMeasures,
  // Internal algebraic certificate shared with composite iid materialisation.
  closedFormLogTotalmass,
  implicitKernelSignature,
  implicitFunctionSignature,
  classifyBayesupdate,
};
