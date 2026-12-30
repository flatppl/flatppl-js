'use strict';

// lift.js — inline-subexpression lifting for the orchestrator.
// =====================================================================
//
// liftInlineSubexpressions(bindings) is the analyzer-output rewrite
// pass that hoists anonymous inline measure / kernel / value
// subexpressions into named synthetic bindings, so the downstream
// derivation classifier only ever sees self-refs to named bindings.
// canonicalizeImplicitBoundaries / bfsImplicitElementofLeavesAst
// normalise implicit `elementof` parameter boundaries before lifting;
// argSignature / opUsesValueKwargs / inferSyntheticType drive the
// per-op arg-position typing the lift visitor needs; isEvaluable is
// the static deterministic-evaluability predicate the classifier and
// lift share.
//
// A leaf w.r.t. the split: depends on lower (lowerExpr), signatures
// (signatureOf), and ir-shared (parseSetIR, EVALUABLE_OPS,
// SAMPLEABLE_DISTRIBUTIONS) — never on derivations or the
// orchestrator core, so there is no back-edge.

import type { IRNode } from './engine-types';

const { lowerExpr } = require('./lower.ts');
const AST = require('./ast.ts');
const { signatureOf } = require('./signatures.ts');
const {
  parseSetIR,
  EVALUABLE_OPS,
  SAMPLEABLE_DISTRIBUTIONS,
  resolveCallableAlias,
  collectSelfRefs,
  isCallableLikeBindingType,
} = require('./ir-shared.ts');
const { MEASURE_PRODUCING, BUILTIN_FUNCTIONS, DISTRIBUTIONS, ALL_KNOWN, MEASURE_OPS, SET_CONSTRUCTORS } = require('./builtins.ts');
// Types a broadcast operand can have and still be no collection (§04).
const NON_COLLECTION_KINDS = new Set(['scalar', 'measure', 'kernel', 'function', 'likelihood']);

// =====================================================================
// Inline-subexpression lifting
//
// FlatPPL operators have positional argument-type expectations: draw()
// expects a measure, weighted() expects (value, measure), normalize()
// expects a measure, etc. A user can supply either a bare reference to
// a binding or an inline expression in any of those positions, and the
// language semantics treat the two as equivalent — caching aside, an
// intermediate binding is just a name for a sub-expression.
//
// Rather than have every classifier branch handle inline forms one by
// one (and re-bug each time a new op is added), we run a single AST
// rewrite that lifts every non-trivial inline subexpression in a
// measure-arg position to a synthetic anonymous binding `__anon_N`,
// replacing the in-place AST with a reference. After lifting, every
// measure-typed argument is a bare Identifier; the existing classifier
// handles all forms uniformly. Inline `draw(<...>)` in a value slot
// gets the same treatment so the surviving value expression is
// evaluable end-to-end.
//
// Mutability: every binding's RHS is deep-cloned before being walked,
// so the original bindings map (and its AST nodes) are untouched.
// Calling buildDerivations twice on the same bindings is therefore
// idempotent — each call sees pristine input.
//
// Synthetic bindings carry `synthetic: true` so downstream layers
// (DAG render, plot pane) can choose to display them differently or
// hide them entirely.
// =====================================================================

/**
 * Argument-type signature for a known op, given its positional arity.
 *
 * Returns an array of expected types (one per arg position) or null if
 * the op isn't recognised. Types are:
 *   'measure'           — must be a measure-typed expression
 *   'value'             — must be a value-typed expression
 *   'value-or-measure'  — lawof's argument: either is acceptable
 *
 * Distribution constructors are positional-empty by convention (their
 * params come via kwargs, all of type 'value'); their kwargs are
 * handled separately in the visitor.
 */
function argSignature(op: string, numArgs: number): string[] | null {
  if (op === 'draw')                              return ['measure'];
  if (op === 'weighted' || op === 'logweighted')  return ['value', 'measure', 'value'].slice(0, numArgs);
  if (op === 'tilt')                              return ['measure', 'measure'];
  if (op === 'normalize')                         return ['measure'];
  if (op === 'relabel')                           return ['measure', 'value'];
  if (op === 'superpose')                         return Array(numArgs).fill('measure');
  // NOTE: `ifelse` is intentionally NOT given a measure-arg
  // signature. ifelse is dual (value- OR measure-valued); forcing
  // its branch slots to 'measure' would mis-hoist value-valued
  // ifelse subexpressions (`ifelse(c, x+1, x-1)`) into bogus anon
  // measures. Measure-valued ifelse is recognised at classify time
  // (classifyIfelse), named or inline branches alike; the visitor
  // hoists an inline condition of a measure-valued ifelse so the
  // classifier sees a selector binding.
  if (op === 'lawof')                             return ['value-or-measure'];
  if (op === 'iid') {
    // iid(<measure>, n, m, ...): first arg measure-typed, rest values.
    const sig = ['measure'];
    for (let i = 1; i < numArgs; i++) sig.push('value');
    return sig;
  }
  if (op === 'truncate') {
    // truncate(<measure>, <set>): first arg measure-typed; second is a
    // set expression (named set / interval call) that we don't lift
    // — the classifier reads it raw via parseSetIR.
    return ['measure', 'value'];
  }
  if (op === 'pushfwd') {
    // pushfwd(<function>, <measure>): function position is value-shaped
    // for lifting (so inline fn(...) gets lifted to anon bindings the
    // way liftValue handles draw / logdensityof; functions in arg
    // position aren't lifted further than that). Measure position is
    // measure-typed.
    return ['value', 'measure'];
  }
  if (op === 'joint') {
    // Positional joint(M1, M2, ...): all args are measure-typed. The
    // kwarg form (joint(name1 = M1, ...)) is handled separately via
    // the isRecordLike branch — its kwarg values get liftMeasure'd
    // there. Setting a 'measure'-per-position signature here covers
    // the positional surface so that inline measure expressions
    // (e.g. `joint(Normal(0,1), Exp(1))`) get lifted to named anon
    // bindings before the classifier reads them.
    return Array(numArgs).fill('measure');
  }
  if (op === 'totalmass' || op === 'logdensityof') {
    // totalmass(<measure>) / logdensityof(<measure>, <obs>): first arg
    // measure-typed so a bare inline distribution gets lifted to a
    // named binding. logdensityof's obs is value-typed (already lifted
    // when it's a draw / logdensityof itself by liftValue's rules).
    const sig = ['measure'];
    for (let i = 1; i < numArgs; i++) sig.push('value');
    return sig;
  }
  if (op === 'likelihoodof') {
    // likelihoodof(<kernel>, <obs>): kernel position is value-shaped
    // for lifting (an inline fn / functionof / kernelof / fchain
    // gets hoisted to an anon binding so classifyLikelihoodof sees
    // a clean self-ref). Obs is value-typed.
    return Array(numArgs).fill('value');
  }
  if (op === 'bayesupdate') {
    // bayesupdate(<likelihood>, <prior>): both arg positions are
    // measure-shaped at the consumption-side (likelihoods are
    // density objects classified as measures-of-real for typeinfer
    // purposes; priors are measures). Lifting both as 'measure'
    // hoists inline likelihoodof(...) / inline measure expressions
    // into anon bindings so classifyBayesupdate (derivations.ts)
    // sees self-refs at args[0] (the L ref) and args[1] (the prior
    // ref), matching its required shape. Without this, restrict-
    // expanded forms with inline `likelihoodof(...)` at args[0]
    // failed to classify.
    return Array(numArgs).fill('measure');
  }
  if (op === 'fchain') {
    // fchain(f1, f2, ...): every positional arg is a function value.
    // Function-value lifting works the same as pushfwd's function arg
    // — inline `fn(...)` / `functionof(...)` get lifted to anon
    // bindings so the chain composition sees uniform refs.
    return Array(numArgs).fill('value');
  }
  if (op === 'jointchain' || op === 'kchain') {
    // jointchain(M, K1, K2, ...) / kchain(M, K1, K2, ...): every
    // positional arg is measure-typed (the first a base measure or
    // closed kernel; the rest non-nullary kernels). Lifting them as
    // measures hoists inline measure/kernel args to anon bindings
    // so classifyJointchain sees uniform refs (first-class kind;
    // the legacy inlineChainOps consumer is gone).
    return Array(numArgs).fill('measure');
  }
  if (SAMPLEABLE_DISTRIBUTIONS.has(op))           return Array(numArgs).fill('value');
  if (EVALUABLE_OPS.has(op))                      return Array(numArgs).fill('value');
  return null;
}

/**
 * True when an op accepts only value-typed kwargs (so the visitor
 * recurses into them without treating them as measure positions).
 * Scalar and multivariate distributions have value parameters (§08).
 * The two process constructors also take a measure-valued intensity.
 */
function opUsesValueKwargs(op: string) {
  return EVALUABLE_OPS.has(op) || (DISTRIBUTIONS.has(op)
    && op !== 'PoissonProcess' && op !== 'BinnedPoissonProcess');
}

// The binding `type` the analyzer would assign. Synthetic bindings take it
// too, so a lifted `bijection` reaches buildDerivations' bijection loop and a
// lifted `likelihoodof` is not reported as a fixed binding with no value.
const inferSyntheticType = require('./binding-type.ts').bindingTypeOf;

/**
 * Walk every binding's RHS AST, lifting non-trivial subexpressions
 * in measure-arg positions (and inline `draw(...)` in value-arg
 * positions) to fresh synthetic bindings. Returns a new bindings Map
 * containing the originals with their RHS rewritten in-place, plus
 * one entry per synthesized anonymous binding.
 *
 * The pass is idempotent: rerunning it on the output is a no-op
 * because every measure-arg position is already a bare Identifier
 * after the first pass.
 */
// Sentinel prefix for substitution-map keys that target Placeholder
// nodes (vs. Identifier nodes). When a callable's boundary kwarg is
// declared as `par = _par_`, the body uses a Placeholder named 'par';
// substituteIdents reads this prefix to distinguish placeholder
// substitutions from identifier substitutions of the same name.
const PLACEHOLDER_SUB_PREFIX = '@placeholder:';

// Square matrix ops whose ARGUMENT shape certifies the result is square, so
// the affine lifts can discover D from the argument when the op's own result
// type is %dynamic. ONLY genuinely shape-preserving ops belong here. NOT
// `transpose`/`adjoint`: those swap dims, so a `transpose([3,2])` is `[2,3]`.
// A square transpose still routes via a concrete-[D,D] inferredType instead.
const SHAPE_PRESERVING_SQUARE_OPS = new Set([
  'lower_cholesky', 'cholesky', 'inv']);

/**
 * Canonicalise no-kwargs functionof / kernelof to explicit-kwargs
 * form before any downstream consumer touches the AST or its
 * lowered IR.
 *
 * Per spec §04 sec:functionof: a single-argument functionof traces
 * its body's ancestor subgraph back to all parametric-phase leaves
 * (elementof bindings); those leaves become the inputs of the
 * reified callable. This pass realises that as an AST rewrite —
 * `f = functionof(body)` becomes `f = functionof(body, leaf=leaf, ...)`
 * for every elementof leaf found by transitive walk.
 *
 * One canonical place keeps three consumers in lockstep:
 *   1. lower._lowerReification    → reads the AST kwargs into ir.params.
 *   2. orchestrator.signatureOf   → reads ir.params verbatim.
 *   3. orchestrator.inlineOnce    → reads fnAst's KeywordArgs to build
 *                                   the substitution map.
 *
 * Before this pass existed, each of (2) and (3) had to re-derive the
 * implicit boundaries independently — see git history for the bugs
 * that came from the views drifting.
 *
 * Untouched cases:
 *   - functionof / kernelof with at least one boundary kwarg: the
 *     user has declared the signature; we don't bolt on extras.
 *   - fn(...): uses placeholder holes, not elementof refs, so the
 *     spec rule doesn't apply.
 *   - bindings without a parseable CallExpr AST.
 *   - bodies with no reachable elementof leaves (the function is
 *     truly parameterless; signatureOf still produces inputs:[]).
 *
 * Returns a fresh Map. The original bindings are not mutated; for
 * affected bindings, we deep-clone the node so the original AST stays
 * pristine for editor diagnostics and round-trip rendering.
 */
function canonicalizeImplicitBoundaries(bindings: any) {
  if (!bindings || bindings.size === 0) return bindings;
  const out: Map<string, any> = new Map(bindings);
  const refs = new Map<string, string[]>();

  for (const [name, b] of bindings) {
    if (!b.node || !b.node.value) continue;
    const promoted: string[] = [];
    const rewritten = _promoteReificationBoundaries(b.effectiveValue || b.node.value, bindings, promoted, refs);
    if (promoted.length === 0) continue;
    out.set(name, {
      ...b,
      // Mark the rewrite so downstream tooling (diagnostics, round-
      // trip) can distinguish it from a user-authored kwarg list.
      implicitBoundaries: promoted.slice(),
      ...(b.effectiveValue ? { effectiveValue: rewritten } : {}),
      node: { ...b.node, value: rewritten },
    });
  }
  return out;
}

// Rewrite every `functionof` / `kernelof` CallExpr in `node` that declares no
// boundary kwargs, promoting its reachable elementof leaves to explicit ones.
// Names promoted anywhere in the tree are appended to `promoted`; the node is
// returned unchanged (by identity) when nothing fired.
//
// The walk is not limited to the binding's TOP-LEVEL value: an INLINE
// reification (`likelihoodof(functionof(iid(m, 6)), t_obs)`) is lifted to its
// own anonymous binding only AFTER this pass, so a top-level-only rewrite left
// it with no inputs and every consumer — the likelihood's signature, and
// through it the viewer's profile plot — saw a parameterless callable.
function _promoteReificationBoundaries(node: any, bindings: any, promoted: string[],
    refs = new Map<string, string[]>()): any {
  if (node == null || typeof node !== 'object') return node;
  if (Array.isArray(node)) {
    let out: any[] | null = null;
    for (let i = 0; i < node.length; i++) {
      const r = _promoteReificationBoundaries(node[i], bindings, promoted, refs);
      if (r !== node[i]) (out || (out = node.slice()))[i] = r;
    }
    return out || node;
  }
  let out: any = node;
  let changed = false;
  for (const k in node) {
    // Source locations hold no reification, and every node carries one.
    if (k === 'loc') continue;
    const r = _promoteReificationBoundaries(node[k], bindings, promoted, refs);
    if (r !== node[k]) {
      if (!changed) { out = { ...node }; changed = true; }
      out[k] = r;
    }
  }
  // Only the `functionof` / `kernelof` spellings take implicit boundaries.
  // `fn(...)` uses placeholder holes, so the §04 rule does not apply to it.
  const calleeName = out.type === 'CallExpr' && out.callee
    && out.callee.type === 'Identifier' ? out.callee.name : null;
  if (calleeName !== 'functionof' && calleeName !== 'kernelof') return out;
  const args = out.args || [];
  if (args.length === 0) return out;
  // Already has explicit boundary kwargs → don't auto-promote.
  if (args.slice(1).some((a: any) => a && a.type === 'KeywordArg')) return out;
  const bodyAst = args[0];
  if (!bodyAst) return out;
  const leaves = bfsImplicitElementofLeavesAst(bodyAst, bindings, refs);
  if (leaves.length === 0) return out;
  // Synthesize KeywordArgs for each parametric leaf. Both surface
  // name and value Identifier are the leaf's own binding name —
  // body refs to that name resolve normally through self-scope,
  // and the boundary kwarg's surface name matches the spec's
  // "leaf nodes become the inputs of the reified callable" wording.
  const newKwargs = leaves.map((leafName: any) => ({
    type: 'KeywordArg',
    name: leafName,
    value: { type: 'Identifier', name: leafName, loc: bodyAst.loc || null },
    loc: bodyAst.loc || null,
  }));
  for (const leafName of leaves) promoted.push(leafName);
  return { ...out, orderedInputs: false, autoInputs: true, args: [args[0], ...newKwargs] };
}

/**
 * BFS the AST `bodyAst` through binding refs, collecting parametric-
 * phase elementof leaves in visit order. Same traversal shape as
 * signatureOf used to do internally; centralised here so the
 * canonicalize pass is the single source of truth.
 */
function bfsImplicitElementofLeavesAst(bodyAst: any, bindings: any, refs = new Map<string, string[]>()) {
  const seen = new Set();
  const leaves: any[] = [];
  const queue: any[] = [];
  collectIds(bodyAst, queue);
  for (let i = 0; i < queue.length; i++) {
    const name = queue[i];
    if (seen.has(name)) continue;
    seen.add(name);
    const b = bindings.get(name);
    if (!b) continue;
    if (b.type === 'input' && b.phase === 'parametric') {
      leaves.push(name);
      continue;
    }
    if (b.phase === 'fixed') continue;  // closed over per spec
    // The order of inputs belongs to this BFS. Only the direct edges of
    // each binding are independent of which reification reached it.
    if (!b.node?.value) continue;
    let ids = refs.get(name);
    if (!ids) {
      ids = [];
      collectIds(b.node.value, ids);
      refs.set(name, ids);
    }
    for (const id of ids) queue.push(id);
  }
  return leaves;
  function collectIds(node: any, into: any[]) {
    if (node == null || typeof node !== 'object') return;
    if (Array.isArray(node)) { for (const c of node) collectIds(c, into); return; }
    if (node.type === 'NumberLiteral' || node.type === 'StringLiteral' || node.type === 'BoolLiteral') return;
    if (node.type === 'Identifier') into.push(node.name);
    if (node.type === 'FieldAccess' && node.object?.name === 'self') into.push(node.field);
    for (const k in node) if (k !== 'loc') collectIds(node[k], into);
  }
}

// =====================================================================
// C5: Broadcast-of-broadcast fusion (engine-concepts §05)
// =====================================================================
// Collapse `broadcast(K, outer…)` where K is a binding whose IR is
// `functionof(broadcast(<bareDist>, p₁,…), kw)` (after peeling an
// optional `lawof`) and each inner arg pᵢ is EXACTLY the i-th kernel
// parameter (1:1 match, no closed-over refs).  Rewrites to
// `broadcast(<bareDist>, outer…)` so it routes through the C2/C3
// multi-axis kernel-broadcast executor rather than the composite path.
//
// Fires ONLY on the clean 1:1 case.  Any partial or closed-over
// inner arg leaves the call untouched (composite executor handles it).
function tryFuseBroadcastOfBroadcast(callIR: any, bindings: Map<string, any>): any {
  if (!callIR || callIR.op !== 'broadcast') return null;
  const head = callIR.args && callIR.args[0];
  if (!head || head.kind !== 'ref') return null;
  const kb = bindings.get(head.name);
  if (!kb || !kb.ir || kb.ir.op !== 'functionof') return null;
  let body = kb.ir.body;
  if (body && body.op === 'lawof') body = body.args && body.args[0];
  if (!body || body.op !== 'broadcast') return null;
  const innerHead = body.args && body.args[0];
  // innerHead must be a bare-distribution ref (not a user binding, not a
  // %local-namespace placeholder — a bare distribution head is never local).
  if (!innerHead || innerHead.kind !== 'ref' || bindings.has(innerHead.name)
      || innerHead.ns === '%local') return null;
  const params: any[] = kb.ir.params || [];
  const innerArgs: any[] = body.args ? body.args.slice(1) : [];
  // innerArgs must be exactly the params, in order, as %local refs.
  if (innerArgs.length !== params.length || params.length === 0) return null;
  for (let i = 0; i < params.length; i++) {
    const a = innerArgs[i];
    if (!a || a.kind !== 'ref' || a.name !== params[i]) return null;
  }
  const outerArgs = callIR.args.slice(1);
  // broadcast(Dist) with no data axes is degenerate; don't fuse to it.
  if (outerArgs.length === 0) return null;
  return { kind: 'call', op: 'broadcast', loc: callIR.loc,
    args: [innerHead, ...outerArgs] };
}

// Natural-parameter inputs of the families exponential tilting recognizes.
const EXPONENTIAL_TILT_PARAMS: Record<string, string[]> = {
  Normal: ['mu', 'sigma'], Gamma: ['shape', 'rate'], Exponential: ['rate'],
  ChiSquared: ['k'], Bernoulli: ['p'], Binomial: ['n', 'p'],
  Poisson: ['rate'], MvNormal: ['mu', 'cov'],
  Geometric: ['p'], NegativeBinomial: ['alpha', 'beta'], NegativeBinomial2: ['mu', 'psi'],
};

function liftInlineSubexpressions(bindings: any, onDeferredCall?: () => void) {
  // Canonicalise implicit-boundary functionof / kernelof first.
  // After this, the lifted IR carries explicit ir.params, so every
  // downstream consumer (signatureOf, inlineOnce, _lowerReification)
  // sees a uniform shape regardless of whether the user wrote
  // explicit kwargs.
  bindings = canonicalizeImplicitBoundaries(bindings);
  const out: Map<string, any> = new Map(bindings);
  // Preserve constructor parameters only during this lift pass, before the
  // in-place affine lowering removes the MvNormal constructor spelling.
  const measureConstructors = new WeakMap<object, any>();
  const lawUses = new Set<any>();
  // Match a substituted argument only to the closure that received it.
  // A later lawof of the result must capture that caller's draws again.
  const argumentScope = new WeakMap<object, Set<object>>();
  const bindingScope = new WeakMap<object, object>();
  let exponentialTiltRevision = 0;
  let counter = 0;
  function freshName() {
    let n: string;
    do { n = '__anon' + (counter++); } while (out.has(n));
    return n;
  }
  // Phase 5.1 Session 5e — separate name families for the synthetic
  // bijection-binding and iid-base-binding produced by the MvNormal
  // lowering helper. Counter is shared so collisions across families
  // are structurally impossible.
  function freshBijName() {
    let n: string;
    do { n = '__bij' + (counter++); } while (out.has(n));
    return n;
  }
  function freshIidName() {
    let n: string;
    do { n = '__iid' + (counter++); } while (out.has(n));
    return n;
  }
  // Factors must not renumber the existing RNG-bearing synthetic bindings.
  let choleskyCounter = 0;
  function freshCholeskyName() {
    let n: string;
    do { n = '__chol' + (choleskyCounter++); } while (out.has(n));
    return n;
  }
  // Module-name set hoisted up here (it was previously built after
  // the binding loop) so `inlineMvNormalLift` can call `lowerExpr`
  // on the synthetic-binding's muIR / covIR with the same
  // lower-context the post-pass uses. Module-typed bindings are
  // entered into `out` at the top of this function via the spread
  // from `bindings`; they aren't created by lift itself.
  const moduleNames = new Set<string>();
  for (const [bname, b] of out) {
    if (b && b.type === 'module') moduleNames.add(bname);
  }
  // All binding names (mirrors pir.lowerToModule): `_lowerReification`
  // consults this to tell a real-node boundary cut (body refs stay
  // `self`) from a pure formal (placeholder semantics). `out` already
  // holds every user binding at this point; lift-synthesized anons are
  // never boundary-kwarg names.
  const bindingNames = new Set<string>(out.keys());
  const moduleDistributions = require('./standard-modules.ts').moduleDistributionsOf(out);
  const liftLowerCtx = { localScope: null, moduleNames, bindingNames, moduleDistributions };
  let specializingCallback = false;
  function makeIdent(name: string, loc: any) {
    return { type: 'Identifier', name, loc: loc || null };
  }
  // A synthetic binding for a shared call argument. Its own counter keeps the
  // `__anon` numbering of every other lifted subexpression unchanged.
  let sharedCounter = 0;
  const sharedArgNames = new Map<string, string>();
  function freshSharedName() {
    let n;
    do { n = '__arg' + (sharedCounter++); } while (out.has(n) || bindings.has(n));
    return n;
  }

  // How often each substitution key of `sub` is read in `asts`: an
  // identifier, or a placeholder under its sentinel key. A nested
  // reification that rebinds the name hides it below.
  function _readCounts(asts: any[], sub: any): Map<string, number> {
    const counts = new Map<string, number>();
    const walk = (node: any, hidden: Set<string>) => {
      if (node == null || typeof node !== 'object') return;
      if (Array.isArray(node)) { node.forEach((c: any) => walk(c, hidden)); return; }
      const key = node.type === 'Identifier' ? node.name
        : node.type === 'Placeholder' ? PLACEHOLDER_SUB_PREFIX + node.name : null;
      if (key != null && key in sub && !hidden.has(key)) { counts.set(key, (counts.get(key) || 0) + 1); return; }
      const inner = _reificationBoundaryNames(node);
      let scope = hidden;
      if (inner) {
        scope = new Set(hidden);
        for (const nm of inner.identifiers) scope.add(nm);
        for (const nm of inner.placeholders) scope.add(PLACEHOLDER_SUB_PREFIX + nm);
      }
      for (const k in node) if (k !== 'loc') walk(node[k], scope);
    };
    for (const a of asts) walk(a, new Set());
    return counts;
  }

  // A literal, a constant, a set name or a name: a copy evaluates nothing
  // twice. A negated number lowers to a literal too.
  function _isLeafAst(ast: any): boolean {
    if (!ast) return true;
    if (['NumberLiteral', 'StringLiteral', 'BoolLiteral', 'ConstantRef', 'SetRef', 'Identifier',
      'Placeholder', 'Hole'].includes(ast.type)) return true;
    return ast.type === 'UnaryExpr' && ast.op === '-' && ast.operand?.type === 'NumberLiteral';
  }

  // Does `ast` read only module bindings? A placeholder, a hole, an input
  // leaf (`elementof`, the inputs of a reified function) or a name with no
  // module binding (a function's own input) is an input of an enclosing
  // function, which a module-scope binding cannot read.
  function _isClosedAst(ast: any): boolean {
    let closed = true;
    const walk = (node: any, hidden: Set<string>) => {
      if (!closed || node == null || typeof node !== 'object') return;
      if (Array.isArray(node)) { node.forEach((c: any) => walk(c, hidden)); return; }
      if (node.type === 'Placeholder' || node.type === 'Hole') { if (!hidden.has(node.name)) closed = false; return; }
      if (node.type === 'Identifier') {
        if (hidden.has(node.name)) return;
        const b = out.get(node.name) || bindings.get(node.name);
        if (b ? (b.type === 'elementof' || b.type === 'external') : !ALL_KNOWN.has(node.name)) closed = false;
        return;
      }
      if (node.type === 'KeywordArg') { walk(node.value, hidden); return; }
      if (node.type === 'FieldAccess') { walk(node.object, hidden); return; }
      if (node.type === 'CallExpr' && node.callee?.type === 'Identifier') {
        const inner = _reificationBoundaryNames(node);
        const scope = inner ? new Set([...hidden, ...inner.identifiers, ...inner.placeholders]) : hidden;
        (node.args || []).forEach((a: any) => walk(a, scope));
        return;
      }
      for (const k in node) if (k !== 'loc') walk(node[k], hidden);
    };
    walk(ast, new Set());
    return closed;
  }

  function makeSyntheticBinding(name: string, ast: any) {
    const constructor = measureConstructors.get(ast);
    return {
      name,
      names: [name],
      line: ast.loc && ast.loc.start ? ast.loc.start.line : -1,
      rhs: '',
      type: inferSyntheticType(ast),
      deps: constructor ? Array.from(collectSelfRefs(lowerExpr(constructor, liftLowerCtx))) : [],
      callDeps: [],
      node: { value: ast, names: [makeIdent(name, ast.loc)], loc: ast.loc, type: 'AssignStatement' },
      nameLoc: ast.loc,
      synthetic: true,
    };
  }

  // The value classifier routes a computed array by its inferred type, and a
  // hoisted array operand otherwise has none.
  function typedArrayBinding(name: string, ast: any) {
    const binding: any = makeSyntheticBinding(name, ast);
    const type = __knownAstType(ast);
    if (type) binding.inferredType = type;
    return binding;
  }

  // Metricsum-lift counter state + helpers. Declared at the top of the
  // function scope so the binding loop's first call into inlineUser
  // Call → inlineMetricsumLift → freshGDownName doesn't hit a TDZ
  // violation on `gDownCounter`. (Function declarations hoist; `let`
  // bindings do not — they enter scope at their textual position.)
  let gDownCounter = 0;
  function freshGDownName() {
    let n: string;
    do { n = '__g_down_' + (gDownCounter++); } while (out.has(n));
    return n;
  }
  let lowerInternalAxisCounter = 0;
  function freshLowerInternalAxisName() {
    return '__ms_lo_' + (lowerInternalAxisCounter++);
  }
  let upperOutputAxisCounter = 0;
  function freshUpperOutputAxisName() {
    return '__ms_up_' + (upperOutputAxisCounter++);
  }
  // Mixed-variance pre-mix cascade names (one per cascade step in
  // Form-B metricsum lift; engine-concepts §23). Distinct counter from
  // freshGDownName / freshName so multiple metricsum calls in the same
  // module produce non-overlapping mixed names without polluting the
  // generic anon namespace.
  let mixedCounter = 0;
  function freshMixedName() {
    let n: string;
    do { n = '__ms_mixed_' + (mixedCounter++); } while (out.has(n));
    return n;
  }
  // Output-raise cascade names (one per lower-variance output axis).
  let raisedCounter = 0;
  function freshRaisedName() {
    let n: string;
    do { n = '__ms_raised_' + (raisedCounter++); } while (out.has(n));
    return n;
  }
  // Hoisted composed tensor bases (`(p1 + p2)[.mu_]`) — the cascade keys
  // on a name, so a non-Identifier base needs one.
  let msBaseCounter = 0;
  function freshMsBaseName() {
    let n: string;
    do { n = '__ms_base_' + (msBaseCounter++); } while (out.has(n));
    return n;
  }
  // Hidden binding for the main aggregate when a raise cascade follows
  // (so the user's RHS gets redirected to the final raise step).
  let mainCounter = 0;
  function freshMainName() {
    let n: string;
    do { n = '__ms_main_' + (mainCounter++); } while (out.has(n));
    return n;
  }
  function makeAxisRef(name: string, loc: any) {
    // Bare AxisRef — variance marker stripped. AST shape mirrors the
    // ast.AxisRef ctor (variance is omitted when undefined, so we
    // never emit `variance: undefined` keys).
    return { type: 'AxisRef', name, loc: loc || null };
  }

  // Deep-clone each binding's RHS before walking so the lift's
  // mutations stay local; the caller's bindings map is untouched.
  // We lift TWO ASTs per binding when present:
  //   - node.value      (the user-written RHS; preserved by the
  //                      analyzer for round-trip and source-located
  //                      diagnostics)
  //   - effectiveValue  (the analyzer's rewriter-resolved canonical
  //                      RHS; for a disintegration delegate it's
  //                      the delegate target's RHS, for a synthesized
  //                      disintegration it's the synthesized rewrite,
  //                      otherwise undefined)
  // classifyDerivation reads effectiveValue when present, so it
  // needs the lifted shape too.
  for (const [name, binding] of bindings) {
    if (!binding.node || !binding.node.value) continue;
    const tiltRevision = exponentialTiltRevision;
    let cloned = cloneAst(binding.node.value);
    cloned = inlineUserCall(cloned);
    visit(cloned);
    // Re-run user-call inlining after visit(): visit() lifts each
    // positional arg to a named anonymous binding, exposing further
    // inlinable user calls. inlineUserCall is idempotent when no
    // further rewrite applies, so this is a no-op otherwise.
    cloned = inlineUserCall(cloned);
    let effLifted = binding.effectiveValue;
    if (effLifted) {
      effLifted = cloneAst(effLifted);
      effLifted = inlineUserCall(effLifted);
      visit(effLifted);
      effLifted = inlineUserCall(effLifted);
    }
    // Refresh binding.type from the rewritten AST head. Rewrites that
    // change the head (e.g. pushfwd → lawof, jointchain → joint) need
    // the binding type to follow, so the classifier's special-type
    // branches (binding.type === 'lawof' / 'draw' / …) still fire.
    // Only narrow from the generic 'call' type — bindings the analyzer
    // already classified as a specific type stay as-is.
    let newType = binding.type;
    if (binding.type === 'call') {
      const rewrittenType = inferSyntheticType(cloned);
      if (rewrittenType !== 'call') newType = rewrittenType;
    }
    out.set(name, {
      ...binding,
      type: newType,
      phase: exponentialTiltRevision ? out.get(name)?.phase : binding.phase,
      node: { ...binding.node, value: cloned },
      effectiveValue: effLifted,
    });
    if (exponentialTiltRevision !== tiltRevision) {
      // Expanding a named weight exposes its captured value dependencies.
      // Its callable was fixed, but the resulting constructor may depend on
      // elementof/draw nodes; subsequent reification must see that boundary.
      const { collectDeps, computePhases } = require('./analyzer.ts');
      const { collectSelfRefs } = require('./ir-shared.ts');
      const defined = new Set(out.keys());
      for (const [n, b] of out) {
        if (n !== name && !b.synthetic) continue;
        const value = b.effectiveValue || b.node?.value;
        const deps = collectDeps(measureConstructors.get(value) || value, defined);
        if (b.__mvnormalLowering) {
          for (const ir of [b.__mvnormalLowering.muIR, b.__mvnormalLowering.covIR]) {
            for (const dep of collectSelfRefs(ir)) { deps.deps.add(dep); deps.bodyDeps.add(dep); }
          }
        }
        out.set(n, { ...b, ...Object.fromEntries(Object.entries(deps)
          .map(([k, v]: any) => [k, Array.from(v).filter(x => x !== n)])) });
      }
      const affected = new Set([name]);
      let changed = true;
      while (changed) {
        changed = false;
        for (const [n, b] of out) {
          if (!affected.has(n) && b.deps?.some((dep: string) => affected.has(dep))) {
            affected.add(n); changed = true;
          }
        }
      }
      const phases = computePhases(out);
      for (const [n, phase] of phases) {
        if (out.get(n)?.synthetic || affected.has(n)) out.set(n, { ...out.get(n), phase });
      }
    }
  }

  // §04: apply kernel boundaries before a draw captures its own law.
  // The lifted graph already has one binding per measure. Reuse an inner
  // law as a measure instead of recursively re-lifting its captured draws.
  // A copied closure can reference a law whose draw was lifted later.
  // Capture the dependency before copying the consumer's trace.
  function resolveLawUse(ref: any) {
    if (lawUses.delete(ref)) ref.name = copyComponentLaws(ref).name;
  }
  for (const ref of lawUses) resolveLawUse(ref);

  // Post-pass: cache the lowered IR alongside the AST on every binding
  // (including the synthesized anonymous bindings inserted during the
  // user-call / chain-op inlining loop). Classifiers and other
  // downstream passes read this rather than re-lowering on every
  // call. The IR comes from the *effective* AST when the analyzer's
  // rewriter set one (disintegration delegates and synthesized plans),
  // otherwise from the literal RHS — same precedence the classifier
  // used to compute on demand.
  //
  // The lowerExpr call must see `moduleNames` so `mod.X` lowers to
  // `(%ref mod X)` per spec §11 (not to `get_field`). After
  // re-lowering we run alias-resolution on the `.ir` fields so
  // `breit_wigner = hepphys.X` style aliases canonicalise (the
  // analyzer's earlier alias-resolution pass operated on `.rhs` of
  // loweredModule; lift's re-lower bypasses that, so we run the
  // same canonicalisation on `.ir` here to keep the two views in
  // lockstep).
  // moduleNames + liftLowerCtx are hoisted to the top of this function
  // (Phase 5.1 Session 5e) so the inlineMvNormalLift helper can lower
  // muIR / covIR with the same lower-context. The post-pass below
  // continues to use them unchanged.
  for (const [name, b] of out) {
    if (!b || !b.node || !b.node.value) continue;
    let ir = null;
    try { ir = lowerExpr(b.effectiveValue || b.node.value, liftLowerCtx); } catch (_) { ir = null; }
    if (ir?.op === 'Dirac') {
      if (ir.kwargs?.value) ir.kwargs.value = foldPoint(ir.kwargs.value);
      else if (ir.args?.length === 1) ir.args[0] = foldPoint(ir.args[0]);
    }
    const appliedLaw = ir?.op === 'lawof' && bindingScope.has(b.node.value);
    out.set(name, appliedLaw ? { ...b, ir, appliedLaw } : { ...b, ir });
  }
  const { resolveAliasesOnBindings } = require('./alias-resolution.ts');
  resolveAliasesOnBindings(out, 'ir');
  // C5 fusion pass: collapse broadcast(K, outer…) where K is a
  // functionof whose body is broadcast(<bareDist>, params…) and every
  // inner arg is exactly the matching kernel param (1:1, in order).
  // Runs after alias-resolution so K refs are fully resolved.
  for (const [, b] of out) {
    if (!b || !b.ir) continue;
    const fused = tryFuseBroadcastOfBroadcast(b.ir, out);
    if (fused) b.ir = fused;
  }
  // Rewrite the state half of a composite `rand` to the value-domain
  // `rand_succ` successor (engine-concepts §11). After the IR-cache
  // loop + alias-resolution, so every `b.ir` and inner-measure ref resolves.
  rewriteCompositeRandSucc(out);
  return out;

  // §06: decide whether the slope cancels before rounding its coefficients
  // to binary floats. Sampling and scoring must use the same constant point.
  function foldPoint(value: any): any {
    if (value.kernelInput) return value;
    if (value.op === 'vector') return { ...value, args: value.args.map(foldPoint) };
    if (!['add', 'sub', 'mul', 'divide', 'neg'].includes(value.op)) return value;
    const param = '%point';
    const inputs: any[] = [];
    const symbolic = require('./ir-walk.ts').mapIR(value, (n: any) => {
      if (!n?.kernelInput) return n;
      inputs.push(n);
      return { kind: 'ref', ns: '%local', name: param };
    });
    const domains = ['reals', 'posreals', 'nonnegreals', 'unitinterval', 'nontrivialInterval', 'interval', 'singleton'];
    if (inputs.length < 2 || inputs.some(n => !domains.includes(n.kernelInput.domain)
        || n.kernelInput.name !== inputs[0].kernelInput.name
        || !require('./typeinfer.ts').irStructuralEq(n, inputs[0]))) return value;
    const { polynomialCoefficients, decimalWeight, fixedAffine } = require('./weight-breakpoints.ts');
    const coeff = polynomialCoefficients(symbolic, param);
    if (coeff?.length !== 2) return value;
    const slope = decimalWeight(coeff[1], param, 0), offset = decimalWeight(coeff[0], param, 0);
    if (!Number.isFinite(slope) || !Number.isFinite(offset)) return value;
    const constant = { kind: 'lit', value: offset, numType: 'real', loc: value.loc };
    if (slope === 0) return constant;
    // The converse matters too: a nonzero decimal slope may round away.
    if (fixedAffine(symbolic, param)?.scale !== 0) return value;
    const term = { kind: 'call', op: 'mul', args: [{ ...constant, value: slope }, inputs[0]] };
    return { kind: 'call', op: 'add', args: [term, constant], loc: value.loc };
  }

  function cloneAst(node: any): any {
    if (node == null || typeof node !== 'object') return node;
    if (Array.isArray(node)) return node.map(cloneAst);
    const copy: Record<string, any> = {};
    // Source spans are immutable and carry no substitution scope.
    for (const k in node) copy[k] = k === 'loc' ? node[k] : cloneAst(node[k]);
    // A composite argument can itself contain inputs of enclosing calls.
    const scope = argumentScope.get(node);
    if (scope) argumentScope.set(copy, scope);
    const law = bindingScope.get(node);
    if (law) bindingScope.set(copy, law);
    return copy;
  }

  // -- Visitor ----------------------------------------------------------
  // visit() walks INTO a node, lifting children if needed. The lift
  // helpers (liftMeasure / liftValue / liftMeasureOrValue) are mutually
  // recursive with visit() through their internal `visit(astArg)` call
  // — that's how deep nesting flattens out one anon at a time.

  // §04: a deterministic function of kernel inputs contributes a point at
  // the supplied value. Retain the argument domains on its expression.
  function reifyComponents(value: any) {
    function parameterOnly(node: any, includeFixed = false) {
      let parameter = false;
      function fixed(ast: any): boolean {
        if (argumentScope.has(ast)) {
          parameter = true;
          return true;
        }
        if (!ast || typeof ast !== 'object') return true;
        if (ast.type === 'Identifier') return out.get(ast.name)?.phase === 'fixed';
        if (ast.type === 'CallExpr') {
          return !['draw', 'record', 'lawof'].includes(ast.callee?.name) && ast.args.every(fixed);
        }
        return Object.keys(ast).every(k => k === 'loc' || fixed(ast[k]));
      }
      return fixed(node) && (parameter || includeFixed);
    }
    function component(arg: any, includeFixed = false) {
      // A named record may already have lifted the input expression.
      const binding = arg?.type === 'Identifier' && out.get(arg.name);
      const lifted = binding?.node?.value;
      const input = argumentScope.has(arg) || !lifted ? arg : lifted;
      if (!parameterOnly(input, includeFixed)) {
        if (!binding || bindingScope.has(binding)) reifyComponents(input);
        return arg;
      }
      const loc = input.loc;
      const law = { type: 'CallExpr', callee: makeIdent('Dirac', loc), args: [input], loc };
      return liftValue({ type: 'CallExpr', callee: makeIdent('draw', loc), args: [law], loc });
    }
    if (value?.callee?.name === 'record') {
      for (const field of value.args) field.value = component(field.value);
    } else if (value?.type === 'ArrayLiteral' || value?.type === 'TupleLiteral') {
      value.elements = value.elements.map((element: any) => {
        const part = component(element, true);
        return ['IndexExpr', 'FieldAccess'].includes(part?.type) ? liftMeasure(part) : part;
      });
    }
  }

  function visit(astNode: any) {
    if (!astNode) return;
    if (astNode.type === 'IndexExpr') {
      // §05 Postfix permits calls in both the indexed object and its indices.
      // Lift them before lowering so substituted callable inputs do not leave
      // unresolved named calls in the worker's numeric expression.
      astNode.object = liftValue(astNode.object);
      astNode.indices = astNode.indices.map((index: any) => liftValue(index));
      return;
    }
    if (astNode.type === 'FieldAccess') {
      // A record-producing call can occur beneath a field read, including
      // calls introduced by substitution inside a scan's local scope.
      astNode.object = liftValue(astNode.object);
      return;
    }
    if (astNode.type === 'BinaryExpr') {
      astNode.left  = liftValue(astNode.left);
      astNode.right = liftValue(astNode.right);
      return;
    }
    if (astNode.type === 'UnaryExpr') {
      astNode.operand = liftValue(astNode.operand);
      return;
    }
    if (astNode.type === 'ArrayLiteral' || astNode.type === 'TupleLiteral') {
      // Per spec §03 arrays/tuples hold values, so each element is
      // value-typed; liftValue knows to lift inline `draw(...)` calls
      // to anonymous variate bindings while leaving literals and
      // arithmetic in place. Lifting here means the classifier can
      // recognise an array of variate refs and emit a tuple-shaped
      // measure for plotting.
      const elems = astNode.elements || [];
      for (let i = 0; i < elems.length; i++) {
        elems[i] = liftValue(elems[i]);
      }
      return;
    }
    if (astNode.type !== 'CallExpr') return;
    if (!astNode.callee || astNode.callee.type !== 'Identifier') return;

    // §04: a boundary is a value inside the callable. Its law is a point
    // mass even when the caller supplied a stochastic expression.
    if (astNode.callee.name === 'lawof') {
      let value = astNode.args[0];
      while (value?.type === 'Identifier' && !argumentScope.has(value)) {
        const alias = out.get(value.name);
        if (!bindingScope.has(alias)) break;
        value = alias.node.value;
        // A draw from a boundary's point mass is the same input again.
        if (value?.callee?.name === 'draw') {
          const source = out.get(resolveCallableAlias(value.args[0].name, out));
          const point = source?.node?.value;
          if (point?.callee?.name !== 'Dirac' || bindingScope.get(source) !== bindingScope.get(alias)) break;
          value = point.args[0];
        }
      }
      const scope = bindingScope.get(astNode);
      if (scope ? argumentScope.get(value)?.has(scope) : argumentScope.has(value)) {
        astNode.callee = makeIdent('Dirac', astNode.loc);
        astNode.args[0] = cloneAst(value);
      } else reifyComponents(value);
    }
    const op = astNode.callee.name;
    const numArgs = astNode.args ? astNode.args.length : 0;
    // Bind each written hole before inlining can copy, reorder or drop
    // an argument. Nested functions number their own inputs.
    if (op === 'fn' && (astNode.builtin || !bindingNames.has('fn')) && astNode.holeCount == null) {
      astNode.holeCount = countHoles(astNode.args[0], true);
    }
    const sig = argSignature(op, numArgs);

    // A measure-valued ifelse with an inline condition (`ifelse(x > 0.0, A,
    // B)`): hoist the condition to its own binding, the spelling
    // `c = x > 0.0; ifelse(c, A, B)` whose selector the classifier reads. A
    // value-valued ifelse and a condition holding a hole stay in place.
    if (op === 'ifelse' && numArgs === 3) {
      const cond = astNode.args[0];
      if (cond && cond.type !== 'Identifier' && cond.type !== 'KeywordArg'
          && !containsHoleOrPlaceholder(cond)
          && astNode.args.slice(1).every((b: any) => b && b.type !== 'KeywordArg'
            && __knownAstType(b)?.kind === 'measure')) {
        const name = freshName();
        out.set(name, makeSyntheticBinding(name, cond));
        astNode.args[0] = makeIdent(name, cond.loc);
      }
    }

    // record/joint/jointchain fields: each kwarg value gets lifted
    // to a synthetic binding so the classifier can read them as bare
    // refs. record/jointchain fields are values; joint fields are
    // measures. All pass through liftMeasure (= "lift any non-
    // trivial expression to an anon binding") — the value/measure
    // distinction lives at type inference, not at lifting.
    const isRecordLike = op === 'record' || op === 'joint'
                       || op === 'jointchain';

    if (astNode.args) {
      for (let i = 0; i < astNode.args.length; i++) {
        const a = astNode.args[i];
        if (a && a.type === 'KeywordArg') {
          if (op === 'joint')             a.value = liftJointComponent(a.value);
          // §03 record arrays keep their value shape after lifting, just
          // as a named array expression does before this pass.
          else if (isRecordLike)           a.value = liftMeasure(a.value,
            op === 'record' && __knownAstType(a.value)?.kind === 'array');
          else if (opUsesValueKwargs(op)) a.value = liftValue(a.value);
          // `broadcast(f, name=[lits or refs], …)` (kwarg form of the
          // surface broadcast surfaces, including dot-notation
          // f.(name=A, …)). Per spec §04 every kwarg value is a
          // collection; inline ArrayLiteral collection args block the
          // classifier (the lowered IR uses `vector(...)` which
          // ir-shared deliberately omits from EVALUABLE_OPS — see
          // below for the matching positional-args block). Hoist
          // those to anon bindings so the classifier sees bare refs.
          if (op === 'broadcast' && a.value
              && a.value.type === 'ArrayLiteral'
              && !containsHoleOrPlaceholder(a.value)) {
            const name = freshName();
            out.set(name, typedArrayBinding(name, a.value));
            a.value = makeIdent(name, a.value.loc);
          }
          continue;
        }
        // Composite rand uses a named measure for its draw/successor split.
        // Keep the existing inline leaf/iid realization; tilt needs this
        // hoist so its Lebesgue operand is never treated as a value to draw.
        const expected = op === 'rand' && i === 0 && a?.callee?.name === 'tilt'
          ? 'measure' : sig ? sig[i] : null;
        if      ((op === 'joint' || op === 'iid') && expected === 'measure') astNode.args[i] = liftJointComponent(a);
        else if (op === 'draw' && expected === 'measure') astNode.args[i] = liftLawUse(inlineUserCall(a));
        else if (expected === 'measure')          astNode.args[i] = liftMeasure(a, op === 'bayesupdate' && i === 1);
        else if (expected === 'value-or-measure') astNode.args[i] = liftMeasureOrValue(a);
        else                                      astNode.args[i] = liftValue(a);
        // `broadcast(f, [lit_or_ref, …], X, …)` and dot-call /
        // dotted-operator surfaces all lower through the same
        // `broadcast` CallExpr (parser.broadcastCall). When a non-head
        // positional arg is an inline ArrayLiteral (the Ref-wrap idiom
        // `[C]` or a literal collection `[1.0, 2.0, …]`) the lowered
        // IR carries it as `vector(<elems>)` — which is deliberately
        // omitted from `EVALUABLE_OPS` (stochastic-element arrays
        // keep the `kind:'array'` / `kind:'tuple'` classifier path).
        // Without lifting the array literal to its own anon binding,
        // the broadcast's `isEvaluable` recursion sees a non-
        // evaluable `vector(...)` arg and the classifier yields no
        // derivation for the parent binding. Hoist the array literal
        // so the broadcast's arg becomes a bare ref to an anon that
        // the classifier handles via the kind:'array' / kind:'tuple'
        // paths (see derivations.ts line 741+).
        //
        // i > 0 because args[0] is the callable (function / kernel /
        // distribution ref); inline ArrayLiteral there would be a
        // type error.
        if (op === 'broadcast' && i > 0 && astNode.args[i]
            && astNode.args[i].type === 'ArrayLiteral'
            && !containsHoleOrPlaceholder(astNode.args[i])) {
          const name = freshName();
          out.set(name, typedArrayBinding(name, astNode.args[i]));
          astNode.args[i] = makeIdent(name, astNode.args[i].loc);
        }
      }
    }
    if (astNode.kwargs && opUsesValueKwargs(op)) {
      for (const k in astNode.kwargs) astNode.kwargs[k] = liftValue(astNode.kwargs[k]);
    }
  }

  // True iff `astNode` (or a descendant) is a Hole (`_`) or Placeholder
  // (`_name_`). Lifting an expression containing such a marker into a
  // module-level anon binding would be invalid: holes / placeholders
  // are local to the enclosing fn / functionof / kernelof scope and
  // can't be referenced from outside it. The lifter therefore bails
  // on any expression carrying one. Common case: `fn(record(a = _,
  // b = 2 * _))` — without this guard, the record's kwarg lifting
  // would pull each hole-containing kwarg into a separate anon
  // binding and clear the function's parameter list.
  function containsHoleOrPlaceholder(astNode: any): boolean {
    if (!astNode || typeof astNode !== 'object') return false;
    if (astNode.type === 'Hole' || astNode.type === 'Placeholder') return true;
    for (const k of Object.keys(astNode)) {
      const c = astNode[k];
      if (Array.isArray(c)) {
        for (const x of c) if (containsHoleOrPlaceholder(x)) return true;
      } else if (c && typeof c === 'object' && k !== 'loc') {
        if (containsHoleOrPlaceholder(c)) return true;
      }
    }
    return false;
  }

  // True iff `astNode` is itself a `fn(...)` / `functionof(...)` /
  // `kernelof(...)` CallExpr — a CLOSED reifier by construction (parser
  // desugaring / the surface grammar): every Hole/Placeholder inside its
  // own subtree is one of ITS OWN formals, never an outer scope's.
  function isClosedReifierCall(astNode: any): boolean {
    return !!astNode && astNode.type === 'CallExpr' && astNode.callee
      && astNode.callee.type === 'Identifier'
      && (astNode.callee.name === 'fn'
          || astNode.callee.name === 'functionof'
          || astNode.callee.name === 'kernelof');
  }

  // `typed` keeps the operand's inferred type on the synthetic binding.
  // `buildLogPi` reads an inline `bayesupdate` prior's record fields from it
  // to bind a whole-record likelihood point; an untyped binding made it
  // project the adapter's field out of a bare draw (logPi -Infinity).
  function liftMeasure(astArg: any, typed = false) {
    if (!astArg) return astArg;
    const inlined = inlineUserCall(astArg);
    return finishLiftMeasure(inlined, typed ? __knownAstType(inlined) : undefined);
  }

  // Keep inline kernels visible to the fan-out lowering. Measure components
  // retain their domain so density evaluation can split a positional variate.
  function liftJointComponent(astArg: any) {
    if (!astArg) return astArg;
    astArg = inlineUserCall(astArg);
    if (astArg.type === 'CallExpr' && astArg.callee && astArg.callee.type === 'Identifier'
        && (astArg.callee.name === 'kernelof' || astArg.callee.name === 'functionof')) {
      visit(astArg);
      return astArg;
    }
    return liftLawUse(astArg, __knownAstType(astArg));
  }

  /** Give each use its own identifier for the post-substitution capture (§04). */
  function liftLawUse(astArg: any, inferredType?: any) {
    const ref = finishLiftMeasure(astArg, inferredType);
    if (ref.type !== 'Identifier') return ref;
    const use = { ...ref };
    lawUses.add(use);
    return use;
  }

  // §04: each draw, like each product component, uses a law independently.
  // Copy only the graph absorbed by lawof. Free constructor parameters keep
  // their original names, while repeated references inside one law stay shared.
  function copyComponentLaws(component: any): any {
    // lawof(draw(M)) = M for a fixed M. Peel that identity before copying:
    // a chain of reifications must not clone all its predecessors at each draw.
    // A stochastic M still needs its captured parameters marginalised.
    const bindingOf = (x: any) => x?.type === 'Identifier'
      ? out.get(resolveCallableAlias(x.name, out)) || bindings.get(x.name) : null;
    const valueOf = (x: any) => {
      const b = bindingOf(x);
      return b?.effectiveValue || b?.node?.value || x;
    };
    // The boundary belongs to the enclosing law, even when peeling reaches
    // a previously copied composite output with no scope of its own.
    const scopeOf = (law: any) => bindingScope.get(law) || bindingScope.get(bindingOf(law.args[0]));
    const outer = valueOf(component);
    const outerLaw = outer?.callee?.name === 'lawof';
    const seen = new Set();
    while (!seen.has(component)) {
      seen.add(component);
      const law = valueOf(component);
      if (law?.callee?.name !== 'lawof') break;
      const draw = valueOf(law.args[0]);
      if (draw?.callee?.name !== 'draw') break;
      // Anonymous measures do not have phase annotations until after lift.
      resolveLawUse(draw.args[0]);
      const source = bindingOf(draw.args[0]);
      if (source?.phase !== 'fixed' && source?.type !== 'lawof') break;
      component = draw.args[0];
    }
    const measures = new Map<string, any>();
    type Capture = { scope?: object, copies: Map<string, any>, inputs?: Set<string> };
    function copyCaptured(ast: any, law: Capture): any {
      resolveLawUse(ast);
      const { scope, copies } = law;
      if (!ast || typeof ast !== 'object') return ast;
      if (scope && argumentScope.get(ast)?.has(scope)) {
        law.inputs ??= new Set();
        for (const ref of collectSelfRefs(lowerExpr(ast, liftLowerCtx))) {
          law.inputs.add(resolveCallableAlias(ref, out));
        }
        return cloneAst(ast);
      }
      if (Array.isArray(ast)) return ast.map(a => copyCaptured(a, law));
      const ref = ast.type === 'Identifier' ? ast.name
        : ast.type === 'FieldAccess' && ast.object?.name === 'self' ? ast.field : null;
      if (ref) {
        if (copies.has(ref)) return copies.get(ref);
        const b = out.get(ref) || bindings.get(ref);
        const lowered = b?.effectiveValue || b?.node?.value;
        const rhs = measureConstructors.get(lowered) || lowered;
        // A previously captured kernel law still reads its caller. Copy those
        // references in the enclosing trace alongside the caller's other uses.
        const conditional = b?.type === 'lawof' && bindingOf(rhs?.args?.[0])?.lawInputs?.size;
        if (!rhs || (!conditional && (b.type === 'lawof' || b.phase === 'fixed')) || b.phase === 'parametric' || b.type === 'elementof'
            || ['functionof', 'kernelof', 'fn', 'module'].includes(b.type)) return ast;
        const fresh = freshName();
        const replacement = makeIdent(fresh, ast.loc);
        copies.set(ref, replacement);
        let body = inlineUserCall(copyCaptured(rhs, law));
        // A lifted draw already names its law. Visiting it again would
        // schedule another capture of the same trace.
        if (body?.callee?.name !== 'draw' || body.args[0]?.type !== 'Identifier') visit(body);
        body = inlineUserCall(body);
        const synth: any = makeSyntheticBinding(fresh, body);
        synth.phase = b.phase;
        synth.inferredType = b.inferredType;
        synth.closureOf = b.absorbedByLaw ? b.closureOf : ref;
        synth.absorbedByLaw = true;
        if (b.lawInputs) {
          synth.lawInputs = new Set(Array.from(b.lawInputs, (input: string) => copies.get(input)?.name ?? input));
        }
        synth.deps = Array.from(collectSelfRefs(lowerExpr(body, liftLowerCtx)));
        out.set(fresh, synth);
        return replacement;
      }
      const result: any = {};
      for (const key in ast) {
        result[key] = key === 'loc' ? ast[key] : copyCaptured(ast[key], law);
      }
      return result;
    }
    function measure(ast: any): any {
      resolveLawUse(ast);
      const name = ast?.type === 'Identifier' ? ast.name
        : ast?.type === 'FieldAccess' && ast.object?.name === 'self' ? ast.field : null;
      if (name) {
        if (measures.has(name)) return measures.get(name);
        measures.set(name, ast);
        const b = out.get(name) || bindings.get(name);
        const rhs = b?.effectiveValue || b?.node?.value;
        if (!rhs) return ast;
        const body = measure(rhs);
        if (body === rhs) return ast;
        if (body.type === 'Identifier') {
          measures.set(name, body);
          return body;
        }
        const fresh = freshName();
        const replacement = makeIdent(fresh, ast.loc);
        const synth: any = makeSyntheticBinding(fresh, body);
        synth.phase = b.phase;
        synth.inferredType = b.inferredType;
        synth.deps = Array.from(collectSelfRefs(lowerExpr(body, liftLowerCtx)));
        out.set(fresh, synth);
        measures.set(name, replacement);
        return replacement;
      }
      if (ast?.type !== 'CallExpr' || ast.callee?.type !== 'Identifier') return ast;
      const op = ast.callee.name;
      if (op === 'lawof') {
        // §04: each law under a measure operation has its own boundary. Only
        // the kernel's law stops at its arguments. An enclosing law absorbs them.
        // An ordinary outer law has an empty boundary. Peeling a draw must
        // not reinstate the inner kernel's boundary in its place.
        const scope = scopeOf(outerLaw ? outer : ast);
        const law: Capture = { scope, copies: new Map() };
        const value = copyCaptured(ast.args[0], law);
        // Use the fresh draw's conditional measure so sampling also reads
        // the caller's actual value.
        const draw = valueOf(value);
        if (law.inputs && draw?.callee?.name === 'draw') return draw.args[0];
        // Compound outputs retain their law. Stop the sampler's trace at
        // the same inputs that were excluded from the copy above.
        if (law.inputs?.size) bindingOf(value).lawInputs = law.inputs;
        const result = { ...ast, args: [value] };
        if (scope) bindingScope.set(result, scope);
        return result;
      }
      const sig = argSignature(op, ast.args?.length || 0);
      let changed = false;
      const args = (ast.args || []).map((arg: any, i: number) => {
        const named = arg.type === 'KeywordArg';
        if (!(named && op === 'joint') && sig?.[i] !== 'measure') return arg;
        const old = named ? arg.value : arg;
        const value = measure(old);
        changed ||= value !== old;
        return named ? { ...arg, value } : value;
      });
      return changed ? { ...ast, args } : ast;
    }
    return measure(component);
  }

  function finishLiftMeasure(astArg: any, inferredType?: any) {
    visit(astArg);
    if (astArg.type === 'Identifier') return astArg;
    // A weight callback and the transitions of a chain bind their
    // own placeholders. Only free markers block lifting the measure.
    const op = astArg.type === 'CallExpr' && astArg.callee?.name;
    if (['weighted', 'logweighted', 'jointchain', 'kchain'].includes(op)) {
      const chain = op === 'jointchain' || op === 'kchain';
      if (astArg.args.some((arg: any, i: number) =>
        !((chain ? i > 0 : i === 0) && isClosedReifierCall(arg)) && containsHoleOrPlaceholder(arg))) return astArg;
    } else if (containsHoleOrPlaceholder(astArg)) {
      return astArg;
    }
    const name = freshName();
    out.set(name, { ...makeSyntheticBinding(name, astArg), inferredType });
    return makeIdent(name, astArg.loc);
  }

  function liftValue(astArg: any) {
    if (!astArg) return astArg;
    astArg = inlineUserCall(astArg);
    visit(astArg);
    // Value-position calls that need their own measure derivation:
    //   - draw(...)        — needs a fresh sample step
    //   - totalmass(M)     — needs the integral of the expanded measure
    //   - logdensityof(M,x)— needs density.ts over M's expanded IR
    // Everything else (literals, identifiers, arithmetic) stays in
    // place for the IR evaluator.
    if (astArg.type === 'CallExpr' && astArg.callee
        && astArg.callee.type === 'Identifier'
        && (astArg.callee.name === 'draw'
            || astArg.callee.name === 'totalmass'
            || astArg.callee.name === 'logdensityof')) {
      if (containsHoleOrPlaceholder(astArg)) return astArg;
      const name = freshName();
      out.set(name, makeSyntheticBinding(name, astArg));
      return makeIdent(name, astArg.loc);
    }
    return astArg;
  }

  function liftMeasureOrValue(astArg: any) {
    // lawof's argument can be either; lift any non-trivial expression
    // for uniformity (visit recurses into it first to handle nested
    // measure-arg positions).
    if (!astArg) return astArg;
    astArg = inlineUserCall(astArg);
    visit(astArg);
    if (astArg.type === 'Identifier') return astArg;
    if (containsHoleOrPlaceholder(astArg)) return astArg;
    const name = freshName();
    out.set(name, makeSyntheticBinding(name, astArg));
    return makeIdent(name, astArg.loc);
  }

  // -- User-call inlining ----------------------------------------------
  //
  // When a binding's RHS or any sub-expression is a call to a
  // user-defined function/kernel (`a = f_a(par = beta1)`), we inline
  // the function's body with parameter refs substituted by the call's
  // arguments. The result replaces the original CallExpr node and
  // gets re-walked by the lift pass — so nested user calls,
  // measure-algebra inside the body, etc. all flatten out uniformly.
  //
  // Per spec §sec:functionof: `functionof(f(a, b), a=a, b=b) ≡ f`.
  // Our implementation realises this by AST-level beta reduction,
  // bottoming out on the function's body. Bodies are deep-cloned
  // per call site so different invocations don't share mutated trees.

  // Resolve object projections only after the callback's inputs have been
  // substituted. Earlier projection could cross a whole-tuple boundary.
  function inlineTupleProjection(ast: any): any {
    if (!specializingCallback || ast?.type !== 'IndexExpr' || ast.indices?.length !== 1) return ast;
    const index = ast.indices[0];
    if (index?.type !== 'NumberLiteral' || !Number.isInteger(index.value)) return ast;
    let tuple = ast.object;
    const seen = new Set<string>();
    while (tuple?.type === 'Identifier' && !seen.has(tuple.name)) {
      seen.add(tuple.name);
      const binding = out.get(tuple.name);
      tuple = binding?.effectiveValue || binding?.node?.value;
    }
    if (tuple?.type !== 'TupleLiteral' || index.value < 1 || index.value > tuple.elements.length) {
      return ast;
    }
    return cloneAst(tuple.elements[index.value - 1]);
  }

  function inlineUserCall(astArg: any) {
    // Iterate to a fixed point — inlined body might itself be (or
    // contain at its root) another user call (chained: f then g),
    // a jointchain that rewrites to a joint of further user calls,
    // a relabel that surfaces a record(...), an fchain that unrolls
    // to a tower of nested user calls, or a densityof that lowers
    // to exp(logdensityof(...)).
    let prev = null;
    while (astArg !== prev) {
      prev = astArg;
      astArg = inlineTupleProjection(astArg);
      astArg = inlineOnce(astArg);
      // jointchain/kchain are now a first-class derivation kind
      // (classifyJointchain + matJointchain + expandMeasureIR); the
      // legacy inlineChainOps AST rewrite has been retired.
      astArg = inlineRelabel(astArg);
      astArg = inlineFchain(astArg);
      astArg = inlineAppliedChain(astArg);
      astArg = inlineDensityof(astArg);
      astArg = inlineLikelihoodScore(astArg);
      astArg = inlineRecordLebesgue(astArg);
      astArg = inlineScalarLocscale(astArg);
      astArg = inlineIidTruncate(astArg);
      astArg = inlineCallbackParameters(astArg);
      // Recognize exponential-family laws before children are hoisted and
      // MvNormal loses its constructor head to the affine decomposition.
      astArg = inlineExponentialTilt(astArg);
      // pushfwd is now a first-class measure-op (classifyPushfwd +
      // matPushfwd in materialiser + density.walkPushfwd). The legacy
      // AST-rewrite to lawof(f(draw(M))) is no longer needed; sampling
      // and density both consult the proper pushfwd derivation
      // structure. Only the f-position lift remains — inline
      // fn / functionof shapes get hoisted to anon bindings so the
      // classifier sees a clean self-ref.
      // The explicit matrix-vector affine spelling `pushfwd(x -> L * x + b,
      // iid(…, D))` routes to the affine registry, per spec §06's
      // known-bijection list. Must run BEFORE inlinePushfwdLift, which
      // hoists the f-position functionof to an anon binding.
      astArg = inlinePushfwdAffineLift(astArg);
      astArg = inlinePushfwdLift(astArg);
      astArg = inlineBijectionLift(astArg);
      // Phase 5.1 Session 5e — lower MvNormal CallExpr to the
      // canonical pushfwd-of-iid decomposition (engine-concepts §22).
      // Emits two synthetic bindings (__bij_N + __iid_N) and rewrites
      // the MvNormal call in place to `pushfwd(__bij_N, __iid_N)`.
      // Gate: literal-ArrayLiteral mu + cov (or one-level refs to
      // ArrayLiteral bindings). Non-resolvable cases fall through to
      // the AST-preserved matMvNormal path.
      astArg = inlineMvNormalLift(astArg);
      // P3 — lower a surviving non-scalar `locscale(base, shift, scale)` to
      // the canonical affine-registry pushfwd (mirrors inlineMvNormalLift).
      // Scalar locscale uses inlineScalarLocscale before this route.
      astArg = inlineLocscaleAffineLift(astArg);
      // Metric-aware Einstein summation (spec §04 §sec:metricsum). The
      // surface shorthand `metric: result[output_indices] := expr`
      // desugars (in the parser) to `metricsum(metric, [output_axes], expr)`
      // with variance-marked axes (`.name^` / `.name_`). The lift pass
      // rewrites every metricsum() call to a sum-`aggregate(...)` with
      // metric / inv(metric) factor insertions per the spec lowering
      // ("Each `_` axis name in `expr` becomes an `inv(metric)`
      // contraction; each `_` output axis becomes a `metric` contraction
      // after the sum, raising the result to all-upper canonical
      // storage"). After this pass the IR contains no `metricsum`
      // nodes — only the aggregate the rest of the engine already
      // handles.
      astArg = inlineMetricsumLift(astArg);
      astArg = inlineFilterLift(astArg);
      astArg = inlineLikelihoodofLift(astArg);
      astArg = inlineBroadcasted(astArg);
      astArg = inlineBroadcastKernelLift(astArg);
      astArg = inlineTableKernelArguments(astArg);
      astArg = inlineNoCollectionBroadcast(astArg);
      astArg = inlineCollectionMeasureOpBroadcast(astArg);
    }
    return astArg;
  }

  // §04: a broadcast iterates its collection operands and holds the rest
  // constant, so `weighted.(w, M)` with w an array is the kernel broadcast
  // whose kernel at position i is weighted(w_i, M). Build that kernel — one
  // input per collection operand, the constant operands inside unchanged — the
  // way dotted locscale over array shift/scale already does, and broadcast it.
  function inlineCollectionMeasureOpBroadcast(astArg: any) {
    if (!astArg || astArg.type !== 'CallExpr' || astArg.callee?.type !== 'Identifier'
        || astArg.callee.name !== 'broadcast' || !astArg.args || astArg.args.length < 2) return astArg;
    const head = astArg.args[0];
    if (head?.type !== 'Identifier' || !MEASURE_OPS.has(head.name) || !MEASURE_PRODUCING.has(head.name)
        || head.name === 'locscale' || out.has(head.name)) return astArg;
    const operands = astArg.args.slice(1);
    const collections: any[] = [];
    for (const a of operands) {
      if (!a || a.type === 'KeywordArg' || containsHoleOrPlaceholder(a)) return astArg;
      const t = __knownAstType(a);
      const isSet = a.type === 'CallExpr' && a.callee?.type === 'Identifier' && SET_CONSTRUCTORS.has(a.callee.name);
      if (t && (t.kind === 'array' || t.kind === 'table' || t.kind === 'tvector')) collections.push(a);
      else if (!isSet && !NON_COLLECTION_KINDS.has(t?.kind)) return astArg;
    }
    if (collections.length === 0) return astArg;
    const loc = astArg.loc;
    const params = collections.map(() => ({ type: 'Placeholder', name: freshName(), loc }));
    const body = { type: 'CallExpr', callee: makeIdent(head.name, head.loc), builtin: true, loc,
      args: operands.map((a: any) => { const k = collections.indexOf(a); return k >= 0 ? params[k] : a; }) };
    const kernel = { type: 'CallExpr', callee: makeIdent('functionof', loc), builtin: true, loc,
      args: [body, ...params.map((pp: any) => ({ type: 'KeywordArg', name: pp.name, value: pp, loc }))] };
    const name = freshName();
    out.set(name, makeSyntheticBinding(name, kernel));
    return { type: 'CallExpr', callee: makeIdent('broadcast', loc), builtin: true,
      args: [makeIdent(name, loc), ...collections], loc };
  }

  // §04: a sole table binds a multi-input kernel by row field name. Expose
  // the columns before sampling and density choose their execution paths.
  function inlineTableKernelArguments(astArg: any) {
    if (astArg?.type !== 'CallExpr' || astArg.callee?.name !== 'broadcast'
        || astArg.args?.length !== 2 || astArg.args[1].type === 'KeywordArg') return astArg;
    const [head, table] = astArg.args;
    const iface = __knownAstType(head);
    const type = __knownAstType(table);
    if (iface?.kind !== 'kernel' || type?.kind !== 'table'
        || require('./types.ts').acceptsPositional(iface, 1)) return astArg;
    const decision = require('./builtin-param-names.ts').namedDecision(iface, Object.keys(type.columns));
    if (!decision.order) return astArg;
    return { ...astArg, args: [head, ...decision.order.map((name: string) => ({
      type: 'KeywordArg', name,
      value: { type: 'FieldAccess', object: cloneAst(table), field: name, loc: table.loc },
      loc: table.loc,
    }))] };
  }

  // §04 "Non-collection inputs": "If there are no collection arguments,
  // `broadcast` behaves like a single function or kernel call." A dotted
  // measure op over measures, sets and scalars (`normalize.(Normal.(mu, 1.0))`)
  // evaluates as that call. typeinfer has already checked it as the call.
  function inlineNoCollectionBroadcast(astArg: any) {
    if (!astArg || astArg.type !== 'CallExpr' || astArg.callee?.type !== 'Identifier'
        || astArg.callee.name !== 'broadcast' || !astArg.args || astArg.args.length < 2) return astArg;
    const head = astArg.args[0];
    // A measure-producing op only: logdensityof / totalmass return values.
    if (head?.type !== 'Identifier' || !MEASURE_OPS.has(head.name) || !MEASURE_PRODUCING.has(head.name)
        || out.has(head.name)) return astArg;
    // Only an operand KNOWN to be no collection counts: an unknown, failed or
    // deferred type (a callback placeholder, say) may be an array, and then
    // the broadcast iterates it.
    const operands = astArg.args.slice(1);
    for (const a of operands) {
      if (!a || a.type === 'KeywordArg' || containsHoleOrPlaceholder(a)) return astArg;
      const isSet = a.type === 'CallExpr' && a.callee?.type === 'Identifier' && SET_CONSTRUCTORS.has(a.callee.name);
      if (!isSet && !NON_COLLECTION_KINDS.has(__knownAstType(a)?.kind)) return astArg;
    }
    return { type: 'CallExpr', callee: makeIdent(head.name, head.loc), args: operands, builtin: true, loc: astArg.loc };
  }

  // §04 broadcasting over an inline kernel, `broadcast(fn(normalize(truncate(
  // Normal(_, 1.0), S))), mu)`: hoist the kernel to its own binding so the call
  // is `K.(mu)`, the spelling the kernel-broadcast classifier reads. A
  // value-valued lambda stays inline for the evaluator.
  function inlineBroadcastKernelLift(astArg: any) {
    if (!astArg || astArg.type !== 'CallExpr' || astArg.callee?.type !== 'Identifier'
        || astArg.callee.name !== 'broadcast' || !astArg.args || astArg.args.length < 2) return astArg;
    const fArg = astArg.args[0];
    if (!fArg || fArg.type !== 'CallExpr' || fArg.callee?.type !== 'Identifier'
        || !['fn', 'functionof', 'kernelof'].includes(fArg.callee.name)) return astArg;
    if (__knownAstType(fArg)?.kind !== 'kernel') return astArg;
    visit(fArg);
    const n = freshName();
    out.set(n, makeSyntheticBinding(n, fArg));
    astArg.args[0] = makeIdent(n, fArg.loc);
    return astArg;
  }

  // §04 "Explicit callback parameters": specialize the fixed callable after source
  // checks. A private body shares the existing operator machinery while the final
  // parameter `p` remains an explicit dependency, including inverse and volume terms.
  // weighted / logweighted / pushfwd / reduce take at most one `p`, positional, passed
  // whole (or splatted across several callback inputs).
  function inlineCallbackParameters(astArg: any) {
    if (astArg?.type !== 'CallExpr' || astArg.callee?.type !== 'Identifier') return astArg;
    const op = astArg.callee.name;
    const required = 2;
    if (!['weighted', 'logweighted', 'pushfwd', 'reduce'].includes(op)) return astArg;
    if (!(astArg.args?.length > required)) return astArg;
    const extras = astArg.args.slice(required);
    const lifted = extras.map((extra: any) => extra.type === 'KeywordArg'
      ? { ...extra, value: liftValue(cloneAst(extra.value)) } : liftValue(cloneAst(extra)));
    const leading = op === 'reduce' ? 2 : 1;
    // The callable's input names, when its type is known.
    const inputNames = (fn: any): string[] | null => {
      const inputs = __knownAstType(fn)?.inputs;
      return Array.isArray(inputs) && inputs.length ? inputs.map((input: any) => input.name) : null;
    };
    // Arguments of `fn(params..., extras...)` under the ordinary calling convention.
    const callArguments = (fn: any, params: any[]): any[] => {
      const named = lifted.filter((extra: any) => extra.type === 'KeywordArg');
      const declared = inputNames(fn);
      const byName = (name: string, value: any) => ({ type: 'KeywordArg', name, value, loc: astArg.loc });
      if (named.length) {
        return declared
          ? [...params.map((param, i) => byName(declared[i], param)), ...named]
          : [...params, ...named];
      }
      const sole = lifted.length === 1 ? __knownAstType(lifted[0]) : null;
      if (declared && declared.length - leading >= 2 && (sole?.kind === 'record' || sole?.kind === 'table')) {
        // A sole additional record or table whose fields bind the remaining inputs by name.
        const fields = Object.keys(sole.kind === 'record' ? sole.fields : sole.columns);
        return [...params.map((param, i) => byName(declared[i], param)),
          ...fields.map(name => byName(name,
            { type: 'FieldAccess', object: cloneAst(lifted[0]), field: name, loc: astArg.loc }))];
      }
      return [...params, ...lifted];
    };
    const specialize = (fn: any) => {
      const params = Array.from({ length: leading },
        () => ({ type: 'Placeholder', name: freshName(), loc: astArg.loc }));
      const saved = specializingCallback;
      let body;
      try {
        specializingCallback = true;
        body = inlineUserCall({ type: 'CallExpr', callee: cloneAst(fn),
          args: callArguments(fn, params), loc: astArg.loc });
        visit(body);
      } finally {
        specializingCallback = saved;
      }
      return {
        type: 'CallExpr', callee: makeIdent('functionof', astArg.loc), builtin: true,
        args: [body, ...params.map(param =>
          ({ type: 'KeywordArg', name: param.name, value: param, loc: astArg.loc }))],
        loc: astArg.loc,
      };
    };
    let fn = astArg.args[0];
    const seen = new Set<string>();
    while (fn?.type === 'Identifier' && !seen.has(fn.name)) {
      seen.add(fn.name);
      const binding = out.get(fn.name) || bindings.get(fn.name);
      const rhs = binding?.effectiveValue || binding?.node?.value;
      if (!rhs) break;
      fn = rhs;
    }
    const callback = astArg.callee.name === 'pushfwd' && fn?.callee?.name === 'bijection'
      ? inlineBijectionLift({ ...fn, args: fn.args.map((part: any, i: number) =>
        i === 2 && __knownAstType(part)?.kind === 'scalar' ? cloneAst(part) : specialize(part)) })
      : specialize(astArg.args[0]);
    return inlineDensityWeight({ ...astArg, args: [callback, ...astArg.args.slice(1, required)] });
  }

  // Evaluate likelihood objects through their defining density, including a
  // likelihood supplied as an explicit callback parameter.
  function inlineLikelihoodScore(ast: any): any {
    if (!specializingCallback || ast?.callee?.name !== 'logdensityof' || ast.args?.length !== 2
        || (!ast.builtin && out.has('logdensityof'))) return ast;
    let object = inlineTupleProjection(ast.args[0]);
    const seen = new Set<string>();
    while (object?.type === 'Identifier' && !seen.has(object.name)) {
      seen.add(object.name);
      const binding = out.get(object.name);
      object = binding?.effectiveValue || binding?.node?.value;
    }
    if (object?.callee?.name !== 'likelihoodof' || object.args?.length !== 2) return ast;
    let kernel = cloneAst(object.args[0]);
    if (__knownAstType(kernel)?.kind === 'measure') {
      kernel = _promoteReificationBoundaries({ type: 'CallExpr',
        callee: makeIdent('functionof', ast.loc), builtin: true,
        args: [kernel], loc: ast.loc }, out, []);
    }
    const iface = __knownAstType(kernel);
    const inputs = iface?.inputs || [];
    // §06 `likelihoodof`: the point is a record bound to the kernel's inputs by name, for any arity.
    const args = inputs.length ? inputs.map((input: any) => ({
      type: 'KeywordArg', name: input.name, loc: ast.loc,
      value: { type: 'FieldAccess', object: cloneAst(ast.args[1]), field: input.name, loc: ast.loc },
    })) : [cloneAst(ast.args[1])];
    const measure = inlineUserCall({ type: 'CallExpr', callee: kernel, args, loc: ast.loc });
    return { ...ast, args: [measure, cloneAst(object.args[1])] };
  }

  // densityof is exp(logdensityof). Preserve its logarithm in a variate
  // weight so the shared density walker can evaluate object-valued inputs.
  function inlineDensityWeight(ast: any): any {
    if (ast?.callee?.name !== 'weighted' || ast.args?.length !== 2) return ast;
    const fn = ast.args[0];
    if (fn?.callee?.name !== 'functionof' || !fn.args?.length) return ast;
    let body = fn.args[0];
    if (body?.callee?.name === 'densityof') {
      body = { ...body, callee: makeIdent('logdensityof', body.loc), builtin: true };
    } else if (body?.callee?.name === 'exp' && body.args?.length === 1) {
      let score = body.args[0];
      const seen = new Set<string>();
      while (score?.type === 'Identifier' && !seen.has(score.name)) {
        seen.add(score.name);
        const binding = out.get(score.name);
        score = binding?.effectiveValue || binding?.node?.value;
      }
      if (score?.callee?.name !== 'logdensityof') return ast;
      body = cloneAst(score);
    } else return ast;
    return { ...ast, callee: makeIdent('logweighted', ast.loc), builtin: true,
      args: [{ ...fn, args: [body, ...fn.args.slice(1)] }, ast.args[1]] };
  }

  /** Infer an AST operand against already-typed binding cuts (§11). */
  function __knownAstType(a: any): any {
    const ir = lowerExpr(a, liftLowerCtx);
    if (ir.kind === 'ref' && ir.ns === 'self') {
      const type = out.get(ir.name)?.inferredType;
      if (type) return type;
    }
    const scope: any = new Map();
    const lowered = new Map();
    const pending = new Set<string>(collectSelfRefs(ir));
    for (const name of pending) {
      const binding = out.get(name);
      if (binding?.inferredType) {
        scope.set(name, binding.inferredType);
        continue;
      }
      const body = binding?.effectiveValue || binding?.node?.value;
      if (!body) continue;
      const rhs = lowerExpr(body, liftLowerCtx);
      lowered.set(name, { rhs });
      for (const dependency of collectSelfRefs(rhs)) pending.add(dependency);
    }
    // Typed bindings cut the graph. Only newly lifted intermediates need
    // inference, including nested measure operands already replaced by refs.
    scope.bindingNames = new Set(scope.keys());
    return require('./typeinfer.ts').inferExprInScope({ bindings: lowered }, ir, scope);
  }

  /**
   * `truncate(iid(D, n), cartpow(S, n))` is `iid(truncate(D, S), n)`: a box is a
   * product of its sides and the base is a product of independent coordinates, so
   * both sides give the same measure, mass included (M_D(S)^n). The product form
   * is the one the density, sampling and total-mass routes already handle; the
   * vector form was refused, "'iid' is not a known distribution", when its mass
   * was resolved by sampling. Both spellings need the SAME size; a differing
   * size is left as written.
   */
  function inlineIidTruncate(astArg: any) {
    const isCall = (node: any, name: string) => node?.type === 'CallExpr'
      && node.callee?.type === 'Identifier' && node.callee.name === name
      && (node.builtin || !out.has(name));
    if (!isCall(astArg, 'truncate') || astArg.args?.length !== 2
        || astArg.args.some((a: any) => a?.type === 'KeywordArg')) return astArg;
    const [base, set] = astArg.args;
    if (!isCall(set, 'cartpow') || set.args?.length !== 2) return astArg;
    // The base may be named: a binding whose own definition is the iid call.
    const iid = base?.type === 'Identifier' ? out.get(base.name)?.node?.value : base;
    if (!isCall(iid, 'iid')) return astArg;
    const element = set.args[0];
    const same = (a: any, b: any) => JSON.stringify(a, (k, v) => (k === 'loc' ? undefined : v))
      === JSON.stringify(b, (k, v) => (k === 'loc' ? undefined : v));
    if (!same(set.args[1], iid.args[1])) return astArg;
    const loc = astArg.loc;
    return { type: 'CallExpr', callee: makeIdent('iid', loc), builtin: true, loc,
      args: [{ type: 'CallExpr', callee: makeIdent('truncate', loc), builtin: true, loc,
        args: [cloneAst(iid.args[0]), cloneAst(element)] },
      cloneAst(iid.args[1])] };
  }

  /**
   * §04: no collection operands means one call; measures are held constant.
   * Route scalar-variate locscale through an affine pushforward (§06), or
   * through a measure callback when shift/scale supply collection axes.
   * Scoped calls reach here after ordinary function application binds them.
   * Never treat a measure's variate axes as broadcast axes.
   */
  function inlineScalarLocscale(astArg: any) {
    if (astArg?.type !== 'CallExpr') return astArg;
    const broadcast = astArg.callee?.type === 'Identifier' && astArg.callee.name === 'broadcast';
    const head = broadcast ? astArg.args?.[0] : astArg.callee;
    const builtinHead = head?.type === 'Identifier' && head.name === 'locscale'
      && (astArg.builtin || !out.has(head.name));
    const qualifiedHead = head?.type === 'FieldAccess' && head.object?.type === 'Identifier'
      && head.object.name === 'base' && head.field === 'locscale';
    if (!builtinHead && !qualifiedHead) return astArg;
    const args = broadcast ? astArg.args.slice(1) : astArg.args || [];
    if (args.length !== 3 || args.some((a: any) => a?.type === 'KeywordArg')
        || (containsHoleOrPlaceholder(astArg) && !astArg.scalarLocscale)) return astArg;
    const base = __knownAstType(args[0]);
    // A copy of a scalar locscale made by closure substitution keeps the
    // `scalarLocscale` mark, because the substituted base (`Dirac(pars.a > 0)`)
    // can be untyped while the original was known scalar.
    if (!astArg.scalarLocscale
        && (base?.kind !== 'measure' || base.domain?.kind !== 'scalar')) return astArg;
    const shiftType = __knownAstType(args[1]);
    const scaleType = __knownAstType(args[2]);
    if (broadcast && (shiftType?.kind === 'array' || scaleType?.kind === 'array')) {
      // §04 holds the measure constant while the existing measure-algebra
      // broadcast binds shift/scale per cell and draws each base independently.
      const loc = astArg.loc;
      const shift = { type: 'Placeholder', name: 'shift', loc };
      const scale = { type: 'Placeholder', name: 'scale', loc };
      const row = { type: 'CallExpr', callee: makeIdent('functionof', loc), builtin: true, loc,
        args: [{ type: 'CallExpr', callee: makeIdent('locscale', loc), builtin: true,
          args: [args[0], shift, scale], loc },
        { type: 'KeywordArg', name: 'shift', value: shift, loc },
        { type: 'KeywordArg', name: 'scale', value: scale, loc }] };
      const name = freshName();
      out.set(name, makeSyntheticBinding(name, row));
      return { type: 'CallExpr', callee: makeIdent('broadcast', loc), builtin: true,
        args: [makeIdent(name, loc), args[1], args[2]], loc };
    }
    if (!astArg.scalarLocscale
        && (shiftType?.kind !== 'scalar' || scaleType?.kind !== 'scalar')) return astArg;
    if (args[2].type === 'NumberLiteral'
        && (args[2].value === 0 || !Number.isFinite(args[2].value))) return astArg;
    const loc = astArg.loc;
    const x = { type: 'Placeholder', name: 'x', loc };
    const f = {
      type: 'CallExpr', callee: makeIdent('functionof', loc), builtin: true, loc,
      args: [{ type: 'BinaryExpr', op: '+', loc,
        left: { type: 'BinaryExpr', op: '*', left: args[2], right: x, loc },
        right: args[1] },
      { type: 'KeywordArg', name: 'x', value: x, loc }],
    };
    // A closure copy re-lowers its scalar locscale with the adapter's formal
    // substituted into the base, so the base holds a Placeholder that
    // `liftMeasure` refuses to hoist. The base must still be its own binding:
    // the pushforward is classified, and given its bijection, only over a
    // named base. The original lowering hoisted it the same way.
    let lawArg;
    if (astArg.scalarLocscale && containsHoleOrPlaceholder(args[0])) {
      visit(args[0]);
      const baseName = freshName();
      out.set(baseName, makeSyntheticBinding(baseName, args[0]));
      lawArg = makeIdent(baseName, args[0].loc);
    } else {
      lawArg = liftMeasure(args[0]);
    }
    const result = { type: 'CallExpr', callee: makeIdent('pushfwd', loc), builtin: true,
      args: [f, lawArg], loc };
    // Keep the constructor's explicit shift/scale dependencies. The generated
    // affine callable is fixed, but its resulting measure need not be.
    // Closure substitution can replace a known scalar boundary with a field
    // of a still-polymorphic adapter input. Retain the established scalar
    // constructor shape while rebuilding its affine parameters.
    measureConstructors.set(result, { ...astArg, scalarLocscale: true });
    return result;
  }

  /**
   * Rewrite `broadcasted(f)(args...)` to `broadcast(fn(f(_, _, ...)), args...)`
   * per spec §04: broadcasted(f)(args) ≡ broadcast(f, args). We
   * synthesize a `fn(...)` wrapping a call to f with one hole per
   * positional arg, so broadcast's value evaluator (which expects
   * its first arg to be a function-shaped IR) can apply f per
   * element — even when f is a built-in operator like `add` that
   * wouldn't otherwise have a functionof body to walk.
   *
   * Handles two surface shapes:
   *   * Direct: `broadcasted(f)(x, y)` — callee is a `broadcasted` call.
   *   * Via binding: `bc = broadcasted(f); bc(x, y)` — callee is an
   *     Identifier whose binding's RHS is a `broadcasted(...)` call.
   *
   * Mirrors inlineFchain in shape.
   */
  function inlineBroadcasted(astArg: any) {
    if (!astArg || astArg.type !== 'CallExpr' || !astArg.callee) return astArg;
    let bcCall: any = null;
    if (astArg.callee.type === 'CallExpr'
        && astArg.callee.callee
        && astArg.callee.callee.type === 'Identifier'
        && astArg.callee.callee.name === 'broadcasted') {
      bcCall = astArg.callee;
    } else if (astArg.callee.type === 'Identifier') {
      const target = out.get(astArg.callee.name);
      const targetAst = target && (target.effectiveValue || (target.node && target.node.value));
      if (targetAst && targetAst.type === 'CallExpr' && targetAst.callee
          && targetAst.callee.type === 'Identifier'
          && targetAst.callee.name === 'broadcasted') {
        bcCall = targetAst;
      }
    }
    if (!bcCall) return astArg;
    const fns = (bcCall.args || []).filter((a: any) => a && a.type !== 'KeywordArg');
    if (fns.length !== 1) return astArg;
    const fArg = fns[0];

    // §04: `broadcasted(f)(args...)` is `broadcast(f, args...)`: the arguments are
    // operands of `broadcast`, not arguments of `f`, so a table operand is
    // traversed row-wise exactly as `broadcast(f, table)` does. A `fn(f(_, ...))`
    // wrapper would instead call `f` once per argument slot.
    const callerArgs = astArg.args || [];
    return {
      type: 'CallExpr',
      callee: makeIdent('broadcast', astArg.loc),
      args: [cloneAst(fArg)].concat(callerArgs.map(cloneAst)),
      loc: astArg.loc,
    };
  }

  /**
   * Lift the predicate arg of `filter(pred, data)` to a named binding
   * if it's an inline function expression. Per-element application
   * happens at evaluation time via the env's __resolveFnBody hook
   * (orchestrator.pre-eval attaches it); the AST keeps the surface
   * `filter(pred_ref, data)` shape so analyzer / typer see the
   * normal form.
   */
  /**
   * Lift the function arg of `pushfwd(f, M)` to a named binding if
   * it's an inline function expression. Mirrors inlineFilterLift's
   * shape: classifyPushfwd expects a self-ref to a fn / functionof /
   * kernelof / bijection binding; inline `fn(...)` / `functionof(...)`
   * shapes get hoisted to anon bindings here.
   */
  function inlinePushfwdLift(astArg: any) {
    if (!astArg || astArg.type !== 'CallExpr') return astArg;
    if (!astArg.callee || astArg.callee.type !== 'Identifier') return astArg;
    if (astArg.callee.name !== 'pushfwd') return astArg;
    if (!astArg.args || astArg.args.length !== 2) return astArg;
    let fArg = astArg.args[0];
    if (fArg.type === 'KeywordArg') return astArg;
    let builtinSourceName: string | null = null;
    if (fArg.type === 'Identifier') {
      // §04: an alias names the same callable, so f names its target.
      const target = resolveCallableAlias(fArg.name,
        { get: (n: string) => out.get(n) || bindings.get(n) });
      if (target !== fArg.name) {
        fArg = makeIdent(target, fArg.loc);
        astArg.args[0] = fArg;
      }
      if (bindings.has(fArg.name) || out.has(fArg.name)) return astArg;
      // Spec §06's own example, `pushfwd(exp, mu)`: a bare BUILTIN
      // function name at f-position desugars to `fn(exp(_))`, the
      // same shape the explicit-fn spelling below produces —
      // classifyPushfwd then sees the usual self-ref-to-a-functionof
      // binding. An unbound name that ISN'T a known builtin is left
      // alone (undefined-variable diagnostics are the analyzer's job).
      if (!BUILTIN_FUNCTIONS.has(fArg.name)) return astArg;
      builtinSourceName = fArg.name;
      fArg = builtinAsFn(fArg);
    } else {
      // The hoisted callable becomes its own binding, so it takes the
      // same rewrites as any binding RHS. An inline `bijection(...)`
      // needs inlineBijectionLift to name its parts for the metadata.
      fArg = inlineUserCall(fArg);
      visit(fArg);
    }
    const n = freshName();
    const synth: any = makeSyntheticBinding(n, fArg);
    // Surfaced by buildDerivations' reversed-pushfwd diagnostic so the
    // message names the user's own spelling (`exp`) instead of this
    // lift-synthesized anon binding name.
    if (builtinSourceName) synth.builtinSourceName = builtinSourceName;
    out.set(n, synth);
    astArg.args[0] = makeIdent(n, astArg.loc);
    return astArg;
  }

  /**
   * Lift the three function args of `bijection(f, f_inv, logvolume)`
   * to named bindings. f and f_inv must be functions; logvolume may
   * be a function OR a literal scalar (`0` for volume-preserving
   * maps per spec §06 — we accept any non-CallExpr in the third slot
   * and treat it as a constant). Inline fn / functionof shapes get
   * hoisted to anon bindings; bare identifiers stay as-is.
   */
  function inlineBijectionLift(astArg: any) {
    if (!astArg || astArg.type !== 'CallExpr') return astArg;
    if (!astArg.callee || astArg.callee.type !== 'Identifier') return astArg;
    if (astArg.callee.name !== 'bijection') return astArg;
    if (!astArg.args || astArg.args.length !== 3) return astArg;
    const lookup = { get: (n: string) => out.get(n) || bindings.get(n) };
    for (let i = 0; i < 3; i++) {
      let a = astArg.args[i];
      if (a.type === 'KeywordArg') return astArg;
      // §04: an alias names the same callable, so a part names its target.
      if (a.type === 'Identifier') {
        const target = resolveCallableAlias(a.name, lookup);
        if (target !== a.name) a = makeIdent(target, a.loc);
      }
      // Spec §06 writes `bijection(exp, log, identity)`: a bare builtin
      // has no binding to resolve, so it takes the pushfwd desugaring.
      if (a.type === 'Identifier' && !bindings.has(a.name) && !out.has(a.name)
          && BUILTIN_FUNCTIONS.has(a.name)) {
        a = builtinAsFn(a);
      }
      if (a.type === 'Identifier') { astArg.args[i] = a; continue; }
      // Scalar literal for logvolume slot is fine to keep inline.
      if (i === 2 && (a.type === 'NumberLiteral' || a.type === 'BoolLiteral')) continue;
      visit(a);
      if (a.type === 'Identifier') { astArg.args[i] = a; continue; }
      const n = freshName();
      out.set(n, makeSyntheticBinding(n, a));
      astArg.args[i] = makeIdent(n, astArg.loc);
    }
    return astArg;
  }

  // Reference volume on a record product factors by field (§06).
  function inlineRecordLebesgue(astArg: any) {
    if (astArg?.type !== 'CallExpr' || astArg.callee?.name !== 'Lebesgue') return astArg;
    let support = astArg.args?.find((a: any) => a.type === 'KeywordArg' && a.name === 'support')?.value
      || astArg.args?.[0];
    const seen = new Set<string>();
    while (support?.type === 'Identifier' && !seen.has(support.name)) {
      seen.add(support.name);
      const binding = out.get(support.name);
      support = binding?.effectiveValue || binding?.node?.value;
    }
    if (support?.type !== 'CallExpr' || support.callee?.name !== 'cartprod'
        || !support.args?.length || !support.args.every((a: any) => a.type === 'KeywordArg')) return astArg;
    return { ...astArg, callee: makeIdent('joint', astArg.loc),
      args: support.args.map((field: any) => ({ ...field, value: {
        type: 'CallExpr', callee: makeIdent('Lebesgue', astArg.loc),
        args: [{ type: 'KeywordArg', name: 'support', value: cloneAst(field.value), loc: astArg.loc }],
        loc: astArg.loc, builtin: true,
      } })), builtin: true };
  }

  /**
   * §06 normalization of an affine log weight, using §08's density formulas.
   * Return ordinary constructors so density, materialisation and explicit rand
   * share the existing leaf implementations (and MvNormal's affine lowering).
   * checked expressions retain the validity of parameters that cancel in the
   * algebra; in particular an invalid original rate must not become valid
   * merely because the tilt subtracts a more negative number from it.
   */
  function inlineExponentialTilt(astArg: any) {
    // The lift runs on every node. Allocate nothing unless this is a tilt.
    const op0 = astArg?.type === 'CallExpr' && astArg.callee?.type === 'Identifier'
      ? astArg.callee.name : null;
    if (op0 !== 'normalize' && op0 !== 'tilt') return astArg;
    const head = (e: any) => e?.type === 'CallExpr'
      && e.callee?.type === 'Identifier' ? e.callee.name : null;
    const names = EXPONENTIAL_TILT_PARAMS;
    const resolve = (e: any, seen = new Set<string>()): any => {
      if (e?.type !== 'Identifier' || seen.has(e.name)) return e;
      const b = bindings.get(e.name) || out.get(e.name);
      if (!b) return e;
      seen.add(e.name);
      const original = b.effectiveValue || b.node?.value;
      const lifted = out.get(e.name);
      const rewritten = lifted?.effectiveValue || lifted?.node?.value;
      // Retain lifted weight parameters, especially inline draws. Repeated
      // tilts reuse rewritten leaves; MvNormal keeps its original constructor.
      return resolve(measureConstructors.get(rewritten)
        || (names[head(rewritten)] || head(rewritten) === 'logweighted'
          ? rewritten : original), seen);
    };
    const op = op0;
    if (astArg.args?.length !== (op === 'tilt' ? 2 : 1)) return astArg;
    const weighted = inlineCallbackParameters(resolve(astArg.args[0]));
    if (head(weighted) !== 'logweighted' || weighted.args?.length !== 2) return astArg;
    const base = resolve(op === 'tilt' ? astArg.args[1] : weighted.args[1]);
    const family = head(base);
    if (!family || !names[family]) return astArg;
    const positional = (base.args || []).filter((a: any) => a.type !== 'KeywordArg');
    const kwargs = new Map((base.args || []).filter((a: any) => a.type === 'KeywordArg')
      .map((a: any) => [a.name, a.value]));
    if ([...kwargs.keys()].some((k: any) => !names[family].includes(k))) return astArg;
    const params = names[family].map((name, i) => kwargs.get(name) || positional[i]);
    if (params.some((p: any) => !p) || positional.length > params.length) return astArg;
    if (op === 'tilt') {
      const reference = resolve(weighted.args[1]);
      const refKind = head(reference);
      const support = resolve(reference?.args?.find((a: any) => a.type === 'KeywordArg'
        && a.name === 'support')?.value || reference?.args?.[0]);
      const set = support?.type === 'SetRef' ? support.name : null;
      const discrete = ['Bernoulli', 'Binomial', 'Poisson', 'Geometric',
        'NegativeBinomial', 'NegativeBinomial2'].includes(family);
      // Only unit-density references whose support covers B almost everywhere
      // can be removed. A restricted interval or another probability law adds
      // a genuine factor to p_M and must retain the generic definition.
      if (discrete) {
        if (refKind !== 'Counting' || !(['integers', 'nonnegintegers'].includes(set)
            || (family === 'Bernoulli' && set === 'booleans'))) return astArg;
      } else if (family === 'MvNormal') {
        const dim = __discoveredMvNormalD(params[0], out, 1);
        if (refKind !== 'Lebesgue' || head(support) !== 'cartpow'
            || support.args?.[0]?.name !== 'reals'
            || support.args?.[1]?.type !== 'NumberLiteral'
            || support.args[1].value !== dim) return astArg;
      } else if (refKind !== 'Lebesgue' || !(set === 'reals'
          || (family !== 'Normal' && set === 'nonnegreals'))) {
        return astArg;
      }
    }
    let fn = resolve(weighted.args[0]);
    let param: string, body: any;
    if (head(fn) === 'fn' && fn.args?.length === 1) {
      param = '%exponential_tilt_variate';
      body = cloneAst(fn.args[0]);
      const replaceHole = (node: any): any => {
        if (!node || typeof node !== 'object') return node;
        if (node.type === 'Hole') return { type: 'Placeholder', name: param, loc: node.loc };
        // Nested reifiers own their holes; they are not this fn's variate.
        if (['fn', 'functionof', 'kernelof'].includes(head(node))) return node;
        for (const k of Object.keys(node)) {
          if (k === 'loc') continue;
          node[k] = Array.isArray(node[k]) ? node[k].map(replaceHole) : replaceHole(node[k]);
        }
        return node;
      };
      body = replaceHole(body);
    } else {
      const resolved = __resolveFunctionofRef(fn);
      if (!resolved) return astArg;
      ({ param, body } = resolved);
      const boundary = fn.args.find((a: any) => a?.type === 'KeywordArg')?.value;
      if (boundary?.type === 'Identifier' || boundary?.type === 'Placeholder') param = boundary.name;
    }
    // transpose(theta)*x and sum(theta .* x) are the scalar linear statistic
    // of a vector variate. Replace only for matching, keeping theta live.
    let dot = false;
    if (family === 'MvNormal') {
      body = cloneAst(body);
      const replaceDot = (node: any): any => {
        if (!node || typeof node !== 'object') return node;
        let pair: any[] | null = null;
        if (node.type === 'BinaryExpr' && node.op === '*' && !node.broadcast
            && head(node.left) === 'transpose' && node.left.args?.length === 1) {
          pair = [node.right, node.left.args[0]];
        }
        const product = head(node) === 'sum' && node.args?.length === 1 ? node.args[0] : null;
        if (product?.type === 'BinaryExpr' && product.op === '*' && product.broadcast) {
          pair = __isParamRef(product.right, param)
            ? [product.right, product.left] : [product.left, product.right];
        }
        if (pair) {
          for (const [x, theta] of [pair]) {
            if (__isParamRef(x, param) && !__mentionsParam(theta, param)) {
              dot = true;
              return { type: 'BinaryExpr', op: '*', left: theta, right: x, loc: node.loc };
            }
          }
        }
        for (const k of Object.keys(node)) {
          if (k === 'loc') continue;
          node[k] = Array.isArray(node[k]) ? node[k].map(replaceDot) : replaceDot(node[k]);
        }
        return node;
      };
      body = replaceDot(body);
      if (!dot) return astArg;
    }
    const affine = __matchScalarAffineBody(body, param);
    if (!affine) return astArg;
    const dependsOnBoundary = (node: any, seen = new Set<string>()): boolean => {
      if (!node || typeof node !== 'object') return false;
      if (__isParamRef(node, param)) return true;
      if (node.type === 'Identifier' && !seen.has(node.name)) {
        seen.add(node.name);
        const b = bindings.get(node.name) || out.get(node.name);
        // Reification can pull a named ancestor into the variate's closure.
        // Syntactic independence of `a*x` is insufficient when a=f(x).
        for (const dep of [...(b?.deps || []), ...(b?.bodyDeps || [])]) {
          if (dep === param || dependsOnBoundary(makeIdent(dep, node.loc), seen)) return true;
        }
      }
      return Object.keys(node).some(k => k !== 'loc' && (Array.isArray(node[k])
        ? node[k].some((n: any) => dependsOnBoundary(n, seen)) : dependsOnBoundary(node[k], seen)));
    };
    if (dependsOnBoundary(affine.scaleAst) || dependsOnBoundary(affine.shiftAst)) return astArg;
    const scoped = (e: any) => containsHoleOrPlaceholder(e) || __containsFormalRef(e, out);
    const containsDraw = (e: any): boolean => e && typeof e === 'object'
      && (head(e) === 'draw' || Object.keys(e).some(k => k !== 'loc' && (Array.isArray(e[k])
        ? e[k].some(containsDraw) : containsDraw(e[k]))));
    // A scoped inline draw cannot be hoisted out of its call, nor copied into
    // several guards/parameters without creating independent draws.
    if ([...params, affine.scaleAst, affine.shiftAst].some(e => scoped(e) && containsDraw(e))) return astArg;
    const loc = astArg.loc;
    const num = (x: number) => makeNumLit(x, loc);
    const call = (name: string, ...args: any[]) => ({ type: 'CallExpr',
      callee: { ...makeIdent(name, loc), builtin: true }, args, builtin: true, loc });
    // Hoist captured expressions once: copying draw(...) into both a guard
    // and a parameter would otherwise create independent draws. Formal-bearing
    // expressions stay scoped; their ordinary deterministic evaluation is safe.
    const hold = (e: any): any => {
      e = cloneAst(e);
      if (e.type === 'Identifier' || e.type === 'NumberLiteral'
          || scoped(e)) return e;
      const name = freshName();
      e = inlineUserCall(e);
      visit(e);
      out.set(name, makeSyntheticBinding(name, e));
      return makeIdent(name, loc);
    };
    let theta = hold(affine.scaleAst || num(1));
    if (affine.negate) theta = call('neg', theta);
    const offset = hold(affine.shiftAst || num(0));
    const p = params.map(hold);
    const conditions = [call('isfinite', offset)];
    const finite = (x: any) => conditions.push(call('isfinite', x));
    const positive = (x: any) => { finite(x); conditions.push(call('gt', x, num(0))); };
    const probability = (x: any) => {
      finite(x); conditions.push(call('ge', x, num(0)), call('le', x, num(1)));
    };
    let resultFamily = family, result: any[];
    if (family === 'MvNormal') {
      // sum(theta .* x) uses elementwise broadcasting: a scalar or length-1
      // slope spans the entire event vector before covariance multiplication.
      theta = call('broadcast', { ...makeIdent('add', loc), builtin: true }, theta,
        call('fill', num(0), call('lengthof', p[0])));
      const allFinite = (x: any) => call('lall', call('broadcast',
        { ...makeIdent('isfinite', loc), builtin: true }, x));
      conditions.push(allFinite(theta), allFinite(p[0]));
      const mean = call('add', p[0], call('mul', p[1], theta));
      conditions.push(allFinite(mean));
      result = [mean, p[1]];
    } else {
      finite(theta);
      switch (family) {
        case 'Normal':
          finite(p[0]); positive(p[1]);
          result = [call('add', p[0], call('mul', call('mul', theta, p[1]), p[1])), p[1]];
          break;
        case 'Gamma':
          positive(p[0]); positive(p[1]);
          conditions.push(call('lt', theta, p[1]));
          result = [p[0], call('sub', p[1], theta)];
          break;
        case 'Exponential':
          positive(p[0]); conditions.push(call('lt', theta, p[0]));
          result = [call('sub', p[0], theta)];
          break;
        case 'ChiSquared':
          positive(p[0]); conditions.push(call('lt', theta, num(0.5)));
          resultFamily = 'Gamma'; result = [call('divide', p[0], num(2)), call('sub', num(0.5), theta)];
          conditions.push(call('gt', result[0], num(0)));
          break;
        case 'Bernoulli': case 'Binomial': {
          const prob = p[family === 'Binomial' ? 1 : 0];
          probability(prob);
          if (family === 'Binomial') {
            finite(p[0]); conditions.push(call('ge', p[0], num(0)), call('equal', p[0], call('floor', p[0])));
          }
          let prior = resolve(params[family === 'Binomial' ? 1 : 0]);
          // A previous tilt retains eta even when its probability rounded to
          // 0/1. Adding the new slope there preserves rare-event density.
          while (head(prior) === 'checked') prior = resolve(prior.args[0]);
          const priorOdds = prior?.exponentialTiltLogOdds ? prior.args[0]
            : call('sub', call('log', prob), call('log1p', call('neg', prob)));
          const odds = call('add', priorOdds, theta);
          const tilted = { ...call('invlogit', odds), exponentialTiltLogOdds: true };
          result = family === 'Binomial' ? [p[0], tilted] : [tilted];
          break;
        }
        case 'Geometric': {
          probability(p[0]); conditions.push(call('gt', p[0], num(0)));
          let prior = resolve(params[0]);
          while (head(prior) === 'checked') prior = resolve(prior.args[0]);
          const failure = head(prior) === 'neg' && prior.args[0]?.exponentialTiltLogFailure
            ? prior.args[0].args[0] : call('log1p', call('neg', p[0]));
          const tiltedFailure = call('add', failure, theta);
          conditions.push(call('lt', tiltedFailure, num(0)));
          result = [call('neg', { ...call('expm1', tiltedFailure), exponentialTiltLogFailure: true })];
          conditions.push(call('gt', result[0], num(0)));
          break;
        }
        case 'NegativeBinomial': {
          positive(p[0]); positive(p[1]);
          let prior = resolve(params[1]);
          while (head(prior) === 'checked') prior = resolve(prior.args[0]);
          const boundary = prior?.exponentialTiltLogInverseFailure
            ? prior.args[0].args[0] : call('log1p', p[1]);
          conditions.push(call('lt', theta, boundary));
          const tail = call('sub', boundary, theta);
          result = [p[0], { ...call('expm1', call('min', tail, num(Math.log(Number.MAX_VALUE)))),
            exponentialTiltLogInverseFailure: true }];
          conditions.push(call('gt', result[1], num(0)));
          break;
        }
        case 'NegativeBinomial2': {
          positive(p[0]); positive(p[1]);
          let prior = resolve(params[0]);
          while (head(prior) === 'checked') prior = resolve(prior.args[0]);
          const logMean = prior?.exponentialTiltLogMean ? prior.args[0].args[0] : call('log', p[0]);
          const ratio = call('sub', call('log', p[1]), logMean);
          const boundary = call('add', call('max', ratio, num(0)),
            call('log1p', call('exp', call('neg', call('abs', ratio)))));
          conditions.push(call('lor', call('le', theta, num(0)), call('lt', theta, boundary)));
          const delta = call('sub', boundary, theta);
          const logDenominator = call('add', delta, call('log', call('neg', call('expm1', call('neg', delta)))));
          const nextMean = call('ifelse', call('equal', theta, num(0)), logMean,
            call('sub', call('log', p[1]), logDenominator));
          result = [{ ...call('exp', call('max', nextMean, num(Math.log(Number.MIN_VALUE)))),
            exponentialTiltLogMean: true }, p[1]];
          conditions.push(call('gt', result[0], num(0)));
          break;
        }
        default: // Poisson; the zero-rate law stays Dirac even if exp(theta) overflows.
          finite(p[0]); conditions.push(call('ge', p[0], num(0)));
          let prior = resolve(params[0]);
          while (head(prior) === 'checked') prior = resolve(prior.args[0]);
          const logRate = prior?.exponentialTiltLogRate ? prior.args[0] : call('log', p[0]);
          result = [{ ...call('exp', call('add', logRate, theta)), exponentialTiltLogRate: true }];
      }
      for (const x of result) finite(x);
    }
    const condition = conditions.reduce((a, b) => call('land', a, b));
    result[0] = call('checked', result[0], condition);
    exponentialTiltRevision++;
    return call(resultFamily, ...result);
  }

  /**
   * Phase 5.1 Session 5e — lower `MvNormal(mu = ..., cov = ...)` calls
   * to the canonical pushfwd-of-iid decomposition per engine-concepts
   * §22:
   *
   *   MvNormal(mu, cov)  →  pushfwd(<bij>, <iid>)
   *
   * where:
   *   __bij_N = bijection(fn(_), fn(_), 0.0)
   *             // additionally marked via the binding's
   *             // .__mvnormalLowering field, which buildDerivations'
   *             // bijection-construction loop reads to populate
   *             // binding.bijection.registryName = 'affine' and
   *             // binding.bijection.paramIRs = {L: factor, b: mu}.
   *   __chol_N = lower_cholesky(cov)
   *             // retained only when post-lift phase analysis proves fixed;
   *             // otherwise L keeps the original inline expression.
   *   __iid_N = iid(Normal(mu = 0.0, sigma = 1.0), D)
   *
   * Gate (conservative MVP — see ast_construction_recipes RECIPE 4):
   *   - kwarg form `MvNormal(mu = X, cov = Y)`. Positional 2-arg form
   *     is uncommon in production code; defer.
   *   - X and Y both resolve to ArrayLiteral via __resolveLiteralArrayRef
   *     (literal at the call site OR one-level ref to an ArrayLiteral
   *     binding). D = X.elements.length; covLit dimensions must match
   *     [D, D].
   *   - Element types of X and Y are NOT constrained — `[base, base+1]`
   *     is admissible. resolveIRToValue at materialise time handles
   *     non-literal elements (as long as they're atom-independent).
   *
   * When the gate doesn't fire (non-literal mu / cov, deeper ref
   * chains, MvNormal as a kernel-broadcast head etc.), `astArg` is
   * returned unchanged and the existing matMvNormal path handles the
   * MvNormal IR at materialise time as before.
   *
   * After Session 5e lands, matMvNormal is structurally unreachable
   * for any binding whose lift gate fires (the IR contains no MvNormal
   * node), so matPushfwd's vector-base + registry fast path (Session
   * 5d) is the sole materialiser for the rewritten cases.
   */
  function inlineMvNormalLift(astArg: any) {
    if (!astArg || astArg.type !== 'CallExpr') return astArg;
    if (!astArg.callee || astArg.callee.type !== 'Identifier') return astArg;
    if (astArg.callee.name !== 'MvNormal') return astArg;
    // Parse kwargs, or the positional form (5h-A): spec §08 defines the
    // parameter order — `MvNormal(mu, cov)` — so two positional args map
    // to (mu, cov). Mixed forms beyond that stay un-lowered.
    const kw: Record<string, any> = {};
    const pos: any[] = [];
    for (const a of (astArg.args || [])) {
      if (a && a.type === 'KeywordArg') kw[a.name] = a.value;
      else if (a) pos.push(a);
    }
    let muAst = kw.mu != null ? kw.mu : (pos.length === 2 ? pos[0] : null);
    const covAst = kw.cov != null ? kw.cov : (pos.length === 2 ? pos[1] : null);
    if (!muAst || !covAst) return astArg;
    // Discover the event dim D from mu (5f-1 static paths): (a) literal /
    // ref-to-literal / inline-rowstack-literal, OR (b) a named ref whose
    // binding carries a statically-known inferredType array (shape[0] a
    // concrete integer). mu must be rank-1 — a matrix-form mean
    // (`rowstack([[2.0]])`, shape [1,1]) is REJECTED here (spec §08: mu
    // is a VECTOR), surfacing as the classifier's clean refusal rather
    // than lowering to a [1,1] param the density guard would misread as
    // atom-batched (Session 5f adversarial-verify Issue 1).
    let D = __discoveredMvNormalD(muAst, out, 1);
    if (D == null && !['Identifier', 'CallExpr', 'ArrayLiteral', 'IndexExpr'].includes(muAst.type)
        && _isClosedAst(muAst)) {
      // Give a computed mean the same value and shape handling as a named one.
      // Its width can be fixed even when its entries depend on an earlier draw.
      const type = __knownAstType(muAst);
      if (type.kind === 'array' && (type.rank !== 1 || type.elem.kind !== 'scalar')) return astArg;
      if (type.kind === 'array' || type.kind === 'deferred' || type.kind === 'any') {
        const name = freshSharedName();
        out.set(name, { ...makeSyntheticBinding(name, muAst), inferredType: type });
        muAst = makeIdent(name, muAst.loc);
        D = __discoveredMvNormalD(muAst, out, 1);
        if (D == null) {
          const cov = __knownAstType(covAst);
          if (cov.kind === 'array' && cov.rank === 2 && Number.isInteger(cov.shape[0])
              && cov.shape[0] === cov.shape[1]) D = cov.shape[0];
        }
      }
    }
    if (D != null && (!Number.isInteger(D) || D < 1)) return astArg;
    // 5h-A dynamic-D: when D is NOT statically known, the iid count
    // becomes the runtime expression `lengthof(mu)` — classifyIid's
    // deferred-count pass resolves it through fixedValues once shapes
    // are computable. Statically gate only what must hold for the
    // REWRITE to be meaningful: mu must be rank-1 wherever a rank is
    // visible at all (the literal/ref guards inside
    // __discoveredMvNormalD already rejected a visible rank-2 mu by
    // returning null — distinguish that REJECT from "no info" below).
    let countAst: any = null;
    if (D != null) {
      countAst = makeNumLit(D, astArg.loc);
    } else {
      // No static D. Reject the shapes the static paths POSITIVELY
      // identified as wrong-rank (a literal/ref matrix-form mean);
      // accept an Identifier whose rank is unknown or confirms rank-1
      // with a dynamic length — but ONLY when it names a REAL module
      // binding. A kernel-boundary placeholder / formal (`kernelof(
      // joint(loc = MvNormal(mu = m, …), …), m = m)` — `m` unbound)
      // belongs to the composite-body recognizers (engine-concepts
      // §21/§22.2(d); teaching them the lowered pushfwd form is 5h-B),
      // and `lengthof(<formal>)` could never resolve anyway.
      if (__mvNormalRankConflict(muAst, out, 1)) return astArg;
      let muRefAst: any = null;
      if (muAst.type === 'Identifier') {
        // Must name a REAL module binding — a bare formal skips (above).
        if (out.has(muAst.name)) muRefAst = makeIdent(muAst.name, astArg.loc);
      } else if (muAst.type === 'CallExpr' || muAst.type === 'ArrayLiteral'
                 || muAst.type === 'IndexExpr') {
        // An `IndexExpr` mu is a §06 `ksuperpose` family row
        // (`mus[i, :]`), which ksuperpose-expand synthesises per
        // component; it hoists like any other inline mu.
        //
        // Inline dynamic-shape mu (`MvNormal(mu = fill(0.0, k), …)`):
        // hoist it to an anon binding so the count expression has a
        // name to measure. Skip if it contains formals/placeholders —
        // those can't escape the enclosing reification scope (the
        // composite recognizers own that shape).
        if (!__containsFormalRef(muAst, out)) {
          const muAnon = freshName();
          out.set(muAnon, makeSyntheticBinding(muAnon, muAst));
          muRefAst = makeIdent(muAnon, astArg.loc);
        }
      }
      if (!muRefAst) return astArg;   // formal-carrying mu → composite scope
      countAst = {
        type: 'CallExpr',
        callee: makeIdent('lengthof', astArg.loc),
        args: [muRefAst],
        loc: astArg.loc,
      };
    }
    // Cov gating (5h-A relaxation): a STATICALLY VISIBLE shape conflict
    // (literal non-square, ref with rank ≠ 2 or shape[1] ≠ D) still
    // refuses the rewrite; shapes that are merely UNKNOWN (inline
    // `diagmat(...)`, `eye(<param>)`, dynamic refs) lower anyway — the
    // affine registry resolves mu/cov at materialise time and the
    // Cholesky/matvec shape checks fail loudly on a real mismatch,
    // which is exactly the runtime contract the retired matMvNormal
    // terminal had.
    const covLit = __resolveLiteralArrayRef(covAst, out);
    if (covLit) {
      const rows = covLit.elements.length;
      if (D != null && rows !== D) return astArg;
      for (const row of covLit.elements) {
        // Defensive: the parser never emits a falsy element inside an
        // ArrayLiteral, so no surface program reaches this.
        /* c8 ignore start */
        if (!row) return astArg;
        /* c8 ignore stop */
        // A row spelled as a nested literal exposes its length, so a
        // non-square matrix is a VISIBLE conflict and refuses. A row
        // that is any other expression (an Identifier naming a vector,
        // a call) exposes nothing — per the relaxation above that is
        // UNKNOWN, not wrong, so keep lowering and let the affine
        // registry's runtime shape checks reject a real mismatch.
        // Refusing here instead left `m` unsamplable while
        // `logdensityof(m, …)` still scored through another path.
        if (row.type !== 'ArrayLiteral') continue;
        if (row.elements.length !== rows) return astArg;
      }
    } else if (covAst.type === 'Identifier') {
      const cb = out.get(covAst.name);
      if (!cb) return astArg;   // formal / placeholder cov → composite scope
      const ct = cb.inferredType;
      if (ct && ct.kind === 'array') {
        if (ct.rank !== 2) return astArg;            // visibly not a matrix
        if (D != null && Number.isInteger(ct.shape[1])
            && ct.shape[1] !== D) return astArg;     // visibly mismatched
      } else if (ct && ct.kind !== 'deferred' && ct.kind !== 'any') {
        return astArg;                               // visibly not an array
      }
    }
    // (inline non-ref cov with unknown shape: lower — runtime checks own it)
    // §08's synthesized factor is an ordinary value. Let post-lift phase
    // analysis decide whether FixedValues can own it; locals stay inline.
    let factorName: string | undefined;
    if (!containsHoleOrPlaceholder(covAst) && !__containsFormalRef(covAst, out)) {
      factorName = freshCholeskyName();
      out.set(factorName, makeSyntheticBinding(factorName, {
        type: 'CallExpr',
        callee: makeIdent('lower_cholesky', astArg.loc),
        builtin: true,
        args: [cloneAst(covAst)],
        loc: astArg.loc,
      }));
    }
    // Emit the synthetic bijection binding `__bij_N`. AST shape is the
    // same identity-stub form used in test/bijection-registry-
    // dispatch.test.ts — `fn(_)` for forward AND inverse, scalar 0
    // for log-volume. The bijection registry's affine entry provides
    // the real implementation; the AST stubs satisfy the additive-
    // invariant (resolveFnBody must still find a callable body even
    // when registryName is set).
    //
    // The fn(_) sub-expressions MUST be pre-hoisted to anon bindings
    // so buildDerivations' bijection-construction loop
    // (derivations.ts:159-179) sees args[0] and args[1] as
    // Identifiers. Synthetic bindings inserted into `out` during the
    // inlineUserCall loop bypass the per-binding visit() pass that
    // would normally hoist them via inlineBijectionLift.
    const fwdAnon = freshName();
    out.set(fwdAnon, makeSyntheticBinding(fwdAnon, makeFnHole(astArg.loc)));
    const invAnon = freshName();
    out.set(invAnon, makeSyntheticBinding(invAnon, makeFnHole(astArg.loc)));
    const bijAst = {
      type: 'CallExpr',
      callee: makeIdent('bijection', astArg.loc),
      args: [
        makeIdent(fwdAnon, astArg.loc),
        makeIdent(invAnon, astArg.loc),
        makeNumLit(0, astArg.loc),
      ],
      loc: astArg.loc,
    };
    const bijName = freshBijName();
    const bijBinding = makeSyntheticBinding(bijName, bijAst);
    // STEP-1 patched inferSyntheticType to return 'bijection' for this
    // AST head; if the patch is in place, bijBinding.type ==='bijection'.
    // Side-channel marker for buildDerivations' bijection-construction
    // loop (derivations.ts:159-179) to forward registryName +
    // paramIRs onto binding.bijection. The marker carries the lowered
    // IR for mu and cov so the materialiser-time resolveIRToValue
    // pass evaluates them through their actual binding refs (closed
    // over the user's surface bindings, not a copy).
    (bijBinding as any).__mvnormalLowering = {
      muIR:  lowerExpr(cloneAst(muAst),  liftLowerCtx),
      covIR: lowerExpr(cloneAst(covAst), liftLowerCtx),
      factorName,
    };
    out.set(bijName, bijBinding);
    // Emit the synthetic iid base binding `__iid_N`. The inner
    // `Normal(mu=0, sigma=1)` MUST be pre-hoisted to an anon binding
    // so classifyIid's `resolveMeasureBaseName(ast.args[0], bindings)`
    // sees an Identifier (the only shape it admits besides
    // `lawof(<ref>)`). Same pattern as fwd/inv fn stubs above.
    const normalAst = {
      type: 'CallExpr',
      callee: makeIdent('Normal', astArg.loc),
      args: [
        { type: 'KeywordArg', name: 'mu',
          value: makeNumLit(0, astArg.loc),
          loc: astArg.loc },
        { type: 'KeywordArg', name: 'sigma',
          value: makeNumLit(1, astArg.loc),
          loc: astArg.loc },
      ],
      loc: astArg.loc,
    };
    const normalAnon = freshName();
    out.set(normalAnon, makeSyntheticBinding(normalAnon, normalAst));
    const iidAst = {
      type: 'CallExpr',
      callee: makeIdent('iid', astArg.loc),
      args: [
        makeIdent(normalAnon, astArg.loc),
        countAst,
      ],
      loc: astArg.loc,
    };
    const iidName = freshIidName();
    out.set(iidName, makeSyntheticBinding(iidName, iidAst));
    // Rewrite the original MvNormal call IN PLACE — the caller's
    // slot (e.g. the user's binding X = MvNormal(...)) now references
    // pushfwd(__bij_N, __iid_N).
    measureConstructors.set(astArg, { ...astArg });
    astArg.callee = makeIdent('pushfwd', astArg.loc);
    astArg.args = [
      makeIdent(bijName, astArg.loc),
      makeIdent(iidName, astArg.loc),
    ];
    if (astArg.kwargs) delete astArg.kwargs;
    return astArg;
  }

  /**
   * Static event dim D of an affine map's [D,D] scale matrix, or null when it
   * is not statically known. A literal / ref-to-literal matrix resolves via
   * `__discoveredMvNormalD`; a named shape-preserving square op like
   * `Lc = lower_cholesky(cov)` has a %dynamic result type, so D comes from
   * the op's (concrete-shape) argument instead.
   *
   * Shared by the `locscale` and `pushfwd` affine lifts — one discovery rule
   * so both spellings route on identical static evidence.
   */
  function __affineScaleD(e: any): number | null {
    const direct = __discoveredMvNormalD(e, out, 2);
    if (direct != null) return direct;
    if (e && e.type === 'Identifier') {
      const b = out.get(e.name);
      const rhs = b && b.node && b.node.value;
      if (rhs && rhs.type === 'CallExpr' && rhs.callee
          && rhs.callee.type === 'Identifier'
          && SHAPE_PRESERVING_SQUARE_OPS.has(rhs.callee.name)
          && Array.isArray(rhs.args) && rhs.args.length >= 1) {
        return __discoveredMvNormalD(rhs.args[0], out, 2);
      }
    }
    return null;
  }

  /**
   * Static iid count of an affine pushforward's base — `iid(<dist>, K)` with
   * a NumberLiteral size, or a ref chain to such. Null when K is not
   * statically an integer, in which case the caller routes on the scale
   * shape alone and the count reconciles at materialise time.
   */
  function __affineBaseIidCount(e: any): number | null {
    if (!e) return null;
    if (e.type === 'CallExpr' && e.callee && e.callee.type === 'Identifier'
        && e.callee.name === 'iid' && Array.isArray(e.args)) {
      const positional = e.args.filter((a: any) => !(a && a.type === 'KeywordArg'));
      const sizeArg = positional[1];
      if (sizeArg && sizeArg.type === 'NumberLiteral'
          && Number.isInteger(sizeArg.value)) {
        return sizeArg.value;
      }
      return null;
    }
    if (e.type === 'Identifier') {
      const b = out.get(e.name);
      const rhs = b && b.node && b.node.value;
      if (rhs) return __affineBaseIidCount(rhs);
    }
    /* c8 ignore start */
    // Defensive tail: both callers gate on the base being an iid call or a
    // ref chain to one (locscale through the analyzer pre-pass, pushfwd
    // through __affineBaseIsIid), both resolved above. This falls through
    // only for a binding with no node.value.
    return null;
    /* c8 ignore stop */
  }

  /**
   * True when an affine pushforward's base is structurally an `iid(...)` —
   * the call itself, or a ref chain to it. The affine registry's density path
   * requires a base that scores as `iid(<scalar>, D)`, and unlike `locscale`
   * (whose analyzer pre-pass rejects a non-iid base up front) the explicit
   * `pushfwd` spelling accepts any measure, so the lift must check here.
   */
  function __affineBaseIsIid(e: any): boolean {
    if (!e) return false;
    if (e.type === 'CallExpr') {
      return !!e.callee && e.callee.type === 'Identifier'
        && e.callee.name === 'iid';
    }
    if (e.type === 'Identifier') {
      const b = out.get(e.name);
      const rhs = b && b.node && b.node.value;
      return !!rhs && __affineBaseIsIid(rhs);
    }
    /* c8 ignore start */
    // Defensive tail: a measure-position argument is a call or a ref, both
    // resolved above.
    return false;
    /* c8 ignore stop */
  }

  // Route vector bases with a known square scale through the affine registry.
  function inlineLocscaleAffineLift(astArg: any) {
    if (!astArg || astArg.type !== 'CallExpr') return astArg;
    if (!astArg.callee || astArg.callee.type !== 'Identifier') return astArg;
    if (astArg.callee.name !== 'locscale') return astArg;
    const args = astArg.args || [];
    if (args.length !== 3) return astArg;
    if (args.some((a: any) => a && a.type === 'KeywordArg')) return astArg;
    const baseAst = args[0], shiftAst = args[1], scaleAst = args[2];
    if (__knownAstType(scaleAst)?.kind === 'scalar') {
      return __routeLocscaleScalarScale(astArg, baseAst, shiftAst, scaleAst);
    }
    // Static shape gate (mirror MvNormal's cov/mu discovery): scale [D,D],
    // shift [D]. A non-square scale, or one whose D cannot be discovered,
    // falls to the buildDerivations safety net rather than reaching the
    // affine bijection.
    const matrix = __knownAstType(scaleAst);
    const square = !containsHoleOrPlaceholder(shiftAst) && !__containsFormalRef(shiftAst, out)
      && matrix?.rank === 2 && matrix.shape?.[0] === matrix.shape?.[1] && Number.isInteger(matrix.shape?.[0]);
    const D = square ? matrix.shape[0] : __affineScaleD(scaleAst);
    if (D == null || !Number.isInteger(D) || D < 1) return astArg;
    const shiftD = __discoveredMvNormalD(shiftAst, out, 1);
    if (shiftD !== D) return astArg;
    // Square-confirm scale: literal-form gets the full square-[D,D]
    // structural check exactly as inlineMvNormalLift confirms cov; a ref to a
    // statically-square rank-2 array is confirmed via its inferredType; a ref
    // to a shape-preserving square op (lower_cholesky etc.) was already
    // square-confirmed by discoverScaleD reading the op's concrete-[D,D]
    // argument, so it passes here.
    const scaleLit = __resolveLiteralArrayRef(scaleAst, out);
    if (scaleLit) {
      if (scaleLit.elements.length !== D) return astArg;
      for (const row of scaleLit.elements) {
        if (!row || row.type !== 'ArrayLiteral'
            || row.elements.length !== D) return astArg;
      }
    } else if (scaleAst.type === 'Identifier') {
      const cb = out.get(scaleAst.name);
      const ct = cb && cb.inferredType;
      const isSquareRefType = ct && ct.kind === 'array' && ct.rank === 2
        && Number.isInteger(ct.shape[1]) && ct.shape[1] === D;
      // A shape-preserving square-op ref (lower_cholesky etc.) has a
      // %dynamic-shape inferredType but was square-confirmed via its
      // argument in discoverScaleD; admit it.
      const rhs = cb && cb.node && cb.node.value;
      const isSquareOpRef = rhs && rhs.type === 'CallExpr' && rhs.callee
        && rhs.callee.type === 'Identifier'
        && SHAPE_PRESERVING_SQUARE_OPS.has(rhs.callee.name);
      // Defensive: discoverScaleD only returns a valid D for an Identifier
      // scale via the square-op path (→ isSquareOpRef) or via a square rank-2
      // inferredType (→ isSquareRefType), so a named ref that reaches here with
      // valid D already satisfies one of the two predicates.
      /* c8 ignore start */
      if (!isSquareRefType && !isSquareOpRef) {
        return astArg;   // not a statically square [D,D] ref → fallback
      }
      /* c8 ignore stop */
    } else if (!square) {
      return astArg;
    }
    // Reconcile the iid BASE dimension against the scale dimension D: the
    // affine map scale@x + shift needs a length-D base. Discover the base's
    // static iid count K — base is `iid(<dist>, K)` with a NumberLiteral size
    // arg, or a 1-level ref to such (resolved through `out`). When K is
    // statically known and !== D, DO NOT route: return unchanged so the
    // unrouted `op:'locscale'` reaches the buildDerivations safety net, which
    // throws the clean locscale-tagged error rather than letting a
    // length-mismatched base reach the registry density (a cryptic
    // "value exhausted"). When K can't be determined statically, route as
    // before.
    const baseK = __affineBaseIidCount(baseAst);
    if (baseK != null && baseK !== D) return astArg;   // → buildDerivations safety net
    // Synthetic bijection stub (identical to MvNormal): fn-hole fwd/inv +
    // scalar-0 log-volume, pre-hoisted to anon bindings so derivations'
    // bijection-construction loop sees Identifiers.
    const fwdAnon = freshName();
    out.set(fwdAnon, makeSyntheticBinding(fwdAnon, makeFnHole(astArg.loc)));
    const invAnon = freshName();
    out.set(invAnon, makeSyntheticBinding(invAnon, makeFnHole(astArg.loc)));
    const bijAst = {
      type: 'CallExpr',
      callee: makeIdent('bijection', astArg.loc),
      args: [
        makeIdent(fwdAnon, astArg.loc),
        makeIdent(invAnon, astArg.loc),
        makeNumLit(0, astArg.loc),
      ],
      loc: astArg.loc,
    };
    const bijName = freshBijName();
    const bijBinding = makeSyntheticBinding(bijName, bijAst);
    // Side-channel marker for buildDerivations' bijection-construction loop
    // to forward registryName + paramIRs onto binding.bijection. L is the
    // scale matrix DIRECTLY (no lower_cholesky wrap); b is the shift vector.
    (bijBinding as any).__locscaleAffineLowering = {
      LIR: lowerExpr(cloneAst(scaleAst), liftLowerCtx),   // scale matrix directly
      bIR: lowerExpr(cloneAst(shiftAst), liftLowerCtx),   // shift vector
    };
    out.set(bijName, bijBinding);
    // Hoist the base and any inner measure calls.
    const baseRef = liftMeasure(baseAst);
    measureConstructors.set(astArg, { ...astArg });
    astArg.callee = makeIdent('pushfwd', astArg.loc);
    astArg.args = [makeIdent(bijName, astArg.loc), baseRef];
    if (astArg.kwargs) delete astArg.kwargs;
    return astArg;
  }

  /**
   * §06 `locscale(m, shift, scale)` with a scalar scale and a vector shift over
   * a vector law is the uniform map `scale .* x .+ shift`, so it takes the pushforward's
   * diagonal route. The scale and shift stay the user's own operands, so a
   * drawn scale is a live per-atom coefficient: a reified callable cannot
   * capture a draw, but a measure's parameters can be draws. A call the route
   * does not take is returned unchanged for the derivations safety net.
   */
  function __routeLocscaleScalarScale(astArg: any, baseAst: any, shiftAst: any, scaleAst: any) {
    // A scalar shift over a vector variate is a typeinfer refusal (§07 `add`).
    if (__knownAstType(shiftAst)?.kind !== 'array') return astArg;
    const loc = astArg.loc;
    const x = { type: 'Placeholder', name: 'x', loc };
    const body = {
      type: 'BinaryExpr', op: '+', broadcast: true, loc,
      left: { type: 'BinaryExpr', op: '*', broadcast: true, left: scaleAst, right: x, loc },
      right: shiftAst,
    };
    const f = {
      type: 'CallExpr', callee: makeIdent('functionof', loc), builtin: true, loc,
      args: [body, { type: 'KeywordArg', name: 'x', value: x, loc }],
    };
    const constructor = { ...astArg };
    const call = { type: 'CallExpr', callee: makeIdent('pushfwd', loc), args: [f, baseAst], loc };
    if (!__routeVectorAffineBroadcast(call, baseAst, { param: 'x', body }, true)) return astArg;
    // A registry error, such as a zero scale at an atom, names locscale.
    out.get(call.args[0].name).__pushfwdDiagonalAffineLowering.label = 'locscale';
    // Keep the constructor's shift and scale dependencies: a drawn scale makes
    // the resulting measure stochastic although the synthetic map is fixed.
    measureConstructors.set(astArg, constructor);
    astArg.callee = makeIdent('pushfwd', loc);
    astArg.args = call.args;
    if (astArg.kwargs) delete astArg.kwargs;
    return astArg;
  }

  /**
   * Route the EXPLICIT matrix-vector affine spelling
   * `pushfwd(x -> L * x + b, iid(<scalar dist>, D))` through the same
   * affine-registry pushfwd `locscale` and `MvNormal` already lower to.
   *
   * Spec §06 "Engine contract for `pushfwd` density evaluation" case 1 lists
   * "matrix-vector affine maps such as `mu + lower_cholesky(cov) * _`" among
   * the built-in bijections every conforming engine must recognize by name,
   * so this spelling owes an analytic density. Recognizing it here also
   * keeps the sample side on the registry's atom-batched forward, which
   * consumes the base's `[N, D]` atom batch whole.
   *
   * Gate — every condition static, else the call is returned unchanged:
   *   - f resolves (inline, or through a 1-level named ref) to
   *     `functionof(<body>, p = <p>)` with exactly one parameter;
   *   - body is `L * p + b` or `b + L * p`, with `p` the multiplicand's
   *     RIGHT operand (a matrix-vector product, not `p * L`);
   *   - L is a square `[D,D]` and b a `[D]` vector, by the same discovery
   *     locscale's scale and shift use;
   *   - the base's static iid count, when known, is D.
   *
   * A body that is not a matrix-vector affine map falls through to
   * `__routeScalarAffinePushfwd`, which covers the scalar-factor spellings
   * (`s * x + b` and friends) by synthesising `L = s * eye(D)`.
   *
   * A call that fails both gates keeps its plain-pushfwd lowering: sampling
   * runs f's body over the base atoms, and density reports the §06 case-3
   * static error unless the user annotated f with `bijection`.
   */
  function inlinePushfwdAffineLift(astArg: any) {
    if (!astArg || astArg.type !== 'CallExpr') return astArg;
    if (!astArg.callee || astArg.callee.type !== 'Identifier') return astArg;
    if (astArg.callee.name !== 'pushfwd') return astArg;
    const args = astArg.args || [];
    if (args.length !== 2) return astArg;
    if (args.some((a: any) => a && a.type === 'KeywordArg')) return astArg;
    const fAst = args[0], baseAst = args[1];
    // Every spelling of a uniform map reaches the diagonal route through the
    // normal form. The matrix and iid scalar routes below read the map as written.
    const normal = __normalizedUnaryCallable(fAst);
    const componentwise = normal && __routeVectorAffineBroadcast(astArg, baseAst, normal);
    if (componentwise) return componentwise;
    const fn = __resolveFunctionofRef(fAst);
    if (!fn) return astArg;
    const affine = __matchAffineBody(fn.body, fn.param);
    // `2.0 * x + b` matches the matrix body shape too — only the scale tells
    // the two apart — so a statically-scalar scale goes to the scalar route,
    // which synthesises `L = s * eye(D)`. Everything else keeps the
    // matrix-vector gate below.
    if (!affine || __staticNonzeroScalar(affine.scaleAst)) {
      return __routeScalarAffinePushfwd(astArg, baseAst, fn);
    }
    const D = __affineScaleD(affine.scaleAst);
    if (D == null || !Number.isInteger(D) || D < 1) return astArg;
    if (__discoveredMvNormalD(affine.shiftAst, out, 1) !== D) return astArg;
    // Square-confirm the scale. __affineScaleD reads only the LEADING dim, so
    // a [D, k] scale reaches here with D rows and a wrong column count; a
    // non-endomorphism is not a bijection and must not route. A literal is
    // confirmed structurally; a named rank-2 ref is confirmed through its
    // inferredType; a named shape-preserving square op was already confirmed
    // by __affineScaleD reading the op's concrete-[D,D] argument.
    const scaleLit = __resolveLiteralArrayRef(affine.scaleAst, out);
    if (scaleLit) {
      if (scaleLit.elements.length !== D) return astArg;
      for (const row of scaleLit.elements) {
        if (!row || row.type !== 'ArrayLiteral'
            || row.elements.length !== D) return astArg;
      }
    } else if (affine.scaleAst.type === 'Identifier') {
      const sb = out.get(affine.scaleAst.name);
      const st = sb && sb.inferredType;
      const isSquareRefType = st && st.kind === 'array' && st.rank === 2
        && Number.isInteger(st.shape[1]) && st.shape[1] === D;
      const rhs = sb && sb.node && sb.node.value;
      const isSquareOpRef = rhs && rhs.type === 'CallExpr' && rhs.callee
        && rhs.callee.type === 'Identifier'
        && SHAPE_PRESERVING_SQUARE_OPS.has(rhs.callee.name);
      if (!isSquareRefType && !isSquareOpRef) return astArg;
    /* c8 ignore start */
    // Defensive: __affineScaleD resolves D only from an ArrayLiteral (which
    // takes the scaleLit branch) or an Identifier, so a scale of any other
    // shape — an inline `lower_cholesky(...)` call, say — leaves D null and
    // returns at the D check above, before this else.
    } else {
      return astArg;
    }
    /* c8 ignore stop */
    // The registry's density path scores the base as `iid(<scalar>, D)`, and
    // the affine map L@x + b needs a length-D variate. Route only an iid
    // base, and only when its statically-known count is D — a count that
    // disagrees, or a non-iid base, keeps the plain-pushfwd lowering, which
    // reports on its own terms instead of being handed a wrong variate.
    if (!__affineBaseIsIid(baseAst)) return astArg;
    const baseK = __affineBaseIidCount(baseAst);
    if (baseK != null && baseK !== D) return astArg;
    // L is the user's own matrix (no lower_cholesky wrap — unlike MvNormal,
    // which is given cov); b is the shift vector.
    return __emitAffineRegistryPushfwd(astArg, baseAst,
      affine.scaleAst, affine.shiftAst);
  }

  /**
   * §04 broadcasting and §06 pushfwd: recognize a scalar affine map over a
   * numeric vector without moving the map across the base's trace boundary.
   * The diagonal registry keeps shared parameters outside reified iid copies
   * and stores one scale per atom rather than a dense diagonal matrix.
   */
  function __routeVectorAffineBroadcast(astArg: any, baseAst: any, fn: any, typedScale = false) {
    const m = __matchScalarAffineBody(fn.body, fn.param, true);
    if (!m) return null;
    const domain = __knownAstType(baseAst)?.domain;
    if (domain?.kind !== 'array' || domain.rank !== 1
        || domain.elem?.kind !== 'scalar'
        || !['real', 'integer', 'boolean'].includes(domain.elem.prim)) return null;
    // A shift is a scalar under a dotted `.+`, or a vector of the variate's
    // length, dotted or not (§07 `add` of two vectors).
    const shiftType = m.shiftAst && __knownAstType(m.shiftAst);
    const vectorShift = !!shiftType && shiftType.kind === 'array' && shiftType.rank === 1
      && shiftType.elem?.kind === 'scalar' && ['real', 'integer'].includes(shiftType.elem.prim)
      && !(Number.isInteger(shiftType.shape?.[0]) && Number.isInteger(domain.shape[0])
        && shiftType.shape[0] !== domain.shape[0]);
    // §07 `mul` admits scalar-vector and `neg` an array, so an undotted scale or
    // negation is the same uniform map as its dotted spelling, and an undotted
    // vector shift is a vector `add`. Over an iid base the undotted map keeps the
    // scalar route (`__routeScalarAffinePushfwd`), which takes a vector shift too.
    if (!m.broadcast && ((m.shiftAst && !vectorShift) || __affineBaseIsIid(baseAst))) return null;
    // `typedScale`: the caller has typed the scale scalar and refused a literal
    // zero, so an expression such as `2.0 * tau` is a live coefficient too.
    if (m.scaleAst && !typedScale && !__staticNonzeroScalar(m.scaleAst)) return null;
    if (m.shiftAst && !vectorShift && (!m.broadcastShift || !__staticScalar(m.shiftAst))) return null;
    const loc = astArg.loc;
    let sizeAst: any;
    if (Number.isInteger(domain.shape[0]) && domain.shape[0] >= 0) {
      sizeAst = makeNumLit(domain.shape[0], loc);
    } else {
      // A data-derived iid count can be unknown to shape inference but is
      // still the exact event extent. Other dynamic vector laws fall through.
      if (!__affineBaseIsIid(baseAst)) return null;
      let base = baseAst;
      while (base.type === 'Identifier') base = out.get(base.name).node.value;
      sizeAst = base.args[1];
      if (__knownAstType(sizeAst)?.kind !== 'scalar') return null;
    }
    const signed = (e: any, negative: boolean) => negative
      ? { type: 'UnaryExpr', op: '-', operand: cloneAst(e), loc }
      : cloneAst(e);
    const scaleAst = signed(m.scaleAst || makeNumLit(1, loc), m.negate);
    const shiftAst = signed(m.shiftAst || makeNumLit(0, loc), m.negateShift);
    return __emitAffineRegistryPushfwd(astArg, baseAst, scaleAst, shiftAst, sizeAst, vectorShift);
  }

  /**
   * Route `pushfwd(f, base)` to the affine registry. A supplied size selects
   * the scalar-coefficient diagonal representation; otherwise L and b are a
   * matrix and vector. Mutates `astArg` in place and returns it.
   *
   * Shared by the matrix-vector spelling (`x -> L * x + b`, where LAst/bAst are
   * the user's own operands) and the scalar spelling (`x -> s * x + b`, where
   * LAst is a synthesised `s * eye(D)`). Both owe an analytic density under
   * spec §06 "Engine contract for `pushfwd` density evaluation" case 1, and
   * both want the registry's atom-batched forward on the sample side.
   */
  function __emitAffineRegistryPushfwd(astArg: any, baseAst: any,
                                       LAst: any, bAst: any, sizeAst: any = null,
                                       vectorShift = false) {
    // Synthetic bijection + registry marker, shaped like the locscale and
    // MvNormal lowerings. The registry supplies inverse and volume; pre-hoist
    // the callable slots so derivations' construction loop sees Identifiers.
    const fwdAnon = freshName();
    // Keep the actual broadcast map for the sampler's non-registry fallback
    // (a reified vector need not carry the iid outerRank storage marker).
    let forwardAst = makeFnHole(astArg.loc);
    if (sizeAst) {
      const f = astArg.args[0];
      // A bare built-in name has no binding: its forward is `fn(f(_))`.
      forwardAst = cloneAst(f.type === 'Identifier'
        ? (out.get(f.name)?.node?.value || builtinAsFn(f)) : f);
    }
    out.set(fwdAnon, makeSyntheticBinding(fwdAnon, forwardAst));
    const invAnon = freshName();
    out.set(invAnon, makeSyntheticBinding(invAnon, makeFnHole(astArg.loc)));
    const bijAst = {
      type: 'CallExpr',
      callee: makeIdent('bijection', astArg.loc),
      args: [
        makeIdent(fwdAnon, astArg.loc),
        makeIdent(invAnon, astArg.loc),
        makeNumLit(0, astArg.loc),
      ],
      loc: astArg.loc,
    };
    const bijName = freshBijName();
    const bijBinding = makeSyntheticBinding(bijName, bijAst);
    if (sizeAst) {
      // The registry's live-parameter resolver consumes direct binding refs.
      // Hoist signed coefficients so `mu .- scale .* x` retains a live scale.
      const coefficientIR = (a: any) => lowerExpr(
        a.type === 'Identifier' || a.type === 'NumberLiteral' ? cloneAst(a)
          : finishLiftMeasure(cloneAst(a)), liftLowerCtx);
      (bijBinding as any).__pushfwdDiagonalAffineLowering = vectorShift
        ? { scaleIR: coefficientIR(LAst), shiftVectorIR: coefficientIR(bAst),
          sizeIR: coefficientIR(sizeAst) }
        : { scaleIR: coefficientIR(LAst), shiftIR: coefficientIR(bAst),
          sizeIR: coefficientIR(sizeAst) };
    } else {
      (bijBinding as any).__pushfwdAffineLowering = {
        LIR: lowerExpr(cloneAst(LAst), liftLowerCtx),
        bIR: lowerExpr(cloneAst(bAst), liftLowerCtx),
      };
    }
    out.set(bijName, bijBinding);
    // Hoist the base without moving the map into it: reified iid copies keep
    // their original ancestry, and a named base retains its existing identity.
    const baseRef = liftMeasure(baseAst);
    astArg.args = [makeIdent(bijName, astArg.loc), baseRef];
    return astArg;
  }

  /**
   * Resolve an f-position argument to `{ param, body }` when it is a
   * single-parameter `functionof(<body>, p = <p>)` — the shape both the
   * lambda syntax `x -> …` and an explicit `functionof` parse to — either
   * inline or through a 1-level named ref. Null for anything else.
   */
  /**
   * One normal form for a one-input map ahead of the affine matchers, so every
   * spelling of the same map reaches them alike. The callable may be
   * `functionof(body, x = …)`, `fn(body)` with exactly one hole, a binding of
   * either, or a bare built-in name `f` (the `fn(f(_))` of §06's example). In
   * the body, `neg(e)` is `-e` (§07 `neg`), and a division by a static nonzero
   * scalar is a multiplication by its reciprocal (§07 `divide` admits
   * array-scalar). Returns a fresh body; the user's AST is not changed.
   */
  function __normalizedUnaryCallable(fAst: any): { param: string; body: any } | null {
    const fn = __resolveFunctionofRef(fAst) || __resolveOneHoleFn(fAst);
    return fn && { param: fn.param, body: __affineNormalForm(cloneAst(fn.body)) };
  }

  function __resolveOneHoleFn(ast: any): { param: string; body: any } | null {
    let e = ast;
    if (e?.type === 'Identifier') {
      const b = out.get(e.name);
      e = b ? b.node?.value
        : !bindings.has(e.name) && BUILTIN_FUNCTIONS.has(e.name) ? builtinAsFn(e) : null;
    }
    if (e?.type !== 'CallExpr' || e.callee?.type !== 'Identifier' || e.callee.name !== 'fn'
        || e.args?.length !== 1) return null;
    const param = '%affine_variate';
    let holes = 0;
    const replace = (node: any): any => {
      if (!node || typeof node !== 'object') return node;
      if (node.type === 'Hole') { holes++; return { type: 'Placeholder', name: param, loc: node.loc }; }
      // Nested reifiers own their holes.
      if (node.type === 'CallExpr' && ['fn', 'functionof', 'kernelof'].includes(node.callee?.name)) return node;
      const copy: any = Array.isArray(node) ? [] : {};
      for (const k of Object.keys(node)) copy[k] = k === 'loc' ? node[k] : replace(node[k]);
      return copy;
    };
    const body = replace(e.args[0]);
    return holes === 1 ? { param, body } : null;
  }

  // `neg(e)` → `-e`; `e / s` → `e * (1 / s)` for a static nonzero scalar s,
  // folded when s is a literal. Bottom-up, so nested spellings normalise too.
  function __affineNormalForm(node: any): any {
    if (!node || typeof node !== 'object') return node;
    for (const k of Object.keys(node)) {
      if (k === 'loc') continue;
      node[k] = Array.isArray(node[k]) ? node[k].map(__affineNormalForm) : __affineNormalForm(node[k]);
    }
    if (node.type === 'CallExpr' && node.callee?.type === 'Identifier' && node.callee.name === 'neg'
        && !bindings.has('neg') && !out.has('neg')
        && node.args?.length === 1 && node.args[0]?.type !== 'KeywordArg') {
      return { type: 'UnaryExpr', op: '-', operand: node.args[0], loc: node.loc };
    }
    if (node.type === 'BinaryExpr' && node.op === '/' && __staticNonzeroScalar(node.right)) {
      return { ...node, op: '*', right: __reciprocal(node.right) };
    }
    return node;
  }

  function __reciprocal(s: any): any {
    let sign = 1, inner = s;
    while (inner.type === 'UnaryExpr' && inner.op === '-') { sign = -sign; inner = inner.operand; }
    if (inner.type === 'NumberLiteral') return makeNumLit(sign / inner.value, s.loc);
    return { type: 'BinaryExpr', op: '/', left: makeNumLit(sign, s.loc), right: inner, loc: s.loc };
  }

  function __resolveFunctionofRef(ast: any): { param: string; body: any } | null {
    let e = ast;
    if (e && e.type === 'Identifier') {
      const b = out.get(e.name);
      e = b && b.node && b.node.value;
    }
    if (!e || e.type !== 'CallExpr' || !e.callee
        || e.callee.type !== 'Identifier'
        || e.callee.name !== 'functionof') return null;
    const fargs = e.args || [];
    const positional = fargs.filter((a: any) => !(a && a.type === 'KeywordArg'));
    const kw = fargs.filter((a: any) => a && a.type === 'KeywordArg');
    if (positional.length !== 1 || kw.length !== 1) return null;
    if (!kw[0].name) return null;
    return { param: kw[0].name, body: positional[0] };
  }

  /**
   * Match an affine body `L * p + b` / `b + L * p` over the parameter named
   * `param`, returning `{ scaleAst, shiftAst }`. The parameter must be the
   * multiplicand's RIGHT operand: `L * p` is the matrix-vector product the
   * affine registry implements, while `p * L` is a different map. The
   * parameter must not appear anywhere else in the body — a second
   * occurrence makes the map non-affine in p.
   */
  function __matchAffineBody(body: any, param: string):
      { scaleAst: any; shiftAst: any } | null {
    if (!body || body.type !== 'BinaryExpr' || body.op !== '+') return null;
    for (const [mulSide, shiftSide] of [
      [body.left, body.right], [body.right, body.left]] as any[]) {
      if (!mulSide || mulSide.type !== 'BinaryExpr' || mulSide.op !== '*') continue;
      if (!__isParamRef(mulSide.right, param)) continue;
      if (__mentionsParam(mulSide.left, param)) continue;
      if (__mentionsParam(shiftSide, param)) continue;
      return { scaleAst: mulSide.left, shiftAst: shiftSide };
    }
    return null;
  }

  // A leaf naming the function's parameter. The lambda surface spells it as
  // a Placeholder; an explicit `functionof` body may name it as an ordinary
  // Identifier.
  function __isParamRef(ast: any, param: string): boolean {
    return !!ast && (ast.type === 'Placeholder' || ast.type === 'Identifier')
      && ast.name === param;
  }

  function __mentionsParam(ast: any, param: string): boolean {
    let found = false;
    (function walk(n: any) {
      if (found || !n || typeof n !== 'object') return;
      if (Array.isArray(n)) { for (const x of n) walk(x); return; }
      if (__isParamRef(n, param)) { found = true; return; }
      for (const k of Object.keys(n)) {
        if (k === 'loc') continue;
        walk(n[k]);
      }
    })(ast);
    return found;
  }

  /**
   * Route the SCALAR-affine pushforward spelling over a vector base —
   * `pushfwd(x -> s * x + b, iid(<scalar dist>, D))` and its sign- and
   * shift-free variants — through the same affine-registry pushfwd the
   * matrix-vector spelling uses, by synthesising `L = s * eye(D)` and
   * `b = zeros(D)` where the user wrote no matrix or no shift.
   *
   * Spec §06 "Engine contract for `pushfwd` density evaluation" case 1 requires
   * every conforming engine to recognize "affine maps composed from
   * `add`/`sub`/`neg`/`mul`/`divide`" by name, so this spelling owes an
   * analytic density. Without the route, density consumed one scalar from the
   * length-D variate ("scalar leaf has no entry to consume") for a rescale, and
   * threw "per-atom or vector-valued bijections not yet supported here" for a
   * vector shift.
   *
   * Gate — every condition static, else the call is returned unchanged:
   *   - the body matches `__matchScalarAffineBody`;
   *   - the base is an `iid(...)` whose count D is a statically-known integer,
   *     since D is what `eye(D)` / `zeros(D)` are synthesised from;
   *   - the scalar factor, when present, is statically scalar and nonzero (a
   *     zero factor is a singular map, not a bijection);
   *   - the shift, when present, is a statically-discovered length-D vector.
   *     §07 `add` takes "scalars or arrays of same shape", so a SCALAR shift
   *     over a vector base is not a legal map and must not route.
   */
  function __routeScalarAffinePushfwd(astArg: any, baseAst: any, fn: any) {
    const m = __matchScalarAffineBody(fn.body, fn.param);
    if (!m) return astArg;
    if (!__affineBaseIsIid(baseAst)) return astArg;
    const D = __affineBaseIidCount(baseAst);
    if (D == null || !Number.isInteger(D) || D < 1) return astArg;
    if (m.scaleAst && !__staticNonzeroScalar(m.scaleAst)) return astArg;
    if (m.shiftAst && __discoveredMvNormalD(m.shiftAst, out, 1) !== D) {
      return astArg;
    }
    const loc = astArg.loc;
    // Every spelling lowers to `L = <scalar factor> * eye(D)`, so the registry
    // sees one [D,D] shape whichever way the user wrote the rescale. The sign
    // of the linear part rides on the factor, so L never needs a matrix
    // negation and an unscaled negated map gets the literal factor -1.
    let factor: any;
    if (!m.scaleAst) {
      factor = makeNumLit(m.negate ? -1 : 1, loc);
    } else if (m.negate) {
      factor = { type: 'UnaryExpr', op: '-', operand: m.scaleAst, loc };
    } else {
      factor = m.scaleAst;
    }
    const LAst = {
      type: 'BinaryExpr', op: '*', left: factor,
      right: {
        type: 'CallExpr', callee: makeIdent('eye', loc),
        args: [makeNumLit(D, loc)], loc,
      },
      loc,
    };
    const zerosD = {
      type: 'CallExpr', callee: makeIdent('zeros', loc),
      args: [makeNumLit(D, loc)], loc,
    };
    let bAst: any;
    if (!m.shiftAst) {
      bAst = zerosD;
    } else if (m.negateShift) {
      // `zeros(D) - b`, not `-b`: materialise resolves the shift through
      // `ir-shared.resolveIRToValue`, whose `neg` (and `mul`) fold a
      // vector-valued binding ref to NaN / null, while `sub` coerces it.
      bAst = { type: 'BinaryExpr', op: '-', left: zerosD, right: m.shiftAst, loc };
    } else {
      bAst = m.shiftAst;
    }
    return __emitAffineRegistryPushfwd(astArg, baseAst, LAst, bAst);
  }

  /**
   * Match a scalar-affine body over the parameter named `param` — a scalar
   * rescale of the parameter plus a vector shift, in any of these spellings:
   *
   *   x          s * x      x * s          (each optionally negated)
   *   <above> + b      b + <above>      <above> - b      b - <above>
   *
   * Returns `{ scaleAst, negate, shiftAst, negateShift }`, where a null
   * `scaleAst` means an unscaled parameter and a null `shiftAst` a shift-free
   * map. `negate` negates the linear part (`-x`, `b - x`); `negateShift`
   * negates the shift (`x - b`). The caller owns every shape and value check —
   * this matcher only decides the SYNTACTIC form.
   *
   * The parameter must occur exactly once: `s * x + x` is not affine in x.
   * Dotted operators are admitted only for the diagonal registry route, whose
   * scalar-coefficient checks distinguish broadcast shifts from array add.
   *
   * A division `x / s` reaches this matcher as `x * (1 / s)`:
   * `__normalizedUnaryCallable` rewrites a division by a static nonzero scalar
   * ahead of it (§07 `divide` admits array-scalar), and leaves any other
   * division to the general pushforward path.
   */
  function __matchScalarAffineBody(body: any, param: string, allowBroadcast = false): {
    scaleAst: any; negate: boolean;
    shiftAst: any; negateShift: boolean;
    broadcast: boolean; broadcastShift: boolean;
  } | null {
    // A null body cannot mention the parameter, so this also covers it.
    if (!__mentionsParam(body, param)) return null;
    if (body.broadcast && !allowBroadcast) return null;
    let broadcast = !!body.broadcast;
    const broadcastShift = !!body.broadcast
      && body.type === 'BinaryExpr' && (body.op === '+' || body.op === '-');
    // Peel the optional outer additive layer first: after this, `linear` holds
    // the (possibly negated) scalar-rescale part and the shift is settled.
    let linear = body, shiftAst: any = null, negateShift = false;
    let shiftNegatesLinear = false;
    if (body.type === 'BinaryExpr' && (body.op === '+' || body.op === '-')) {
      const leftHasParam = __mentionsParam(body.left, param);
      const rightHasParam = __mentionsParam(body.right, param);
      if (leftHasParam === rightHasParam) return null;   // both, or neither
      if (leftHasParam) {
        linear = body.left;
        shiftAst = body.right;
        negateShift = body.op === '-';
      } else {
        linear = body.right;
        shiftAst = body.left;
        // `b - <linear>` negates the linear part, not the shift.
        shiftNegatesLinear = body.op === '-';
      }
    }
    // Then peel any unary minuses off the linear part; each flips the sign.
    let negate = shiftNegatesLinear;
    while (linear && linear.type === 'UnaryExpr' && linear.op === '-') {
      if (linear.broadcast && !allowBroadcast) return null;
      broadcast ||= !!linear.broadcast;
      negate = !negate;
      linear = linear.operand;
    }
    /* c8 ignore start */
    // Defensive: the body is non-null (it mentions the parameter) and a peeled
    // `UnaryExpr` always carries an operand, so only a malformed AST lands
    // here. The guard keeps `.type` below off a null.
    if (!linear) return null;
    /* c8 ignore stop */
    // Finally the rescale itself: a bare parameter, or one scalar factor.
    if (__isParamRef(linear, param)) {
      return { scaleAst: null, negate, shiftAst, negateShift, broadcast, broadcastShift };
    }
    if (linear.type !== 'BinaryExpr' || (linear.broadcast && !allowBroadcast)) return null;
    broadcast ||= !!linear.broadcast;
    if (linear.op !== '*') return null;
    for (const [pSide, factor] of [
      [linear.left, linear.right], [linear.right, linear.left]] as any[]) {
      if (!__isParamRef(pSide, param)) continue;
      if (__mentionsParam(factor, param)) continue;
      return { scaleAst: factor, negate, shiftAst, negateShift, broadcast, broadcastShift };
    }
    return null;
  }

  /**
   * True when `e` is statically a scalar whose value is not zero — a literal
   * (with any number of leading unary minuses) or a ref whose inferredType is
   * `kind: 'scalar'`. A zero factor makes the affine map singular, so it is not
   * a bijection and must not reach the registry; a scalar-typed ref's value is
   * unknown here, exactly as a named matrix scale's singularity is.
   */
  function __staticNonzeroScalar(e: any): boolean {
    return __staticScalar(e, true);
  }

  // Scalar shape proof shared by affine scales and broadcast shifts. A shift
  // may be zero, while a known zero scale cannot define a bijection (§06).
  function __staticScalar(e: any, nonzero = false): boolean {
    let inner = e;
    while (inner && inner.type === 'UnaryExpr' && inner.op === '-') {
      inner = inner.operand;
    }
    /* c8 ignore start */
    // Defensive: every caller passes a real expression node, and a peeled
    // `UnaryExpr` always carries an operand.
    if (!inner) return false;
    /* c8 ignore stop */
    if (inner.type === 'NumberLiteral') {
      return typeof inner.value === 'number' && Number.isFinite(inner.value)
        && (!nonzero || inner.value !== 0);
    }
    if (inner.type === 'Identifier') {
      const b = out.get(inner.name);
      const t = b && b.inferredType;
      return !!t && t.kind === 'scalar';
    }
    // The reciprocal `__affineNormalForm` writes for a division by a scalar binding.
    if (inner.type === 'BinaryExpr' && inner.op === '/' && !inner.broadcast
        && inner.left?.type === 'NumberLiteral' && inner.right?.type === 'Identifier') {
      return __staticScalar(inner.left, nonzero) && __staticScalar(inner.right, true);
    }
    return false;
  }

  /**
   * Rewrite `metricsum(metric, [output_axes_with_variance], expr)` to
   * `aggregate(sum, [output_axes_no_variance], wrapped_expr)` per spec
   * §04 §sec:metricsum lowering rule. Hoists a single synthetic
   * `__g_down_N = inv(<metric>)` binding when the body contains any
   * lower-variance axis occurrence. Mutates the call in place so the
   * caller's binding slot now references the aggregate.
   *
   * Rewrite recipe (spec §sec:metricsum "Lowering to `aggregate`"):
   *   - For each lower-variance occurrence `.X_` of a tensor access in
   *     `expr`, replace it with a fresh internal axis `.X__lo_N` (still
   *     indexing the stored all-upper tensor) and append a factor
   *     `__g_down[.X__lo_N, .X]` to the body. `.X` is the body's running
   *     bare-name axis after variance strip; the factor contracts the
   *     fresh internal index against it.
   *   - For each lower-variance output axis `.X_`, rename it to a fresh
   *     output upper axis `.X__up_N` and append a factor
   *     `metric[.X, .X__up_N]` to the body — this raises the
   *     lower-component result tensor to all-upper canonical storage
   *     (spec: "the actual result returned is automatically raised to
   *     all-upper canonical storage").
   *   - Strip variance markers from every other axis occurrence (upper-
   *     variance occurrences just drop the `^`).
   *   - Reduce via `sum` (per spec equivalence: `metricsum(eye(n), ...)`
   *     is equivalent to `aggregate(sum, ...)` with bare axes — and
   *     non-eye metrics are handled exactly by the inserted factors).
   *
   * The body is rewritten via deep walk; nested `aggregate(...)` and
   * `metricsum(...)` calls are skipped (their axes are in a separate
   * lexical scope per spec §05). Fresh axis names use a `__` prefix that
   * users can't write at the source level — the spec axis-name grammar
   * forbids leading underscore — so collisions with user axes are
   * structurally impossible.
   */
  // The lift runs on every node, and the rewrite below declares nested helpers
  // that are allocated on each call. Test the head first.
  function inlineMetricsumLift(astArg: any) {
    return astArg?.type === 'CallExpr' && astArg.callee?.type === 'Identifier'
      && astArg.callee.name === 'metricsum' ? liftMetricsum(astArg) : astArg;
  }

  function liftMetricsum(astArg: any) {
    if (!astArg || astArg.type !== 'CallExpr') return astArg;
    if (!astArg.callee || astArg.callee.type !== 'Identifier') return astArg;
    if (astArg.callee.name !== 'metricsum') return astArg;
    if (!astArg.args || astArg.args.length !== 3) return astArg;
    const metricArg = astArg.args[0];
    const axesArg   = astArg.args[1];
    const bodyArg   = astArg.args[2];
    if (!metricArg) return astArg;
    if (!axesArg || axesArg.type !== 'ArrayLiteral') return astArg;
    if (!bodyArg) return astArg;
    const outputAxes = axesArg.elements || [];

    // ─── STEP 1: stable metric Identifier + runtime symmetry guard ────
    // The metric flows into the optional `inv(metric)` hoist AND into
    // the output-raise cascade. We need a bare Identifier so synthetic
    // bindings reference a single stable name.
    let metricRef: any;
    if (metricArg.type === 'Identifier') {
      metricRef = metricArg;
    } else {
      const mName = freshName();
      out.set(mName, makeSyntheticBinding(mName, metricArg));
      metricRef = makeIdent(mName, metricArg.loc);
    }
    // Spec §sec:metricsum mandates symmetric metrics. The engine can't
    // check this statically (the metric may be sampled / parametric
    // / non-deterministic), so we wrap metricRef once with a runtime-
    // guard `_ms_check_symmetric(metric)` (engine-concepts §23). The
    // guard is a validating passthrough: returns the metric unchanged
    // on success, throws a metricsum-attributed Error on shape or
    // symmetry violation. Wrapping once at this point covers both the
    // inv() hoist AND every raise factor — those downstream uses
    // reference the checked metric Ident, so the check fires exactly
    // once per metricsum call.
    const checkedMetricCall = {
      type: 'CallExpr',
      callee: makeIdent('_ms_check_symmetric', astArg.loc),
      args: [makeIdent(metricRef.name, metricRef.loc)],
      loc: astArg.loc,
    };
    const checkedMetricName = freshName();
    out.set(checkedMetricName,
      makeSyntheticBinding(checkedMetricName, checkedMetricCall));
    metricRef = makeIdent(checkedMetricName, astArg.loc);

    // ─── STEP 2: probe body for any lower-variance axis ───────────
    // Decides whether `__g_down = inv(metric)` is needed. Stops at
    // nested aggregate / metricsum boundaries (separate scope per
    // spec §05).
    let needsInverseMetric = false;
    function probeLower(n: any) {
      if (!n || typeof n !== 'object' || needsInverseMetric) return;
      if (Array.isArray(n)) { for (const c of n) probeLower(c); return; }
      if (n.type === 'AxisRef' && n.variance === 'lower') {
        needsInverseMetric = true;
        return;
      }
      if (n.type === 'CallExpr' && n.callee && n.callee.type === 'Identifier'
          && (n.callee.name === 'aggregate' || n.callee.name === 'metricsum')) {
        return;
      }
      for (const k of Object.keys(n)) {
        if (k === 'loc') continue;
        probeLower(n[k]);
      }
    }
    probeLower(bodyArg);

    // ─── STEP 3: hoist `__g_down = inv(metric)` (once per metricsum) ─
    let gDownIdent: any = null;
    if (needsInverseMetric) {
      const gDownName = freshGDownName();
      const invCall = {
        type: 'CallExpr',
        callee: makeIdent('inv', astArg.loc),
        args: [makeIdent(metricRef.name, metricRef.loc)],
        loc: astArg.loc,
      };
      out.set(gDownName, makeSyntheticBinding(gDownName, invCall));
      gDownIdent = makeIdent(gDownName, astArg.loc);
    }

    // ─── STEP 4/5: per-(source, variance-pattern) mixed-variance cascade ─
    // For each body IndexExpr `T[axisRefs...]` with at least one lower
    // variance axis, emit a CASCADE of K aggregate bindings (K = number of
    // lower axes), one per lower position (left-to-right). Each step
    // contracts one axis with __g_down via a clean matmul-shaped
    // aggregate that the dissolver's matmul-family pattern matcher
    // (aggregate-patterns.classifyMatmulBody) recognises and specialises
    // into a `mul(prev, __g_down)` IR for rank-2 / rank-1 cases.
    //
    // CSE: a single Map<sourceName + variance-pattern, finalMixedIdent>
    // ensures two accesses of the same tensor with the same pattern share
    // a single cascade. Engine-concepts §23 describes the design.
    const mixedCSE = new Map<string, any>();

    function buildCSEKey(sourceName: string, indexList: any[]): string {
      const partFragments: string[] = [];
      for (const idx of indexList) {
        if (idx && idx.type === 'AxisRef') {
          partFragments.push(idx.name + '|' + (idx.variance || 'bare'));
        } else {
          // Non-axis index slot (literal, expression). Include a stable
          // tag so two accesses with different non-axis indices don't CSE.
          partFragments.push('@' + (idx && idx.type || '?'));
        }
      }
      return sourceName + '||' + partFragments.join(',');
    }

    function emitMixedCascade(sourceIdent: any, indexList: any[], anchorLoc: any): any {
      const cseKey = buildCSEKey(sourceIdent.name, indexList);
      const cached = mixedCSE.get(cseKey);
      if (cached) return cached;
      let prevIdent: any = sourceIdent;
      // Cascade one lower position at a time (left-to-right). At each
      // step the contracted axis is `.__ms_lo_N` (internal); the output
      // axis takes the user-given name (.j, .rho, etc.) so the OUTER
      // aggregate body indexes the mixed binding with the user's axis
      // names directly.
      for (let p = 0; p < indexList.length; p++) {
        const ax = indexList[p];
        if (!ax || ax.type !== 'AxisRef' || ax.variance !== 'lower') continue;
        const internalAxis = freshLowerInternalAxisName();
        // Aggregate output axes: full index list with variance markers
        // stripped (and any earlier lower-variance positions already
        // bare from previous cascade steps; their names persist via
        // identity-on-rebuild here).
        const stepOutputAxes = indexList.map((idx: any) => {
          if (idx && idx.type === 'AxisRef') {
            return makeAxisRef(idx.name, idx.loc || anchorLoc);
          }
          return idx;
        });
        // Body: prev[<indices with internal at position p>] * __g_down[.internal, .name_at_p]
        const stepBodyIndices = indexList.map((idx: any, k: number) => {
          if (k === p) return makeAxisRef(internalAxis, ax.loc || anchorLoc);
          if (idx && idx.type === 'AxisRef') {
            return makeAxisRef(idx.name, idx.loc || anchorLoc);
          }
          return idx;
        });
        const prevAccess = {
          type: 'IndexExpr',
          object: makeIdent(prevIdent.name, anchorLoc),
          indices: stepBodyIndices,
          loc: anchorLoc,
          indexOp: 'get',
        };
        const gDownFactor = {
          type: 'IndexExpr',
          object: makeIdent(gDownIdent!.name, anchorLoc),
          indices: [
            makeAxisRef(internalAxis, anchorLoc),
            makeAxisRef(ax.name, anchorLoc),
          ],
          loc: anchorLoc,
          indexOp: 'get',
        };
        const stepBody = {
          type: 'BinaryExpr',
          op: '*',
          left: prevAccess,
          right: gDownFactor,
          loc: anchorLoc,
        };
        const stepAggregate = {
          type: 'CallExpr',
          callee: makeIdent('aggregate', anchorLoc),
          args: [
            makeIdent('sum', anchorLoc),
            { type: 'ArrayLiteral', elements: stepOutputAxes, loc: anchorLoc },
            stepBody,
          ],
          loc: anchorLoc,
        };
        const stepName = freshMixedName();
        out.set(stepName, makeSyntheticBinding(stepName, stepAggregate));
        prevIdent = makeIdent(stepName, anchorLoc);
      }
      mixedCSE.set(cseKey, prevIdent);
      return prevIdent;
    }

    // Hoist a composed (non-Identifier) tensor base into its own
    // synthetic binding so emitMixedCascade has a name to key on.
    // Structurally identical bases share one binding, which also keeps
    // the cascade CSE effective across repeated accesses.
    const baseCSE = new Map<string, any>();
    function containsAxisRef(n: any): boolean {
      if (!n || typeof n !== 'object') return false;
      if (Array.isArray(n)) return n.some(containsAxisRef);
      if (n.type === 'AxisRef') return true;
      for (const k of Object.keys(n)) {
        if (k === 'loc') continue;
        if (containsAxisRef(n[k])) return true;
      }
      return false;
    }
    function baseStructuralKey(n: any): string {
      return JSON.stringify(n, (k, v) => (k === 'loc' ? undefined : v));
    }
    function hoistComposedBase(objectNode: any, anchorLoc: any): any {
      const key = baseStructuralKey(objectNode);
      const cached = baseCSE.get(key);
      if (cached) return cached;
      const name = freshMsBaseName();
      out.set(name, makeSyntheticBinding(name, objectNode));
      const ident = makeIdent(name, anchorLoc);
      baseCSE.set(key, ident);
      return ident;
    }

    // ─── STEP 6: body rewrite ──────────────────────────────────────
    // Deep-walk the body, cloning as we go (the source AST stays
    // untouched). For each IndexExpr with any lower-variance index,
    // emit (or look up) a mixed cascade and replace the IndexExpr with
    // `__ms_mixed_N[bare_axes]`. Other AxisRef occurrences lose their
    // variance markers. Nested aggregate/metricsum subtrees pass
    // through verbatim.
    function rewriteBody(n: any): any {
      if (!n) return n;
      if (Array.isArray(n)) return n.map(rewriteBody);
      if (typeof n !== 'object') return n;
      // IndexExpr with a lower-variance axis. A non-Identifier source
      // is hoisted first; skipping the cascade instead would silently
      // drop the inv(metric) contraction the spec mandates.
      if (n.type === 'IndexExpr' && n.object && Array.isArray(n.indices)) {
        let hasLower = false;
        for (const idx of n.indices) {
          if (idx && idx.type === 'AxisRef' && idx.variance === 'lower') {
            hasLower = true; break;
          }
        }
        if (hasLower && gDownIdent) {
          let sourceIdent = n.object;
          if (sourceIdent.type !== 'Identifier') {
            // A base mentioning an axis of this metricsum cannot leave
            // the aggregate scope, so it cannot be hoisted.
            if (containsAxisRef(sourceIdent)) {
              throw new Error(
                'metricsum: a tensor base indexed with a lower-variance axis '
                + 'may not itself mention an axis name');
            }
            sourceIdent = hoistComposedBase(cloneAst(sourceIdent), n.loc);
          }
          const mixedIdent = emitMixedCascade(sourceIdent, n.indices, n.loc);
          const bareIndices = n.indices.map((idx: any) => {
            if (idx && idx.type === 'AxisRef') {
              return makeAxisRef(idx.name, idx.loc);
            }
            return rewriteBody(idx);
          });
          return {
            type: 'IndexExpr',
            object: makeIdent(mixedIdent.name, n.loc),
            indices: bareIndices,
            loc: n.loc,
            indexOp: n.indexOp || 'get',
          };
        }
      }
      // Standalone AxisRef (not handled by the IndexExpr case above):
      // strip variance marker. The standalone case shows up in output-
      // axis arrays handled outside this walker; here it's defensive.
      if (n.type === 'AxisRef') {
        return makeAxisRef(n.name, n.loc);
      }
      // Nested aggregate / metricsum: pass through without descending.
      if (n.type === 'CallExpr' && n.callee && n.callee.type === 'Identifier'
          && (n.callee.name === 'aggregate' || n.callee.name === 'metricsum')) {
        return n;
      }
      // Default: deep-clone with recursive rewrite.
      const rebuilt: any = {};
      for (const k of Object.keys(n)) {
        if (k === 'loc') { rebuilt[k] = n[k]; continue; }
        rebuilt[k] = rewriteBody(n[k]);
      }
      return rebuilt;
    }
    const rewrittenBody = rewriteBody(bodyArg);

    // ─── STEP 7: partition output axes for the main aggregate ──────
    // Strip variance markers from every output axis. The bare names
    // stay on the main aggregate's output. Lower-variance axes are
    // recorded for the post-main raise cascade — the raise cascade
    // renames each lower-variance output axis (one at a time) via a
    // metric contraction.
    const mainOutputAxes: any[] = [];
    const lowerOutputs: { origName: string; loc: any }[] = [];
    for (const ax of outputAxes) {
      if (!ax || ax.type !== 'AxisRef') {
        mainOutputAxes.push(ax);
        continue;
      }
      mainOutputAxes.push(makeAxisRef(ax.name, ax.loc));
      if (ax.variance === 'lower') {
        lowerOutputs.push({ origName: ax.name, loc: ax.loc });
      }
    }

    // ─── STEP 8: build the main aggregate ─────────────────────────
    // Body has only bare-axis indexing (no metric factors interspersed).
    // Output axes are the user's axis names with variance markers
    // stripped. When no lower-variance output axis exists, we mutate the
    // metricsum call IN PLACE to the aggregate (same return shape as
    // Form-A's degenerate path; the caller-side handling is unchanged
    // for this case).
    if (lowerOutputs.length === 0) {
      astArg.callee = makeIdent('aggregate', astArg.loc);
      astArg.args = [
        makeIdent('sum', astArg.loc),
        { type: 'ArrayLiteral', elements: mainOutputAxes, loc: axesArg.loc },
        rewrittenBody,
      ];
      if (astArg.kwargs) delete astArg.kwargs;
      return astArg;
    }

    // ─── STEP 9: hoist main aggregate as a hidden binding, emit raises ──
    // When at least one output axis is lower-variance, the main
    // aggregate produces the body's mixed-variance components; a per-
    // axis raise cascade then transforms those into the all-upper
    // canonical storage layout (spec §sec:metricsum: "the actual result
    // returned by metricsum is automatically raised to all-upper
    // canonical storage"). The user's binding RHS gets redirected to
    // the final raise step's Identifier — this matches the
    // inlineMvNormalLift pattern (return a replacement node from the
    // inline-lift; caller's `astArg = inlineXxxLift(astArg)` accepts
    // the new value).
    const mainAggregate = {
      type: 'CallExpr',
      callee: makeIdent('aggregate', astArg.loc),
      args: [
        makeIdent('sum', astArg.loc),
        { type: 'ArrayLiteral', elements: mainOutputAxes, loc: axesArg.loc },
        rewrittenBody,
      ],
      loc: astArg.loc,
    };
    const mainName = freshMainName();
    out.set(mainName, makeSyntheticBinding(mainName, mainAggregate));

    // Raise cascade — one synthetic aggregate per lower-variance output.
    // Each step renames a single lower-variance axis (.X) to a fresh
    // upper axis (.X_up_N) by contracting with `metric[.X, .X_up_N]`.
    let prevIdent: any = makeIdent(mainName, astArg.loc);
    let prevAxes: { name: string; loc: any }[] = mainOutputAxes
      .filter((ax: any) => ax && ax.type === 'AxisRef')
      .map((ax: any) => ({ name: ax.name, loc: ax.loc }));

    for (const { origName, loc } of lowerOutputs) {
      const freshUp = freshUpperOutputAxisName();
      // Raise step output axes: prev's axes with origName replaced by
      // freshUp (the new upper-storage axis).
      const raiseOutputAxes = prevAxes.map((ax) =>
        ax.name === origName
          ? makeAxisRef(freshUp, ax.loc || loc)
          : makeAxisRef(ax.name, ax.loc || loc)
      );
      // Raise body: prev[<prev's axes verbatim>] * metric[.origName, .freshUp]
      const prevAccess = {
        type: 'IndexExpr',
        object: makeIdent(prevIdent.name, loc),
        indices: prevAxes.map((ax) => makeAxisRef(ax.name, ax.loc || loc)),
        loc: loc,
        indexOp: 'get',
      };
      const metricFactor = {
        type: 'IndexExpr',
        object: makeIdent(metricRef.name, loc),
        indices: [
          makeAxisRef(origName, loc),
          makeAxisRef(freshUp, loc),
        ],
        loc: loc,
        indexOp: 'get',
      };
      const raiseBody = {
        type: 'BinaryExpr',
        op: '*',
        left: prevAccess,
        right: metricFactor,
        loc: loc,
      };
      const raiseAggregate = {
        type: 'CallExpr',
        callee: makeIdent('aggregate', loc),
        args: [
          makeIdent('sum', loc),
          { type: 'ArrayLiteral', elements: raiseOutputAxes, loc: loc },
          raiseBody,
        ],
        loc: loc,
      };
      const raiseName = freshRaisedName();
      out.set(raiseName, makeSyntheticBinding(raiseName, raiseAggregate));
      prevIdent = makeIdent(raiseName, loc);
      prevAxes = raiseOutputAxes.map((ax: any) => ({ name: ax.name, loc: ax.loc }));
    }

    // Return the final raise Ident — the caller redirects the user's
    // binding RHS to this.
    return prevIdent;
  }

  // Helpers used by inlineMvNormalLift (small AST builders + literal
  // array resolver). Scoped inside liftInlineSubexpressions so they
  // share `counter`, `out`, `makeIdent`, etc.
  function makeNumLit(value: any, loc: any) {
    return {
      type: 'NumberLiteral',
      value: +value,
      raw: String(value),
      loc: loc || null,
    };
  }
  function makeHole(loc: any) {
    return { type: 'Hole', loc: loc || null };
  }
  // A bare builtin name `f` in callable position, as `fn(f(_))`.
  function builtinAsFn(ident: any) {
    return {
      type: 'CallExpr',
      callee: makeIdent('fn', ident.loc),
      args: [{
        type: 'CallExpr',
        callee: makeIdent(ident.name, ident.loc),
        args: [makeHole(ident.loc)],
        loc: ident.loc,
      }],
      loc: ident.loc,
    };
  }
  function makeFnHole(loc: any) {
    // `fn(_)` — identity-stub used as the bijection's forward / inverse.
    return {
      type: 'CallExpr',
      callee: makeIdent('fn', loc),
      args: [makeHole(loc)],
      loc: loc || null,
    };
  }
  function __resolveLiteralArrayRef(ast: any, bindings: any): any {
    // Returns the ArrayLiteral AST node when `ast` is one OR is a
    // direct ref to a binding whose RHS is one. Otherwise null. No
    // deep resolution — non-literal bindings fall through to the
    // matMvNormal safety path.
    //
    // Also unwraps one level of `rowstack(<ArrayLiteral>)`: spec §03
    // requires the user to wrap matrix literals in `rowstack(...)` to
    // commit a row-major interpretation; the lift treats the wrapped
    // form as semantically identical to a bare ArrayLiteral for the
    // purpose of resolving the per-row literal structure (the
    // resulting Value is the same row-major flat storage either way).
    if (!ast) return null;
    if (ast.type === 'ArrayLiteral') return ast;
    if (ast.type === 'CallExpr'
        && ast.callee && ast.callee.type === 'Identifier'
        && ast.callee.name === 'rowstack'
        && Array.isArray(ast.args) && ast.args.length === 1
        && ast.args[0] && ast.args[0].type === 'ArrayLiteral') {
      return ast.args[0];
    }
    if (ast.type === 'Identifier') {
      const b = bindings.get(ast.name);
      if (b && b.node && b.node.value
          && b.node.value.type === 'ArrayLiteral') {
        return b.node.value;
      }
      // Note: a ref to a `rowstack(<ArrayLiteral>)` binding is NOT
      // unwrapped here — this helper only resolves per-row LITERAL
      // structure. Ref-form rowstack is instead covered by
      // `__discoveredMvNormalD` path (b) via the binding's inferredType
      // (`array(2,[D,D])`), so 5f-1 lowers it through the registry
      // without needing literal-structure access.
    }
    return null;
  }

  // 5f-1: discover the static event dim D of an MvNormal mu/cov argument,
  // requiring the argument to have rank `expectedRank` (1 for mu, 2 for
  // cov). Order:
  //   (a) literal / ref-to-literal / inline-rowstack-literal — via
  //       `__resolveLiteralArrayRef`; D = number of (outer) elements,
  //       BUT only when the literal's nesting matches expectedRank (a
  //       rank-1 mu must have scalar elements; a rank-2 cov must have
  //       ArrayLiteral rows). This rejects a matrix-form mean
  //       `rowstack([[2.0]])` (a [1,1] matrix where a [1] vector is
  //       wanted), which would otherwise lower to a [1,1] param the
  //       density guard later misreads as atom-batched (5f Issue 1).
  //   (b) a named Identifier ref whose binding carries a statically-known
  //       inferredType array of EXACTLY rank `expectedRank` — D =
  //       shape[0] (the leading dim is the event dim for both a [D]
  //       vector and a [D,D] matrix). Requires shape[0] a concrete
  //       integer, NOT '%dynamic'.
  // Returns null when D is not statically known — the gate then falls
  // through to the matMvNormal terminal materialiser. inferredType is
  // populated on every binding at lift time (analyzer copies it from the
  // typeinfer pass onto the bindings buildDerivations hands to lift).
  function __discoveredMvNormalD(ast: any, bindings: any,
                                 expectedRank: number): number | null {
    if (!ast) return null;
    const lit = __resolveLiteralArrayRef(ast, bindings);       // path (a)
    if (lit && lit.type === 'ArrayLiteral') {
      const firstElemIsArray = lit.elements.length > 0
        && lit.elements[0] && lit.elements[0].type === 'ArrayLiteral';
      // rank-1 wants scalar elements; rank-2 wants ArrayLiteral rows.
      if (expectedRank === 1 && firstElemIsArray) return null;
      if (expectedRank === 2 && !firstElemIsArray) return null;
      return lit.elements.length;
    }
    if (ast.type === 'Identifier') {                            // path (b)
      const b = bindings.get(ast.name);
      const t = b && b.inferredType;
      if (t && t.kind === 'array' && t.rank === expectedRank
          && Array.isArray(t.shape) && Number.isInteger(t.shape[0])) {
        return t.shape[0];
      }
    }
    return null;
  }

  // 5h-A: true when the AST contains an Identifier that names neither a
  // module binding nor a builtin — a reification formal / boundary
  // placeholder (`m` in `kernelof(…, m = m)`, `_x_`-class names). Such an
  // expression cannot be hoisted to a module-level anon (the name only
  // has per-call-site meaning inside the enclosing reified scope).
  function __containsFormalRef(ast: any, bindings: any): boolean {
    const builtins = require('./builtins.ts');
    let found = false;
    (function walk(n: any) {
      if (found || !n || typeof n !== 'object') return;
      if (Array.isArray(n)) { for (const x of n) walk(x); return; }
      if (n.type === 'Identifier') {
        if (!bindings.has(n.name) && !builtins.ALL_KNOWN.has(n.name)) found = true;
        return;
      }
      // Callee identifiers are op names, not value refs — walk args only.
      if (n.type === 'CallExpr') { walk(n.args); return; }
      for (const k in n) { if (k !== 'loc' && k !== 'callee') walk(n[k]); }
    })(ast);
    return found;
  }

  // 5h-A: POSITIVE rank-conflict detector — true only when the argument's
  // structure is statically VISIBLE and contradicts `expectedRank`
  // (a nested ArrayLiteral where rank-1 is wanted; a ref whose
  // inferredType is an array of the wrong rank). "Unknown" (inline
  // expressions, dynamic/deferred types) is NOT a conflict — the
  // dynamic-D path lowers those and lets the materialise-time shape
  // checks own validity. __discoveredMvNormalD conflates conflict with
  // unknown (both return null), so the dynamic gate needs this split.
  function __mvNormalRankConflict(ast: any, bindings: any,
                                  expectedRank: number): boolean {
    if (!ast) return false;
    const lit = __resolveLiteralArrayRef(ast, bindings);
    if (lit && lit.type === 'ArrayLiteral') {
      const firstElemIsArray = lit.elements.length > 0
        && lit.elements[0] && lit.elements[0].type === 'ArrayLiteral';
      if (expectedRank === 1 && firstElemIsArray) return true;
      if (expectedRank === 2 && !firstElemIsArray) return true;
      return false;
    }
    if (ast.type === 'Identifier') {
      const b = bindings.get(ast.name);
      const t = b && b.inferredType;
      if (t && t.kind === 'array' && t.rank !== expectedRank) return true;
    }
    return false;
  }

  /**
   * Lift the kernel arg of `likelihoodof(K, obs)` to a named binding
   * when it's an inline function expression (fn / functionof /
   * kernelof / fchain). classifyLikelihoodof + classifyBayesupdate
   * both require K to be a self-ref to a function-like binding so
   * they can walk the binding graph. The general `liftValue` /
   * `liftMeasure` paths refuse to hoist function-shaped expressions
   * because they typically contain placeholders / holes that can't
   * escape the enclosing scope; the op-specific lift here knows the
   * kernel-arg position safely contains them and hoists the whole
   * function expression as a unit.
   */
  // `pars -> K(theta = pars.theta)`: a lambda whose body applies one named
  // kernel K with module-binding boundaries, binding each boundary once by
  // keyword or by position. Scoring K's own body with the boundaries replaced
  // equals scoring the copy only if expansion inlines every boundary read.
  // A draw inside K's closure that K's body does not expose directly stays a
  // marginalized ref, read by name, so such a kernel keeps the copy.
  function isSingleKernelAdapter(lambda: any): boolean {
    if (lambda.type !== 'CallExpr' || lambda.callee?.type !== 'Identifier'
        || lambda.callee.name !== 'functionof' || !lambda.args?.length) return false;
    if (!lambda.args.slice(1).every((a: any) =>
      a.type === 'KeywordArg' && a.value?.type === 'Placeholder')) return false;
    const call = lambda.args[0];
    if (call?.type !== 'CallExpr' || call.callee?.type !== 'Identifier' || call.builtin) return false;
    const name = resolveCallableAlias(call.callee.name, out);
    const kernel = out.get(name);
    if (!kernel || (kernel.type !== 'functionof' && kernel.type !== 'kernelof')) return false;
    const fnAst = kernel.effectiveValue || kernel.node?.value;
    if (fnAst?.type !== 'CallExpr' || !['functionof', 'kernelof'].includes(fnAst.callee?.name)) return false;
    const inputs = fnAst.args.slice(1);
    // A drawn boundary keeps K's closure derived as module bindings, which the
    // expanded body reads for normalizer masses. An `elementof` boundary
    // leaves that closure unfed and underived.
    const isDraw = (value: any) => value?.type === 'CallExpr' && value.callee?.name === 'draw';
    if (!inputs.length || !inputs.every((a: any) => a.type === 'KeywordArg'
        && a.value?.type === 'Identifier' && isDraw(out.get(a.value.name)?.node?.value))) return false;
    const names = inputs.map((a: any) => a.name);
    const callArgs = call.args || [];
    if (callArgs.every((a: any) => a.type === 'KeywordArg')) {
      const given = callArgs.map((a: any) => a.name);
      if (new Set(given).size !== given.length || given.length !== names.length
          || !given.every((n: string) => names.includes(n))) return false;
    } else if (callArgs.some((a: any) => a.type === 'KeywordArg')
        || callArgs.length !== names.length || fnAst.orderedInputs === false) {
      return false;
    }
    const body = fnAst.args[0];
    const exposed = new Set<string>();
    if (body?.type === 'Identifier') exposed.add(body.name);
    else if (body?.type === 'CallExpr' && body.callee?.name === 'record'
        && body.args.every((a: any) => a.type === 'KeywordArg' && a.value?.type === 'Identifier')) {
      for (const a of body.args) exposed.add(a.value.name);
    } else return false;
    // A nested draw, or a user call lift left in place (recursion), would
    // reach the scorer as a ref that boundary substitution cannot see.
    const blocked = (node: any): boolean => {
      if (!node || typeof node !== 'object') return false;
      if (Array.isArray(node)) return node.some(blocked);
      if (node.type === 'CallExpr' && node.callee?.type === 'Identifier' && !node.builtin
          && (node.callee.name === 'draw' || isCallableLikeBindingType(out.get(node.callee.name)?.type))) {
        return true;
      }
      for (const k in node) if (k !== 'loc' && blocked(node[k])) return true;
      return false;
    };
    const boundaries = new Set<string>(inputs.map((a: any) => a.value.name));
    for (const { name: member } of computeClosure(body, boundaries).copies) {
      const memberBinding = out.get(member) || bindings.get(member);
      const value = memberBinding?.effectiveValue || memberBinding?.node?.value;
      if (isDraw(value) ? !exposed.has(member) || blocked(value.args) : blocked(value)) return false;
    }
    return true;
  }

  function inlineLikelihoodofLift(astArg: any) {
    if (!astArg || astArg.type !== 'CallExpr') return astArg;
    if (!astArg.callee || astArg.callee.type !== 'Identifier') return astArg;
    if (astArg.callee.name !== 'likelihoodof') return astArg;
    if (!astArg.args || astArg.args.length !== 2) return astArg;
    let kArg = astArg.args[0];
    if (kArg.type === 'KeywordArg') return astArg;
    if (kArg.type === 'Identifier') return astArg;
    // The scorer evaluates a single kernel application against the kernel's
    // own graph (derivations._singleKernelApplication), so keep the call and
    // lift only its arguments. Inlining would copy the kernel's closure.
    if (isSingleKernelAdapter(kArg)) {
      for (const a of kArg.args[0].args) visit(a.type === 'KeywordArg' ? a.value : a);
    } else {
      visit(kArg);
    }
    if (kArg.type === 'Identifier') {
      astArg.args[0] = kArg;
      return astArg;
    }
    const n = freshName();
    out.set(n, makeSyntheticBinding(n, kArg));
    astArg.args[0] = makeIdent(n, astArg.loc);
    return astArg;
  }

  function inlineFilterLift(astArg: any) {
    if (!astArg || astArg.type !== 'CallExpr') return astArg;
    if (!astArg.callee || astArg.callee.type !== 'Identifier') return astArg;
    if (astArg.callee.name !== 'filter') return astArg;
    if (!astArg.args || astArg.args.length < 2) return astArg;
    let fArg = astArg.args[0];
    if (fArg.type === 'KeywordArg') return astArg;
    if (fArg.type === 'Identifier') return astArg;
    // Lift inline fn(...) to an anon binding.
    visit(fArg);
    if (fArg.type === 'Identifier') {
      astArg.args[0] = fArg;
      return astArg;
    }
    const n = freshName();
    out.set(n, makeSyntheticBinding(n, fArg));
    astArg.args[0] = makeIdent(n, astArg.loc);
    return astArg;
  }

  /**
   * Lower `densityof(M, x)` to `exp(logdensityof(M, x))` per spec
   * §sec:posterior — densityof is sugar over logdensityof, and
   * keeping logdensityof first-class avoids a second density-eval
   * primitive in the worker. The exp(...) wraps the logdensityof
   * call as a normal evaluate node, so once logdensityof has a
   * derivation, densityof inherits the cascade for free.
   */
  function inlineDensityof(astArg: any) {
    if (!astArg || astArg.type !== 'CallExpr') return astArg;
    if (!astArg.callee || astArg.callee.type !== 'Identifier') return astArg;
    if (astArg.callee.name !== 'densityof'
        || (!astArg.builtin && out.has('densityof'))) return astArg;
    const loc = astArg.loc;
    const inner = {
      type: 'CallExpr',
      callee: { type: 'Identifier', name: 'logdensityof', loc }, builtin: true,
      args: (astArg.args || []).map(cloneAst),
      loc,
    };
    return {
      type: 'CallExpr',
      callee: { type: 'Identifier', name: 'exp', loc }, builtin: true,
      args: [inner],
      loc,
    };
  }

  /**
   * Rewrite an applied kernel-first chain — `kchain(K1, K2, ...)(x, p, ...)` or the same with
   * `jointchain`, written inline or through a binding — to the closed-first chain it denotes,
   * per spec §04 "Additional arguments" and §06: the call's arguments go unchanged to every
   * component, each later one also receiving the fed value whole as its first argument:
   *
   *   kchain(K1(x, p), fed -> K2(fed, p), fed -> K3(fed, p))
   *
   * Without additional arguments the later components stay as written, so a record fed value
   * still splats into a multi-input component. A closed-first chain has no inputs to bind and
   * stays as it is. Only Identifier components can take the additional arguments.
   */
  function inlineAppliedChain(astArg: any) {
    if (!astArg || astArg.type !== 'CallExpr' || !astArg.callee) return astArg;
    const isChainCall = (node: any) => node?.type === 'CallExpr' && node.callee?.type === 'Identifier'
      && (node.callee.name === 'kchain' || node.callee.name === 'jointchain');
    let chain: any = null;
    if (isChainCall(astArg.callee)) {
      chain = astArg.callee;
    } else if (astArg.callee.type === 'Identifier') {
      const target = out.get(astArg.callee.name);
      const targetAst = target && (target.effectiveValue || (target.node && target.node.value));
      if (isChainCall(targetAst)) chain = targetAst;
    }
    if (!chain || (chain.args || []).length < 2) return astArg;
    const component = (arg: any) => (arg.type === 'KeywordArg' ? arg.value : arg);
    const first = component(chain.args[0]);
    const firstType = __knownAstType(first);
    if (!firstType || firstType.kind === 'measure' || !Array.isArray(firstType.inputs)
        || firstType.inputs.length === 0) return astArg;
    const callerArgs = (astArg.args || []).map(cloneAst);
    const firstInput = callerArgs[0]?.type === 'KeywordArg' ? firstType.inputs[0].name : null;
    const additional = callerArgs.length < 2 ? [] : callerArgs.filter((arg: any, i: number) =>
      arg.type === 'KeywordArg' ? arg.name !== firstInput : i > 0);
    const later = chain.args.slice(1);
    if (additional.length && later.some((arg: any) => component(arg).type !== 'Identifier')) return astArg;
    const rewrap = (arg: any, value: any) => (arg.type === 'KeywordArg' ? { ...arg, value } : value);
    const applied = { type: 'CallExpr', callee: cloneAst(first), args: callerArgs, loc: astArg.loc };
    const steps = later.map((arg: any) => {
      if (!additional.length) return cloneAst(arg);
      const fed = AST.Placeholder('chain_fed', astArg.loc);
      const body = { type: 'CallExpr', callee: cloneAst(component(arg)),
        args: [fed, ...additional.map(cloneAst)], loc: astArg.loc };
      const step = AST.CallExpr(AST.Identifier('functionof', astArg.loc),
        [body, AST.KeywordArg('chain_fed', AST.Placeholder('chain_fed', astArg.loc), astArg.loc)], astArg.loc);
      return rewrap(arg, step);
    });
    return { ...cloneAst(chain), args: [rewrap(chain.args[0], applied), ...steps], loc: astArg.loc };
  }

  /**
   * Rewrite an applied fchain — `fchain(f1, …, fN)(args)` or
   * `pipeline(args)` where `pipeline = fchain(…)` — to the equivalent
   * tower `fN(… f2(f1(args)))`, per spec §sec:design line 526-532.
   *
   * We only resolve fchain when its components are Identifier refs to
   * function bindings; inline `fn(…)` / `functionof(…)` components
   * would produce a CallExpr-on-CallExpr application that inlineOnce
   * doesn't handle. Those bindings are lifted to anons by the visit
   * pass before fchain is reached, so this is the common path.
   *
   * Returns the input unchanged when the call isn't an applied fchain
   * (so the binding falls through, and a real fchain that isn't
   * applied just classifies as unsupported — fchain bindings are
   * function values, not measures).
   */
  function inlineFchain(astArg: any) {
    if (!astArg || astArg.type !== 'CallExpr') return astArg;
    if (!astArg.callee) return astArg;
    let fchainCall: any = null;
    if (astArg.callee.type === 'CallExpr'
        && astArg.callee.callee
        && astArg.callee.callee.type === 'Identifier'
        && astArg.callee.callee.name === 'fchain') {
      fchainCall = astArg.callee;
    } else if (astArg.callee.type === 'Identifier') {
      const target = out.get(astArg.callee.name);
      const targetAst = target && (target.effectiveValue || (target.node && target.node.value));
      if (targetAst && targetAst.type === 'CallExpr' && targetAst.callee
          && targetAst.callee.type === 'Identifier'
          && targetAst.callee.name === 'fchain') {
        fchainCall = targetAst;
      }
    }
    if (!fchainCall) return astArg;
    const fns = (fchainCall.args || []).filter((a: any) => a && a.type !== 'KeywordArg');
    if (fns.length === 0) return astArg;
    // Build f1(args), then f2(f1(args)), …, fN(…). Each fn[i] becomes
    // a callee — must be an Identifier so inlineOnce can substitute.
    for (const f of fns) {
      if (!f || f.type !== 'Identifier') return astArg;
    }
    const callerArgs = (astArg.args || []).map(cloneAst);
    // §04: `fchain(f1, f2, ...)(x, ...)` passes the additional arguments to every step,
    // each later step receiving the previous result whole as its first argument.
    const firstInput = callerArgs[0]?.type === 'KeywordArg'
      ? __knownAstType(fns[0])?.inputs?.[0]?.name : null;
    const additional = callerArgs.length < 2 ? [] : callerArgs.filter((arg: any, i: number) =>
      arg.type === 'KeywordArg' ? arg.name !== firstInput : i > 0);
    let result: any = {
      type: 'CallExpr',
      callee: cloneAst(fns[0]),
      args: callerArgs,
      loc: astArg.loc,
    };
    for (let i = 1; i < fns.length; i++) {
      result = {
        type: 'CallExpr',
        callee: cloneAst(fns[i]),
        args: [result, ...additional.map(cloneAst)],
        loc: astArg.loc,
      };
    }
    return result;
  }

  /**
   * Rewrite `relabel(value, names)` per spec §sec:design line 482-507
   * to its equivalent `record(name1=val1, ...)` construction. Three
   * value shapes:
   *
   *   relabel(<scalar-or-non-record>, [n])     → record(n = arg)
   *   relabel(<array-typed>, [n1, n2, ...])    → record(n1 = arg[1], ...)
   *   relabel(<record-typed>, [n1, n2, ...])   → record(n1 = old_v1, ...)
   *
   * The names array must be a literal `[StringLiteral, ...]` so we can
   * resolve them statically. The arg may be inline (ArrayLiteral,
   * record(...) call, scalar literal) or an Identifier pointing at
   * another binding — for binding refs we synthesise indexed/field
   * access (arg[i] / arg.<old_field>) and let the lowerer + classifier
   * handle the resulting record uniformly.
   *
   * Anything else returns the input unchanged so the binding falls
   * through (and ends up "not derivable" if no other classifier handles
   * it).
   */
  // Whether an AST arg in relabel's first position denotes a measure (or
  // kernel) rather than a value. A direct call to a measure-producing op /
  // distribution, or an Identifier whose bound RHS is one (peeling a nested
  // relabel). Conservative: anything else is treated as a value, preserving
  // the existing array/record/scalar → record rewrite.
  function isMeasureLikeArg(node: any): boolean {
    if (!node) return false;
    if (node.type === 'CallExpr' && node.callee && node.callee.type === 'Identifier') {
      const op = node.callee.name;
      if (op === 'relabel' && Array.isArray(node.args) && node.args.length >= 1) {
        return isMeasureLikeArg(node.args[0]);
      }
      return MEASURE_PRODUCING.has(op);
    }
    if (node.type === 'Identifier') {
      const target = out.get(node.name);
      const targetAst = target && (target.effectiveValue || (target.node && target.node.value));
      if (targetAst && targetAst !== node) return isMeasureLikeArg(targetAst);
    }
    return false;
  }

  function inlineRelabel(astArg: any) {
    if (!astArg || astArg.type !== 'CallExpr') return astArg;
    if (!astArg.callee || astArg.callee.type !== 'Identifier') return astArg;
    if (astArg.callee.name !== 'relabel') return astArg;
    if (!Array.isArray(astArg.args) || astArg.args.length !== 2) return astArg;
    const argExpr = astArg.args[0];
    const namesExpr = astArg.args[1];
    if (!argExpr || !namesExpr) return astArg;

    // Names must be a literal [StringLiteral, ...] — anything dynamic
    // doesn't admit a static rewrite.
    if (namesExpr.type !== 'ArrayLiteral') return astArg;
    const elems = namesExpr.elements || namesExpr.elems || [];
    const names: any[] = [];
    for (const el of elems) {
      if (!el || el.type !== 'StringLiteral') return astArg;
      names.push(el.value);
    }
    if (names.length === 0) return astArg;

    // relabel of a MEASURE (or kernel) is the output-side axis renaming of
    // spec §04 — it stays a `relabel(...)` measure node so the density
    // walkers peel it transparently (density.walkAcc / mat-density
    // asScalarFactor). Only relabel of a VALUE rewrites to `record(...)`.
    // Without this guard the single-name scalar-wrap below turns
    // `relabel(Normal(…), ["x"])` into `record(x = Normal(…))`, which the
    // iid/joint density walker then treats as a named-field joint and tries
    // to consume a field `x` from each scalar observation — wrong, and the
    // source of "cannot consume named field 'x' from non-record value".
    if (isMeasureLikeArg(argExpr)) return astArg;

    const loc = astArg.loc;
    const kw = (name: string, value: any) => ({ type: 'KeywordArg', name, value, loc });
    const recordCall = (kwargs: any) => ({
      type: 'CallExpr',
      callee: { type: 'Identifier', name: 'record', loc },
      args: kwargs, loc,
    });

    // Inline ArrayLiteral source: `relabel([a, b, c], ["x", "y", "z"])`
    // → `record(x = a, y = b, z = c)`.
    if (argExpr.type === 'ArrayLiteral') {
      const argElems = argExpr.elements || argExpr.elems || [];
      if (argElems.length !== names.length) return astArg;
      return recordCall(names.map((n: string, i: number) => kw(n, argElems[i])));
    }

    // Inline record(...) source: rename by position.
    if (argExpr.type === 'CallExpr' && argExpr.callee
        && argExpr.callee.type === 'Identifier' && argExpr.callee.name === 'record'
        && Array.isArray(argExpr.args)) {
      const recArgs = argExpr.args.filter((a: any) => a && a.type === 'KeywordArg');
      if (recArgs.length !== names.length) return astArg;
      return recordCall(names.map((n: string, i: number) => kw(n, recArgs[i].value)));
    }

    // Identifier pointing at another binding. Look up the binding's
    // RHS to determine its structural kind:
    //   - inline ArrayLiteral RHS  → reuse element exprs directly.
    //   - inline record(...) RHS   → reuse kwarg-value exprs directly.
    //   - anything else            → bail out (not statically rewritable).
    //
    // We *don't* synthesise IndexExpr / FieldAccess on the binding name
    // — those lower to (get …) / (get_field …) calls that no measure-op
    // classifier handles, which would cascade-prune the relabel binding.
    // Reading the source RHS directly keeps the result in record-of-refs
    // shape, the only form classifyRecordOrJoint accepts.
    if (argExpr.type === 'Identifier') {
      const target = out.get(argExpr.name);
      const targetAst = target && (target.effectiveValue || (target.node && target.node.value));
      if (targetAst && targetAst.type === 'ArrayLiteral') {
        const targetElems = targetAst.elements || targetAst.elems || [];
        if (targetElems.length !== names.length) return astArg;
        return recordCall(names.map((n: string, i: number) => kw(n, targetElems[i])));
      }
      if (targetAst && targetAst.type === 'CallExpr' && targetAst.callee
          && targetAst.callee.type === 'Identifier' && targetAst.callee.name === 'record'
          && Array.isArray(targetAst.args)) {
        const targetKwargs = targetAst.args.filter((a: any) => a && a.type === 'KeywordArg');
        if (targetKwargs.length !== names.length) return astArg;
        // Reuse the source record's kwarg VALUES verbatim (they're
        // already lifted to Identifier refs after the source binding
        // was visited, or are inline exprs ready to be lifted by the
        // outer visit pass). Synthesising FieldAccess (src.a) instead
        // would force the lowerer to introduce get_field nodes that
        // no measure-op classifier handles, breaking the cascade.
        return recordCall(names.map((n: string, i: number) => kw(n, targetKwargs[i].value)));
      }
      // Identifier pointing at neither — fall through.
    }

    // Single-name scalar wrap: relabel(<anything>, [name]) → record(name = arg)
    if (names.length === 1) {
      return recordCall([kw(names[0], argExpr)]);
    }

    return astArg;
  }

  // A reified callable that (directly or mutually) references itself can
  // NOT be beta-reduced to a fixed point — inlining its body re-introduces
  // a call to itself, so the inlineUserCall fixpoint loop would spin
  // forever. FlatPPL is a static flat graph; recursion is not a valid
  // program (the analyzer flags the cycle separately). inlineOnce refuses
  // to expand a recursive callable, leaving the call un-inlined so the
  // fixpoint converges and the pipeline (lift → derivations → DAG viz)
  // stays responsive. Memoised: the recursion property of a callable is
  // stable across the lift. A reachability walk from `fnName` through every
  // referenced binding (visited-guarded) is recursive iff it reaches
  // `fnName` again — catches direct and mutual recursion. For an acyclic
  // (valid) program no callable is ever reachable from itself, so this
  // never refuses a legitimate inline.
  function isRecursiveCallable(fnName: string): boolean {
    // Cache on the (hoisted) function object — fresh per liftInline-
    // Subexpressions call, and free of the temporal-dead-zone a textually-
    // late `const` would hit (the visit pass calls inlineOnce before this
    // point in the function body is reached).
    const cache: Map<string, boolean> = (isRecursiveCallable as any)._cache
      || ((isRecursiveCallable as any)._cache = new Map<string, boolean>());
    if (cache.has(fnName)) return cache.get(fnName)!;
    const visited = new Set<string>();
    const stack = [fnName];
    let recursive = false;
    while (stack.length > 0 && !recursive) {
      const cur = stack.pop()!;
      if (visited.has(cur)) continue;
      visited.add(cur);
      const b = out.get(cur) || bindings.get(cur);
      const v = b && (b.effectiveValue || (b.node && b.node.value));
      if (!v) continue;
      const refs: string[] = [];
      (function collect(node: any) {
        if (node == null || typeof node !== 'object') return;
        if (Array.isArray(node)) { for (const c of node) collect(c); return; }
        if (node.type === 'Identifier' && typeof node.name === 'string') refs.push(node.name);
        for (const k in node) collect(node[k]);
      })(v);
      for (const rn of refs) {
        if (rn === fnName) { recursive = true; break; }
        if (!visited.has(rn)) stack.push(rn);
      }
    }
    cache.set(fnName, recursive);
    return recursive;
  }

  /** §06 tilt fans a common named input out, ignoring closed operands. */
  function inlineTiltApplication(application: any, rhs: any): any {
    const inputNames = (a: any): string[] => {
      if (a.type === 'Identifier') {
        const b = out.get(resolveCallableAlias(a.name, out));
        const t = b?.inferredType;
        if (t?.kind === 'kernel') return t.inputs.map((x: any) => x.name);
        // Lift-created inline reifications have not run type inference.
        return b?.synthetic ? inputNames(b.effectiveValue || b.node.value) : [];
      }
      if (['functionof', 'kernelof', 'fn'].includes(a.callee?.name)) {
        return lowerExpr(a).paramKwargs || [];
      }
      if (a.callee?.name === 'tilt') {
        return inputNames(a.args[0]).length ? inputNames(a.args[0]) : inputNames(a.args[1]);
      }
      return [];
    };
    const perOperand = rhs.args.map(inputNames);
    const names = perOperand.find((ns: string[]) => ns.length);
    if (!names) return application;
    // Repack positional inputs in the result's order. An operand may declare
    // those same names in a different order; forwarding positions would swap
    // their meanings. Type inference has already checked matching interfaces.
    let position = 0;
    const kwargs = application.args.map((a: any) => a.type === 'KeywordArg' ? cloneAst(a) : {
      type: 'KeywordArg', name: names[position++], value: cloneAst(a), loc: a.loc,
    });
    return { ...cloneAst(rhs), args: rhs.args.map((a: any, i: number) => perOperand[i].length
      ? inlineOnce({ type: 'CallExpr', callee: cloneAst(a), args: kwargs, loc: application.loc })
      : cloneAst(a)) };
  }

  // A single tuple supplies positional inputs. Records and tables supply named inputs.
  // Generated calls (e.g. fchain) can appear after the analyzer has bound source calls.
  function splatArgument(arg: any, ordered: boolean): any[] | null {
    // Resolve calls beneath field and index reads before inferring the fields.
    if (arg.type !== 'Identifier') arg = liftValue(cloneAst(arg));
    if (arg.type === 'TupleLiteral') return ordered ? arg.elements.slice() : null;
    if (arg.type === 'CallExpr' && arg.callee?.type === 'Identifier'
        && (arg.callee.name === 'record' || arg.callee.name === 'table')) {
      return (arg.args || []).filter((field: any) => field.type === 'KeywordArg');
    }
    const t = arg.type === 'Identifier' ? out.get(arg.name)?.inferredType : __knownAstType(arg);
    if (ordered && t?.kind === 'tuple') {
      return t.elems.map((_: any, i: number) => AST.IndexExpr(
        cloneAst(arg), [AST.NumberLiteral(i + 1, String(i + 1), arg.loc)], arg.loc));
    }
    const fields = t?.kind === 'record' ? t.fields : t?.kind === 'table' ? t.columns : null;
    return fields && Object.keys(fields).map(name => ({
      type: 'KeywordArg', name,
      value: { type: 'FieldAccess', object: cloneAst(arg), field: name, loc: arg.loc },
      loc: arg.loc,
    }));
  }

  function bindBuiltinInputs(ast: any): any {
    let args = ast.args || [];
    if (!args.length || (args.length > 1 && args[0].type !== 'KeywordArg')) return ast;
    const T = require('./types.ts');
    const sig = T.signatureOf(ast.callee?.name);
    if (!sig || sig.args === null) return ast;
    const iface = T.builtinInterface(ast.callee?.name, sig);
    if (!iface) return ast;
    if (args.length === 1 && args[0].type !== 'KeywordArg') {
      if (T.acceptsPositional(iface, 1)) return ast;
      args = splatArgument(args[0], true);
      if (!args || args.length !== iface.inputs.length) return ast;
      if (args[0].type !== 'KeywordArg') return { ...ast, args };
    }
    const decision = require('./builtin-param-names.ts').namedDecision(iface,
      args.map((a: any) => a.name));
    if (!decision.order) return ast;
    return { ...ast, args: decision.order.map((name: string) =>
      args.find((a: any) => a.name === name).value) };
  }

  function inlineOnce(astArg: any) {
    if (!astArg || astArg.type !== 'CallExpr') return astArg;
    if (astArg.builtin) return bindBuiltinInputs(astArg);
    const selected = inlineTupleProjection(astArg.callee);
    if (selected !== astArg.callee) return inlineOnce({ ...astArg, callee: selected });
    // §04 explicit self qualification selects the same current-module callable.
    if (astArg.callee?.type === 'FieldAccess'
        && astArg.callee.object?.type === 'Identifier'
        && astArg.callee.object.name === 'self' && out.has(astArg.callee.field)) {
      astArg = { ...astArg, callee: makeIdent(astArg.callee.field, astArg.callee.loc) };
    }
    // Expression-headed call (spec §11 / §05 Postfix Call*): the callee
    // is an INLINE reification applied directly — `functionof(e, p=a)(2.5)`,
    // `(x -> 2*x)(3.0)` (the parser desugars lambdas to functionof
    // CallExprs), `fn(2*_)(3.0)`. Treat the callee AST as fnAst with a
    // synthetic binding-type from its head — the entire named-callable
    // substitution machinery below applies unchanged (no name ⇒ no
    // recursion possible). A chained call `f(x)(y)` first applies `f`: a
    // function whose result is a callable reduces to that reification (no
    // closures, so it does not depend on `x`), which this path then applies.
    if (astArg.callee && astArg.callee.type === 'CallExpr'
        && !_isReificationCall(astArg.callee)) {
      const head = inlineOnce(astArg.callee);
      if (head !== astArg.callee && _isReificationCall(head)) {
        return inlineOnce({ ...astArg, callee: head });
      }
    }
    if (astArg.callee && astArg.callee.type === 'CallExpr'
        && astArg.callee.callee && astArg.callee.callee.type === 'Identifier'
        && (astArg.callee.callee.name === 'functionof'
          || astArg.callee.callee.name === 'kernelof'
          || astArg.callee.callee.name === 'fn')) {
      return _inlineApplication(astArg,
        { type: astArg.callee.callee.name }, astArg.callee);
    }
    if (astArg.callee?.callee?.name === 'tilt') {
      return inlineTiltApplication(astArg, astArg.callee);
    }
    if (!astArg.callee || astArg.callee.type !== 'Identifier') return astArg;
    // Callable ALIAS (spec §04 "Aliasing is just assignment"): resolve the
    // call head through any chain of bare aliases (`g = f; b = g(x)`) to the
    // canonical callable, then recurse so the bijection / inlining logic
    // below operates on the REAL callable. Without this a call THROUGH an
    // alias never inlines (the alias's binding-type is the fallback 'call')
    // and the binding gets no derivation; the cross-module idiom
    // `f_b = common.f_b` reduces to this after linking. `resolveCallableAlias`
    // is the ONE alias-chain follow (shared with signatureOf), cycle-guarded.
    const fnName = resolveCallableAlias(astArg.callee.name, out);
    const alias = out.get(fnName)?.node?.value;
    if (alias?.type === 'FieldAccess' && alias.object?.type === 'Identifier'
        && alias.object.name === 'base' && ALL_KNOWN.has(alias.field)) {
      return bindBuiltinInputs({ ...astArg,
        callee: makeIdent(alias.field, astArg.loc), builtin: true });
    }
    if (fnName !== astArg.callee.name) {
      return inlineOnce(Object.assign({}, astArg, { callee: makeIdent(fnName, astArg.loc) }));
    }
    // Use `out`, not `bindings`, so synthesized anon bindings created
    // during the lift pass are visible to inlineOnce too.
    const fnBinding = out.get(fnName);
    if (!fnBinding) return bindBuiltinInputs(astArg);
    // Recursive callable → can't beta-reduce; leave the call un-inlined so
    // the fixpoint converges (see isRecursiveCallable above).
    if (isRecursiveCallable(fnName)) return astArg;
    // We only inline real reified callables. fn and kernelof are
    // lowered to functionof in the IR (see lower.js); for AST-level
    // inlining we still see the surface forms, so we accept all
    // three. The substitution rules below assume named (kwarg)
    // parameters, which works because:
    //   - functionof: surface form is already named.
    //   - kernelof: same surface shape.
    //   - fn(...): surface form has positional `_` holes; per spec
    //     §sec:fn line 593-595 each hole is normatively named
    //     `arg1`, `arg2`, …, so positional call args bind in order
    //     and `argN=` kwargs bind to the N-th hole. Handled below.
    // Bijection is semantically `f` — calling it dispatches to the
    // forward function. Rewrite `b(x...)` to `<f-ref>(x...)` and
    // recurse so inlineOnce inlines f's body. f is the first arg of
    // the bijection call; inlineBijectionLift has hoisted any inline
    // shape to an anon binding, so it's always an Identifier here.
    if (fnBinding.type === 'bijection') {
      const bijAst = fnBinding.node && fnBinding.node.value;
      const fIdent = bijAst && bijAst.args && bijAst.args[0];
      if (fIdent && fIdent.type === 'Identifier') {
        const rewritten = Object.assign({}, astArg, {
          callee: makeIdent(fIdent.name, astArg.loc),
        });
        return inlineOnce(rewritten);
      }
      return astArg;
    }
    // Applying a kernel `joint` (spec §06 "Uniform kernel extension" + the
    // `joint` entry: "a kernel that fans a single input out to all component
    // kernels"). `joint` is not a reified callable, so the machinery above does
    // not reach it — rewrite the fan-out into the equivalent single
    // reification first, then inline THAT. One reification means ONE closure
    // synthesis, which is what makes the retained semantics fall out; see
    // `_jointFanoutAsFunctionof`.
    if (fnBinding.type === 'call') {
      const rhs = fnBinding.node && fnBinding.node.value;
      if (rhs?.callee?.name === 'tilt') return inlineTiltApplication(astArg, rhs);
      if (fnBinding.inferredType?.kind === 'kernel' && rhs?.type === 'CallExpr'
          && rhs.callee?.type === 'Identifier' && rhs.callee.name === 'pushfwd'
          && rhs.args?.length === 2) {
        // §06 uniform kernel extension: pushfwd(f, K)(x) = pushfwd(f, K(x)).
        return { ...cloneAst(rhs), args: [cloneAst(rhs.args[0]), {
          type: 'CallExpr', callee: cloneAst(rhs.args[1]),
          args: cloneAst(astArg.args), loc: astArg.loc,
        }] };
      }
      const synth = _jointFanoutAsFunctionof(fnBinding);
      if (synth) return _inlineApplication(astArg, { type: 'functionof' }, synth);
      return astArg;
    }
    if (fnBinding.type !== 'functionof' && fnBinding.type !== 'kernelof'
        && fnBinding.type !== 'fn') {
      return astArg;
    }
    // Use effectiveValue when the analyzer synthesised one (e.g. a
    // disintegrate-derived kernel/prior pair, where the literal RHS
    // is `disintegrate(selector, M)` but the effective form is the
    // synthesised `kernelof(body, kw=...)`). Without this, inlineOnce
    // would grab `disintegrate`'s first arg — the selector array
    // literal — and treat it as the kernel body, producing wildly
    // wrong inlinings (the restrict-expand complement-route bug).
    const fnAst = (fnBinding.effectiveValue
      || (fnBinding.node && fnBinding.node.value));
    return _inlineApplication(astArg, fnBinding, fnAst);
  }

  // Apply each kernel within its own boundary before forming the product.
  // A shared input name fans out, but never substitutes an ambient parameter
  // inside another component's measure or marginal law.
  function _jointFanoutAsFunctionof(fnBinding: any) {
    const jAst = fnBinding.node?.value;
    const inputs = fnBinding.inferredType?.inputs;
    if (jAst?.callee?.name !== 'joint' || !inputs?.length) return null;
    const inputKeys = new Map(inputs.map((input: any) => [input.name, freshName()]));
    const newArgs = jAst.args.map((arg: any) => {
      const component = arg.type === 'KeywordArg' ? arg.value : arg;
      const ref = component.type === 'Identifier' ? component.name
        : component.type === 'FieldAccess' && component.object?.name === 'self'
          ? component.field : null;
      const name = ref ? resolveCallableAlias(ref, out) : null;
      const binding = name && (out.get(name) || bindings.get(name));
      let names = binding?.inferredType?.kind === 'kernel'
        ? binding.inferredType.inputs.map((input: any) => input.name) : [];
      const head = component.callee?.name;
      if (head === 'functionof' || head === 'kernelof') {
        names = component.args.slice(1).map((kw: any) => kw.name);
      } else if (head === 'fn') {
        names = Array.from({ length: component.holeCount ?? countHoles(component.args[0]) }, (_, i) => 'arg' + (i + 1));
      }
      const value = names.length ? {
        type: 'CallExpr', callee: name ? makeIdent(name, component.loc) : cloneAst(component),
        loc: component.loc,
        args: names.map((name: string) => ({
          type: 'KeywordArg', name,
          value: { type: 'Placeholder', name: inputKeys.get(name), loc: component.loc }, loc: component.loc,
        })),
      } : cloneAst(component);
      return arg.type === 'KeywordArg' ? { ...arg, value } : value;
    });
    return {
      type: 'CallExpr', callee: makeIdent('functionof', jAst.loc), loc: jAst.loc, orderedInputs: false,
      args: [{ ...jAst, args: newArgs }, ...inputs.map((input: any) => ({
        type: 'KeywordArg', name: input.name, loc: jAst.loc,
        value: { type: 'Placeholder', name: inputKeys.get(input.name), loc: jAst.loc },
      }))],
    };
  }

  // Apply a reified callable's AST (`fnAst` — a functionof / kernelof /
  // fn CallExpr) to a call site (`astArg`), substituting boundary args +
  // synthesizing the closure. Shared by the named path (inlineOnce
  // resolves fnAst from the callee binding) and the expression-headed
  // path (spec §11 — fnAst IS the inline callee). `fnBinding` carries at
  // least the callable's `type`; synthetic for the inline case.
  function _inlineApplication(astArg: any, fnBinding: any, fnAst: any) {
    if (!fnAst || fnAst.type !== 'CallExpr' || !fnAst.args || fnAst.args.length === 0) {
      return astArg;
    }
    // After picking effectiveValue we may now be looking at a
    // `kernelof(...)` AST (synthesised form). The body-substitution
    // rules below assume the same call-positional structure that
    // functionof / kernelof / fn use: args[0] = body, args[1..] =
    // boundary kwargs. Both functionof and the synthesised kernelof
    // satisfy this — but if a future synthesis emits a different
    // head, we'd need additional dispatch here.
    if (fnAst.callee && fnAst.callee.type === 'Identifier') {
      const head = fnAst.callee.name;
      if (head !== 'functionof' && head !== 'kernelof' && head !== 'fn') {
        // Unsupported synthesised shape — bail rather than mis-inline.
        return astArg;
      }
    }

    // The function's body is the first positional arg.
    const bodyAst = fnAst.args[0];
    if (!bodyAst || bodyAst.type === 'KeywordArg') return astArg;

    // Build the substitution: surface kwarg name → call's arg AST.
    // Then map surface → internal (the placeholder/binding name used
    // in the body via %local) so we can substitute body identifiers.
    //
    // Surface order is the order of kwargs in the function's
    // declaration. The boundary kwarg's VALUE side determines what
    // node the body refers to:
    //   - Identifier (e.g. `theta1 = theta1`)   → body has
    //     Identifier 'theta1'; substitute by name.
    //   - Placeholder (e.g. `par = _par_`)      → body has
    //     Placeholder 'par'; substitute via a sentinel-prefixed key
    //     so it doesn't collide with same-named Identifiers in the
    //     body (substituteIdents reads both shapes).
    //   - anything else (complex boundary expr) → use the surface
    //     name as a fallback; real boundary surgery deferred.
    // §04: fn inputs are arg1, arg2, … and use ordinary call binding.
    const surfaceOrder: string[] = fnBinding.type === 'fn'
      ? Array.from({ length: fnAst.holeCount ?? countHoles(bodyAst) }, (_, i) => `arg${i + 1}`)
      : [];
    const internalForSurface: Record<string, any> = {};
    for (let i = 1; i < fnAst.args.length; i++) {
      const a = fnAst.args[i];
      if (a.type !== 'KeywordArg') continue;
      surfaceOrder.push(a.name);
      if (a.value && a.value.type === 'Identifier') {
        internalForSurface[a.name] = a.value.name;
      } else if (a.value && a.value.type === 'Placeholder') {
        internalForSurface[a.name] = PLACEHOLDER_SUB_PREFIX + a.value.name;
      } else {
        // Boundary kwarg value is a complex expression
        // (e.g. functionof(body, theta = some_call(x))). The spec's
        // boundary-substitution semantics replace `theta` in the body
        // with the *substituted* form of `some_call(x)`, but doing so
        // correctly requires walking the body for refs to a synthetic
        // boundary node — work we haven't implemented yet.
        // Bail out of inlining rather than silently produce a wrong
        // substitution: leave the user-call as-is so the classifier
        // surfaces a clean "unsupported" outcome (no derivation)
        // instead of an IR with unbound %local refs that crash later.
        return astArg;
      }
    }

    // Implicit boundaries (spec §04 sec:functionof) are already
    // materialised by canonicalizeImplicitBoundaries (called at the
    // top of liftInlineSubexpressions). That pass rewrites the
    // function's AST so args[1+] carries explicit KeywordArgs for
    // every parametric leaf, and the loop above picks them up. So
    // surfaceOrder is correctly populated here regardless of whether
    // the user wrote kwargs or relied on the implicit form.

    // §04: a sole record/table stays whole when this interface admits one
    // positional argument. Otherwise bind its fields by name, never retrying
    // the other convention after a domain or field mismatch.
    const whole = require('./types.ts').acceptsPositional({
      params: surfaceOrder, orderedInputs: fnAst.orderedInputs,
    }, 1);
    let callArgs = astArg.args || [];
    if (!whole && callArgs.length === 1
        && callArgs[0].type !== 'KeywordArg'
        && surfaceOrder.length >= 1) {
      const splatted = splatArgument(callArgs[0], fnAst.orderedInputs !== false);
      if (splatted) {
        if (splatted[0]?.type === 'KeywordArg') {
          const names = new Set(splatted.map((f: any) => f.name));
          if (!surfaceOrder.every((n: string) => names.has(n))) return astArg;
        }
        callArgs = splatted;
      }
    }

    if (fnAst.orderedInputs === false && callArgs.some((a: any) => a.type !== 'KeywordArg')) return astArg;

    // Bind fn arguments before substituting holes, including record/table splats.
    if (fnBinding.type === 'fn') {
      const positional = new Array(surfaceOrder.length).fill(undefined);
      let posIdx = 0;
      for (const a of callArgs) {
        const idx = a.type === 'KeywordArg' ? surfaceOrder.indexOf(a.name) : posIdx++;
        if (idx >= 0 && idx < positional.length) {
          positional[idx] = a.type === 'KeywordArg' ? a.value : a;
        }
      }
      return substituteHolesPositional(cloneAst(bodyAst), positional);
    }

    // Walk the call's args. KeywordArg → match by surface name;
    // positional → match by surfaceOrder.
    const argMap = Object.create(null);
    let posIdx = 0;
    for (const a of callArgs) {
      if (a.type === 'KeywordArg') {
        const internal = internalForSurface[a.name];
        if (internal) argMap[internal] = a.value;
      } else {
        const surface = surfaceOrder[posIdx++];
        const internal = surface ? internalForSurface[surface] : null;
        if (internal) argMap[internal] = a;
      }
    }

    // Closure walk: find every transitive ancestor of the body that
    // (1) isn't a boundary itself and (2) isn't fixed-phase (per spec
    // §sec:functionof line 322-323, fixed ancestors are closed over,
    // not copied). For each closure binding, allocate a fresh
    // synthetic name and synthesize a substituted copy of its RHS.
    // After this, refs to closure bindings inside the body resolve
    // to the synthesized copies; refs to boundaries resolve to call
    // args; refs to closed-over fixed bindings resolve to outer-scope
    // refs unchanged.
    //
    // For value functions where boundaries are placeholders that
    // appear only in the body's direct AST (no transitive refs in
    // other bindings), the closure is empty and this collapses to a
    // pure body-level substitution — same as the pre-closure-walk
    // behaviour.
    const boundaries = new Set<string>();
    for (const k in argMap) boundaries.add(k);

    const { copies, root } = computeClosure(bodyAst, boundaries);

    // A deferred call needs a named target so the IR inliner can find
    // its body even for an expression-headed call, e.g. functionof(m,a)(t+1).
    function deferredCall() {
      onDeferredCall?.();
      if (astArg.callee.type === 'Identifier') return astArg;
      const name = freshName();
      visit(fnAst);
      out.set(name, { ...makeSyntheticBinding(name, fnAst), inferredType: __knownAstType(fnAst) });
      return { ...astArg, callee: makeIdent(name, fnAst.loc) };
    }

    // A closure copy outside an enclosing lambda would lose its local
    // placeholder or hole before lowering. Leave the call in the
    // body for the IR inliner, as with a shared local argument below.
    if (copies.length && (fnBinding.inferredType ?? __knownAstType(fnAst))?.kind === 'function'
        && Object.values(argMap).some(containsHoleOrPlaceholder)) return deferredCall();

    // Each argument is evaluated once (the engine's read-count rule, as for
    // the IR `let`). One that the body reads two or more times, and that is
    // not a leaf, becomes a synthetic binding the reads name, rather than a
    // copy at each read. It moves to module scope only when it reads no input
    // of an enclosing function. Otherwise the call stays a call, and the IR
    // inliner binds that argument once in a `let`.
    if (fnBinding.type === 'functionof' || fnBinding.type === 'kernelof') {
      const reads = _readCounts([bodyAst, ...copies.map(({ name: nm }) => {
        const b = out.get(nm) || bindings.get(nm);
        return b && b.node && b.node.value;
      })], argMap);
      const shared = Object.keys(argMap).filter((key) => (reads.get(key) || 0) >= 2 && !_isLeafAst(argMap[key]));
      if (shared.some((key) => !_isClosedAst(argMap[key]))) return deferredCall();
      for (const key of shared) {
        const arg = argMap[key];
        // One binding per distinct argument: an application inlined twice
        // (once in a pass whose result is discarded) names the same one.
        const shape = JSON.stringify(arg, (k, v) => (k === 'loc' ? undefined : v));
        let fresh = sharedArgNames.get(shape);
        if (!fresh || !out.has(fresh)) {
          fresh = freshSharedName();
          const value = inlineUserCall(cloneAst(arg));
          visit(value);
          // A shared argument needs the same type as a named expression
          // when later passes distinguish derived values from draws.
          const shared: any = makeSyntheticBinding(fresh, value);
          shared.inferredType = __knownAstType(value);
          out.set(fresh, shared);
          sharedArgNames.set(shape, fresh);
        }
        argMap[key] = makeIdent(fresh, arg.loc);
      }
    }

    // Only kernels retain their input domains after application. A value
    // function can compute a fixed point or pass through an outer kernel input.
    const callable = fnBinding.inferredType ?? __knownAstType(fnAst);
    if (callable?.kind !== 'function') {
      for (const name of boundaries) {
        const arg = argMap[name];
        const binding = out.get(name) || bindings.get(name);
        const value = binding?.node?.value;
        const set = value?.callee?.name === 'elementof' ? value.args[0] : null;
        let domain = set?.name;
        // §06. Unconstrained kernel parameters range over their argument
        // type, even when the application supplies a single fixed value.
        if (!set && callable?.kind === 'kernel' && arg) {
          const type = __knownAstType(arg);
          if (type?.kind === 'scalar' && type.prim === 'real') domain = 'reals';
        }
        let bounds;
        if (set?.callee?.name === 'interval') {
          const [lo, hi] = set.args.map((endpoint: any) =>
            require('./ir-shared.ts').resolveConstant(lowerExpr(endpoint, liftLowerCtx), out, new Set()));
          if (typeof lo === 'number' && typeof hi === 'number') {
            domain = lo < hi ? 'nontrivialInterval' : 'singleton';
            bounds = [lo, hi];
          } else domain = 'interval';
        }
        if (arg) argMap[name] = { ...arg, kernelInput: { name, domain, bounds } };
      }
    }

    // Allocate fresh synthetic names per closure binding and add
    // them to the substitution map. We use freshName() here so
    // closure-synthesized bindings share the same monotonically-
    // increasing __anon counter as inline-lifted anons; this keeps
    // generated names stable across runs and avoids perturbing other
    // anons' indices when no synthesis happens (closure empty).
    for (const key of boundaries) {
      const arg = argMap[key];
      if (arg && typeof arg === 'object') argumentScope.set(arg, new Set([boundaries]));
    }
    for (const { name, scope } of copies) {
      scope.sub[name] = makeIdent(freshName(), bodyAst.loc);
    }
    // Arguments are values in the caller. A nested callable only sees
    // those arguments that its own input nodes have not cut off.
    for (const scope of new Set([root, ...copies.map(c => c.bodyScope)])) {
      for (const name of boundaries) if (!scope.hidden.has(name)) scope.sub[name] = argMap[name];
    }

    // Synthesize each closure binding's RHS with substitution applied.
    // Each synthesized binding's RHS is a clone-with-substitutions of
    // the original — including refs to other closure members, which
    // resolve via argMap to their fresh names. So the synthesized
    // closure forms a self-contained subgraph with the call args at
    // its leaves.
    //
    // The cloned RHS may contain user calls (e.g., `a = f_a(par=beta1)`
    // clones with substitution to `__anon_a = f_a(par=__anon_beta1)`,
    // which still has a user call in it) and inline subexpressions
    // that haven't been lifted to anons. Run the same inline-and-lift
    // pipeline on each clone — same machinery the main loop applies
    // to user bindings — so the synthesized closure is fully ready
    // for classification.
    for (const { name: origName, scope, bodyScope } of copies) {
      // Mirror computeClosure: prefer the post-lift form. A lifted
      // anon (e.g. __anon3 = Normal(mu=theta1, sigma=theta2)) only
      // lives in `out`, and skipping it leaves the body referencing
      // the fresh closure name with no binding behind it.
      const orig = out.get(origName) || bindings.get(origName);
      // A decomposed name's own value is its accessor; `node.value` is the
      // whole right-hand side it decomposes.
      const origValue = orig && (orig.effectiveValue || (orig.node && orig.node.value));
      if (!origValue) continue;
      // Re-lower an affine Gaussian AFTER boundary substitution. Copying its
      // pushfwd AST would discard the bijection's parameter IR side marker.
      let newRhs = substituteIdents(measureConstructors.get(origValue) || origValue, bodyScope.sub);
      const inner = bindingScope.get(origValue);
      if (inner) bindingScope.set(newRhs, inner);
      newRhs = inlineUserCall(newRhs);
      visit(newRhs);
      const fresh = scope.sub[origName].name;
      const synth: any = makeSyntheticBinding(fresh, newRhs);
      // Boundary arguments have already passed domain checks. Preserve the
      // inferred shape, including matrix dimensions needed by affine lowering.
      synth.inferredType = orig.inferredType;
      // Keep the source identity for consumers that distinguish copied draws
      // from constructor measures when the inferred type remains unresolved.
      synth.closureOf = origName;
      bindingScope.set(synth, boundaries);
      out.set(fresh, synth);
    }

    // Substitution already copies the body and every inserted argument.
    const inlined = substituteIdents(bodyAst, root.sub);
    // A `kernelof` reifies its argument to a MEASURE (the law of the
    // reified value), so applying it yields that measure — NOT the bare
    // value. At the AST surface level `kernelof(x, kw)`'s body arg is the
    // raw value `x`, so the inlined application must be wrapped in
    // `lawof(...)` to be measure-valued. This mirrors lower.ts's IR-level
    // `kernelof(x, kw) → functionof(lawof(x), kw)` lowering. Without it,
    // `generator(pars)` (with `generator = kernelof(x, …)`) inlined to the variate `x`
    // instead of `lawof(x)`, so e.g. `iid(generator(pars), n)` became the
    // malformed `iid(draw(<dist>), n)` (an iid over a variate, not a
    // measure) and never classified. functionof / fn yield the value
    // itself and are NOT wrapped (the fn branch returned earlier).
    if (fnAst.callee && fnAst.callee.type === 'Identifier'
        && fnAst.callee.name === 'kernelof') {
      // §04: an inline output gets its binding only when lawof is lifted.
      const law = {
        type: 'CallExpr', callee: makeIdent('lawof', astArg.loc),
        args: [inlined], loc: astArg.loc,
      };
      bindingScope.set(law, boundaries);
      return law;
    }
    if (inlined.callee?.name === 'lawof') bindingScope.set(inlined, boundaries);
    return inlined;
  }

  /**
   * Compute the transitive ancestor closure of `bodyAst`'s refs,
   * stopping at each callable's own boundary. A binding can occur both
   * inside and outside that cut and require two different substitutions.
   *
   * Op-agnostic: just follows refs through binding RHS ASTs.
   * `lawof`, `draw`, `weighted`, `iid`, `record`, etc. all walk
   * through their operands without special-casing — substitution
   * propagates through any tree shape.
   */
  function computeClosure(bodyAst: any, boundaries: Set<string>) {
    function newScope(hidden: Set<string>) {
      return { hidden, seen: new Set<string>(), sub: Object.create(null) };
    }
    const root = newScope(new Set());
    type Scope = typeof root;
    type Member = { name: string; scope: Scope; bodyScope: Scope; refs: Set<string> };
    const reachable: Member[] = [];
    const scopes = new Map<string, Scope>();

    function identsOf(node: any, acc: Set<string>) {
      if (node == null || typeof node !== 'object') return;
      if (Array.isArray(node)) { for (const c of node) identsOf(c, acc); return; }
      if (node.type === 'Identifier') acc.add(node.name);
      if (node.type === 'FieldAccess' && node.object?.type === 'Identifier'
          && node.object.name === 'self') acc.add(node.field);
      // Placeholder refs (arrow-style `par -> ...` boundaries) are a
      // distinct node shape from Identifier — substituteIdents matches
      // them via the sentinel-prefixed key (see PLACEHOLDER_SUB_PREFIX
      // above), so boundary-dependency detection must use the same key
      // or a Placeholder-boundary ref is invisible to `boundaries.has(r)`
      // and every downstream member wrongly stays shared.
      if (node.type === 'Placeholder') acc.add(PLACEHOLDER_SUB_PREFIX + node.name);
      for (const k in node) if (k !== 'loc') identsOf(node[k], acc);
    }
    function walk(name: string, scope: Scope) {
      if (scope.hidden.has(name) || scope.seen.has(name)) return;
      if (boundaries.has(name)) return;          // boundary → substituted directly
      const b = out.get(name) || bindings.get(name);
      if (!b) return;                            // built-in / unknown
      // A fixed measure or callback can enclose a law whose ancestors
      // are cut by the kernel, including through a named alias (§04).
      if (b.phase === 'fixed' && b.type !== 'lawof'
          && !['measure', 'function'].includes(b.inferredType?.kind)) return;
      scope.seen.add(name);
      const value = b.effectiveValue || (b.node && b.node.value);
      // The cut applies through intermediate bindings too. In h = functionof(m, a),
      // following m must stop at a even when the caller also uses a directly.
      let bodyScope = scope;
      const inner = value && _reificationBoundaryNames(value);
      if (inner && (inner.identifiers.length || inner.placeholders.length)) {
        const hidden = new Set([...scope.hidden, ...inner.identifiers]);
        for (const p of inner.placeholders) hidden.add(PLACEHOLDER_SUB_PREFIX + p);
        const key = [...hidden].sort().join('\u0001');
        bodyScope = scopes.get(key) ?? newScope(hidden);
        scopes.set(key, bodyScope);
      }
      // The lifted body may now refer to copies of a callee's ancestors.
      // Its source dependencies still name the original arguments.
      const callback = b.inferredType?.kind === 'function';
      const refs = callback ? collectSelfRefs(lowerExpr(value, liftLowerCtx), true) : new Set<string>();
      if (!callback) identsOf(measureConstructors.get(value) || value, refs);
      reachable.push({ name, scope, bodyScope, refs });
      for (const r of refs) walk(r, bodyScope);
    }
    const bodyRefs = new Set<string>();
    identsOf(bodyAst, bodyRefs);
    for (const r of bodyRefs) walk(r, root);

    // Phase 2 — fixpoint: a reachable member is COPIED iff its RHS subtree
    // references a boundary directly, or references another already-copied
    // member. Boundary-independent members are left out → shared (their refs
    // in the inlined body keep the original name → resolve to the outer
    // binding, so a point-override patches the one instance the body uses).
    // This is the #265 fix: only members that must thread a substituted
    // boundary get a fresh, independent copy.
    const copies: Member[] = [];
    let changed = true;
    while (changed) {
      changed = false;
      for (const member of reachable) {
        const { name, scope, bodyScope, refs } = member;
        if (name in scope.sub) continue;
        for (const r of refs) {
          if (bodyScope.hidden.has(r) || !(boundaries.has(r) || r in bodyScope.sub)) continue;
          scope.sub[name] = null; // allocate the fresh name only when applying
          copies.push(member);
          changed = true;
          break;
        }
      }
    }
    return { copies, root };
  }

  function substituteIdents(ast: any, sub: any): any {
    if (ast == null || typeof ast !== 'object') return ast;
    const result = substituteNode(ast, sub);
    // When copying a call inside another kernel, the inner call still
    // receives the substituted expression as one argument.
    const scope = argumentScope.get(ast);
    if (scope) argumentScope.set(result, new Set([...scope, ...(argumentScope.get(result) ?? [])]));
    return result;
  }

  function substituteNode(ast: any, sub: any): any {
    if (Array.isArray(ast)) return ast.map((c: any) => substituteIdents(c, sub));
    if (ast.type === 'Identifier' && sub[ast.name]) {
      // Replace with a clone of the substitute so mutations to either
      // side don't bleed across the boundary.
      return cloneAst(sub[ast.name]);
    }
    if (ast.type === 'FieldAccess' && ast.object?.type === 'Identifier'
        && ast.object.name === 'self' && sub[ast.field]) {
      return cloneAst(sub[ast.field]);
    }
    if (ast.type === 'Placeholder' && sub[PLACEHOLDER_SUB_PREFIX + ast.name]) {
      // Placeholder boundary applied — substitute with the call's arg.
      // Sentinel-prefixed key avoids collision with same-named
      // Identifier substitutions when both shapes appear in the body.
      return cloneAst(sub[PLACEHOLDER_SUB_PREFIX + ast.name]);
    }
    // A nested reification binds its own boundary nodes (§04 "Placeholders and
    // holes": a placeholder's scope is the nearest enclosing reification), so
    // the applied function's inputs are not substituted where it rebinds them.
    const inner = _reificationBoundaryNames(ast);
    if (inner) {
      const narrowed = Object.assign({}, sub);
      for (const name of inner.identifiers) delete narrowed[name];
      for (const name of inner.placeholders) delete narrowed[PLACEHOLDER_SUB_PREFIX + name];
      sub = narrowed;
    }
    const out: Record<string, any> = {};
    // A reclosed inner expression no longer denotes an input of the
    // enclosing kernel. Its substituted leaves carry the active domains.
    for (const k in ast) if (k !== 'kernelInput') out[k] = k === 'loc' ? ast[k] : substituteIdents(ast[k], sub);
    return out;
  }

  // The identifier and placeholder names a `functionof` / `kernelof` call
  // binds as boundary nodes, from its keyword values and bare boundary
  // arguments, or null for any other node.
  function _isReificationCall(ast: any): boolean {
    return !!(ast && ast.type === 'CallExpr' && ast.callee?.type === 'Identifier'
      && ['functionof', 'kernelof', 'fn'].includes(ast.callee.name));
  }

  function _reificationBoundaryNames(ast: any): { identifiers: string[], placeholders: string[] } | null {
    if (ast.type !== 'CallExpr' || ast.callee?.type !== 'Identifier') return null;
    const head = ast.callee.name;
    if (head !== 'functionof' && head !== 'kernelof') return null;
    if (!ast.builtin && out.has(head)) return null;
    const identifiers: string[] = [], placeholders: string[] = [];
    for (const a of (ast.args || []).slice(1)) {
      const node = a && a.type === 'KeywordArg' ? a.value : a;
      if (node?.type === 'Identifier') identifiers.push(node.name);
      else if (node?.type === 'Placeholder') placeholders.push(node.name);
    }
    return { identifiers, placeholders };
  }

  // Walk the AST in reading order, replacing each Hole with the
  // corresponding positional arg. Holes whose `positional[i]` is
  // undefined stay as Hole (unbound — caller's responsibility to
  // flag the missing arg).
  function substituteHolesPositional(ast: any, positional: any[]) {
    let i = 0;
    function walk(node: any): any {
      if (node == null || typeof node !== 'object') return node;
      if (Array.isArray(node)) return node.map(walk);
      // A nested fn owns its holes, independently of this application's args.
      if (node.type === 'CallExpr' && node.callee?.type === 'Identifier'
          && node.callee.name === 'fn' && (node.builtin || !bindingNames.has('fn'))) return node;
      if (node.type === 'Hole') {
        const arg = positional[node.holeIndex ?? i++];
        return arg ? cloneAst(arg) : node;
      }
      const out: Record<string, any> = {};
      for (const k in node) out[k] = walk(node[k]);
      return out;
    }
    return walk(ast);
  }

  function countHoles(ast: any, bind = false) {
    let n = 0;
    (function walk(node: any) {
      if (node == null || typeof node !== 'object') return;
      if (Array.isArray(node)) { for (const c of node) walk(c); return; }
      if (node.type === 'CallExpr' && node.callee?.type === 'Identifier'
          && node.callee.name === 'fn' && (node.builtin || !bindingNames.has('fn'))) return;
      if (node.type === 'Hole') {
        if (bind) node.holeIndex = n;
        n++;
        return;
      }
      for (const k in node) walk(node[k]);
    })(ast);
    return n;
  }
}

// Whether `ir` is a (possibly nested) literal numeric/boolean array —
// `vector(lit, lit, ...)` at any rank, e.g. the rank-2 `[[0.0]]`
// kernel-param / observed-data literals a flattened nested-iid density
// lowering emits (spec §03 "vectors of vectors"; determiniser: a
// composed/nested `iid` peels to a single `sum(broadcast(
// builtin_logdensityof, K, <rank-d size-1 array-of-records>,
// <rank-d obs>))`, whose params/obs are rank-d bracket literals, not
// flat rank-1 ones). Recurses through nested `vector(...)` calls so a
// literal array of ANY nesting depth qualifies, not just one level —
// the original one-level-only check rejected `[[0.0]]` (its single
// element is itself a `vector` call, not a `lit`/`const`), which
// silently dropped the containing binding from the derivation graph
// (`isEvaluable` returning false ⇒ `classifyDerivation` returns null)
// instead of scoring it.
function _isLiteralNumericVector(ir: any): boolean {
  if (!ir || ir.kind !== 'call' || ir.op !== 'vector' || !Array.isArray(ir.args)) {
    return false;
  }
  for (const a of ir.args) {
    if (!a) return false;
    if (a.kind === 'lit' || a.kind === 'const') continue;
    if (_isLiteralNumericVector(a)) continue;
    return false;
  }
  return true;
}

/**
 * Whether the worker's evaluateExpr can compute this IR end-to-end
 * given a numeric env. Conservative — returns false for anything we're
 * not 100% sure the evaluator handles, so the orchestrator can short-
 * circuit before involving the worker.
 */
function _isEvaluableArrayArg(ir: any, bindings: any): boolean {
  return !!ir && ir.kind === 'call' && ir.op === 'vector' && Array.isArray(ir.args) && ir.args.length > 0
    && ir.args.every((e: any) => isEvaluable(e, bindings) || _isEvaluableArrayArg(e, bindings));
}

function isEvaluable(ir: IRNode | null | undefined, bindings?: any): boolean {
  if (!ir) return false;
  switch (ir.kind) {
    case 'lit':         return typeof ir.value === 'number' || typeof ir.value === 'boolean';
    case 'const':       // pi, inf, im — evaluator resolves these.
                        return true;
    case 'ref':         // resolved against env at evaluation time.
                        return true;
    case 'axis':        // resolved against the enclosing aggregate's axis env.
                        return true;
    case 'call':
      // Special case: a `vector(...)` whose elements are ALL pure
      // literals / consts (no refs) is a constant integer/real array
      // and IS evaluable as a value. The general `vector` op stays
      // out of EVALUABLE_OPS because vectors-with-stochastic-refs
      // (`[mu, 1.0]`) need the array-derivation path; but
      // shape-fold emits literal-only vectors (e.g. for
      // `indicesof0(C)` → `vector(lit_0, lit_1, lit_2)`) that the
      // aggregate body in fusion (a) Step 2 indexes via `get(vec,
      // .j)`. Treating literal-only vectors as evaluable lets that
      // pattern classify cleanly.
      if (ir.op === 'vector' && Array.isArray(ir.args) && _isLiteralNumericVector(ir)) {
        return true;
      }
      const standard = ir.target && bindings
        ? require('./standard-modules.ts').standardModuleBinding(ir, bindings, 'ir') : null;
      if ((!ir.op || !EVALUABLE_OPS.has(ir.op))
          && !(standard?.kind === 'function' && typeof standard.impl === 'function')) return false;
      if (ir.op === 'get_field') {
        const args = ir.args || [];
        return args.length === 2 && isEvaluable(args[0], bindings)
          && args[1].kind === 'lit' && typeof args[1].value === 'string';
      }
      // rand(measure, state) — the measure arg is a measure IR passed
      // verbatim to the trace evaluator, NOT a value expression. So we
      // only require the state (second) arg to be evaluable; whether
      // the measure is sampleable is the trace evaluator's call. Same
      // logic for any future state-threaded primitive that takes a
      // measure literal (none today besides rand).
      if (ir.op === 'rand') {
        const args = ir.args || [];
        if (args.length !== 2) return false;
        return isEvaluable(args[1], bindings);
      }
      // rand_succ(state) — the value-domain composite-rand successor
      // (split lane 1). One arg, the rngstate (itself evaluable).
      // Synthesised by the lift rand_succ rewrite; never surface syntax.
      if (ir.op === 'rand_succ') {
        const args = ir.args || [];
        if (args.length !== 1) return false;
        return isEvaluable(args[0], bindings);
      }
      // aggregate(f_reduction, output_axes, expr) — the second arg is
      // always a `vector(...)` of axis refs by construction (the
      // analyzer enforces). vector is deliberately NOT in EVALUABLE_OPS
      // (stochastic-element arrays must stay in the kind:'array' path),
      // so we skip the output_axes arg here and just check the
      // reduction ref (always evaluable) + the expr (the user-written
      // contraction body, which carries axis refs but otherwise looks
      // like a normal value expression).
      if (ir.op === 'aggregate') {
        const args = ir.args || [];
        if (args.length !== 3) return false;
        return isEvaluable(args[0], bindings) && isEvaluable(args[2], bindings);
      }
      // broadcast(f, args, kwargs) — args[0] is a CALLABLE (a function
      // ref OR an inline `functionof(...)` produced by the dotted-
      // operator lowering, e.g. `.+` → `broadcast(functionof(_a + _b),
      // …)`). functionof isn't in EVALUABLE_OPS (it's a measure/
      // callable shape, not a value), so naively recursing into args[0]
      // would reject the whole call. Same structural exception
      // aggregate uses for its reduction ref: skip the callable, only
      // require the collection / scalar args + kwargs to be evaluable.
      // Kernel-broadcast (head is a distribution constructor) lands in
      // classifyKernelBroadcast before this path can fire, so we
      // don't have to distinguish it here.
      if (ir.op === 'broadcast') {
        const args = ir.args || [];
        if (args.length < 1) return false;
        // A dotted operator keeps an inline array operand, as ordinary calls do.
        const operand = (a: any) => isEvaluable(a, bindings) || _isEvaluableArrayArg(a, bindings);
        for (let i = 1; i < args.length; i++) {
          if (!operand(args[i])) return false;
        }
        if (ir.kwargs) {
          for (const k in ir.kwargs) if (!operand(ir.kwargs[k])) return false;
        }
        return true;
      }
      // x in S (spec §07 membership) — args[1] is a SET descriptor
      // (interval(...) / a named set), NOT a value expression. interval and
      // the set constructors aren't in EVALUABLE_OPS, so naively recursing
      // into the set arg would reject the whole call (same structural
      // exception aggregate/broadcast use for their non-value args). Require
      // only the tested value (args[0]) be evaluable; the set arg is resolved
      // when membership is computed (sampler.evaluateCall `in` case).
      if (ir.op === 'in') {
        const args = ir.args || [];
        if (args.length !== 2) return false;
        return isEvaluable(args[0], bindings);
      }
      // Standard-module string controls are complete scalar arguments, not
      // sampled numeric leaves. Keep the allowance on their declared input so
      // a live numerical call with a literal mode remains evaluable.
      if (standard?.kind === 'function' && standard.sig?.inputs?.some((input: any) =>
        input.type?.kind === 'scalar' && input.type.prim === 'string')) {
        const inputs = standard.sig?.inputs || [];
        const operand = (arg: any, input: any) => isEvaluable(arg, bindings)
          || _isEvaluableArrayArg(arg, bindings)
          || (input?.type?.kind === 'scalar' && input.type.prim === 'string'
            && arg?.kind === 'lit' && typeof arg.value === 'string');
        const args = ir.args || [];
        if (args.length === 1 && args[0]?.op === 'record'
            && !require('./types.ts').acceptsPositional(standard.sig, 1)) {
          return (args[0].fields || []).every((field: any) =>
            operand(field.value, inputs.find((input: any) => input.name === field.name)));
        }
        return args.every((arg: any, i: number) => operand(arg, inputs[i]))
          && Object.entries(ir.kwargs || {}).every(([name, arg]) =>
            operand(arg, inputs.find((input: any) => input.name === name)));
      }
      // All args / kwargs / fields must themselves be evaluable.
      // record IR uses `fields: [{name, value}, ...]` instead of args,
      // so we walk that shape too — a record(a=x, b=y) is evaluable
      // only if every field value is.
      // An array literal ARGUMENT (`rowstack([v, v])`) is a value operand;
      // only a binding whose whole RHS is an array literal takes the array
      // / tuple derivation path.
      if (ir.args) {
        for (const a of ir.args) if (!isEvaluable(a, bindings) && !_isEvaluableArrayArg(a, bindings)) return false;
      }
      if (ir.kwargs) {
        for (const k in ir.kwargs) {
          if (!isEvaluable(ir.kwargs[k], bindings) && !_isEvaluableArrayArg(ir.kwargs[k], bindings)) return false;
        }
      }
      if (Array.isArray(ir.fields)) {
        for (const f of ir.fields) {
          if (!isEvaluable(f && f.value, bindings)
              && !(ir.op === 'table' && _isEvaluableArrayArg(f && f.value, bindings))) return false;
        }
      }
      return true;
    default:
      return false;
  }
}

// =====================================================================
// Composite-`rand` successor rewrite (engine-concepts §11)
// =====================================================================

// Shared gate for the two halves of a composite `rand` tuple_get. Given a
// binding RHS `tuple_get(<self-ref to a rand binding>, idx)` at the
// expected index, validate it, pick up the rand's state arg, decompose the
// measure (`iid(M, size)` → (M, size); bare M → (M, 1)), and classify the
// inner as a leaf distribution vs a composite measure. Returns
// `{ stateIR, fromIR, countIR, isComposite }` or null (not a composite-rand
// tuple_get at `idx`: not a tuple_get, wrong index, rand binding missing,
// or inner not a self-ref). `isComposite` is false when the inner resolves
// to a known leaf distribution — then the draw stays on the batched-leaf /
// pre-eval path and the state half stays threaded via sampleLeafN.
//
// Used by BOTH the index-0 draw classifier (derivations.classifyRandSample)
// and the index-1 successor rewrite (rewriteCompositeRandSucc below), so the
// decompose + leaf gate can never drift between the draw and successor
// halves (drift would be a silent correctness bug — a leaf successor wrongly
// key-split, or a composite draw wrongly walked).
function classifyRandTuple(rhsIR: any, bindings: any, idx: number): any {
  if (!rhsIR || rhsIR.op !== 'tuple_get'
      || !Array.isArray(rhsIR.args) || rhsIR.args.length !== 2) return null;
  const src: any = rhsIR.args[0];
  const idxNode: any = rhsIR.args[1];
  if (!src || src.kind !== 'ref' || src.ns !== 'self') return null;
  if (!idxNode || idxNode.kind !== 'lit' || idxNode.value !== idx) return null;

  const randB = bindings.get(src.name);
  const randIR = randB && randB.ir;
  if (!randIR || randIR.op !== 'rand' || !Array.isArray(randIR.args)
      || randIR.args.length !== 2) return null;
  const stateIR = randIR.args[1];

  // Decompose the measure arg (iid inline or a lift-hoisted anon ref).
  // The resolved IR is inspected for the iid shape ONLY — the no-iid
  // fallback hands back the ORIGINAL node, so a by-name ref to a non-iid
  // composite measure (`v, s2 = rand(model_dist, state)` over an
  // applied-kernel / lawof binding) keeps its ref and classifies as a
  // count-1 randsample instead of failing the must-be-a-ref check below
  // and falling onto the per-draw evaluator (which cannot resolve a
  // measure ref — "no resolveMeasureRef was supplied").
  const measureArg: any = randIR.args[0];
  let measureIR: any = measureArg;
  if (measureIR && measureIR.kind === 'ref' && measureIR.ns === 'self') {
    const mb = bindings.get(measureIR.name);
    if (mb && mb.ir) measureIR = mb.ir;
  }
  let fromIR: any, countIR: any;
  if (measureIR && measureIR.kind === 'call' && measureIR.op === 'iid'
      && Array.isArray(measureIR.args) && measureIR.args.length === 2) {
    fromIR = measureIR.args[0];
    countIR = measureIR.args[1];
  } else {
    fromIR = measureArg;
    countIR = { kind: 'lit', value: 1, numType: 'integer' };
  }
  // The inner measure must be a named binding (lift hoists inline inner
  // measures to anons). Inline non-ref inner isn't expected post-lift.
  if (!fromIR || fromIR.kind !== 'ref' || fromIR.ns !== 'self') return null;

  // Leaf gate: resolve the inner-measure ref to its IR, following ref
  // chains to a fixed point. alias-resolution (run immediately before this
  // pass) normally collapses measure-alias chains to a direct call, but we
  // loop (cycle-guarded) so the gate is sound even if one survives — a leaf
  // must NEVER be misclassified composite and wrongly key-split. A
  // known-distribution inner is a LEAF; anything else is composite.
  let innerIR: any = fromIR;
  const seen = new Set<string>();
  while (innerIR && innerIR.kind === 'ref' && innerIR.ns === 'self'
         && !seen.has(innerIR.name)) {
    seen.add(innerIR.name);
    const ib = bindings.get(innerIR.name);
    if (!ib || !ib.ir) break;
    innerIR = ib.ir;
  }
  // The per-draw walker threads the original IID successor through a sort.
  // Leave the continuity and size checks to the same walker as inline rand.
  const resolve = (x: any) => x?.kind === 'ref' ? bindings.get(x.name)?.ir : x;
  const raw = innerIR?.op === 'normalize' && resolve(innerIR.args[0]);
  const ordered = raw?.op === 'truncate' && resolve(raw.args[1])?.op === 'ordered'
    && resolve(raw.args[0])?.op === 'iid';
  const isComposite = !(innerIR && innerIR.kind === 'call'
                        && (SAMPLEABLE_DISTRIBUTIONS.has(innerIR.op) || innerIR.op === 'tilt' || ordered));

  return { stateIR, fromIR, countIR, isComposite };
}

// Post-lift binding-IR rewrite: the STATE half of a COMPOSITE `rand`
// (`tuple_get(<rand>, 1)`) becomes a pure value-domain successor op
// `rand_succ(stateIR)`. This MUST mutate the binding IR (not a derivation):
// the consumers of a composite successor — FixedValues._compute and
// orchestrator.resolveIRToValue — both read `binding.ir`, and the raw
// `tuple_get(rand, 1)` over a composite would route through the per-draw
// walker and throw (a throw FixedValues._compute swallows into a SILENT
// unresolved). Rewriting `binding.ir` once here makes every consumer agree
// and converts 'state half of a tuple' into 'pure successor value' exactly
// once. Leaf state-halves are left untouched so they keep threading the
// counter-advanced successor via sampleLeafN (bit-for-bit builtin_sample ≡
// rand + iid preserved). Runs after the IR-caching post-pass loop populates
// every `b.ir` and after alias-resolution, so inner-measure refs resolve.
function rewriteCompositeRandSucc(out: any): void {
  for (const [name, b] of out) {
    if (!b || !b.ir) continue;
    const t = classifyRandTuple(b.ir, out, 1);   // 1 = the STATE half
    if (!t || !t.isComposite) continue;           // leaf state-half stays threaded
    out.set(name, { ...b, ir: {
      kind: 'call', op: 'rand_succ', args: [t.stateIR], loc: b.ir.loc,
    } });
  }
}

module.exports = {
  argSignature,
  opUsesValueKwargs,
  inferSyntheticType,
  PLACEHOLDER_SUB_PREFIX,
  canonicalizeImplicitBoundaries,
  bfsImplicitElementofLeavesAst,
  liftInlineSubexpressions,
  isEvaluable,
  classifyRandTuple,
};
