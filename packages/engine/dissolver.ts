'use strict';

// =====================================================================
// dissolver.ts — term-rewriter for broadcast / aggregate dissolution
// =====================================================================
//
// Architectural background: engine-concepts §20 (cross-engine) and the
// "Broadcast / aggregate dissolution" section in
// packages/engine/ARCHITECTURE.md (JS-engine specifics).
//
// The dissolver rewrites higher-order constructs (broadcast, broadcasted,
// aggregate) in a binding's lifted IR into direct batched-op calls when
// the body is structurally a single op application of an inherently-
// batched primitive. The rewrite is a term-rewriting equivalence on
// FlatPIR; correctness follows from spec §04's
// `broadcasted(op)(args) ≡ broadcast(functionof(op(_,…)), args)` rule
// plus the observation that for op ∈ ARITH_OPS (and other batched
// primitives) `broadcasted(op) ≡ op` — the wrapper collapses.
//
// Phase 2 (this module's initial scope): single-op broadcast dissolution.
// Recognises
//     broadcast(functionof(op(refs…)), args…)         (positional)
//     broadcast(functionof(op(refs…)), name=arg, …)   (kwarg form)
// where `op` is in DISSOLVE_SAFE_OPS, the body args are exactly the
// functionof params in declared order (no closed-over scope, no
// argument swizzling), and the call's arity matches the params.
// Rewrites to a direct `op(args…)` call.
//
// Phases 3-6 will extend the pattern set:
//   3 — multi-op body dissolution (expression trees of safe ops)
//   4 — user-fn inlining (broadcast head referring to a user-defined
//       functionof binding gets inlined, then Phase 3 applies)
//   5 — aggregate dissolution (reduction axes become explicit
//       `reduce_along` ops)
//   6 — atom-axis unification (the atom dispatch path becomes a
//       degenerate case of the dissolver's broadcast-axis handling)
//
// The dissolver is conservative: when a broadcast doesn't match a
// dissolvable pattern, it is left as-is. The existing `_broadcastApply`
// runtime path handles the residual cases unchanged.

const collectionDomain = require('./collection-domain-heads.ts');
const { MEASURE_PRODUCING, DISTRIBUTIONS } = require('./builtins.ts');
const { DISTRIBUTION_PARAM_RANKS } = require('./distribution-param-ranks.ts');
const { foldLogProbability } = require('./weight-algebra.ts');

// ---------------------------------------------------------------------
// Dissolve-safe op set
// ---------------------------------------------------------------------
//
// These ops are genuinely *elementwise at any rank* through value-ops —
// `valueOps.<op>(A, B)` operates pointwise on flat row-major storage
// regardless of how many outer / inner axes the inputs carry. So when
// the broadcast args reach the dispatcher as flat tagged Values (the
// canonical post-C7 storage convention — engine-concepts §2.1, the
// outerRank tag), dissolving `broadcast(functionof(<op>(_,_)), A, B)`
// to a direct `<op>(A, B)` preserves spec semantics: the elementwise
// loop over flat storage is identical to the per-cell broadcast loop.
//
// Phase 2 keeps the set narrow on purpose. The risky ops (`mul`,
// `div`, `pow`, unary scalars like `exp` / `log`) are *not* universally
// elementwise:
//   - `mul` on rank-1 vectors does inner / outer product (per the
//     Klein-4 transpose tag), not elementwise multiply.
//   - `div` / `pow` have no value-ops elementwise impl; the JS scalar
//     fn returns NaN on Values.
//   - `exp` / `log` / `sqrt` / `sin` / … route through `broadcast1` in
//     ARITH_OPS_N, which assumes rank-0 or rank-1 scalar inputs —
//     higher-rank inputs (vector-per-cell broadcasts) silently break.
//
// Phase 3 will widen the set by:
//   1. Threading typeinfer's `inferredType` to the dissolver so the
//      arg ranks are known at lift time, OR
//   2. Adding per-op "elementwise-at-rank-k" metadata and routing the
//      dissolver to consult it, OR
//   3. Providing valueOps elementwise impls for the remaining scalar
//      ops (an `elementwise(fn, …)` helper over flat data) so the
//      dispatch is uniform.
//
// Until then, dissolving `add` / `sub` / `neg` / `pos` already
// captures the common dotted-binary cases that arise from
// `Y = A .+ B`, `Y = A .- B`, `Y = -A`, etc. — the perf-relevant
// surface for vector-of-scalar data arrays.
//
// Two tiers (Phase 3 type-aware widening):
//   - DISSOLVE_AT_ANY_RANK_OPS: safe regardless of the broadcast
//     args' shapes — value-ops handles them elementwise at any
//     rank.
//   - DISSOLVE_SCALAR_ONLY_OPS: safe only when ALL outer broadcast
//     args have `inferredType.kind === 'scalar'`. Includes
//     multiplicative arith (which has matrix semantics on rank-1)
//     and unary scalar maths (which route through `broadcast1`
//     and only handle rank-0 / rank-1 inputs correctly).
const DISSOLVE_AT_ANY_RANK_OPS: Set<string> = new Set([
  // Elementwise arith over flat row-major data (value-ops handles
  // any rank uniformly).
  'add', 'sub', 'neg', 'pos',
  // Declared fixed-rank ops from `ops-declarations.ts`. The
  // `ops.dispatch` dispatcher auto-detects atom-batching via the
  // leading-axis convention (rank == argRanks[k] + 1) and either
  // calls the op's `batched` fast-path or runs the per-atom
  // slicing fallback. Either way, `broadcast(<op>, args…) ≡
  // <op>(args…)` is sound — atom-axis unification (engine-concepts
  // §20.1; Phase 6 of the dissolution migration) means the atom
  // axis is just another outer axis the dispatcher handles
  // uniformly with the user-broadcast axis. Same-type guard on
  // the outer broadcast args still applies.
  'cross', 'self_outer', 'trace', 'det', 'logabsdet', 'diagmat',
  'inv', 'lower_cholesky', 'row_gram', 'col_gram',
  // Closed-form spec §07 ops that operate on whole-value args (each
  // produces a Value of derivable rank from the inputs; broadcast over
  // these IS just the op call directly when there are no collection
  // dims to iterate). Reshape / signal / extraction ops are all in
  // ARITH_OPS today; promoting them to DISSOLVE_AT_ANY_RANK_OPS lets
  // `broadcast(<op>, value-arg)` (no-collection broadcast) and broadcast
  // bodies that include these dissolve cleanly.
  'tile', 'splitblocks', 'joinblocks', 'bandedmat', 'blockdiagmat',
  'diag', 'conv', 'crosscorr',
  // quadform(A, x) = xᵀ A x — composition of mul + elementwise + sum
  // already in ARITH_OPS; dissolving through it just inlines the call.
  'quadform',
  // Sequential / prefix-sum scans (operate on whole vectors).
  'cumsum', 'cumprod', 'cummax', 'cummin',
  // Klein-4 tag flips (transpose / adjoint) — free at any rank;
  // matrices swap their LAST TWO axes (NumPy / JAX convention);
  // vectors swap row/column orientation. value-ops handles every
  // case via the tag, no per-rank dispatch needed. Adjoint also
  // toggles the conjugate bit for complex; both are tag-only ops.
  'transpose', 'adjoint',
  // Restructuring ops that are spec-level identity at the value
  // level. `relabel` renames fields/columns; for measure-/function-
  // typed inputs it's a structural rewrite, but at the broadcast-
  // body value level (where the dissolver fires) it's a no-op
  // wrapper that passes data through. `addaxes` inserts singleton
  // axes that the elementwise broadcast machinery already expands
  // via stride-0 reads. `identity` is the literal identity fn from
  // spec §07; promoting it from SCALAR_ONLY to ANY_RANK matches
  // its semantic (identity is identity at every rank).
  'relabel', 'addaxes', 'identity',
]);

const DISSOLVE_SCALAR_ONLY_OPS: Set<string> = new Set([
  // Multiplicative arith (matrix semantics on rank-1 vectors).
  'mul', 'div', 'divide', 'mod', 'pow',
  // Unary scalar maths — broadcast1-routed, scalar-only.
  'abs', 'abs2', 'exp', 'log', 'log2', 'log10', 'log1p', 'expm1', 'sqrt',
  'sin', 'cos', 'tan', 'asin', 'acos', 'atan', 'atan2',
  'sinh', 'cosh', 'tanh', 'asinh', 'acosh', 'atanh',
  'floor', 'ceil', 'round',
  // Special functions / link functions.
  'gamma', 'loggamma',
  'logit', 'invlogit', 'probit', 'invprobit',
  // Pairwise scalar reductions.
  'min', 'max',
  // Comparisons + predicates + logic — produce scalar booleans.
  'lt', 'le', 'gt', 'ge', 'equal', 'unequal',
  'isfinite', 'isinf', 'isnan', 'iszero',
  'land', 'lor', 'lxor', 'lnot', 'ifelse',
  // Scalar restrictors + complex constructors.
  'boolean', 'integer', 'real', 'imag', 'conj', 'complex', 'cis',
  // (`identity` is in DISSOLVE_AT_ANY_RANK_OPS above — moved out so
  // `broadcast(identity, A)` dissolves for matrix A too, not just
  // scalars.)
]);

// Composite check: op is safe to dissolve at all? (Either tier.)
function _isSafeOp(name: string): boolean {
  return DISSOLVE_AT_ANY_RANK_OPS.has(name)
    || DISSOLVE_SCALAR_ONLY_OPS.has(name);
}

// Legacy alias retained for the structural unit tests that probe
// the safe-op set directly. Sums both tiers — equivalent to
// `_isSafeOp` for callers that just want "is this op dissolvable
// in principle".
const DISSOLVE_SAFE_OPS: Set<string> = new Set([
  ...DISSOLVE_AT_ANY_RANK_OPS,
  ...DISSOLVE_SCALAR_ONLY_OPS,
]);

// ---------------------------------------------------------------------
// Dissolution rewrites
// ---------------------------------------------------------------------

// Structural equality on FlatPIR type annotations. Used by the
// soundness check below: dissolving a broadcast to a direct call is
// only safe when all positional arg shapes match exactly (so
// elementwise valueOps semantics line up with the broadcast loop).
function _typesEqual(a: any, b: any): boolean {
  if (a === b) return true;
  if (!a || !b) return false;
  if (a.kind !== b.kind) return false;
  switch (a.kind) {
    case 'scalar':
      return a.prim === b.prim;
    case 'array':
      if (a.rank !== b.rank) return false;
      if (!Array.isArray(a.shape) || !Array.isArray(b.shape)) return false;
      if (a.shape.length !== b.shape.length) return false;
      for (let i = 0; i < a.shape.length; i++) {
        if (a.shape[i] !== b.shape[i]) return false;
      }
      return _typesEqual(a.elem, b.elem);
    case 'record':
      if (!a.fields || !b.fields) return false;
      if (Object.keys(a.fields).length !== Object.keys(b.fields).length) return false;
      for (const k in a.fields) {
        if (!(k in b.fields)) return false;
        if (!_typesEqual(a.fields[k], b.fields[k])) return false;
      }
      return true;
    default:
      // Conservative: anything else (measure / kernel / tvar / failed /
      // deferred / any) — refuse equivalence so the dissolver leaves
      // the broadcast in place.
      return false;
  }
}

// Look up the inferredType + phase of a positional broadcast arg.
// Returns null if the arg is not a binding ref or if no usable type
// can be derived — the conservative response is "don't dissolve."
//
// Synthetic anon bindings created by `liftInlineSubexpressions` lack
// an `inferredType` (typeinfer runs in analyzer pass 7, before lift
// adds them). For anons whose IR has been dissolved to a direct
// safe-op call, we can derive the type lazily from the call's args.
// This is what `_resolveBindingType` does.
function _argTypeAndPhase(arg: any, bindings: any): { type: any; phase: any } | null {
  return _resolveExprType(arg, bindings, 0);
}

// DISSOLVE_AT_ANY_RANK_OPS members whose result has the type of their
// operands. The rest (transpose, diag, trace, det, tile, conv, row_gram,
// relabel, ...) change the shape or the type, so the shape fold must not
// read their operand's type as the result's.
const _TYPE_PRESERVING_ANY_RANK_OPS: Set<string> = new Set([
  'add', 'sub', 'neg', 'pos', 'identity',
  'inv', 'lower_cholesky', 'cumsum', 'cumprod', 'cummax', 'cummin',
]);
// Two array operands of these ops form a matrix or inner product, not an
// elementwise result.
const _PRODUCT_OPS: Set<string> = new Set(['mul', 'div', 'divide', 'mod', 'pow']);

// transpose / adjoint swap the last two axes of a matrix and keep a
// vector's length.
function _transposedType(t: any): any | null {
  if (!t || t.kind !== 'array' || !Array.isArray(t.shape)) return null;
  if (t.elem && t.elem.kind === 'array') return null;
  if (t.shape.length < 2) return t;
  const shape = t.shape.slice();
  const n = shape.length;
  [shape[n - 2], shape[n - 1]] = [shape[n - 1], shape[n - 2]];
  return Object.assign({}, t, { shape });
}

// Recursively resolve an IR expression's effective (type, phase).
//
// Handles three IR shapes:
//   - `ref`: looks up the binding's `inferredType` if present;
//     otherwise descends into the binding's IR (lazy resolution for
//     synthetic anon bindings created by lift after typeinfer).
//   - `call` to a DISSOLVE-safe op: an elementwise op takes the args'
//     common type, same-phase; transpose / adjoint swap the last two
//     axes; any other shape-changing op resolves to null.
//   - `lit` / `const`: scalar real, fixed-phase. Permitted as a
//     constituent of a parent expression but doesn't anchor a
//     type on its own.
//
// Recursion is bounded to keep pathological cases cheap.
function _resolveExprType(
  expr: any,
  bindings: any,
  depth: number,
): { type: any; phase: any } | null {
  if (depth > 8) return null;
  if (!expr) return null;
  if (expr.kind === 'ref') {
    if (expr.ns !== 'self') return null;
    if (!bindings || !bindings.get) return null;
    const b = bindings.get(expr.name);
    if (!b) return null;
    const t = b.inferredType;
    if (t && t.kind !== 'deferred' && t.kind !== 'failed') {
      return { type: t, phase: b.phase };
    }
    if (b.ir) return _resolveExprType(b.ir, bindings, depth + 1);
    return null;
  }
  if (expr.kind === 'lit' || expr.kind === 'const') {
    // Scalar real, fixed-phase. Returned as a constituent type;
    // callers must combine with the other args' types — a pure
    // literal can't anchor an outer-arg uniformity check.
    return { type: { kind: 'scalar', prim: 'real' }, phase: 'fixed' };
  }
  if (expr.kind === 'call' && expr.op) {
    if (!_isSafeOp(expr.op)) return null;
    if (expr.op === 'transpose' || expr.op === 'adjoint') {
      if (!expr.args || expr.args.length !== 1) return null;
      const sub = _resolveExprType(expr.args[0], bindings, depth + 1);
      const type = sub && _transposedType(sub.type);
      return type ? { type, phase: sub!.phase } : null;
    }
    if (DISSOLVE_AT_ANY_RANK_OPS.has(expr.op)
        && !_TYPE_PRESERVING_ANY_RANK_OPS.has(expr.op)) return null;
    const argTPs: { type: any; phase: any }[] = [];
    const callArgs: any[] = expr.args || [];
    if (callArgs.length === 0) return null;
    let nonLiteralCount = 0;
    for (const a of callArgs) {
      const sub = _resolveExprType(a, bindings, depth + 1);
      if (!sub) return null;
      argTPs.push(sub);
      if (a && a.kind !== 'lit' && a.kind !== 'const') nonLiteralCount++;
    }
    // Need at least one non-literal arg to anchor the result type.
    if (nonLiteralCount === 0) return argTPs[0];  // all scalars
    if (_PRODUCT_OPS.has(expr.op) && nonLiteralCount > 1
        && argTPs.some((tp) => tp.type.kind !== 'scalar')) return null;
    // Skip literal contributors when checking uniformity (a literal
    // is scalar/fixed and broadcasts harmlessly via valueOps).
    let anchor: { type: any; phase: any } | null = null;
    for (let i = 0; i < argTPs.length; i++) {
      const a = callArgs[i];
      if (a && (a.kind === 'lit' || a.kind === 'const')) continue;
      if (anchor === null) anchor = argTPs[i];
      else {
        if (anchor.phase !== argTPs[i].phase) return null;
        if (!_typesEqual(anchor.type, argTPs[i].type)) return null;
      }
    }
    return anchor;
  }
  return null;
}

// Walk an IR expression bottom-up, dissolving any embedded broadcast
// forms that match a dissolvable pattern. Returns the (possibly new)
// IR; mutates nothing on the input.
//
// `bindings` is the post-lift map; the dissolver consults each
// candidate broadcast arg's inferredType + phase via the bindings
// lookup. Passing `null` disables the type-aware soundness check —
// useful for unit tests of the structural pattern matcher in
// isolation; production callers always pass the map.
function dissolveExpr(ir: any, bindings: any): any {
  if (!ir || typeof ir !== 'object') return ir;
  if (ir.kind !== 'call') return ir;
  // Walk children first so nested broadcasts see their dissolved
  // children. Only rebuild if any child changed (preserve object
  // identity in the common no-op case).
  let changed = false;
  let newArgs: any[] | null = null;
  if (Array.isArray(ir.args)) {
    newArgs = new Array(ir.args.length);
    for (let i = 0; i < ir.args.length; i++) {
      const w = dissolveExpr(ir.args[i], bindings);
      newArgs[i] = w;
      if (w !== ir.args[i]) changed = true;
    }
  }
  let newKwargs: Record<string, any> | null = null;
  if (ir.kwargs && typeof ir.kwargs === 'object') {
    newKwargs = {};
    for (const k in ir.kwargs) {
      const w = dissolveExpr(ir.kwargs[k], bindings);
      newKwargs[k] = w;
      if (w !== ir.kwargs[k]) changed = true;
    }
  }
  let newBody = ir.body;
  if (ir.body) {
    newBody = dissolveExpr(ir.body, bindings);
    if (newBody !== ir.body) changed = true;
  }
  let newFields: any[] | null = null;
  if (Array.isArray(ir.fields)) {
    newFields = new Array(ir.fields.length);
    for (let i = 0; i < ir.fields.length; i++) {
      const f = ir.fields[i];
      const wv = dissolveExpr(f && f.value, bindings);
      newFields[i] = (wv === f.value) ? f : { ...f, value: wv };
      if (wv !== f.value) changed = true;
    }
  }
  let walked = ir;
  if (changed) {
    walked = { ...ir };
    if (newArgs) walked.args = newArgs;
    if (newKwargs) walked.kwargs = newKwargs;
    if (newBody !== ir.body) walked.body = newBody;
    if (newFields) walked.fields = newFields;
  }
  // Shape-driven constant folding: rewrite shape→value calls
  // (`indicesof`, `indicesof0`, `sizeof`, `lengthof`) whose argument
  // has a statically-known shape into a literal vector / integer
  // (engine-concepts §20.10). The fold runs AFTER children are
  // walked so nested shape calls fold inside-out.
  if (walked.kind === 'call' && walked.op) {
    const folded = _foldShapeCall(walked, bindings);
    if (folded) return folded;
  }
  // Pattern-match `broadcast(...)` and `aggregate(...)` at THIS
  // level after the children are dissolved.
  if (walked.op === 'broadcast') {
    // Try the kernel-broadcast inlining rewrite (fusion (b) MVP)
    // FIRST: when the head is a ref to a `kernelof(<builtin_dist>
    // (...), kw…)` binding, rewrite as `broadcast(<builtin_dist>,
    // mapped_params)` so matKernelBroadcast (which only knows
    // builtin dists) takes the existing path.
    const kfused = _tryDissolveKernelBroadcast(walked, bindings);
    if (kfused) return kfused;
    // Try the broadcast-with-reduction-body rewrite (fusion (a)
    // Step 2): matches when the head's body is a top-level reducer
    // call (sum/mean/prod) and emits an aggregate IR node.
    const fused = _tryDissolveBroadcastReduction(walked, bindings);
    if (fused) return fused;
    const dissolved = _tryDissolveSingleOp(walked, bindings);
    if (dissolved) return dissolved;
  }
  if (walked.op === 'aggregate') {
    const dissolved = _tryDissolveAggregate(walked, bindings);
    if (dissolved) return dissolved;
  }
  return foldLogProbability(walked);
}

// =====================================================================
// Shape-driven constant folding (engine-concepts §20.10)
// =====================================================================
//
// Folds spec §07 shape→value functions whose argument's shape is
// statically known into literal IR:
//
//   indicesof(X)  → vector(lit_1, …, lit_n)      (1-based axis indices)
//   indicesof0(X) → vector(lit_0, …, lit_{n-1})  (0-based axis indices)
//   sizeof(X)     → vector(lit_d_0, …, lit_d_k)  (per-axis sizes)
//   lengthof(X)   → lit_n                        (first-axis size)
//
// Where `n` is X's first-axis size and `d_i` are X's shape dims, all
// resolved via `_resolveExprType` (the same shape/phase resolver the
// broadcast / aggregate dissolvers use).
//
// **Why this matters architecturally.** Shape-determined values are
// invariant once the shape is known — they don't need to be recomputed
// at every materialise. Folding them at lift time gives downstream
// rewriters (fusion (a) — broadcast-through-reductions, the
// upcoming `aggregate(R, [axes], substituted_body)` rewrite) a
// uniform "every dim-derived value is a literal" precondition, so the
// fusion can substitute placeholder refs into axis-indexed get-
// expressions without special-casing axis-as-value semantics. (The
// alternative — introducing a new IR form `axis_value(.j)` — would
// have required spec uptake; folding to literals stays purely
// internal and composes with the existing IR vocabulary.)
//
// **Backend lowering note.** For a high-perf backend (StableHLO,
// TF.js), the literal-vector form is recognisable as an `iota`
// (StableHLO `stablehlo.iota`, TF.js `tf.range`) — a future lowering
// pass can re-collapse `vector(lit_0, …, lit_{n-1})` back to a range
// primitive if the backend benefits from it. The JS engine consumes
// the expanded literal directly via the existing `vector(...)` IR
// path. The fold therefore IS NOT WASTEFUL: shapes are reused across
// many atom evaluations of the same model, so the literal materialises
// once per binding rather than once per atom (per the user's
// observation that batched outer loops repeatedly walk inner arrays
// of identical shape).
//
// **Length cap.** Refuse the fold when the expanded literal would
// exceed `_SHAPE_FOLD_MAX_LEN` elements; the runtime path stays for
// pathologically large axis-index vectors. The cap is conservative —
// 4096 covers every realistic interactive-model size without
// bloating the IR or the bundle.

const _SHAPE_FOLD_MAX_LEN = 4096;

// The concrete outer dims of an array type. An array of arrays reports its
// outer extents only, `array(1, [m], array(1, [n], real))` → `[m]`: §03 does
// not read a vector of vectors as a matrix. Returns null if any dim is
// non-numeric (`%dynamic`, type var, …).
function _outerDims(t: any): number[] | null {
  if (!t.shape.every((d: any) => typeof d === 'number' && d >= 0)) return null;
  return t.shape.slice();
}

function _foldShapeCall(ir: any, bindings: any): any | null {
  if (!ir || ir.kind !== 'call' || !ir.op) return null;
  const args = ir.args || [];
  if (args.length !== 1) return null;

  // Single-arg shape→value builtins: indicesof / indicesof0 / sizeof /
  // lengthof. Each consults `_resolveExprType` for the arg's static
  // shape. The arg must NOT be a placeholder ref (`%local`) — a
  // functionof-body fold would happen post-substitution, not here.
  switch (ir.op) {
    case 'indicesof':
    case 'indicesof0':
    case 'lengthof':
    case 'sizeof':
      break;
    default:
      return null;
  }

  const tp = _resolveExprType(args[0], bindings, 0);
  if (!tp || !tp.type) return null;
  const t = tp.type;

  // §07: a table has one axis, its rows. `sizeof`'s domain excludes tables.
  if (t.kind === 'table') {
    if (ir.op === 'sizeof') return null;
    return _foldAxisLength(ir, t.nrows);
  }

  // Need an array-typed arg with a static first-axis dim.
  if (t.kind !== 'array' || !Array.isArray(t.shape) || t.shape.length === 0) {
    return null;
  }

  if (ir.op === 'lengthof') return _foldAxisLength(ir, t.shape[0]);

  if (ir.op === 'sizeof') {
    const dims = _outerDims(t);
    if (!dims) return null;
    const elements: any[] = new Array(dims.length);
    for (let i = 0; i < dims.length; i++) {
      elements[i] = { kind: 'lit', value: dims[i], numType: 'integer' };
    }
    const out: any = { kind: 'call', op: 'vector', args: elements };
    if (ir.loc) out.loc = ir.loc;
    return out;
  }

  // indicesof / indicesof0: rank-1 single-axis only. The runtime
  // returns a TUPLE-of-vectors for multi-axis arrays (sampler.ts:
  // _indicesOfImpl); folding that to literal IR would need a tuple
  // construction, which we defer. The simple rank-1 case covers
  // every fusion-(a) use, where the reduction axis is over a flat
  // vector.
  if (t.shape.length !== 1) return null;
  if (t.elem && t.elem.kind === 'array') return null;
  return _foldAxisLength(ir, t.shape[0]);
}

// Fold `lengthof` / `indicesof` / `indicesof0` over one axis of length `n`.
function _foldAxisLength(ir: any, n: any): any | null {
  if (typeof n !== 'number' || !Number.isInteger(n) || n < 0) return null;
  if (ir.op === 'lengthof') {
    const out: any = { kind: 'lit', value: n, numType: 'integer' };
    if (ir.loc) out.loc = ir.loc;
    return out;
  }
  if (n > _SHAPE_FOLD_MAX_LEN) return null;
  const base = ir.op === 'indicesof' ? 1 : 0;
  const elements: any[] = new Array(n);
  for (let i = 0; i < n; i++) {
    elements[i] = { kind: 'lit', value: i + base, numType: 'integer' };
  }
  const out: any = { kind: 'call', op: 'vector', args: elements };
  if (ir.loc) out.loc = ir.loc;
  return out;
}

// =====================================================================
// Phase 5 — aggregate dissolution
// =====================================================================
//
// `aggregate(f_reduction, output_axes, body_expr)` admits a small
// set of structural rewrites into direct tensor-op calls. The
// runtime AGGREGATE_PATTERNS specialisers in `sampler-aggregate.ts`
// pattern-match these at evaluation time; Phase 5 lifts a subset of
// those matchers up to IR-time so the dissolved FlatPIR carries the
// direct op calls (and other backends — StableHLO / TF.js — can
// consume them without re-recognising the aggregate shape).
//
// Coverage:
//   - Matmul-family (4 transpose variants):
//       aggregate(sum, [.i, .k], A[.i, .j] * B[.j, .k])  ≡  A · B
//     dissolves to `mul(<maybe transpose>(A), <maybe transpose>(B))`.
//   - Matvec-family (2 transpose variants):
//       aggregate(sum, [.i], A[.i, .j] * v[.j])          ≡  A · v
//     dissolves similarly.
//   - Outer product (sum only):
//       aggregate(sum, [.i, .j], u[.i] * v[.j])          ≡  u · vᵀ
//     dissolves to `mul(u, transpose(v))`; mean falls back (no
//     contraction axis to divide by).
//
// All three rewrites preserve spec semantics: `mul` dispatches per
// the Klein-4 transpose-tag rules in value-ops; a Klein-4 transpose
// is a free tag flip (no allocation) so emitting `transpose(...)`
// ahead of `mul` is cheap.
//
// Soundness gate: every source operand of the body's `mul` must be
// resolvable to a concrete inferredType via the lazy resolver. The
// runtime AGGREGATE_PATTERNS path remains as the cold fallback for
// everything else: batched-matmul, pure-axis-reduction, dot-product,
// and non-matched shapes. Dot-product (`aggregate(sum, [], u[.j] *
// v[.j])`) is DELIBERATELY runtime-only: the dissolved form
// `mul(transpose(u), v)` returns a rank-0 Value where the aggregate
// scalar contract is a plain JS number — the runtime dot specialiser
// owns the fused loop without changing the output convention.

// P5: ONE structural classifier — `aggregate-patterns.classifyMatmulBody`
// — owns the body-level factor pairing (factor-order iteration, jName
// agreement, reduce-axis shadowing). The dissolver maps its output to
// IR rewrites below; the runtime AGGREGATE_PATTERNS table maps the
// same output to specialised evaluators.
const _aggregatePatterns = require('./aggregate-patterns.ts');

function _wrapTranspose(ir: any, doTranspose: boolean): any {
  if (!doTranspose) return ir;
  return { kind: 'call', op: 'transpose', args: [ir] };
}

// Verify a source IR resolves to a concrete inferredType — same
// gate the broadcast dissolver uses. Returns the resolved
// (type, phase) or null.
function _checkSourceType(ir: any, bindings: any): { type: any; phase: any } | null {
  return _resolveExprType(ir, bindings, 0);
}

// Inline a user-fn body into the aggregate's body position.
//
// Detects `aggregate(sum, [...], <user_fn>(args...))` where the body
// is a user-defined call (target: { ns: 'self', name }). Looks up
// the function's binding, retrieves its `functionof` body, and
// substitutes the functionof's placeholders with the call's args.
//
// Returns the rewritten body IR on success; null if:
//  - body isn't a user call,
//  - the target binding isn't a functionof,
//  - the call's arg count doesn't match the params,
//  - any placeholder occurrence in the body isn't substitutable
//    (the existing _substituteBody check fails — same gate the
//    broadcast Phase 4 inliner uses).
//
// This is the aggregate-side analogue of Phase 4's broadcast user-fn
// inlining (engine-concepts §20.9 fusion thread (c) sub-item 2).
// After inlining, the caller re-attempts the matmul/matvec
// recognisers on the inlined body.
function _inlineAggregateBody(bodyIR: any, bindings: any): any | null {
  if (!bodyIR || bodyIR.kind !== 'call') return null;
  // Must be a user-defined call (target set, no built-in op).
  if (!bodyIR.target || bodyIR.target.ns !== 'self' || bodyIR.op) return null;
  if (!bindings || !bindings.get) return null;

  const fnBinding = bindings.get(bodyIR.target.name);
  const fnIR = fnBinding && fnBinding.ir;
  if (!fnIR || fnIR.kind !== 'call' || fnIR.op !== 'functionof') return null;

  const params: string[] = Array.isArray(fnIR.params) ? fnIR.params : [];
  if (params.length === 0) return null;
  const fnBody = fnIR.body;
  if (!fnBody) return null;

  // Match call args to params. Aggregate body is a positional call
  // (the body is an EXPRESSION in scope of axis names — the user
  // doesn't write kwargs here in practice). Kwarg form bails.
  if (bodyIR.kwargs && Object.keys(bodyIR.kwargs).length > 0) return null;
  const callArgs: any[] = bodyIR.args || [];
  if (callArgs.length !== params.length) return null;

  // Substitute placeholders in the fn body with call args. Reuse the
  // existing _substituteBody machinery — it walks the IR and replaces
  // %local refs by index. For aggregate the substituted body lives
  // in axis-name scope, so it can contain `(get <src> <axis>)` etc.
  // which _substituteBody doesn't recognise. Walk the body ourselves
  // with a placeholder-aware visitor that handles ANY IR kind.
  const paramIndex: Map<string, number> = new Map();
  for (let i = 0; i < params.length; i++) paramIndex.set(params[i], i);
  return _substituteAllowingAxes(fnBody, paramIndex, callArgs);
}

// Recursively substitute `%local` refs in an IR expression with the
// corresponding positional args from `bcArgs`. Unlike _substituteBody
// (which gates on DISSOLVE_SAFE_OPS), this version is permissive
// about op names — the caller (`_tryDissolveAggregate`) will validate
// the resulting structure. Returns null if any placeholder can't be
// resolved.
function _substituteAllowingAxes(
  expr: any,
  paramIndex: Map<string, number>,
  bcArgs: any[],
): any | null {
  if (!expr) return expr;
  if (expr.kind === 'lit' || expr.kind === 'const' || expr.kind === 'axis') {
    return expr;
  }
  if (expr.kind === 'ref') {
    // A param ref is `%local` (placeholder form) OR a `self` ref naming
    // an identifier-bound boundary param (spec-shaped bodies keep those
    // in the self namespace — §11; the param list disambiguates).
    if (expr.ns === '%local' || (expr.ns === 'self' && paramIndex.has(expr.name))) {
      const idx = paramIndex.get(expr.name);
      if (idx === undefined) return null;
      return bcArgs[idx];
    }
    return expr;
  }
  if (expr.kind === 'call') {
    const inArgs: any[] = expr.args || [];
    const outArgs: any[] = new Array(inArgs.length);
    for (let i = 0; i < inArgs.length; i++) {
      const sub = _substituteAllowingAxes(inArgs[i], paramIndex, bcArgs);
      if (sub === null) return null;
      outArgs[i] = sub;
    }
    const out: any = { kind: 'call' };
    if (expr.op)     out.op = expr.op;
    if (expr.target) out.target = expr.target;
    if (outArgs.length > 0) out.args = outArgs;
    if (expr.kwargs) {
      const outKwargs: Record<string, any> = {};
      for (const k in expr.kwargs) {
        const sub = _substituteAllowingAxes(expr.kwargs[k], paramIndex, bcArgs);
        if (sub === null) return null;
        outKwargs[k] = sub;
      }
      out.kwargs = outKwargs;
    }
    // Preserve `functionof` reification fields so nested broadcasts in
    // the body (`broadcast(<functionof>, …)` — the dotted-binary
    // surface form) keep their head structure intact. Without this
    // the wrapper's `_inlineBroadcastInAggregate` sees a head with
    // no body and refuses, which is exactly what blocks the polyeval-
    // shape fusion. functionof bodies' `%local` refs name the
    // function's OWN parameters (a new lexical scope), distinct from
    // the outer broadcast's placeholders — substituting through them
    // would be wrong; we copy through unchanged.
    if (expr.op === 'functionof') {
      if (expr.body) out.body = expr.body;
      if (expr.params) out.params = expr.params;
      if (expr.paramKwargs) out.paramKwargs = expr.paramKwargs;
      if (expr.paramSources) out.paramSources = expr.paramSources;
    }
    if (expr.loc) out.loc = expr.loc;
    return out;
  }
  return expr;
}

// =====================================================================
// Nested-aggregate fusion (fusion thread (c) sub-item 1)
// =====================================================================
//
// §04 Multi-axis aggregation: inner axes are lexically scoped. A scalar
// inner sum/mean can join the outer reduction only through multiplication
// by factors independent of its axes, or unary +/-:
//   sum_i(a_i * sum_j(b_j)) = sum_ij(a_i * b_j).
// Retained inner axes, containers, nonlinear calls and addition are barriers.
// In particular, sum_i(a_i + sum_j(b_j)) cannot flatten: it repeats a_i.

// Collect all axis names that appear in an IR expression. Used to
// check no shadowing between an inner aggregate's reduction axes
// and the outer body's other axes.
function _collectAxisNames(expr: any, out: Set<string>): void {
  if (!expr) return;
  if (expr.kind === 'axis') {
    out.add(expr.name);
    return;
  }
  if (expr.kind !== 'call') return;
  if (Array.isArray(expr.args)) {
    for (const a of expr.args) _collectAxisNames(a, out);
  }
  if (expr.kwargs) {
    for (const k in expr.kwargs) _collectAxisNames(expr.kwargs[k], out);
  }
}

// Detect whether an IR is an inner-aggregate call shape:
//   aggregate(<reducer-ref-or-const>, [<axis>...], <body>)
// Returns the parsed pieces (reducer name, outputAxes set, body) or
// null when the shape doesn't match.
function _classifyInnerAggregate(ir: any): {
  reducer: string;
  outputAxes: Set<string>;
  body: any;
} | null {
  if (!ir || ir.kind !== 'call' || ir.op !== 'aggregate') return null;
  const args = ir.args || [];
  if (args.length !== 3) return null;
  const fIR = args[0], axesIR = args[1], bodyIR = args[2];
  if (!fIR || (fIR.kind !== 'ref' && fIR.kind !== 'const')) return null;
  if (!axesIR || axesIR.kind !== 'call' || axesIR.op !== 'vector') return null;
  const outputAxes = new Set<string>();
  for (const a of (axesIR.args || [])) {
    if (!a || a.kind !== 'axis') return null;
    outputAxes.add(a.name);
  }
  if (!bodyIR) return null;
  return { reducer: fIR.name, outputAxes, body: bodyIR };
}

// blockedAxes includes outer output axes and every sibling operand's axes.
// Refuse collisions even with outer *reduced* axes: their scopes differ too.
function _fuseNestedAggregates(
  outerBody: any,
  outerReducer: string,
  blockedAxes: Set<string>,
): any {
  if (!outerBody || outerBody.kind !== 'call') return outerBody;
  if (outerBody.op === 'aggregate') {
    const inner = _classifyInnerAggregate(outerBody);
    if (!inner || inner.reducer !== outerReducer || inner.outputAxes.size !== 0) {
      return outerBody;
    }
    const innerBodyAxes = new Set<string>();
    _collectAxisNames(inner.body, innerBodyAxes);
    for (const name of innerBodyAxes) {
      if (blockedAxes.has(name)) return outerBody;
    }
    return inner.body;
  }

  const args = outerBody.args || [];
  const linear = (outerBody.op === 'mul' && args.length === 2)
    || ((outerBody.op === 'neg' || outerBody.op === 'pos') && args.length === 1);
  if (!linear || Object.keys(outerBody.kwargs || {}).length !== 0) return outerBody;

  let changed = false;
  const newArgs = args.map((arg: any, index: number) => {
    const blocked = new Set(blockedAxes);
    for (let sibling = 0; sibling < args.length; sibling++) {
      if (sibling !== index) _collectAxisNames(args[sibling], blocked);
    }
    const fused = _fuseNestedAggregates(arg, outerReducer, blocked);
    if (fused !== arg) changed = true;
    return fused;
  });
  return changed ? { ...outerBody, args: newArgs } : outerBody;
}

// Wrap a dissolved IR in a closed-form reduction-correction factor.
// For `sum`-reduction this is the identity; for `mean`-reduction we
// divide by the contraction-axis size (sum / k = mean × k). Returns
// null when the correction can't be expressed in closed form for
// the given reducer.
//
// Engineering note: emits `mul(lit, body)` rather than `divide(body,
// lit)` so the result routes through the variant registry's scalar-
// broadcast variant (mul(rank-0, rank-2) → scalar broadcast) — the
// existing dissolved path. Avoids introducing a new `divide` shape
// the registry doesn't yet cover.
function _applyReducerCorrection(
  reducer: string,
  body: any,
  contractionSize: number | '%dynamic',
): any | null {
  if (reducer === 'sum') return body;
  if (reducer === 'mean') {
    if (contractionSize === '%dynamic' || typeof contractionSize !== 'number') {
      // Can't compute the scalar correction without a static dim size.
      return null;
    }
    if (contractionSize <= 0) return null;
    const inv = 1 / contractionSize;
    return {
      kind: 'call', op: 'mul',
      args: [
        { kind: 'lit', value: inv, numType: 'real' },
        body,
      ],
    };
  }
  // 'prod' / 'var' / 'std' / 'max' / 'min' don't have a closed-form
  // matmul equivalent; refuse and leave the aggregate on the cold
  // path.
  return null;
}

// Resolve the contraction-axis size from a rank-2 array's inferred
// type and the transposition state of its get-indexing.
//   - trans=false → logical shape is [size(.i), size(.j)],
//     contraction axis is .j → shape[1].
//   - trans=true  → logical shape is [size(.j), size(.i)],
//     contraction axis is .j → shape[0].
function _contractionSizeFromA(
  tA: { type: any; phase: any },
  trans: boolean,
): number | '%dynamic' {
  const shape = tA && tA.type && tA.type.shape;
  if (!Array.isArray(shape) || shape.length < 2) return '%dynamic';
  const dim = trans ? shape[0] : shape[1];
  if (typeof dim === 'number') return dim;
  return '%dynamic';
}

function _tryDissolveAggregate(aggIR: any, bindings: any): any | null {
  if (!aggIR || aggIR.kind !== 'call' || aggIR.op !== 'aggregate') return null;
  const args = aggIR.args || [];
  if (args.length !== 3) return null;
  const fIR = args[0], axesIR = args[1];
  let bodyIR = args[2];
  // Reduction must be a closed-form recognised reducer. 'sum' is the
  // canonical case (direct matmul/matvec); 'mean' = sum / k where k
  // is the contraction-axis length (resolved from operand shape).
  // Other reductions (prod / var / std / min / max) don't have a
  // closed-form matmul equivalent and stay on the cold path.
  if (!fIR || (fIR.kind !== 'ref' && fIR.kind !== 'const')) return null;
  const reducer = fIR.name;
  if (reducer !== 'sum' && reducer !== 'mean') return null;
  if (!axesIR || axesIR.kind !== 'call' || axesIR.op !== 'vector') return null;
  const outAxes = axesIR.args || [];
  for (const a of outAxes) {
    if (!a || a.kind !== 'axis') return null;
  }
  // User-fn body inlining (engine-concepts §20.9 fusion thread (c)
  // sub-item 2): if the body is a user-defined call, look up the
  // function's `functionof` binding and inline its body with
  // placeholders substituted. This lets `aggregate(sum, [.i, .k],
  // myMul(A[.i,.j], B[.j,.k]))` dissolve when `myMul = (a, b) ->
  // a * b` — after inlining, the body becomes `mul(A[.i,.j],
  // B[.j,.k])` and the existing matchers below recognise it.
  if (bodyIR && bodyIR.kind === 'call' && bodyIR.target
      && bodyIR.target.ns === 'self' && !bodyIR.op) {
    const inlined = _inlineAggregateBody(bodyIR, bindings);
    if (inlined) bodyIR = inlined;
  }

  // Fuse only scalar reductions through the linear contexts above. The
  // matmul/matvec recognisers then inspect the fused body, or the runtime
  // aggregate evaluates it through _fusedFallback().
  const outerOutputAxesSet = new Set<string>();
  for (const a of outAxes) {
    if (a && a.kind === 'axis') outerOutputAxesSet.add(a.name);
  }
  const fusedBody = _fuseNestedAggregates(bodyIR, reducer, outerOutputAxesSet);
  const didFuse = fusedBody !== bodyIR;
  if (didFuse) bodyIR = fusedBody;

  // Helper: return the post-fusion aggregate (one-level) when no
  // further dissolution catches. Lets us preserve the fusion rewrite
  // even on matcher misses, instead of dropping back to the original
  // nested form.
  function _fusedFallback(): any | null {
    if (!didFuse) return null;
    const rebuilt: any = {
      kind: 'call', op: 'aggregate',
      args: [fIR, axesIR, bodyIR],
    };
    if (aggIR.loc) rebuilt.loc = aggIR.loc;
    return rebuilt;
  }

  // Body must be a `mul(<getA>, <getB>)` call.
  if (!bodyIR || bodyIR.kind !== 'call' || bodyIR.op !== 'mul') return _fusedFallback();
  if (!bodyIR.args || bodyIR.args.length !== 2) return _fusedFallback();

  // P5: the shared classifier owns ALL body-level pairing (factor
  // order, jName agreement, reduce-axis shadowing) — the same call
  // the runtime AGGREGATE_PATTERNS entries make. The dissolver only
  // maps the classification to an IR rewrite, gated on resolvable
  // operand types + matching phase.
  const cls = _aggregatePatterns.classifyMatmulBody(bodyIR, outAxes);
  if (!cls) return _fusedFallback();

  // Matmul: A[.i, .j] * B[.j, .k] (either factor order, either axis
  // order per operand) → mul(<maybe transpose>(A), <maybe transpose>(B)).
  if (cls.kind === 'matmul') {
    const tA = _checkSourceType(cls.aIR, bindings);
    const tB = _checkSourceType(cls.bIR, bindings);
    if (!tA || !tB) return _fusedFallback();
    if (tA.phase !== tB.phase) return _fusedFallback();
    if (!tA.type || tA.type.kind !== 'array' || tA.type.rank !== 2) return _fusedFallback();
    if (!tB.type || tB.type.kind !== 'array' || tB.type.rank !== 2) return _fusedFallback();
    const A = _wrapTranspose(cls.aIR, cls.transA);
    const B = _wrapTranspose(cls.bIR, cls.transB);
    const mulCall: any = { kind: 'call', op: 'mul', args: [A, B] };
    // Apply the closed-form reducer correction. For 'sum' this is
    // identity; for 'mean' we wrap in `(1/k) * mulCall` where k is
    // the contraction-axis length (resolved from A's shape +
    // transposition state). Returns null on `mean` with dynamic
    // dim — falls back to the cold AGGREGATE_PATTERNS path.
    const k = _contractionSizeFromA(tA, cls.transA);
    const out = _applyReducerCorrection(reducer, mulCall, k);
    if (!out) return _fusedFallback();
    if (aggIR.loc) out.loc = aggIR.loc;
    return out;
  }

  // Outer product: u[.i] * v[.j] with distinct output axes — no
  // reduction axis. Only sum-reduction is meaningful here (no
  // contraction axis means 'mean' has no axis-length to divide by);
  // mean falls back to the cold path.
  if (cls.kind === 'outer') {
    if (reducer !== 'sum') return _fusedFallback();
    const tU = _checkSourceType(cls.uIR, bindings);
    const tV = _checkSourceType(cls.vIR, bindings);
    if (!tU || !tV) return _fusedFallback();
    if (tU.phase !== tV.phase) return _fusedFallback();
    if (!tU.type || tU.type.kind !== 'array' || tU.type.rank !== 1) return _fusedFallback();
    if (!tV.type || tV.type.kind !== 'array' || tV.type.rank !== 1) return _fusedFallback();
    const out: any = {
      kind: 'call', op: 'mul',
      args: [cls.uIR, { kind: 'call', op: 'transpose', args: [cls.vIR] }],
    };
    if (aggIR.loc) out.loc = aggIR.loc;
    return out;
  }

  // Matvec: A[.i, .j] * v[.j] → mul(<maybe transpose>(A), v).
  if (cls.kind === 'matvec') {
    const tA = _checkSourceType(cls.aIR, bindings);
    const tV = _checkSourceType(cls.vIR, bindings);
    if (!tA || !tV) return _fusedFallback();
    if (tA.phase !== tV.phase) return _fusedFallback();
    if (!tA.type || tA.type.kind !== 'array' || tA.type.rank !== 2) return _fusedFallback();
    if (!tV.type || tV.type.kind !== 'array' || tV.type.rank !== 1) return _fusedFallback();
    const A = _wrapTranspose(cls.aIR, cls.transA);
    const mulCall: any = { kind: 'call', op: 'mul', args: [A, cls.vIR] };
    // Mean correction via the same closed-form factor as matmul.
    const k = _contractionSizeFromA(tA, cls.transA);
    const out = _applyReducerCorrection(reducer, mulCall, k);
    if (!out) return _fusedFallback();
    if (aggIR.loc) out.loc = aggIR.loc;
    return out;
  }

  // Dot product ('dot', zero output axes): DELIBERATELY not dissolved
  // — `mul(transpose(u), v)` returns a rank-0 Value where the
  // aggregate scalar contract is a plain JS number; the runtime
  // dot-product specialiser owns the fused loop without changing the
  // output convention (see the coverage comment above).
  return _fusedFallback();
}

// Rank of a FLAT array type — one whose elements are scalars, so its `rank` is
// also the rank of the row-major buffer holding it. Null for a scalar, for a
// NESTED array (elements that are themselves arrays — §03 keeps those a
// distinct type from a matrix), and for anything else.
//
// Deliberately not a nesting-depth SUM. A sum cannot tell "one loop axis over
// rank-k cells" from "a genuine flat rank-(k+1) array": both come to k+1, and
// the second has SCALAR cells, which §04 makes a static error under a
// collection-domain head. An earlier version of the caller summed the depth and
// so admitted `diagmat` over a real `[2, 3]` and `det` over a `[2, 2, 2]` —
// caught by the domain gate and by op signatures in every route tried, but the
// condition was not the proof it claimed to be.
function _flatArrayRank(t: any): number | null {
  if (!t || t.kind !== 'array') return null;
  if (typeof t.rank !== 'number') return null;
  if (!t.elem || t.elem.kind !== 'scalar') return null;
  return t.rank;
}

// Is `broadcast(<head>, args…) ≡ <head>(args…)` for a §07 collection-domain
// head, at these argument types?
//
// It is exactly when the whole-value call applies the head PER OUTER SLICE
// rather than to the whole buffer, and `ops.dispatch` documents the one
// condition under which it does: a `fixed-rank` declaration whose arg is one
// rank above its declared logical rank is atom-batched, and the dispatcher
// runs the op per leading-axis slice (engine-concepts §18 / §20.1).
//
// So each argument must be a NESTED array with exactly ONE outer axis whose
// cell is a FLAT array of exactly the op's declared logical rank. That outer
// axis is the dispatcher's leading axis, and it is a §03 nesting axis rather
// than an axis of one flat buffer, so the per-slice application and the
// broadcast's per-cell application are the same computation.
//
// Everything else refuses:
//   - undeclared heads (`cumsum`, `sum`, `diag`, `conv`, … — they reach the
//     legacy whole-value ARITH_OPS impl, which is where `cumsum.(vv)`'s
//     single flat scan came from);
//   - `rank-polymorphic` heads (`transpose`, `adjoint`), whose declaration
//     states outright that the dispatcher does NOT auto-atom-batch them;
//   - `variadic` / `higher-order` heads;
//   - a FLAT operand at any rank — its cells are scalars, which is the case
//     the domain rule refuses outright;
//   - more than one outer axis, where the dispatcher's rank test fails and it
//     hands the op the whole buffer instead of slicing;
//   - a cell that is itself nested (`[2]` of `[2]` of `[2]` under `det`), which
//     §03 says is not a matrix.
function _collectionHeadSlicesPerCell(
  op: string, appliedArgs: any[], bindings: any,
): boolean {
  // Lazy, and pulling `ops-declarations` for its registration side effect —
  // the same reason sampler.ts requires it. A top-level require here would
  // load the whole op/value/linalg stack on every dissolver import, and
  // `ops.lookup` on an unpopulated registry would silently answer "not
  // declared" and refuse a dissolution that is in fact sound.
  const ops = require('./ops.ts');
  require('./ops-declarations.ts');
  const decl = ops.lookup(op);
  if (!decl) return false;
  if ((decl.kind || 'fixed-rank') !== 'fixed-rank') return false;
  const argRanks: any = decl.argRanks;
  if (!Array.isArray(argRanks) || argRanks.length !== appliedArgs.length) return false;
  if (!bindings) return false;
  for (let i = 0; i < appliedArgs.length; i++) {
    const tp = _argTypeAndPhase(appliedArgs[i], bindings);
    if (!tp || !tp.type) return false;
    const t = tp.type;
    // Exactly one outer axis, and it must be a §03 nesting axis.
    if (t.kind !== 'array' || t.rank !== 1) return false;
    if (_flatArrayRank(t.elem) !== argRanks[i]) return false;
  }
  return true;
}

// The indices of the params a callable body reads.
function _paramsRead(expr: any, paramIndex: Map<string, number>, out: Set<number>): void {
  if (!expr || typeof expr !== 'object') return;
  if (Array.isArray(expr)) {
    for (const e of expr) _paramsRead(e, paramIndex, out);
    return;
  }
  if (expr.kind === 'ref' && (expr.ns === '%local' || expr.ns === 'self')
      && paramIndex.has(expr.name)) {
    out.add(paramIndex.get(expr.name)!);
    return;
  }
  for (const k of Object.keys(expr)) {
    if (k !== 'loc') _paramsRead(expr[k], paramIndex, out);
  }
}

// Whether a rewrite of `broadcast(f, args…)` into f's body keeps the
// broadcast's shape. §04 "Broadcasting" maps f elementwise, so the result
// has the shape of the collection arguments whatever the body computes. The
// rewrite takes the shape of the arguments the body reads, so an argument the
// body ignores loses its axes: `(x -> 0.0).(v)` would rewrite to the scalar
// `0.0`. Every argument not proved scalar must reach the body.
function _bodyKeepsBroadcastShape(
  body: any, paramIndex: Map<string, number>, args: any[], bindings: any,
): boolean {
  const read: Set<number> = new Set();
  _paramsRead(body, paramIndex, read);
  for (let i = 0; i < args.length; i++) {
    if (read.has(i)) continue;
    const tp = bindings ? _argTypeAndPhase(args[i], bindings) : null;
    if (!tp || !tp.type || tp.type.kind !== 'scalar') return false;
  }
  return true;
}

// Recursively substitute `%local` refs in a body expression with the
// corresponding broadcast args, and verify every op-call in the body
// is in DISSOLVE_SAFE_OPS. Returns the substituted IR on success, or
// null when the body contains an unsupported construct.
//
// Constraints applied at every node:
//   - call.op must be in DISSOLVE_SAFE_OPS (no user-defined calls).
//   - call.args are recursively substituted; call.kwargs/fields not
//     supported (would imply a non-elementwise op).
//   - `%local` refs map to the broadcast arg via the params index.
//   - `self` refs are allowed ONLY when their target binding is
//     fixed-phase (held constant per cell — broadcast and direct
//     elementwise call produce the same result on a constant).
//   - Literals (`lit`, `const`) pass through unchanged.
//   - Anything else (nested functionof, broadcast, measure ops, …)
//     fails the check — return null.
function _substituteBody(
  expr: any,
  paramIndex: Map<string, number>,
  bcArgs: any[],
  bindings: any,
  argsAreAllScalar: boolean,
  // The one collection-domain head this call is permitted to carry at its
  // OUTERMOST node, when `_tryDissolveSingleOp` has proved the whole-value
  // call applies the op per outer slice. Null everywhere else, and cleared
  // on every recursion — a collection-domain head deeper in a compound body
  // has no sound whole-value reading (its argument mixes held constants with
  // cells), so it always refuses.
  allowedCollectionHead?: string | null,
): any | null {
  if (!expr) return null;
  switch (expr.kind) {
    case 'lit':
    case 'const':
      return expr;
    case 'ref':
      // Param refs come in two namespaces: `%local` (placeholder form)
      // and `self` naming an identifier-bound boundary param (spec-shaped
      // bodies, §11). Check the param index BEFORE the closure-capture
      // gate — a self ref naming a param is the bound input, not a
      // held-constant capture.
      if (expr.ns === '%local' || (expr.ns === 'self' && paramIndex.has(expr.name))) {
        const idx = paramIndex.get(expr.name);
        if (idx === undefined) return null;  // unknown placeholder
        return bcArgs[idx];
      }
      if (expr.ns === 'self') {
        // Held constant: require the target binding be fixed-phase.
        if (!bindings || !bindings.get) return null;
        const b = bindings.get(expr.name);
        if (!b || b.phase !== 'fixed') return null;
        return expr;
      }
      return null;  // unknown namespace
    case 'call':
      if (!expr.op) return null;
      // Two-tier op-safety check:
      //   - rank-agnostic ops: always allowed in the body.
      //   - scalar-only ops: only allowed when ALL outer broadcast
      //     args are scalar (so the body runs entirely on scalars
      //     once substitution lands the runtime args in place).
      //
      // Third gate, ahead of both tiers: a §07 head whose Domains cell
      // admits only collections is dissolvable only where the caller has
      // PROVED the whole-value call applies it per outer slice
      // (`_collectionHeadSlicesPerCell`). `broadcast(op, X) ≡ op(X)` needs
      // the op's runtime to read X's outer axis as an iteration axis; for a
      // head that reads its whole argument instead, the broadcast means
      // "apply per element" and the bare call means "apply to the whole
      // collection" — different answers. 26 of these heads sit in
      // DISSOLVE_AT_ANY_RANK_OPS on the strength of the whole-value reading
      // alone, which is how `cumsum.(vv)` dissolved to `cumsum(vv)` and
      // emitted one scan across the entire flat buffer where the answer is a
      // scan per inner vector. This gate is the dissolver's own half of the
      // domain rule: it holds even when inference is bypassed or left the
      // type `deferred`, so no wrapper is discarded on the way to the
      // runtime. See collection-domain-heads.ts.
      if (collectionDomain.isCollectionDomainHead(expr.op)
          && expr.op !== allowedCollectionHead) {
        return null;
      }
      if (DISSOLVE_AT_ANY_RANK_OPS.has(expr.op)) {
        // OK regardless of arg ranks.
      } else if (DISSOLVE_SCALAR_ONLY_OPS.has(expr.op)) {
        if (!argsAreAllScalar) return null;
      } else {
        return null;  // unknown / unsafe op
      }
      if (expr.kwargs && Object.keys(expr.kwargs).length > 0) return null;
      if (Array.isArray(expr.fields) && expr.fields.length > 0) return null;
      if (expr.body) return null;  // nested functionof — bail
      const inArgs: any[] = expr.args || [];
      const outArgs: any[] = new Array(inArgs.length);
      for (let i = 0; i < inArgs.length; i++) {
        const sub = _substituteBody(
          inArgs[i], paramIndex, bcArgs, bindings, argsAreAllScalar, null);
        if (sub === null) return null;
        outArgs[i] = sub;
      }
      const out: any = { kind: 'call', op: expr.op, args: outArgs };
      if (expr.loc) out.loc = expr.loc;
      return out;
    default:
      return null;
  }
}

// =====================================================================
// Fusion (a) Step 2 — broadcast → aggregate rewrite
// (engine-concepts §20.10; TODO-flatppl-js fusion thread (a))
// =====================================================================
//
// Recognises `broadcast(<head>, <args>…)` whose head functionof body
// is a top-level reduction `R(<expr>)` where R ∈ {sum, mean, prod},
// and rewrites it as `aggregate(R, [.atom], <substituted_body>)` —
// one IR node carrying the outer broadcast axis as output + the
// inner reduction axis as implicit reduction (engine-concepts §20.1
// dispatcher treats outer broadcast + inner reduction axes
// uniformly).
//
// The polyeval-slow case (TODO-flatppl-js fusion (a)):
//
//   polyeval = (coeffs, x) -> sum(coeffs .* x .^ indicesof0(coeffs))
//   Y = polyeval.([C], X)
//
// After shape-folding (§20.10), `indicesof0(coeffs)` resolves to
// a literal vector once `coeffs` substitutes to a ref with static
// shape. Then the body is structurally a reduction over an
// elementwise expression mixing rank-1 leaves (vector refs +
// literal vectors) and atom-indexed scalars.
//
// The rewrite:
//   1. Resolve head to a functionof (inline or via binding ref).
//   2. Body must be `R(inner_expr)` for R in REDUCERS_FUSION_A.
//   3. Classify each broadcast arg:
//        - Ref-wrap (`vector(<single>)`): per-cell value = <single>;
//          substitute placeholder → <single>.
//        - rank-1 broadcast-over (array-typed): per-cell value =
//          get(<arg>, .atom); substitute placeholder → that.
//        Anything else → refuse.
//   4. Substitute placeholders in `inner_expr`.
//   5. Walk and wrap each rank-1 leaf in `get(<leaf>, .j)` so the
//      aggregate body evaluates pointwise over (.atom, .j) tuples.
//   6. Emit `aggregate(R, [.atom], wrapped_body)`.
//
// Scope (MVP):
//   - One outer broadcast axis (.atom). Multi-axis broadcasts stay
//     on the existing single-op dissolver / runtime path.
//   - At most one reduction axis (.j).
//   - Leaves are: refs (resolved via bindings), literal vectors
//     (`vector(<lits>)`), `get(<atom-indexed>, …)` scalars. Compound
//     rank-1 expressions inside the body that aren't leaves stay on
//     the runtime path.
//   - Reducers: sum, mean, prod. Other reducers (var/std/min/max)
//     don't have closed-form aggregate forms in §20.10 yet.

const REDUCERS_FUSION_A: Set<string> = new Set(['sum', 'mean', 'prod']);

// Spec §07 says `reduce(f, xs)` is a left-fold; when `f` is one of the
// recognised associative-elementwise primitives below, `reduce(f, xs)`
// is mathematically equivalent to a spec reducer. The mapping lets
// fusion (a) catch user-written `reduce(add, xs)` / `reduce(mul, xs)`
// as if the user had written `sum(xs)` / `prod(xs)` — the more
// common spec form. `reduce(max, xs)` and `reduce(min, xs)` map to
// the spec `maximum` / `minimum` (n-ary max/min).
const _REDUCE_OP_TO_REDUCER: Record<string, string> = {
  add:    'sum',
  mul:    'prod',
  max:    'maximum',
  min:    'minimum',
};

// Rewrite `reduce(<elem-fn>, xs)` to `<reducer>(xs)` when the function
// arg is a ref to one of the recognised associative-elementwise
// primitives. Returns the rewritten IR on match, the unchanged IR
// otherwise. Pure rewrite — preserves the IR shape outside the
// matched node.
function _normaliseReduceToReducer(expr: any): any {
  if (!expr || expr.kind !== 'call' || expr.op !== 'reduce') return expr;
  const args = expr.args || [];
  if (args.length !== 2) return expr;
  const fnArg = args[0];
  if (!fnArg || fnArg.kind !== 'ref' || fnArg.ns !== 'self') return expr;
  const reducer = _REDUCE_OP_TO_REDUCER[fnArg.name];
  if (!reducer) return expr;
  // Only rewrite when the ref isn't shadowed by a user binding (the
  // dissolver has no bindings map here; defer that check to the
  // caller's broader bindings-aware path if needed). The risk: a
  // user-defined `add` binding shadowing the built-in would cause
  // semantic divergence. Conservative: accept the rewrite — the
  // spec disallows shadowing built-in names in arithmetic contexts
  // anyway (the analyzer flags it elsewhere).
  const rebuilt: any = {
    kind: 'call', op: reducer,
    args: [args[1]],
  };
  if (expr.loc) rebuilt.loc = expr.loc;
  return rebuilt;
}

// Higher-order / non-plain ops that fusion (a) Step 2 still refuses
// inside the reduction body. `broadcast` is allowed now —
// `_inlineBroadcastInAggregate` inlines `broadcast(<fn>(<op>(_)),
// args…)` to pointwise `<op>(wrap(args)…)` once leaves carry `.j`
// indexing. The dotted-binary surfaces (`.*` / `.+` / …) all land
// here so polyeval-shaped bodies fuse end-to-end. `functionof` is
// also allowed since it appears as a broadcast head (the wrapper
// handles that case via `_inlineBroadcastInAggregate`); any
// stand-alone functionof appearance passes through the wrapper
// untouched. Aggregate / iid / measure-algebra ops remain forbidden
// — they need axis-stack-aware materialiser handling (follow-up
// work).
const _FUSION_A_BODY_FORBIDDEN_OPS: Set<string> = new Set([
  'aggregate',
  'kernelof',
  'kernel_broadcast',
  'iid',
  'lawof',
  'draw',
  'weighted',
  'normalize',
]);

function _bodyContainsForbiddenOp(expr: any): boolean {
  if (!expr || typeof expr !== 'object') return false;
  if (expr.kind === 'call' && typeof expr.op === 'string'
      && _FUSION_A_BODY_FORBIDDEN_OPS.has(expr.op)) {
    return true;
  }
  if (Array.isArray(expr.args)) {
    for (const a of expr.args) {
      if (_bodyContainsForbiddenOp(a)) return true;
    }
  }
  if (expr.kwargs) {
    for (const k in expr.kwargs) {
      if (_bodyContainsForbiddenOp(expr.kwargs[k])) return true;
    }
  }
  return false;
}

// Resolve a broadcast arg's "ref-wrap" shape: when the arg is a ref
// to an anon binding whose IR is `vector(<single_inner>)`, return
// the inner expression — the per-cell value of a Ref-wrap (spec §04
// `[expr]` idiom). When the arg is itself a direct `vector(<single>)`
// IR (not yet lifted), also return the inner. Otherwise null.
function _refWrapInner(arg: any, bindings: any): any | null {
  if (!arg) return null;
  if (arg.kind === 'call' && arg.op === 'vector'
      && Array.isArray(arg.args) && arg.args.length === 1) {
    return arg.args[0];
  }
  if (arg.kind === 'ref' && arg.ns === 'self' && bindings && bindings.get) {
    const b = bindings.get(arg.name);
    if (b && b.ir && b.ir.kind === 'call' && b.ir.op === 'vector'
        && Array.isArray(b.ir.args) && b.ir.args.length === 1) {
      return b.ir.args[0];
    }
  }
  return null;
}

// Generate a fresh axis name that doesn't collide with anything in
// the body. Walks `_collectAxisNames` (already in this module) to
// find used axis labels and picks a non-colliding name. Suffix
// counter for stability across re-runs.
function _freshAxisName(body: any, base: string): string {
  const used = new Set<string>();
  _collectAxisNames(body, used);
  if (!used.has(base)) return base;
  let i = 0;
  while (used.has(base + i)) i++;
  return base + i;
}

// Static type of `get(src, idx...)`, `get0(src, idx...)` or
// `get_field(src, "name")`, or null when an index form or the source type
// is not known, or a literal index is out of range (the runtime then
// reports the bounds error). A scalar index or an axis drops its axis,
// `all` and an index vector keep it, and unindexed trailing axes stay
// (`M[1]` is a row).
const _GET_OPS: Set<string> = new Set(['get', 'get0', 'get_field']);
function _getResultType(expr: any, bindings: any): any | null {
  const args: any[] = expr.args || [];
  if (args.length < 2) return null;
  const src = args[0];
  const inner = src && src.kind === 'call' && _GET_OPS.has(src.op);
  const litVector = src && src.kind === 'call' && src.op === 'vector' && Array.isArray(src.args)
    && src.args.every((a: any) => a && a.kind === 'lit' && typeof a.value === 'number');
  const t = inner ? _getResultType(src, bindings)
    : litVector ? { kind: 'array', rank: 1, shape: [src.args.length], elem: { kind: 'scalar', prim: 'real' } }
    : _resolveExprType(src, bindings, 0)?.type;
  if (!t) return null;
  const idx = args.slice(1);
  if (t.kind === 'record') {
    const f = idx.length === 1 && idx[0].kind === 'lit' ? idx[0].value : null;
    return typeof f === 'string' && t.fields && t.fields[f] ? t.fields[f] : null;
  }
  if (expr.op === 'get_field' || t.kind !== 'array' || !Array.isArray(t.shape)) return null;
  const base = expr.op === 'get0' ? 0 : 1;
  const isLitIndex = (a: any) => a && a.kind === 'lit' && typeof a.value === 'number';
  const inRange = (a: any, n: any) => !isLitIndex(a) || typeof n !== 'number'
    || (a.value >= base && a.value < n + base);
  const scalarIndex = (a: any) => a && (a.kind === 'axis' || isLitIndex(a)
    || (a.kind !== 'const' && _resolveExprType(a, bindings, 0)?.type?.kind === 'scalar'));
  if (t.elem && t.elem.kind === 'array') {
    return t.shape.length === 1 && idx.length === 1 && scalarIndex(idx[0])
      && inRange(idx[0], t.shape[0]) ? t.elem : null;
  }
  if (idx.length > t.shape.length) return null;
  const shape: any[] = [];
  for (let i = 0; i < idx.length; i++) {
    const a = idx[i];
    if (scalarIndex(a)) {
      if (!inRange(a, t.shape[i])) return null;
      continue;
    }
    if (a && a.kind === 'const' && a.name === 'all') shape.push(t.shape[i]);
    else if (a && a.kind === 'call' && a.op === 'vector' && Array.isArray(a.args)
      && a.args.every((e: any) => scalarIndex(e) && inRange(e, t.shape[i]))) shape.push(a.args.length);
    else return null;
  }
  shape.push(...t.shape.slice(idx.length));
  if (shape.length === 0) return t.elem || { kind: 'scalar', prim: 'real' };
  return { kind: 'array', rank: shape.length, shape, elem: t.elem };
}

// Walk a substituted body and wrap rank-1 leaves in
// `get(<leaf>, .<jName>)` so the aggregate body evaluates scalarly
// over (.atom, .j) tuples. Returns the rewritten expression; null
// if a sub-expression can't be handled (forcing the caller to
// refuse the fusion).
//
// Leaves recognised:
//   - Refs to bindings with rank-1 (or higher) array type.
//   - Literal vector IRs (`vector(<lits>)`).
//
// Compound rank-1 expressions (e.g. a call returning a vector
// without going through a known leaf shape) refuse — too risky to
// auto-introduce indexing without a clear shape.
function _wrapVectorLeaves(
  expr: any, jName: string, bindings: any,
): any | null {
  if (!expr) return null;
  if (expr.kind === 'lit') return expr;
  if (expr.kind === 'const') return expr;
  if (expr.kind === 'axis') return expr;
  if (expr.kind === 'ref') {
    if (expr.ns !== 'self') return expr;
    if (!bindings || !bindings.get) return expr;
    const b = bindings.get(expr.name);
    if (!b) return expr;
    const t = b.inferredType;
    if (t && t.kind === 'array' && Array.isArray(t.shape) && t.shape.length === 1) {
      // rank-1 leaf → wrap in get(<ref>, .j).
      return {
        kind: 'call', op: 'get',
        args: [expr, { kind: 'axis', name: jName }],
      };
    }
    return expr;
  }
  if (expr.kind === 'call' && expr.op === 'vector' && Array.isArray(expr.args)) {
    // Literal vector leaf: every element is a scalar literal (after
    // shape-fold). Wrap with get(<vector>, .j).
    let allLitScalars = true;
    for (const a of expr.args) {
      if (!a || a.kind !== 'lit') { allLitScalars = false; break; }
    }
    if (allLitScalars) {
      return {
        kind: 'call', op: 'get',
        args: [expr, { kind: 'axis', name: jName }],
      };
    }
    return null;  // mixed vector — refuse
  }
  if (expr.kind === 'call' && _GET_OPS.has(expr.op)) {
    // A scalar get is a finished leaf. A vector get (`m[1]`, `rec.a`)
    // still needs the `.j` axis. Any other result refuses the fusion.
    const t = _getResultType(expr, bindings);
    if (t && t.kind === 'scalar') return expr;
    if (t && t.kind === 'array' && Array.isArray(t.shape) && t.shape.length === 1
        && !(t.elem && t.elem.kind === 'array')) {
      return { kind: 'call', op: 'get', args: [expr, { kind: 'axis', name: jName }] };
    }
    return null;
  }
  // Nested broadcast of an elementwise op (e.g. `coeffs .* x` lowers
  // to `broadcast(<synth_functionof for mul>, coeffs, x)`). In the
  // aggregate body, the broadcast collapses to a scalar pointwise
  // call once each arg's rank-1 leaves are wrapped with `.j`
  // indexing. Inline: replace broadcast(<fn>(<op>(_locals)), args…)
  // with `<op>(wrap(args[0]), wrap(args[1])…)`.
  if (expr.kind === 'call' && expr.op === 'broadcast') {
    return _inlineBroadcastInAggregate(expr, jName, bindings);
  }
  // `functionof` (and `kernelof`-derived `functionof`) reifications
  // need to pass through unchanged — their body lives in `expr.body`
  // (not in `args`), so the compound-call branch below would drop
  // it. Leave the entire functionof unchanged; the wrapper doesn't
  // descend into reified function bodies (those are a separate
  // lexical scope per spec §8).
  if (expr.kind === 'call' && expr.op === 'functionof') {
    return expr;
  }
  if (expr.kind === 'call' && expr.op) {
    // Compound call (elementwise op, etc.). Recurse into args.
    const inArgs: any[] = expr.args || [];
    const outArgs: any[] = new Array(inArgs.length);
    for (let i = 0; i < inArgs.length; i++) {
      const sub = _wrapVectorLeaves(inArgs[i], jName, bindings);
      if (sub === null) return null;
      outArgs[i] = sub;
    }
    const out: any = { kind: 'call', op: expr.op, args: outArgs };
    if (expr.loc) out.loc = expr.loc;
    return out;
  }
  return null;
}

// Inline a nested broadcast inside an aggregate body. Treats
// `broadcast(<functionof>(<op>(_locals)), args…)` as a pointwise
// scalar call once the broadcast args' rank-1 leaves are wrapped
// with `.j` indexing — emits `<op>(wrap(args[0]), …)` directly.
//
// Supports two head shapes:
//   1. Inline functionof: `{kind:'call', op:'functionof', params, body}`
//      — the dotted-binary surface (`.*` / `.+` / …) lowers here.
//   2. Self-ref to a user-defined functionof binding (Phase 4 inlining).
//
// Refuses when:
//   - Head doesn't resolve to a functionof.
//   - Functionof body isn't a single op call structurally matching
//     the param count (placeholders in order). More complex bodies
//     (multi-statement, kwargs, etc.) refuse.
//   - Any wrapped arg returns null.
//
// Returns the inlined op call (recursively wrapped) on success, null
// otherwise.
function _inlineBroadcastInAggregate(
  bcIR: any, jName: string, bindings: any,
): any | null {
  if (!bcIR || bcIR.kind !== 'call' || bcIR.op !== 'broadcast') return null;
  const bcArgs: any[] = bcIR.args || [];
  if (bcArgs.length < 2) return null;
  // Reject kwarg form for the inline path — adds complication; the
  // synthetic dotted-binary functionof uses positional only.
  if (bcIR.kwargs && Object.keys(bcIR.kwargs).length > 0) return null;
  let head = bcArgs[0];
  // Resolve a self-ref head to its functionof binding.
  if (head && head.kind === 'ref' && head.ns === 'self'
      && bindings && bindings.get) {
    const b = bindings.get(head.name);
    if (b && b.ir && b.ir.kind === 'call' && b.ir.op === 'functionof') {
      head = b.ir;
    } else {
      return null;
    }
  }
  if (!head || head.kind !== 'call' || head.op !== 'functionof') return null;
  const params: string[] = Array.isArray(head.params) ? head.params : [];
  const body = head.body;
  if (!body || body.kind !== 'call' || !body.op || !params.length) return null;
  // The inline treats the nested broadcast as pointwise once its args are
  // `.j`-indexed scalars. A §07 collection-domain head is not pointwise —
  // it consumes the whole cell — so inlining it would discard the wrapper
  // the same way `_substituteBody` used to. See collection-domain-heads.ts.
  if (collectionDomain.isCollectionDomainHead(body.op)) return null;
  // Posbargs.
  const posArgs = bcArgs.slice(1);
  if (posArgs.length !== params.length) return null;
  // Wrap each broadcast arg through `_wrapVectorLeaves` so rank-1
  // leaves become `.j`-indexed scalars in the aggregate context.
  const wrappedArgs: any[] = new Array(posArgs.length);
  for (let i = 0; i < posArgs.length; i++) {
    const w = _wrapVectorLeaves(posArgs[i], jName, bindings);
    if (w === null) return null;
    wrappedArgs[i] = w;
  }
  // Substitute `%local` placeholders in the body with the wrapped
  // args. `_substituteAllowingAxes` walks any IR kind permissively;
  // its placeholder index keys by name.
  const paramIndex: Map<string, number> = new Map();
  for (let i = 0; i < params.length; i++) paramIndex.set(params[i], i);
  const substituted = _substituteAllowingAxes(body, paramIndex, wrappedArgs);
  if (substituted === null) return null;
  // Recurse: the substituted body may contain further nested
  // broadcasts (the dotted-binary surface is left-associative so
  // `a .* b .^ c` produces nested broadcasts) or other shapes the
  // wrapper handles.
  return _wrapVectorLeaves(substituted, jName, bindings);
}

// Recursively shape-fold an expression bottom-up. Used by fusion (a)
// to fold `indicesof0(<concrete-ref>)` AFTER placeholder substitution
// turns the inner expression's `%local` refs into binding refs with
// resolvable shapes.
function _foldShapeRecursive(expr: any, bindings: any): any {
  if (!expr || typeof expr !== 'object') return expr;
  if (expr.kind !== 'call') return expr;
  let changed = false;
  let newArgs: any[] | null = null;
  if (Array.isArray(expr.args)) {
    newArgs = new Array(expr.args.length);
    for (let i = 0; i < expr.args.length; i++) {
      const w = _foldShapeRecursive(expr.args[i], bindings);
      newArgs[i] = w;
      if (w !== expr.args[i]) changed = true;
    }
  }
  let walked = expr;
  if (changed) {
    walked = Object.assign({}, expr);
    if (newArgs) walked.args = newArgs;
  }
  if (walked.op) {
    const folded = _foldShapeCall(walked, bindings);
    if (folded) return folded;
  }
  return walked;
}

function _tryDissolveBroadcastReduction(bcIR: any, bindings: any): any | null {
  if (!bcIR || bcIR.kind !== 'call' || bcIR.op !== 'broadcast') return null;
  const bcArgs: any[] = bcIR.args || [];
  if (bcArgs.length < 2) return null;
  let head = bcArgs[0];

  // Resolve head to a functionof (inline or via self-ref). Same gate
  // shape as `_tryDissolveSingleOp` Phase 4 inlining.
  if (head && head.kind === 'ref' && head.ns === 'self' && bindings && bindings.get) {
    const fnBinding = bindings.get(head.name);
    const fnIR = fnBinding && fnBinding.ir;
    if (fnIR && fnIR.kind === 'call' && fnIR.op === 'functionof') head = fnIR;
    else return null;
  }
  if (!head || head.kind !== 'call' || head.op !== 'functionof') return null;
  const params: string[] = Array.isArray(head.params) ? head.params : [];
  if (params.length === 0) return null;
  // Normalise `reduce(<assoc-fn>, xs)` to its spec-reducer form before
  // the gate (`reduce(add, _)` → `sum(_)`; `reduce(mul, _)` → `prod(_)`;
  // etc.). Lets user-defined fns written via `reduce` participate in
  // fusion (a) when their body's outer call uses the higher-order
  // surface rather than the direct reducer.
  const body = _normaliseReduceToReducer(head.body);
  if (!body || body.kind !== 'call') return null;
  if (!body.op || !REDUCERS_FUSION_A.has(body.op)) return null;
  if (!Array.isArray(body.args) || body.args.length !== 1) return null;
  const reducerName = body.op;
  const innerExpr = body.args[0];

  // MVP gate: the inner expression must be a "plain" expression —
  // no nested broadcast / aggregate / functionof / kernelof / iid /
  // measure-algebra ops. Pre-dissolution of dotted-binary surfaces
  // (`.*`, `.+`, …) into plain `mul` / `add` etc. would let polyeval-
  // shaped bodies fuse; today those surfaces stay as `broadcast(...)`
  // IR which the MVP wrapper can't safely axis-introduce. Refuse
  // cleanly so the runtime path handles them.
  if (_bodyContainsForbiddenOp(innerExpr)) return null;

  // Match positional args; kwargs form bails (uncommon in practice).
  const posArgs = bcArgs.slice(1);
  if (posArgs.length !== params.length) return null;
  if (bcIR.kwargs && Object.keys(bcIR.kwargs).length > 0) return null;

  // Classify each broadcast arg: Ref-wrap (per-cell value = inner)
  // or rank-K broadcast-over (per-cell value = get(arg, .atom_0,
  // ..., .atom_{K-1})). Build the placeholder→replacement map.
  //
  // **Multi-axis broadcast** (engine-concepts §20.10 follow-up):
  // when broadcast-over args have rank K > 1, the broadcast
  // iterates over K outer axes; the fusion emits K output axes on
  // the aggregate. Spec §04 requires all collection args to have
  // the same number of axes (size-1 axes expand by repetition),
  // so K is the common rank of every broadcast-over arg.
  //
  // **No phase gate** (lifted 2026-05-29). The substituted body
  // works for both fixed and stochastic broadcast-over args:
  //   - Fixed-phase: aggregate runs once over the static axis sizes.
  //   - Stochastic: the per-atom fallback in `_perAtomFallback`
  //     slices the rank-(K+1) Value to rank-K per engine atom; the
  //     aggregate body's `get(X, .atom_0, ..., .atom_{K-1})` indexes
  //     the rank-K view correctly. Engine atom axis prepends to
  //     the result via `_perAtomFallback`'s atom-major packing.
  //
  // First pass: discover the broadcast rank K from the first
  // broadcast-over arg, then validate every other broadcast-over
  // arg has the same rank.
  let broadcastRank = -1;
  for (let i = 0; i < params.length; i++) {
    const arg = posArgs[i];
    if (_refWrapInner(arg, bindings) !== null) continue;
    const tp = _argTypeAndPhase(arg, bindings);
    if (!tp || !tp.type) return null;
    if (tp.type.kind !== 'array') return null;
    if (!Array.isArray(tp.type.shape) || tp.type.shape.length === 0) return null;
    // A NESTED collection (spec §03: "Vectors of vectors are not interpreted
    // as matrices implicitly") has an array per cell, not a scalar. The
    // fusion replaces the placeholder with `get(arg, .atom)` and
    // `_wrapVectorLeaves` then treats that `get` as a finished scalar leaf —
    // true for a flat tensor, false here, where the cell is an inner vector
    // that still needs its own `.j` axis. Fusing anyway emitted
    // `aggregate(sum, [.atom], get(vv, .atom))`, a reduction over one
    // element: `sum.(vv)` returned each inner vector's FIRST entry instead
    // of its sum. Refuse and let `_broadcastApply` iterate the outer axis,
    // which hands the head the inner vector whole and is correct.
    if (tp.type.elem && tp.type.elem.kind === 'array') return null;
    if (broadcastRank < 0) broadcastRank = tp.type.shape.length;
    else if (tp.type.shape.length !== broadcastRank) {
      // Mixed-rank broadcast-over args fall back to runtime.
      return null;
    }
  }
  // No broadcast-over args means there's nothing to iterate.
  if (broadcastRank <= 0) return null;
  // Generate K fresh atom-axis names (.atom, .atom1, .atom2, ...).
  const atomAxisNames: string[] = new Array(broadcastRank);
  let seedBody: any = innerExpr;
  for (let k = 0; k < broadcastRank; k++) {
    atomAxisNames[k] = _freshAxisName(seedBody, k === 0 ? 'atom' : 'atom' + k);
    // Thread the name into a synthetic body so subsequent calls
    // see it as "used" and pick a non-colliding alternative.
    seedBody = { kind: 'call', op: '_used', args: [
      seedBody, { kind: 'axis', name: atomAxisNames[k] },
    ]};
  }
  const paramReplacement: Map<string, any> = new Map();
  for (let i = 0; i < params.length; i++) {
    const arg = posArgs[i];
    const inner = _refWrapInner(arg, bindings);
    if (inner !== null) {
      paramReplacement.set(params[i], inner);
      continue;
    }
    // Broadcast-over: emit `get(arg, .atom_0, ..., .atom_{K-1})`.
    const getArgs: any[] = [arg];
    for (let k = 0; k < broadcastRank; k++) {
      getArgs.push({ kind: 'axis', name: atomAxisNames[k] });
    }
    paramReplacement.set(params[i], {
      kind: 'call', op: 'get', args: getArgs,
    });
  }

  // Substitute placeholders in the inner expression.
  const paramIndex: Map<string, number> = new Map();
  const replacementList: any[] = new Array(params.length);
  for (let i = 0; i < params.length; i++) {
    paramIndex.set(params[i], i);
    replacementList[i] = paramReplacement.get(params[i]);
  }
  const substituted = _substituteAllowingAxes(innerExpr, paramIndex, replacementList);
  if (!substituted) return null;

  // Shape-fold the substituted body — placeholders (e.g. `coeffs` in
  // `indicesof0(coeffs)`) are now bound to refs with static shapes,
  // so calls like `indicesof0(<Cref>)` resolve to literal vectors
  // (engine-concepts §20.10) BEFORE the wrap step turns them into
  // scalar `.j`-indexed leaves. Without this pre-fold, the wrap step
  // would mistakenly turn `indicesof0(C)` into `indicesof0(get(C,
  // .j))` (rank-0 input to indicesof0 → wrong).
  const folded = _foldShapeRecursive(substituted, bindings);

  // Walk the folded body and wrap rank-1 leaves in get(.j).
  const jName = _freshAxisName(folded, 'j');
  const wrapped = _wrapVectorLeaves(folded, jName, bindings);
  if (!wrapped) return null;
  // A body the aggregate lifter cannot evaluate per cell stays a broadcast.
  if (!require('./sampler-aggregate.ts').aggregateBodyLiftable(wrapped)) return null;

  // Emit the aggregate IR. Output axes = the K atom axes (one per
  // broadcast dim); reduction axis .j is implicit (it appears in
  // the wrapped body but not in the output_axes vector).
  const outAxisIRs: any[] = atomAxisNames.map((n) =>
    ({ kind: 'axis', name: n }));
  const aggIR: any = {
    kind: 'call', op: 'aggregate',
    args: [
      { kind: 'ref', ns: 'self', name: reducerName },
      { kind: 'call', op: 'vector', args: outAxisIRs },
      wrapped,
    ],
  };
  if (bcIR.loc) aggIR.loc = bcIR.loc;
  return aggIR;
}

// =====================================================================
// Fusion (b) MVP — kernel-broadcast inlining
// (engine-concepts §20.10; TODO-flatppl-js fusion thread (b))
// =====================================================================
//
// When the broadcast head is a ref to a user-defined kernel binding
// of the shape `kernelof(<BuiltinDist>(<kw>…), <kwParams>…)`, rewrite
// the broadcast as `broadcast(<BuiltinDist>, <substituted-kwargs>)`
// — directly invocable by `matKernelBroadcast` since the head is
// then a builtin distribution name.
//
// Without this rewrite, `matKernelBroadcast` rejects the user-kernel
// case with "broadcast: unknown distribution kernel <name>" — the
// dist name is a binding, not a REGISTRY entry. The rewrite UNWRAPS
// the user-kernel layer at IR-time, exposing the builtin dist to
// the runtime.
//
// MVP scope (this commit):
//   - Head is a ref to a binding with IR `functionof(lawof(<Dist>(…)),
//     kw1=…, kw2=…)`. (`kernelof(M, kw…)` lowers to
//     `functionof(lawof(M), kw…)` per lower.ts:733.)
//   - The kernelof's inner measure is a single builtin distribution
//     call (`Normal(…)`, `Poisson(…)`, …). The recogniser checks
//     that the op name is non-empty and not a higher-order op; it
//     does NOT consult sampler REGISTRY (the runtime path will
//     reject anyway if the dist is unknown).
//   - The dist call's kwargs may reference the kernel's parameters
//     via `%local` placeholders OR closed-over `self` refs. The
//     rewrite substitutes broadcast args into the placeholders and
//     leaves `self` refs untouched.
//   - The broadcast call carries its args as kwargs matching the
//     kernel's paramKwargs (the surface kwarg names), OR positional
//     in declared order. Mixed forms refuse.
//
// Out of scope (follow-ups):
//   - kernelof whose body is a measure ALGEBRA expression (joint,
//     weighted, iid, …) rather than a single dist call.
//   - kernelof composed via jointchain / kchain.
//   - axisStack-aware outer-axis propagation through arbitrary
//     kernel bodies (the broader fusion (b) work).
//
// After rewrite, axisStack annotation from P3a still applies to
// the result (the new `broadcast(<dist>, args)` has the same outer-
// axis semantics — `propagateAxisStack` reads `kernel_broadcast`
// for kernel heads).

const _BROADCAST_DIST_NON_DIST_OPS: Set<string> = new Set([
  // Higher-order / non-dist ops that shouldn't appear as kernel
  // bodies in this MVP. If the inner measure is one of these, refuse
  // and stay on the runtime path.
  'broadcast', 'aggregate', 'iid', 'joint', 'jointchain', 'kchain',
  'weighted', 'normalize', 'truncate', 'superpose', 'bayesupdate',
  'pushfwd', 'mixture', 'lawof', 'draw', 'functionof', 'kernelof',
]);

function _tryDissolveKernelBroadcast(bcIR: any, bindings: any): any | null {
  if (!bcIR || bcIR.kind !== 'call' || bcIR.op !== 'broadcast') return null;
  const bcArgs: any[] = bcIR.args || [];
  if (bcArgs.length < 1) return null;
  const head = bcArgs[0];

  // Head must be a self-ref to a binding.
  if (!head || head.kind !== 'ref' || head.ns !== 'self') return null;
  if (!bindings || !bindings.get) return null;
  const kBinding = bindings.get(head.name);
  if (!kBinding || !kBinding.ir) return null;
  const kIR = kBinding.ir;

  // Binding's IR must be a `functionof` over a single dist call. Two
  // surfaces reach here and denote the same kernel, so both must fuse:
  //   - `functionof(<DistCall>, kw)` — the spec-legal spelling for a
  //     measure body (§04 §sec:functionof-measure).
  //   - `functionof(lawof(<DistCall>), kw)` — a `kernelof` over a VALUE,
  //     which lower.ts wraps in `lawof` (§04 §sec:kernelof).
  // Peeling an optional `lawof` is the same normalisation
  // `kernel-broadcast-shape._peelKernelBody` and
  // `lift.tryFuseBroadcastOfBroadcast` already apply. Requiring the wrapper
  // dropped the legal spelling off the fusion path and onto a per-atom
  // `evaluate`.
  if (kIR.kind !== 'call' || kIR.op !== 'functionof') return null;
  const params: string[] = Array.isArray(kIR.params) ? kIR.params : [];
  const paramKwargs: string[] = Array.isArray(kIR.paramKwargs) ? kIR.paramKwargs : params;
  if (params.length === 0) return null;
  let kBody = kIR.body;
  if (!kBody || kBody.kind !== 'call') return null;
  if (kBody.op === 'lawof') {
    if (!Array.isArray(kBody.args) || kBody.args.length !== 1) return null;
    kBody = kBody.args[0];
  }
  const distCall = kBody;
  if (!distCall || distCall.kind !== 'call' || typeof distCall.op !== 'string') {
    return null;
  }
  if (_BROADCAST_DIST_NON_DIST_OPS.has(distCall.op)) return null;
  // Reject if the dist op name is in lowercase (value-domain ops):
  // builtin distributions start with an uppercase letter (Normal,
  // Poisson, MvNormal, …). This rules out non-dist calls cheaply
  // without consulting the sampler REGISTRY.
  if (!/^[A-Z]/.test(distCall.op)) return null;
  const scalarDist = require('./ir-shared.ts').SAMPLEABLE_DISTRIBUTIONS.has(distCall.op);
  // A scalar outcome can have a vector parameter (Categorical's p). Its
  // parameter axes belong to one cell, not to the outer product measure.
  const paramRanks: Record<string, number> | undefined = DISTRIBUTION_PARAM_RANKS[distCall.op];
  if (scalarDist && paramRanks
      && Object.values(paramRanks).some((rank) => rank > 0)) return null;

  // Build broadcast args→param substitution.
  const posBc = bcArgs.slice(1);
  const bcKwargs = bcIR.kwargs || {};
  const bcKwNames = Object.keys(bcKwargs);
  const paramReplacement: Map<string, any> = new Map();
  if (posBc.length > 0 && bcKwNames.length === 0) {
    if (posBc.length !== params.length) return null;
    for (let i = 0; i < params.length; i++) {
      paramReplacement.set(params[i], posBc[i]);
    }
  } else if (bcKwNames.length > 0 && posBc.length === 0) {
    // Kwarg form: map by paramKwargs (surface kwarg names).
    for (let i = 0; i < params.length; i++) {
      const kw = paramKwargs[i];
      if (!(kw in bcKwargs)) return null;
      paramReplacement.set(params[i], bcKwargs[kw]);
    }
    // Every supplied kwarg must be consumed.
    for (const k of bcKwNames) {
      if (paramKwargs.indexOf(k) === -1) return null;
    }
  } else {
    return null;  // Mixed positional+kwarg, or no args
  }

  // Substitute %local placeholders in the dist call's kwargs / args.
  const paramIndex: Map<string, number> = new Map();
  const replacementList: any[] = new Array(params.length);
  for (let i = 0; i < params.length; i++) {
    paramIndex.set(params[i], i);
    replacementList[i] = paramReplacement.get(params[i]);
  }
  // A constructor that ignores a collection argument would lose that
  // argument's axes in the rewritten `broadcast(<Dist>, …)`.
  if (!_bodyKeepsBroadcastShape(distCall, paramIndex, replacementList, bindings)) return null;

  // Constructor parameter expressions may leave the callback only when they
  // are elementwise. Reductions and container construction must run per cell.
  const argsAreAllScalar = replacementList.every((arg) =>
    _argTypeAndPhase(arg, bindings)?.type?.kind === 'scalar');
  function subst(expr: any): any | null {
    if (scalarDist && expr && expr.kind === 'call') {
      return _substituteBody(expr, paramIndex, replacementList, bindings, argsAreAllScalar);
    }
    return _substituteAllowingAxes(expr, paramIndex, replacementList);
  }
  const newDistArgs: any[] = [];
  if (Array.isArray(distCall.args)) {
    for (const a of distCall.args) {
      const s = subst(a);
      if (s === null) return null;
      newDistArgs.push(s);
    }
  }
  const newDistKwargs: Record<string, any> = {};
  if (distCall.kwargs) {
    for (const k in distCall.kwargs) {
      const s = subst(distCall.kwargs[k]);
      if (s === null) return null;
      newDistKwargs[k] = s;
    }
  }

  // Emit the rewritten broadcast: head is now a self-ref to the
  // builtin dist (matKernelBroadcast looks it up by name in
  // sampler REGISTRY).
  const distHead: any = { kind: 'ref', ns: 'self', name: distCall.op };
  if (distCall.loc) distHead.loc = distCall.loc;
  const out: any = {
    kind: 'call', op: 'broadcast',
    args: newDistArgs.length > 0 ? [distHead, ...newDistArgs] : [distHead],
  };
  if (Object.keys(newDistKwargs).length > 0) out.kwargs = newDistKwargs;
  if (bcIR.loc) out.loc = bcIR.loc;
  return out;
}

// Try Phase-2 / Phase-3 broadcast dissolution:
//
//   Phase 2: broadcast(functionof(<op>(_arg1_, _arg2_, …)), args…)
//     where the body is a SINGLE call with args being the placeholders
//     in declared order.
//
//   Phase 3 (this superset): the body may be an arbitrary expression
//     tree of DISSOLVE_SAFE_OPS, with `%local` refs at the leaves
//     mapping to the broadcast args and fixed-phase `self` refs held
//     constant. Each substitution preserves the spec broadcast
//     semantics because every op in the tree is elementwise-at-any-
//     rank under value-ops.
//
// On match, returns a substituted IR (the body's expression tree with
// placeholders replaced by the broadcast args). On no match, returns
// null and the caller leaves the broadcast IR in place.
function _tryDissolveSingleOp(bcIR: any, bindings: any): any | null {
  if (!bcIR || bcIR.kind !== 'call' || bcIR.op !== 'broadcast') return null;
  const bcArgs: any[] = bcIR.args || [];
  if (bcArgs.length < 1) return null;
  let head = bcArgs[0];
  // Phase 4 — user-fn inlining: when the head is a `self`-ref to a
  // user-defined `functionof` binding, look up its lifted IR and
  // inline. The dissolver then applies the same Phase-3 substitution
  // path that the inline-`functionof` form takes. The inlined fn must
  // itself be dissolvable (its body must satisfy the Phase-3 walker).
  if (head && head.kind === 'ref' && head.ns === 'self' && bindings && bindings.get) {
    const fnBinding = bindings.get(head.name);
    const fnIR = fnBinding && fnBinding.ir;
    if (fnIR && fnIR.kind === 'call' && fnIR.op === 'functionof') {
      // Visiting guard would matter if `fnIR.body` referenced its own
      // binding name — but `functionof` bodies only see `%local`
      // params after lift, so a self-reference would have to be
      // through another binding (mutual recursion). FlatPPL is DAG-
      // only at the spec level, so this can't form a cycle by
      // construction. Inline directly.
      head = fnIR;
    } else {
      return null;
    }
  }
  // Head must be a functionof (inline or post-inlined).
  if (!head || head.kind !== 'call' || head.op !== 'functionof') return null;
  const params: string[] = Array.isArray(head.params) ? head.params : [];
  if (params.length === 0) return null;
  const body = head.body;
  if (!body) return null;
  // Match broadcast's outer arity (positional OR kwarg form, not
  // mixed; mixed forms are rare in practice and the dissolver leaves
  // them to the runtime).
  const posArgs = bcArgs.slice(1);
  const kwargs: Record<string, any> = bcIR.kwargs || {};
  const kwNames = Object.keys(kwargs);
  let appliedArgs: any[];
  if (kwNames.length === 0) {
    if (posArgs.length !== params.length) return null;
    appliedArgs = posArgs;
  } else if (posArgs.length === 0) {
    // Kwarg form: head.paramKwargs records the surface kwarg name for
    // each param (in declared order). Map the caller's kwargs to
    // positional via that order.
    const kwOrder: string[] = Array.isArray(head.paramKwargs)
      ? head.paramKwargs : [];
    if (kwOrder.length !== params.length) return null;
    appliedArgs = new Array(params.length);
    for (let i = 0; i < params.length; i++) {
      const name = kwOrder[i];
      if (!(name in kwargs)) return null;
      appliedArgs[i] = kwargs[name];
    }
    // Every supplied kwarg must be consumed; an extra kwarg means the
    // caller passed something the head didn't declare — leave to the
    // runtime to report.
    for (const name of kwNames) {
      if (kwOrder.indexOf(name) === -1) return null;
    }
  } else {
    return null;  // mixed positional + kwarg — leave to runtime
  }
  // Soundness check: dissolving to a direct elementwise call is only
  // safe when all args have the SAME inferred type and the SAME phase.
  // Mixed-shape broadcasts (e.g. `alpha .+ beta .* x_data` where
  // alpha is scalar-parameterized and the RHS is vector-parameterized)
  // resolve at runtime as outer-broadcast loops (atom × intrinsic)
  // that valueOps' elementwise impl doesn't model — see the failing
  // bayesupdate / kernel-broadcast tests during Phase 2 sizing. Leaving
  // those broadcasts in place keeps `_broadcastApply` correct.
  //
  // Also tracks whether ALL outer args are scalar-typed — that
  // unlocks the SCALAR_ONLY ops (mul / exp / log / …) in the body
  // walker.
  //
  // The check is permissive when `bindings` is null (unit-test path
  // for the structural matcher in isolation). Production callers
  // always provide it.
  let argsAreAllScalar = false;
  if (bindings) {
    let firstTP: { type: any; phase: any } | null = null;
    argsAreAllScalar = true;
    for (let i = 0; i < appliedArgs.length; i++) {
      const tp = _argTypeAndPhase(appliedArgs[i], bindings);
      if (!tp) return null;  // non-ref arg or missing annotation
      if (firstTP === null) firstTP = tp;
      else {
        if (firstTP.phase !== tp.phase) return null;
        if (!_typesEqual(firstTP.type, tp.type)) return null;
      }
      if (!tp.type || tp.type.kind !== 'scalar') argsAreAllScalar = false;
    }
  }
  // Build the param-index map for the body walk.
  const paramIndex: Map<string, number> = new Map();
  for (let i = 0; i < params.length; i++) paramIndex.set(params[i], i);
  if (!_bodyKeepsBroadcastShape(body, paramIndex, appliedArgs, bindings)) return null;
  // A §07 collection-domain head is permitted at the body's OUTERMOST node
  // only when the whole-value call provably applies it per outer slice.
  // Recognise the body shape the check assumes — the head over the head's
  // own params, in order — so the applied args ARE the op's arguments.
  let allowedCollectionHead: string | null = null;
  if (body.kind === 'call' && typeof body.op === 'string'
      && collectionDomain.isCollectionDomainHead(body.op)) {
    const bodyArgs: any[] = body.args || [];
    let headOverParamsInOrder = bodyArgs.length === params.length;
    for (let i = 0; headOverParamsInOrder && i < bodyArgs.length; i++) {
      const ba = bodyArgs[i];
      if (!ba || ba.kind !== 'ref' || ba.name !== params[i]) headOverParamsInOrder = false;
    }
    if (headOverParamsInOrder
        && _collectionHeadSlicesPerCell(body.op, appliedArgs, bindings)) {
      allowedCollectionHead = body.op;
    }
  }
  const substituted = _substituteBody(
    body, paramIndex, appliedArgs, bindings, argsAreAllScalar,
    allowedCollectionHead);
  if (substituted === null) return null;
  // Preserve the broadcast's source location on the outermost call so
  // diagnostics still point at the user-written site.
  if (bcIR.loc && substituted.kind === 'call' && !substituted.loc) {
    substituted.loc = bcIR.loc;
  }
  return substituted;
}

// =====================================================================
// Axis-stack annotation (P3a; engine-concepts §18.2 / §20.10)
// =====================================================================
//
// `propagateAxisStack` walks each binding's IR and annotates measure-
// op IR nodes with `axisStack` metadata: the outer iteration axes
// their variate carries from enclosing axis-introducing constructs
// (iid / kernel-broadcast / aggregate / value broadcast).
//
// The annotation is PURE METADATA — it doesn't change any IR
// structure or runtime semantics. Today no consumer reads it (fusion
// thread (b) will, when kernel-broadcast fusion lands). The pass
// exists to make the axis context EXPLICIT at the IR layer so the
// fusion work can lift the existing per-cell loops into batched
// primitives uniformly.
//
// **Pass scope (minimum-viable P3a).** Annotates the OUTERMOST
// measure-op IR node of each binding when the binding's RHS matches
// one of three axis-introducing shapes:
//
//   1. `iid(M, n)` — one iid axis of size `n`.
//   2. `broadcast(<head>, args…)` — one broadcast axis whose size
//      comes from the first non-head arg's outer shape (the
//      enforced "all args share leading axis" contract; spec §04).
//      The source label is 'kernel_broadcast' when the head resolves
//      to a kernel-typed binding, 'broadcast' otherwise (value head
//      or unresolved).
//   3. `aggregate(f, [axes…], expr)` — one entry per output axis;
//      `name` set to the axis name, `size` left as `'%dynamic'`
//      pending later refinement that resolves axis lengths via the
//      body's indexings.
//
// **Out of scope (future refinements)**:
//   - Nested annotation: if a binding's RHS is `iid(broadcast(K, …), n)`,
//     today we annotate the top-level `iid` with one entry. A future
//     pass can recurse into the inner `broadcast` and produce the
//     full stack `[{iid, n}, {kernel_broadcast, len}]`.
//   - Inlining through kernel bodies: when fusion (b) lands, the
//     pass extends to propagate axisStack INTO kernel `functionof`
//     bodies at materialise time.
//   - Atom axis: deliberately NOT in IR axisStack (engine-internal
//     concept; materialiser-time prepended).

function _isKernelHead(head: any, bindings: any): boolean {
  if (!head) return false;
  if (head.kind !== 'ref' || head.ns !== 'self') return false;
  if (!bindings || !bindings.get) return false;
  const b = bindings.get(head.name);
  if (!b) return false;
  // Either the binding is explicitly kernel-typed, OR its IR
  // constructs a measure (e.g. `kernelof(...)`). For the minimum-
  // viable pass we recognise only the type-driven case; the dissolver
  // already inlines `functionof` bodies, so a function head wouldn't
  // appear in a kernel-broadcast pattern.
  const t = b.inferredType;
  if (t && t.kind === 'kernel') return true;
  return _irBodyIsMeasureValued(b.ir, bindings);
}

// Structural fallback for `_isKernelHead`: is this binding's IR a
// `functionof` over a measure-valued body — a kernel per §04
// §sec:functionof-measure?
//
// `typeinfer.inferBroadcast` now carries §04's dual, so the spec-legal
// spelling `functionof(broadcast(<Dist>, kw), kw)` types as a KERNEL and the
// type check above answers it. The IR fallback still owns every broadcast the
// rule cannot resolve — an unresolvable head, a keyword that names no
// parameter — using the same broadcast-is-dual rule as
// `analyzer.isMeasureExpr`.
function _irBodyIsMeasureValued(ir: any, bindings: any): boolean {
  if (!ir || ir.kind !== 'call' || ir.op !== 'functionof') return false;
  let body = ir.body;
  if (!body || body.kind !== 'call') return false;
  if (body.op === 'lawof') {
    body = (body.args && body.args[0]) || null;
    if (!body || body.kind !== 'call') return false;
  }
  if (MEASURE_PRODUCING.has(body.op)) return true;
  // §04 "Stochastic broadcast": `broadcast(K, …)` over a distribution or
  // kernel is a measure; over a value function it is an array value.
  if (body.op === 'broadcast') {
    const head = body.args && body.args[0];
    if (!head || head.kind !== 'ref') return false;
    if (!bindings || !bindings.get) return false;
    const hb = bindings.get(head.name);
    if (!hb) return DISTRIBUTIONS.has(head.name);
    return _irBodyIsMeasureValued(hb.ir, bindings);
  }
  return false;
}

function _argSizeIdentifier(arg: any, bindings: any): number | string {
  if (!arg) return '%dynamic';
  if (arg.kind === 'lit') {
    if (typeof arg.value === 'number') return arg.value;
    return '%dynamic';
  }
  if (arg.kind === 'ref' && arg.ns === 'self') {
    // Bindings whose inferred type is array[1] of known size give us
    // the leading dim; otherwise carry the binding name as a symbolic
    // size identifier so consumers can resolve at materialise time.
    if (bindings && bindings.get) {
      const b = bindings.get(arg.name);
      const t = b && b.inferredType;
      if (t && t.kind === 'array' && Array.isArray(t.shape) && t.shape.length >= 1) {
        const d0 = t.shape[0];
        if (typeof d0 === 'number') return d0;
      }
    }
    return arg.name;
  }
  // An array literal (`[a, a]` inside a kernel body) has its length in
  // the IR; another expression may carry its inferred array type.
  if (arg.kind === 'call' && arg.op === 'vector' && Array.isArray(arg.args)) return arg.args.length;
  const t = arg.meta && arg.meta.type;
  if (t && t.kind === 'array' && Array.isArray(t.shape) && typeof t.shape[0] === 'number') return t.shape[0];
  return '%dynamic';
}

// Build the axisStack entry for a single measure-op IR node. Returns
// null if the IR doesn't match a recognised axis-introducing shape.
//
// Recurses into nested measure-op IR: `iid(broadcast(K, args), n)`
// produces the full 2-entry stack [{iid, n}, {kernel_broadcast,
// len(args)}] on the outer iid. The recursion is bounded by IR depth;
// pathological inputs are clamped at MAX_NEST_DEPTH and treated as
// unrecognised (return null) to keep the pass linear-time.
const _AXIS_STACK_MAX_DEPTH = 8;
function _axisStackForIR(ir: any, bindings: any, depth: number = 0): any[] | null {
  if (depth > _AXIS_STACK_MAX_DEPTH) return null;
  if (!ir || ir.kind !== 'call' || !ir.op) return null;
  const args: any[] = ir.args || [];

  if (ir.op === 'iid') {
    // iid(M, n) — second positional is the size (literal or ref).
    if (args.length < 2) return null;
    const n = args[1];
    const size = _argSizeIdentifier(n, bindings);
    const entry = { source: 'iid', size };
    // Descend into the inner measure's IR if it's itself an axis-
    // introducing shape, OR if it's a `self` ref to a binding whose
    // IR has axisStack already populated (the outer dissolveBindings
    // walk runs first; populating ALL bindings, so by the time we
    // get here a referenced inner iid's stack is on the binding's
    // IR). Prepend our entry to the inner stack.
    const innerStack = _innerMeasureStack(args[0], bindings, depth);
    return innerStack ? [entry].concat(innerStack) : [entry];
  }

  if (ir.op === 'broadcast') {
    // broadcast(<head>, args…) or broadcast(<head>, name=arg, …).
    // Head is args[0]; remaining positionals or kwargs are the
    // broadcast args. The outer axis size matches the first non-
    // head arg's leading dim.
    if (args.length < 1) return null;
    const head = args[0];
    let firstArg: any = null;
    if (args.length >= 2) firstArg = args[1];
    else if (ir.kwargs) {
      const keys = Object.keys(ir.kwargs);
      if (keys.length > 0) firstArg = ir.kwargs[keys[0]];
    }
    if (!firstArg) return null;
    const size = _argSizeIdentifier(firstArg, bindings);
    const isKernel = _isKernelHead(head, bindings);
    const source = isKernel ? 'kernel_broadcast' : 'broadcast';
    const entry: any = { source, size };
    if (firstArg.kind === 'ref' && firstArg.ns === 'self') entry.name = firstArg.name;
    // For a kernel-broadcast the per-cell variate carries whatever INNER
    // axes the kernel's reified body introduces (§22.4 nested-recursive):
    // a `kernelof(broadcast(D, …), …)` body adds an inner broadcast axis
    // (groups×subjects, patients×visits); a `kernelof(iid(D, n), …)` body
    // adds the iid axis. Resolve the kernel binding's body and append its
    // stack so the outer binding's axisStack is the FULL parallel-axis
    // ladder [kernel_broadcast K_outer, <inner axes…>]. Bodies with no
    // single inner axis (joint / superpose / scalar dist) contribute
    // nothing. For value-broadcast there's no inner measure — the head is
    // a function producing values — so the entry stands alone.
    const inner = isKernel ? _kernelBodyInnerStack(head, bindings, depth) : null;
    return inner ? [entry].concat(inner) : [entry];
  }

  // Axis-structure-preserving wrappers: their output measure has the
  // SAME axis layout as the inner measure they wrap, so the axisStack
  // is whatever the inner has. Recurse into the inner-measure arg.
  // Without this coverage a binding like
  //   `M = normalize(iid(Normal(0,1), N))`
  //   `M = truncate(iid(Normal(0,1), N), interval(0, inf))`
  //   `M = pushfwd(fn(exp(_)), iid(Normal(0,1), N))`
  // would produce a NULL axisStack — the consumer would fall back to
  // its runtime ladder for no good reason. Listing each preserving op
  // explicitly (rather than a blanket "recurse on first measure arg")
  // keeps the contract auditable: a new wrapper that's NOT preserving
  // (e.g. joint / superpose / kchain — variate shape differs from
  // any single inner's) must opt-in by extension, not by default.
  if (ir.op === 'normalize' || ir.op === 'truncate' || ir.op === 'weighted'
      || ir.op === 'logweighted' || ir.op === 'pushfwd' || ir.op === 'bayesupdate') {
    // Inner-measure position is op-dependent (spec §06):
    //   normalize(M)             — M at arg 0
    //   truncate(M, S)           — M at arg 0, S at arg 1
    //   weighted(w, M)           — M at arg 1
    //   logweighted(g, M)        — M at arg 1
    //   pushfwd(f, M)            — M at arg 1
    //   bayesupdate(L, prior)    — prior at arg 1 (the axis-shape
    //                              source; the likelihood reweights,
    //                              doesn't add axes)
    const innerIdx = (ir.op === 'normalize' || ir.op === 'truncate') ? 0 : 1;
    if (args.length <= innerIdx) return null;
    const inner = args[innerIdx];
    return _innerMeasureStack(inner, bindings, depth);
  }

  if (ir.op === 'aggregate') {
    // aggregate(f, output_axes, body). One axisStack entry per output
    // axis. Axis lengths come from P1's canonical-form annotation
    // (typeinfer-populated `ir.meta.aggregateCanonical.axisLengths`)
    // when present — fills in concrete sizes the previous
    // `%dynamic`-only annotation lacked. Without the annotation
    // (e.g. dissolver-rewritten aggregate not yet re-typeinferred),
    // fall back to `%dynamic`.
    if (args.length < 3) return null;
    const axesIR = args[1];
    if (!axesIR || axesIR.kind !== 'call' || axesIR.op !== 'vector') return null;
    const axes: any[] = axesIR.args || [];
    const canonical = ir.meta && ir.meta.aggregateCanonical;
    const axisLengths = (canonical && canonical.axisLengths) || {};
    const stack: any[] = [];
    for (const ax of axes) {
      if (!ax || ax.kind !== 'axis') return null;
      const len = axisLengths[ax.name];
      const size = typeof len === 'number' ? len : '%dynamic';
      stack.push({ source: 'aggregate', size, name: ax.name });
    }
    return stack.length > 0 ? stack : null;
  }

  return null;
}

// Resolve the inner measure's axisStack for the `iid(M, n)` recursion.
// Handles two shapes:
//   1. M is an inline measure-op IR (e.g. `iid(broadcast(K, …), n)`
//      where the outer iid's first arg is itself an axis-introducing
//      call). Recurse via _axisStackForIR.
//   2. M is a `self` ref to another binding that's already been
//      annotated by an earlier propagateAxisStack iteration (the
//      pass runs to a fixed point). Read the binding's IR axisStack
//      if present.
// Returns null when no inner stack applies — caller treats the outer
// entry as standalone.
function _innerMeasureStack(measureArg: any, bindings: any, depth: number): any[] | null {
  if (!measureArg) return null;
  if (measureArg.kind === 'call') {
    return _axisStackForIR(measureArg, bindings, depth + 1);
  }
  if (measureArg.kind === 'ref' && measureArg.ns === 'self' && bindings && bindings.get) {
    const b = bindings.get(measureArg.name);
    if (b && b.ir && Array.isArray(b.ir.axisStack) && b.ir.axisStack.length > 0) {
      return b.ir.axisStack.slice();
    }
  }
  return null;
}

// Resolve a kernel-broadcast head (a `self` ref to a kernel binding) to
// the axisStack of the measure its reified body produces — the INNER
// axes the per-cell variate carries (§22.4). The kernel binding's IR is
// `functionof(<body>, …)`; post-lift, `<body>` is `lawof(<inner measure>)`
// (the canonical form `detectNestedBroadcastKernelBinding` /
// `detectIid…` consume) or the inner measure directly. Recurse
// `_axisStackForIR` on that inner measure: a `broadcast` body yields the
// inner broadcast axis, an `iid` body the iid axis, and a joint /
// superpose / scalar-dist body yields null (no single inner axis to
// record). Depth-bounded via the shared `_axisStackForIR` cap.
function _kernelBodyInnerStack(head: any, bindings: any, depth: number): any[] | null {
  if (!head || head.kind !== 'ref' || head.ns !== 'self') return null;
  if (!bindings || !bindings.get) return null;
  const b = bindings.get(head.name);
  if (!b || !b.ir || b.ir.kind !== 'call' || b.ir.op !== 'functionof') return null;
  let body = b.ir.body;
  if (!body || body.kind !== 'call') return null;
  if (body.op === 'lawof') body = (body.args && body.args[0]) || null;   // unwrap lawof
  if (!body || body.kind !== 'call') return null;
  return _axisStackForIR(body, bindings, depth + 1);
}

// Compare two axisStack arrays for content equality.
function _axisStacksEqual(a: any[], b: any[]): boolean {
  if (a.length !== b.length) return false;
  for (let i = 0; i < a.length; i++) {
    if (a[i].source !== b[i].source || a[i].size !== b[i].size || a[i].name !== b[i].name) {
      return false;
    }
  }
  return true;
}

// Annotate measure-op IR nodes with axisStack metadata. The pass
// iterates to a fixed point so cross-binding references settle: an
// `iid(M_ref, n)` binding inherits M_ref's axisStack via the inner-
// measure recursion, which requires M_ref's binding to be annotated
// first. Iteration order within a pass is bindings-map order; later
// iterations pick up entries that an earlier iteration produced.
// Annotation attaches as a NEW field on a fresh copy of the IR node
// (no in-place mutation), so other consumers holding references to
// the pre-annotation IR stay unaffected.
function propagateAxisStack(bindings: any): any {
  if (!bindings) return bindings;
  const MAX_ITERS = 5;
  for (let iter = 0; iter < MAX_ITERS; iter++) {
    let changed = false;
    for (const [name, b] of bindings) {
      if (!b || !b.ir) continue;
      const stack = _axisStackForIR(b.ir, bindings);
      if (!stack) continue;
      if (Array.isArray(b.ir.axisStack) && _axisStacksEqual(b.ir.axisStack, stack)) {
        continue;
      }
      const newIR = { ...b.ir, axisStack: stack };
      bindings.set(name, { ...b, ir: newIR });
      changed = true;
    }
    if (!changed) break;
  }
  return bindings;
}

// Walk a bindings map (post-liftInlineSubexpressions output) and
// dissolve each binding's `.ir` field in place. Returns the same map
// for caller convenience. Bindings without a cached IR are left alone.
function dissolveBindings(bindings: any): any {
  if (!bindings) return bindings;
  // Fixed-point iteration: dissolving a leaf anon binding may unlock
  // a parent (e.g. `(A .* B) .+ C` — the outer .+ can only dissolve
  // once `__anon0 = A .* B` has a derivable type). Capped at a small
  // number of iterations; the dissolution rules are monotone so
  // convergence is guaranteed.
  const MAX_ITERS = 5;
  for (let iter = 0; iter < MAX_ITERS; iter++) {
    let changed = false;
    for (const [name, b] of bindings) {
      if (!b || !b.ir) continue;
      const dissolved = dissolveExpr(b.ir, bindings);
      if (dissolved !== b.ir) {
        bindings.set(name, { ...b, ir: dissolved });
        changed = true;
      }
    }
    if (!changed) break;
  }
  // After dissolution settles, annotate measure-op IR nodes with
  // axisStack metadata (P3a). Pure annotation; doesn't affect any
  // runtime semantics.
  propagateAxisStack(bindings);
  return bindings;
}

module.exports = {
  DISSOLVE_SAFE_OPS,
  DISSOLVE_AT_ANY_RANK_OPS,
  DISSOLVE_SCALAR_ONLY_OPS,
  dissolveExpr,
  dissolveBindings,
  propagateAxisStack,
  _tryDissolveSingleOp,
  _tryDissolveAggregate,
  _tryDissolveBroadcastReduction,
  _tryDissolveKernelBroadcast,
  _axisStackForIR,
  _foldShapeCall,
};
