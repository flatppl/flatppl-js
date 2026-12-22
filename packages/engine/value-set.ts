'use strict';

// =====================================================================
// value-set.ts — statically known value sets (spec §03 / §11 valueset
// domain; engine-concepts §17.3)
// =====================================================================
//
// ONE owner for the value-set vocabulary, mirroring flatppl-rust
// `core::ty::ValueSet`. Consumed by typeinfer's valueset inference
// (producer), pir-sexpr's `%meta` emitter (the third slot), and the
// mass pass (`isBounded` drives the Lebesgue/Counting rule). A node's
// value set is the strongest statically known set containing its value
// (for a measure node, its support); the vocabulary is the existing §03
// set vocabulary — no new language. Conservative: the vocabulary is NOT
// intersection-closed, so `UNKNOWN` is always a sound fallback.
//
// Representation: atom sets are plain strings; the parameterised sets
// (`interval` / `stdsimplex` / `ordered` / `zerosum` / `cartpow`) are tagged
// `{vs, …}` objects.
// `DEFERRED` (not yet inferred) and `UNKNOWN` (inferred, no constraint)
// are distinct, per spec §11.

const DEFERRED = 'deferred';
const UNKNOWN = 'unknown';
const REALS = 'reals';
const POSREALS = 'posreals';
const NONNEGREALS = 'nonnegreals';
const UNITINTERVAL = 'unitinterval';
const INTEGERS = 'integers';
const POSINTEGERS = 'posintegers';
const NONNEGINTEGERS = 'nonnegintegers';
const BOOLEANS = 'booleans';
const COMPLEXES = 'complexes';
const RNGSTATES = 'rngstates';
const ANYTHING = 'anything';

function interval(lo: number, hi: number): any { return { vs: 'interval', lo, hi }; }
function stdsimplex(n: any): any { return { vs: 'stdsimplex', n }; }     // n: number | '%dynamic'
// §03 "Ordered vectors": strictly increasing real n-vectors, open in ℝⁿ.
function ordered(n: any): any { return { vs: 'ordered', n }; }
// §03 "Zero-sum vectors": real n-vectors summing to zero, an (n-1)-dim subspace.
function zerosum(n: any): any { return { vs: 'zerosum', n }; }
function cartpow(elem: any, n: any): any { return { vs: 'cartpow', elem, n }; }
// §03: positional products concatenate, named products retain record fields.
function cartprod(elems: any[], names?: string[]): any {
  return names ? { vs: 'cartprod', elems, names } : { vs: 'cartprod', elems };
}

function equal(a: any, b: any): boolean {
  if (a === b) return true;
  if (!a || !b || typeof a === 'string' || typeof b === 'string') return false;
  if (a.vs !== b.vs) return false;
  if (a.vs === 'interval') return a.lo === b.lo && a.hi === b.hi;
  if (a.vs === 'stdsimplex' || a.vs === 'ordered' || a.vs === 'zerosum') return a.n === b.n;
  if (a.vs === 'cartpow') return a.n === b.n && equal(a.elem, b.elem);
  if (a.vs === 'cartprod') {
    return a.elems.length === b.elems.length
      && a.elems.every((e: any, i: number) => a.names?.[i] === b.names?.[i] && equal(e, b.elems[i]));
  }
  return false;
}

// The natural extent of a type: the maximal set its values inhabit
// (spec §11 — a value-typed node's set is at least this). UNKNOWN for
// non-value types (callables, modules, type vars). Mirrors Rust
// `ValueSet::natural_of`.
function naturalOf(t: any): any {
  if (!t || typeof t !== 'object') return UNKNOWN;
  switch (t.kind) {
    case 'scalar':
      return t.prim === 'real' ? REALS
        : t.prim === 'integer' ? INTEGERS
        : t.prim === 'boolean' ? BOOLEANS
        : t.prim === 'complex' ? COMPLEXES : UNKNOWN;
    case 'array': {
      // Nested arrays (vec-of-vec) carry no flat set vocabulary entry;
      // only rank-1 arrays of scalars map to a cartpow.
      if (Array.isArray(t.shape) && t.shape.length === 1) {
        const inner = naturalOf(t.elem);
        return inner === UNKNOWN ? UNKNOWN : cartpow(inner, t.shape[0]);
      }
      return UNKNOWN;
    }
    case 'measure': return naturalOf(t.domain);
    case 'rngstate': return RNGSTATES;
    case 'any': return ANYTHING;
    default: return UNKNOWN;
  }
}

// Is the set bounded? true / false / null (not statically known).
// Drives the Lebesgue/Counting and truncate total-mass rules. Mirrors
// Rust `ValueSet::is_bounded`.
function isBounded(vs: any): boolean | null {
  if (vs === UNITINTERVAL || vs === BOOLEANS) return true;
  if (vs === REALS || vs === POSREALS || vs === NONNEGREALS
    || vs === INTEGERS || vs === POSINTEGERS || vs === NONNEGINTEGERS
    || vs === COMPLEXES) return false;
  if (vs === DEFERRED || vs === UNKNOWN || vs === ANYTHING || vs === RNGSTATES) return null;
  if (vs && vs.vs === 'stdsimplex') return true;
  // `ordered(1)` is all of ℝ; `zerosum(1)` is the single point {[0]}.
  if (vs && (vs.vs === 'ordered' || vs.vs === 'zerosum')) {
    if (vs.n === '%dynamic') return null;
    return vs.vs === 'ordered' ? vs.n === 0 : vs.n <= 1;
  }
  if (vs && vs.vs === 'interval') {
    return Number.isFinite(vs.lo) && Number.isFinite(vs.hi);
  }
  if (vs && vs.vs === 'cartpow') {
    return vs.n === '%dynamic' ? null : isBounded(vs.elem);
  }
  if (vs && vs.vs === 'cartprod') {
    // A product is bounded iff every factor is. One unbounded factor decides
    // false outright; otherwise an unknown factor makes the whole unknown.
    let unknown = false;
    for (const e of vs.elems) {
      const b = isBounded(e);
      if (b === false) return false;
      if (b == null) unknown = true;
    }
    return unknown ? null : true;
  }
  return null;
}

// Conservative subset check: true means `a ⊆ b` is PROVEN; false means
// unproven (NOT disproven). Mirrors Rust `ValueSet::subset_of`.
function subsetOf(a: any, b: any): boolean {
  if (equal(a, b)) return a !== DEFERRED && a !== UNKNOWN;
  if (b === ANYTHING) return a !== DEFERRED && a !== UNKNOWN;
  // Named-set lattice.
  if ((a === POSREALS || a === NONNEGREALS || a === UNITINTERVAL) && b === REALS) return true;
  if ((a === POSREALS || a === UNITINTERVAL) && b === NONNEGREALS) return true;
  if ((a === POSINTEGERS || a === NONNEGINTEGERS) && (b === INTEGERS || b === REALS)) return true;
  if (a === POSINTEGERS && (b === NONNEGINTEGERS || b === POSREALS || b === NONNEGREALS)) return true;
  if (a === NONNEGINTEGERS && b === NONNEGREALS) return true;
  if (a === INTEGERS && b === REALS) return true;
  if (a && a.vs === 'interval') {
    if (b === REALS) return true;
    if (b === NONNEGREALS) return a.lo >= 0.0;
    if (b === POSREALS) return a.lo > 0.0;
    if (b === UNITINTERVAL) return a.lo >= 0.0 && a.hi <= 1.0;
    return false;
  }
  if (a && a.vs === 'stdsimplex' && b && b.vs === 'cartpow') {
    return (a.n === b.n || b.n === '%dynamic') && subsetOf(UNITINTERVAL, b.elem);
  }
  if (a && (a.vs === 'ordered' || a.vs === 'zerosum') && b && b.vs === 'cartpow') {
    return (a.n === b.n || b.n === '%dynamic') && subsetOf(REALS, b.elem);
  }
  if (a && a.vs === 'cartpow' && b && b.vs === 'cartpow') {
    return (a.n === b.n || b.n === '%dynamic') && subsetOf(a.elem, b.elem);
  }
  return false;
}

// Render a real for the `%mass`/valueset slot, matching Rust
// `render_real` (append `.0` to a bare integer-looking value).
function _renderReal(r: number): string {
  if (r === Infinity) return 'inf';
  if (r === -Infinity) return '(neg inf)';
  const s = String(r);
  return (/[.eE]/.test(s) || s.includes('inf') || s.includes('NaN')) ? s : s + '.0';
}
function _renderDim(n: any): string { return n === '%dynamic' ? '%dynamic' : String(n); }

// Render a value set to its `%meta` slot form (a §03 set expression).
function toSexpr(vs: any): string {
  if (vs === undefined || vs === DEFERRED) return '%deferred';
  if (vs === UNKNOWN) return '%unknown';
  if (typeof vs === 'string') return vs;     // the named atom sets
  if (vs.vs === 'stdsimplex') return '(stdsimplex ' + _renderDim(vs.n) + ')';
  if (vs.vs === 'ordered') return '(ordered ' + _renderDim(vs.n) + ')';
  if (vs.vs === 'zerosum') return '(zerosum ' + _renderDim(vs.n) + ')';
  if (vs.vs === 'interval') return '(interval ' + _renderReal(vs.lo) + ' ' + _renderReal(vs.hi) + ')';
  if (vs.vs === 'cartpow') return '(cartpow ' + toSexpr(vs.elem) + ' ' + _renderDim(vs.n) + ')';
  if (vs.vs === 'cartprod') {
    return '(cartprod ' + vs.elems.map((e: any, i: number) =>
      vs.names ? '(%field ' + vs.names[i] + ' ' + toSexpr(e) + ')' : toSexpr(e)).join(' ') + ')';
  }
  return '%unknown';
}

// A predefined set constant name → its ValueSet.
function constSetValueset(name: string): any {
  switch (name) {
    case 'reals': return REALS;
    case 'posreals': return POSREALS;
    case 'nonnegreals': return NONNEGREALS;
    case 'unitinterval': return UNITINTERVAL;
    case 'integers': return INTEGERS;
    case 'posintegers': return POSINTEGERS;
    case 'nonnegintegers': return NONNEGINTEGERS;
    case 'booleans': return BOOLEANS;
    case 'complexes': return COMPLEXES;
    case 'rngstates': return RNGSTATES;
    case 'anything': return ANYTHING;
    default: return UNKNOWN;
  }
}

// A ref hop is following one `S_name` to its RHS. Bounded so a cyclic or
// pathologically chained set binding cannot spin here.
const MAX_SET_REF_HOPS = 32;

// A set EXPRESSION (an `elementof` / `truncate` / reference-measure
// argument) read structurally into a ValueSet. `resolveDim(ir)` →
// number | null resolves a dimension argument (caller supplies a
// const-eval-capable resolver; defaults to literal-only).
// `resolveSetRef(name)` → the IR a self-ref set binding is bound to, so
// `square = cartprod(…)` + `Lebesgue(support = square)` reads as the inline
// spelling does: spec §04 admits a name reference wherever the expression is
// admitted ("Expressions are single or nested calls that bind expressions
// (literal or by name reference) to inputs of callables"). Only a caller with
// a `LoweredModule` in scope can supply it; without it a named set stays
// UNKNOWN, as before. Mirrors Rust `set_expr_valueset` plus its
// `Node::Ref(RefNs::SelfMod)` arm in `crates/infer/src/ops.rs`.
function setExprValueset(
  setIR: any,
  resolveDim?: (ir: any) => any,
  resolveSetRef?: (name: string) => any,
  refHops: number = 0,
  boundValue?: (ir: any) => number | undefined,
): any {
  if (!setIR) return UNKNOWN;
  if (setIR.op === 'let') setIR = require('./let-view.ts').letView(setIR).expand();
  if ((setIR.kind === 'const' || setIR.kind === 'ref') && typeof setIR.name === 'string') {
    const vs = constSetValueset(setIR.name);
    if (vs !== UNKNOWN || !resolveSetRef || refHops >= MAX_SET_REF_HOPS) return vs;
    return setExprValueset(resolveSetRef(setIR.name), resolveDim, resolveSetRef, refHops + 1, boundValue);
  }
  if (setIR.kind !== 'call') return UNKNOWN;
  const args = setIR.args || [];
  switch (setIR.op) {
    case 'interval': {
      const lo = _resolveBound(args[0]) ?? boundValue?.(args[0]);
      const hi = _resolveBound(args[1]) ?? boundValue?.(args[1]);
      return (lo == null || hi == null) ? UNKNOWN : interval(lo, hi);
    }
    case 'stdsimplex': {
      const n = _dim(args[0], resolveDim);
      return stdsimplex(n);
    }
    case 'ordered': return ordered(_dim(args[0], resolveDim));
    case 'zerosum': return zerosum(_dim(args[0], resolveDim));
    case 'cartpow': {
      const elem = setExprValueset(args[0], resolveDim, resolveSetRef, refHops, boundValue);
      if (elem === UNKNOWN) return UNKNOWN;
      return cartpow(elem, _dim(args[1], resolveDim));
    }
    case 'cartprod': {
      // POSITIONAL form only (spec §03 array variate). The keyword form
      // lowers to `fields`, carries a RECORD variate, and has no entry here.
      if (Array.isArray(setIR.fields) && setIR.fields.length > 0) return UNKNOWN;
      if (args.length === 0) return UNKNOWN;
      // Arity 1 keeps the wrapper. §03 makes a member the `cat` of one element
      // per component, and §07 `cat(x)` is `vector(x)` for a scalar, so
      // `cartprod(reals)` is the set of length-1 vectors — not `reals`.
      // Mirrors Rust, which builds `ValueSet::CartProd([S])` unconditionally.
      const elems = args.map((a: any) => setExprValueset(a, resolveDim, resolveSetRef, refHops, boundValue));
      if (elems.some((e: any) => e === UNKNOWN)) return UNKNOWN;
      return cartprod(elems);
    }
    default: return UNKNOWN;
  }
}

function _dim(ir: any, resolveDim?: (ir: any) => any): any {
  if (ir && ir.kind === 'lit' && Number.isInteger(ir.value)) return ir.value;
  if (resolveDim) { const v = resolveDim(ir); if (v != null) return v; }
  return '%dynamic';
}

// Resolve an interval bound to a number (literal, `inf`, `neg(inf)`).
function _resolveBound(ir: any): number | null {
  if (!ir) return null;
  if (ir.kind === 'lit' && typeof ir.value === 'number') return ir.value;
  if (ir.kind === 'const' && ir.name === 'inf') return Infinity;
  if (ir.kind === 'call' && ir.op === 'neg' && ir.args && ir.args.length === 1) {
    const inner = _resolveBound(ir.args[0]);
    return inner == null ? null : -inner;
  }
  return null;
}

// The value set of a scalar literal (spec §11 producer).
function literalValueset(litNode: any): any {
  if (!litNode || litNode.kind !== 'lit') return UNKNOWN;
  const v = litNode.value;
  if (typeof v === 'boolean') return BOOLEANS;
  if (typeof v === 'number') {
    if (Number.isInteger(v) && litNode.numType !== 'real') {
      return v > 0 ? POSINTEGERS : v === 0 ? NONNEGINTEGERS : INTEGERS;
    }
    return interval(v, v);
  }
  return UNKNOWN;
}

// A predefined value constant → its set.
function constValueset(name: string): any {
  if (name === 'pi' || name === 'inf') return POSREALS;
  if (name === 'im') return COMPLEXES;
  return UNKNOWN;
}

module.exports = {
  DEFERRED, UNKNOWN, REALS, POSREALS, NONNEGREALS, UNITINTERVAL,
  INTEGERS, POSINTEGERS, NONNEGINTEGERS, BOOLEANS, COMPLEXES, RNGSTATES, ANYTHING,
  interval, stdsimplex, ordered, zerosum, cartpow, cartprod,
  equal, naturalOf, isBounded, subsetOf, toSexpr,
  constSetValueset, setExprValueset, literalValueset, constValueset,
};
