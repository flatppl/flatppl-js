'use strict';

// =====================================================================
// sampler-eval-batched.ts — batched IR evaluator + ARITH_OPS_N table
// =====================================================================
//
// Extracted from sampler.ts as part of the sampler split
// (engine-concepts §11). Holds the batched evaluator dispatcher
// (evaluateExprN / _evalN / _batchedApproximation / _perAtomFallback),
// the scalar-batched broadcast helpers (broadcast1/2/3, isBatch), the
// ARITH_OPS_N table, the shape-aware mul/add/sub/neg wrappers, and
// the complex-aware batched dispatchers (_cxXxx).
//
// CJS module (mirrors sampler-aggregate.ts) — uses require() to break
// the cycle with sampler.ts on `evaluateExpr`/`resolveConst`/`ARITH_OPS`,
// so the file must NOT use ES export syntax.
//
// Build sequence: sampler.ts defines ARITH_OPS, then calls
// `initARITHOPSN(ARITH_OPS)` (this module) to populate the ARITH_OPS_N
// table. The dispatcher core can be required eagerly — its functions
// only invoke ARITH_OPS_N entries at call time, so the order of
// require → init → first-call is safe.

const valueLib = require('./value.ts');
const valueOps = require('./value-ops.ts');
const opsLib = require('./ops.ts');
const { _isComplex } = require('./sampler-complex.ts');
const _compile = require('./sampler-eval-compile.ts');

// Lazy access to sampler.ts (cycle: this module evaluates IR via the
// single-point evaluator + reads runtime constants from sampler.ts).
// Same non-memoised pattern as sampler-aggregate.ts; Node caches the
// module object so re-`require` is cheap.
function _sampler(): any { return require('./sampler.ts'); }
function evaluateExpr(ir: any, env: any): any {
  return _sampler().evaluateExpr(ir, env);
}
function resolveConst(name: any): any {
  return _sampler()._internal.resolveConst(name);
}

// =====================================================================
// Batched scalar-arithmetic helpers — broadcast1/2/3, isBatch, etc.
// =====================================================================
//
// Polymorphic on Value inputs (engine-concepts §2.1). Each input may
// be a bare JS number/boolean, a bare Float64Array of length N, a
// Value with shape=[] (atom-indep scalar), or a Value with shape=[N]
// (atom-batched scalar).
//
// "Same kind as inputs" output semantics: when ANY input is a Value
// the result is wrapped as a Value (scalar(out) or batchedScalar(out));
// when all inputs are bare primitives the output stays bare. Preserves
// zero-allocation behaviour for single-point evaluation while letting
// Value-aware callers thread shape information through.

const isValueObj = valueLib.isValue;

// Atom-batched-scalar predicate for the per-atom scalar broadcast
// inner loops. Aliases the canonical `valueLib.isAtomBatchedScalar`
// (engine-concepts §2.1) — kept under the local name `isBatch` for
// hot-path readability inside this file. True iff v is a bare
// Float64Array of length N OR a Value with shape=[N].
const isBatch = valueLib.isAtomBatchedScalar;

// Underlying Float64Array for a batched input (either bare or wrapped).
function _batchData(v: any) {
  return v instanceof Float64Array ? v : v.data;
}

// JS-number view of an atom-indep scalar (either bare or shape=[] Value).
// Bare arrays / non-batched arrays return unchanged — the scalar fn
// receives them as-is (legacy behaviour: garbage-in-garbage-out for
// shape mismatches at the scalar layer).
function _scalarVal(v: any) {
  if (isValueObj(v) && v.shape.length === 0) return v.data[0];
  return v;
}

// =====================================================================
// Unified atom-batched scalar broadcast (P8)
// =====================================================================
//
// `broadcastN(fn, args, N)` is the single arity-polymorphic
// atom-batched scalar dispatcher — replaces the fixed-arity
// `broadcast1` / `broadcast2` / `broadcast3` trio. Per the §2.1
// shape contract, each input is one of:
//   - bare number / boolean  → atom-indep scalar
//   - Float64Array of length N → atom-batched scalar (raw)
//   - Value with shape=[]    → atom-indep scalar (wrapped)
//   - Value with shape=[N]   → atom-batched scalar (wrapped)
//   - Value with shape=[N, ...cell] → shaped atom batch, one
//     vector/matrix per atom (an `iid(Normal(0,1), D)` variate, or the
//     vector-atom base a `pushfwd` body is applied to)
//
// Returns:
//   - rank-0 result (no atom-batched input) → number or Value([])
//     depending on wantValue.
//   - rank-1 result (≥1 atom-batched input) → Float64Array(N) or
//     Value([N]) depending on wantValue.
//   - Value([N, ...cell]) when any input is a shaped atom batch — the
//     primitive maps over each atom's cell. Without this the cell
//     operand fell through `isBatch` to a rank-0 read, which returned
//     NaN or a shape-[] result the callers rejected.
//
// **wantValue.** If ANY input is a Value, the output is Value-wrapped
// (per the §2.1 contract — Values propagate; raw types only outputted
// when every input is raw). This is the standing convention across
// broadcast1/2/3 too — preserved here verbatim.
//
// Rank-1/2/3 fast paths are inlined (V8 JIT loves the fixed-arity
// nested form); higher arities take the generic per-atom dispatch.
// `broadcast1/2/3` survive as thin shims for back-compat callers.

// Per-atom cell length of an atom-batched Value whose per-atom slice is
// itself shaped — shape=[N, ...cell], the form `iid(Normal(0,1), D)` and
// the vector-atom pushfwd paths produce. Returns 0 for anything else,
// `isBatch` (shape=[N]) included. Non-allocating: the product replaces
// `atomShape(v, N)`'s `.slice()`.
function _cellLen(v: any, N: any) {
  if (!isValueObj(v)) return 0;
  const s = v.shape;
  if (s.length < 2 || s[0] !== N) return 0;
  if (typeof v.outerRank === 'number' && v.outerRank < 1) return 0;
  let n = s[1];
  for (let i = 2; i < s.length; i++) n *= s[i];
  return n;
}

// First shaped atom-batch operand in `args`, or null. Only a Value of
// rank ≥ 2 can be one, so the scan costs a length compare per argument
// and confirms the survivor through `_cellLen` — cheap enough to sit
// ahead of the scalar dispatch on every call.
function _cellArg(args: any[], N: any) {
  for (let i = 0; i < args.length; i++) {
    const v = args[i];
    if (isValueObj(v) && v.shape.length > 1 && _cellLen(v, N) !== 0) return v;
  }
  return null;
}

// Axis-by-axis equality of two per-atom cell shapes (the tail after the
// leading N axis). `_cellLen` alone is a product, so [2,3] and [3,2] both
// give 6 and an equal-count check lets them through — a §04 "same number
// of axes … same size" violation that silently pairs cells flat-index-wise
// instead of refusing (B2). Rank must match too: [6] and [2,3] have equal
// products but are not the same shape.
function _sameCellShape(a: any[], b: any[]) {
  if (a.length !== b.length) return false;
  for (let i = 0; i < a.length; i++) if (a[i] !== b[i]) return false;
  return true;
}

// Map a scalar primitive over the CELLS of a shaped atom batch:
// shape=[N, ...cell] in, shape=[N, ...cell] out. Each operand is read
// at its own granularity — a same-cell-shaped batch per cell entry, an
// atom-batched scalar once per atom (constant across that atom's cell),
// a rank-0 Value or bare number once. Arity-generic: an elementwise body
// over a vector variate is the cold path next to the shape-aware
// value-ops kernels, so it does not earn a fixed-arity unroll.
//
// The result is always a Value — a cell shape cannot ride on a bare
// Float64Array — so `wantValue` does not apply here.
function _broadcastCells(fn: any, args: any[], N: any, cell: any) {
  const cellLen = _cellLen(cell, N);
  const cellShape = cell.shape.slice(1);
  const ar = args.length;
  // Per-operand read plan: 2 = cell batch, 1 = atom-batched scalar,
  // 0 = constant. Kept as a flat array so the inner loop indexes it
  // without a per-entry type test.
  const kind = new Array(ar);
  const datas: any[] = new Array(ar);
  const consts: any[] = new Array(ar);
  for (let k = 0; k < ar; k++) {
    const v = args[k];
    const vCell = _cellLen(v, N);
    if (vCell !== 0) {
      if (!_sameCellShape(v.shape.slice(1), cellShape)) {
        throw new Error('broadcastN: per-atom cell shape ['
          + v.shape.slice(1).join(',') + '] does not match ['
          + cellShape.join(',') + '] with N=' + N);
      }
      kind[k] = 2; datas[k] = v.data;
    } else if (isBatch(v, N)) {
      kind[k] = 1; datas[k] = _batchData(v);
    } else {
      kind[k] = 0; consts[k] = _scalarVal(v);
    }
  }
  const out = new Float64Array(N * cellLen);
  const slot: any[] = new Array(ar);
  for (let k = 0; k < ar; k++) if (kind[k] === 0) slot[k] = consts[k];
  for (let atom = 0; atom < N; atom++) {
    const base = atom * cellLen;
    for (let k = 0; k < ar; k++) if (kind[k] === 1) slot[k] = datas[k][atom];
    for (let i = 0; i < cellLen; i++) {
      for (let k = 0; k < ar; k++) {
        if (kind[k] === 2) slot[k] = datas[k][base + i];
      }
      out[base + i] = +fn(...slot);
    }
  }
  return valueLib.withShape(out, cell.shape.slice());
}

// Pre-dispatch on the operand ranks, then hand off. Kept to this shape
// deliberately: `_broadcastScalarN` below carries the per-element hot
// loops, and folding the cell branch into it cost a uniform ~5% per
// element on every arity (bench/broadcastn-bench.ts) by perturbing how
// those loops optimise. A tiny dispatcher leaves them byte-identical.
function broadcastN(fn: any, args: any[], N: any) {
  const cell = _cellArg(args, N);
  if (cell !== null) return _broadcastCells(fn, args, N, cell);
  return _broadcastScalarN(fn, args, N);
}

function _anyValueArr(args: any[]): boolean {
  for (let i = 0; i < args.length; i++) {
    if (isValueObj(args[i])) return true;
  }
  return false;
}

function _broadcastScalarN(fn: any, args: any[], N: any) {
  const ar = args.length;
  // Fast paths for arity 1/2/3 — V8 JITs the fixed-arity form much
  // better than the generic loop. The runtime hits these almost
  // exclusively (the highest declared scalar-primitive arity today
  // is 3, for `ifelse`).
  if (ar === 1) {
    const a = args[0];
    const wantValue = _anyValueArr(args);
    if (!isBatch(a, N)) {
      const r = fn(_scalarVal(a));
      return wantValue ? valueLib.scalar(r) : r;
    }
    const ad = _batchData(a);
    const out = new Float64Array(N);
    for (let i = 0; i < N; i++) out[i] = +fn(ad[i]);
    return wantValue ? valueLib.batchedScalar(out) : out;
  }
  if (ar === 2) {
    const a = args[0], b = args[1];
    const aB = isBatch(a, N), bB = isBatch(b, N);
    const wantValue = _anyValueArr(args);
    if (!aB && !bB) {
      const r = fn(_scalarVal(a), _scalarVal(b));
      return wantValue ? valueLib.scalar(r) : r;
    }
    const out = new Float64Array(N);
    if (aB && bB) {
      const ad = _batchData(a), bd = _batchData(b);
      for (let i = 0; i < N; i++) out[i] = +fn(ad[i], bd[i]);
    } else if (aB) {
      const ad = _batchData(a), bs = _scalarVal(b);
      for (let i = 0; i < N; i++) out[i] = +fn(ad[i], bs);
    } else {
      const as = _scalarVal(a), bd = _batchData(b);
      for (let i = 0; i < N; i++) out[i] = +fn(as, bd[i]);
    }
    return wantValue ? valueLib.batchedScalar(out) : out;
  }
  if (ar === 3) {
    const a = args[0], b = args[1], c = args[2];
    const aB = isBatch(a, N), bB = isBatch(b, N), cB = isBatch(c, N);
    const wantValue = _anyValueArr(args);
    if (!aB && !bB && !cB) {
      const r = fn(_scalarVal(a), _scalarVal(b), _scalarVal(c));
      return wantValue ? valueLib.scalar(r) : r;
    }
    const ad = aB ? _batchData(a) : null;
    const bd = bB ? _batchData(b) : null;
    const cd = cB ? _batchData(c) : null;
    const as = aB ? null : _scalarVal(a);
    const bs = bB ? null : _scalarVal(b);
    const cs = cB ? null : _scalarVal(c);
    const out = new Float64Array(N);
    for (let i = 0; i < N; i++) {
      out[i] = +fn(aB ? ad[i] : as, bB ? bd[i] : bs, cB ? cd[i] : cs);
    }
    return wantValue ? valueLib.batchedScalar(out) : out;
  }
  // Generic arity: pre-extract per-arg data/scalar, run a per-atom
  // loop. The generic path's per-atom callback overhead is real but
  // arity > 3 is rare — no declared scalar primitive uses it today.
  const wantValue = _anyValueArr(args);
  const flags = new Array(ar);
  const datas: any[] = new Array(ar);
  const scalars: any[] = new Array(ar);
  let anyBatched = false;
  for (let k = 0; k < ar; k++) {
    flags[k] = isBatch(args[k], N);
    if (flags[k]) { datas[k] = _batchData(args[k]); anyBatched = true; }
    else { scalars[k] = _scalarVal(args[k]); }
  }
  if (!anyBatched) {
    const r = fn(...scalars);
    return wantValue ? valueLib.scalar(r) : r;
  }
  const out = new Float64Array(N);
  const slot: any[] = new Array(ar);
  for (let i = 0; i < N; i++) {
    for (let k = 0; k < ar; k++) {
      slot[k] = flags[k] ? datas[k][i] : scalars[k];
    }
    out[i] = +fn(...slot);
  }
  return wantValue ? valueLib.batchedScalar(out) : out;
}

// Per-op element loops over the plain scalar ops (SCALAR_OPS). The shared
// loops above call ~60 different ops through one call site, so none of them
// inlines. Each kernel here is a separate generated function for one op and
// one batched-operand mask. It splices the op's body in where SCALAR_INLINE
// has one, and otherwise keeps a monomorphic call to the op.
//
// Taken only when every operand is plain: a batched operand is a real typed
// array (bare, or the data of a non-complex Value of shape [N]) and every
// other operand is a number or boolean. Then each element the op sees is a
// number or a boolean, where SCALAR_OPS equals ARITH_OPS bit for bit
// (test/fused-loop-scalar-ops.test.ts). Anything else returns null and the
// caller keeps the ARITH_OPS loop.
type ScalarKernel = { op: string; loops: any[] };

// A host whose CSP forbids string compilation (the VS Code webview and its
// blob worker) throws EvalError from `new Function`. The kernels are then
// off for the session and every op keeps the ARITH_OPS loop.
let _NO_CODEGEN = false;
const _KERNELS: ScalarKernel[] = [];

// Default ON. Off reverts every op to the ARITH_OPS loop (perf baselines).
// Turning them on also forgets generated loops and a recorded EvalError.
let _SCALAR_KERNELS = true;
function _setScalarKernels(on: boolean) {
  _SCALAR_KERNELS = !!on;
  if (_SCALAR_KERNELS) {
    _NO_CODEGEN = false;
    for (const k of _KERNELS) k.loops.length = 0;
  }
}

function _scalarKernel(op: string): ScalarKernel {
  const k = { op, loops: [] };
  _KERNELS.push(k);
  return k;
}

function _kernelLoop(op: string, arity: number, mask: number) {
  const arg = (k: number) => ((mask >> k) & 1 ? 'd' + k + '[i]' : 's' + k);
  const body = _compile._scalarSource(op, Array.from({ length: arity }, (_, k) => arg(k)), 'OPS');
  // eslint-disable-next-line no-new-func
  return new Function('OPS', 'd0', 'd1', 'd2', 's0', 's1', 's2', 'out', 'N',
    'for(let i=0;i<N;i++){out[i]=+(' + body + ');}return out;');
}

function _plainScalarN(kernel: ScalarKernel, args: any[], N: any) {
  const ar = args.length;
  if (_NO_CODEGEN || ar < 1 || ar > 3) return null;
  const d: any[] = [null, null, null], sv: any[] = [0, 0, 0];
  let mask = 0;
  for (let k = 0; k < ar; k++) {
    const v = args[k];
    if (isBatch(v, N)) {
      if (isValueObj(v) && (v.im !== undefined || v.dtype === 'complex')) return null;
      const data = _batchData(v);
      if (!data || data.BYTES_PER_ELEMENT === undefined) return null;
      d[k] = data; mask |= 1 << k;
    } else {
      const x = _scalarVal(v);
      if (typeof x !== 'number' && typeof x !== 'boolean') return null;
      sv[k] = x;
    }
  }
  if (mask === 0) return null;   // no batch: the single call stays with ARITH_OPS
  const slot = (ar - 1) * 8 + mask;
  let loop = kernel.loops[slot];
  if (!loop) {
    try {
      loop = kernel.loops[slot] = _kernelLoop(kernel.op, ar, mask);
    } catch (e) {
      // The generated source is fixed, so only a CSP EvalError can reach here.
      /* c8 ignore next */
      if (!(e instanceof EvalError)) throw e;
      _NO_CODEGEN = true;
      return null;
    }
  }
  const out = loop(_compile.SCALAR_OPS, d[0], d[1], d[2], sv[0], sv[1], sv[2], new Float64Array(N), N);
  return _anyValueArr(args) ? valueLib.batchedScalar(out) : out;
}

// Thin shims — broadcast1/2/3 delegate to broadcastN. Kept for any
// external caller that imports them directly; internal call sites
// (the `initARITHOPSN` initialiser below) call broadcastN directly.
function broadcast1(fn: any, a: any, N: any) {
  return broadcastN(fn, [a], N);
}
function broadcast2(fn: any, a: any, b: any, N: any) {
  return broadcastN(fn, [a, b], N);
}
function broadcast3(fn: any, a: any, b: any, c: any, N: any) {
  return broadcastN(fn, [a, b, c], N);
}

// =====================================================================
// Scalar-primitive arity table — drives ARITH_OPS_N construction
// =====================================================================
// The elementwise scalar-primitive arities — ONE source of truth in
// `ops.ts` (engine-concepts §18); complex prims (complex/real/imag/conj/
// cis) are added to ARITH_OPS_N separately below, so this is the REAL
// subset. (`divide` is the spec §07 function-form of `/`, same scalar
// semantics as `div`, on the batched-broadcast path; without an entry an
// op falls to the slow per-atom fallback.)
const _SCALAR_PRIM_ARITY: Record<string, number> =
  require('./ops.ts').REAL_SCALAR_PRIM_ARITY;

// =====================================================================
// ARITH_OPS_N table — populated by initARITHOPSN(ARITH_OPS)
// =====================================================================
//
// The table object is created here as an empty {} so consumers can
// hold a stable reference (the dispatcher closes over it). Entries are
// installed at sampler.ts module-load via `initARITHOPSN` once ARITH_OPS
// is fully defined.
const ARITH_OPS_N: any = {};

// Shape-aware mul / add / sub / neg take precedence over the
// broadcast{1,2}-based dispatch when any operand carries an intrinsic
// vector/matrix shape (Value with rank ≥ 1 whose leading dim isn't the
// atom count). Bare scalars and batched scalars (shape=[N]) stay on
// the scalar broadcast path.
//
// Built on the P3 canonical predicate `value.isAtomBatched(v, N)` so
// the "atom-batched scalar (shape=[N])" carve-out shares one source
// of truth with every other consumer of the §2.1 contract. A Value
// is shape-aware iff: it's a Value, rank >= 1, AND NOT a rank-1
// batched scalar. (atomShape([N], N) === [] — empty inner shape — is
// the batched-scalar case to skip.)
function _shapeAwareCandidate(v: any, N: any) {
  if (!valueLib.isValue(v)) return false;
  if (v.shape.length === 0) return false;
  // Atom-batched scalar (shape=[N]) — inner shape is []; route
  // through the scalar broadcast path, not value-ops.
  const inner = valueLib.atomShape(v, N);
  if (inner && inner.length === 0) return false;
  return true;
}

function _wrapShapeAwareBinopN(opName: any, opNameN: any) {
  const fallback = ARITH_OPS_N[opName];
  return (args: any, N: any) => {
    const a = args[0], b = args[1];
    if (_shapeAwareCandidate(a, N) || _shapeAwareCandidate(b, N)) {
      return valueOps[opNameN](valueLib.asValue(a), valueLib.asValue(b), N);
    }
    return fallback(args, N);
  };
}

// =====================================================================
// Complex batched broadcast (planar re/im, shape=[] or shape=[N])
// =====================================================================
//
// broadcast{1,2,3} coerce per-atom results with `+fn(...)`, which turns
// a complex {re, im} into NaN. Complex *shape-rich* values (shape=[N,k]
// per-atom vectors/matrices) already route through the shape-aware
// value-ops path (complex-aware since chunk 2). The remaining gap is:
//
//   - complex *batched scalars* (shape=[N] of one complex per atom), and
//   - the complex constructors / accessors (complex / real / imag /
//     conj / cis) which never had ARITH_OPS_N entries at all (atom-
//     dependent complex previously threw, per TODO §03).
//
// _cxBroadcast runs the EXISTING scalar ARITH_OPS primitive per atom
// (those already dispatch on {re, im}) and writes into two parallel
// Float64Arrays — the planar layout makes the batched form a pure
// re-pack of the scalar op, exactly as the design intends. Each arg is
// presented to the primitive in its natural scalar form (a JS number
// for real inputs, a {re, im} object for complex), identical to the
// atom-indep evaluateExpr path — so the primitives need no batched
// variant. Result type is detected from the primitive's output
// (number ⇒ real Value, {re, im} ⇒ complex Value).

// Does the complex path apply? True if any arg is complex (scalar
// {re, im} or a complex Value). Constructors (complex / cis) force the
// complex path explicitly at their registration site, since their
// inputs are real but the output is complex.
function _cxInPlay(args: any) {
  for (let i = 0; i < args.length; i++) {
    const v = args[i];
    if (_isComplex(v) || valueLib.isComplexValue(v)) return true;
  }
  return false;
}

// Per-arg accessor: returns a function i → (number | {re, im}) plus an
// `atomBatched` flag. Mirrors isBatch/_scalarVal/_batchData but is
// complex-aware and rejects shape-rich complex (handled elsewhere).
// Atom-batched-scalar dispatch routes through the canonical
// `valueLib.isAtomBatchedScalar` predicate (engine-concepts §2.1).
function _cxArgAccessor(v: any, N: any) {
  if (_isComplex(v)) return { batched: false, at: () => v };
  if (valueLib.isComplexValue(v)) {
    if (v.shape.length === 0) {
      const c = valueLib.readComplex(v);
      const z = { re: c.re[0], im: c.im[0] };
      return { batched: false, at: () => z };
    }
    if (valueLib.isAtomBatchedScalar(v, N)) {
      const c = valueLib.readComplex(v);   // resolves conj once
      return { batched: true, at: (i: any) => ({ re: c.re[i], im: c.im[i] }) };
    }
    // Shape-rich complex is handled by _cxElementwise before any
    // accessor is built; reaching here would be a dispatch bug.
    throw new Error(
      '_cxArgAccessor: shape-rich complex Value (shape=[' +
      v.shape.join(',') + ']) must be routed through _cxElementwise');
  }
  if (valueLib.isValue(v)) {
    if (v.shape.length === 0) { const s = v.data[0]; return { batched: false, at: () => s }; }
    if (valueLib.isAtomBatchedScalar(v, N)) {
      const d = v.data; return { batched: true, at: (i: any) => d[i] };
    }
    const s0 = v.data[0]; return { batched: false, at: () => s0 };
  }
  if (valueLib.isAtomBatchedScalar(v, N)) {
    return { batched: true, at: (i: any) => v[i] };
  }
  const s = (typeof v === 'boolean') ? (v ? 1 : 0) : +v;
  return { batched: false, at: () => s };
}

// Shape-rich complex/real elementwise: applies the scalar primitive to
// every element of a per-atom vector/matrix (shape=[N, k…] or an
// atom-indep vector shape=[k>1]). Used for complex unary ops (abs2 /
// exp / log / sqrt / real / imag / conj / cis / pos) and the complex
// constructor over real vectors — the "free reshaping" ops that
// shouldn't be limited to scalars. Scalar args broadcast (length-1
// buffers); the governing shape-rich arg's swapped (transpose) bit is
// preserved (readComplex already folded conj, so the result is a pure
// transpose view, never a residual adjoint).
//
// Note: binary add/sub/mul over shape-rich complex never reach here —
// their wrapper routes shape-rich operands to the complex-aware
// value-ops path first. This covers the unary / constructor / scalar-
// op-over-vector cases that the value-ops shape dispatch doesn't.
function _cxRichArgGetter(v: any) {
  if (_isComplex(v)) return () => v;
  if (valueLib.isComplexValue(v)) {
    const c = valueLib.readComplex(v);
    if (c.re.length === 1) { const z = { re: c.re[0], im: c.im[0] }; return () => z; }
    return (i: any) => ({ re: c.re[i], im: c.im[i] });
  }
  if (valueLib.isValue(v)) {
    if (v.data.length === 1) { const s = v.data[0]; return () => s; }
    const d = v.data; return (i: any) => d[i];
  }
  if (v instanceof Float64Array) {
    if (v.length === 1) { const s = v[0]; return () => s; }
    return (i: any) => v[i];
  }
  const s = (typeof v === 'boolean') ? (v ? 1 : 0) : +v;
  return () => s;
}

function _cxElementwise(fn: any, args: any, shape: any, swapped: any) {
  let M = 1;
  for (let d = 0; d < shape.length; d++) M *= shape[d];
  const get = args.map(_cxRichArgGetter);
  const callArgs = new Array(args.length);
  const re = new Float64Array(M);
  let im: Float64Array | null = null;
  for (let i = 0; i < M; i++) {
    for (let k = 0; k < get.length; k++) callArgs[k] = get[k](i);
    const r = fn.apply(null, callArgs);
    if (_isComplex(r)) {
      if (im === null) im = new Float64Array(M);
      re[i] = r.re; im[i] = r.im;
    } else {
      re[i] = +r;
    }
  }
  let out;
  if (im === null) out = { shape: shape.slice(), data: re };
  else out = valueLib.complexValue(re, im, shape);
  if (swapped) out.t = 'T';
  return out;
}

// Is `v` a shape-rich Value for the complex path — a per-atom
// vector/matrix (rank ≥ 2) or an atom-indep vector (rank 1, length ≠ N
// and > 1)? Batched scalars (shape=[N]) and scalars are NOT rich.
function _cxIsRich(v: any, N: any) {
  if (!valueLib.isValue(v)) return false;
  const r = v.shape.length;
  if (r === 0) return false;
  if (r === 1) return v.shape[0] !== N && v.shape[0] > 1;
  return true;
}

function _cxBroadcast(fn: any, args: any, N: any) {
  // Shape-rich elementwise (per-atom vectors/matrices, atom-indep
  // vectors). The first rich arg governs the output shape + swapped
  // bit; remaining shape-rich args must match its element count.
  let richShape = null, richSwapped = false;
  for (let k = 0; k < args.length; k++) {
    if (_cxIsRich(args[k], N)) {
      richShape = args[k].shape;
      richSwapped = valueLib.isTransposeView(args[k]);
      break;
    }
  }
  if (richShape) return _cxElementwise(fn, args, richShape, richSwapped);

  const accs = new Array(args.length);
  let anyBatched = false;
  for (let k = 0; k < args.length; k++) {
    accs[k] = _cxArgAccessor(args[k], N);
    if (accs[k].batched) anyBatched = true;
  }
  if (!anyBatched) {
    const r = fn.apply(null, accs.map((a) => a.at(0)));
    return _isComplex(r)
      ? valueLib.complexValue([r.re], [r.im], [])
      : valueLib.scalar(+r);
  }
  const re = new Float64Array(N);
  let im: Float64Array | null = null;                       // allocated lazily on first complex
  const callArgs = new Array(args.length);
  for (let i = 0; i < N; i++) {
    for (let k = 0; k < accs.length; k++) callArgs[k] = accs[k].at(i);
    const r = fn.apply(null, callArgs);
    if (_isComplex(r)) {
      if (im === null) im = new Float64Array(N);
      re[i] = r.re; im[i] = r.im;
    } else {
      re[i] = +r;
    }
  }
  return im === null
    ? valueLib.batchedScalar(re)
    : valueLib.complexValue(re, im, [N]);
}

// Rewire complex-relevant arithmetic ops to take the complex path when
// complex is in play; otherwise keep the zero-alloc real Float64Array
// broadcast. add/sub/mul/neg already have a shape-aware wrapper (which
// handles complex shape-rich via value-ops); we only need to redirect
// their *scalar* fallback (non-shape-rich) to _cxBroadcast.
function _cxOrRealShapeAware(opName: any, ARITH_OPS: any) {
  const realEntry = ARITH_OPS_N[opName];
  const prim = ARITH_OPS[opName];
  return (args: any, N: any) => {
    for (let i = 0; i < args.length; i++) {
      if (_shapeAwareCandidate(args[i], N)) return realEntry(args, N);
    }
    return _cxInPlay(args) ? _cxBroadcast(prim, args, N) : realEntry(args, N);
  };
}

// Pass each complex input intact to the single-point primitive.
// Real inputs keep their fast path.
function _cxOrReal(opName: any, ARITH_OPS: any) {
  const realEntry = ARITH_OPS_N[opName];
  const prim = ARITH_OPS[opName];
  return (args: any, N: any) => _cxInPlay(args)
    ? _cxBroadcast(prim, args, N)
    : realEntry(args, N);
}

// One-shot ARITH_OPS_N construction, invoked by sampler.ts once
// ARITH_OPS is fully defined. After this returns, every dispatch path
// (single ARITH_OPS_N[op](args, N)) is wired and frozen.
function initARITHOPSN(ARITH_OPS: any) {
  for (const op of Object.keys(_SCALAR_PRIM_ARITY)) {
    const arity = (_SCALAR_PRIM_ARITY as any)[op];
    const fn = (ARITH_OPS as any)[op];
    if (typeof fn !== 'function') {
      throw new Error(`ARITH_OPS_N: scalar primitive '${op}' has no ARITH_OPS entry`);
    }
    // P8: unified `broadcastN` replaces the fixed-arity `broadcast1/
    // 2/3` dispatchers. Arity is still validated for early error.
    if (arity < 1 || arity > 3) {
      throw new Error(`ARITH_OPS_N: unsupported arity ${arity} for '${op}' `
        + `(scalar primitive arity must be 1, 2, or 3 today)`);
    }
    const kernel = _scalarKernel(op);
    ARITH_OPS_N[op] = (args: any, N: any) =>
      (_SCALAR_KERNELS ? _plainScalarN(kernel, args, N) : null) ?? broadcastN(fn, args, N);
  }

  // Shape-aware mul / add / sub / neg.
  ARITH_OPS_N.mul = _wrapShapeAwareBinopN('mul', 'mulN');
  ARITH_OPS_N.add = _wrapShapeAwareBinopN('add', 'addN');
  ARITH_OPS_N.sub = _wrapShapeAwareBinopN('sub', 'subN');
  const _negBroadcast = ARITH_OPS_N.neg;
  ARITH_OPS_N.neg = (args: any, N: any) => {
    const a = args[0];
    if (_shapeAwareCandidate(a, N)) return valueOps.negN(valueLib.asValue(a), N);
    return _negBroadcast(args, N);
  };

  // Complex-aware wrappers.
  for (const op of ['add', 'sub', 'mul', 'neg']) {
    if (ARITH_OPS_N[op]) ARITH_OPS_N[op] = _cxOrRealShapeAware(op, ARITH_OPS);
  }
  for (const op of ['div', 'divide', 'pos', 'pow', 'abs', 'abs2', ...opsLib.COMPLEX_VALUED_OPS]) {
    if (ARITH_OPS_N[op]) ARITH_OPS_N[op] = _cxOrReal(op, ARITH_OPS);
  }
  // complex / real / imag / conj / cis had no ARITH_OPS_N entry (atom-
  // dependent complex previously threw). Route them unconditionally
  // through _cxBroadcast: degrades to a real Value when inputs and
  // output are real (e.g. conj / real on real data), and produces a
  // complex Value for the constructors (complex / cis) and for complex
  // inputs. Arity is taken from the IR args length at call time. The op
  // list is the canonical complex-prim set (ops.ts, §18 one source).
  for (const op of Object.keys(require('./ops.ts').COMPLEX_SCALAR_PRIMS)) {
    const prim = (ARITH_OPS as any)[op];
    ARITH_OPS_N[op] = (args: any, N: any) => _cxBroadcast(prim, args, N);
  }

  // A record operand (a step input of unknown type fed a record) is refused, not evaluated to NaN.
  for (const op of ['add', 'sub', 'mul', 'div', 'divide', 'mod', 'neg', 'pos', 'pow']) {
    const entry = ARITH_OPS_N[op];
    if (typeof entry !== 'function') continue;
    ARITH_OPS_N[op] = (args: any, N: any) => {
      const sampler = require('./sampler.ts');
      for (let i = 0; i < args.length; i++) {
        // An atom-batched record is one record per atom.
        const arg = Array.isArray(args[i]) && args[i].length > 0 ? args[i][0] : args[i];
        if (sampler.isRecordOperand(arg)) {
          sampler.refuseRecordOperand(op, args.length === 1 ? 'the operand'
            : (i === 0 ? 'the first operand' : 'the second operand'), arg);
        }
      }
      return entry(args, N);
    };
  }

  // The fused-loop compiler folds atom-independent subtrees with the
  // single-point evaluator; its scalar ops are its own (SCALAR_OPS).
  _compile.initCompiler({ evaluateExpr, resolveConst });
}

// =====================================================================
// Dispatcher core — evaluateExprN / _evalN / _batchedApproximation /
// _perAtomFallback. The batched IR walker.
// =====================================================================
//
//   refArrays: { name → Float64Array(count) } per-atom value overrides.
//              May be null/empty.
//   baseEnv:   atom-independent env (session env + lifted fixed-phase).
//   opts.overlay: { name → scalar } that wins over BOTH refArrays and
//                 baseEnv at every leaf — used by density.js for
//                 env-threading from consumed observation fields.
//
// Env-precedence at refs (highest first): overlay > refArrays > baseEnv.
//
// _evalN call-dispatch order:
//   1. scalar arith ops → ARITH_OPS_N (batched broadcast);
//   2. polynomial / bernstein / stepwise → _batchedApproximation
//      (when x batches; else falls through);
//   3. aggregate → _tryBatchedAggregatePatterns, then the generic
//      `_evalAggregateBroadcastReduceN`;
//   4. declared fixed-rank OpDecls with a `batched` slot →
//      `ops.dispatch(op, args, { atomN: N })` (atom-aware variants);
//   5. residue (undeclared ops, kwargs calls, variadic / higher-order)
//      → `_perAtomFallback`, which one-shots atom-indep subtrees and
//      per-atom-loops the rest via the single-point `evaluateExpr`.

// Default ON; FLATPPL_NO_EVALN_COMPILE=1 forces the interpreter (kill
// switch for debugging a suspected codegen divergence in the field).
let _COMPILE_EVALN = !(typeof process !== 'undefined' && process.env
  && process.env.FLATPPL_NO_EVALN_COMPILE === '1');
function _setCompileEvalN(on: boolean) { _COMPILE_EVALN = !!on; }

// Fast path lives in sampler-eval-compile.ts (fused-loop codegen).
// It is a pure accelerator: bit-identical to _evalN below, which
// remains the source of truth and the fallback for ineligible IR.
function evaluateExprN(ir: any, refArrays: any, count: any, baseEnv: any, opts: any) {
  const N = count | 0;
  if (N <= 0) throw new Error('evaluateExprN: count must be positive');
  const overlay = (opts && opts.overlay) || null;
  // Fused-loop fast path: compile the whole IR to a single pass. The
  // compiler returns null (ineligible) or runPlan returns null (runtime
  // precondition failed) → fall through to the node-by-node interpreter,
  // which is the source of truth. A throw in codegen is contained here.
  if (_COMPILE_EVALN && ir && ir.kind === 'call') {
    // perAtom = refArrays keys MINUS any overlay key (overlay wins over
    // refArrays, so an overlaid name is atom-independent for this call).
    const perAtom = new Set<string>(refArrays ? Object.keys(refArrays) : []);
    if (overlay) for (const k of Object.keys(overlay)) perAtom.delete(k);
    if (perAtom.size > 0) {
      try {
        const plan = _compilePlanCached(ir, perAtom);
        if (plan) {
          const out = _compile.runPlan(plan, refArrays, baseEnv || {}, overlay, N);
          // A scalar broadcast packs its per-atom rank-zero Values as a Value.
          if (out !== null) return plan.broadcast ? valueLib.batchedScalar(out) : out;
        }
      } catch (_e) { /* fall through to interpreter */ }
    }
  }
  return _evalN(ir, refArrays || null, N, baseEnv || {}, overlay);
}

// Per-IR plan cache. Keyed by IR object identity (the MC sweep reuses
// one inverse/ladj IR across all points) then by the sorted per-atom
// name set (so a different ref layout recompiles rather than misfires).
const _PLAN_CACHE = new WeakMap<object, Map<string, any>>();
function _compilePlanCached(ir: any, perAtom: Set<string>): any {
  let byKey = _PLAN_CACHE.get(ir);
  if (!byKey) { byKey = new Map(); _PLAN_CACHE.set(ir, byKey); }
  const key = Array.from(perAtom).sort().join(' ');
  if (byKey.has(key)) return byKey.get(key);
  const plan = _compile.compilePlan(ir, perAtom);   // Plan | null
  byKey.set(key, plan);
  return plan;
}

// Evaluate `let` assigns once over the batch, in order. One that reads a
// per-atom value is evaluated batched and joins refArrays; any other is one
// value for every atom, evaluated once by the scalar interpreter (as
// _perAtomFallback does), and joins the overlay. A later name shadows an
// earlier.
function _letScopeN(assigns: any[], refArrays: any, N: any, baseEnv: any, overlay: any) {
  const refs: any = Object.assign({}, refArrays);
  const over: any = Object.assign({}, overlay);
  for (const a of assigns || []) {
    if (_touchesAtomRef(a.value, refs, over)) {
      refs[a.name] = _evalN(a.value, refs, N, baseEnv, over);
      delete over[a.name];
    } else {
      over[a.name] = evaluateExpr(a.value, Object.assign(Object.create(baseEnv ?? null), over));
      delete refs[a.name];
    }
  }
  return { refs, over };
}

// A record-valued IR, with any leading `let`s, as one batched result per
// field. The lets are evaluated once and every field reads them. Null when
// the IR is not a record under lets.
function evaluateFieldsN(ir: any, refArrays: any, count: any, baseEnv: any) {
  const N = count | 0;
  const assigns: any[] = [];
  let root = ir;
  while (root && root.kind === 'call' && root.op === 'let') {
    assigns.push(...(root.assigns || []));
    root = root.body;
  }
  if (!root || root.kind !== 'call' || root.op !== 'record' || !Array.isArray(root.fields)) return null;
  const scope = _letScopeN(assigns, refArrays || null, N, baseEnv || {}, null);
  const out: Record<string, any> = {};
  for (const f of root.fields) out[f.name] = _evalN(f.value, scope.refs, N, baseEnv || {}, scope.over);
  return out;
}

function _evalN(ir: any, refArrays: any, N: any, baseEnv: any, overlay: any) {
  switch (ir.kind) {
    case 'lit':
      return ir.value;
    case 'const':
      return resolveConst(ir.name);
    case 'ref': {
      if (overlay && Object.prototype.hasOwnProperty.call(overlay, ir.name)) {
        return overlay[ir.name];
      }
      if (refArrays && Object.prototype.hasOwnProperty.call(refArrays, ir.name)) {
        return refArrays[ir.name];
      }
      if (baseEnv != null && ir.name in baseEnv) return baseEnv[ir.name];
      throw new Error(
        `evaluateExprN: unbound ${ir.ns} reference '${ir.name}' — env must ` +
        `provide values for all upstream-resolved names`
      );
    }
    case 'call': {
      const op = ir.op;
      // Selecting a column of an inline record needs no row objects.
      // Keep the field in its current frame, including any overlay.
      if (op === 'get_field' && ir.args?.length === 2 && ir.args[0]?.op === 'record' && ir.args[1]?.kind === 'lit') {
        const field = ir.args[0].fields?.find((f: any) => f.name === ir.args[1].value);
        if (field) return _evalN(field.value, refArrays, N, baseEnv, overlay);
      }
      // A binding graph (sampler.ts `_evaluateLet`): each assign is evaluated
      // once over the batch. A per-atom result joins refArrays, an
      // atom-independent one the overlay, and a later name shadows an earlier.
      if (op === 'let') {
        if (!_touchesAtomRef(ir, refArrays, overlay)) {
          return evaluateExpr(ir, Object.assign({}, baseEnv, overlay));
        }
        const scope = _letScopeN(ir.assigns, refArrays, N, baseEnv, overlay);
        return _evalN(ir.body, scope.refs, N, baseEnv, scope.over);
      }
      // Scalar-batched dispatch.
      if (op in ARITH_OPS_N) {
        const args = (ir.args || []).map((a: any) => _evalN(a, refArrays, N, baseEnv, overlay));
        // Oriented cells cannot be packed as [N,k]: that would turn a
        // per-cell row-vector tag into a matrix-transpose tag (§03/§07).
        // Re-evaluate per atom using reference provenance: shared operands
        // can have a leading dimension equal to N and must stay whole.
        if (args.some((a: any) => Array.isArray(a) && a.length === N && isValueObj(a[0]))) {
          return _perAtomFallback(ir, refArrays, N, baseEnv, overlay);
        }
        // §07 scalar multiplication acts on one intrinsic value per atom.
        // A shared vector can also have length N, so its shape alone cannot
        // distinguish it from the sampled scalar column.
        if (op === 'mul') {
          const a = args[0], b = args[1];
          const aRank = valueLib.isValue(a) ? a.shape.length : ArrayBuffer.isView(a) || Array.isArray(a) ? 1 : 0;
          const bRank = valueLib.isValue(b) ? b.shape.length : ArrayBuffer.isView(b) || Array.isArray(b) ? 1 : 0;
          if (aRank > 0 && bRank > 0) {
            const aScalar = valueLib.isAtomBatchedScalar(a, N), bScalar = valueLib.isAtomBatchedScalar(b, N);
            if (aScalar || bScalar) {
              const aBatch = aScalar && _touchesAtomRef(ir.args[0], refArrays, overlay);
              const bBatch = bScalar && _touchesAtomRef(ir.args[1], refArrays, overlay);
              if ((aBatch && !bBatch) || (bBatch && !aBatch)) {
                return _perAtomFallback(ir, refArrays, N, baseEnv, overlay);
              }
            }
          }
        }
        // A shared [m,k] matrix can have m===N. Only reference provenance
        // distinguishes it from a [N,k] batch of vectors; keep the existing
        // real/complex matvec kernels, including their orientation checks.
        if (op === 'mul' && valueLib.isValue(args[0]) && valueLib.isValue(args[1])
            && args[0].shape.length === 2 && args[0].shape[0] === N
            && args[1].shape.length === 2 && args[1].shape[0] === N
            && !_touchesAtomRef(ir.args[0], refArrays, overlay)
            && _touchesAtomRef(ir.args[1], refArrays, overlay)) {
          return valueOps.mulN(args[0], args[1], N, [false, true]);
        }
        // Both operands read per-atom names: both are batches, whatever their
        // cell shapes (`lower_cholesky(cov) * Z`, [N,m,m] × [N,m] or [N,m,k]).
        if (op === 'mul' && valueLib.isValue(args[0]) && valueLib.isValue(args[1])
            && args[0].shape.length >= 3 && args[1].shape.length >= 2
            && args[0].shape[0] === N && args[1].shape[0] === N
            && _touchesAtomRef(ir.args[0], refArrays, overlay)
            && _touchesAtomRef(ir.args[1], refArrays, overlay)) {
          return valueOps.mulN(args[0], args[1], N, [true, true]);
        }
        // An operand built only from fixed values has no atom axis, even when
        // its leading dimension equals N. Only the other operand's shape can
        // still say whether it is a batch.
        if (op === 'mul' && valueLib.isValue(args[0]) && valueLib.isValue(args[1])) {
          const fixed = [0, 1].map(i => !_touchesAnyRef(ir.args[i], refArrays, overlay));
          const ambiguous = (i: number) => fixed[i] && args[i].shape.length >= 2 && args[i].shape[0] === N;
          const other = (i: number) => args[1 - i];
          const i = ambiguous(0) ? 0 : ambiguous(1) ? 1 : -1;
          // A per-atom scalar column keeps the scalar-broadcast route.
          if (i >= 0 && (fixed[1 - i] || other(i).shape.length >= 2 || !valueLib.isAtomBatched(other(i), N))) {
            const batched = !fixed[1 - i] && other(i).shape.length >= 2 && valueLib.isAtomBatched(other(i), N);
            return valueOps.mulN(args[0], args[1], N, i === 0 ? [false, batched] : [batched, false]);
          }
        }
        return ARITH_OPS_N[op](args, N);
      }
      // Batched approximation functions. Each has the shape
      // (atom-indep coefficients/edges/values, per-atom x). If x batches
      // (Float64Array(N) or Value shape=[N]), collapse the per-atom JS-
      // call overhead into a single tight inner loop. Otherwise fall
      // through to _perAtomFallback (atom-indep eval or per-atom dispatch).
      if (op === 'polynomial' || op === 'bernstein' || op === 'stepwise') {
        const r = _batchedApproximation(op, ir, refArrays, N, baseEnv, overlay);
        if (r !== _BATCH_FELL_THROUGH) return r;
      }
      // Atom-batched aggregate (engine-concepts §20.10): the
      // fusion (a) Step 2 rewrite emits `aggregate(R, [.atom], body)`
      // IRs where some body refs are atom-batched. The non-batched
      // evaluator would per-atom-loop here (~60 µs/atom); the
      // batched evaluator lifts the body tensor to shape
      // [N, ...outAxes, ...reduceAxes] in one pass and tail-reduces
      // (~5 µs/atom). Returns a Value shape=[N, ...outAxes].
      //
      // P6: try the AGGREGATE_PATTERNS specialisers FIRST when the
      // operation is a recognised matmul-family / matvec / outer
      // shape AND the atom-aware variant registry can vectorise it
      // (e.g. matvec with atom-batched vector dispatches to the
      // existing `mul(rank-2, rank-1)` atom-aware variant). When no
      // specialiser fires, fall through to the generic
      // `_evalAggregateBroadcastReduceN` lowering.
      if (op === 'aggregate') {
        // The lifter detects an atom-batched container by REF NAME
        // (`_alignedTensorFromGet`), so an INLINE container expression whose
        // elements depend on a per-atom ref — `[t, t^2][.i]`, the shape a
        // reified weight body produces — is misread as atom-independent: it is
        // evaluated once under the batched env and broadcast, which silently
        // returns atom 0's value where an element is a bare batched ref and NaN
        // where an element is computed. Route that shape to the per-atom
        // evaluator, which handles it correctly at a per-atom cost.
        if (_aggregateHasAtomDependentInlineContainer(ir, refArrays, overlay)) {
          return _perAtomFallback(ir, refArrays, N, baseEnv, overlay);
        }
        const agg = require('./sampler-aggregate.ts');
        const r = agg._tryBatchedAggregatePatterns(ir, refArrays, N, baseEnv, overlay);
        if (r !== null) return r;
        return agg._evalAggregateBroadcastReduceN(ir, refArrays, N, baseEnv, overlay);
      }
      // OpDecl batched dispatch (engine-concepts §18). When the op is
      // declared with `kind: 'fixed-rank'` AND has a `batched` slot
      // AND the call shape (arity + no kwargs) matches the declared
      // signature, route through `ops.dispatch` with `atomN: N`. The
      // registry's atom-aware variant matcher + batched fast-path
      // handle per-atom rank-N inputs in one call instead of N
      // per-atom JS dispatches via `_perAtomFallback`. The batched
      // slots were registered in 2026-05-30's P1-P9 + follow-ups
      // (cb5e88e: diagmat/det/logabsdet/row_gram/col_gram; earlier:
      // cross/self_outer/trace/inv/transpose/adjoint/lower_cholesky/
      // linsolve) but _evalN didn't consult them — every per-atom
      // linalg call still flowed through evaluateExpr's per-atom JS
      // dispatch in _perAtomFallback. Routing here closes the loop:
      // the canonical OpDecl batched path now drives the worker eval
      // for declared fixed-rank ops.
      const irArgs = ir.args || [];
      const hasKwargs = ir.kwargs && Object.keys(ir.kwargs).length > 0;
      if (!hasKwargs && irArgs.length > 0) {
        const decl = opsLib.lookup(op);
        if (decl
            && (!decl.kind || decl.kind === 'fixed-rank')
            && decl.batched
            && decl.argRanks
            && decl.argRanks.length === irArgs.length) {
          const args = irArgs.map((a: any) =>
            _evalN(a, refArrays, N, baseEnv, overlay));
          return opsLib.dispatch(op, args, { atomN: N });
        }
      }
      // Non-batched op: per-atom dispatch through the existing
      // single-point evaluateExpr. Atom-indep when no per-atom refs
      // touch this subtree (cheap one-shot); per-atom loop otherwise.
      return _perAtomFallback(ir, refArrays, N, baseEnv, overlay);
    }
    default:
      throw new Error(`evaluateExprN: unsupported IR node kind '${ir.kind}'`);
  }
}

// Batched approximation function dispatch (polynomial /
// bernstein / stepwise). Each takes atom-indep coefficient-class
// arguments and a per-atom x; if x batches, we run one tight Horner /
// Bernstein-basis / stepwise loop over the entire N-atom batch
// rather than N JS function calls through the per-atom fallback.
//
// The sentinel `_BATCH_FELL_THROUGH` distinguishes "I refused to
// handle this; please use the per-atom fallback" from a legitimate
// `null` / `undefined` result.
const _BATCH_FELL_THROUGH = Symbol('batch-fell-through');

function _readsAnyRef(ir: any, names: Set<string>): boolean {
  if (!ir || typeof ir !== 'object' || names.size === 0) return false;
  if (ir.kind === 'ref') return ir.ns === 'self' && names.has(ir.name);
  if (Array.isArray(ir.args) && ir.args.some((a: any) => _readsAnyRef(a, names))) return true;
  if (ir.kwargs) for (const k of Object.keys(ir.kwargs)) if (_readsAnyRef(ir.kwargs[k], names)) return true;
  if (Array.isArray(ir.fields) && ir.fields.some((f: any) => _readsAnyRef(f && f.value, names))) return true;
  return false;
}

function _batchedApproximation(op: any, ir: any, refArrays: any, N: any, baseEnv: any, overlay: any) {
  const kw = ir.kwargs || {};
  // Each op has the same coefficient-class + x shape; pull both.
  let coeffsIR, xIR, edgesIR;
  if (op === 'polynomial') {
    coeffsIR = kw.coefficients != null ? kw.coefficients : ir.args && ir.args[0];
    xIR      = kw.x            != null ? kw.x            : ir.args && ir.args[1];
  } else if (op === 'bernstein') {
    coeffsIR = kw.coefficients != null ? kw.coefficients : ir.args && ir.args[0];
    xIR      = kw.x            != null ? kw.x            : ir.args && ir.args[1];
  } else { // stepwise
    edgesIR  = kw.edges        != null ? kw.edges        : ir.args && ir.args[0];
    coeffsIR = kw.values       != null ? kw.values       : ir.args && ir.args[1];
    xIR      = kw.x            != null ? kw.x            : ir.args && ir.args[2];
  }
  if (!coeffsIR || !xIR) return _BATCH_FELL_THROUGH;

  // Evaluate the atom-indep operands once. For batching to apply,
  // coefficients/edges/values must not depend on per-atom refs — we
  // detect this by evaluating against baseEnv WITHOUT refArrays.
  // The cheap path: if the IR has no self-refs, evaluation against
  // baseEnv succeeds; otherwise it throws and we fall through.
  // Precedence overlay > refArrays > baseEnv: an operand that reads a
  // per-atom name the overlay does not shadow is not atom-independent.
  const perAtom = new Set<string>(refArrays ? Object.keys(refArrays) : []);
  if (overlay) for (const k of Object.keys(overlay)) perAtom.delete(k);
  if (_readsAnyRef(coeffsIR, perAtom) || (op === 'stepwise' && _readsAnyRef(edgesIR, perAtom))) {
    return _BATCH_FELL_THROUGH;
  }
  const indepEnv = overlay ? Object.assign({}, baseEnv, overlay) : baseEnv;
  let coeffs, edges;
  try {
    coeffs = evaluateExpr(coeffsIR, indepEnv);
    if (op === 'stepwise') edges = evaluateExpr(edgesIR, indepEnv);
  } catch (_) {
    return _BATCH_FELL_THROUGH;
  }
  // Unwrap shape-explicit Value → typed-array data view.
  if (valueLib.isValue(coeffs)) coeffs = coeffs.data;
  if (op === 'stepwise' && valueLib.isValue(edges)) edges = edges.data;
  if (!Array.isArray(coeffs) && !(coeffs && coeffs.BYTES_PER_ELEMENT)) {
    return _BATCH_FELL_THROUGH;
  }
  if (op === 'stepwise'
      && !Array.isArray(edges) && !(edges && edges.BYTES_PER_ELEMENT)) {
    return _BATCH_FELL_THROUGH;
  }

  // Evaluate x. If it's per-atom (Float64Array(N) or Value shape=[N]),
  // batch. Otherwise fall through.
  const xVal = _evalN(xIR, refArrays, N, baseEnv, overlay);
  const xIsBatch = isBatch(xVal, N);
  if (!xIsBatch) {
    // x is atom-indep — the per-atom fallback already short-circuits
    // to a single evaluateExpr call (one-shot path). No reason to
    // run the batched loop here.
    return _BATCH_FELL_THROUGH;
  }
  const xData = xVal instanceof Float64Array ? xVal : xVal.data;

  // Tight inner loops. coeffs is treated as length-k indexed via [];
  // works for Array and Float64Array uniformly.
  const out = new Float64Array(N);
  if (op === 'polynomial') {
    const k = coeffs.length;
    if (k === 0) {
      // Zero polynomial → 0 for every atom; out is already zero-filled.
    } else {
      for (let i = 0; i < N; i++) {
        const x = xData[i];
        let acc = coeffs[k - 1];
        for (let j = k - 2; j >= 0; j--) acc = acc * x + coeffs[j];
        out[i] = acc;
      }
    }
  } else if (op === 'bernstein') {
    const n = coeffs.length - 1;
    if (n < 0) {
      // out already zeros
    } else {
      for (let i = 0; i < N; i++) {
        const x = xData[i];
        const omx = 1 - x;
        if (omx === 0) {
          out[i] = coeffs[n];
          continue;
        }
        let acc = 0, binom = 1, xk = 1, omxn = Math.pow(omx, n);
        for (let k = 0; k <= n; k++) {
          acc += coeffs[k] * binom * xk * omxn;
          xk *= x;
          omxn /= omx;
          binom = binom * (n - k) / (k + 1);
        }
        out[i] = acc;
      }
    }
  } else { // stepwise
    const nBin = coeffs.length;
    if (edges.length !== nBin + 1) {
      throw new Error('stepwise: edges length must equal values length + 1');
    }
    const eLast = edges[nBin];
    for (let i = 0; i < N; i++) {
      const x = xData[i];
      if (x < edges[0] || x > eLast) { out[i] = NaN; continue; }
      let v = NaN;
      for (let b = 0; b < nBin; b++) {
        if (x >= edges[b]
            && (x < edges[b + 1] || (b === nBin - 1 && x === edges[b + 1]))) {
          v = coeffs[b];
          break;
        }
      }
      out[i] = v;
    }
  }
  // Same "kind as inputs" semantics: if xVal was a
  // Value, return a Value; if it was a bare Float64Array, return one.
  if (valueLib.isValue(xVal)) return valueLib.batchedScalar(out);
  return out;
}

// Does this aggregate index an INLINE container whose contents vary per atom?
//
// `_alignedTensorFromGet` recognises an atom-batched container only when the
// container is a bare `self` ref it was told is atom-batched. Any other
// container is treated as atom-independent, evaluated once, and broadcast with
// stride 0. That is correct for a literal (`[1, 2][.i]`) and wrong for an inline
// container built from per-atom values. Detect the wrong case by shape — an
// indexed container that is not a bare ref, reaching a per-atom name — and let
// the caller take the per-atom route.
//
// A name covered by `overlay` is atom-independent for this call (overlay wins
// over refArrays), matching `_perAtomFallback`'s own accounting.
function _aggregateHasAtomDependentInlineContainer(
  ir: any, refArrays: any, overlay: any,
): boolean {
  const perAtom = refArrays ? Object.keys(refArrays).filter(
    (k) => !(overlay && Object.prototype.hasOwnProperty.call(overlay, k))) : [];
  if (perAtom.length === 0) return false;
  const body = (ir.args || [])[2];
  if (!body) return false;
  let found = false;
  (function scan(n: any): void {
    if (found || n == null || typeof n !== 'object') return;
    if (Array.isArray(n)) { n.forEach(scan); return; }
    if (n.kind === 'call' && (n.op === 'get' || n.op === 'get0')
        && Array.isArray(n.args) && n.args.length > 0) {
      const container = n.args[0];
      const bareRef = container && container.kind === 'ref' && container.ns === 'self';
      if (!bareRef) {
        const { names: refs } = _subtreeRefs(container);
        for (const k of perAtom) if (refs.has(k)) { found = true; return; }
      }
    }
    for (const k in n) scan(n[k]);
  })(body);
  return found;
}

// Referenced-name set of an IR subtree, memoised per node identity.
// Collects EVERY `kind:'ref'` name regardless of namespace — _evalN's
// ref case resolves overlay/refArrays/baseEnv purely by name (refArray
// keys may be `%local` boundary names, not just `self` bindings) — and
// descends every child position `forEachIRChild` enumerates (incl.
// `.bijection` bodies). Over-collection across reified-body scopes is
// deliberate: a false positive only skips the one-shot optimisation
// below; a false negative would mis-collapse a per-atom subtree.
type SubtreeRefs = { names: Set<string>; closed: boolean };
const _SUBTREE_REFS = new WeakMap<object, SubtreeRefs>();
function _subtreeRefs(ir: any): SubtreeRefs {
  if (ir && typeof ir === 'object') {
    const hit = _SUBTREE_REFS.get(ir);
    if (hit) return hit;
  }
  const irWalk = require('./ir-walk.ts');
  const names = new Set<string>();
  let closed = true;
  const seen = new Set<object>();
  (function walk(node: any) {
    if (!node || typeof node !== 'object' || seen.has(node)) return;
    seen.add(node);
    if (node.kind === 'ref' && typeof node.name === 'string') names.add(node.name);
    // A named or higher-order call can read a body outside this subtree.
    if (node.kind === 'call' && (node.target || node.callee ||
        !(node.op in ARITH_OPS_N || node.op === 'get' || node.op === 'get0' || node.op === 'get_field'))) {
      closed = false;
    }
    irWalk.forEachIRChild(node, walk);
  })(ir);
  const refs = { names, closed };
  if (ir && typeof ir === 'object') _SUBTREE_REFS.set(ir, refs);
  return refs;
}

// True when the subtree reads a per-atom ref or an observed overlay value.
function _touchesAnyRef(ir: any, refArrays: any, overlay: any): boolean {
  for (const name of _subtreeRefs(ir).names) {
    if (overlay && Object.prototype.hasOwnProperty.call(overlay, name)) return true;
    if (refArrays && Object.prototype.hasOwnProperty.call(refArrays, name)) return true;
  }
  return false;
}

function _touchesAtomRef(ir: any, refArrays: any, overlay: any): boolean {
  if (!refArrays) return false;
  for (const name of _subtreeRefs(ir).names) {
    if (overlay && Object.prototype.hasOwnProperty.call(overlay, name)) continue;
    if (Object.prototype.hasOwnProperty.call(refArrays, name)) return true;
  }
  return false;
}

// Numeric cell shape of one per-atom result, or null when it is not a
// numeric cell at all. A bare JS/typed array is a rank-1 cell; a Value
// carries its own shape, so a rank-2 result stays rank-2.
//
// Planar complex cells have the same logical cell shape as real cells; the
// packer below carries their imaginary plane and promotes real cells to zero.
function _cellShapeOf(s: any): number[] | null {
  if (Array.isArray(s) || (s && s.BYTES_PER_ELEMENT !== undefined)) return [s.length];
  if (valueLib.isValue(s)) return s.shape;
  return null;
}

// Resolve every transposed matrix cell to its logical entries, then pack. A
// transposed vector is a distinct type (§03) that a stacked [N, k] Value
// cannot represent, so it refuses, as `valueLib.packUniformCells` does.
function _packTransposedCells(out: any[], N: any): any {
  const logical: any[] = new Array(N);
  for (let i = 0; i < N; i++) {
    const s = out[i];
    if (valueLib.isValue(s) && valueLib.isTransposeView(s)) {
      if (s.shape.length < 2) return null;
      logical[i] = valueLib._logicalDense(s);
    } else logical[i] = s;
  }
  return _packUniformCells(logical, N);
}

/** Pack one array-valued cell without losing its nested array levels (§03). */
function _packArrayCell(cell: any[]): any {
  if (cell.length === 0) return { shape: [0], data: new Float64Array(0) };
  const cells = cell.map(value => Array.isArray(value) ? _packArrayCell(value) || value
    : typeof value === 'number' || typeof value === 'boolean' || _isComplex(value)
      ? valueLib.asValue(value) : value);
  return _packUniformCells(cells, cells.length);
}

/** Normalize structured numeric cells only after the dense packer declines. */
function _packNormalizedCells(out: any[], N: number): any {
  let changed = false;
  const cells = out.map(cell => {
    const packed = Array.isArray(cell) ? _packArrayCell(cell) || cell
      : valueLib.isDiagStored(cell) ? valueLib._logicalDense(cell)
        : _isComplex(cell) ? valueLib.asValue(cell) : cell;
    if (packed !== cell) changed = true;
    return packed;
  });
  return changed ? _packUniformCells(cells, N) : null;
}

// Pack N per-atom results with the same numeric cell shape into one Value
// shape=[N, ...cell]. Keep the cell rank and decline unrepresentable atoms.
function _packUniformCells(out: any[], N: any): any {
  const cell0 = _cellShapeOf(out[0]);
  if (cell0 === null) return _isComplex(out[0]) ? _packNormalizedCells(out, N) : null;
  const cellLen = cell0.reduce((a: number, b: number) => a * b, 1);
  for (let i = 0; i < N; i++) {
    const s = out[i];
    // A transposed matrix cell stores its entries unswapped, so packing `data`
    // verbatim would drop the transpose. Rare, so it leaves the hot loop.
    if (s != null && s.t !== undefined && valueLib.isValue(s) && valueLib.isTransposeView(s)) {
      return _packTransposedCells(out, N);
    }
    const cell = _cellShapeOf(s);
    if (cell === null) return _isComplex(s) ? _packNormalizedCells(out, N) : null;
    if (cell.length !== cell0.length) return null;
    for (let d = 0; d < cell0.length; d++) {
      if (cell[d] !== cell0[d]) return null;
    }
    const src = valueLib.isValue(s) ? s.data : s;
    for (let j = 0; j < cellLen; j++) {
      const e = src[j];
      if (typeof e !== 'number' && typeof e !== 'boolean') return _packNormalizedCells(out, N);
    }
  }
  const data = new Float64Array(N * cellLen);
  let imag: Float64Array | null = null;
  for (let i = 0; i < N; i++) {
    const s = out[i];
    const src = valueLib.isValue(s) ? s.data : s;
    const base = i * cellLen;
    for (let j = 0; j < cellLen; j++) data[base + j] = +src[j];
    if (valueLib.isComplexValue(s)) {
      if (imag === null) imag = new Float64Array(N * cellLen);
      imag.set(valueLib.readComplex(s).im, base);
    }
  }
  // The cells keep their levels (§03 vector of vectors, a splitblocks outer
  // array) below the atom level, when every cell has the same levels.
  const levels = valueLib.levelAxesOf(out[0]).join(',');
  const same = out.every((s: any) => valueLib.levelAxesOf(s).join(',') === levels);
  const value = imag ? valueLib.complexValue(data, imag, [N, ...cell0]) : { shape: [N, ...cell0], data };
  return valueLib.batchOf(value,
    same ? valueLib.cellLevelsOf(valueLib.isValue(out[0]) ? out[0] : cell0) : []);
}

// Default ON; FLATPPL_NO_PERATOM_COMPILE=1 forces the interpreter loop
// (kill switch for debugging a suspected divergence in the field, the
// same escape hatch FLATPPL_NO_EVALN_COMPILE gives the fused-loop path).
let _COMPILE_PERATOM = !(typeof process !== 'undefined' && process.env
  && process.env.FLATPPL_NO_PERATOM_COMPILE === '1');
function _setCompilePerAtom(on: boolean) { _COMPILE_PERATOM = !!on; }

// One compiled program per IR object. `_evalN` reaches `_perAtomFallback`
// per residue NODE, so a tree with several residue subtrees would
// otherwise recompile on every call; the materialiser also re-materialises
// the same body across ctx rebuilds. Keyed by identity like `_PLAN_CACHE`,
// so a program lives no longer than the IR it was compiled from.
//
// Deliberately NO size threshold. sampler-profile-compile.ts documents one
// that was written and measured on the sweep path: it cost 7 to 11 % on the
// small bodies it was meant to protect, because probing the node count is
// itself a walk. `npm test` wall time before and after this change confirms
// the same holds here (see the PR body).
const _PROFILE_PROG_CACHE = new WeakMap<object, any>();

// Returns a compiled program for `ir`, or null when it must not be used.
// A throw from the COMPILER is contained and cached as a refusal, so an
// unsupported shape costs one failed compile and then runs interpreted.
// A throw from `evalPoint` is NOT caught: the compiler routes anything it
// does not specialise through the interpreter's own `evaluateCall` on the
// same node, so a runtime error is the model's, and re-running the batch
// interpreted would both double-evaluate it and hide a real codegen
// divergence behind an identical-looking result.
function _profileProgramFor(ir: any): any {
  if (!_COMPILE_PERATOM || ir === null || typeof ir !== 'object') return null;
  const hit = _PROFILE_PROG_CACHE.get(ir);
  if (hit !== undefined) return hit || null;
  let prog: any = null;
  try {
    prog = _sampler().compileProfileBody(ir);
  } catch (_e) {
    prog = null;
  }
  _PROFILE_PROG_CACHE.set(ir, prog === null ? false : prog);
  return prog;
}

function _perAtomFallback(ir: any, refArrays: any, N: any, baseEnv: any, overlay: any) {
  let refNames = refArrays ? Object.keys(refArrays) : [];
  const overlayKeys = overlay ? Object.keys(overlay) : null;
  // Fast path: nothing varies per atom AND overlay is empty → one shot.
  if (refNames.length === 0 && !overlayKeys) {
    return evaluateExpr(ir, baseEnv);
  }
  // Subtree-level pruning: the call-level check above only sees what
  // the CALLER carries; a sub-expression evaluated under a shared
  // refArrays map (the mat-* per-param loops, CLM body feeding) may
  // itself reference none of the per-atom names. A name covered by
  // overlay is atom-indep for this call (overlay wins over refArrays),
  // so the per-atom set is refNames MINUS overlay keys; when the
  // subtree references none of those, one-shot with overlay merged.
  // Returns an atom-indep value — the same return class the empty-
  // refArrays fast path above produces, which every consumer of the
  // batched evaluator already dispatches on (engine-concepts §2.1
  // leading-axis convention).
  {
    const { names, closed } = _subtreeRefs(ir);
    const needed = refNames.filter(k => names.has(k) &&
      !(overlay && Object.prototype.hasOwnProperty.call(overlay, k)));
    if (!needed.length) {
      return evaluateExpr(
        ir, overlayKeys ? Object.assign({}, baseEnv, overlay) : baseEnv);
    }
    if (closed) refNames = needed;
  }
  // Per-atom loop. Build a callEnv that overlays per-atom refArrays
  // values + the overlay (overlay last so it wins over refArrays).
  const callEnv = Object.assign({}, baseEnv);
  if (overlayKeys) for (let j = 0; j < overlayKeys.length; j++) {
    callEnv[overlayKeys[j]] = overlay[overlayKeys[j]];
  }
  // Pre-compute per-ref accessors. refArrays uniformly carry Values
  // internally; bare Float64Array entries are accepted as a back-
  // compat path for tests that pass refArrays directly.
  // shape=[N] (scalar atoms) → `i => data[i]`; shape=[N,
  // ...rest] (vector / matrix atoms) → atom i is a length-prod(rest)
  // sub-Value (subarray view). Computing the access pattern once per
  // ref keeps the inner N-atom loop branch-free.
  const accessors = new Array(refNames.length);
  for (let j = 0; j < refNames.length; j++) {
    const k = refNames[j];
    const v = refArrays[k];
    if (valueLib.isValue(v)) {
      // Keep the atom's complex coordinates and layout tags across slicing.
      const dense = valueLib._logicalDense(v);
      accessors[j] = (i: number) => valueLib._sliceRow(dense, i);
    } else {
      // Back-compat: refArrays passed directly as a Float64Array (by
      // tests / external callers that haven't migrated to Values).
      const arr = v;
      accessors[j] = (i: any) => arr[i];
    }
  }
  const out = new Array(N);
  // Compile the body ONCE for the whole batch instead of re-walking the
  // tree per atom, the same lever `worker.profileN` mode 'function'
  // already pulls (sampler-profile-compile.ts). Both loops sweep one
  // body over many points of the same shape, so the compiler applies
  // unchanged: `nextPoint()` between atoms invalidates the memo, and
  // `__bodyEval` routes the aggregate lowering's re-entries back into
  // this program so a repeated subtree inside an aggregate body shares
  // the outer body's slots.
  const prog = _profileProgramFor(ir);
  if (prog !== null) {
    callEnv.__bodyEval = prog.bodyEval;
    callEnv.__aggregateShapeScope = {};
    for (let i = 0; i < N; i++) {
      for (let j = 0; j < refNames.length; j++) {
        const k = refNames[j];
        // overlay wins over refArrays — skip the write when overlay has it.
        if (overlayKeys && Object.prototype.hasOwnProperty.call(overlay, k)) continue;
        callEnv[k] = accessors[j](i);
      }
      prog.nextPoint();
      out[i] = prog.evalPoint(callEnv);
    }
  } else {
    for (let i = 0; i < N; i++) {
      for (let j = 0; j < refNames.length; j++) {
        const k = refNames[j];
        if (overlayKeys && Object.prototype.hasOwnProperty.call(overlay, k)) continue;
        callEnv[k] = accessors[j](i);
      }
      out[i] = evaluateExpr(ir, callEnv);
    }
  }
  // Pack to Float64Array if every result is numeric/boolean (the
  // common case for non-scalar ops whose outputs happen to be scalar,
  // e.g. polynomial / get_field returning numbers).
  let allNumeric = true;
  for (let i = 0; i < N; i++) {
    const t = typeof out[i];
    if (t !== 'number' && t !== 'boolean') { allNumeric = false; break; }
  }
  if (allNumeric) {
    const arr = new Float64Array(N);
    for (let i = 0; i < N; i++) arr[i] = +out[i];
    return arr;
  }
  // Pack rank-0 Values: per-atom inner ops (e.g. nested `broadcast(fn(
  // <op>(_)), scalar_args)`) can produce a JS array of rank-0 Values
  // — semantically these ARE numbers (Value-typed). Pack into a
  // batched-scalar Value so outer ops see a Value [N] and dispatch
  // correctly. Without this, downstream ARITH_OPS_N entries (add /
  // mul / …) treat the array as a scalar and emit NaN.
  let allRank0Values = true;
  for (let i = 0; i < N; i++) {
    const v = out[i];
    if (!valueLib.isValue(v) || v.shape.length !== 0
        || typeof v.data[0] !== 'number') {
      allRank0Values = false; break;
    }
  }
  if (allRank0Values) {
    const re = new Float64Array(N);
    let im: Float64Array | null = null;
    for (let i = 0; i < N; i++) {
      const parts = valueLib.isComplexValue(out[i]) ? valueLib.readComplex(out[i]) : null;
      re[i] = parts ? parts.re[0] : out[i].data[0];
      if (parts) {
        if (im === null) im = new Float64Array(N);
        im[i] = parts.im[0];
      }
    }
    return im === null ? valueLib.batchedScalar(re) : valueLib.complexValue(re, im, [N]);
  }
  // Pack to a complex Value (shape=[N], dtype='complex') when every
  // result is a scalar complex `{re, im}` — the per-atom return of
  // user-defined functions that compute complex arithmetic (e.g. a
  // std-module function like `resonance_breitwigner` returning the
  // BW amplitude). Without this packing, downstream ARITH_OPS_N
  // entries (mul / add) see a JS array of complex objects and emit
  // NaN. The canonical complex Value shape (engine-concepts §2.1)
  // comes from `valueLib.complexValue`.
  let allComplex = true;
  for (let i = 0; i < N; i++) {
    const v = out[i];
    if (!v || typeof v !== 'object'
        || typeof v.re !== 'number' || typeof v.im !== 'number') {
      allComplex = false; break;
    }
  }
  if (allComplex) {
    const re = new Float64Array(N);
    const im = new Float64Array(N);
    for (let i = 0; i < N; i++) { re[i] = out[i].re; im[i] = out[i].im; }
    return valueLib.complexValue(re, im, [N]);
  }
  // Per-atom uniform-shape numeric cell outputs (e.g. softmax / l1unit /
  // l2unit / logsoftmax on per-atom inputs, or `broadcast(exp, ·)` over a
  // matrix atom) pack atom-major into a Value shape=[N, ...cell].
  const packed = _packUniformCells(out, N);
  if (packed !== null) return packed;
  return out;
}

module.exports = {
  evaluateExprN,
  evaluateFieldsN,
  _evalN,
  _batchedApproximation,
  _perAtomFallback,
  _packUniformCells,
  ARITH_OPS_N,
  isBatch,
  initARITHOPSN,
  _SCALAR_PRIM_ARITY,
  broadcast1,
  broadcast2,
  broadcast3,
  broadcastN,
  _setCompileEvalN,
  _setScalarKernels,
  _setCompilePerAtom,
  _profileProgramFor,
};
