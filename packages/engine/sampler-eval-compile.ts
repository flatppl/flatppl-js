'use strict';

// =====================================================================
// sampler-eval-compile.ts — fused-loop compiler for evaluateExprN
// =====================================================================
//
// Compiles a scalar-elementwise IR expression to a single JS loop that
// computes one Float64Array(N) in one pass, with NO intermediate
// arrays. Bit-identical to the node-by-node interpreter in
// sampler-eval-batched.ts: each op is the scalar arm of its ARITH_OPS
// entry, in the same nesting/order, on the same scalars
// (`test/fused-loop-scalar-ops.test.ts` checks every op against ARITH_OPS).
//
// Dependencies (evaluateExpr, resolveConst) are injected via
// initCompiler() from sampler-eval-batched.ts's initARITHOPSN — avoids a
// require cycle and keeps those internals unexported.

let _evaluateExpr: any = null;   // single-point evaluator (for folds)
let _resolveConst: any = null;   // const-name resolver

function initCompiler(deps: any): void {
  _evaluateExpr = deps.evaluateExpr;
  _resolveConst = deps.resolveConst;
}

const _valueOps = require('./value-ops.ts');
const { forEachIRChild } = require('./ir-walk.ts');
const _gamma = require('@stdlib/math-base-special-gamma');
const _gammaln = require('@stdlib/math-base-special-gammaln');
const _erfc = require('@stdlib/math-base-special-erfc');
const _erfcinv = require('@stdlib/math-base-special-erfcinv');

// The loop's own scalar ops. Every value in the loop is a real number or a
// boolean: per-atom inputs are real Float64Arrays (`_atomArray`), folds are
// `+c` of a number or boolean (`runPlan`), and each op maps reals to reals.
// So the loop needs only the scalar arm of each ARITH_OPS entry. These are
// separate closures that only ever see scalars, so V8 can inline them;
// ARITH_OPS entries also take Values, arrays, complex and records, and their
// call sites in the loop stayed megamorphic.
const SCALAR_OPS: Record<string, (...a: any[]) => any> = {
  add: (a: any, b: any) => a + b,
  sub: (a: any, b: any) => a - b,
  mul: (a: any, b: any) => a * b,
  div: (a: any, b: any) => Math.floor(a / b),
  divide: (a: any, b: any) => a / b,
  mod: (a: any, b: any) => a - b * Math.floor(a / b),
  neg: (a: any) => -a,
  pos: (a: any) => +a,
  pow: (a: any, b: any) => Math.pow(a, b),
  abs: (a: any) => Math.abs(a),
  abs2: (a: any) => a * a,
  exp: (a: any) => Math.exp(a),
  log: (a: any) => Math.log(a),
  log2: (a: any) => Math.log2(a),
  log10: (a: any) => Math.log10(a),
  log1p: (a: any) => Math.log1p(a),
  expm1: (a: any) => Math.expm1(a),
  log1mexp: _valueOps._log1mexp,
  softplus: _valueOps._softplus,
  logaddexp: _valueOps._logaddexp,
  sqrt: (a: any) => Math.sqrt(a),
  sin: (a: any) => Math.sin(a),
  cos: (a: any) => Math.cos(a),
  tan: (a: any) => Math.tan(a),
  asin: (a: any) => Math.asin(a),
  acos: (a: any) => Math.acos(a),
  atan: (a: any) => Math.atan(a),
  atan2: (y: any, x: any) => Math.atan2(y, x),
  sinh: (a: any) => Math.sinh(a),
  cosh: (a: any) => Math.cosh(a),
  tanh: (a: any) => Math.tanh(a),
  asinh: (a: any) => Math.asinh(a),
  acosh: (a: any) => Math.acosh(a),
  atanh: (a: any) => Math.atanh(a),
  floor: (a: any) => Math.floor(a),
  ceil: (a: any) => Math.ceil(a),
  round: (a: any) => _valueOps._roundEven(a),
  min: (a: any, b: any) => Math.min(a, b),
  max: (a: any, b: any) => Math.max(a, b),
  gamma: (a: any) => _gamma(a),
  loggamma: (a: any) => _gammaln(a),
  logit: (p: any) => Math.log(p / (1 - p)),
  invlogit: (x: any) => 1 / (1 + Math.exp(-x)),
  probit: (p: any) => -Math.SQRT2 * _erfcinv(2 * p),
  invprobit: (x: any) => 0.5 * _erfc(-x / Math.SQRT2),
  lt: (a: any, b: any) => a < b,
  le: (a: any, b: any) => a <= b,
  gt: (a: any, b: any) => a > b,
  ge: (a: any, b: any) => a >= b,
  equal: (a: any, b: any) => _valueOps._discreteEqual(a, b),
  unequal: (a: any, b: any) => !_valueOps._discreteEqual(a, b),
  isfinite: (a: any) => Number.isFinite(a),
  isinf: (a: any) => !Number.isNaN(a) && !Number.isFinite(a),
  isnan: (a: any) => Number.isNaN(a),
  iszero: (a: any) => a === 0,
  land: (a: any, b: any) => !!a && !!b,
  lor: (a: any, b: any) => !!a || !!b,
  lxor: (a: any, b: any) => !a !== !b,
  lnot: (a: any) => !a,
  ifelse: (c: any, a: any, b: any) => (c ? a : b),
  boolean: (a: any) => _valueOps._booleanScalar(a),
  integer: (a: any) => _valueOps._integerScalar(a),
  _signed_pow: (y: any, e: any) => _valueOps._signedPowScalar(y, e),
  _image_gate: (y: any, lo: any, hi: any) => _valueOps._imageGateScalar(y, lo, hi),
};

// The SCALAR_OPS bodies that are one expression using each operand once,
// as source. The generated loops splice these in place of an `OPS.op(…)`
// call, so the element doubles need not cross a call boundary that V8
// inlines only in some processes. Each must equal its SCALAR_OPS entry bit
// for bit (test/fused-loop-scalar-ops.test.ts). An op that repeats an
// operand or calls a module helper keeps the call.
const _math1 = (fn: string) => (x: string[]) => 'Math.' + fn + '(' + x[0] + ')';
const _math2 = (fn: string) => (x: string[]) => 'Math.' + fn + '(' + x[0] + ',' + x[1] + ')';
const _infix = (op: string) => (x: string[]) => '(' + x[0] + op + x[1] + ')';
const SCALAR_INLINE: Record<string, (x: string[]) => string> = {
  add: _infix('+'), sub: _infix('-'), mul: _infix('*'), divide: _infix('/'),
  div: (x) => 'Math.floor(' + x[0] + '/' + x[1] + ')',
  neg: (x) => '(-' + x[0] + ')', pos: (x) => '(+' + x[0] + ')',
  pow: _math2('pow'), atan2: _math2('atan2'), min: _math2('min'), max: _math2('max'),
  abs: _math1('abs'), exp: _math1('exp'), log: _math1('log'), log2: _math1('log2'),
  log10: _math1('log10'), log1p: _math1('log1p'), expm1: _math1('expm1'),
  sqrt: _math1('sqrt'), sin: _math1('sin'), cos: _math1('cos'), tan: _math1('tan'),
  asin: _math1('asin'), acos: _math1('acos'), atan: _math1('atan'), sinh: _math1('sinh'),
  cosh: _math1('cosh'), tanh: _math1('tanh'), asinh: _math1('asinh'),
  acosh: _math1('acosh'), atanh: _math1('atanh'), floor: _math1('floor'),
  ceil: _math1('ceil'),
  invlogit: (x) => '(1/(1+Math.exp(-' + x[0] + ')))',
  lt: _infix('<'), le: _infix('<='), gt: _infix('>'), ge: _infix('>='),
  isfinite: (x) => 'Number.isFinite(' + x[0] + ')',
  isnan: (x) => 'Number.isNaN(' + x[0] + ')',
  iszero: (x) => '(' + x[0] + '===0)',
  land: (x) => '(!!' + x[0] + '&&!!' + x[1] + ')',
  lor: (x) => '(!!' + x[0] + '||!!' + x[1] + ')',
  lxor: (x) => '(!' + x[0] + '!==!' + x[1] + ')',
  lnot: (x) => '(!' + x[0] + ')',
  ifelse: (x) => '(' + x[0] + '?' + x[1] + ':' + x[2] + ')',
};

// Source for one op applied to operand sources: the spliced body, or a call
// through `table` (the generated function's name for SCALAR_OPS).
function _scalarSource(op: string, x: string[], table: string): string {
  const inline = SCALAR_INLINE[op];
  return inline ? inline(x) : table + '.' + op + '(' + x.join(',') + ')';
}

// Compilable scalar ops + arity — the REAL scalar-primitive set, ONE
// source of truth in `ops.ts` (engine-concepts §18). Each has an
// ARITH_OPS scalar entry. Structural (tuple/get_field), aggregate,
// approximation (polynomial/...), and COMPLEX ops are deliberately
// absent (complex isn't in the REAL subset): such a node either folds
// (when atom-independent) or forces a bail.
const _COMPILE_ARITY: Record<string, number> =
  require('./ops.ts').REAL_SCALAR_PRIM_ARITY;

/** §04 dot syntax lowers to an inline function forwarding its arguments.
 * A reordered or captured argument must still run through the callable. */
function scalarBroadcastOp(ir: any): string | null {
  if (ir?.kind !== 'call' || ir.op !== 'broadcast' || ir.target || ir.kwargs) return null;
  const fn = ir.args[0], body = fn?.body;
  if (fn?.op !== 'functionof' || body?.kind !== 'call' || body.target || body.kwargs ||
      !Object.prototype.hasOwnProperty.call(SCALAR_INLINE, body.op) || fn.params.length !== ir.args.length - 1 ||
      body.args.length !== fn.params.length) return null;
  return body.args.every((v: any, i: number) =>
    v.kind === 'ref' && v.ns === '%local' && v.name === fn.params[i]) ? body.op : null;
}

// True if any `ref` node anywhere under `ir` names a per-atom value.
function _hasPerAtomRef(ir: any, perAtomNames: Set<string>): boolean {
  if (!ir || typeof ir !== 'object') return false;
  if (ir.kind === 'ref') return perAtomNames.has(ir.name);
  let found = false;
  forEachIRChild(ir, (child: any) => {
    if (!found && _hasPerAtomRef(child, perAtomNames)) found = true;
  });
  return found;
}

// A compiled plan: a loop fn plus the metadata to bind its inputs.
//   loopFn(OPS, A, C, out, N): OPS = SCALAR_OPS; A = per-atom Float64Array[]; C = folded
//   scalar[]; writes out[i] for i in [0,N).
//   atomRefs[k] is the ref name feeding A[k]; foldIRs[j] is the
//   atom-independent sub-IR feeding C[j] (evaluated once per call).
type Inputs = { atomRefs: string[]; foldIRs: any[]; broadcast: boolean };
type Plan = Inputs & { loopFn: any };

const _BAIL = Symbol('bail');

// Recursively emit a JS expression string for `ir`, registering
// per-atom refs into `atomRefs` and folded sub-IRs into `foldIRs`.
// Throws _BAIL when the node is not compilable.
function _emit(ir: any, perAtomNames: Set<string>, inputs: Inputs, atomIdx: Map<string, number>): string {
  const { atomRefs, foldIRs } = inputs;
  // Atom-independent subtree → fold to a single constant slot.
  if (!_hasPerAtomRef(ir, perAtomNames)) {
    const j = foldIRs.length;
    foldIRs.push(ir);
    return 'C[' + j + ']';
  }
  if (!ir || typeof ir !== 'object') throw _BAIL;
  if (ir.kind === 'ref') {
    // A per-atom ref (atom-independent refs were folded above).
    if (!perAtomNames.has(ir.name)) throw _BAIL;
    let k = atomIdx.get(ir.name);
    if (k === undefined) { k = atomRefs.length; atomRefs.push(ir.name); atomIdx.set(ir.name, k); }
    return 'A[' + k + '][i]';
  }
  if (ir.kind === 'lit') {
    if (typeof ir.value !== 'number') throw _BAIL;
    return '(' + _numLit(ir.value) + ')';
  }
  if (ir.kind !== 'call') throw _BAIL;
  // runPlan verifies scalar atoms and scalar folds before using this loop.
  const dotted = scalarBroadcastOp(ir);
  if (dotted) inputs.broadcast = true;
  const op = dotted ?? ir.op;
  const arity = (_COMPILE_ARITY as any)[op];
  if (arity === undefined) throw _BAIL;            // structural / unknown op
  if (ir.kwargs && Object.keys(ir.kwargs).length > 0) throw _BAIL;
  const args = dotted ? ir.args.slice(1) : ir.args || [];
  if (args.length !== arity) throw _BAIL;
  const parts: string[] = [];
  for (let i = 0; i < args.length; i++) {
    parts.push(_emit(args[i], perAtomNames, inputs, atomIdx));
  }
  // Broadcast operands are evaluated before the cell function, including
  // casts in the unselected argument of a conditional.
  const eager = inputs.broadcast && (op === 'ifelse' || op === 'land' || op === 'lor');
  const result = eager ? `OPS.${op}(${parts.join(',')})` : _scalarSource(op, parts, 'OPS');
  // Each batched operation stores Boolean cells as numeric 0/1, even when
  // only an enclosing iszero or isfinite can observe that conversion.
  return `(+(${result}))`;
}

// Numeric literal → a safe JS source token. Rejects non-finite (NaN /
// ±Infinity have no literal form we want to splice) → bail.
function _numLit(v: number): string {
  if (!Number.isFinite(v)) throw _BAIL;
  // Use a parenthesised numeric form; negative numbers stay valid.
  return JSON.stringify(v);
}

// Build a Plan from an IR, or null if not compilable.
function compilePlan(ir: any, perAtomNames: Set<string>): Plan | null {
  // Only compile expressions that actually depend on per-atom data.
  // A fully atom-independent root would fold to a single constant and
  // return Float64Array(N), but the interpreter returns a scalar there
  // (broadcastN short-circuit) — bail so the interpreter owns that case
  // and the contract (and bit-exact type) is preserved.
  if (!_hasPerAtomRef(ir, perAtomNames)) return null;

  const inputs: Inputs = { atomRefs: [], foldIRs: [], broadcast: false };
  let body: string;
  try {
    const expr = _emit(ir, perAtomNames, inputs, new Map());
    if (!inputs.atomRefs.length) return null;
    body = 'for(let i=0;i<N;i++){out[i]=+(' + expr + ');}return out;';
  } catch (e) {
    if (e === _BAIL) return null;
    throw e;
  }
  // eslint-disable-next-line no-new-func
  const loopFn = new Function('OPS', 'A', 'C', 'out', 'N', body);
  return { loopFn, ...inputs };
}

// Resolve a per-atom ref's backing Float64Array(N). Accepts a bare
// Float64Array or a Value with shape [N] (scalar atoms). Returns null
// (→ caller bails) for vector atoms (shape length > 1) or anything else.
function _atomArray(v: any, N: number): Float64Array | null {
  if (v instanceof Float64Array && v.length === N) return v;
  if (v && Array.isArray(v.shape) && v.data instanceof Float64Array) {
    // Bail on complex values — the compiler handles real scalar atoms only.
    // A complex Value carries v.im (the imaginary part); passing only v.data
    // (the real part) to the loop would give wrong results for ops like abs2.
    if (v.dtype === 'complex' || v.im instanceof Float64Array) return null;
    if (v.shape.length === 1 && v.shape[0] === N) return v.data;
  }
  return null;
}

// Execute a Plan for one call. Returns Float64Array(N), or null if a
// runtime precondition fails (vector-atom ref, non-numeric fold) — the
// caller then falls back to the interpreter.
function runPlan(plan: Plan, refArrays: any, baseEnv: any, overlay: any, N: number): Float64Array | null {
  const A = new Array(plan.atomRefs.length);
  for (let k = 0; k < plan.atomRefs.length; k++) {
    const arr = _atomArray(refArrays ? refArrays[plan.atomRefs[k]] : undefined, N);
    if (arr === null) return null;
    A[k] = arr;
  }
  // Fold env: baseEnv with overlay overriding (matches _perAtomFallback).
  let foldEnv = baseEnv || {};
  if (overlay && Object.keys(overlay).length > 0) foldEnv = Object.assign({}, foldEnv, overlay);
  const Cc = new Array(plan.foldIRs.length);
  for (let j = 0; j < plan.foldIRs.length; j++) {
    const c = _evaluateExpr(plan.foldIRs[j], foldEnv);
    if (typeof c !== 'number' && typeof c !== 'boolean') return null;  // non-scalar fold → bail
    Cc[j] = +c;
  }
  const out = new Float64Array(N);
  return plan.loopFn(SCALAR_OPS, A, Cc, out, N);
}

module.exports = {
  initCompiler, _hasPerAtomRef, _COMPILE_ARITY, SCALAR_OPS, SCALAR_INLINE, _scalarSource,
  compilePlan, runPlan, scalarBroadcastOp,
};
