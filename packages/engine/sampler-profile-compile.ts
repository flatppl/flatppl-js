'use strict';

// =====================================================================
// sampler-profile-compile.ts — single-point compiler for reusable bodies
// =====================================================================
//
// A profile plot evaluates ONE inlined body at many points of a swept
// axis. `worker.profileN` mode 'function' calls `sampler.evaluateExpr`
// once per point, so it re-walks the whole tree every point: on the
// Dalitz `intensity_fn` body that is 5283 node visits of which only 176
// are structurally distinct. This module compiles the body ONCE per
// sweep into a tree of closures and calls it per point.
//
// NOT the same component as `sampler-eval-compile.ts`. That one serves
// `evaluateExprN`, the per-atom BATCHED path, emits one fused numeric
// loop, and bails whole-tree on any op outside the real scalar subset.
// A function-mode profile never enters it. This one is single-point,
// never bails (an op it does not specialise becomes an opaque closure
// calling the interpreter's own `evaluateCall`), and its main lever is
// common-subexpression elimination across a point, which a fused numeric
// loop cannot express.
// Ordinary broadcasts and scans also use a plan, with a fresh generation
// per cell or scan step.
//
// Two levers, both measured separately (see flatppl-dev/decisions-log.md):
//   1. Closure conversion — the per-node `switch (ir.kind)`, the
//      `ir.target.ns` probes, the `op in ARITH_OPS` test, the
//      `ops.isDeclared` lookup and the arity branch all move from run
//      time to compile time.
//   2. Per-point memoisation of repeated pure subtrees.
//
// Dependencies (ARITH_OPS, evaluateExpr, evaluateCall, resolveConst) are
// injected by `initProfileCompiler()` from sampler.ts — same pattern as
// sampler-eval-compile, and for the same reason: it avoids a require
// cycle and keeps those internals unexported.

const opsModule = require('./ops.ts');
const { mayCheck } = require('./ir-walk.ts');
const { getOptimization } = require('./perf-config.ts');
// Plain number ops, equal bit for bit to ARITH_OPS and `ops.dispatch` on
// numbers (test/fused-loop-scalar-ops.test.ts). A call whose arguments are
// all numbers at a point takes them instead of the polymorphic entry or the
// variant dispatcher.
const { SCALAR_OPS: _SCALAR } = require('./sampler-eval-compile.ts');
// Default ON; off compiles the old paths only (perf baselines).
let _SCALAR_FAST = true;
function _setScalarFastPath(on: boolean) { _SCALAR_FAST = !!on; }

let _OPS: any = null;
let _OPS_UNGUARDED: any = null;
let _evaluateExpr: any = null;
let _evaluateCall: any = null;
let _resolveConst: any = null;
let _getField: any = null;

function initProfileCompiler(deps: any): void {
  _OPS = deps.ARITH_OPS;
  _OPS_UNGUARDED = deps.ARITH_OPS_UNGUARDED;
  _evaluateExpr = deps.evaluateExpr;
  _evaluateCall = deps.evaluateCall;
  _resolveConst = deps.resolveConst;
  _getField = deps.getField;
}

// Ops that read or advance RNG state, or whose value otherwise depends
// on something other than the env. A subtree containing one of these is
// never memoised. A call with a `target` (a user function or a
// cross-module call) is treated the same way: its body is resolved from
// the env at run time, so nothing here can see whether it is pure.
const _IMPURE_OPS: Record<string, true> = {
  rand: true, rand_succ: true, rnginit: true, rngstate: true,
  builtin_sample: true,
};

// =====================================================================
// Structural identity
// =====================================================================
//
// CSE needs to know when two DISTINCT node objects denote the same
// expression. Each subtree gets an integer id: equal ids mean deep-equal
// subtrees (`loc` excluded).
//
// The id of a node is interned from a signature covering every own
// enumerable field except `loc`: an integer tuple of a leading tag, then
// interned field-name / child-id pairs in field-name order. Enumerating
// the fields generically rather than from a per-op list of "the fields
// that matter" is deliberate — a forgotten field would make two
// different expressions share an id, and the failure mode is a silently
// wrong number rather than an error.
//
// Two properties of that encoding are load-bearing, and both were paid
// for in measurement:
//   - The signature holds child IDS, not child signatures. Nesting the
//     signatures makes the root's O(tree), so interning every node costs
//     O(tree^2) — on the inlined Dalitz body that measured EIGHT TIMES
//     SLOWER than the interpreter this exists to beat.
//   - The signature is an integer tuple, not a string. Hashing the tuple
//     and comparing candidates elementwise allocates nothing, and the
//     analysis runs inside the sweep it is shortening.
//
// Purity and free-axis are properties of the structure, so they are
// cached per id and computed in the same bottom-up pass.
type Analysis = {
  names: Map<string, number>;    // field name / primitive → small int
  buckets: Map<number, number[]>;// tuple hash → candidate ids
  parts: number[][];             // id → its tuple
  byNode: WeakMap<object, number>;
  next: number;
  pure: boolean[];
  freeAxis: boolean[];
  // Occurrences of each CALL structure, indexed by id and pre-set to 0 by
  // `_intern`. An array rather than a Map so the read in pass 2 needs no
  // absent-key default.
  callCounts: number[];
};

function newAnalysis(): Analysis {
  return { names: new Map(), buckets: new Map(), parts: [],
           byNode: new WeakMap(), next: 0,
           pure: [], freeAxis: [], callCounts: [] };
}

const _TAG_ARRAY = -1;
const _TAG_OBJECT = -2;

function _nameId(An: Analysis, s: string): number {
  const hit = An.names.get(s);
  if (hit !== undefined) return hit;
  const id = An.names.size;
  An.names.set(s, id);
  return id;
}

// A payload primitive interns through the same name table. `-0` needs
// its own key: `String(-0)` is "0", and the two are not interchangeable
// in a literal (1/-0 is -Infinity).
function _primId(An: Analysis, v: any): number {
  const key = typeof v === 'number' && Object.is(v, -0)
    ? 'p#number:-0'
    : 'p#' + typeof v + ':' + String(v);
  return _nameId(An, key);
}

// Field names of `v` worth signing, sorted. `loc` is excluded so two
// occurrences of the same expression at different source positions share
// an id.
function _sortedFields(v: any): string[] {
  const names: string[] = [];
  for (const k in v) {
    if (!Object.prototype.hasOwnProperty.call(v, k)) continue;
    if (k === 'loc') continue;
    names.push(k);
  }
  return names.sort();
}

// Intern `v` (an IR node, an array, or a payload primitive) and return
// its id, filling in the purity and free-axis facts for that id.
function _idOf(v: any, An: Analysis): number {
  if (v === null || typeof v !== 'object') {
    const pid = _primId(An, v);
    return _intern(An, [_TAG_OBJECT - 1, pid], true, false);
  }
  const seen = An.byNode.get(v);
  if (seen !== undefined) {
    if (v.kind === 'call') An.callCounts[seen]++;
    return seen;
  }
  let pure = true;
  let freeAxis = false;
  const parts: number[] = [];
  if (Array.isArray(v)) {
    parts.push(_TAG_ARRAY);
    for (let i = 0; i < v.length; i++) {
      const cid = _idOf(v[i], An);
      parts.push(cid);
      if (!An.pure[cid]) pure = false;
      if (An.freeAxis[cid]) freeAxis = true;
    }
  } else {
    parts.push(_TAG_OBJECT);
    const names = _sortedFields(v);
    for (let i = 0; i < names.length; i++) {
      const cid = _idOf(v[names[i]], An);
      parts.push(_nameId(An, names[i]), cid);
      if (!An.pure[cid]) pure = false;
      if (An.freeAxis[cid]) freeAxis = true;
    }
    if (v.kind === 'call') {
      // A targeted call resolves its body from the env at run time, so
      // nothing here can see whether that body is pure.
      if (v.target || _IMPURE_OPS[v.op] === true) pure = false;
      // An `aggregate` consumes the axis labels in its body structurally
      // (the lowering permutes and reduces whole tensors; nothing sets
      // `env.__axisEnv`), so those labels are bound, not free.
      if (v.op === 'aggregate') freeAxis = false;
    } else if (v.kind === 'axis') {
      // Outside an aggregate an axis node throws — "axes are not
      // values", spec §05. Never a memoisation candidate.
      freeAxis = true;
    }
  }
  const id = _intern(An, parts, pure, freeAxis);
  An.byNode.set(v, id);
  if (v.kind === 'call') An.callCounts[id]++;
  return id;
}

function _hashParts(parts: number[]): number {
  let h = 0x811c9dc5;
  for (let i = 0; i < parts.length; i++) {
    h ^= parts[i] + 0x9e3779b9;
    h = Math.imul(h, 0x01000193);
  }
  return h | 0;
}

function _samePartsAs(An: Analysis, id: number, parts: number[]): boolean {
  const other = An.parts[id];
  if (other.length !== parts.length) return false;
  for (let i = 0; i < parts.length; i++) if (other[i] !== parts[i]) return false;
  return true;
}

function _intern(An: Analysis, parts: number[], pure: boolean, freeAxis: boolean): number {
  const h = _hashParts(parts);
  let bucket = An.buckets.get(h);
  if (bucket !== undefined) {
    for (let i = 0; i < bucket.length; i++) {
      if (_samePartsAs(An, bucket[i], parts)) return bucket[i];
    }
  } else {
    bucket = [];
    An.buckets.set(h, bucket);
  }
  const id = An.next++;
  An.parts[id] = parts;
  An.pure[id] = pure;
  An.freeAxis[id] = freeAxis;
  An.callCounts[id] = 0;
  bucket.push(id);
  return id;
}

// Pass 1. `_idOf` tallies a call node once per edge that reaches it, so
// the id walk IS the occurrence count and no second traversal is needed
// (the tree is large enough that a second walk showed up in the sweep
// this compiler exists to shorten). A slot then goes only to a structure
// that occurs more than once. Leaf kinds are never counted: a memo read
// costs more than re-reading a literal or an env slot.
//
// The count under-reports a subtree hanging off a REPEATED node object,
// because the walk stops at the repeat. That only ever withholds a slot,
// and withholding it costs nothing: the ancestor's own slot already
// stops the descendant from being re-evaluated.
function _analyse(ir: any, An: Analysis): void {
  _idOf(ir, An);
}

// =====================================================================
// Session
// =====================================================================
//
// One session per sweep. It owns the memo slots, so slots are shared by
// every tree compiled in the session — the outer body and any aggregate
// body reached through `env.__bodyEval`.
//
// A slot hit requires BOTH the current generation (bumped once per
// point) and the same env OBJECT the value was computed under. The env
// guard is what makes sharing across trees safe without a scope
// analysis: a binder (a user-function call, a `reduce` element env)
// builds its env with `Object.assign({}, env)`, so a subtree evaluated
// under a different set of bindings arrives with a different env object
// and recomputes. Broadcast cells and profile points bump the generation
// before rebinding an environment. Other mutable binder loops keep an
// interpreter boundary, so their bodies never use an outer point's memo.
type Session = {
  g: number;
  hasBindings: boolean;
  slots: number;
  idToSlot: Map<number, number>;
  An: Analysis;
  gen: number[];
  envs: any[];
  vals: any[];
  kinds: number[];
  projections: Map<number, (env: any) => any> | null;
  compiled: WeakMap<object, any> | null;   // built on first aggregate re-entry
};

function newSession(hasBindings: boolean): Session {
  return {
    g: 1, hasBindings, slots: 0, idToSlot: new Map(), An: newAnalysis(),
    gen: [], envs: [], vals: [], kinds: [], projections: null, compiled: null,
  };
}

// =====================================================================
// Memo wrapper
// =====================================================================
//
// Cache numbers and booleans, scalar complex values, dense Float64Array
// vectors and Values (`{shape, data, …}`). Nothing else — a record,
// a tuple, a JS array or a `__table__` is left uncached rather than
// reasoned about.
//
// Every cached OBJECT is handed out as a fresh wrapper, so each
// occurrence receives its own object exactly as the interpreter's
// per-occurrence construction would. That matters twice: an in-place
// write through one occurrence cannot reach the others, and a reference
// comparison downstream still sees two distinct objects.
//
// A Value's wrapper shares the `data` (and `im`) buffer and copies only
// the small `shape` array. Sharing the buffer is the engine's own
// convention for a non-copying result — `value.transpose` is defined to
// alias it (value.test.ts, "transpose is laziness-only") — and no engine
// module writes into a buffer it received.
const _CACHE_NONE = 0, _CACHE_PRIM = 1, _CACHE_COMPLEX = 2, _CACHE_VALUE = 3, _CACHE_VECTOR = 4;

function _cacheKind(v: any): number {
  const t = typeof v;
  if (t === 'number' || t === 'boolean') return _CACHE_PRIM;
  if (v === null || t !== 'object') return _CACHE_NONE;
  if (v instanceof Float64Array) return _CACHE_VECTOR;
  if (Array.isArray(v.shape) && v.data instanceof Float64Array) return _CACHE_VALUE;
  if (typeof v.re === 'number' && typeof v.im === 'number'
      && Object.keys(v).length === 2) return _CACHE_COMPLEX;
  return _CACHE_NONE;
}

function _rewrap(kind: number, c: any): any {
  if (kind === _CACHE_PRIM) return c;
  if (kind === _CACHE_VECTOR) return c.subarray();
  if (kind === _CACHE_COMPLEX) return { re: c.re, im: c.im };
  const out = Object.assign({}, c);
  out.shape = c.shape.slice();
  return out;
}

function _memoise(inner: any, slot: number, S: Session): any {
  return function (env: any): any {
    if (S.gen[slot] === S.g && S.envs[slot] === env) {
      return _rewrap(S.kinds[slot], S.vals[slot]);
    }
    const v = inner(env);
    const kind = _cacheKind(v);
    if (kind === _CACHE_NONE) return v;
    S.gen[slot] = S.g; S.envs[slot] = env; S.kinds[slot] = kind;
    S.vals[slot] = kind === _CACHE_PRIM ? v : _rewrap(kind, v);
    return v;
  };
}

// =====================================================================
// Compilation
// =====================================================================

function _compileNode(node: any, S: Session): any {
  if (node === null || typeof node !== 'object' || typeof node.kind !== 'string') {
    // Not an IR node — let the interpreter produce its own error.
    return function (env: any) { return _evaluateExpr(node, env); };
  }
  const raw = _compileByKind(node, S);
  if (node.kind !== 'call') return raw;
  // Reading a field of a bound reference costs less than a memo lookup.
  // Keep the referenced value itself, as the interpreter does.
  if (getOptimization('evaluate.recordBodies') && !node.target
      && node.op === 'get_field' && node.args?.length === 2
      && node.args[0]?.kind === 'ref' && node.args[1]?.kind === 'lit'
      && typeof node.args[1].value === 'string') return raw;
  const An = S.An;
  // Read the id WITHOUT `_idOf`: that call tallies an occurrence, so
  // asking it here would push every unique node's count to 2 and hand
  // out a slot to subtrees that never repeat. Pass 1 has already visited
  // every node reachable from the root, so the entry is present — and a
  // missing one falls out through the count test below anyway.
  const id = An.byNode.get(node) as number;
  if (An.callCounts[id] < 2) return raw;
  if (!An.pure[id] || An.freeAxis[id]) return raw;
  let slot = S.idToSlot.get(id);
  if (slot === undefined) { slot = S.slots++; S.idToSlot.set(id, slot); }
  return _memoise(raw, slot, S);
}

function _compileByKind(node: any, S: Session): any {
  switch (node.kind) {
    case 'lit': {
      const v = node.value;
      return function () { return v; };
    }
    case 'const': {
      const name = node.name;
      // `pi` / `e` / `inf` / `-inf` are numbers and fold. `im` returns a
      // fresh `{re, im}` per call in the interpreter, so keep the call.
      const probe = _resolveConst(name);
      if (typeof probe === 'number') return function () { return probe; };
      return function () { return _resolveConst(name); };
    }
    case 'ref': {
      const name = node.name;
      const ns = node.ns;
      return function (env: any) {
        // Flagged like sampler.ts `resolveRef`: no value here, not a failure.
        if (env == null || !(name in env)) {
          const unbound: any = new Error(
            `evaluateExpr: unbound ${ns} reference '${name}' — env must ` +
            `provide values for all upstream-resolved names`
          );
          unbound.flatpplUnresolvedRef = true;
          unbound.flatpplRefName = name;
          throw unbound;
        }
        return env[name];
      };
    }
    case 'axis': {
      const name = node.name;
      return function (env: any) {
        const axisEnv = env && env.__axisEnv;
        if (!axisEnv || !(name in axisEnv)) {
          throw new Error(`evaluateExpr: axis '.${name}' is not in scope ` +
            `(legal only inside aggregate(...))`);
        }
        return axisEnv[name];
      };
    }
    case 'call':
      return _compileCall(node, S);
    default:
      return function (env: any) { return _evaluateExpr(node, env); };
  }
}

function _compileCall(node: any, S: Session): any {
  // A targeted call (user function or cross-module) resolves its body
  // from the env at run time — opaque.
  if (node.target && node.target.ns) return _opaque(node, S);
  const op = node.op;
  if (op === 'ifelse' && node.args?.length === 3) {
    if (mayCheck(node.args[1]) || mayCheck(node.args[2])) return _opaque(node, S);
    const [condition, whenTrue, whenFalse] = node.args.map((arg: any) => _compileNode(arg, S));
    return function (env: any) { return condition(env) ? whenTrue(env) : whenFalse(env); };
  }
  if (getOptimization('evaluate.recordBodies')) {
    if (op === 'get_field' && node.args?.length === 2) {
      const record = node.args[0];
      const object = record?.kind === 'call' && record.op === 'record' && !record.target
          && !record.args?.length && Array.isArray(record.fields)
        ? _projectionSource(record, S) : _compileNode(record, S);
      if (node.args[1]?.kind === 'lit' && typeof node.args[1].value === 'string') {
        const key = node.args[1].value;
        return function (env: any) { return _getField(object(env), key); };
      }
      const key = _compileNode(node.args[1], S);
      return function (env: any) { return _getField(object(env), key(env)); };
    }
    if (op === 'record' && Array.isArray(node.fields)
        && !(node.fields.length === 0 && node.args?.length === 1)) {
      return _compileRecordFields(node.fields, S);
    }
  }
  // Anything without an ARITH_OPS entry is opaque. That INCLUDES the
  // higher-order ops — `aggregate`, `broadcast`, `reduce`, `scan`,
  // `filter` — which `evaluateCall` dispatches through
  // `ops.dispatchHigherOrder` before its arithmetic arm and which are
  // deliberately absent from ARITH_OPS.
  if (!(op in _OPS)) return _opaque(node, S);
  const rawArgs = node.args;
  const n = rawArgs == null ? 0 : rawArgs.length;
  // `evaluateCall`'s arithmetic arm builds its argument list from
  // `ir.args` alone and ignores kwargs, so compile the same way.
  const declared = opsModule.isDeclared(op) === true;
  // A §07 collection-domain head refuses a record or scalar first argument, located at its call.
  const cdh = require('./collection-domain-heads.ts');
  const guarded = cdh.COLLECTION_DOMAIN_HEADS.has(op);
  const secondSlot = guarded && cdh.collectionSlotsFor(op).includes(1);
  const refuse = cdh.refuseNonCollectionSlot;
  const raw = guarded ? _OPS_UNGUARDED[op] : null;
  const loc = node.loc;
  if (n === 1) {
    const a0 = _compileNode(rawArgs[0], S);
    if (guarded) {
      return function (env: any) {
        const x = a0(env);
        refuse(op, 0, x, loc);
        return declared ? opsModule.dispatch(op, [x]) : raw(x);
      };
    }
    const f = declared ? null : _OPS[op];
    const sf = _SCALAR_FAST ? _SCALAR[op] : undefined;
    if (sf) {
      return function (env: any) {
        const x = a0(env);
        if (typeof x === 'number') return sf(x);
        return declared ? opsModule.dispatch(op, [x]) : f(x);
      };
    }
    if (declared) {
      return function (env: any) { return opsModule.dispatch(op, [a0(env)]); };
    }
    return function (env: any) { return f(a0(env)); };
  }
  if (n === 2) {
    const a0 = _compileNode(rawArgs[0], S);
    const a1 = _compileNode(rawArgs[1], S);
    if (guarded) {
      return function (env: any) {
        const x = a0(env);
        refuse(op, 0, x, loc);
        const y = a1(env);
        if (secondSlot) refuse(op, 1, y, loc);
        return declared ? opsModule.dispatch(op, [x, y]) : raw(x, y);
      };
    }
    const f = declared ? null : _OPS[op];
    const sf = _SCALAR_FAST ? _SCALAR[op] : undefined;
    if (sf) {
      return function (env: any) {
        const x = a0(env), y = a1(env);
        if (typeof x === 'number' && typeof y === 'number') return sf(x, y);
        return declared ? opsModule.dispatch(op, [x, y]) : f(x, y);
      };
    }
    if (declared) {
      return function (env: any) { return opsModule.dispatch(op, [a0(env), a1(env)]); };
    }
    return function (env: any) { return f(a0(env), a1(env)); };
  }
  if (n === 3 && _SCALAR_FAST && _SCALAR[op]) {
    const a0 = _compileNode(rawArgs[0], S);
    const a1 = _compileNode(rawArgs[1], S);
    const a2 = _compileNode(rawArgs[2], S);
    const f = declared ? null : _OPS[op];
    const sf = _SCALAR[op];
    return function (env: any) {
      const x = a0(env), y = a1(env), z = a2(env);
      if (typeof x === 'number' && typeof y === 'number' && typeof z === 'number') return sf(x, y, z);
      return declared ? opsModule.dispatch(op, [x, y, z]) : f(x, y, z);
    };
  }
  return _compileVariadic(op, rawArgs, S, declared);
}

// A projection needs all eager fields, including errors in unselected ones.
// Compile one producer for all its readers. Keep the record private to field
// reads and observe the same point, scope and purity rules as a numeric slot.
function _projectionSource(record: any, S: Session): (env: any) => any {
  const id = S.An.byNode.get(record);
  if (id === undefined || S.An.callCounts[id] < 2) return _compileRecordFields(record.fields, S);
  const plans = S.projections ??= new Map();
  const known = plans.get(id);
  if (known) return known;
  const build = _compileRecordFields(record.fields, S);
  let read = build;
  if (S.An.pure[id] && !S.An.freeAxis[id]) {
    const slot = S.slots++;
    read = (env: any) => {
      if (S.gen[slot] !== S.g || S.envs[slot] !== env) {
        S.vals[slot] = build(env);
        S.gen[slot] = S.g;
        S.envs[slot] = env;
      }
      return S.vals[slot];
    };
  }
  plans.set(id, read);
  return read;
}

/** Compile §03 record fields at fixed call sites, retaining eager evaluation. */
function _compileRecordFields(fields: any[], S: Session): any {
  const names = fields.map((field: any) => field.name);
  const values = fields.map((field: any) => _compileNode(field.value, S));
  if (names.length && names.every((name: any) => typeof name === 'string'
      && name !== '__proto__' && name !== '__table__')) {
    const statements = names.map((name: string, i: number) =>
      'out[' + JSON.stringify(name) + '] = values[' + i + '](env);');
    try {
      // Emit only literal property names and indices; child closures retain
      // their original evaluation, errors, and memoization.
      // eslint-disable-next-line no-new-func
      return new Function('values', '"use strict"; return function (env) {'
        + 'const out = {};' + statements.join('') + 'return out;};')(values);
    } catch (error) {
      // CSP can prohibit string compilation while allowing ordinary closures.
      if (!(error instanceof EvalError)) throw error;
    }
  }
  return function (env: any) {
    const out: Record<string, any> = {};
    for (let i = 0; i < names.length; i++) out[names[i]] = values[i](env);
    return out;
  };
}

// Arity 0 and 3-plus. Split from the arity-1/2 arms so the hot closures
// there hold a fixed-length argument literal and no loop.
function _compileVariadic(op: string, rawArgs: any[] | null | undefined,
                         S: Session, declared: boolean): any {
  const cs: any[] = [];
  const n = rawArgs == null ? 0 : rawArgs.length;
  for (let i = 0; i < n; i++) cs.push(_compileNode((rawArgs as any[])[i], S));
  if (declared) {
    return function (env: any) {
      const args: any[] = [];
      for (let i = 0; i < cs.length; i++) args.push(cs[i](env));
      return opsModule.dispatch(op, args);
    };
  }
  const f = _OPS[op];
  return function (env: any) {
    const args: any[] = [];
    for (let i = 0; i < cs.length; i++) args.push(cs[i](env));
    return f(...args);
  };
}

// Everything the compiler does not specialise runs through the
// interpreter's own `evaluateCall`, on the same node, so its behaviour
// and its error messages are unchanged. The children of an opaque node
// re-enter through the evaluator hook where its scope remains valid.
function _opaque(node: any, S: Session): any {
  const decl = opsModule.lookup(node.op);
  // Scan may inherit precomputed query bindings: its private callback plan
  // advances each step. Ordinary expression plans retain their cheaper small
  // snapshots. Reduce/filter never advance a callback memo generation.
  const separateScope = decl && decl.kind === 'higher-order'
    && node.op !== 'broadcast' && node.op !== 'aggregate' && !(node.op === 'scan' && S.hasBindings);
  return function (env: any) {
    const callEnv = separateScope && env
      && Object.prototype.hasOwnProperty.call(env, '__bodyEval')
      && typeof env.__bodyEval === 'function'
      ? require('./sampler.ts').copyEnv(env, { __bodyEval: undefined }) : env;
    return _evaluateCall(node, callEnv);
  };
}

// =====================================================================
// Public entry
// =====================================================================

// Compile `ir` for repeated single-point evaluation. Returns
//   { evalPoint(env), nextPoint(), stats() }
// `nextPoint()` invalidates the memo slots; call it before each point.
// Every body is compiled — there is deliberately NO small-body bail.
// A size threshold was written and measured: it cost 7 to 11 % on the
// small bodies it was meant to protect (0/13 pairs on three cases),
// because probing the node count is itself a walk and the bodies at
// stake evaluate in tens of nanoseconds. It made the one case that
// compiling had slowed (`minimal.flatppl` `f_sqrt`, -5.5 % on a 14 us
// sweep) worse, and it turned two 1.3x WINS into losses. Do not add it
// back without measuring the small cases too.
function compileProfileBody(ir: any, bindings: { name: string; ir: any }[] = []): any {
  const S = newSession(bindings.length > 0);
  // Query bindings arrive in dependency order. A shared subtree gets one slot per point.
  for (const binding of bindings) _analyse(binding.ir, S.An);
  _analyse(ir, S.An);
  const steps = bindings.map(({ name, ir }) => ({ name, evaluate: _compileNode(ir, S) }));
  const root = _compileNode(ir, S);
  // Bodies reached through the aggregate lowering compile lazily into
  // the SAME session, so their repeated subtrees share the outer body's
  // slots whenever they arrive with the same env object.
  const bodyEval = function (bodyIR: any, env: any): any {
    if (bodyIR === null || typeof bodyIR !== 'object') {
      return _evaluateExpr(bodyIR, env);
    }
    if (S.compiled === null) S.compiled = new WeakMap();
    let fn = S.compiled.get(bodyIR);
    if (fn === undefined) {
      _analyse(bodyIR, S.An);
      fn = _compileNode(bodyIR, S);
      S.compiled.set(bodyIR, fn);
    }
    return fn(env);
  };
  return {
    bodyEval,
    evalPoint: steps.length ? function (env: any) {
      for (const { name, evaluate } of steps) env[name] = evaluate(env);
      return root(env);
    } : root,
    nextPoint: function () { S.g++; },
    // Reusable plans must not retain runtime environments or tensor buffers.
    clearMemo: function () {
      S.gen.length = 0;
      S.envs.length = 0;
      S.vals.length = 0;
      S.kinds.length = 0;
    },
    stats: function () {
      return { slots: S.slots, distinctSubtrees: S.An.next, compiled: true };
    },
  };
}

module.exports = {
  initProfileCompiler, compileProfileBody, _setScalarFastPath,
  // The numeric program compiler shares the IR identity used by profiles.
  newAnalysis, _idOf,
  // Exported for tests.
  _analyse, _cacheKind, _rewrap,
  _hashParts, _intern, _samePartsAs,
  _CACHE_NONE, _CACHE_PRIM, _CACHE_COMPLEX, _CACHE_VALUE, _CACHE_VECTOR,
};
