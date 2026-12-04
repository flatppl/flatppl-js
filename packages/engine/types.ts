'use strict';

// FlatPIR type representation, helpers, and built-in signature registry.
//
// This module mirrors §sec:flatpir of the FlatPPL design spec.
// It is the single source of truth for "what kind of thing is this
// expression?" — analyzer.js, orchestrator.js, and the visualizer all
// query this module rather than each maintaining their own ad-hoc
// classification (was: isMeasureExpr, MEASURE_PRODUCING, the
// orchestrator's argSignature, etc.).
//
// Scope
// ============================
// Implemented categories:
//   %deferred, (%failed reason), %any, (%scalar prim), (%array rank shape elem),
//   (%record fields), (%tuple elems), (%measure domain), and a polymorphic
//   type variable used inside built-in signatures.
//
// Deferred until features land:
//   %kernel, %function, %likelihood, %table, %module — added when the
//   corresponding language constructs become first-class in the engine.
//
// What's NOT here (per spec §sec:flatpir):
//   * Set membership (posreals, unitinterval, etc.). Those live structurally
//     in the expression as `elementof`/`Lebesgue(support=…)` calls and are
//     consulted at runtime, not in the type system.
//   * Refinement types (sign, range). Out of scope by design.
//   * Phase information. Already lives separately in analyzer.computePhases.
//
// Interface
// =========
// The exports below split into three groups:
//   * Type constructors: deferred(), failed(), any(), scalar(), array(),
//     record(), tuple(), measure(), tvar(). Plus the constants REAL,
//     INTEGER, BOOLEAN, COMPLEX, STRING.
//   * Type operations: equal(), substitute(), unify(), show(), isMeasure(),
//     isValue().
//   * Built-in signatures: signatureOf(opName) returns a fresh-instantiated
//     signature object {args, kwargs, result, variadic} that callers use to
//     check argument types and infer the result type at a call site.

// =====================================================================
// Type constructors
//
// Every type carries a `kind` discriminator. Plain objects rather than
// classes — easier to JSON-serialize for FlatPIR roundtripping and
// cheaper to allocate in the inner inference loop.
// =====================================================================

function deferred()     { return { kind: 'deferred' }; }
function failed(reason: any) { return { kind: 'failed', reason }; }
function any()          { return { kind: 'any' }; }

/** Scalar type. `prim` ∈ {'real','integer','boolean','complex','string'}. */
function scalar(prim: any)   { return { kind: 'scalar', prim }; }

/** Array type. `rank` is a positive integer literal. `shape` is an array
 *  of length `rank`; each entry is a positive integer or '%dynamic'.
 *  `elem` is the element type (a Type, often scalar). */
function array(rank: any, shape: any, elem: any) { return { kind: 'array', rank, shape, elem }; }

/** Transposed-vector type (spec §03; FlatPIR `%tvector`).
 *  Distinct from `array(1, [length], elem)`: the spec formalises
 *  transposed vectors as a separate value type from non-transposed
 *  ones, distinguished by orientation. Used so that the return type of
 *  `*` is inferable at the type level:
 *    `transposed_vector(n) * vector(n) → scalar`         (inner product)
 *    `vector(m) * transposed_vector(n) → matrix(m, n)`   (outer product)
 *    `transposed_vector(n) * matrix(n, p) → transposed_vector(p)`
 *    `transpose(vector(n)) → transposed_vector(n)`       (and inverse)
 *
 *  At runtime the orientation is captured by the Klein-4 tag on Value
 *  (engine/value.js); type-level we use this distinct constructor. */
function tvector(length: any, elem: any) { return { kind: 'tvector', length, elem }; }

/** Record type. `fields` is a plain object mapping field name → Type. */
function record(fields: any) { return { kind: 'record', fields }; }

/** Tuple type. `elems` is an array of element Types (length ≥ 2 per spec). */
function tuple(elems: any)   { return { kind: 'tuple', elems }; }

/** Table type per spec §03 §11. `columns` is an ordered object mapping
 *  column name → COLUMN type. A vector column maps to its ELEMENT type
 *  (a scalar, or an array for a vector-of-arrays column); a table-valued
 *  column (spec §03: "each column is a vector or a table") maps to the
 *  sub-table TYPE (`kind: 'table'`) of the same row count. A column type
 *  of `kind: 'table'` therefore unambiguously denotes a table column —
 *  a vector column's element is never a table. `nrows` is the row count
 *  (a positive integer or the literal '%dynamic' when not statically
 *  known). Row indexing yields a record over the same column names (table
 *  columns become nested records — see `rowRecordType`); column access
 *  yields the column as a vector, or the sub-table for a table column. */
function table(columns: any, nrows: any) { return { kind: 'table', columns, nrows }; }

/** The record type of a single row of a table (spec §03: "Each row of a
 *  table is a record; if some columns of the table are tables themselves,
 *  the corresponding entries of the row records are records themselves").
 *  A vector column contributes its element type; a table-valued column
 *  contributes the row record of THAT sub-table, recursively. */
function rowRecordType(t: any): any {
  const fields: Record<string, any> = {};
  for (const k in t.columns) {
    const c = t.columns[k];
    fields[k] = (c && c.kind === 'table') ? rowRecordType(c) : c;
  }
  return record(fields);
}

/**
 * Closed measure over a value domain.
 *
 * The `opts` argument carries optional three-shape decomposition of
 * the variate's axes (P2; engine-concepts §18.2 / §20.10):
 *
 *  - `eventShape`: dimensions of a single variate (the measure's
 *    intrinsic dimensionality). `[]` for scalar distributions; `[k]`
 *    for `MvNormal` / `Dirichlet` over k-vectors; etc.
 *  - `sampleShape`: iid replicate axes introduced by `iid(M, n…)`.
 *  - `batchShape`: conditionally-independent axes introduced by
 *    `broadcast(K, args…)` and similar kernel-broadcast contexts.
 *
 * The full variate shape is `sampleShape ++ batchShape ++
 * eventShape`; the existing `domain` field already encodes that
 * concatenation as an array type. The new fields are PURELY ADDITIVE
 * metadata for engine layers that want to reason about the
 * decomposition (P1 dispatch variants, future fusion-thread (a) /
 * (b) work). Consumers MUST tolerate missing fields — only the
 * populated cases carry them today.
 */
function measure(domain: any, opts?: any) {
  const t: any = { kind: 'measure', domain };
  if (opts) {
    if (opts.sampleShape !== undefined) t.sampleShape = opts.sampleShape;
    if (opts.batchShape  !== undefined) t.batchShape  = opts.batchShape;
    if (opts.eventShape  !== undefined) t.eventShape  = opts.eventShape;
    // Total-mass class (spec §11 `(%measure … (%mass m))`): the
    // strongest statically known class of the measure's total mass
    // (`MASS_*` below). Additive metadata like the shape triple —
    // unify ignores it (domains only); inference fills it (typeinfer
    // `inferMassClass`). Absent ⇒ MASS_DEFERRED (not yet inferred).
    if (opts.mass !== undefined) t.mass = opts.mass;
  }
  return t;
}

// Total-mass classes (spec §11 "Total-mass classes"; mirrors the Rust
// `Mass` enum + engine-concepts §17.3 normalization domain). A strict
// hierarchy: LOCALLY_FINITE means *infinite* total mass that is finite
// on every bounded set (a locally-finite measure with finite total
// mass is FINITE).
const MASS_DEFERRED      = 'deferred';       // not yet inferred
const MASS_NULL          = 'null';           // the zero measure
const MASS_NORMALIZED    = 'normalized';     // total mass one (a probability measure)
const MASS_FINITE        = 'finite';         // finite total mass (possibly zero)
const MASS_LOCALLY_FINITE = 'locallyfinite'; // infinite total mass, finite on bounded sets
const MASS_UNKNOWN       = 'unknown';        // nothing beyond s-finiteness known

/** Type variable, used inside polymorphic signatures (e.g. weighted's T).
 *  `id` is a string identifier; instantiation gives every signature a
 *  fresh batch of variables so two call sites can't accidentally share. */
function tvar(id: any)       { return { kind: 'var', id }; }

/** User-defined function. `inputs` is an array of `{name, type}` for
 *  the function's parameters; `result` is the body's inferred type.
 *
 *  FlatPIR canonical form is `(%function (%inputs <name>...))` —
 *  carrying parameter names only, with the result type recomputed at
 *  each call site by traversing the body. We carry `result` as an
 *  engine-internal extension because for our purposes the body's
 *  result type is fixed at definition time (we don't yet support
 *  per-call-site polymorphism that varies with input types). When/if
 *  we add full polymorphism, this stays type-checked: `result` becomes
 *  the *generic* result of the body, and call-site inference
 *  specialises it. */
function funcType(inputs: any, result: any)   { return { kind: 'function', inputs, result }; }

/** Ordinary application chooses positional eligibility before checking domains.
 * Reified IR and runtime descriptors use `params`; inferred types use `inputs`.
 * An absent ordering flag is the explicit/ordinary ordered interface. */
function acceptsPositional(callable: any, count: number): boolean {
  if (callable.orderedInputs === false) return false;
  const inputs = callable.inputs || callable.params;
  const arity = inputs?.length || 0;
  let required = callable.minArgs ?? arity;
  // Runtime params are names and are all required. Only inferred input
  // descriptors can carry per-input optionality; avoid allocating per call.
  if (callable.minArgs == null && callable.inputs) {
    for (const input of inputs) if (input.optional) required--;
  }
  return count >= required && (callable.variadic === 'positional' || count <= arity);
}

/** Named builtin inputs, including optional trailing inputs, from the signature. */
function builtinInterface(name: string, sig = signatureOf(name)): any {
  if (!sig || sig.special) return null;
  const named = require('./builtin-param-names.ts').builtinParamNames(name);
  const names = named || Object.keys(sig.kwargs || {});
  const types = sig.args || names.map((n: string) => sig.kwargs[n]);
  if (!types.length || names.length !== types.length) return null;
  return { inputs: names.map((n: string, i: number) => ({ name: n, type: types[i] })),
    minArgs: sig.minArgs ?? types.length, variadic: sig.variadic };
}

/** User-defined transition kernel. Same shape as a function but the
 *  result type is always a measure (per spec §sec:functionof-measure:
 *  a functionof with a measure body is a kernel). Named to avoid
 *  collision with the `fn` and `kernelof` built-in surface forms. */
function kernelType(inputs: any, result: any) { return { kind: 'kernel',   inputs, result }; }

/** Likelihood object (spec §06 likelihoodof): the density of a kernel at
 *  observed data, as a function of the kernel's input parameters. It is
 *  NOT a measure and NOT callable — it is consumed via densityof /
 *  logdensityof / bayesupdate, which is how FlatPPL keeps density vs
 *  log-density values explicit. `inputs` mirrors the source kernel's
 *  parameter interface ([{name,type}…]); it may be undefined when the
 *  kernel's inputs aren't statically known. */
function likelihood(inputs?: any) {
  const t: any = { kind: 'likelihood' };
  if (inputs !== undefined) t.inputs = inputs;
  return t;
}

/**
 * Opaque RNG-state type (per spec §sec:random / §03 `rngstates`):
 *  rng = rnginit(seed)             — produces an rngstate
 *  value, rng' = rand(m, rng)      — threads rngstate through draws
 * Equality is structural-by-kind only (no internal shape exposed),
 * matching the spec's "algorithm-dependent opaque values" guarantee.
 * Engines back this with their own RNG state representation; the JS
 * engine uses the Philox state from rng.js.
 */
function rngstate() { return { kind: 'rngstate' }; }

/**
 * Module reference (spec §11 `%module`): the type of a `load_module(...)`
 * / `standard_module(...)` binding. A module is a namespace handle, NOT a
 * value — it carries no value set, is not callable / measure-typed, and
 * cannot be passed as an argument or stored in a container (spec §02
 * "Modules"). Opaque at the type level: the alias→loaded-module mapping
 * lives in the LoweredModule's `moduleRegistry`, not in the type. Named
 * `moduleType` (not `module`) to avoid shadowing the CommonJS `module`
 * global within this file.
 */
function moduleType() { return { kind: 'module' }; }

// Convenience constants for the most common scalar types. Use these
// rather than re-allocating scalar('real') everywhere — equality is
// structural so the savings are micro, but it reads better.
const REAL    = scalar('real');
const INTEGER = scalar('integer');
const BOOLEAN = scalar('boolean');
const COMPLEX = scalar('complex');
const STRING  = scalar('string');
const RNGSTATE = rngstate();

// =====================================================================
// Type operations
// =====================================================================

/**
 * Structural type equality. Recursively compares the discriminator and
 * all child types. NB: shape entries '%dynamic' compare by string.
 */
function equal(a: any, b: any): boolean {
  if (a === b) return true;
  if (!a || !b) return false;
  if (a.kind !== b.kind) return false;
  switch (a.kind) {
    case 'deferred':
    case 'any':
      return true;
    case 'failed':
      return a.reason === b.reason;
    case 'scalar':
      return a.prim === b.prim;
    case 'array':
      if (a.rank !== b.rank) return false;
      if (a.shape.length !== b.shape.length) return false;
      for (let i = 0; i < a.shape.length; i++) if (a.shape[i] !== b.shape[i]) return false;
      return equal(a.elem, b.elem);
    case 'tvector':
      if (a.length !== b.length) return false;
      return equal(a.elem, b.elem);
    case 'record': {
      const ka = Object.keys(a.fields), kb = Object.keys(b.fields);
      if (ka.length !== kb.length) return false;
      // Field order matters per spec §sec:valuetypes.
      for (let i = 0; i < ka.length; i++) {
        if (ka[i] !== kb[i]) return false;
        if (!equal(a.fields[ka[i]], b.fields[kb[i]])) return false;
      }
      return true;
    }
    case 'tuple':
      if (a.elems.length !== b.elems.length) return false;
      for (let i = 0; i < a.elems.length; i++) if (!equal(a.elems[i], b.elems[i])) return false;
      return true;
    case 'table': {
      if (a.nrows !== b.nrows) return false;
      const ka = Object.keys(a.columns), kb = Object.keys(b.columns);
      if (ka.length !== kb.length) return false;
      for (let i = 0; i < ka.length; i++) {
        if (ka[i] !== kb[i]) return false;
        if (!equal(a.columns[ka[i]], b.columns[kb[i]])) return false;
      }
      return true;
    }
    case 'measure':
      return equal(a.domain, b.domain);
    case 'rngstate':
      // Opaque — kind match alone is sufficient.
      return true;
    case 'likelihood':
      // Opaque object at the type level — kind match suffices.
      return true;
    case 'module':
      // Module references are opaque at the type level (kind match only).
      return true;
    case 'function':
    case 'kernel': {
      if ((a.orderedInputs !== false) !== (b.orderedInputs !== false)
          || (a.minArgs ?? a.inputs.filter((p: any) => !p.optional).length)
            !== (b.minArgs ?? b.inputs.filter((p: any) => !p.optional).length)
          || (a.variadic ?? null) !== (b.variadic ?? null)) return false;
      if (a.inputs.length !== b.inputs.length) return false;
      for (let i = 0; i < a.inputs.length; i++) {
        if (a.inputs[i].name !== b.inputs[i].name) return false;
        if (!equal(a.inputs[i].type, b.inputs[i].type)) return false;
      }
      return equal(a.result, b.result);
    }
    case 'var':
      return a.id === b.id;
  }
  return false;
}

/**
 * Substitute type variables in `t` according to `subst` (a Map<id, Type>).
 * Returns a new type tree without the substituted variables, leaving any
 * unresolved variables in place. Used after unification to materialise a
 * call's result type from its signature.
 */
function substitute(t: any, subst: Map<any, any>): any {
  if (!t) return t;
  if (t.kind === 'var') {
    const v = subst.get(t.id);
    return v ? substitute(v, subst) : t;
  }
  if (t.kind === 'array')   return array(t.rank, t.shape.slice(), substitute(t.elem, subst));
  if (t.kind === 'tvector') return tvector(t.length, substitute(t.elem, subst));
  if (t.kind === 'measure') {
    // Preserve P2 sample/batch/event shape metadata across
    // substitution. Substituting only affects the domain's type
    // variables; the shape decompositions are fixed integer arrays
    // and pass through unchanged.
    const opts: any = {};
    if (t.sampleShape !== undefined) opts.sampleShape = t.sampleShape;
    if (t.batchShape  !== undefined) opts.batchShape  = t.batchShape;
    if (t.eventShape  !== undefined) opts.eventShape  = t.eventShape;
    if (t.mass        !== undefined) opts.mass        = t.mass;
    return measure(substitute(t.domain, subst), opts);
  }
  if (t.kind === 'tuple')   return tuple(t.elems.map((e: any) => substitute(e, subst)));
  if (t.kind === 'record') {
    const out: Record<string, any> = {};
    for (const k in t.fields) out[k] = substitute(t.fields[k], subst);
    return record(out);
  }
  if (t.kind === 'table') {
    const cols: Record<string, any> = {};
    for (const k in t.columns) cols[k] = substitute(t.columns[k], subst);
    return table(cols, t.nrows);
  }
  if (t.kind === 'function' || t.kind === 'kernel') {
    return { kind: t.kind,
      inputs: t.inputs.map((i: any) => ({ name: i.name, type: substitute(i.type, subst) })),
      result: substitute(t.result, subst) };
  }
  if (t.kind === 'likelihood' && t.inputs) {
    return likelihood(t.inputs.map((i: any) => ({ name: i.name, type: substitute(i.type, subst) })));
  }
  return t;
}

/**
 * Unify two types. Returns a new substitution (extending `subst`, which is
 * a Map<id, Type>) or null on failure. Symmetric, with the special case
 * that %deferred and %any unify with anything (deferred = "we'll fill
 * this in later"; any = "no constraint per spec"). %failed never unifies
 * — once inference fails on a subterm, every dependent unification fails
 * too, propagating the error.
 */
function unify(a: any, b: any, subst: any): any {
  if (!subst) subst = new Map();
  a = walk(a, subst);
  b = walk(b, subst);
  if (a.kind === 'failed' || b.kind === 'failed') return null;
  if (a.kind === 'deferred' || b.kind === 'deferred') return subst;
  if (a.kind === 'any' || b.kind === 'any') return subst;
  if (a.kind === 'var') return bind(a.id, b, subst);
  if (b.kind === 'var') return bind(b.id, a, subst);
  if (a.kind !== b.kind) return null;
  switch (a.kind) {
    case 'scalar':
      // Spec §03 promotion ladder: booleans ⊂ integers ⊂ reals, with
      // reals embedded into complexes. The embeddings are ONE-
      // DIRECTIONAL — a boolean can be used where an integer is
      // expected, but not the other way; a real can be used where a
      // complex is expected, but a complex cannot be used where a
      // real is expected.
      //
      // The unify convention in the engine: `a` is the SIGNATURE-side
      // (expected) type, `b` is the actual/inferred type. The check
      // is `canPromote(actual, expected)` — does the actual fit where
      // the signature wants?
      //
      // Symmetric numeric joins (e.g. `int + real → real`) belong to
      // `unifyArith`, which calls unify in explicit wider/narrower
      // order so the directional check applies correctly.
      if (a.prim === b.prim) return subst;
      if (canPromote(b.prim, a.prim)) return subst;
      return null;
    case 'measure':
      return unify(a.domain, b.domain, subst);
    case 'function':
    case 'kernel': {
      if (!acceptsPositional(b, a.inputs.length) || a.inputs.length !== b.inputs.length) return null;
      let s = subst;
      for (let i = 0; i < a.inputs.length; i++) {
        // A callback must accept every input its caller supplies. Results
        // promote in the other direction, from the callback to the caller.
        s = unify(b.inputs[i].type, a.inputs[i].type, s);
        if (s == null) return null;
      }
      return unify(a.result, b.result, s);
    }
    case 'likelihood':
      // Opaque at the type level (like rngstate) — kind match suffices.
      return subst;
    case 'array': {
      if (a.rank !== b.rank) return null;
      if (a.shape.length !== b.shape.length) return null;
      for (let i = 0; i < a.shape.length; i++) {
        // %dynamic unifies with any concrete dim (and with another %dynamic).
        if (a.shape[i] === '%dynamic' || b.shape[i] === '%dynamic') continue;
        if (a.shape[i] !== b.shape[i]) return null;
      }
      return unify(a.elem, b.elem, subst);
    }
    case 'tvector': {
      // Same %dynamic-length convention as array.
      if (a.length !== '%dynamic' && b.length !== '%dynamic'
          && a.length !== b.length) return null;
      return unify(a.elem, b.elem, subst);
    }
    case 'tuple': {
      if (a.elems.length !== b.elems.length) return null;
      let s = subst;
      for (let i = 0; i < a.elems.length; i++) {
        s = unify(a.elems[i], b.elems[i], s);
        if (s == null) return null;
      }
      return s;
    }
    case 'record': {
      const ka = Object.keys(a.fields), kb = Object.keys(b.fields);
      if (ka.length !== kb.length) return null;
      let s = subst;
      for (let i = 0; i < ka.length; i++) {
        if (ka[i] !== kb[i]) return null;
        s = unify(a.fields[ka[i]], b.fields[kb[i]], s);
        if (s == null) return null;
      }
      return s;
    }
    case 'table': {
      // Spec §03: table column names + order are part of the table's
      // identity (records are ordered, tables share that convention).
      if (a.nrows !== '%dynamic' && b.nrows !== '%dynamic'
          && a.nrows !== b.nrows) return null;
      const ka = Object.keys(a.columns), kb = Object.keys(b.columns);
      if (ka.length !== kb.length) return null;
      let s = subst;
      for (let i = 0; i < ka.length; i++) {
        if (ka[i] !== kb[i]) return null;
        s = unify(a.columns[ka[i]], b.columns[kb[i]], s);
        if (s == null) return null;
      }
      return s;
    }
    case 'rngstate':
      // Opaque — both sides are rngstate, no further structure to
      // unify. Same kind already matches above; this case is here for
      // clarity / future extension.
      return subst;
    case 'module':
      // Opaque module references — kind match (above) suffices.
      return subst;
  }
  return null;
}

// Scalar promotion lattice (least → most permissive). Used by unify's
// scalar case to admit canonical embeddings (booleans ⊂ integers ⊂
// reals → complexes) without a separate subtype-check pass.
const SCALAR_RANK: Record<string, number> = { boolean: 0, integer: 1, real: 2, complex: 3 };
function canPromote(from: any, to: any) {
  return SCALAR_RANK[from] != null && SCALAR_RANK[to] != null
    && SCALAR_RANK[from] <= SCALAR_RANK[to];
}

// Walk a type one level — replace it with its substitution if it's a
// variable that's been bound. Stops at the first non-variable.
function walk(t: any, subst: any) {
  while (t && t.kind === 'var' && subst.has(t.id)) t = subst.get(t.id);
  return t;
}

// Bind a type variable to a concrete type, with an occurs check to avoid
// constructing infinite types.
function bind(id: any, t: any, subst: any) {
  if (t.kind === 'var' && t.id === id) return subst;
  if (occurs(id, t, subst)) return null;
  const next = new Map(subst);
  next.set(id, t);
  return next;
}

function occurs(id: any, t: any, subst: any): boolean {
  t = walk(t, subst);
  if (t.kind === 'var') return t.id === id;
  if (t.kind === 'measure') return occurs(id, t.domain, subst);
  if (t.kind === 'array') return occurs(id, t.elem, subst);
  if (t.kind === 'tuple') return t.elems.some((e: any) => occurs(id, e, subst));
  if (t.kind === 'record') return Object.values(t.fields).some((f: any) => occurs(id, f, subst));
  if (t.kind === 'table') return Object.values(t.columns).some((f: any) => occurs(id, f, subst));
  return false;
}

/**
 * Render a type in human-readable form for user-facing diagnostics.
 *
 * The output uses plain English rather than the angle-bracket
 * "measure<T>" / "array<1,[3],T>" syntax — FlatPPL surface doesn't
 * have parametric type syntax, and users seeing "measure<'T_3>" tend
 * to read it as a literal foreign string. So:
 *
 *   measure (free domain)        → "measure"
 *   measure over real            → "measure over real"
 *   array<1, [3], real>          → "array of real (length 3)"
 *   array<1, [%dynamic], real>   → "array of real"
 *   array<2, [3, 4], real>       → "2d array of real (shape 3×4)"
 *   record with named fields     → "record with fields a: real, b: integer"
 *   tuple<real, integer>         → "tuple (real, integer)"
 *   free type variable           → "any" (the freshness counter has
 *                                   no meaning to users; an unresolved
 *                                   variable means "we couldn't pin
 *                                   this down" which reads as "any")
 *
 * Round-trip-faithful FlatPIR rendering (canonical S-expressions) is
 * a separate concern and would belong in a dedicated `showSExpr`
 * helper if needed.
 */
function show(t: any): string {
  if (!t) return '<null>';
  switch (t.kind) {
    case 'deferred': return 'deferred';
    case 'failed':   return 'failed (' + t.reason + ')';
    case 'any':      return 'any';
    case 'scalar':   return t.prim;
    case 'array':    return showArray(t);
    case 'tvector':  return 'transposed vector of ' + show(t.elem)
                            + (t.length !== '%dynamic' ? ' (length ' + t.length + ')' : '');
    case 'record':   return showRecord(t);
    case 'table':    return showTable(t);
    case 'tuple':    return 'tuple (' + t.elems.map(show).join(', ') + ')';
    case 'measure':  return showMeasure(t);
    case 'rngstate': return 'rngstate';
    case 'function': return showCallable('function', t);
    case 'kernel':   return showCallable('kernel',   t);
    case 'likelihood': return 'likelihood';
    case 'module':   return 'module';
    case 'var':      return 'any';  // unresolved → user-facing "any"
  }
  return '<unknown>';
}

function showMeasure(t: any): string {
  // Drop the domain when it's an unresolved type variable — "measure"
  // reads better than "measure over any". Keep it whenever the
  // domain is concrete or compound.
  if (t.domain && t.domain.kind === 'var') return 'measure';
  return 'measure over ' + show(t.domain);
}

function showArray(t: any): string {
  const concrete = t.shape.every((d: any) => d !== '%dynamic');
  const elem: any = show(t.elem);
  if (t.rank === 1) {
    return concrete ? 'array of ' + elem + ' (length ' + t.shape[0] + ')'
                    : 'array of ' + elem;
  }
  return concrete ? t.rank + 'd array of ' + elem + ' (shape ' + t.shape.join('×') + ')'
                  : t.rank + 'd array of ' + elem;
}

function showRecord(t: any): string {
  const ks = Object.keys(t.fields);
  if (ks.length === 0) return 'record';
  return 'record with fields ' + ks.map((k: string) => k + ': ' + show(t.fields[k])).join(', ');
}

function showTable(t: any): string {
  const ks = Object.keys(t.columns);
  const nrows = t.nrows === '%dynamic' ? '' : ' (' + t.nrows + ' rows)';
  if (ks.length === 0) return 'table' + nrows;
  return 'table with columns '
    + ks.map((k: string) => k + ': ' + show(t.columns[k])).join(', ')
    + nrows;
}

function showCallable(label: string, t: any): string {
  // "function f(par: real) → real" reads naturally next to a user
  // identifier (the function's name surfaces from context). Kernels
  // get the same shape with the result type as a measure.
  const params = t.inputs.map((i: any) => i.name + ': ' + show(i.type)).join(', ');
  return label + '(' + params + ') → ' + show(t.result);
}

/** Whether `t` is a measure type (or one that resolves to a measure). */
function isMeasure(t: any) {
  return t != null && t.kind === 'measure';
}

/**
 * Whether `t` is a value type — anything that can sit on the right of
 * a `weighted` or be returned by `draw`. Currently: scalars, arrays,
 * records, tuples (whose elements are themselves value-typed). The
 * spec calls these "value types" in §sec:valuetypes.
 *
 * %deferred, %any, and free type variables (`kind === 'var'`) are
 * accepted because in those cases inference hasn't classified the
 * type yet — we don't want to emit a spurious "not a value" error
 * before the type is known. A free type variable typically arises
 * from a partially-inferred operation (e.g. broadcast's return type
 * when its inputs' types aren't fully concrete); the variable will
 * eventually unify with a concrete type, and the most common case
 * is value-typed (draws, deterministic value computations).
 */
function isValue(t: any) {
  if (t == null) return false;
  switch (t.kind) {
    case 'scalar':
    case 'array':
    case 'tvector':
    case 'record':
    case 'table':
    case 'tuple':
    case 'deferred':
    case 'any':
    case 'var':
      return true;
  }
  return false;
}

/** Whether `t` is a user-defined callable (function or kernel). */
function isCallable(t: any) {
  return t != null && (t.kind === 'function' || t.kind === 'kernel');
}

/**
 * Unify two types under "numeric" arithmetic rules. Used by binary
 * arithmetic ops (add, sub, mul, div, comparisons, …) to handle the
 * three legitimate cases:
 *
 *   1. scalar ⊕ scalar           → scalar (with promotion through unify)
 *   2. array<R,S,T> ⊕ array<R,S,T'> → array<R,S, T⊔T'> (elementwise; shape match)
 *   3. scalar T ⊕ array<R,S,T'> → array<R,S, T⊔T'>   (broadcast)
 *      array<R,S,T> ⊕ scalar T'  → array<R,S, T⊔T'>   (broadcast)
 *
 * Returns `{ result, subst }` on success or `null` on incompatible
 * shapes. The caller wraps this in its diagnostic emission. We don't
 * unify "tuple", "record", "measure" etc. — those aren't numeric.
 */
function unifyArith(a: any, b: any, subst: any): any {
  if (!subst) subst = new Map();
  a = walk(a, subst);
  b = walk(b, subst);
  // An unbound signature variable (e.g. ifelse's unresolved branches) is
  // as inconclusive as deferred / any until call-site specialization.
  if (a.kind === 'failed' || b.kind === 'failed') return null;
  if (a.kind === 'deferred' || a.kind === 'any' || a.kind === 'var') return { result: b, subst };
  if (b.kind === 'deferred' || b.kind === 'any' || b.kind === 'var') return { result: a, subst };

  // Both scalars — numeric promotion to the wider type (join in the
  // canonical-embedding lattice).
  if (a.kind === 'scalar' && b.kind === 'scalar') {
    const aRank = SCALAR_RANK[a.prim], bRank = SCALAR_RANK[b.prim];
    // Pick the wider as the expected, narrower as actual — that's
    // the direction in which unify's directional canPromote check
    // succeeds. The join becomes the result type.
    let wider: any, narrower: any;
    if (aRank != null && bRank != null && aRank >= bRank) { wider = a; narrower = b; }
    else if (aRank != null && bRank != null)              { wider = b; narrower = a; }
    else if (aRank != null) { wider = a; narrower = b; }
    else                    { wider = b; narrower = a; }
    const s2 = unify(wider, narrower, subst);
    if (s2 == null) return null;
    return { result: wider, subst: s2 };
  }
  // Both arrays — shapes must match (with %dynamic flexibility);
  // element types unify as numerics. unifyArith is used for
  // elementwise / broadcast arithmetic (add / sub / and so on);
  // matrix×vector / matrix×matrix dispatch for `*` lives in the
  // dedicated inferMul path (or, until added, the runtime
  // value-ops.mul handles them and typeinfer leaves the result
  // as `deferred`).
  if (a.kind === 'array' && b.kind === 'array') {
    // Cross-rank LA dispatch (spec §07 linear algebra). Accept:
    //   - rank-2 × rank-1   → rank-1 (matvec)
    //   - rank-1 × rank-2   → rank-1 (vecmat)
    //   - rank-2 × rank-2   → rank-2 (matmul)
    // The result rank differs from operand ranks; element type
    // still unifies numerically.
    if (a.rank === 2 && b.rank === 1) {
      const elemR: any = unifyArith(a.elem, b.elem, subst);
      if (elemR == null) return null;
      return { result: array(1, ['%dynamic'], elemR.result), subst: elemR.subst };
    }
    if (a.rank === 1 && b.rank === 2) {
      const elemR: any = unifyArith(a.elem, b.elem, subst);
      if (elemR == null) return null;
      return { result: array(1, ['%dynamic'], elemR.result), subst: elemR.subst };
    }
    if (a.rank === 2 && b.rank === 2) {
      const elemR: any = unifyArith(a.elem, b.elem, subst);
      if (elemR == null) return null;
      // Result is rank-2 with the outer dims of A and inner of B
      // (preserving %dynamic where appropriate).
      const m = a.shape[0], n = b.shape[1];
      return { result: array(2, [m, n], elemR.result), subst: elemR.subst };
    }
    if (a.rank !== b.rank) return null;
    if (a.shape.length !== b.shape.length) return null;
    const shape: any[] = [];
    for (let i = 0; i < a.shape.length; i++) {
      const ai = a.shape[i], bi = b.shape[i];
      if (ai === '%dynamic' || bi === '%dynamic') {
        shape.push(ai === '%dynamic' ? bi : ai);
      } else if (ai !== bi) {
        return null;
      } else {
        shape.push(ai);
      }
    }
    const elemR: any = unifyArith(a.elem, b.elem, subst);
    if (elemR == null) return null;
    return { result: array(a.rank, shape, elemR.result), subst: elemR.subst };
  }
  // Broadcast: scalar with array → result is the array with element
  // type unified with the scalar.
  if (a.kind === 'scalar' && b.kind === 'array') {
    const elemR: any = unifyArith(a, b.elem, subst);
    if (elemR == null) return null;
    return { result: array(b.rank, b.shape.slice(), elemR.result), subst: elemR.subst };
  }
  if (a.kind === 'array' && b.kind === 'scalar') {
    const elemR: any = unifyArith(a.elem, b, subst);
    if (elemR == null) return null;
    return { result: array(a.rank, a.shape.slice(), elemR.result), subst: elemR.subst };
  }
  return null;
}

// =====================================================================
// Built-in signature registry
//
// Each signature describes:
//   args      — array of expected positional-arg Types (may contain
//               type variables); `null` for ops that take only kwargs.
//   kwargs    — plain object {name: Type} for required kwargs (may be
//               empty); names not in the object are flagged as unknown.
//   result    — return Type
//   variadic  — if set, args[args.length-1] (or kwargs key '*') is
//               repeatable: one of 'positional' or 'kwargs'.
//
// Variables ('T') are LOCAL to a signature; calling signatureOf() returns
// a fresh instantiation so each call site has independent variables.
// =====================================================================

// Helper for distribution constructors — every parameterised real-valued
// scalar distribution has the same signature shape (kwargs are values,
// result is a real-valued measure). Reduces repetition below.
//
// P2 (engine-concepts §18.2 / §20.10): scalar distributions
// have empty `eventShape` (one scalar per variate, no intrinsic
// dimensions). `sampleShape` / `batchShape` are introduced later by
// `iid` / kernel-broadcast contexts that wrap the leaf distribution.
function realDistKwargs(kwargs: any) {
  return { args: null, kwargs, result: measure(REAL,    { eventShape: [] }) };
}
function intDistKwargs(kwargs: any) {
  return { args: null, kwargs, result: measure(INTEGER, { eventShape: [] }) };
}
function boolDistKwargs(kwargs: any) {
  return { args: null, kwargs, result: measure(BOOLEAN, { eventShape: [] }) };
}

// Signatures are stored as factory functions so each call to
// signatureOf() yields a freshly-allocated signature object with
// freshly-allocated type variables. Sharing a single signature object
// across call sites would let one site's unification leak into another.
const SIGNATURE_FACTORIES = {
  ...Object.fromEntries([...require('./regression.ts').NAMES].map((name: string) =>
    [name, () => require('./regression.ts').signature({ array, measure, REAL, INTEGER, BOOLEAN }, name)])),
  // ---- Distributions -----------------------------------------------
  // Scalar continuous: kwargs all real-typed, result is measure<real>.
  Normal:            () => realDistKwargs({ mu: REAL, sigma: REAL }),
  LogNormal:         () => realDistKwargs({ mu: REAL, sigma: REAL }),
  // Spec-canonical kwarg names per §08-distributions.md. The runtime
  // `sampler.REGISTRY` may use stdlib's internal names; its `aliases` map
  // bridges spec names back to stdlib names. Adding a distribution: take
  // the spec kwarg names verbatim here, and translate to stdlib in
  // sampler.js's REGISTRY entry.
  Cauchy:            () => realDistKwargs({ location: REAL, scale: REAL }),
  StudentT:          () => realDistKwargs({ nu: REAL }),
  Logistic:          () => realDistKwargs({ mu: REAL, s: REAL }),
  Exponential:       () => realDistKwargs({ rate: REAL }),
  Gamma:             () => realDistKwargs({ shape: REAL, rate: REAL }),
  InverseGamma:      () => realDistKwargs({ shape: REAL, scale: REAL }),
  Weibull:           () => realDistKwargs({ shape: REAL, scale: REAL }),
  Rayleigh:          () => realDistKwargs({ scale: REAL }),
  Pareto:            () => realDistKwargs({ shape: REAL, scale: REAL }),
  Beta:              () => realDistKwargs({ alpha: REAL, beta: REAL }),
  Uniform:           () => realDistKwargs({ support: any() }),
  GeneralizedNormal: () => realDistKwargs({ mean: REAL, alpha: REAL, beta: REAL }),
  ChiSquared:        () => realDistKwargs({ k: REAL }),
  VonMises:          () => realDistKwargs({ mu: REAL, kappa: REAL }),
  Laplace:           () => realDistKwargs({ location: REAL, scale: REAL }),
  // Scalar discrete.
  Bernoulli:         () => boolDistKwargs({ p: REAL }),
  Binomial:          () => intDistKwargs({ n: INTEGER, p: REAL }),
  Poisson:           () => intDistKwargs({ rate: REAL }),
  Geometric:         () => intDistKwargs({ p: REAL }),
  NegativeBinomial:  () => intDistKwargs({ alpha: REAL, beta: REAL }),
  NegativeBinomial2: () => intDistKwargs({ mu: REAL, psi: REAL }),
  // Categorical is over integer atoms (categories indexed 1..K).
  Categorical:  () => intDistKwargs({ p: array(1, ['%dynamic'], REAL) }),
  Categorical0: () => intDistKwargs({ p: array(1, ['%dynamic'], REAL) }),
  // ---- Multivariate / process distributions (spec §08) -------------
  // Vector- / matrix- / array-atom probability measures. Typed as
  // MEASURES (domain = the atom's array shape) so `%mass` rides (fillMasses
  // maps DISTRIBUTIONS → normalized) and the kwargs get `%meta`-annotated —
  // closing the former `deferred`-call gap (a deferred call doesn't recurse
  // into its args) and the JS↔Rust `%meta` divergence (Rust types these as
  // measures). The exact per-atom extent is the VALUESET
  // (typeinfer.distributionSupport: cartpow/stdsimplex with the real length);
  // the type-domain length stays `%dynamic` here. The kwargs carry the rank
  // §08 declares for each parameter (distribution-param-ranks.ts), with
  // `%dynamic` extents, so a scalar `alpha` or a vector `cov` is a static
  // error rather than a run-time one.
  MvNormal:       () => ({ args: null,
                           kwargs: { mu: array(1, ['%dynamic'], REAL),
                                     cov: array(2, ['%dynamic', '%dynamic'], REAL) },
                           result: measure(array(1, ['%dynamic'], REAL)) }),
  Dirichlet:      () => ({ args: null, kwargs: { alpha: array(1, ['%dynamic'], REAL) },
                           result: measure(array(1, ['%dynamic'], REAL)) }),
  Multinomial:    () => ({ args: null,
                           kwargs: { n: INTEGER, p: array(1, ['%dynamic'], REAL) },
                           result: measure(array(1, ['%dynamic'], INTEGER)) }),
  Wishart:        () => ({ args: null,
                           kwargs: { nu: REAL, scale: array(2, ['%dynamic', '%dynamic'], REAL) },
                           result: measure(array(2, ['%dynamic', '%dynamic'], REAL)) }),
  InverseWishart: () => ({ args: null,
                           kwargs: { nu: REAL, scale: array(2, ['%dynamic', '%dynamic'], REAL) },
                           result: measure(array(2, ['%dynamic', '%dynamic'], REAL)) }),
  LKJ:            () => ({ args: null, kwargs: { n: INTEGER, eta: REAL },
                           result: measure(array(2, ['%dynamic', '%dynamic'], REAL)) }),
  LKJCholesky:    () => ({ args: null, kwargs: { n: INTEGER, eta: REAL },
                           result: measure(array(2, ['%dynamic', '%dynamic'], REAL)) }),
  // PoissonProcess: variate is an array of points from the intensity's shape
  // space (scalar points → real vector). `intensity` is a MEASURE argument.
  PoissonProcess: () => ({ args: null, kwargs: { intensity: any() },
                           result: measure(array(1, ['%dynamic'], REAL)) }),
  // BinnedPoissonProcess: per-bin integer count vector.
  BinnedPoissonProcess: () => ({ args: null, kwargs: { bins: any(), intensity: any(), rates: any() },
                           result: measure(array(1, ['%dynamic'], INTEGER)) }),
  // Fundamental reference measures (spec §06). `support = S` parameterises
  // the set the measure lives on. The result's measure-domain
  // tracks the support's value-type — `Lebesgue(support = cartpow(reals,
  // n))` is `measure(array(real, n))`. Resolved by the `lebesgue` /
  // `counting` special handlers in typeinfer.js.
  Lebesgue:  () => ({ args: [any()], kwargs: { support: any() }, result: measure(REAL),    special: 'lebesgue' }),
  Counting:  () => ({ args: [any()], kwargs: { support: any() }, result: measure(INTEGER), special: 'counting' }),
  // Dirac accepts either `Dirac(x)` or `Dirac(value = x)` per spec §04
  // (built-ins admit both positional and keyword forms with identical
  // semantics). Both forms infer the point's value type as the measure domain.
  Dirac:     () => ({ args: [tvar('T')], kwargs: { value: tvar('T') }, result: measure(tvar('T')) }),

  // ---- Measure algebra ---------------------------------------------
  weighted:    () => ({ args: [REAL, measure(tvar('T'))], kwargs: {}, result: measure(tvar('T')) }),
  logweighted: () => ({ args: [REAL, measure(tvar('T'))], kwargs: {}, result: measure(tvar('T')) }),
  tilt:        () => ({ args: [measure(tvar('T')), measure(tvar('T'))], kwargs: {}, result: measure(tvar('T')) }),
  normalize:   () => ({ args: [measure(tvar('T'))], kwargs: {}, result: measure(tvar('T')) }),
  superpose:   () => ({ args: [measure(tvar('T'))], kwargs: {}, result: measure(tvar('T')), variadic: 'positional' }),

  // ---- Stochastic / law extraction ---------------------------------
  draw:    () => ({ args: [measure(tvar('T'))], kwargs: {}, result: tvar('T') }),
  // lawof's argument is value-typed in the spec (the law of a value);
  // identity law `lawof(draw(m)) ≡ m` is checked structurally rather
  // than baked into the signature.
  lawof:   () => ({ args: [tvar('T')], kwargs: {}, result: measure(tvar('T')) }),

  // ---- Inputs / boundaries -----------------------------------------
  // elementof's argument is a set name (a built-in symbol like `reals`).
  // The result type follows the set's structural category. For now we
  // collapse every set to scalar real / integer / boolean — refinement
  // (posreals etc.) is structural-category-real per spec.
  // Special-cased in checkCall (because the arg is a bare set symbol,
  // not a typed expression).
  elementof: () => ({ args: [any()], kwargs: {}, result: any(), special: 'elementof' }),

  // tuple_get(tuple_expr, slot_lit) — engine-internal projection emitted
  // by the analyzer's multi-LHS rewriter. Result type depends on the
  // literal slot value, so the static result is `any()` here and the
  // real work is in typeinfer.inferTupleGet (which reads the slot
  // literal and projects the tuple's element type).
  tuple_get: () => ({ args: [any(), INTEGER], kwargs: {}, result: any(), special: 'tuple_get' }),

  // ---- Composition (variadic) --------------------------------------
  // joint takes a kwargs-record of measures and produces a measure of
  // records; iid takes a measure and a count and produces a measure of
  // arrays. Both keep deferred result types when components don't
  // resolve cleanly.
  joint: () => ({ args: [], kwargs: {}, result: deferred(), special: 'joint' }),
  iid:   () => ({ args: [measure(tvar('T')), INTEGER], kwargs: {},
                  result: measure(array(1, ['%dynamic'], tvar('T'))) }),

  // ---- Constructors ------------------------------------------------
  record: () => ({ args: [], kwargs: {}, result: deferred(), special: 'record' }),
  vector: () => ({ args: [tvar('T')], kwargs: {}, result: array(1, ['%dynamic'], tvar('T')),
                   variadic: 'positional' }),
  // cat(...) — structural concatenation (spec §07). All-scalar args
  // produce a vector, all-vector args produce a concatenated vector,
  // all-record args produce a merged record. The static type system
  // can't easily express the all-three-shapes-with-shape-class-uniformity
  // discipline, so we mark cat as `special` and defer the result type
  // to the typeinfer pass for now. The runtime check in
  // sampler.ARITH_OPS catches kind-mix violations.
  cat:    () => ({ args: [any()], kwargs: {}, result: deferred(),
                   variadic: 'positional', special: 'cat' }),
  tuple:  () => ({ args: [], kwargs: {}, result: deferred(), special: 'tuple' }),

  // fchain(f1, f2, ...) — deterministic function composition (spec §04
  // Function composition and annotation). Left-associative: the chain's
  // input signature is f1's, its result is fN's, intermediate types
  // must match per spec §04 sec:calling-convention (auto-splatting at
  // record→kwargs boundaries). The result type is composed by
  // inferChainComposition (engine-concepts §19) in typeinfer's
  // `inferFchain` handler — pure structural signature can't express
  // multi-step type unification.
  fchain: () => ({ args: [], kwargs: {}, result: deferred(),
                   variadic: 'positional', special: 'fchain' }),

  // jointchain / kchain — dependent composition (spec §06 line 192-
  // 266). First arg may be a closed measure or (kernel-first) a
  // kernel; remaining args are non-nullary kernels. Closed-first ⇒
  // measure result; kernel-first ⇒ kernel result with step_0's
  // residual inputs (collapses to measureType when residual is
  // empty, per the spec §06 line 87-90 kernel↔measure boundary).
  // Result type is computed by inferChainComposition (engine-concepts
  // §19) in typeinfer's `inferJointchain` / `inferKchain` handlers.
  jointchain: () => ({ args: [], kwargs: {}, result: deferred(),
                       variadic: 'positional', special: 'jointchain' }),
  kchain:     () => ({ args: [], kwargs: {}, result: deferred(),
                       variadic: 'positional', special: 'kchain' }),
  // fixed(x) — identity-typed marker (spec §03 value types). Carries
  // no runtime semantics beyond passing the wrapped value through; the
  // 'fixed' op survives in the IR so tooling can recognize it as a
  // "held constant" hint (e.g. preset-point UI excludes fixed kwargs
  // from the x-axis sweep selector). Single distinguished input;
  // result type equals the input's type.
  fixed:  () => ({ args: [tvar('T')], kwargs: {}, result: tvar('T') }),

  // ---- Arithmetic & predicates -------------------------------------
  // For now we treat arithmetic as 'real-or-integer' polymorphic over
  // a single argument type; promotion happens at runtime, not in the
  // type system. Real ops return real; we'd need a refined "numeric"
  // class to track integer-only chains.
  add:    () => arith2(),
  sub:    () => arith2(),
  mul:    () => arith2(),
  div:    () => ({ args: [INTEGER, INTEGER], kwargs: {}, result: INTEGER }),  // spec §07: ⌊a/b⌋, integer
  divide: () => ({ args: [REAL, REAL], kwargs: {}, result: REAL }),
  // mod(a, b) = a − b·⌊a/b⌋, spec §07: domain `integers`, `b ≠ 0`, result
  // integer (floor-modulo, NOT JS `%` truncated remainder). Mirrors `div`
  // above; the prior `arith2()` typed it `(real, real) → real`, disagreeing
  // with the spec's integer domain.
  mod:    () => ({ args: [INTEGER, INTEGER], kwargs: {}, result: INTEGER }),
  pow:    () => arith2(),
  neg:    () => ({ args: [REAL], kwargs: {}, result: REAL }),
  pos:    () => ({ args: [REAL], kwargs: {}, result: REAL }),
  // identity(x) — polymorphic spec §07 identity (T → T).
  checked: () => ({ args: [tvar('T'), BOOLEAN], kwargs: {}, result: tvar('T') }),
  identity: () => ({ args: [tvar('T')], kwargs: {}, result: tvar('T') }),
  abs:    () => ({ args: [REAL], kwargs: {}, result: REAL }),
  abs2:   () => ({ args: [REAL], kwargs: {}, result: REAL }),
  exp:    () => ({ args: [REAL], kwargs: {}, result: REAL }),
  log:    () => ({ args: [REAL], kwargs: {}, result: REAL }),
  log2:   () => ({ args: [REAL], kwargs: {}, result: REAL }),
  log10:  () => ({ args: [REAL], kwargs: {}, result: REAL }),
  sqrt:   () => ({ args: [REAL], kwargs: {}, result: REAL }),
  sin:    () => ({ args: [REAL], kwargs: {}, result: REAL }),
  cos:    () => ({ args: [REAL], kwargs: {}, result: REAL }),
  tan:    () => ({ args: [REAL], kwargs: {}, result: REAL }),
  asin:   () => ({ args: [REAL], kwargs: {}, result: REAL }),
  acos:   () => ({ args: [REAL], kwargs: {}, result: REAL }),
  atan:   () => ({ args: [REAL], kwargs: {}, result: REAL }),
  atan2:  () => ({ args: [REAL, REAL], kwargs: {}, result: REAL }),
  sinh:   () => ({ args: [REAL], kwargs: {}, result: REAL }),
  cosh:   () => ({ args: [REAL], kwargs: {}, result: REAL }),
  tanh:   () => ({ args: [REAL], kwargs: {}, result: REAL }),
  asinh:  () => ({ args: [REAL], kwargs: {}, result: REAL }),
  acosh:  () => ({ args: [REAL], kwargs: {}, result: REAL }),
  atanh:  () => ({ args: [REAL], kwargs: {}, result: REAL }),
  log1p:  () => ({ args: [REAL], kwargs: {}, result: REAL }),
  expm1:  () => ({ args: [REAL], kwargs: {}, result: REAL }),
  floor:  () => ({ args: [REAL], kwargs: {}, result: INTEGER }),
  ceil:   () => ({ args: [REAL], kwargs: {}, result: INTEGER }),
  round:  () => ({ args: [REAL], kwargs: {}, result: INTEGER }),
  // Binary min/max — variadic `maximum`/`minimum` over arrays live
  // elsewhere; these are the binary scalar form.
  min:    () => ({ args: [REAL, REAL], kwargs: {}, result: REAL }),
  max:    () => ({ args: [REAL, REAL], kwargs: {}, result: REAL }),
  // Gamma function family and logit / probit link functions.
  gamma:     () => ({ args: [REAL], kwargs: {}, result: REAL }),
  loggamma:  () => ({ args: [REAL], kwargs: {}, result: REAL }),
  // Complex arithmetic primitives (spec §03 / §07).
  //   complex(re, im) :: (real, real) → complex
  //   real(z)         :: complex → real    (also identity on real)
  //   imag(z)         :: complex → real    (zero on real)
  //   conj(z)         :: complex → complex (identity on real)
  //   cis(theta)      :: real → complex    (e^{iθ})
  // Real ↔ complex unify via the canonical embedding (spec §03's
  // booleans ⊂ integers ⊂ reals embedded in complexes) so call sites
  // mixing scalar primitives don't emit spurious type errors.
  complex: () => ({ args: [REAL, REAL], kwargs: {}, result: COMPLEX }),
  real:    () => ({ args: [COMPLEX],    kwargs: {}, result: REAL }),
  imag:    () => ({ args: [COMPLEX],    kwargs: {}, result: REAL }),
  conj:    () => ({ args: [COMPLEX],    kwargs: {}, result: COMPLEX }),
  cis:     () => ({ args: [REAL],       kwargs: {}, result: COMPLEX }),
  logit:     () => ({ args: [REAL], kwargs: {}, result: REAL }),
  invlogit:  () => ({ args: [REAL], kwargs: {}, result: REAL }),
  probit:    () => ({ args: [REAL], kwargs: {}, result: REAL }),
  invprobit: () => ({ args: [REAL], kwargs: {}, result: REAL }),
  // Predicates → boolean.
  equal:   () => ({ args: [tvar('T'), tvar('T')], kwargs: {}, result: BOOLEAN }),
  unequal: () => ({ args: [tvar('T'), tvar('T')], kwargs: {}, result: BOOLEAN }),
  lt:      () => ({ args: [REAL, REAL], kwargs: {}, result: BOOLEAN }),
  // `x in S` and its call spelling `in(x, S)` (spec §07 "Membership").
  in:      () => ({ args: [any(), any()], kwargs: {}, result: BOOLEAN }),
  le:      () => ({ args: [REAL, REAL], kwargs: {}, result: BOOLEAN }),
  gt:      () => ({ args: [REAL, REAL], kwargs: {}, result: BOOLEAN }),
  ge:      () => ({ args: [REAL, REAL], kwargs: {}, result: BOOLEAN }),
  isfinite:() => ({ args: [COMPLEX], kwargs: {}, result: BOOLEAN }),
  isinf:   () => ({ args: [COMPLEX], kwargs: {}, result: BOOLEAN }),
  isnan:   () => ({ args: [COMPLEX], kwargs: {}, result: BOOLEAN }),
  iszero:  () => ({ args: [COMPLEX], kwargs: {}, result: BOOLEAN }),

  // ---- Approximation functions (spec §07) ---------------------------
  // Pure value functions. polynomial / bernstein take a real-array of
  // coefficients and a scalar evaluation point. stepwise takes an
  // edge vector (n+1 reals), a value vector (n reals), and an
  // evaluation point. All three return REAL.
  polynomial: () => ({
    args:   [array(1, ['%dynamic'], REAL), REAL],
    kwargs: { coefficients: array(1, ['%dynamic'], REAL), x: REAL },
    result: REAL,
  }),
  bernstein:  () => ({
    args:   [array(1, ['%dynamic'], REAL), REAL],
    kwargs: { coefficients: array(1, ['%dynamic'], REAL), x: REAL },
    result: REAL,
  }),
  stepwise:   () => ({
    args:   [array(1, ['%dynamic'], REAL), array(1, ['%dynamic'], REAL), REAL],
    kwargs: { edges: array(1, ['%dynamic'], REAL),
              values: array(1, ['%dynamic'], REAL), x: REAL },
    result: REAL,
  }),
  // Array constructors (spec §07). Per spec the `size` argument is
  // either a positive integer (1-D length) or a vector of positive
  // integers (multi-axis shape). The signature uses `any()` for the
  // size slots so both forms type-check; runtime `_sizeAsDims`
  // (sampler.ts) normalises either form. Result element type stays
  // dynamic since the rank varies with the call.
  fill:   () => ({ args: [tvar('T'), any()], kwargs: {}, result: deferred() }),
  zeros:  () => ({ args: [any()], kwargs: {}, result: deferred() }),
  ones:   () => ({ args: [any()], kwargs: {}, result: deferred() }),
  eye:    () => ({ args: [INTEGER], kwargs: { n: INTEGER },
                   result: array(2, ['%dynamic', '%dynamic'], REAL) }),
  onehot: () => ({ args: [INTEGER, INTEGER], kwargs: { i: INTEGER, n: INTEGER },
                   result: array(1, ['%dynamic'], REAL) }),
  // Scalar restrictors (spec §07). Identity at runtime; type system
  // pins the canonical scalar category.
  boolean: () => ({ args: [any()], kwargs: {}, result: BOOLEAN }),
  integer: () => ({ args: [any()], kwargs: {}, result: INTEGER }),
  // string(x): the identity on strings (spec §07 "Scalar restrictions and constructors").
  string:  () => ({ args: [STRING], kwargs: {}, result: STRING }),

  // Linear algebra (spec §07). Matrices have rank two and vectors have
  // rank one. Most results stay deferred — the static
  // type system can't easily express n×n preservation across
  // transpose / inv etc. without a square-matrix shape variable.
  // transpose / adjoint accept matrix OR vector OR tvector per spec
  // §07: "transpose | A | A^T | vectors, matrices". Result shape
  // depends on input shape — handled by inferTransposeAdjoint in
  // typeinfer.js (the static signature here is a permissive fallback
  // for callers that don't dispatch on `special`).
  transpose:      () => ({ args: [any()], kwargs: {},
                           result: deferred(), special: 'transpose' }),
  adjoint:        () => ({ args: [any()], kwargs: {},
                           result: deferred(), special: 'adjoint' }),
  trace:          () => ({ args: [array(2, ['%dynamic', '%dynamic'], COMPLEX)],
                           kwargs: {}, result: REAL, complexResult: true }),
  // quadform(A, x) = x† A x (spec §07).
  quadform:       () => ({ args: [array(2, ['%dynamic', '%dynamic'], COMPLEX),
                                  array(1, ['%dynamic'], COMPLEX)],
                           kwargs: {}, result: REAL, complexResult: true }),
  diagmat:        () => ({ args: [array(1, ['%dynamic'], COMPLEX)],
                           kwargs: {},
                           result: array(2, ['%dynamic', '%dynamic'], REAL), complexResult: true }),
  self_outer:     () => ({ args: [array(1, ['%dynamic'], COMPLEX)],
                           kwargs: {},
                           result: array(2, ['%dynamic', '%dynamic'], REAL), complexResult: true }),
  det:            () => ({ args: [array(2, ['%dynamic', '%dynamic'], COMPLEX)],
                           kwargs: {}, result: REAL, complexResult: true }),
  logabsdet:      () => ({ args: [array(2, ['%dynamic', '%dynamic'], COMPLEX)],
                           kwargs: {}, result: REAL }),
  inv:            () => ({ args: [array(2, ['%dynamic', '%dynamic'], COMPLEX)],
                           kwargs: {},
                           result: array(2, ['%dynamic', '%dynamic'], REAL), complexResult: true }),
  linsolve:       () => ({ args: [array(2, ['%dynamic', '%dynamic'], COMPLEX), tvar('B')],
                           kwargs: {}, result: tvar('B'), complexResult: true }),
  lower_cholesky: () => ({ args: [array(2, ['%dynamic', '%dynamic'], COMPLEX)],
                           kwargs: {},
                           result: array(2, ['%dynamic', '%dynamic'], REAL), complexResult: true }),
  // qr(A) → record(Q, R): Q is m×n, R is n×n (spec §07 "Linear algebra").
  qr:             () => ({ args: [array(2, ['%dynamic', '%dynamic'], COMPLEX)],
                           kwargs: {},
                           result: record({ Q: array(2, ['%dynamic', '%dynamic'], REAL),
                             R: array(2, ['%dynamic', '%dynamic'], REAL) }), complexResult: true }),
  row_gram:       () => ({ args: [array(2, ['%dynamic', '%dynamic'], COMPLEX)],
                           kwargs: {},
                           result: array(2, ['%dynamic', '%dynamic'], REAL), complexResult: true }),
  col_gram:       () => ({ args: [array(2, ['%dynamic', '%dynamic'], COMPLEX)],
                           kwargs: {},
                           result: array(2, ['%dynamic', '%dynamic'], REAL), complexResult: true }),
  // cross(a, b): 3-D vector cross product (spec §07). Both args are
  // length-3 vectors; result is a length-3 vector. Bilinear over ℂ
  // (no conjugation) — real-only signature here; complex args promote
  // through ARITH_OPS at runtime, same as add/sub/mul.
  cross:          () => ({ args: [array(1, [3], REAL), array(1, [3], REAL)],
                           kwargs: {},
                           result: array(1, [3], REAL) }),
  // Spec §07 reshape additions. tile/splitblocks/joinblocks take ANY
  // rank; their result rank matches the input. Result shape is
  // computed at runtime; we mark it deferred / loose for now.
  tile:           () => ({ args: [any(), any()], kwargs: {}, result: deferred() }),
  splitblocks:    () => ({ args: [any(), any()], kwargs: {}, result: deferred() }),
  joinblocks:     () => ({ args: [any()], kwargs: {}, result: deferred() }),
  // Spec §07 matrix constructors / extractors.
  // diag(A, k=0) extracts the k-th diagonal of a matrix; result is
  // a rank-1 vector. `k` is optional (defaults to 0 per spec §07),
  // so its ordered interface admits either one or two arguments.
  diag:           () => ({ args: [array(2, ['%dynamic', '%dynamic'], COMPLEX), INTEGER], kwargs: {}, minArgs: 1,
                           result: array(1, ['%dynamic'], REAL), complexResult: true }),
  // blockdiagmat(mats) — vector-of-matrices → block-diagonal matrix.
  // bandedmat(v, rows) — rank-1 v + integer rows → rank-2 matrix.
  blockdiagmat:   () => ({ args: [any()], kwargs: {},
                           result: array(2, ['%dynamic', '%dynamic'], REAL) }),
  bandedmat:      () => ({ args: [array(1, ['%dynamic'], REAL), INTEGER],
                           kwargs: {},
                           result: array(2, ['%dynamic', '%dynamic'], REAL) }),
  // Spec §07 signal-processing: 1-D valid-mode convolution &
  // cross-correlation. Both take two rank-1 vectors, return a
  // rank-1 vector of length lengthof(v) − lengthof(kernel) + 1
  // (dynamic in our type system).
  conv:           () => ({ args: [array(1, ['%dynamic'], REAL),
                                  array(1, ['%dynamic'], REAL)],
                           kwargs: {},
                           result: array(1, ['%dynamic'], REAL) }),
  crosscorr:      () => ({ args: [array(1, ['%dynamic'], REAL),
                                  array(1, ['%dynamic'], REAL)],
                           kwargs: {},
                           result: array(1, ['%dynamic'], REAL) }),

  // linspace(from, to, n) — endpoint-inclusive evenly-spaced vector.
  // extlinspace adds ±∞ overflow edges. Both produce real vectors.
  linspace:    () => ({ args: [REAL, REAL, INTEGER], kwargs: {
                          from: REAL, to: REAL, n: INTEGER },
                        result: array(1, ['%dynamic'], REAL) }),
  extlinspace: () => ({ args: [REAL, REAL, INTEGER], kwargs: {
                          from: REAL, to: REAL, n: INTEGER },
                        result: array(1, ['%dynamic'], REAL) }),
  // broadcast(f, x = A, ...) — handled specially. The integration
  // tests on fixtures using broadcast type-check before a sig was
  // added here; adding a strict sig regresses those, because the
  // first-arg type-recursion hits get_field on `standard_module`
  // refs that don't yet have full record-typing. Leave broadcast
  // out of SIGNATURE_FACTORIES for now; the value-evaluator handles
  // it at runtime via the dedicated case in sampler.evaluateCall.
  // TODO: add a proper sig once standard_module typing is wired
  // through get_field correctly.
  // reduce(f, xs) — left fold over xs with binary f. First element of
  // xs is the initial accumulator; result type follows xs's element.
  reduce: () => ({ args: [any(), array(1, ['%dynamic'], tvar('T'))],
                   kwargs: {}, result: tvar('T') }),
  // scan(f, init, xs) — left scan; produces a vector of intermediate
  // accumulator values, one per element of xs. The input element type
  // is independent of the accumulator type (§04 Reductions).
  scan:   () => ({ args: [any(), tvar('T'), array(1, ['%dynamic'], tvar('U'))],
                   kwargs: {},
                   result: array(1, ['%dynamic'], tvar('T')) }),
  // filter(predicate, data) — keep elements satisfying predicate.
  // The orchestrator rewrites this at lift time into a 3-arg shape
  // with the predicate's body embedded, so type-checking sees the
  // original surface (predicate, data) form. Result is dynamic-length.
  filter: () => ({ args: [any(), array(1, ['%dynamic'], tvar('T'))],
                   kwargs: {},
                   result: array(1, ['%dynamic'], tvar('T')) }),
  // partition(xs, spec) — split a vector into a vector of sub-vectors.
  // Static return type kept dynamic (the inner shape depends on spec).
  partition:   () => ({ args: [array(1, ['%dynamic'], any()), any()],
                        kwargs: {}, result: deferred() }),
  // reverse(xs) — same shape as input, elements reversed.
  reverse:     () => ({ args: [array(1, ['%dynamic'], tvar('T'))],
                        kwargs: {},
                        result: array(1, ['%dynamic'], tvar('T')) }),
  // addaxes(A, n_leading, n_trailing) — insert singular axes around A
  // (spec §07). Output rank = rank(A) + n_leading + n_trailing, so
  // the result type is dynamic (rank depends on the integer args),
  // same treatment as `array`. n_leading / n_trailing are fixed
  // non-negative integers.
  addaxes:     () => ({ args: [any(), INTEGER, INTEGER],
                        kwargs: {}, result: deferred() }),
  // array(data, size, dimorder) — n-D array from flat data + shape.
  // Result type stays dynamic (rank depends on size); the runtime
  // returns nested JS arrays of the appropriate shape.
  array: () => ({ args: [array(1, ['%dynamic'], REAL),
                         array(1, ['%dynamic'], INTEGER),
                         array(1, ['%dynamic'], INTEGER)],
                  kwargs: { data: array(1, ['%dynamic'], REAL),
                            size: array(1, ['%dynamic'], INTEGER),
                            dimorder: array(1, ['%dynamic'], INTEGER) },
                  result: deferred() }),
  // rowstack(vs) / colstack(vs) — vector-of-vectors → matrix. Inputs
  // must all have the same length (runtime check).
  rowstack:    () => ({ args: [array(1, ['%dynamic'],
                                     array(1, ['%dynamic'], REAL))],
                        kwargs: {},
                        result: array(2, ['%dynamic', '%dynamic'], REAL) }),
  colstack:    () => ({ args: [array(1, ['%dynamic'],
                                     array(1, ['%dynamic'], REAL))],
                        kwargs: {},
                        result: array(2, ['%dynamic', '%dynamic'], REAL) }),
  // bincounts(bins, data) — count data points falling into bins. 1D
  // case: bins is a vector of edges, data is a vector of reals,
  // result is an integer-count vector of length n-1 (where n is the
  // edge count). Multi-D variants defer (record-of-edges shape).
  bincounts: () => ({
    args:   [array(1, ['%dynamic'], REAL), array(1, ['%dynamic'], REAL)],
    kwargs: { bins: array(1, ['%dynamic'], REAL),
              data: array(1, ['%dynamic'], REAL) },
    result: array(1, ['%dynamic'], INTEGER),
  }),
  // selectbins(edges, region, counts) — keep counts for bins whose
  // interval intersects `region`. The `region` argument is a set
  // expression; the sampler accepts literal interval(lo,hi) and the
  // named real sets (reals / posreals / nonnegreals / unitinterval).
  // Result length depends on region overlap — type stays dynamic.
  selectbins: () => ({
    args:   [array(1, ['%dynamic'], REAL), any(),
             array(1, ['%dynamic'], REAL)],
    kwargs: { edges: array(1, ['%dynamic'], REAL),
              region: any(),
              counts: array(1, ['%dynamic'], REAL) },
    result: array(1, ['%dynamic'], REAL),
  }),

  // ---- Logic / conditionals ----------------------------------------
  // Spec §07 — boolean ops. `lnot` is unary; the others are binary.
  // `ifelse(cond, a, b)` is the conditional expression — both branches
  // must unify (T, T → T) so the result type is a single T.
  land:   () => ({ args: [BOOLEAN, BOOLEAN], kwargs: {}, result: BOOLEAN }),
  lor:    () => ({ args: [BOOLEAN, BOOLEAN], kwargs: {}, result: BOOLEAN }),
  lxor:   () => ({ args: [BOOLEAN, BOOLEAN], kwargs: {}, result: BOOLEAN }),
  lnot:   () => ({ args: [BOOLEAN], kwargs: {}, result: BOOLEAN }),
  ifelse: () => ({ args: [BOOLEAN, tvar('T'), tvar('T')], kwargs: {}, result: tvar('T') }),

  // ---- Reductions / norms ------------------------------------------
  // Per spec §07: sum / mean / prod accept "real/complex arrays";
  // var / std / maximum / minimum accept "real arrays". Arrays here
  // means ANY rank (rank-1 vectors, rank-2 matrices, n-D tensors),
  // reduced over ALL entries to a scalar. Use `any()` for the slot
  // so the typechecker doesn't reject rank-2+ inputs. Result is
  // marked `any()` for sum / mean / prod because complex inputs
  // produce complex outputs — the runtime branches on Value.dtype.
  sum:     () => ({ args: [any()], kwargs: {}, result: any() }),
  mean:    () => ({ args: [any()], kwargs: {}, result: any() }),
  prod:    () => ({ args: [any()], kwargs: {}, result: any() }),
  // lengthof: vectors / tables (spec §07). Vectors are rank-1 arrays;
  // tables are records-of-columns. `any()` accepts both — the runtime
  // resolves the right notion of "length".
  lengthof: () => ({ args: [any()], kwargs: {}, result: INTEGER }),
  // sizeof returns the shape vector of an array; length of the result
  // is the rank of the input. Per spec §07 sizeof accepts arrays of
  // ANY rank — multi-dim sizeof(M) returns a vector of dims.
  sizeof:   () => ({ args: [any()], kwargs: {}, result: array(1, ['%dynamic'], INTEGER) }),
  // indicesof(x): 1-based axis indices. Vector → integer vector,
  // multi-axis array → tuple of per-axis index vectors, table →
  // row indices (spec §07). The result shape is input-shape-
  // dependent; we surface `%dynamic` and let the runtime own the
  // exact shape. indicesof0 is the 0-based variant.
  indicesof:  () => ({ args: [any()], kwargs: {}, result: array(1, ['%dynamic'], INTEGER) }),
  indicesof0: () => ({ args: [any()], kwargs: {}, result: array(1, ['%dynamic'], INTEGER) }),
  // Population variance (divisor N — not N-1). maximum/minimum on
  // any-rank real array (spec §07).
  var:     () => ({ args: [any()], kwargs: {}, result: REAL }),
  std:     () => ({ args: [any()], kwargs: {}, result: REAL }),
  maximum: () => ({ args: [any()], kwargs: {}, result: REAL }),
  minimum: () => ({ args: [any()], kwargs: {}, result: REAL }),
  // Order statistics (spec §07). `median` takes `any()` for the same
  // reason maximum / minimum do: the argument may be an array of any
  // rank OR a table (the column-wise form, typed up front by
  // `_maybeTableReduction`). Even n averages the two middle order
  // statistics, so an integer input can yield a half-integer — the
  // result is REAL, not the element type.
  median: () => ({ args: [any()], kwargs: {}, result: REAL }),
  // quantile(xs, p) — §07 domains `real arrays, interval(0, 1)`. The
  // engine has no dependent interval type, so `p` types as REAL; the
  // runtime raises on p outside [0, 1].
  quantile: () => ({ args: [any(), REAL], kwargs: {}, result: REAL }),
  // Boolean reductions (spec §07). Same `any()` argument as maximum /
  // minimum — boolean array of any rank, or a table column-wise.
  lany: () => ({ args: [any()], kwargs: {}, result: BOOLEAN }),
  lall: () => ({ args: [any()], kwargs: {}, result: BOOLEAN }),
  // Cumulative reductions (spec §07): scan-style — output array of the
  // same length as input. Result rank/length tracked as dynamic since
  // static input shape isn't always known.
  cumsum:  () => ({ args: [array(1, ['%dynamic'], REAL)], kwargs: {},
                     result: array(1, ['%dynamic'], REAL) }),
  cumprod: () => ({ args: [array(1, ['%dynamic'], REAL)], kwargs: {},
                     result: array(1, ['%dynamic'], REAL) }),
  cummax:  () => ({ args: [array(1, ['%dynamic'], REAL)], kwargs: {},
                     result: array(1, ['%dynamic'], REAL) }),
  cummin:  () => ({ args: [array(1, ['%dynamic'], REAL)], kwargs: {},
                     result: array(1, ['%dynamic'], REAL) }),
  // Norms and softmax family (spec §07). Single vector argument.
  // *norm / logsumexp produce a scalar; *unit / softmax / logsoftmax
  // produce a vector of the same length.
  //
  // The five norm heads carry §07's domain `real/complex vectors`, so
  // their argument's ELEMENT type is COMPLEX: unify's scalar case checks
  // canPromote(actual, expected) along §03's one-directional ladder
  // (booleans ⊂ integers ⊂ reals → complexes) and its array case recurses
  // into `elem` in the same signature/actual direction, so an array of
  // real satisfies an array of complex but not the reverse. This is the
  // element-level use of the mechanism the scalar complex heads already
  // rely on — `real`/`imag`/`conj` declare COMPLEX and accept a real
  // argument the same way. `logsumexp` / `softmax` / `logsoftmax` stay
  // REAL: §07 gives those three `real vectors`.
  //
  // *unit's RESULT element type follows its argument's (complex in ⇒
  // complex out); the signature's REAL is the real-input case, refined
  // for a complex input in typeinfer's normalization-function case.
  l1norm:     () => ({ args: [array(1, ['%dynamic'], COMPLEX)], kwargs: {}, result: REAL }),
  l2norm:     () => ({ args: [array(1, ['%dynamic'], COMPLEX)], kwargs: {}, result: REAL }),
  linfnorm:   () => ({ args: [array(1, ['%dynamic'], COMPLEX)], kwargs: {}, result: REAL }),
  logsumexp:  () => ({ args: [array(1, ['%dynamic'], REAL)], kwargs: {}, result: REAL }),
  l1unit:     () => ({ args: [array(1, ['%dynamic'], COMPLEX)], kwargs: {},
                       result: array(1, ['%dynamic'], REAL) }),
  l2unit:     () => ({ args: [array(1, ['%dynamic'], COMPLEX)], kwargs: {},
                       result: array(1, ['%dynamic'], REAL) }),
  softmax:    () => ({ args: [array(1, ['%dynamic'], REAL)], kwargs: {},
                       result: array(1, ['%dynamic'], REAL) }),
  logsoftmax: () => ({ args: [array(1, ['%dynamic'], REAL)], kwargs: {},
                       result: array(1, ['%dynamic'], REAL) }),

  // ---- RNG (per spec §sec:random) ----------------------------------
  // rnginit(seed) — seed is a byte-vector; result is an opaque rngstate.
  // §07 also admits a single integer seed, a two-form domain no signature
  // row can state: `typeinfer.inferRngInit` decides the argument and this
  // row is never reached for `rnginit`. It stays for arity, hover, and the
  // shared builtin-row bookkeeping.
  rnginit: () => ({ args: [array(1, ['%dynamic'], INTEGER)], kwargs: {}, result: RNGSTATE }),
  // rand(m, rstate) — draw one sample from m using rstate; returns
  // (value, new_rstate). The variate type is m's domain — we keep it
  // as a tvar('T') unified against measure(T)'s argument.
  rand: () => ({
    args:   [measure(tvar('T')), RNGSTATE],
    kwargs: {},
    result: tuple([tvar('T'), RNGSTATE]),
  }),
  // rngstate(bytes) — reconstructs an rngstate from a byte serialisation.
  rngstate: () => ({ args: [array(1, ['%dynamic'], INTEGER)], kwargs: {}, result: RNGSTATE }),

  // ---- Density evaluation (per spec §sec:measure-algebra line 87-89,
  //      §sec:posterior line 433+, §sec:likelihoodof line 340+) -------
  // logdensityof(M, x) — log-density of M at x w.r.t. the implicit
  // reference measure. M may be a measure or a likelihood object;
  // x's type is M's domain.
  logdensityof: () => ({
    args: [measure(tvar('T')), tvar('T')],
    kwargs: {},
    result: REAL,
  }),
  // densityof(M, x) — exp(logdensityof(M, x)). Lowered to that in the
  // engine; first-class on the surface so spec-level density formulas
  // read naturally.
  densityof: () => ({
    args: [measure(tvar('T')), tvar('T')],
    kwargs: {},
    result: REAL,
  }),
  // totalmass(M) — scalar mass of a (possibly unnormalized) measure.
  // For closed-form M, this is a deterministic scalar; for measures
  // with parametric weights it varies with the parameters. The
  // engine materialises it from each measure's tracked logTotalmass
  // (real-scale via exp) at sample time.
  totalmass: () => ({
    args: [measure(tvar('T'))],
    kwargs: {},
    result: REAL,
  }),
  // builtin_logdensityof(kernel, kernel_input, x) — FlatPDL primitive
  // (spec §07 §sec:measure-eval-prims). Per-kernel log-density ABI:
  // direct dispatch to the kernel formula, no measure algebra. The
  // kernel arg is lowered to a string-lit kernel name (see
  // `_lowerBuiltinLogdensityof`), kernel_input is a record matching
  // the kernel's kwarg interface, x's type is the kernel's variate.
  // Loose typing for the kernel_input record (kernel-dependent) and
  // for x; tightening these would require per-kernel arg dispatch
  // mirroring SIGNATURE_FACTORIES, an open follow-up.
  builtin_logdensityof: () => ({
    args: [any(), any(), any()],
    kwargs: {},
    result: REAL,
  }),
  // builtin_sample(rngstate, kernel, kernel_input, [n, m, ...]) — returns
  // a tuple `(X, new_rngstate)`. Variate type and trailing dims are
  // kernel-specific (and depend on the runtime kernel_input), so the
  // tuple's first component is left as `any()` until per-kernel routing
  // lands in typeinfer. Variadic positional dims handled by `variadic`.
  builtin_sample: () => ({
    args: [RNGSTATE, any(), any()],
    kwargs: {},
    result: tuple([any(), RNGSTATE]),
    variadic: 'positional',
  }),
  // Canonical transports: same shape for all four. Result type
  // mirrors the variate (uniform u and normal z share the kernel's
  // dimension, so we leave it as `any()` until per-kernel signatures
  // arrive).
  builtin_touniform:   () => ({ args: [any(), any(), any()], kwargs: {}, result: any() }),
  builtin_fromuniform: () => ({ args: [any(), any(), any()], kwargs: {}, result: any() }),
  builtin_tonormal:    () => ({ args: [any(), any(), any()], kwargs: {}, result: any() }),
  builtin_fromnormal:  () => ({ args: [any(), any(), any()], kwargs: {}, result: any() }),
  // truncate(M, S) — restricts the support of measure M to set S.
  // Per spec §06: ν(A) = M(A ∩ S). Does NOT normalize, so the
  // resulting measure's totalmass shrinks to M(S). The set argument
  // is a bare set expression (built-in name like `posreals`, or a
  // call like `interval(0, inf)`); typed loosely here and validated
  // structurally by the orchestrator's classifier.
  truncate: () => ({
    args: [measure(tvar('T')), any()],
    kwargs: {},
    result: measure(tvar('T')),
  }),
  // pushfwd(f, M) — pushforward of measure M through function f, per
  // spec §06. Result is a measure (over f's codomain, which is not
  // statically tracked here — type variable suffices for downstream
  // "is this a measure" checks done by callers like iid /
  // logdensityof / bayesupdate). The first arg is a callable
  // (function or kernel reified to a function); typed loosely as
  // any() here since we don't have a dedicated callable-type
  // surface in the signature DSL. Validated structurally by the
  // classifier (which checks the fnRef points at a bijection /
  // fn / functionof binding before routing to matPushfwd).
  // pushfwd(f, M) — pushforward of measure M through function f
  // (spec §06). Per spec: when M is a measure → result is a
  // measure; when M is a kernel → result is a kernel. The static
  // signature here can't express that dependency in the existing
  // signature DSL — `inferPushfwd` in typeinfer.ts handles the
  // measure-vs-kernel branch explicitly. This stub signature is a
  // sentinel for `signatureOf` callers; the typeinfer dispatch
  // recognises 'pushfwd' before generic-call lookup so this
  // signature is intentionally permissive (args: [any, any];
  // result: any) to avoid regressing existing kernel-input uses.
  pushfwd: () => ({
    args: [any(), any()],
    kwargs: {},
    result: any(),
  }),
};

function arith2() { return { args: [REAL, REAL], kwargs: {}, result: REAL }; }

/**
 * Look up a built-in op's signature and return a freshly-instantiated
 * copy. Returns null for unknown names — callers treat unknown-op as
 * "deferred result, no arg checks".
 */
// Module-level counter for fresh type-variable IDs. Persists across
// signatureOf calls so two consecutive sites get distinct variables
// (call A's 'T_0' must not unify with call B's 'T_0').
let FRESH_COUNTER = 0;

function signatureOf(opName: string) {
  // Phase 2 (engine-concepts §18): declared ops carry their signature
  // on the OpDecl in ops.ts. Consult that registry first; fall
  // through to SIGNATURE_FACTORIES for ops that haven't migrated.
  // We require lazily to avoid a module-load cycle (ops.ts has no
  // dep on types.ts today, but ops-declarations.ts could in future,
  // and the lazy form is robust either way).
  let sig;
  try {
    const opsModule = require('./ops.ts');
    const declared = opsModule.signatureOf(opName);
    if (declared) {
      sig = declared;
    }
  } catch (_) {
    // ops.ts not yet loaded (e.g. during very-early type-system
    // bootstrap) — fall through to SIGNATURE_FACTORIES.
  }
  if (!sig) {
    const f = (SIGNATURE_FACTORIES as any)[opName];
    if (!f) return null;
    sig = f();
  }
  // Re-key the signature's type variables so two call sites can't share
  // unification state. The module-level FRESH_COUNTER guarantees
  // cross-call uniqueness; the per-signature `sub` map keeps the
  // signature's internal sharing intact (so 'T' in args and 'T' in
  // result still bind to the same fresh variable).
  const sub = new Map();
  function fresh(t: any): any {
    if (!t) return t;
    if (t.kind === 'var') {
      let m = sub.get(t.id);
      if (!m) {
        m = tvar(t.id + '_' + (FRESH_COUNTER++));
        sub.set(t.id, m);
      }
      return m;
    }
    if (t.kind === 'measure') {
      // Preserve P2 sample/batch/event shape metadata across
      // signatureOf's fresh-variable rewrite. Shape fields are
      // integer arrays, not type variables, so they pass through
      // unchanged.
      const opts: any = {};
      if (t.sampleShape !== undefined) opts.sampleShape = t.sampleShape;
      if (t.batchShape  !== undefined) opts.batchShape  = t.batchShape;
      if (t.eventShape  !== undefined) opts.eventShape  = t.eventShape;
      if (t.mass        !== undefined) opts.mass        = t.mass;
      return measure(fresh(t.domain), opts);
    }
    if (t.kind === 'array')   return array(t.rank, t.shape.slice(), fresh(t.elem));
    if (t.kind === 'tuple')   return tuple(t.elems.map(fresh));
    if (t.kind === 'record') {
      const out: Record<string, any> = {};
      for (const k in t.fields) out[k] = fresh(t.fields[k]);
      return record(out);
    }
    return t;
  }
  const out: any = {
    args:     sig.args ? sig.args.map(fresh) : sig.args,
    kwargs:   {} as Record<string, any>,
    result:   fresh(sig.result),
    variadic: sig.variadic || null,
    special:  sig.special  || null,
    ...(sig.complexResult === true ? { complexResult: true } : {}),
    ...(sig.minArgs !== undefined ? { minArgs: sig.minArgs } : {}),
  };
  for (const k in sig.kwargs) out.kwargs[k] = fresh(sig.kwargs[k]);
  return out;
}

/** Whether this op has a known signature. */
function hasSignature(opName: string) {
  return Object.prototype.hasOwnProperty.call(SIGNATURE_FACTORIES, opName);
}

module.exports = {
  // Constructors
  deferred, failed, any, scalar, array, tvector, record, table, rowRecordType, tuple, measure, rngstate, tvar,
  funcType, kernelType, likelihood, moduleType, acceptsPositional, builtinInterface,
  REAL, INTEGER, BOOLEAN, COMPLEX, STRING, RNGSTATE,
  // Total-mass classes (spec §11)
  MASS_DEFERRED, MASS_NULL, MASS_NORMALIZED, MASS_FINITE, MASS_LOCALLY_FINITE, MASS_UNKNOWN,
  // Operations
  equal, substitute, unify, unifyArith, show, isMeasure, isValue, isCallable,
  // Signatures
  signatureOf, hasSignature,
};
