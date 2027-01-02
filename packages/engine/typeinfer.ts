'use strict';

// FlatPIR structural type inference.
//
// Operates on the LoweredModule produced by `pir.lowerToModule(...)`.
// Walks each binding's lowered RHS, infers a type for every call,
// writes per-call meta annotations (FlatPIR `(%meta type phase)`,
// type slot only — phase is in phaseinfer.js), and sets
// `binding.inferredType` to the type of the binding's outermost
// expression for fast lookup.
//
// Diagnostics are collected into a flat array compatible with the
// analyzer's existing diagnostic stream (same {severity, message,
// loc} shape) so they merge cleanly into the editor.
//
// Why on lowered IR
// =================
// The source AST has many node kinds (BinaryExpr, UnaryExpr,
// ArrayLiteral, TupleLiteral, FieldAccess, etc.). FlatPIR collapses
// them all to calls — `add`, `mul`, `vector`, `tuple`, `get_field`,
// etc. The inference pass over the IR is therefore one switch on
// {lit, const, ref, hole, call}, with the call case dispatching by
// op name. Cleaner; fewer special cases.
//
// Polymorphism
// ============
// Built-in signatures use type variables (`weighted: (real,
// measure<T>) → measure<T>`); types.js's unify handles them.
//
// User-defined function/kernel signatures carry a definition-time result.
// Direct local and imported reifications also specialize a private body copy
// with concrete call arguments. Imported bodies retain their own module's
// fixed resolver and annotations. Unresolved early signatures remain partial.
//
// Scopes
// ======
// Placeholder parameters use `%local`. Identifier-bound cuts retain `self`
// references and carry their source names on the scope map. Derived bindings
// below those cuts infer in a scope-specific cache. Unaffected self references
// use the module's binding types.

import type { IRNode } from './engine-types';

const T = require('./types.ts');
const { bareHeadName } = require('./ir-walk.ts');
const SC = require('./shape-contract.ts');
const builtins = require('./builtins.ts');
const aggregateShape = require('./aggregate-shape.ts');
const paramNames = require('./builtin-param-names.ts');
const vsLib = require('./value-set.ts');
const collectionDomain = require('./collection-domain-heads.ts');
const { COMPLEX_VALUED_OPS } = require('./ops.ts');

// =====================================================================
// Constant maps (carried over from the AST-based version)
// =====================================================================

const CONST_TYPES: Record<string, any> = {
  pi:    T.REAL,
  inf:   T.REAL,
  im:    T.COMPLEX,
  true:  T.BOOLEAN,
  false: T.BOOLEAN,
};

const SET_VALUE_TYPES: Record<string, any> = {
  reals: T.REAL, posreals: T.REAL, nonnegreals: T.REAL, unitinterval: T.REAL,
  integers: T.INTEGER, posintegers: T.INTEGER, nonnegintegers: T.INTEGER,
  booleans: T.BOOLEAN,
  complexes: T.COMPLEX,
  rngstates: T.any(),
  anything: T.any(),
};

// Op classifications for shape-polymorphic inference. Binary ops
// take two numeric operands and return a numeric of the broadcast
// shape (scalar/scalar → scalar; scalar+array → array; array+array
// of matching shape → array). Unary ops take one numeric and
// return the same shape. Comparisons take two numerics and return
// boolean of the broadcast shape (so vec_a < vec_b yields
// array<bool>; scalar_a < vec_b yields array<bool> too).
const BINARY_ARITH_OPS = new Set(['add', 'sub', 'mul', 'div', 'mod', 'pow']);
const UNARY_ARITH_OPS  = new Set([
  'neg', 'pos', 'abs', 'abs2', 'exp', 'log', 'log2', 'log10', 'sqrt',
  'sin', 'cos', 'floor', 'ceil', 'round',
  'tan', 'asin', 'acos', 'atan', 'sinh', 'cosh', 'tanh', 'asinh', 'acosh', 'atanh',
]);
const COMPARISON_OPS = new Set(['lt', 'le', 'gt', 'ge', 'equal', 'unequal']);
// §07 "Elementary functions": "All accept scalar arguments and return scalar
// results." An array or transposed-vector operand is therefore a static
// error, not an implicit elementwise lift — the elementwise spelling is the
// dotted / `broadcast` form. `abs`/`exp`/`log`/`log10`/`sqrt`/`sin`/`cos`/
// `floor`/`ceil`/`round`/`div`/`mod` used to lift silently and the rest of
// the table already refused; this set makes the whole table refuse alike.
const ELEMENTARY_OPS = new Set([
  'exp', 'log', 'log2', 'log10', 'sqrt', 'abs', 'abs2',
  'sin', 'cos', 'tan', 'asin', 'acos', 'atan', 'atan2',
  'sinh', 'cosh', 'tanh', 'asinh', 'acosh', 'atanh',
  'log1p', 'expm1', 'log1mexp', 'softplus', 'logaddexp', 'min', 'max', 'floor', 'ceil', 'round',
  'div', 'mod', 'conj', 'cis', 'gamma', 'loggamma',
  'logit', 'invlogit', 'probit', 'invprobit',
]);
// The elementary table plus §07's operator-equivalent `pow`, whose domain
// column reads "scalars (real or complex; …)" — the only operator-equivalent
// row that lists no array form.
// Catalogue parameters §08 declares as matrices.
const MATRIX_PARAMS: Record<string, string[]> = {
  MvNormal: ['cov'],
  Wishart: ['scale'],
  InverseWishart: ['scale'],
};

// The kernel argument index of each measure-evaluation primitive (spec §07).
const KERNEL_SLOT: Record<string, number> = {
  builtin_logdensityof: 0, builtin_touniform: 0, builtin_fromuniform: 0,
  builtin_tonormal: 0, builtin_fromnormal: 0, builtin_sample: 1,
};

/** Rows of record type `record` collected into a table (spec §03): a nested
 *  record field becomes a nested table column. */
function recordRowsTable(record: any, nrows: any): any {
  const columns: Record<string, any> = {};
  for (const [name, field] of Object.entries(record.fields) as [string, any][]) {
    columns[name] = field.kind === 'record' ? recordRowsTable(field, nrows) : field;
  }
  return T.table(columns, nrows);
}

/** The sequence of `steps` accumulator states, one per item of a tuple state: §03
 *  keeps a tuple out of an array, so a tuple state collects componentwise, as §04
 *  `broadcast` collects a tuple-returning callable. A record item collects into a
 *  table, as a record state does. */
function scanHistory(state: any, steps: any): any {
  if (state.kind === 'tuple') return T.tuple(state.elems.map((e: any) => scanHistory(e, steps)));
  if (state.kind === 'record') return recordRowsTable(state, steps);
  return T.array(1, [steps], state);
}

/** The positional form §04 "Explicit callback parameters" gives each operation
 *  that takes one optional final parameter `p`. */
const CALLBACK_PARAMETER_FORMS: Record<string, string> = {
  weighted: 'weighted(f, M, p)',
  logweighted: 'logweighted(f, M, p)',
  pushfwd: 'pushfwd(f, M, p)',
  reduce: 'reduce(f, xs, p)',
  markovchain: 'markovchain(kernel, init, n, p)',
  filter: 'filter(pred, data, p)',
  scan: 'scan(f, init, xs, p)',
  kscan: 'kscan(kernel, init, xs, p)',
};

function isVectorOfVectors(t: any): boolean {
  return t?.kind === 'array' && t.rank === 1 && t.elem?.kind === 'array';
}

// §07 "Scalar restrictions and constructors" gives `boolean`, `integer` and
// `real` the domain "any scalar numeric".
const SCALAR_CONSTRUCTOR_OPS = new Set(['boolean', 'integer', 'real']);
// §07 rows whose domain reads "vectors", which §03 says covers transposed
// vectors unless noted otherwise: the norms and normalisations and the scans.
const VECTOR_DOMAIN_OPS = new Set([
  'l1norm', 'l2norm', 'linfnorm', 'l1unit', 'l2unit', 'logsumexp', 'softmax', 'logsoftmax',
  'cumsum', 'cumprod', 'cummax', 'cummin',
]);
const SCALAR_ONLY_OPS = new Set([...ELEMENTARY_OPS, ...SCALAR_CONSTRUCTOR_OPS, 'pow']);
const { operatorDomainViolation, kindOf: operandKind, extentOf, asGuess, unresolved: isGuess } = require('./operator-domains.ts');
// The four FlatPDL transports (spec §07) — undefined on discrete kernels.
const TRANSPORT_OPS = new Set([
  'builtin_touniform', 'builtin_fromuniform',
  'builtin_tonormal', 'builtin_fromnormal',
]);

// =====================================================================
// Public entry
// =====================================================================

/**
 * Run type inference over a LoweredModule. Mutates each binding to
 * set `binding.inferredType` and writes per-call `meta.type`
 * annotations. Returns diagnostics for type mismatches; loc fields
 * point at the source AST positions captured during lowering.
 *
 * `opts.resolveFixed` (optional): a callback the inference pass
 * invokes at shape positions to fold constant expressions to
 * concrete integers — `iid(M, n)` where `n = length(data)` becomes
 * `array([N], elem)` rather than `array([%dynamic], elem)`. Caller
 * builds the resolver via `fixed-eval.makeResolver(...)`; typeinfer
 * stays unaware of the value-mode evaluator. Engine-concepts §17.1
 * "resolve, don't rewrite" — the resolver is consulted only at
 * narrowly-identified shape positions, and only the resulting
 * integer is embedded in type annotations; the source IR is left
 * intact in either case.
 */
// Tests switch the call-result reuse in checkUserCall off, to prove it changes
// no type or diagnostic, and count how often it applies.
const callResultReuse = { enabled: true, hits: 0 };

// §06 likelihoodof carries the kernel's input list across bindings and modules.
// Keep generic kernel definitions alongside that list, outside serialized types.
type KernelBody = { type: any; rhs: IRNode; module: any };
const kernelBodies = new WeakMap<object, KernelBody[]>();

function inferTypes(loweredModule: any, opts?: { linked?: boolean; resolveFixed?: any; modules?: any }) {
  const ctx = createInferenceContext(loweredModule, opts);
  for (const [name] of loweredModule.bindings) ctx.inferBinding(name);
  // Refinement domains over the type-inferred module (engine-concepts
  // §17.3), in dependency order: valueset (the third `%meta` slot) THEN
  // normalization (the `%mass` class — its Lebesgue/Counting rule reads
  // set boundedness). The mass pass also raises the
  // normalize-of-infinite/null static error.
  ctx.fillValuesets();
  ctx.fillMasses();
  // §04 draw and measure reification require normalized sources.
  ctx.checkSamplingMass();
  ctx.checkLawofMass();
  // Consumer of the valueset domain: flag distribution parameters whose
  // value set is PROVABLY outside the parameter's required domain (spec
  // §08), e.g. `Normal(sigma = -1.0)`. Reads the valuesets filled above.
  ctx.checkDomainContracts();
  ctx.checkModuleSubstitutionTypes();
  // Spec §06 "Known-bijection registry": a domain-restricted pushfwd
  // forward (log/log10/sqrt/log1p/logit/probit) additionally requires the
  // base measure's support to lie within that domain — refuse (error
  // diagnostic) rather than silently score a sub-probability measure
  // (#260 (c)).
  ctx.checkPushfwdDomainContracts();
  // Spec §04 "Reification and module scope": functionof/kernelof may not
  // take a cross-module parametric value as an input. Needs the dep
  // registry (cross-module phases) — a no-op without a bundle.
  ctx.checkCrossModuleReification();
  return ctx.diagnostics;
  // NOTE: no eager post-binding const-eval pass. The resolver is
  // demand-driven (engine-concepts §17.1) — it's invoked only from
  // shape positions and recursively descends into refs ONLY as
  // needed. Shape-observer short-circuits (length/lengthof/sizeof
  // reading from inferredType) prevent the recursion from
  // materialising expensive bindings whose value isn't actually
  // needed for any shape. This is the "query system" / lazy-eval
  // pattern from rustc/salsa, Haskell, Idris/Agda.
}

/**
 * On-demand inference at a synthetic call site: given a body
 * expression and a scope binding param names to concrete input
 * types, return the inferred result type. Used for plot-time
 * specialization of polymorphic functions — the module-level
 * inference produces a best-effort type with `any` inputs, but
 * when we plot we have specific input types and can specialize
 * exactly, the same way a real call site would.
 *
 * Assumes the module has already been processed by inferTypes
 * (each binding has its inferredType set). Lazy inferBinding
 * still works if not — it'll walk on demand.
 *
 * @param loweredModule  the module produced by `lower(ast)`
 * @param expr           an IR expression (typically the body of a
 *                        functionof / kernelof)
 * @param paramTypes     Map<paramName, type>; each %local-ref
 *                        inside `expr` resolves through this.
 * @returns inferred type of `expr` in that scope
 */
function inferExprInScope(loweredModule: any, expr: IRNode, paramTypes: any) {
  const ctx = createInferenceContext(loweredModule);
  const scopes = paramTypes ? [paramTypes] : [];
  return ctx.inferExpr(expr, scopes);
}

/**
 * Build a fresh inference context bound to a LoweredModule. Returns
 * the `diagnostics` accumulator and the same `inferBinding` /
 * `inferExpr` helpers that drive the module-level pass — exposing
 * them lets external callers run inference on synthetic
 * expressions (call sites, sub-bodies) reusing exactly the same
 * rules. Cycle detection (visiting/visited) is per-context, so
 * separate contexts don't interfere.
 */
function createInferenceContext(loweredModule: any, opts?: { linked?: boolean; resolveFixed?: any; modules?: any; reuseInferred?: boolean },
    definitions = new WeakMap<object, { rhs: IRNode; module: any }>(),
    reinferring = new Map<IRNode, Map<string, any>[]>()) {
  const diagnostics: any[] = [];
  const visiting = new Set();
  const visited  = new Set();
  const resolveFixed = opts && opts.resolveFixed;
  // Registry of compiled sibling modules (resolved-path → compiled
  // module), for cross-module `load_module` ref resolution (spec §04/§11).
  // Absent for a standalone single-file compile or an on-demand
  // inferExprInScope call — then `mod.x` stays `deferred`.
  const modules = opts && opts.modules;
  const scopedBindings = new WeakMap<object, Map<string, any>>();
  // Shape checks revisit their operands. A specialization owns its scope and diagnostics.
  const inferredCalls = new WeakMap<object, { scopes: any; type: any }>();
  const reportedCycles = new Set<string>();
  const { mapIR, identifierBoundParams } = require('./ir-walk.ts');

  // Inference replaces metadata slots, not the immutable type/value objects
  // they contain. Copy IR nodes and metadata owners without copying those
  // potentially large annotation trees at every call site.
  function copyForInference(ir: any): any {
    return mapIR(ir, (node: any) => node && typeof node === 'object'
      ? { ...node, ...(node.meta ? { meta: { ...node.meta } } : {}) } : node);
  }

  // A literal data tree contains no references for a boundary to replace.
  // Sharing its type avoids copying every observation into every scope.
  function isLiteralData(ir: IRNode): boolean {
    if (ir.kind === 'lit') return true;
    if (ir.kind !== 'call' || ir.target || ir.kwargs) return false;
    switch (ir.op) {
      case 'vector': case 'rowstack': case 'array': case 'cat':
        return !!ir.args?.every(isLiteralData);
      case 'record': case 'table':
        return !ir.args && !!ir.fields?.every(field => isLiteralData(field.value));
      default:
        return false;
    }
  }

  /** §04 linked instances can share every source coordinate. Only diagnostics
   * need qualified locations. A recursive dependency claims its errors first,
   * and reportCallErrors moves a specialization error to its caller's site. */
  function qualifyDiagnostics(name: string, before: number) {
    if (!opts?.linked) return;
    for (let i = before; i < diagnostics.length; i++) {
      const d = diagnostics[i];
      if (d.loc && d.loc.linkedBinding == null) d.loc = { ...d.loc, linkedBinding: name };
    }
  }

  function visitBindings(visit: (ir: any) => void) {
    for (const [name, b] of loweredModule.bindings) {
      const before = diagnostics.length;
      visit(b.rhs);
      qualifyDiagnostics(name, before);
    }
  }

  function inferBinding(name: any, scopes?: any[]): any {
    const b = loweredModule.bindings.get(name);
    if (!b)                   return T.failed('unknown binding "' + name + '"');
    // Recursion remains a cycle even when a nested reification changes scope.
    if (visiting.has(name)) {
      if (!reportedCycles.has(name)) {
        reportedCycles.add(name);
        diagnostics.push({ severity: 'error', code: 'binding-cycle', message: 'cyclic binding dependency at "' + name + '"',
          loc: b.rhs?.loc });
        qualifyDiagnostics(name, diagnostics.length - 1);
      }
      return T.failed('cyclic type inference at "' + name + '"');
    }
    // Placeholder scopes cannot change a module self reference. Only
    // identifier-bound cuts require a separate binding inference cache.
    if (scopes && scopes.some((scope: any) => scope.bindingNames?.size > 0)) {
      let types = scopedBindings.get(scopes);
      if (!types) {
        types = new Map();
        scopedBindings.set(scopes, types);
      }
      if (types.has(name)) return types.get(name);
      // Only calls inferred without diagnostics enter inferredCalls.
      const cached = inferredCalls.get(b.rhs);
      // A definition takes its boundary types from the bindings themselves.
      // Only a call or speculative check can change them, including in an
      // enclosing scope. Never reuse a result that reported a diagnostic.
      if (cached && !cached.scopes.length && (isLiteralData(b.rhs)
          || (scopes.length === 1 && scopes[0].autoInputs)
          || scopes.every((s: any) => !s.bindingNames?.size || s.sameBindingTypes))) {
        types.set(name, cached.type);
        return cached.type;
      }
      visiting.add(name);
      // Call-site inference owns its annotations. Never specialize the
      // module's stored binding or expression metadata in place.
      try {
        const t = inferExpr(copyForInference(b.rhs), scopes);
        types.set(name, t);
        return t;
      } finally { visiting.delete(name); }
    }
    // Imported modules already carry type, value-set, and mass refinements.
    // Recomputing an unaffected binding here would overwrite those refinements.
    if (opts?.reuseInferred && b.inferredType) return b.inferredType;
    if (visited.has(name))    return b.inferredType || T.deferred();
    visiting.add(name);
    const before = diagnostics.length;
    const t: any = inferExpr(b.rhs, []);   // [] = no enclosing scopes
    qualifyDiagnostics(name, before);
    visiting.delete(name);
    visited.add(name);
    b.inferredType = t;
    return t;
  }

  // -------------------------------------------------------------------
  // Expression-level inference
  // -------------------------------------------------------------------
  // `scopes` is a stack of Map<paramName, type> for each enclosing
  // functionof/kernelof. Top of stack is the innermost scope.

  function inferExpr(expr: any, scopes: any): any {
    if (!expr) return T.failed('null expression');
    switch (expr.kind) {
      case 'lit':   return inferLit(expr);
      case 'const': return inferConst(expr);
      case 'ref':   return inferRef(expr, scopes);
      case 'hole':  return T.any();   // bound positionally inside fn(...)
      case 'call': {
        const cached = inferredCalls.get(expr);
        if (cached && cached.scopes === scopes) return cached.type;
        const before = diagnostics.length;
        const type = inferCall(expr, scopes);
        if (diagnostics.length === before) inferredCalls.set(expr, { scopes, type });
        return type;
      }
    }
    return T.deferred();
  }

  function inferLit(expr: any) {
    const v = expr.value;
    if (typeof v === 'number') {
      // Lower.js preserves the lexical-form distinction in `numType`
      // (integer literals have no decimal/exponent in source).
      // Fall back to runtime check for synthesized lits without it.
      if (expr.numType === 'integer') return T.INTEGER;
      if (expr.numType === 'real')    return T.REAL;
      return Number.isInteger(v) ? T.INTEGER : T.REAL;
    }
    if (typeof v === 'boolean') return T.BOOLEAN;
    if (typeof v === 'string')  return T.STRING;
    return T.deferred();
  }

  function inferConst(expr: any) {
    if (CONST_TYPES[expr.name])  return CONST_TYPES[expr.name];
    if (builtins.isSet(expr.name)) return setMarker(expr.name);
    return T.any();
  }

  function inferRef(expr: any, scopes: any): any {
    if (expr.ns === '%local') {
      // Look up in the scope stack from innermost outward.
      for (let i = scopes.length - 1; i >= 0; i--) {
        if (scopes[i].has(expr.name)) return scopes[i].get(expr.name);
      }
      return T.failed('unbound %local "' + expr.name + '"');
    }
    if (expr.ns === 'self') {
      for (let i = scopes.length - 1; i >= 0; i--) {
        if (scopes[i].bindingNames?.has(expr.name)) return scopes[i].get(expr.name);
      }
      if (loweredModule.bindings.has(expr.name)) return inferBinding(expr.name, scopes);
      // Some surface idents (constants, set names) lower as refs
      // rather than const — handle that gracefully here too.
      if (CONST_TYPES[expr.name])    return CONST_TYPES[expr.name];
      if (builtins.isSet(expr.name)) return setMarker(expr.name);
      if (builtins.BUILTIN_FUNCTIONS.has(expr.name) || builtins.DISTRIBUTIONS.has(expr.name)) {
        const sig = T.signatureOf(expr.name), iface = T.builtinInterface(expr.name, sig);
        if (iface) return { kind: T.isMeasure(sig.result) ? 'kernel' : 'function',
          ...iface, result: sig.result };
        return T.any();
      }
      return T.failed('undefined name "' + expr.name + '"');
    }
    // Cross-module ref — `(%ref mod X)` resolves through the
    // module binding's loaded definition (spec §11). For standard
    // modules (engine-provided), look the binding up in the
    // registry; for `load_module` modules, the resolver descends
    // into the loaded LoweredModule (open follow-up — see
    // TODO-flatppl-js §multi-file).
    return inferCrossModuleRef(expr);
  }

  // Resolve `(%ref <module-alias> <name>)` through the module
  // binding's loaded definition. The module-alias is itself a
  // self-namespaced binding; we read its lowered IR to determine
  // which kind of module load (standard_module or load_module) and
  // dispatch accordingly.
  function inferCrossModuleRef(expr: any): any {
    const modAlias = expr.ns;
    const modBindingLoweredBinding = loweredModule.bindings.get(modAlias);
    if (!modBindingLoweredBinding) {
      return T.failed("undefined module alias '" + modAlias + "'");
    }
    const modRhs = modBindingLoweredBinding.rhs;
    if (!modRhs || modRhs.kind !== 'call'
        || (modRhs.op !== 'standard_module' && modRhs.op !== 'load_module')) {
      return T.failed("'" + modAlias
        + "' is not a module binding (cannot resolve "
        + modAlias + "." + expr.name + ")");
    }
    if (modRhs.op === 'standard_module') {
      return resolveStandardModuleRef(modRhs, expr.name, modAlias, expr.loc);
    }
    return resolveUserModuleRef(expr, modAlias);
  }

  // Resolve `(%ref <alias> <name>)` through a user `load_module(...)`
  // dependency (spec §04 Module composition + §11 cross-module
  // inference). The dependency was compiled (and type-inferred) before
  // this module, so its binding's `inferredType` is already available in
  // the `modules` registry. Enforces the spec §04 access rules — only
  // PUBLIC, fixed/parametric bindings cross the module boundary
  // (stochastic boundary) — emitting a diagnostic on the offending ref.
  function resolveUserModuleRef(expr: any, modAlias: string): any {
    if (!modules) return T.deferred();          // no compile ctx (e.g. inferExprInScope)
    const reg = loweredModule.moduleRegistry && loweredModule.moduleRegistry[modAlias];
    const path = reg && reg.path;
    if (!path) return T.deferred();             // unresolved path — already diagnosed by the bundle compiler
    const dep = modules.get(path);
    if (!dep) return T.deferred();              // missing source — already diagnosed
    const bindingName = expr.name;
    const depBinding = dep.loweredModule.bindings.get(bindingName);
    if (!depBinding) {
      diagnostics.push({ severity: 'error',
        message: "'" + bindingName + "' is not a binding of module '" + modAlias
          + "' (loaded from '" + path + "')",
        loc: expr.loc });
      return T.failed("'" + bindingName + "' not in module '" + modAlias + "'");
    }
    // Spec §04 "Binding names": only public bindings form the module's
    // interface; underscore-private bindings are not accessible.
    if (!dep.loweredModule.publicSet.has(bindingName)) {
      diagnostics.push({ severity: 'error',
        message: "'" + bindingName + "' is private to module '" + modAlias
          + "' and not accessible across the module boundary",
        loc: expr.loc });
      return T.failed("'" + bindingName + "' is private to '" + modAlias + "'");
    }
    // Spec §04 "Stochastic boundary": stochastic bindings (direct draws
    // or unreified draw-descendants) are invisible to the loading module.
    if (depBinding.phase === 'stochastic') {
      diagnostics.push({ severity: 'error',
        message: "'" + bindingName + "' is a stochastic binding of module '"
          + modAlias + "' — only fixed or parametric bindings cross the "
          + 'module boundary (spec §04). Reify it via lawof / kernelof first.',
        loc: expr.loc });
      return T.failed("'" + bindingName + "' is stochastic (module boundary)");
    }
    const standalone = depBinding.inferredType || T.deferred();
    if (depBinding.rhs?.op === 'functionof' && T.isCallable(standalone)) {
      definitions.set(standalone, { rhs: depBinding.rhs, module: dep.loweredModule });
    }
    // A module input can also determine the rank inside a function. Use
    // the same substituted module when specializing its body at a call.
    if (!T.isCallable(standalone) && standalone.kind !== 'deferred' && !_hasDynamicExtent(standalone)) return standalone;
    const sharper = _retypeUnderSubstitution(modAlias, path, bindingName);
    return sharper && sharper.kind !== 'failed' && sharper.kind !== 'deferred' ? sharper : standalone;
  }

  function _hasDynamicExtent(t: any): boolean {
    if (!t || typeof t !== 'object') return false;
    if (t.kind === 'array') return t.shape.includes('%dynamic') || _hasDynamicExtent(t.elem);
    if (t.kind === 'tvector') return t.length === '%dynamic' || _hasDynamicExtent(t.elem);
    if (t.kind === 'measure') return _hasDynamicExtent(t.domain);
    if (t.kind === 'record') return Object.values(t.fields).some(_hasDynamicExtent);
    if (t.kind === 'tuple') return t.elems.some(_hasDynamicExtent);
    return false;
  }

  // A dependency is typed standalone, so a size behind one of its inputs is
  // `%dynamic` there. When `load_module` pins that input to a constant, type
  // the binding again in a copy of the dependency whose input is that
  // constant, so `m.x` carries the shape the substitution fixes.
  const substitutedContexts = new Map<string, any>();
  function _retypeUnderSubstitution(modAlias: string, path: string, bindingName: string): any {
    if (!substitutedContexts.has(modAlias)) substitutedContexts.set(modAlias, _substitutedContext(modAlias, path));
    const ctx = substitutedContexts.get(modAlias);
    return ctx ? ctx.inferBinding(bindingName) : null;
  }
  function _substitutedContext(modAlias: string, path: string): any {
    const assigns = loweredModule.bindings.get(modAlias)?.rhs?.assigns;
    const dep = modules?.get(path);
    if (!dep || !Array.isArray(assigns) || assigns.length === 0) return null;
    const pinned = new Map<string, any>();
    for (const a of assigns) {
      const v = a.value?.kind === 'lit' ? a.value.value : (resolveFixed ? resolveFixed(a.value) : undefined);
      if (typeof v !== 'number' || !Number.isFinite(v)) continue;
      const t: any = inferExpr(a.value, []);
      const numType = t?.kind === 'scalar' && t.prim === 'integer' ? 'integer' : 'real';
      pinned.set(a.name, { kind: 'lit', value: v, numType, loc: a.value.loc });
    }
    if (pinned.size === 0) return null;
    const bindings = new Map<string, any>();
    for (const [name, b] of dep.loweredModule.bindings) {
      bindings.set(name, { ...b, inferredType: undefined,
        rhs: pinned.has(name) ? pinned.get(name) : copyForInference(b.rhs) });
    }
    const copy = { ...dep.loweredModule, bindings };
    return createInferenceContext(copy, {
      modules, resolveFixed: require('./fixed-eval.ts').makeResolver({ loweredModule: copy }),
    }, definitions, reinferring);
  }

  function resolveStandardModuleRef(stdModCall: any, bindingName: string, modAlias: string,
      loc: any): any {
    // `standard_module(<name-lit>, <compat-lit>)`. Both args are
    // literal strings — the analyzer validates this shape upstream.
    const args = stdModCall.args || [];
    const nameArg = args[0], compatArg = args[1];
    if (!nameArg || nameArg.kind !== 'lit' || typeof nameArg.value !== 'string'
        || !compatArg || compatArg.kind !== 'lit' || typeof compatArg.value !== 'string') {
      return T.failed(modAlias + ': standard_module() requires literal name+compat strings');
    }
    const stdName = nameArg.value;
    const stdCompat = compatArg.value;
    const stdModules = require('./standard-modules.ts');
    const entry = stdModules.lookupStandardModule(stdName, stdCompat);
    // §04 "Name resolution": a qualified name that resolves nowhere is a
    // static error, as an unknown base name is.
    if (!entry) {
      return unresolvedModuleRef("standard module '" + stdName + "@" + stdCompat
        + "' is not provided by this engine", loc);
    }
    const desc = entry.bindings.get(bindingName);
    // The density layer resolves these by name, so they stay untyped here.
    if (!desc && entry.distributions?.has(bindingName)) return T.deferred();
    if (!desc && entry.unimplemented?.has(bindingName)) {
      return unresolvedModuleRef("'" + modAlias + "." + bindingName + "': §09 member '"
        + stdName + "." + bindingName + "' is not implemented by this engine", loc);
    }
    if (!desc) {
      return unresolvedModuleRef("'" + modAlias + "." + bindingName + "': standard module '"
        + stdName + "@" + stdCompat + "' has no binding '" + bindingName + "'", loc);
    }
    // Each descriptor kind maps to a different type signal:
    //   - 'function': a `funcType(...)` per the descriptor's sig
    //     (built from types.ts factories at registration time).
    //   - 'value':    the descriptor's value already carries the
    //     concrete type (e.g. a literal scalar / array).
    //   - 'distribution': a kernel constructor — treated as a
    //     function returning a measure (the dist call's domain
    //     comes from the descriptor's `domain` field).
    if (desc.kind === 'function' && desc.sig) {
      return desc.realResult ? { ...desc.sig, realResult: desc.realResult } : desc.sig;
    }
    if (desc.kind === 'value' && desc.valueType) {
      return desc.valueType;
    }
    if (desc.kind === 'distribution' && desc.sig) {
      return desc.sig;
    }
    return T.deferred();
  }

  // A ref is inferred once per use, and a call head once more through its
  // call, so report each located failure once.
  const _reportedModuleRefs = new Set<string>();
  function unresolvedModuleRef(message: string, loc: any): any {
    const key = message + '@' + (loc ? loc.start.line + ':' + loc.start.col : '');
    if (!_reportedModuleRefs.has(key)) {
      _reportedModuleRefs.add(key);
      diagnostics.push({ severity: 'error', message, loc });
    }
    return T.failed(message);
  }

  function inferCall(expr: any, scopes: any): any {
    // User-defined call: lower.js puts the callee on `target`.
    if (expr.target) return inferUserCall(expr, scopes);

    // A standard module's distribution call, marked by lower from the module
    // entry's distribution set. Vector laws carry their declared signature.
    if (expr.moduleDistribution) {
      if (require('./regression.ts').NAMES.has(expr.op)) return write(inferGenericCall(expr, scopes), expr);
      for (const a of expr.args || []) inferExpr(a, scopes);
      for (const k of Object.keys(expr.kwargs || {})) inferExpr(expr.kwargs[k], scopes);
      return write(T.measure(T.REAL), expr);
    }

    // Expression-headed user call (spec §11 %call, b070d0a): the callee
    // is an expression — an inline reification in the common case
    // (`functionof(e, p = a)(2.5)`, a lambda application) — that must
    // evaluate to a user-defined callable. Infer the callee; a
    // function / kernel type applies to its result (monomorphic, like
    // inferUserCall); anything else is the typing-condition failure.
    if (expr.callee) {
      const calleeT = inferExpr(expr.callee, scopes);
      if (calleeT && (calleeT.kind === 'function' || calleeT.kind === 'kernel')) {
        return checkUserCall({ ...expr, target: { ns: 'self', name: '<expression>' } },
          scopes, calleeT, { rhs: expr.callee }, loweredModule, true, null);
      }
      if (calleeT && calleeT.kind === 'failed') {
        return write(T.failed('expression-headed call cascade'), expr);
      }
      if (calleeT && ['any', 'deferred', 'var'].includes(calleeT.kind)) {
        return write(T.deferred(), expr);
      }
      return write(T.failed('expression-headed call: callee must evaluate to a '
        + 'user-defined callable (function or kernel), got '
        + T.show(calleeT)), expr);
    }

    // §04 auto-splatting for builtins runs BEFORE the op switch. Many ops have a
    // dedicated inference path (`pow`, the arith pairs, …) and only some fall
    // through to `inferGenericCall`, so hooking one typing function would cover
    // only part of the surface. Rewriting the ARGS here means every path — and
    // the evaluator, which reads the same IR — sees an ordinary positional call,
    // leaving exactly one site that knows the rule.
    const splatFailure = _applyBuiltinSplat(expr, scopes);
    if (splatFailure) return write(splatFailure, expr);
    if (expr.op === 'load_data') {
      const source = resolveBindingRefs(expr.kwargs?.source || expr.args?.[0]);
      if (source?.kind === 'lit' && typeof source.value === 'string') {
        try { require('./module-resolve.ts').validateSource(source.value); }
        catch (e: any) {
          diagnostics.push({ severity: 'error', message: e.message, loc: expr.loc });
          return write(T.failed('unsupported source scheme'), expr);
        }
      }
      return write(setValueType(expr.kwargs?.valueset || expr.args?.[1], scopes) || T.deferred(), expr);
    }

    // §07's collection domain, on the BARE call, for the same reason and from
    // the same table. Sited here for the reason the splat is: many of these
    // heads have a dedicated typing path (`transpose`, the table reductions,
    // `reverse`) and only some reach `inferGenericCall`, so one site before the
    // switch is the whole surface.
    const domainFailure = _refuseBareCollectionDomainCall(expr, scopes);
    if (domainFailure) return write(domainFailure, expr);
    const slotFailure = _refuseRealIntegerSlot(expr, scopes);
    if (slotFailure) return write(slotFailure, expr);
    const restrictFailure = _refuseLiteralOutsideRestriction(expr);
    if (restrictFailure) return write(restrictFailure, expr);
    const membershipFailure = _refuseMembershipType(expr, scopes);
    if (membershipFailure) return write(membershipFailure, expr);

    // Special-cased ops whose result type depends on actuals or
    // structural shape in ways that don't fit the static signature
    // table.
    switch (expr.op) {
      // Module loads (spec §11 %module): the binding is a namespace
      // handle, not a value. Cross-module member access `mod.x` is typed
      // separately in `inferCrossModuleRef` (it reads the loaded
      // module's binding type), not here.
      case 'load_module':     return write(T.moduleType(), expr);
      case 'standard_module': return write(T.moduleType(), expr);
      case 'elementof': return write(inferElementof(expr, scopes), expr);
      case 'lawof':     return write(inferLawof(expr, scopes), expr);
      case 'record':    return write(inferRecord(expr, scopes), expr);
      case 'table':     return write(inferTable(expr, scopes), expr);
      case 'filter': case 'reduce': case 'scan':
        return write(inferCollectionCallback(expr, scopes), expr);
      case 'cat':       return write(inferCat(expr, scopes), expr);
      case 'joint':     return write(inferJoint(expr, scopes), expr);
      case 'tuple':     return write(inferTuple(expr, scopes), expr);
      // tuple_get(<tuple-expr>, <slot lit>) — internal IR op emitted by
      // pir.lowerToModule for multi-LHS bindings (`a, b = rand(...)`).
      // Result type is the tuple's i-th element. Special-cased because
      // the result depends on the literal slot value, which the generic
      // signature table can't express.
      case 'tuple_get': return write(inferTupleGet(expr, scopes), expr);
      // get_field(<record-expr>, <name lit>) — record field access
      // lowered from surface `obj.field`. Same kind of special case as
      // tuple_get: the result type depends on the literal field-name
      // argument.
      case 'get_field': return write(inferGetField(expr, scopes), expr);
      // Lebesgue / Counting parametrise on a support set (spec §06).
      // The measure's domain mirrors the support's value-type, so
      // Lebesgue(support = cartpow(reals, n)) is measure(array<real,n>).
      case 'Lebesgue':  return write(inferReferenceMeasure(expr, scopes, T.REAL), expr);
      case 'Counting':  return write(inferReferenceMeasure(expr, scopes, T.INTEGER), expr);
      case 'vector':    return write(inferVector(expr, scopes), expr);
      // rnginit's seed is either a byte vector or a single integer (spec
      // §07), a two-form domain the signature table cannot state.
      case 'rnginit':   return write(inferRngInit(expr, scopes), expr);
      case 'truncate':  return write(inferTruncate(expr, scopes), expr);
      case 'iid':       return write(inferIid(expr, scopes), expr);
      case 'markovchain': return write(inferMarkovchain(expr, scopes), expr);
      case 'kscan':     return write(inferKscan(expr, scopes), expr);
      case 'ksuperpose': return write(inferKsuperpose(expr, scopes), expr);
      // Normalization functions (spec §07): vector → vector, LENGTH-
      // PRESERVING. The static signature returns `array(1, %dynamic,
      // real)`; refine the result to the input's concrete length so a
      // downstream `aggregate`/`broadcast` sees a known dim (and the
      // %meta type slot matches the value-set's concrete dim).
      //
      // l1unit / l2unit also carry §07's domain `real/complex vectors`,
      // and divide by a REAL norm, so a complex input keeps its element
      // type through the quotient. softmax / logsoftmax are `real
      // vectors` in §07, so a complex element is not refined here and
      // falls through to the signature's arg check, which rejects it.
      case 'softmax':
      case 'logsoftmax':
      case 'l1unit':
      case 'l2unit': {
        const a = expr.args || [];
        if (a.length === 1) {
          const at = inferExpr(a[0], scopes);
          const vec1 = at && at.kind === 'array' && at.rank === 1
            && Array.isArray(at.shape) && at.shape.length === 1
            && at.elem && at.elem.kind === 'scalar';
          const prim = vec1 ? at.elem.prim : null;
          // A complex input refines even at a dynamic length: the
          // signature's REAL result element would be wrong, not merely
          // imprecise.
          if (prim === 'complex' && (expr.op === 'l1unit' || expr.op === 'l2unit')) {
            return write(T.array(1, [at.shape[0]], T.COMPLEX), expr);
          }
          if (prim === 'real' && at.shape[0] !== '%dynamic') {
            return write(T.array(1, [at.shape[0]], T.REAL), expr);
          }
        }
        break;   // unknown / non-concrete length → generic signature
      }
      // Table reductions: when one of these is applied to a table, the result
      // is a record whose fields are the column names and values are the
      // per-column reductions. Checked up front so the static SIGNATURE_
      // FACTORIES entry (which returns any() / REAL) doesn't shadow it.
      //
      // §07's "Table reductions" paragraph names the ten ops below:
      // "When `sum`, `mean`, `var`, `std`, `prod`, `maximum`, `minimum`,
      // `median`, `lany`, or `lall` is applied to a table, the reduction
      // operates column-wise and returns a record whose fields are the
      // column names". `quantile` is deliberately absent — it is
      // two-argument, and §07 lists its domain as `real arrays`.
      case 'sum':
      case 'mean':
      case 'var':
      case 'std':
      case 'prod':
      case 'maximum':
      case 'minimum':
      case 'median':
      case 'lany':
      case 'lall': {
        const reduced = _knownReduction(expr, scopes);
        if (reduced != null) return write(reduced, expr);
        break;
      }
      // §07 `reverse`: "reverses the order of elements in a vector or rows in
      // a table", Domains `vectors, tables`. Reversing rows preserves the
      // table's own type, so a table argument returns that type unchanged.
      // Checked up front because the signature factory declares a rank-1
      // array argument, which rejected a table outright.
      case 'reverse': {
        const args = expr.args || [];
        if (args.length === 1) {
          const t: any = inferExpr(args[0], scopes);
          if (t && t.kind === 'table') return write(t, expr);
        }
        break;
      }
      // §07 joinblocks multiplies corresponding dimensions. Retain the
      // rank even for symbolic extents, e.g. a matrix times joined vectors.
      case 'joinblocks': {
        if (expr.args?.length !== 1) break;
        const mark = diagnostics.length;
        const outer = inferExpr(expr.args[0], scopes);
        const inner = outer?.elem;
        if (outer?.kind !== 'array' || inner?.kind !== 'array' || outer.rank !== inner.rank) {
          diagnostics.length = mark;
          break;
        }
        const shape = outer.shape.map((n: any, i: number) =>
          typeof n === 'number' && typeof inner.shape[i] === 'number' ? n * inner.shape[i] : '%dynamic');
        return write(T.array(outer.rank, shape, inner.elem), expr);
      }
      // §07 `addaxes(A, n_leading, n_trailing)`: A's shape with n_leading
      // size-one axes before it and n_trailing after it. Typed here so a
      // rank check downstream (a record-valued broadcast needs one axis,
      // §04) sees the real rank instead of a deferred type.
      case 'addaxes': {
        const args = expr.args || [];
        if (args.length === 3) {
          const t: any = inferExpr(args[0], scopes);
          // §07 counts are integers, and §03 makes `1.0` a real: only an
          // integer-typed count takes this path; anything else reaches the
          // signature check below.
          const intTyped = (a: any) => {
            const ty: any = inferExpr(a, scopes);
            return ty && ty.kind === 'scalar' && ty.prim === 'integer';
          };
          // §07 counts are non-negative. resolveIntegerShape folds only those,
          // so read a negative count from the resolver directly.
          for (const [i, name] of [[1, 'n_leading'], [2, 'n_trailing']] as const) {
            if (!intTyped(args[i])) continue;
            const v = literalIntFromIR(args[i]) ?? (resolveFixed && resolveFixed(args[i]));
            if (typeof v === 'number' && v < 0) {
              diagnostics.push({ severity: 'error', loc: args[i].loc || expr.loc,
                message: `addaxes: ${name} must be a non-negative integer, got ${v} (spec §07)` });
              return write(T.failed(`addaxes: negative ${name}`), expr);
            }
          }
          const lead = intTyped(args[1]) ? resolveIntegerShape(args[1]) : null;
          const trail = intTyped(args[2]) ? resolveIntegerShape(args[2]) : null;
          if (t && t.kind === 'array' && Array.isArray(t.shape)
              && !(t.elem && t.elem.kind === 'array')
              && lead != null && trail != null && lead >= 0 && trail >= 0) {
            const shape = [...new Array(lead).fill(1), ...t.shape, ...new Array(trail).fill(1)];
            return write(T.array(shape.length, shape, t.elem), expr);
          }
        }
        break;
      }
      // §07 gives `quantile` the domains `real arrays, interval(0, 1)`. Both
      // violations are statically visible and both raise here for the same
      // reason `sizeof` does below: the runtime's throw is swallowed by
      // fixed-eval's try/catch, leaving the binding silently valueless.
      //
      //   - a table argument: §07's "Table reductions" paragraph names the ten
      //     column-wise reductions and quantile is not one of them;
      //   - a LITERAL p outside the closed interval (§03: "`interval(lo, hi)`
      //     denotes the closed interval"). A computed p can't be checked here,
      //     and the runtime refuses it.
      case 'quantile': {
        const args = expr.args || [];
        if (args.length === 2) {
          const t: any = inferExpr(args[0], scopes);
          if (t && t.kind === 'table') {
            const message = 'quantile: argument must be a real array (spec §07 '
              + 'domain: real arrays); got a table — §07 does not list quantile '
              + 'among the table reductions';
            diagnostics.push({
              severity: 'error', message,
              loc: (args[0] && args[0].loc) || expr.loc,
            });
            return write(T.failed(message), expr);
          }
          const pIR = args[1];
          if (pIR && pIR.kind === 'lit' && typeof pIR.value === 'number'
              && !(pIR.value >= 0 && pIR.value <= 1)) {
            const message = 'quantile: p must lie in interval(0, 1) (spec §07); got '
              + pIR.value;
            diagnostics.push({
              severity: 'error', message, loc: pIR.loc || expr.loc,
            });
            return write(T.failed(message), expr);
          }
        }
        break;
      }
      // §07 gives `sizeof` the domain `vectors, arrays`; a table has no
      // per-axis dimension vector. The signature factory takes `any()` so it
      // cannot reject one, and the runtime's throw is swallowed by fixed-eval's
      // try/catch, which left `sizeof(t)` silently valueless. Raise it here.
      case 'sizeof': {
        const args = expr.args || [];
        if (args.length === 1) {
          const t: any = inferExpr(args[0], scopes);
          if (t && t.kind === 'table') {
            diagnostics.push({
              severity: 'error',
              message: 'sizeof: argument must be a vector or array (spec §07 domain: '
                + 'vectors, arrays); got a table — use lengthof for its row count',
              loc: (args[0] && args[0].loc) || expr.loc,
            });
            return write(T.failed('sizeof of a table'), expr);
          }
        }
        break;
      }
      // lengthof(t) for a table returns the row count (an integer).
      // The signature factory already returns INTEGER unconditionally
      // (it works for vectors and tables uniformly); no extra case here.
      // Const-eval-driven shape inference (engine-concepts §17.1).
      // Shape-determining producers whose result rank/shape depends
      // on their dim arg(s). All of them consult the resolver via
      // resolveIntegerShape / resolveIntegerVectorShape; if the dim
      // resolves to a concrete integer (or shape vector), the result
      // type carries that; otherwise %dynamic falls through.
      case 'zeros':
      case 'ones':      return write(inferZerosOnes(expr, scopes), expr);
      case 'fill':      return write(inferFill(expr, scopes), expr);
      case 'splitblocks': {
        const type = inferSplitblocks(expr, scopes);
        if (type) return write(type, expr);
        break;
      }
      case 'eye':       return write(inferEye(expr, scopes), expr);
      case 'onehot':    return write(inferOnehot(expr, scopes), expr);
      // rowstack/colstack of an inline vector-of-vectors literal can
      // pin a concrete [m, n] shape — the literal carries the outer
      // and inner lengths exactly. Without this, the resolver has
      // to materialise the matrix to know its dims, defeating the
      // demand-driven design when chains go through lengthof / sizeof
      // of a rowstack output. Fall back to %dynamic for non-literal
      // shape-of-shape inputs.
      case 'rowstack':
      case 'colstack': return write(inferRowstack(expr, scopes), expr);
      // get / get0 — unified element / subset / axis-slice / singleton
      // access (spec §07). Shape inference here covers the array case
      // (rank, shape, elem) precisely; the record case redirects to
      // get_field's machinery. Static singleton-axis check (`only` /
      // `!`): when the indexed dim's length is statically known and
      // ≠ 1, emit a static error.
      case 'get':
      case 'get0':      return write(inferGet(expr, scopes), expr);
      case 'scatter':
      case 'scatter0':  return write(inferScatter(expr, scopes), expr);
      // Multi-axis aggregation (spec §04 §sec:aggregate). Result
      // shape = [length(.axis) for axis in output_axes], element
      // type follows the expr. Axis lengths come from the first
      // get/get0 indexing position of each axis name in expr
      // (statically-resolvable when the indexed array's shape is
      // known).
      case 'aggregate': return write(inferAggregate(expr, scopes), expr);
      // Metric-aware Einstein summation (spec §04 §sec:metricsum).
      // Pre-lift type-shape: identical to aggregate (axis lengths come
      // from the body's indexings; result shape = lengths-per-output-axis,
      // element type = body element type, scalar for empty axis list).
      // Variance markers on output axes are TYPE-IRRELEVANT here — the
      // post-lift result tensor is stored in all-upper canonical layout,
      // so its rank-N shape matches a plain `aggregate(sum, ...)` over
      // the same axis lengths. The metricsum → aggregate lift pass
      // strips variance markers; typeinfer just needs to surface the
      // right shape for downstream consumers BEFORE lift runs.
      case 'metricsum':  return write(inferMetricsum(expr, scopes), expr);
      // Density-evaluation ops (spec §06 / §07): the inferred type
      // comes from the static signature, BUT we additionally run the
      // type-mode consume/rest walker over (measure-IR, variate-type)
      // to surface shape-mismatched joints / iid lengths / record
      // fields as parse-time diagnostics rather than runtime
      // exceptions. Engine-concepts §17.3.
      case 'logdensityof':
      case 'densityof':
      case 'bayesupdate':
      case 'joint_likelihood':
      case 'likelihoodof': {
        const t = inferLikelihoodOps(expr, scopes);
        _checkDensityShapes(expr, scopes);
        return write(t, expr);
      }
      // kernelof and fn are lowered to functionof by lower.js (per
      // spec §sec:kernelof line 421-422 and §sec:fn line 618-628),
      // so we only see functionof here.
      case 'functionof': return write(inferReification(expr, scopes), expr);
      // fchain(f1, f2, ...) — deterministic function composition
      // (spec §04 Function composition and annotation, engine-concepts
      // §19). Result type is the composed function type computed by
      // the shared `inferChainComposition` helper (consume/rest at the
      // chain's input-set level — engine-concepts §17.3 extended).
      case 'fchain':    return write(inferFchain(expr, scopes), expr);
      // jointchain / kchain — dependent composition (spec §06 line
      // 192-266). Closed-first ⇒ measureType; kernel-first ⇒
      // kernelType with residual inputs (collapses to measure when
      // residual is empty). Routes through inferChainComposition's
      // kernel modes (engine-concepts §19).
      case 'jointchain': return write(inferJointchain(expr, scopes, 'jointchain-retain'), expr);
      case 'kchain':     return write(inferJointchain(expr, scopes, 'kchain-marginal'), expr);
      // transpose / adjoint: spec §07 — apply to vectors and matrices.
      // For vectors, return type is transposed_vector (the new spec
      // type from flatppl-design 244b0e5); for transposed_vector,
      // return type is vector (involution); for matrices, swap dims.
      case 'transpose': return write(inferTransposeAdjoint(expr, scopes), expr);
      case 'adjoint':   return write(inferTransposeAdjoint(expr, scopes), expr);
      // weighted / logweighted: per spec §06 the weight is a constant
      // OR a function of the variate (returning real). The static
      // type signature pins the scalar form; the function form is
      // accepted here as a separate code path that still rejects
      // measure / record / etc. weights (matching the existing
      // "weighted(measure, measure)" reject path).
      case 'weighted':
      case 'logweighted': return write(inferWeighted(expr, scopes), expr);
      case 'tilt':        return write(inferTilt(expr, scopes), expr);
      case 'pushfwd':     return write(inferPushfwd(expr, scopes), expr);
      // relabel(X, names) — output-side axis renaming (spec §04). Kind-
      // transparent: a relabel'd measure stays a measure (so iid /
      // truncate / normalize / likelihoodof accept it), a relabel'd
      // function/kernel stays callable, a relabel'd value becomes a
      // record. Without this rule relabel infers `deferred` and iid's
      // measure guard rejects `iid(relabel(M), n)`.
      case 'relabel':     return write(inferRelabel(expr, scopes), expr);
      // A non-scalar locscale survives the analyzer pre-pass as an
      // `{op:'locscale'}` node (it routes through lift's affine-registry
      // lowering, not the scalar expansion). Its type follows the base
      // measure — an affine pushforward changes neither domain nor shape.
      case 'locscale':    return write(inferLocscale(expr, scopes), expr);
      case 'checked':     return write(inferChecked(expr, scopes), expr);
      // real(x) — §07 "Scalar restrictions and constructors" gives it as
      // "returns `x` for real `x`, Re(x) for complex `x`", which an ARRAY
      // satisfies cell-wise. The scalar case stays on the signature
      // (`complex → real`, integer admitted through §03's embedding); only
      // the array form needs the shape-preserving lift.
      // divide(a, b) — §07 "Operator-equivalent functions" gives it the
      // domains "scalars, array-scalar, transposed-vector–scalar (real or
      // complex)". The `[REAL, REAL]` signature admitted only the first, so
      // `v / 2` was a static error against the spec.
      case 'divide':      return write(inferDivide(expr, scopes), expr);
    }
    // Static refusal: the four FlatPDL transports (touniform / fromuniform
    // / tonormal / fromnormal) are undefined on a DISCRETE kernel — there
    // is no continuous CDF/quantile to map through (spec §07). Lift the
    // runtime `density-prims._rejectDiscreteTransport` refusal to inference
    // time so the diagnostic points at the source. Type is unchanged
    // (the generic `any`-result signature still applies below).
    if (TRANSPORT_OPS.has(expr.op)) checkTransportKernelContinuous(expr);
    if (KERNEL_SLOT[expr.op] !== undefined) {
      const failed = checkKernelInputMatrices(expr, scopes);
      if (failed) return write(failed, expr);
    }
    // Numeric arithmetic with shape polymorphism: both scalars,
    // both arrays of matching shape, or scalar/array broadcast.
    if (BINARY_ARITH_OPS.has(expr.op)) return write(inferArith2(expr, scopes), expr);
    if (UNARY_ARITH_OPS.has(expr.op))  return write(inferArith1(expr, scopes), expr);
    if (COMPARISON_OPS.has(expr.op))   return write(inferComparison(expr, scopes), expr);
    // broadcast(fn, A1, A2, ...) propagates the unifying shape of the
    // data args. Crucial for the viewer's matrix-heatmap dispatch:
    // a dotted op (`.^ 2`, `.*`, …) lowers to `broadcast(...)`, and
    // without this fall-through the result inferred as `deferred()`
    // (so a 3×3 result rendered as a scalar — see TODO §07 broadcast).
    if (expr.op === 'broadcast') return write(inferBroadcast(expr, scopes), expr);

    return write(inferGenericCall(expr, scopes), expr);
  }

  // Helper to attach inferred type to the call's meta slot AND
  // return the type. setMeta is from pir.js but we don't import to
  // keep this module standalone — direct write is fine.
  function write(t: any, expr: any) {
    if (!expr.meta) expr.meta = {};
    expr.meta.type = t;
    return t;
  }

  // -------------------------------------------------------------------
  // Generic call inference: signature lookup + arg unify
  // -------------------------------------------------------------------

  // §04 auto-splatting for a BUILTIN. §04: "`f(record(a = x, b = y, ...))` and
  // `f(table(a = x, b = y, ...))` are equivalent to `f(a = x, b = y, ...)`",
  // over "Arguments are bound to inputs by name, the order of the arguments is
  // not relevant" — so the fields bind to the row's Arguments column BY NAME,
  // and "A call with field or column names that do not match the callable's
  // argument names is a static error."
  //
  // On a match this REWRITES `expr.args` into the row's declared order. An
  // inline record supplies its field expressions directly; other aggregates
  // use the `get_field` IR that surface `r.name` lowers to (§03). Every
  // downstream consumer — the other inference paths,
  // the evaluator, the dissolver — therefore sees an ordinary positional call
  // and needs no splat logic of its own.
  // Returns a failed type when §04 makes the call a static error, else null.
  function _applyBuiltinSplat(expr: any, scopes: any): any {
    const args = expr.args || [];
    const kwargs = expr.kwargs || {};
    if (args.length !== 1 && !(args.length === 0 && Object.keys(kwargs).length)) return null;
    if (expr.meta && expr.meta.splatApplied) return null;   // idempotent
    const op = expr.op;
    if (typeof op !== 'string') return null;
    const sig = T.signatureOf(op);
    const iface = T.builtinInterface(op, sig);
    if (!iface) return null;
    if (!args.length) {
      // Constructors already have a named representation consumed by measure
      // recognition. Only positional-signature builtins need normalization.
      if (sig.args === null) return null;
      const d = paramNames.namedDecision(iface, Object.keys(kwargs));
      if (d.order) {
        expr.args = d.order.map((name: string) => kwargs[name]);
        // Bare FlatPIR keeps the call as written (§11 "Normalization").
        expr.surfaceKwargs = kwargs;
        delete expr.kwargs;
        return null;
      }
      diagnostics.push({ severity: 'error', loc: expr.loc, message: op + ': named arguments do not match its input interface' });
      return T.failed(op + ' named input interface');
    }
    if (Object.keys(kwargs).length || T.acceptsPositional(iface, 1)) return null;
    const declared = iface.inputs.map((p: any) => p.name);
    // Only a record or table splats; anything else is an ordinary argument.
    const at: any = inferExpr(args[0], scopes);
    // A tuple splats into positional arguments for ordered inputs, and a count
    // outside the row's required..all inputs is a static error (spec §04).
    if (at && at.kind === 'tuple') return _applyTupleSplat(expr, op, iface, at);
    const fields: any = (at && at.kind === 'record') ? at.fields
                 : (at && at.kind === 'table') ? at.columns
                 : null;
    if (!fields) return null;
    const present = Object.keys(fields);
    const decision = paramNames.splatDecision(op, present, sig);
    if (!decision) return null;
    const unbindable = decision.unbindable || [];
    const missing = decision.missing || [];
    if (unbindable.length > 0 || missing.length > 0) {
      const what = (at.kind === 'table') ? 'column' : 'field';
      let msg = op + ': a sole positional ' + at.kind + ' splats into one argument per '
        + what + ' (spec §04), so its ' + what + ' names must match this row\'s argument '
        + 'names (' + declared.join(', ') + ')';
      if (unbindable.length > 0) {
        msg += '; no argument is named ' + unbindable.map((k: string) => '"' + k + '"').join(', ');
      }
      if (missing.length > 0) {
        msg += '; nothing binds ' + missing.map((k: string) => '"' + k + '"').join(', ');
      }
      diagnostics.push({
        severity: 'error', message: msg, loc: (args[0] && args[0].loc) || expr.loc,
      });
      return T.failed(op + ' splat name mismatch');
    }
    const agg = args[0];
    // Bare FlatPIR keeps the call as written (§11 "Normalization").
    expr.surfaceArgs = args;
    // Keep literal fields as their original expressions: a support set's
    // structural shape must remain visible to the reference-measure rules.
    expr.args = decision.order.map((k: string) => (agg.op === 'record'
      ? agg.fields?.find((f: any) => f.name === k)?.value : null) || ({
      kind: 'call', op: 'get_field',
      args: [agg, { kind: 'lit', value: k, loc: agg.loc }],
      loc: agg.loc,
    }));
    if (!expr.meta) expr.meta = {};
    expr.meta.splatApplied = declared.slice();
    return null;
  }

  // The element expressions a splatted tuple supplies as positional arguments:
  // a written `(a, b, …)` gives its own elements, any other tuple value gives the
  // `tuple_get` projection of each slot (§11: "each a projection of the original").
  function _tupleSplatArgs(tupleExpr: any, count: number): any[] {
    if (tupleExpr.kind === 'call' && tupleExpr.op === 'tuple'
        && tupleExpr.args.length === count) return tupleExpr.args.slice();
    return Array.from({ length: count }, (_, i) => ({
      kind: 'call', op: 'tuple_get',
      args: [tupleExpr, { kind: 'lit', value: i, loc: tupleExpr.loc }],
      loc: tupleExpr.loc,
    }));
  }

  // §04 "Calling conventions": a sole tuple argument of a BUILTIN that does not
  // accept a lone positional argument splats into positional arguments. Rewrites
  // `expr.args` to the elements, like the record splat above. Returns a failed type
  // when the tuple has fewer elements than the required inputs or more than all of
  // them, else null.
  function _applyTupleSplat(expr: any, op: string, iface: any, at: any): any {
    const count = at.elems.length;
    const declared = iface.inputs.map((p: any) => p.name);
    if (!T.acceptsPositional(iface, count)) {
      diagnostics.push({
        severity: 'error', loc: expr.args[0].loc,
        message: op + ': a sole positional tuple of ' + count + ' elements splats into '
          + 'positional arguments (spec §04), but this row requires ' + declared.length
          + ' inputs (' + declared.join(', ') + ')',
      });
      return T.failed(op + ' tuple splat arity');
    }
    // Bare FlatPIR keeps the call as written (§11 "Normalization").
    expr.surfaceArgs = expr.args;
    expr.args = _tupleSplatArgs(expr.args[0], count);
    if (!expr.meta) expr.meta = {};
    expr.meta.splatApplied = declared.slice(0, count);
    return null;
  }

  // §08 declares these parameters as n × n matrices, and §03 "Arrays" does not
  // read a vector of vectors as a matrix.
  function matrixParamError(op: string, param: string, node: any): any {
    // An inline constructor can be inferred more than once; report it once.
    if (!matrixParamReported.has(node)) {
      matrixParamReported.add(node);
      diagnostics.push({
        severity: 'error',
        message: '`' + op + "`'s `" + param + '` must be a matrix (spec §08), but this argument '
          + 'is a vector of vectors, which spec §03 "Arrays" does not read as a matrix; build '
          + 'the matrix with `rowstack(...)` (inner vectors as rows) or `colstack(...)` (inner '
          + 'vectors as columns)',
        loc: node.loc,
      });
    }
    return T.failed(op + ' ' + param + ' is a vector of vectors');
  }
  const matrixParamReported = new WeakSet();
  const surplusReported = new WeakSet();

  // Widen every numeric field of a result such as qr's (Q, R) record.
  function complexNumericResult(type: any): any {
    if (type.kind === 'array') return T.array(type.rank, type.shape, T.COMPLEX);
    if (type.kind === 'scalar') return T.COMPLEX;
    if (type.kind === 'record') {
      return T.record(Object.fromEntries(Object.entries(type.fields)
        .map(([name, field]) => [name, complexNumericResult(field)])));
    }
    return type;
  }

  // A measure sum embeds every numeric leaf in a common variate space.
  // Leave shapes and field compatibility to the signature checks below.
  function commonVariate(a: any, b: any): any {
    if (isGuess(a)) return b;
    if (a.kind !== b.kind) return a;
    switch (a.kind) {
      case 'scalar': return T.unifyArith(a, b, new Map())?.result ?? a;
      case 'array': case 'tvector': return { ...a, elem: commonVariate(a.elem, b.elem) };
      case 'record': case 'table': {
        const key = a.kind === 'record' ? 'fields' : 'columns';
        const cells = { ...a[key] };
        for (const k of Object.keys(cells)) {
          if (Object.prototype.hasOwnProperty.call(b[key], k)) cells[k] = commonVariate(cells[k], b[key][k]);
        }
        return { ...a, [key]: cells };
      }
      case 'tuple': return T.tuple(a.elems.map((v: any, i: number) =>
        i < b.elems.length ? commonVariate(v, b.elems[i]) : v));
      default: return a;
    }
  }

  function inferGenericCall(expr: any, scopes: any): any {
    const op = expr.op;
    const sig = T.signatureOf(op);
    if (!sig) return T.deferred();

    let s = new Map();
    const args   = expr.args   || [];
    let kwargs = expr.kwargs || {};
    if (sig.args === null && args.length === 1 && Object.keys(sig.kwargs).length === 1
        && ['record', 'table'].includes(inferExpr(args[0], scopes).kind)) {
      const names = Object.keys(sig.kwargs);
      if (args.length) kwargs = { ...kwargs,
        ...Object.fromEntries(args.map((arg: any, i: number) => [names[i], arg])) };
    }

    // Numeric branches have a common type, independent of branch order.
    // Infer them once, then seed T before the directional signature checks.
    const extrema = (op === 'min' || op === 'max') && args.length === 2;
    const scanExtrema = (op === 'cummin' || op === 'cummax') && args.length === 1;
    const argTypes = (op === 'ifelse' && args.length === 3) || extrema || scanExtrema || op === 'superpose'
      ? args.map((arg: any) => inferExpr(arg, scopes)) : null;
    if (op === 'ifelse' && argTypes && argTypes[1].kind === 'scalar' && argTypes[2].kind === 'scalar') {
      const joined = T.unifyArith(argTypes[1], argTypes[2], s);
      if (joined) s = T.unify(sig.result, joined.result, s);
    }

    if (op === 'superpose' && argTypes?.length && argTypes.every(T.isMeasure)) {
      const domain = argTypes.map((t: any) => t.domain).reduce(commonVariate);
      s = T.unify(sig.result, T.measure(domain), s);
    }

    // A keyword that names no parameter binds nothing; the sampler refused it
    // only at evaluation.
    if (sig.args === null) {
      for (const k in kwargs) {
        if (k in sig.kwargs) continue;
        const loc = kwargs[k]?.loc || expr.loc;
        const message = '`' + op + '` has no parameter `' + k + '` (spec §08 parameters: '
          + Object.keys(sig.kwargs).map((n) => '`' + n + '`').join(', ') + ')';
        // An inline constructor can be inferred more than once; report it once.
        const key = message + '@' + JSON.stringify(loc?.start);
        if (!kwargReported.has(key)) {
          kwargReported.add(key);
          diagnostics.push({ severity: 'error', loc, message });
        }
        return T.failed(op + ' unknown kwarg');
      }
    }
    const positionOf: Record<string, number> = {};
    let tvectorIn: any = null;
    let complexResult = false;
    // Positional arguments bind a distribution's §08 parameters in declared
    // order (spec §04 "Calling conventions"), so check them as those kwargs.
    // A lone record or table auto-splats instead, or for a one-parameter
    // distribution was bound whole above.
    if (sig.args === null && args.length > 0
        && !(args.length === 1 && ['record', 'table'].includes(inferExpr(args[0], scopes).kind))) {
      const names = Object.keys(sig.kwargs);
      if (args.length > names.length) {
        // An inline constructor can be inferred more than once; report it once.
        if (surplusReported.has(expr)) return T.failed(op + ' arity');
        surplusReported.add(expr);
        return arityError(op, 'at most ' + names.length, args.length, expr.loc);
      }
      kwargs = { ...kwargs };
      for (let i = 0; i < args.length; i++) {
        if (!(names[i] in kwargs)) { kwargs[names[i]] = args[i]; positionOf[names[i]] = i; }
      }
    }

    if (sig.args !== null) {
      const rawN = sig.args.length;
      const got  = args.length;
      const variadic = sig.variadic === 'positional';
      const fixedN = variadic ? rawN - 1 : rawN;
      // Pure-kwargs form is permitted (spec §05 calling conventions):
      // every ordinary built-in accepts either positional OR keyword
      // arg lists. If the caller used 0 positional args AND the
      // signature lists kwargs whose names match the positional
      // slots, skip the positional arity + type checks and rely on
      // the kwarg loop below to validate. Mixed positional+kwarg
      // calls go through both branches.
      const kwargsCoverPositional =
        got === 0 && sig.kwargs && Object.keys(sig.kwargs).length > 0;
      if (!kwargsCoverPositional) {
        if (variadic) {
          if (got < fixedN) return arityError(op, '≥' + fixedN, got, expr.loc);
        } else if (got !== rawN) {
          return arityError(op, rawN, got, expr.loc);
        }
        for (let i = 0; i < Math.min(fixedN, got); i++) {
          const at: any = argTypes ? argTypes[i] : inferExpr(args[i], scopes);
          // The §07 table members that never lifted (tan, tanh, min, max, the
          // gamma and link functions, …) refuse here. Route them through the
          // shared refusal so the whole table reads alike rather than falling
          // to the generic "expects real, got array of real".
          if (SCALAR_ONLY_OPS.has(op) && _isNonScalarOperand(at)) {
            return scalarOnlyError(op, i, at, args[i].loc);
          }
          // §03: "vector" covers a transposed vector unless noted otherwise,
          // and these §07 rows note nothing. A scan keeps the transposition.
          const asVector = VECTOR_DOMAIN_OPS.has(op) && at && at.kind === 'tvector';
          if (asVector) tvectorIn = at.length;
          if (sig.complexResult && at.elem?.prim === 'complex') complexResult = true;
          const next = T.unify(sig.args[i], asVector ? T.array(1, [at.length], at.elem) : at, s);
          if (next == null) {
            // Apply the substitution accumulated from earlier args so
            // the diagnostic's "expected" type is concrete, not the
            // bare type variable. E.g. `logdensityof(iid(Normal,3), data_5)`
            // reports "arg 2 expects array of real (length 3), got
            // array of real (length 5)" instead of the noisy
            // "arg 2 expects any, got …" (engine-concepts §17.1).
            return argError(op, i, T.substitute(sig.args[i], s), at, args[i].loc);
          }
          s = next;
        }
        if (variadic) {
          const tail = sig.args[rawN - 1];
          for (let i = fixedN; i < got; i++) {
            const at: any = argTypes ? argTypes[i] : inferExpr(args[i], scopes);
            const next = T.unify(tail, at, s);
            if (next == null) return argError(op, i, T.substitute(tail, s), at, args[i].loc);
            s = next;
          }
        }
      }
    }

    for (const k in sig.kwargs) {
      if (!(k in kwargs)) continue;   // optional/defaulted kwargs allowed missing
      const at: any = inferExpr(kwargs[k], scopes);
      if (MATRIX_PARAMS[op]?.includes(k) && isVectorOfVectors(at)) {
        return matrixParamError(op, k, kwargs[k]);
      }
      const next = T.unify(sig.kwargs[k], at, s);
      if (next == null) {
        return kwargError(op, k, T.substitute(sig.kwargs[k], s), at, kwargs[k].loc, positionOf[k]);
      }
      s = next;
    }
    let result = T.substitute(sig.result, s);
    if (op === 'array') {
      const data = args[0] ?? kwargs.data;
      const size = args[1] ?? kwargs.size;
      const dims = size && resolveIntegerVectorShape(size);
      const input = data && inferExpr(data, scopes);
      let cell = input?.elem;
      while (cell?.kind === 'array') cell = cell.elem;
      if (!isGuess(cell) && cell.kind !== 'failed'
          && !(cell.kind === 'scalar' && ['real','integer','boolean','complex'].includes(cell.prim))) {
        const message = 'array: elements must be real, integer, boolean, complex or arrays of these, got ' + T.show(cell);
        diagnostics.push({ severity: 'error', message, loc: data.loc });
        return T.failed(message);
      }
      if (dims && input?.elem?.kind === 'array') {
        result = dims.length ? T.array(dims.length, dims, input.elem) : input.elem;
      }
    }
    if (op === 'Uniform') {
      // §08: Uniform and Lebesgue share the support's ambient value space.
      result = T.measure(setValueType(kwargs.support, scopes) || T.REAL);
    }
    // §07 min/max select an input: two integers stay integers. An unresolved
    // input cannot prove a real result (and hence an invalid array index).
    // Signature validation above still rejects concrete non-real operands.
    if (extrema) {
      result = argTypes!.some(isGuess) ? T.deferred()
        : T.unifyArith(argTypes![0], argTypes![1], new Map()).result;
    }
    // §07 scans only emit nonempty prefixes. An empty vector stays empty.
    if (scanExtrema) {
      const t = argTypes![0];
      if (isGuess(t) || isGuess(t.elem)) return T.deferred();
      if (t.kind === 'array' || t.kind === 'tvector') return t;
    }
    if (complexResult) result = complexNumericResult(result);
    if (require('./regression.ts').NAMES.has(op) && result.kind === 'measure') {
      const x = kwargs.x || args[0];
      const xt = x && inferExpr(x, scopes);
      if (xt?.kind === 'array' && xt.rank === 2) result.domain.shape = [xt.shape[0]];
      result.mass = T.MASS_NORMALIZED;
    }
    if (tvectorIn != null && result && result.kind === 'array' && result.rank === 1) {
      result = T.tvector(result.shape[0] === '%dynamic' ? tvectorIn : result.shape[0], result.elem);
    }
    if (op === 'BinnedPoissonProcess') {
      const bins = kwargs.bins || (args.length >= 2 ? args[0] : null);
      const binsT = bins && inferExpr(bins, scopes);
      if (binsT?.kind === 'record' && Object.keys(binsT.fields).length > 0) {
        const shape = Object.values(binsT.fields).map((t: any) =>
          t.kind === 'array' && t.rank === 1 && typeof t.shape[0] === 'number'
            ? Math.max(0, t.shape[0] - 1) : '%dynamic');
        result.domain = T.array(shape.length, shape, T.INTEGER);
      }
    }
    // Stamp the exact vector length onto the measure-domain of the three
    // multivariate VECTOR distributions whose atom length is statically known
    // (mirrors flatppl-rust ops.rs `param_dim`; the valueset path already
    // derives the same length via `_paramDim`, so this keeps the type-domain
    // in step — `Dirichlet(alpha=[1,1,1])` ⇒ `array[3]`, not `array[%dynamic]`).
    // The signature can only yield `%dynamic` (array shapes aren't captured
    // through unify). Matrix dists + PoissonProcess stay dynamic by design
    // (Rust's `dynmat` is also dynamic; a point process is genuinely ragged).
    const lenSpec = (MULTIVARIATE_VECTOR_DIST_LEN as any)[op];
    if (lenSpec && result && result.kind === 'measure'
        && result.domain && result.domain.kind === 'array' && result.domain.rank === 1) {
      const n = _paramDim(expr, lenSpec[0], lenSpec[1]);
      if (n !== '%dynamic') result.domain.shape = [n];   // freshly substituted ⇒ safe to set
    }
    return result;
  }
  // Length-defining parameter (kwarg name, positional index) for the
  // statically-sized multivariate vector distributions.
  const MULTIVARIATE_VECTOR_DIST_LEN: Record<string, [string, number]> = {
    MvNormal:    ['mu', 0],
    Dirichlet:   ['alpha', 0],
    Multinomial: ['p', 1],
  };

  // Likelihood-object ops (spec §06). `likelihoodof(K, obs)` produces a
  // first-class LIKELIHOOD object (not a measure, not callable) whose
  // parameter interface is the kernel's inputs — so its inferredType is
  // a concrete `likelihood`, not `deferred`. `densityof`/`logdensityof`
  // accept either a measure (→ existing signature path) OR a likelihood
  // (→ a real density/log-density value). `bayesupdate(L, prior)` is the
  // unnormalized posterior measure over the prior's domain.
  // The type a density point must have (§08 "Domain", §03 booleans ⊂
  // integers ⊂ reals): a boolean-support distribution (Bernoulli) has domain
  // `integers`, so its point may be any integer and the support decides the
  // density. Every other row's domain is its variate's own element type.
  function densityPointType(t: any): any {
    if (!t || typeof t !== 'object') return t;
    if (t.kind === 'scalar') return t.prim === 'boolean' ? T.INTEGER : t;
    if (t.kind === 'array') return { ...t, elem: densityPointType(t.elem) };
    if (t.kind === 'record') {
      const fields: Record<string, any> = {};
      for (const k of Object.keys(t.fields || {})) fields[k] = densityPointType(t.fields[k]);
      return { ...t, fields };
    }
    if (t.kind === 'table') {
      const columns: Record<string, any> = {};
      for (const k of Object.keys(t.columns || {})) columns[k] = densityPointType(t.columns[k]);
      return { ...t, columns };
    }
    return t;
  }
  // Whether a point of type `xT` lies in the domain of variates of type `vT`.
  // A failed, deferred or any part never refuses (T.unify accepts them).
  function pointInDomain(vT: any, xT: any): boolean {
    if (!vT || !xT || vT.kind === 'failed' || xT.kind === 'failed') return true;
    return T.unify(densityPointType(vT), xT, new Map()) != null;
  }
  // likelihoodof checks shape and structure only, for now. Its element-kind
  // half stays off until the pyhf / HS3 converters stop observing a Poisson at
  // real-typed counts (TODO-flatppl-js); set this to true to enable it.
  const LIKELIHOOD_ELEMENT_KINDS = false;
  function withoutElementKinds(t: any): any {
    if (!t || typeof t !== 'object') return t;
    if (t.kind === 'scalar') return T.REAL;   // every scalar kind alike; shape still counts
    if (t.kind === 'array') return { ...t, elem: withoutElementKinds(t.elem) };
    if (t.kind === 'record') {
      const fields: Record<string, any> = {};
      for (const k of Object.keys(t.fields || {})) fields[k] = withoutElementKinds(t.fields[k]);
      return { ...t, fields };
    }
    if (t.kind === 'table') {
      const columns: Record<string, any> = {};
      for (const k of Object.keys(t.columns || {})) columns[k] = withoutElementKinds(t.columns[k]);
      return { ...t, columns };
    }
    return t;
  }

  function inferLikelihoodOps(expr: any, scopes: any): any {
    const op = expr.op;
    const args = expr.args || [];
    if (op === 'likelihoodof') {
      const kT: any = args.length > 0 ? inferExpr(args[0], scopes) : T.deferred();
      const oT: any = args.length > 1 ? inferExpr(args[1], scopes) : null;
      // §06: the observed data is one variate of the kernel's measures. The
      // check is logdensityof's arg-2 rule (unify the measure's domain with
      // the point), so a deferred or any part never refuses.
      const mT: any = kT && kT.kind === 'kernel' ? kT.result : kT;
      const shapeOnly = (t: any) => (LIKELIHOOD_ELEMENT_KINDS ? t : withoutElementKinds(t));
      if (oT && mT && T.isMeasure(mT) && !pointInDomain(shapeOnly(mT.domain), shapeOnly(oT))) {
        diagnostics.push({
          severity: 'error',
          message: '`likelihoodof`: the observed data is ' + T.show(oT)
            + ', but the measures of the kernel have variates of type ' + T.show(mT.domain)
            + '; the shape of the observed data must match the shape of the variates, and '
            + 'several IID observations need an explicit `iid` (spec §06 `likelihoodof`)',
          loc: args[1].loc,
        });
      }
      // K is a kernel; a measure (nullary kernel) has no parameter
      // interface. Carry the kernel's inputs as the likelihood's params.
      const inputs = (kT && kT.kind === 'kernel') ? kT.inputs : undefined;
      return { ...T.likelihood(inputs), orderedInputs: kT.orderedInputs !== false };
    }
    // `joint_likelihood(L1, …, Lk)` (spec §06 "Combining likelihoods") is the
    // product of independent likelihood terms, so it is itself a likelihood.
    // Its parameter interface is the union of the terms' inputs, by name, in
    // first-appearance order — the same union signatureOfLikelihood builds.
    // Without this arm the whole chain typed `deferred`, which left a
    // `bayesupdate` over it un-typed and its posterior unplottable.
    if (op === 'joint_likelihood') {
      const inputs: any[] = [];
      const bodies: KernelBody[] = [];
      const seen = new Set<string>();
      // §06 `likelihoodof` binds a likelihood's point to its inputs by name for
      // any number of inputs, whether the kernel declares them positionally or
      // not. So the union is the joint's interface whenever every term's
      // interface is known. A term of unknown interface leaves it open.
      let splats = args.length > 0;
      for (const arg of args) {
        const tT: any = inferExpr(arg, scopes);
        if (tT && tT.kind === 'likelihood' && Array.isArray(tT.inputs)
            && typeof tT.orderedInputs === 'boolean') {
          bodies.push(...(kernelBodies.get(tT.inputs) || []));
          for (const inp of tT.inputs) {
            const key = inp && (inp.paramName || inp.name);
            if (key != null && !seen.has(key)) { seen.add(key); inputs.push(inp); }
          }
        } else {
          splats = false;
        }
      }
      const out: any = T.likelihood(inputs.length > 0 ? inputs : undefined);
      if (bodies.length) kernelBodies.set(inputs, bodies);
      // When every term splats, the point splats over the union of their inputs
      // (§06 `joint_likelihood` ≡ `likelihoodof(joint(K1, …, Kk), obs)`, and a
      // `joint` of kernels takes inputs by name), and a field naming no input is
      // a static error (checkLikelihoodPoint).
      return splats ? { ...out, orderedInputs: false } : out;
    }
    if (op === 'densityof' || op === 'logdensityof') {
      const mT: any = args.length > 0 ? inferExpr(args[0], scopes) : T.deferred();
      if (mT && mT.kind === 'likelihood') {
        if (args.length > 1) {   // theta (param point)
          checkLikelihoodPoint(op, mT, inferExpr(args[1], scopes), args[1].loc);
        }
        return T.REAL;
      }
      // A measure and its point: the point must lie in the variates' §08
      // domain, the rule likelihoodof shares. Other shapes keep the generic
      // signature path and its diagnostics.
      if (T.isMeasure(mT) && args.length === 2) {
        const xT: any = inferExpr(args[1], scopes);
        if (!pointInDomain(mT.domain, xT)) {
          return argError(op, 1, densityPointType(mT.domain), xT, args[1].loc);
        }
        return T.REAL;
      }
      return inferGenericCall(expr, scopes);   // measure(T) signature path
    }
    if (op === 'bayesupdate') {
      const lT: any = args.length > 0 ? inferExpr(args[0], scopes) : T.deferred();
      const pT: any = args.length > 1 ? inferExpr(args[1], scopes) : T.deferred();
      if (lT && lT.kind === 'likelihood' && T.isMeasure(pT)) {
        // §06: the posterior weights the prior by `densityof(L, theta)` at the
        // prior's variate, so that variate is the likelihood's point.
        checkLikelihoodPoint(op, lT, pT.domain, args[1].loc);
        return pT;
      }
      return inferGenericCall(expr, scopes);
    }
    return inferGenericCall(expr, scopes);
  }

  // Spec §06 `likelihoodof`: "The parameter point `theta` is a record with one field per input
  // of `K`, bound to those inputs by name for any number of inputs, so a kernel with the single
  // input `mu` is evaluated at `record(mu = 1.0)`, not at `1.0`." The point of
  // `densityof(L, theta)` / `logdensityof(L, theta)` and the variate of the prior in
  // `bayesupdate(L, prior)` are therefore records, whatever the kernel's arity. This is a rule of
  // `likelihoodof`, not the general §04 call convention (a single-input callable still receives
  // a sole record whole there). A point that is not a record is a static error, and so is a field
  // that names no input.
  function checkLikelihoodPoint(op: string, lT: any, pointT: any, loc: any): void {
    const inputs = lT.inputs;
    // A likelihood whose interface is not fully known (a joint of terms with an unresolved
    // callable) carries no `orderedInputs`: its input list may be incomplete, so nothing is judged.
    if (!Array.isArray(inputs) || inputs.length === 0 || typeof lT.orderedInputs !== 'boolean') return;
    if (!pointT || pointT.kind === 'failed' || pointT.kind === 'deferred' || pointT.kind === 'any') return;
    const point = op === 'bayesupdate' ? "the prior's variate" : 'the point';
    const names = inputs.map((i: any) => '"' + i.name + '"').join(', ');
    if (pointT.kind !== 'record') {
      diagnostics.push({
        severity: 'error',
        message: op + ': ' + point + ' is ' + T.show(pointT) + ', but the parameter point of a likelihood is a '
          + 'record with one field per input (' + names + '), bound by name for any number of inputs '
          + '(spec §06 `likelihoodof`); even a kernel with one input is evaluated at record('
          + inputs[0].name + ' = ..). ' + (op === 'bayesupdate'
            ? 'Write the prior over a record, such as `joint(' + inputs[0].name + ' = ...)` or `lawof(record('
              + inputs[0].name + ' = ' + inputs[0].name + '))`.'
            : 'Pass `record(' + inputs[0].name + ' = ...)`.'),
        loc,
      });
      return;
    }
    const known = new Set(inputs.map((i: any) => i.name));
    const unknown = Object.keys(pointT.fields).filter((k) => !known.has(k));
    const missing = inputs.map((i: any) => i.name).filter((k: string) => !(k in pointT.fields));
    if (missing.length > 0) {
      diagnostics.push({
        severity: 'error',
        message: op + ': ' + point + ' has no field for the likelihood input'
          + (missing.length > 1 ? 's ' : ' ') + missing.map((k: string) => '"' + k + '"').join(', ')
          + ' (inputs: ' + names + '; spec §06 `likelihoodof`: the point has one field per input)',
        loc,
      });
      return;
    }
    if (unknown.length === 0) {
      // §06 binds by name even for one input. Each term receives only its
      // own fields, which can be arrays or records in their own right.
      checkKernelBodies(inputs, pointT.fields, op, loc);
      return;
    }
    diagnostics.push({
      severity: 'error',
      message: op + ': ' + point + ' has no input named '
        + unknown.map((k) => '"' + k + '"').join(', ') + ' for its field'
        + (unknown.length > 1 ? 's' : '') + ' (inputs: ' + names
        + '; spec §06 `likelihoodof`: the point binds to the kernel\'s inputs by name)',
      loc,
    });
  }

  // -------------------------------------------------------------------
  // Special-case op handlers
  // -------------------------------------------------------------------

  // transpose / adjoint dispatch on input shape per spec §07:
  //   vector(n)            → transposed_vector(n)
  //   transposed_vector(n) → vector(n)             (involution)
  //   matrix(m, n)         → matrix(n, m)          (dim swap)
  //   matrix(N, m, n)      → matrix(N, n, m)       (atom-batched per-slice;
  //                          rank-3 not currently expressible in array type
  //                          system but documented here for future extension)
  //   scalar               → error (transpose undefined on scalars)
  //   other                → deferred (unknown shape — let runtime handle)
  // weighted(weight, base) / logweighted(weight, base) per spec §06.
  // `weight` is a non-negative real OR a function (returning real)
  // of the variate; `base` is a measure. The result is a measure
  // with the base's domain. We unify the weight type against either
  // REAL or a function type (any inputs → real result), and reject
  // anything else (notably measures — that's a common user mistake
  // the old signature already caught).
  // The kernel form of a primitive takes the constructor's parameters as a
  // record, so a vector-of-vectors matrix parameter is refused there too.
  function checkKernelInputMatrices(expr: any, scopes: any): any {
    const args = expr.args || [];
    const slot = KERNEL_SLOT[expr.op];
    const kernel = args[slot];
    const input = args[slot + 1];
    const params = kernel && kernel.kind === 'lit' ? MATRIX_PARAMS[kernel.value] : undefined;
    if (!params || !input) return null;
    const inline = input.kind === 'call' && input.op === 'record' && Array.isArray(input.fields)
      ? new Map(input.fields.map((f: any) => [f.name, f.value])) : null;
    const it: any = inferExpr(input, scopes);
    if (it?.kind !== 'record') return null;
    for (const param of params) {
      if (isVectorOfVectors(it.fields[param])) {
        return matrixParamError(kernel.value, param, inline?.get(param) || input);
      }
    }
    return null;
  }

  function checkTransportKernelContinuous(expr: any): void {
    const name = bareHeadName(expr.args?.[0]);
    if (name == null) return;
    const irShared = require('./ir-shared.ts');
    if (irShared.DISCRETE_DISTRIBUTIONS && irShared.DISCRETE_DISTRIBUTIONS.has(name)) {
      diagnostics.push({
        severity: 'error',
        message: `${expr.op}: '${name}' is a discrete kernel; the four FlatPDL `
          + `transports (touniform / fromuniform / tonormal / fromnormal) are `
          + `defined only on continuous kernels (spec §07 — no continuous `
          + `CDF/quantile to map through).`,
        loc: ((expr.args || [])[0] && (expr.args || [])[0].loc) || expr.loc,
      });
    }
  }

  let resolveAssertion: any;
  /** §07 Only fixed conditions fail statically. The shape resolver can also
   * know the length of a stochastic vector without evaluating its draw. */
  function checkFixedCondition(condition: any, scopes: any[]) {
    for (const name of require('./ir-shared.ts').collectSelfRefs(condition, true, true)) {
      if (scopes.some(scope => scope.has(name)) || loweredModule.bindings.get(name)?.phase !== 'fixed') return;
    }
    if (!resolveAssertion && resolveFixed) {
      const inputs = require('./ir-shared.ts').promotedInputs(loweredModule);
      // Keep the resolver's shape shortcuts, but never read a promoted
      // value, including through an intermediate fixed expression.
      resolveAssertion = inputs.length === 0 ? resolveFixed : require('./fixed-eval.ts').makeResolver({
        loweredModule, baseEnv: Object.fromEntries(inputs.map((name: string) => [name, undefined])),
      });
    }
    const v = condition.kind === 'lit' ? condition.value : resolveAssertion?.(condition);
    if (v === false || v === 0 || v?.data?.includes(0)) {
      diagnostics.push({ severity: 'error', message: 'checked() assertion failed: condition evaluated to false',
        loc: condition.loc });
    }
  }

  // §07 Checked values. The type comes from the value. Ordinary phase
  // analysis joins both operands. Only a known false condition fails here.
  function inferChecked(expr: any, scopes: any): any {
    const args = expr.args || [];
    const kwargs = expr.kwargs || {};
    const valueExpr = ('value' in kwargs) ? kwargs.value : args[0];
    const condExpr  = ('condition' in kwargs) ? kwargs.condition : args[1];
    if (valueExpr == null) {
      diagnostics.push({
        severity: 'error',
        message: 'checked(): requires a value argument',
        loc: expr.loc,
      });
      return T.failed('checked: no value');
    }
    if (args.length > 2) {
      diagnostics.push({ severity: 'error', message: 'checked(): expects two arguments', loc: expr.loc });
      return T.failed('checked: extra argument');
    }
    const vt: any = inferExpr(valueExpr, scopes);
    if (condExpr == null) {
      diagnostics.push({ severity: 'error', message: 'checked(): requires a condition argument', loc: expr.loc });
      return T.failed('checked: no condition');
    }
    if (condExpr != null) {
      const ct: any = inferExpr(condExpr, scopes);
      // Cascades (already-failed condition) don't pile on a second error.
      const isCascade = ct && ct.kind === 'failed';
      if (!isCascade && T.unify(T.BOOLEAN, ct, new Map()) == null) {
        diagnostics.push({
          severity: 'error',
          message: 'checked(): condition must be a boolean, got ' + T.show(ct),
          loc: (condExpr.loc || expr.loc),
        });
      } else if (ct?.kind === 'scalar' && ct.prim === 'boolean') {
        checkFixedCondition(condExpr, scopes);
      }
    }
    return vt;
  }

  function inferWeighted(expr: any, scopes: any): any {
    const op = expr.op;
    const args = expr.args || [];
    if (args.length < 2) return arityError(op, 'at least 2', args.length, expr.loc);
    const wT: any = inferExpr(args[0], scopes);
    const mT: any = inferExpr(args[1], scopes);
    if (mT.kind === 'failed') return T.failed(op + ' arg 2 (cascade)');
    // A standard-module distribution is not typed yet.
    if (mT.kind === 'deferred' || mT.kind === 'any') return mT;
    // Measure check first (matches existing diagnostic style).
    if (!T.isMeasure(mT)) {
      diagnostics.push({
        severity: 'error',
        message: op + ': arg 2 expects measure, got ' + T.show(mT),
        loc: args[1].loc,
      });
      return T.failed(op + ' arg 2');
    }
    // Weight: accept REAL, INTEGER (promotes to real), or a function
    // type returning a scalar. Reject measures, records, etc. Cascades
    // (wT.kind === 'failed') are suppressed — the root error already
    // emitted a diagnostic, no need to pile another on.
    if (wT && wT.kind === 'failed') return T.failed(op + ' arg 1 (cascade)');
    const isReal = wT && wT.kind === 'scalar'
      && (wT.prim === 'real' || wT.prim === 'integer');
    const isFunction = wT && wT.kind === 'function';
    const isDeferred = wT && (wT.kind === 'deferred' || wT.kind === 'any'
      || wT.kind === 'var');
    const hasExtras = args.length > 2 || Object.keys(expr.kwargs || {}).length > 0;
    const scalarFormT = !hasExtras && _scalarFormWeightRefusal(expr, args, mT, scopes);
    if (scalarFormT) return scalarFormT;
    if (isFunction || isDeferred || hasExtras) {
      const inputs = additionalInputs(args[0], [mT.domain], args.slice(2), expr.kwargs || {}, scopes, op, expr.loc);
      if (!inputs) return T.failed(op + ' additional arguments');
      const result = inferCallback(args[0], inputs, scopes, op, expr.loc);
      if (result?.kind === 'failed') return result;
      if (result && !['any', 'deferred', 'failed', 'var'].includes(result.kind)
          && !(result.kind === 'scalar' && ['integer', 'real'].includes(result.prim))) {
        diagnostics.push({
          severity: 'error', message: op + ': the callback must return a scalar real weight',
          loc: args[0].loc,
        });
        return T.failed(op + ' weight result');
      }
    }
    if (!isReal && !isFunction && !isDeferred) {
      diagnostics.push({
        severity: 'error',
        message: op + ': arg 1 expects real or function, got ' + T.show(wT),
        loc: args[0].loc,
      });
      return T.failed(op + ' arg 1');
    }
    // §06 `weighted`: "f is a NON-NEGATIVE weight". A negative constant makes
    // weighted(w, M) a signed set function, which has no density and no mass
    // to normalize by — and the density walker used to map it to log 0, i.e.
    // answer with the measure that has the component DELETED. Only `weighted`
    // is checked: a `logweighted` weight is exp(logweight), so a negative
    // log-weight is an ordinary weight below one.
    //
    // A written `-0.3` arrives here as a `lit` of -0.3, already folded: the
    // lowering does not leave a `neg` call in weight position (measured), so a
    // literal read is the whole check. NaN needs no case — FlatPPL has no NaN
    // literal, so a NaN weight is always computed and belongs to the density
    // walker's per-atom check.
    if (op === 'weighted') {
      const w0 = args[0];
      const wv = (w0 && w0.kind === 'lit' && typeof w0.value === 'number')
        ? w0.value : null;
      if (wv != null && wv < 0) {
        diagnostics.push({
          severity: 'error',
          message: 'weighted: the weight is ' + wv
            + ', but §06 requires a non-negative weight ("f is a non-negative '
            + 'weight") — a negative weight makes weighted(w, M) a signed '
            + 'measure, not a measure. A ZERO weight is legal.',
          loc: args[0].loc,
        });
        return T.failed(op + ' arg 1 sign');
      }
    }
    return mT;  // result is the same measure type
  }

  // A bijection denotes its forward map. An alias cycle is diagnosed separately.
  function forwardMap(expr: any): any {
    let head = resolveBindingRefs(expr);
    if (head?.op !== 'bijection') return head;
    const seen = new Set();
    while (head?.op === 'bijection') {
      if (seen.has(head)) return null;
      seen.add(head);
      head = resolveBindingRefs(head.args?.[0]);
    }
    return head;
  }

  // Resolve an expression in function position to a reification of known arity:
  // reification node: an inline `fn(...)` / `functionof(...)`, or a self-ref
  // binding to one. null for anything else.
  function _reificationWithArity(fExpr: any, arity = 1): any {
    const reif = forwardMap(fExpr);
    if (!reif || reif.op !== 'functionof' || !Array.isArray(reif.params)
        || reif.params.length !== arity || !reif.body) {
      return null;
    }
    return reif;
  }

  // Type of a reification's body with its parameters bound to `paramTypes`.
  // Most callers use speculative inference. Explicit weight parameters require
  // the ordinary application checks and retain their diagnostics.
  function _bodyTypeUnder(reif: any, paramTypes: any[], scopes: any, reportErrors = false): any {
    const scope: any = new Map();
    scope.bindingNames = new Set(identifierBoundParams(reif) || []);
    for (let i = 0; i < reif.params.length; i++) scope.set(reif.params[i], paramTypes[i]);
    const savedLen = diagnostics.length;
    const t: any = inferExpr(copyForInference(reif.body), scopes.concat([scope]));
    if (!reportErrors) diagnostics.length = savedLen;
    return t;
  }

  /** §04: explicit calls and implicit chain applications specialize a private
   * body in the defining module. Only the call site belongs to the caller. */
  function inferCallBody(body: any, owner: any, scope: any, loc: any, scopes?: any[]): any {
    const copy = copyForInference(body);
    if (owner === loweredModule) return inferExpr(copy, scopes?.length ? scopes.concat([scope]) : [scope]);
    const imported = createInferenceContext(owner, {
      modules, reuseInferred: true,
      resolveFixed: require('./fixed-eval.ts').makeResolver({ loweredModule: owner }),
    }, definitions, reinferring);
    const type = imported.inferExpr(copy, [scope]);
    for (const diagnostic of imported.diagnostics) diagnostics.push({ ...diagnostic, loc });
    return type;
  }

  /** A §04 specialization can fail for just one invocation of a generic
   * body. Refuse that use and its dependents, keeping other callers valid. */
  function reportCallErrors(before: number, loc: any) {
    for (let i = before; i < diagnostics.length; i++) {
      const d = diagnostics[i];
      if (d.severity === 'error') {
        d.loc = loc || d.loc;
        d.refusesEvaluation = true;
      }
    }
    _dropDuplicateDiagnostics(before);
  }

  // Names of a callable's inputs in order, or null when they are not known here.
  function declaredInputNames(fExpr: any, scopes: any): string[] | null {
    const fn = resolveBindingRefs(fExpr);
    if (fn?.op === 'bijection') return declaredInputNames(fn.args[0], scopes);
    if (fn?.op === 'functionof' && Array.isArray(fn.params)) return fn.paramKwargs || fn.params;
    const fnT: any = inferExpr(fExpr, scopes);
    return Array.isArray(fnT?.inputs) && fnT.inputs.length
      ? fnT.inputs.map((input: any) => input.name) : null;
  }

  /**
   * §04 "Explicit callback parameters": the operation supplies `leading` (the types
   * of the callable's first inputs) and at most one final parameter `p` follows,
   * passed whole. `scan` and `kscan` first traverse one sequence `xs` (a vector or a
   * table, whose element or row the callable sees). `p` is positional. A sole
   * record or table `p` splats its fields or columns by name when two or more
   * inputs remain, except on `scan`, `kscan` and `filter`, which pass it whole.
   * Returns the input types in the callable's own order, or null after reporting
   * the violation.
   */
  function additionalInputs(fExpr: any, leading: any[], extras: any[],
    keywords: Record<string, any>, scopes: any, op: string, loc: any,
    sequences?: { lengths: any[]; sizesFirst?: boolean; unresolved?: boolean }): any[] | null {
    const fail = (message: string, at: any = loc) => {
      diagnostics.push({ severity: 'error', loc: at,
        message: '`' + op + '`: ' + message + ' (spec §04 "Explicit callback parameters")' });
      return null;
    };
    const names = Object.keys(keywords);
    const form = CALLBACK_PARAMETER_FORMS[op.split(' ')[0]] || op + '(..., p)';
    if (names.length) {
      return fail('the final parameter is positional: `' + form + '`; pass several values as one record `p`, '
        + 'for example `record(a = 2.0)`, not as keyword arguments', keywords[names[0]]?.loc ?? loc);
    }
    const types = extras.map((e: any) => inferExpr(e, scopes));
    if (types.some((t: any) => t?.kind === 'failed')) return null;
    // `scan` and `kscan` traverse their first argument after the leading ones.
    const traversing = !!sequences?.sizesFirst;
    const allowed = (traversing ? 1 : 0) + 1;
    if (types.length > allowed) {
      return fail('takes one optional final parameter: `' + form + '`, with `p` passed whole to the '
        + 'callback; pack several parameters into one record `p`, and several sequences into one table',
      extras[allowed]?.loc ?? loc);
    }
    const head: any[] = [...leading];
    let rest = types;
    if (traversing) {
      const xs = types[0];
      if (!xs) return fail('traverses one sequence `xs`, given positionally after `init`');
      if (['any', 'deferred', 'var'].includes(xs.kind)) {
        sequences!.unresolved = true;
        sequences!.lengths.push('%dynamic');
        head.push(T.any());
      } else if (xs.kind === 'array' && xs.rank === 1) {
        sequences!.lengths.push(xs.shape[0]);
        head.push(xs.elem);
      } else if (xs.kind === 'table') {
        sequences!.lengths.push(xs.nrows);
        head.push(T.rowRecordType(xs));
      } else {
        return fail('traverses one sequence `xs`, which must be a one-dimensional array or a table');
      }
      rest = types.slice(1);
    }
    if (rest.length === 0) return head;
    const sole = rest[0];
    // `scan`, `kscan` and `filter` pass `p` whole, whatever its shape.
    const declared = !sequences && (sole?.kind === 'record' || sole?.kind === 'table')
      ? declaredInputNames(fExpr, scopes) : null;
    if (declared && declared.length - head.length >= 2) {
      const fields = sole.kind === 'record' ? sole.fields : sole.columns;
      const remaining = declared.slice(head.length);
      for (const name of Object.keys(fields)) {
        if (!remaining.includes(name)) return fail('the callable has no remaining input named "' + name + '"');
      }
      for (const name of remaining) {
        if (!(name in fields)) return fail('the remaining input "' + name + '" is not bound');
      }
      return [...head, ...remaining.map(name => fields[name])];
    }
    return [...head, sole];
  }

  /** §04 callback invocation binds each input whole, including final p. */
  function inferCallback(fExpr: any, inputs: any[], scopes: any, op: string, loc: any): any {
    const fn = resolveBindingRefs(fExpr);
    if (fn?.op === 'bijection') return inferCallback(fn.args[0], inputs, scopes, op, loc);
    const fnT = inferExpr(fExpr, scopes);
    const builtin = bareBuiltinCallable(fn, scopes);
    if (fnT?.kind === 'failed' && !builtin) return fnT;
    const names = inputs.map((_: any, i: number) => '%callback' + i);
    const scope = new Map(names.map((name: string, i: number) => [name, inputs[i]]));
    const args = names.map((name: string) => ({ kind: 'ref', ns: '%local', name, loc }));
    if (builtin) {
      return inferCall({ kind: 'call', op: builtin, args, loc }, scopes.concat([scope]));
    }
    if (!T.isCallable(fnT) && !['any', 'deferred', 'var'].includes(fnT?.kind)) {
      diagnostics.push({ severity: 'error', loc,
        message: op + ': expected a callable, got ' + T.show(fnT) });
      return T.failed(op + ' callback');
    }
    // §04 "Calling conventions": `f(x)` with a lone record, table or tuple `x`
    // auto-splats when `f` does not accept one positional input. The ordinary
    // call check applies that rule and its static errors.
    const sole = inputs.length === 1 ? inputs[0] : null;
    if (sole && ['record', 'table', 'tuple'].includes(sole.kind) && fnT.inputs?.length
        && !T.acceptsPositional(fnT, 1)) {
      // An inline callable is checked under a local name that diagnostics show.
      const callee = op + ' callback';
      const call = fn?.kind === 'ref' ? { kind: 'call', target: fn, args, loc }
        : { kind: 'call', target: { kind: 'ref', ns: '%local', name: callee, loc }, args, loc };
      const callScope = fn?.kind === 'ref' ? scope : new Map([...scope, [callee, fnT]]);
      return inferUserCall(call, scopes.concat([callScope]));
    }
    if (fnT.inputs?.length && fnT.inputs.length !== inputs.length) {
      diagnostics.push({ severity: 'error', loc,
        message: op + ': callback receives ' + inputs.length + ' whole inputs, but declares '
          + fnT.inputs.length });
      return T.failed(op + ' callback inputs');
    }
    if (fn?.op === 'functionof' && fn.params?.length === inputs.length) {
      return _bodyTypeUnder(fn, inputs, scopes, true);
    }
    if (fn?.kind === 'ref' && fnT.inputs?.length === inputs.length) {
      // Bind the explicit callback inputs whole, including final p.
      const kwargs = Object.fromEntries(fnT.inputs.map((input: any, i: number) => [input.name, args[i]]));
      return inferUserCall({ kind: 'call', target: fn, args: [], kwargs, loc }, scopes.concat([scope]));
    }
    return fnT.result || T.deferred();
  }

  /** §04 reductions and §07 filtering share the optional final input rule. */
  function inferCollectionCallback(expr: any, scopes: any): any {
    const op = expr.op;
    // §04 "Explicit callback parameters": the operation supplies the leading inputs
    // and at most one final parameter `p` follows, passed whole. `scan` traverses
    // one sequence `xs` first.
    const leadingNames = op === 'scan' ? ['f', 'init'] : op === 'filter' ? ['pred', 'data'] : ['f', 'xs'];
    const count = leadingNames.length;
    const given = expr.args || [], kwargs = expr.kwargs || {};
    const fromNames = given.length < count ? leadingNames.slice(given.length) : [];
    const args = [...given.slice(0, count), ...fromNames.map(name => kwargs[name])];
    const extraExprs = given.slice(count);
    const extraKeywords = Object.fromEntries(Object.entries(kwargs).filter(([name]) =>
      !fromNames.includes(name)));
    if (given.length >= count && leadingNames.some(name => name in extraKeywords)) {
      diagnostics.push({ severity: 'error', loc: expr.loc,
        message: op + ': unknown or duplicate named input' });
      return T.failed(op + ' named inputs');
    }
    if (args.length < count || args.some(a => !a)) {
      return arityError(op, 'at least ' + count, args.length, expr.loc);
    }
    // `reduce` and `filter` traverse their second input; `scan` traverses its sequences.
    const data = op === 'scan' ? null : inferExpr(args[1], scopes);
    if (data?.kind === 'failed') return data;
    const table = op === 'filter' && data?.kind === 'table';
    if (data && !table && data.kind !== 'array' && !['any', 'deferred', 'var'].includes(data.kind)) {
      diagnostics.push({ severity: 'error', loc: expr.loc, message: op + ': expected a vector' + (op === 'filter' ? ' or table' : '') });
      return T.failed(op + ' data');
    }
    if (data?.kind === 'array' && data.rank !== 1) {
      diagnostics.push({ severity: 'error', loc: expr.loc, message: op + ': expected a vector' });
      return T.failed(op + ' data rank');
    }
    const elem = data ? (table ? T.rowRecordType(data) : data.elem || T.any()) : null;
    let state = op === 'scan' ? inferExpr(args[1], scopes) : elem;
    const lengths: any[] = data ? [table ? data.nrows : data.shape?.[0] ?? '%dynamic'] : [];
    const leadingTypes = op === 'filter' ? [elem] : [state, ...(op === 'reduce' ? [elem] : [])];
    const sequences = { lengths, sizesFirst: op === 'scan', unresolved: false };
    const bound = additionalInputs(args[0], leadingTypes, extraExprs, extraKeywords, scopes, op,
      expr.loc, op === 'reduce' ? undefined : sequences);
    if (!bound) return T.failed(op + ' additional arguments');
    if (op === 'scan' && !lengths.length && !sequences.unresolved) {
      diagnostics.push({ severity: 'error', loc: expr.loc,
        message: 'scan: at least one array or table input is required (spec §04 "Folds and scans")' });
      return T.failed('scan sequences');
    }
    const inputs = bound;
    // Their lengths must agree, except that length-one inputs repeat (spec §04).
    const known = lengths.filter(n => typeof n === 'number' && n !== 1);
    if (new Set(known).size > 1) {
      diagnostics.push({ severity: 'error', loc: expr.loc,
        message: op + ': the sequence inputs have unequal lengths ' + lengths.join(', ')
          + '; only length-one inputs repeat (spec §04 "Folds and scans")' });
      return T.failed(op + ' sequence lengths');
    }
    const result = inferCallback(args[0], inputs, scopes, op, expr.loc);
    if (result?.kind === 'failed') return result;
    if (op === 'filter' && T.unify(T.BOOLEAN, result, new Map()) == null) {
      diagnostics.push({ severity: 'error', loc: expr.loc,
        message: op + ': callback must return boolean' });
      return T.failed(op + ' callback result');
    }
    if (op !== 'filter') {
      const widened = T.unify(result, state, new Map());
      if (!T.isValue(result) || (!widened && !T.unify(state, result, new Map()))) {
        diagnostics.push({ severity: 'error', loc: expr.loc,
          message: op + ': callback must return the accumulator value type' });
        return T.failed(op + ' callback result');
      }
      if (widened && !['any', 'deferred', 'var'].includes(result.kind)) state = result;
    }
    if (op === 'reduce') return state;
    if (table) {
      const filtered = (t: any): any => t.kind === 'table'
        ? T.table(Object.fromEntries(Object.entries(t.columns)
          .map(([n, col]) => [n, filtered(col)])), '%dynamic') : t;
      return filtered(data);
    }
    const steps = lengths.length && lengths.every(n => typeof n === 'number')
      ? (known[0] ?? 1) : '%dynamic';
    // §06 makes record trajectories of kscan, "a stochastic version of scan",
    // tables, so a record accumulator collects into a table too.
    if (op === 'scan' && (state?.kind === 'record' || state?.kind === 'tuple')) {
      return scanHistory(state, steps);
    }
    return T.array(1, [op === 'scan' ? steps : '%dynamic'], state);
  }

  // §06 `weighted`: "$f$ is a non-negative weight (a constant or a function of
  // the variate $x$ of $M$)" — so the weight is REAL-VALUED — and its arity
  // rule gives the callback the variate whole. Over a measure whose variate
  // is an array, a one-parameter weight is therefore a
  // function OF THAT ARRAY, at k = 1 as much as above it: §03/§07 make
  // `cartprod(<scalar set>)` the set of LENGTH-1 VECTORS.
  //
  // A body written for the scalar reading — `f(x) = x * x` over a box — is
  // array-valued once its parameter is the vector, and an array-valued weight
  // is a proven violation of the non-negative-real rule above. Refuse rather
  // than quietly reading the element instead: that would score a different
  // function from the one written, and the two readings stop agreeing the
  // moment the body is not elementwise.
  //
  // Conservative in the house style of the §08 domain-contract checks: the
  // speculative body walk must resolve to a concrete NON-SCALAR value type.
  // `any` / `deferred` / `failed` (`f(v) = sum(v)`, an unresolved call, a body
  // already carrying its own diagnostic) all pass here — none is proven wrong.
  const scalarFormWeightReported = new WeakSet<any>();

  function _scalarFormWeightRefusal(expr: any, args: any, mT: any, scopes: any): any {
    const domain = mT && mT.domain;
    if (!domain || domain.kind !== 'array' || domain.rank !== 1) return null;
    const reif = _reificationWithArity(args[0]);
    if (!reif) return null;
    // The body is walked only to read its type, so that the refusal below can name it; the operator
    // domains would refuse `x * x` over a vector here and hide that refusal.
    operatorDomainsOff++;
    let bodyT: any;
    try { bodyT = _bodyTypeUnder(reif, [domain], scopes); } finally { operatorDomainsOff--; }
    const bad = bodyT && (bodyT.kind === 'array' || bodyT.kind === 'tvector'
      || bodyT.kind === 'record');
    if (!bad) return null;
    if (scalarFormWeightReported.has(expr)) {
      return T.failed(expr.op + ' non-scalar weight over an array variate');
    }
    scalarFormWeightReported.add(expr);
    // At ONE axis the whole-variate reading is what makes the two spellings
    // differ, so the message can also offer the scalar-variate support; above
    // one axis there is no scalar spelling of the same measure to offer.
    const oneAxis = domain.shape[0] === 1;
    diagnostics.push({
      severity: 'error',
      message: expr.op + ': the weight has one parameter, so §06 gives it the '
        + 'variate WHOLE — here ' + T.show(domain) + ' — and the body is then '
        + T.show(bodyT) + ', not the non-negative real §06 requires of a '
        + 'weight. Write the weight as a function of the vector, indexing the '
        + 'components it needs (e.g. `v[1]`)'
        + (oneAxis
          ? ', or give the measure a scalar variate by writing its support as a '
            + 'bare `interval(...)` rather than a one-component `cartprod(...)`.'
          : '.'),
      /* c8 ignore next -- defensive: the weight slot always carries a span */
      loc: args[0].loc || expr.loc,
    });
    return T.failed(expr.op + ' non-scalar weight over an array variate');
  }

  function inferTransposeAdjoint(expr: any, scopes: any): any {
    const args = expr.args || [];
    if (args.length !== 1) return arityError(expr.op, 1, args.length, expr.loc);
    const at: any = inferExpr(args[0], scopes);
    if (!at) return T.deferred();
    switch (at.kind) {
      case 'array':
        if (at.rank === 1) {
          // vector(n) → transposed_vector(n)
          return T.tvector(at.shape[0], at.elem);
        }
        if (at.rank === 2) {
          // matrix(m, n) → matrix(n, m). Swap shape entries; elem unchanged.
          return T.array(2, [at.shape[1], at.shape[0]], at.elem);
        }
        // rank ≥ 3 — spec is silent; runtime supports swap-last-two-axes.
        // Pass through unchanged at the type level.
        return at;
      case 'tvector':
        // transposed_vector(n) → vector(n)
        return T.array(1, [at.length], at.elem);
      case 'scalar':
        return T.failed(expr.op + ': not defined on scalars');
      case 'deferred':
      case 'any':
      case 'var':
        return T.deferred();
    }
    return T.deferred();
  }

  function inferElementof(expr: any, scopes: any) {
    const args = expr.args || [];
    if (args.length !== 1) return arityError('elementof', 1, args.length, expr.loc);
    const t = setValueType(args[0], scopes);
    if (t == null) {
      const argT = inferExpr(args[0], scopes);
      if (argT && argT.kind === 'failed') return T.failed('elementof cascade');
      diagnostics.push({
        severity: 'error',
        message: 'elementof expects a set or set-constructor expression; got ' + T.show(argT),
        loc: args[0].loc,
      });
      return T.failed('elementof bad arg');
    }
    return t;
  }

  // Bare builtin callables infer as %any until applied, but are still objects
  // rather than values. Resolve aliases before checking a reification input.
  function bareBuiltinCallable(expr: any, scopes: any): string | null {
    if (expr?.kind === 'ref' && scopes.some((scope: any) =>
        scope.bindingNames?.has(expr.name))) return null;
    const resolved = resolveBindingRefs(expr);
    return (resolved?.kind === 'const' || (resolved?.kind === 'ref' && resolved.ns === 'self'
        && !loweredModule.bindings.has(resolved.name)))
      && (builtins.BUILTIN_FUNCTIONS.has(resolved.name)
        || builtins.MEASURE_PRODUCING.has(resolved.name)) ? resolved.name : null;
  }

  function inferLawof(expr: any, scopes: any): any {
    const args = expr.args || [];
    if (args.length !== 1) return arityError('lawof', 1, args.length, expr.loc);
    const at: any = inferExpr(args[0], scopes);
    if (at && at.kind === 'failed' && !bareBuiltinCallable(args[0], scopes)) {
      return T.failed('lawof cascade');
    }
    if (T.isValue(at) && at.kind !== 'tuple' && !bareBuiltinCallable(args[0], scopes)) {
      return T.measure(at);
    }
    diagnostics.push({
      severity: 'error',
      message: 'lawof expects a value-typed argument, got ' + T.show(at),
      loc: args[0].loc,
    });
    return T.failed('lawof bad arg');
  }

  // Spec §04: measures, kernels, likelihood objects and functions are
  // first-class objects but "may not appear inside arrays, records, or
  // tables" — only value types (scalars, arrays, records, tables, tuples)
  // may. Without this guard a `record(a = Exponential(...), …)` infers an
  // uninhabitable record-of-measures type silently (no LSP/plot error) and
  // then mis-materialises downstream. Reject the object-layer field/element
  // types with a clear, spec-citing diagnostic. (A field like `a = draw(M)`
  // or `a = some_variate` is a VALUE — scalar-typed — and passes; the prior
  // idiom `joint(a = M, …)` is the correct way to build a measure over
  // records.) Does not return `failed` — the type still builds, so the rest
  // of inference proceeds; this is an additive diagnostic.
  function objectLayerNoun(t: any): string | null {
    if (!t) return null;
    switch (t.kind) {
      case 'measure':    return 'measure';
      case 'kernel':     return 'kernel';
      case 'function':   return 'function';
      case 'likelihood': return 'likelihood object';
      default:           return null;
    }
  }
  // Object-layer kinds and tuples may not be stored in a value container
  // (array / record / table). Per spec §04 these are first-class OBJECTS,
  // not values: measures/kernels/functions/likelihoods are barred outright,
  // and a tuple may appear only inside another tuple (so tuple construction
  // never calls this). Records nest in records and tables carry table
  // columns — checked elsewhere. Arrays remain numeric per §03, but
  // array-of-record / table (a "vector of records" that arguably belongs in
  // a table) is a separate, pre-existing question the generative executor
  // currently relies on, and is deliberately NOT enforced here.
  // Returns the offending noun, or null when `t` is allowed in `container`.
  function disallowedContainerNoun(t: any): string | null {
    const obj = objectLayerNoun(t);
    if (obj) return obj;
    if (t && t.kind === 'tuple') return 'tuple';
    // A table is barred from a value container: arrays are numeric (§03),
    // record fields are scalar/array/record (§03). A table column lives in a
    // table — handled by inferTable's own table-column branch, which never
    // calls this guard, so legitimate nesting is unaffected.
    if (t && t.kind === 'table') return 'table';
    return null;
  }
  function checkContainerElem(t: any, loc: any, container: string, label: string) {
    const noun = disallowedContainerNoun(t);
    if (!noun) return;
    const art = container === 'array' ? 'an ' : 'a ';
    const why = (noun === 'tuple')
      ? 'spec §04 — tuples are objects and nest only inside other tuples, '
        + 'not inside an array, record, or table'
      : (noun === 'table')
      ? 'spec §03 — arrays are numeric and record fields are scalars, arrays, '
        + 'or records; a table belongs in a table column'
      : 'spec §04 — measures, kernels, likelihoods and functions are '
        + 'first-class objects but cannot be stored in arrays, records, or tables';
    diagnostics.push({
      severity: 'error',
      message: container + ' ' + label + ': a ' + noun + ' may not appear inside ' + art
        + container + ' (' + why + ')'
        + (t.kind === 'measure'
          ? '; use joint(' + (container === 'record' ? 'name = M, …' : 'M, …')
            + ') to build a measure over ' + container + 's' : ''),
      loc,
    });
  }

  function inferRecord(expr: any, scopes: any) {
    // record uses `fields` (ordered), not `kwargs`.
    const fields = expr.fields || [];
    // §03: a table "can also be converted to such records via `record(t)`",
    // due to FlatPPL auto-splatting — the reverse of `table(r)` above. The
    // analyzer admits a single positional arg as this form; when there are
    // no field kwargs, resolve it from the arg's type instead.
    if (fields.length === 0) {
      const posArgs = expr.args || [];
      if (posArgs.length === 1) {
        const argLoc = (posArgs[0] && posArgs[0].loc) || expr.loc;
        const fail = (message: string) => {
          diagnostics.push({ severity: 'error', message, loc: argLoc });
          return T.failed(message);
        };
        const tT: any = inferExpr(posArgs[0], scopes);
        // Already a record — converting is the identity.
        if (tT && tT.kind === 'record' && tT.fields) return tT;
        // An unresolved argument type is not yet a violation; the runtime
        // conversion still applies. Mirrors inferTable's matching guard.
        /* c8 ignore start -- no corpus or test model reaches `record(<expr>)`
           with an unresolved argument type; kept so a deferred argument cannot
           be reported as a §03 violation it may not be. */
        if (tT && (tT.kind === 'deferred' || tT.kind === 'any' || tT.kind === 'failed')) {
          return T.deferred();
        }
        /* c8 ignore stop */
        if (tT && tT.kind === 'table' && tT.columns) {
          const out: Record<string, any> = {};
          for (const k in tT.columns) {
            const colT = tT.columns[k];
            // §03 "Records": "Field values may be scalars, arrays, or
            // records" — a table is not one of the three, so a table-valued
            // column (§03 "Tables": "Each column is a vector or a table")
            // has no record field it can become. Reject rather than mistype
            // the field as an array-of-table (mirrors `table(r)`'s rejection
            // of a non-vector record field above, and the table-column guard
            // in `inferUserCall`'s splat, which keeps a table-valued column
            // AS a table rather than wrapping it in `array(...)`).
            if (colT && colT.kind === 'table') {
              return fail('record: column "' + k + '" of the table is itself a table, but a '
                + 'record field may not be a table (spec §03: record fields are scalars, '
                + 'arrays, or records)');
            }
            out[k] = T.array(1, [tT.nrows != null ? tT.nrows : '%dynamic'], colT);
          }
          return T.record(out);
        }
        return fail('record: a positional argument must be a table (spec §03 `record(t)`)');
      }
      return T.failed('record() requires at least one field');
    }
    const out: Record<string, any> = {};
    for (const f of fields) {
      const ft = inferExpr(f.value, scopes);
      checkContainerElem(ft, f.loc || expr.loc, 'record', "field '" + f.name + "'");
      out[f.name] = ft;
    }
    return T.record(out);
  }

  /** §07 extrema select an element unless a reduced axis is empty.
   * The infinite identity and every integer are real scalars, so even
   * an unknown reduction length preserves the numeric domain and rank. */
  function extremumType(cell: any, lengths: unknown[]): any {
    if (cell.kind === 'array') {
      return T.array(cell.rank, cell.shape, extremumType(cell.elem, lengths));
    }
    if (lengths.includes(0)) return T.REAL;
    if (isGuess(cell)) return T.deferred();
    if (cell.prim === 'integer' && !lengths.every(n => typeof n === 'number' && n > 0)) {
      return T.REAL;
    }
    return cell;
  }

  // Preserve the scalar type of real and complex reductions and the record
  // structure of tables. Other inputs use the signature factory.
  //
  // §07's "Table reductions" paragraph sanctions all ten ops the caller
  // routes here — see the note at that switch.
  //
  // Per-column result type:
  //   sum, prod, mean   → same as column element type (real / complex)
  //   var, std          → real (Bessel-corrected variance / its sqrt)
  //   maximum, minimum  → selected element or the empty identity
  //   median            → real: even n averages the two middle order
  //                       statistics, so an integer column can reduce to
  //                       a half-integer
  //   lany, lall        → same as column element type (boolean)
  function _knownReduction(expr: any, scopes: any): any {
    const args = expr.args || [];
    if (args.length !== 1) return null;
    // The generic path infers a non-table argument again, so drop this probe's
    // diagnostics then, or each is reported twice.
    const mark = diagnostics.length;
    const t: any = inferExpr(args[0], scopes);
    if (expr.op === 'minimum' || expr.op === 'maximum') {
      if (isGuess(t)) return T.deferred();
      if (t.kind === 'array' || t.kind === 'tvector') {
        const flat = _flattenArrayType(t);
        if (flat.elem.prim === 'integer' || isGuess(flat.elem)) {
          return extremumType(flat.elem, flat.kind === 'array' ? flat.shape : [flat.length]);
        }
      }
    }
    if (t?.kind === 'array' && ['sum', 'mean', 'prod'].includes(expr.op)
        && t.elem?.kind === 'scalar') {
      if (t.elem.prim === 'integer') return expr.op === 'mean' ? T.REAL : t.elem;
      if (['real', 'complex'].includes(t.elem.prim)) return t.elem;
    }
    if (!t || t.kind !== 'table') {
      diagnostics.length = mark;
      return null;
    }
    return _reduceTableType(t, expr.op);
  }
  // The result type of a column-wise reduction over a table: a record of
  // per-column results. A table-valued column reduces to a NESTED record,
  // recursively (mirrors the runtime `_tableReduce`, which dispatches the
  // reduction op into the sub-table).
  function _reduceTableType(t: any, op: string): any {
    const fields: Record<string, any> = {};
    for (const k in t.columns) {
      const cT = t.columns[k];
      if (cT && cT.kind === 'table') {
        fields[k] = _reduceTableType(cT, op);
      } else if (op === 'minimum' || op === 'maximum') {
        fields[k] = extremumType(cT, [t.nrows]);
      } else if (op === 'var' || op === 'std' || op === 'median') {
        // var/std/median are real-valued but reduce over the ROW axis
        // only, so a vector-per-entry column keeps its cell shape with a
        // real leaf.
        fields[k] = _realLeafType(cT);
      } else {
        // sum, prod, mean, lany, lall preserve element
        // type.
        fields[k] = cT;
      }
    }
    return T.record(fields);
  }
  // Replace the scalar leaf of a (possibly nested-array) column type with
  // `real`, preserving any array shape — the result type of var/std.
  function _realLeafType(cT: any): any {
    if (cT && cT.kind === 'array') return T.array(cT.rank, cT.shape, _realLeafType(cT.elem));
    return T.REAL;
  }

  // table(col1 = [...], col2 = [...]) per spec §03. Each column's
  // value must be a 1-D array; all columns must have the same length
  // (the row count). The table type carries column-element types (not
  // the array types themselves — spec §11's table shape is
  // `(%table (%columns (<name> <element-type>) ...) (%nrows <N>))`).
  function inferTable(expr: any, scopes: any) {
    const fields = expr.fields || [];
    // §03: a table "can also be constructed from records of equal-length
    // vectors via `table(r)`". The analyzer already admits that spelling (single
    // positional arg → record-promotion form), but this rule only ever read the
    // column kwargs, so the promotion form fell to the empty-columns failure
    // below and produced no type at all.
    if (fields.length === 0) {
      const posArgs = expr.args || [];
      if (posArgs.length === 1) {
        const argLoc = (posArgs[0] && posArgs[0].loc) || expr.loc;
        const fail = (message: string) => {
          diagnostics.push({ severity: 'error', message, loc: argLoc });
          return T.failed(message);
        };
        const rT: any = inferExpr(posArgs[0], scopes);
        // Already a table — promoting is the identity.
        if (rT && rT.kind === 'table') return rT;
        // An unresolved argument type is not yet a violation; the runtime
        // promotion still applies.
        /* c8 ignore start -- no corpus or test model reaches `table(<expr>)`
           with an unresolved argument type; kept so a deferred argument cannot
           be reported as a §03 violation it may not be. */
        if (rT && (rT.kind === 'deferred' || rT.kind === 'any' || rT.kind === 'failed')) {
          return T.deferred();
        }
        /* c8 ignore stop */
        if (rT && rT.kind === 'record' && rT.fields) {
          const columns: Record<string, any> = {};
          let nrows: number | '%dynamic' = '%dynamic';
          // No table-valued field to consider: §03 "Records" — "Field values
          // may be scalars, arrays, or records" — admits no table, so a
          // promotable record's fields are always vectors.
          for (const k in rT.fields) {
            const cT = rT.fields[k];
            if (!cT || cT.kind !== 'array' || cT.rank !== 1) {
              return fail('table: field "' + k + '" of the promoted record must be a '
                + '1-D array (spec §03 `table(r)`: records of equal-length vectors)');
            }
            columns[k] = cT.elem;
            const len = cT.shape && cT.shape[0];
            if (typeof len === 'number') {
              if (typeof nrows === 'number' && nrows !== len) {
                return fail('table: promoted record field "' + k + '" has length ' + len
                  + ', but earlier fields have length ' + nrows
                  + ' (spec §03: all columns must have equal length)');
              }
              nrows = len;
            }
          }
          /* c8 ignore start -- `record()` itself requires at least one field
             (analyzer), so a promotable record type with no fields cannot be
             written; kept so the promotion never yields a column-less table. */
          if (Object.keys(columns).length === 0) {
            return fail('table: at least one column required');
          }
          /* c8 ignore stop */
          return T.table(columns, nrows);
        }
        return fail('table: a positional argument must be a record of equal-length '
          + 'vectors (spec §03 `table(r)`)');
      }
      return T.failed('table: at least one column required');
    }
    const columns: Record<string, any> = {};
    let nrows: number | '%dynamic' = '%dynamic';
    let nrowsBound = false;
    // Record one column's row count, enforcing equal length across columns
    // (spec §03). A non-numeric length ('%dynamic') is unconstrained.
    // Returns false (after pushing a diagnostic) on a mismatch.
    const noteRowCount = (len: any, fname: string, loc: any): boolean => {
      if (typeof len !== 'number') return true;
      if (!nrowsBound) { nrows = len; nrowsBound = true; return true; }
      if (nrows !== len) {
        diagnostics.push({
          severity: 'error',
          message: 'table: column "' + fname + '" has length ' + len
            + ', but earlier columns have length ' + nrows
            + ' (spec §03: all columns must have equal length)',
          loc,
        });
        return false;
      }
      return true;
    };
    for (const f of fields) {
      const ct: any = inferExpr(f.value, scopes);
      const loc = f.loc || expr.loc;
      // A column is a vector (rank-1 array) or a table (spec §03). Deferred /
      // any flow through with a deferred column type — the engine still
      // produces a table at runtime.
      if (ct && ct.kind === 'array' && ct.rank === 1) {
        // Spec §04: a table column may not hold measures / kernels / etc.
        checkContainerElem(ct.elem, loc, 'table', "column '" + f.name + "'");
        columns[f.name] = ct.elem;
        if (!noteRowCount(ct.shape[0], f.name, loc)) return T.failed('table column length mismatch');
      } else if (ct && ct.kind === 'table') {
        // A table-valued column: store the sub-table type; its row count
        // must match the other columns. The sub-table's own columns were
        // already validated when it was constructed.
        columns[f.name] = ct;
        if (!noteRowCount(ct.nrows, f.name, loc)) return T.failed('table column length mismatch');
      } else if (ct && (ct.kind === 'deferred' || ct.kind === 'any')) {
        columns[f.name] = T.deferred();
      } else if (ct && ct.kind === 'failed') {
        return T.failed('table column cascade');
      } else {
        diagnostics.push({
          severity: 'error',
          message: 'table: column "' + f.name + '" must be a vector or a table; got '
            + T.show(ct),
          loc,
        });
        return T.failed('table non-vector column');
      }
    }
    return T.table(columns, nrows);
  }

  // cat(x, y, …) — structural concatenation (spec §07), via the shared
  // catShapeType rule: all scalars → a vector, all vectors → a concatenated
  // vector, all records → a merged record; mixing kinds is a static error.
  function inferCat(expr: any, scopes: any) {
    const parts = (expr.args || []).map((a: any) => inferExpr(a, scopes));
    if (parts.some((t: any) => t && t.kind === 'failed')) return T.failed('cat cascade');
    if (parts.length === 0) return T.failed('cat: requires at least one argument');
    const known = parts.filter((t: any) => !isGuess(t));
    // Unresolved arguments cannot repair a disagreement between the known ones.
    const shaped = known.length ? catShapeType(known) : T.deferred();
    if (shaped == null) {
      diagnostics.push({
        severity: 'error',
        message: 'cat: arguments must be all scalars, all vectors, or all records '
          + 'with distinct fields — concatenating a mix of value kinds is not '
          + 'permitted (spec §07)',
        loc: expr.loc,
      });
      return T.failed('cat mixed kinds');
    }
    return known.length === parts.length ? shaped : T.deferred();
  }

  // One `joint` component's contribution: the variate domain it adds, plus
  // the inputs it declares. §06 "Uniform kernel extension" identifies
  // measures with nullary kernels ("we unify measures and kernels and identify
  // measures with nullary kernels"), so both arrive here and only the input
  // list distinguishes them. Returns null after pushing a diagnostic.
  function jointComponent(ir: any, scopes: any, where: string, loc: any): any {
    const at = inferExpr(ir, scopes);
    if (T.isMeasure(at)) return { domain: at.domain, inputs: [], failed: false };
    if (at && at.kind === 'kernel') {
      // The kernel's output measure at each input point. §06 `joint`: "At each
      // input point the result is the `joint` of the component output
      // measures", so the variate contribution is that measure's domain.
      const res = at.result;
      /* c8 ignore start -- defensive: every site that builds a kernel type in
         this engine (the `functionof` arm below, density-prims' chain
         composition, and inferJoint itself) is guarded to a measure result, so
         a kernel whose output is not a measure is unreachable from source.
         Kept so a construction site added later cannot silently produce a
         `joint` over a value-returning callable. */
      if (!T.isMeasure(res)) {
        diagnostics.push({
          severity: 'error',
          message: where + ' expects a measure or a kernel over a measure, got '
            + T.show(at),
          loc,
        });
        return null;
      }
      /* c8 ignore stop */
      return { domain: res.domain, inputs: at.inputs || [], failed: false };
    }
    if (at && (at.kind === 'deferred' || at.kind === 'any')) {
      return { domain: T.deferred(), inputs: [], failed: false };
    }
    if (at && at.kind === 'failed') return { domain: null, inputs: [], failed: true };
    diagnostics.push({
      severity: 'error',
      message: where + ' expects a measure or a kernel, got ' + T.show(at),
      loc,
    });
    return null;
  }

  // Union the component input lists BY NAME, first-declaration order (spec §06
  // `joint`: "The result's inputs are the union of the component kernels'
  // inputs by name; a component receives the inputs it declares and is
  // unaffected by the others"). A name declared by several components binds
  // once and fans that one value to each declaring component. A later
  // declaration only sharpens the recorded type — `any` / `deferred` is
  // "not pinned yet", not a constraint.
  function unionKernelInputs(perComponent: any[][]): any[] {
    const order: string[] = [];
    const byName = new Map<string, any>();
    for (const inputs of perComponent) {
      for (const inp of inputs) {
        const prev = byName.get(inp.name);
        if (prev === undefined) {
          order.push(inp.name);
          byName.set(inp.name, inp.type);
        } else if (prev == null || prev.kind === 'any' || prev.kind === 'deferred') {
          byName.set(inp.name, inp.type);
        }
      }
    }
    const inputs = order.map((name) => ({ name, type: byName.get(name) }));
    const bodies = perComponent.flatMap(part => kernelBodies.get(part) || []);
    if (bodies.length) kernelBodies.set(inputs, bodies);
    return inputs;
  }

  // `joint` over measures and kernels alike (spec §06 "Joint composition" +
  // "Uniform kernel extension"). Kernel components fan one input out to every
  // component; the result is a kernel over the union-by-name input signature
  // whose output measure at each point is the measure-`joint` of the applied
  // components. An all-measure `joint` has an empty union and stays a measure
  // — the §06 kernel↔measure collapse, which is why measure and kernel
  // components need no separate code path here (the same collapse
  // `inferChainComposition` applies to a chain's residual inputs).
  function inferJoint(expr: any, scopes: any) {
    const fields = expr.fields || [];
    const args = expr.args || [];
    // Positional joint (spec §06): the variate is the `cat` of the component
    // variates — all scalars → a vector, all vectors → a concatenated vector,
    // all records → a merged record; mixing shape classes (or a duplicate
    // variate name across record components) is a static error. The shape is
    // owned by shape-contract.catShape (shared with `cat` §07 and positional
    // `cartprod` §03 so the three can't drift). The density side already
    // consumes the flat/record variate correctly via consume/rest — before this
    // the type alone was wrong (an empty `record({})` for every non-all-scalar
    // case). Mixed positional+keyword args fall through to the keyword (record)
    // path below.
    const positional = args.length > 0 && fields.length === 0;
    const comps: any[] = positional
      ? args.map((a: any) => ({ ir: a, name: null }))
      : fields.map((f: any) => ({ ir: f.value, name: f.name }));
    const domains: any[] = [];
    const perComponentInputs: any[][] = [];
    for (const c of comps) {
      const where = positional ? 'joint component'
        : 'joint kwarg "' + c.name + '"';
      const got = jointComponent(c.ir, scopes, where, (c.ir && c.ir.loc) || expr.loc);
      if (got == null) {
        return T.failed(positional ? 'joint bad component' : 'joint bad kwarg');
      }
      if (got.failed) return T.failed('joint cascade');
      domains.push(got.domain);
      perComponentInputs.push(got.inputs);
    }
    const inputs = unionKernelInputs(perComponentInputs);
    let variate: any;
    if (positional) {
      const spec = SC.catShape(domains);
      if (spec == null) {
        diagnostics.push({
          severity: 'error',
          message: 'joint: positional components must be all scalar, all vector, '
            + 'or all record measures with distinct variate names — mixing shape '
            + 'classes is not permitted (spec §06); use the keyword form '
            + 'joint(a = …, b = …) to name components',
          loc: expr.loc,
        });
        return T.failed('joint mixed shape classes');
      }
      variate = SC.typeOfShape(spec);
    } else {
      const out: Record<string, any> = {};
      for (let i = 0; i < comps.length; i++) out[comps[i].name] = domains[i];
      variate = T.record(out);
    }
    return inputs.length === 0
      ? T.measure(variate)
      : { ...T.kernelType(inputs, T.measure(variate)), orderedInputs: false };
  }

  /**
   * fchain(f1, f2, ..., fN) — deterministic function composition per
   * spec §04. Result type is the composed funcType, computed by the
   * shared `inferChainComposition` helper (engine-concepts §19).
   *
   * Per-step requirement: each arg's inferred type must be `funcType`.
   * Non-function step types surface as a step-anchored diagnostic
   * from the helper.
   */
  function inferFchain(expr: any, scopes: any): any {
    const args = expr.args || [];
    if (args.length === 0) {
      diagnostics.push({
        severity: 'error',
        message: 'fchain requires ≥ 1 function arg (spec §04 forbids nullary callables)',
        loc: expr.loc,
      });
      return T.failed('fchain nullary');
    }
    const steps: any[] = [];
    for (const a of args) {
      // Refs carry a name; we pass it through for diagnostic clarity.
      const name = (a && a.kind === 'ref' && a.ns === 'self') ? a.name : undefined;
      steps.push({ type: inferExpr(a, scopes), loc: a && a.loc, name });
    }
    const densityPrims = require('./density-prims.ts');
    const r = densityPrims.inferChainComposition(steps, 'func');
    for (const d of r.diagnostics) diagnostics.push(d);
    return r.resultType;
  }

  /**
   * jointchain / kchain — dependent composition (spec §06 line
   * 192-266; engine-concepts §19). Lowering surfaces:
   *
   *   - Positional `jointchain(M, K1, K2)` → `args: [...]`
   *   - Keyword    `jointchain(name1 = M, name2 = K)` → `fields:
   *                  [{name, value}, ...]` (labels preserved for the
   *                  retained record shape).
   *
   * Routes through `inferChainComposition` with mode='kchain-marginal'
   * (kchain) or 'jointchain-retain' (jointchain). Result-kind dispatch
   * happens inside the helper: kernel-first → kernelType with residual
   * inputs; closed-first → measureType (the spec §06 kernel↔measure
   * collapse at residual-empty falls out without a special case).
   */
  function inferJointchain(expr: any, scopes: any,
      mode: 'kchain-marginal' | 'jointchain-retain'): any {
    let comps: any[];
    let labels: string[] | null = null;
    if (Array.isArray(expr.fields) && expr.fields.length > 0) {
      labels = expr.fields.map((f: any) => f.name);
      comps  = expr.fields.map((f: any) => f.value);
    } else {
      comps = expr.args || [];
    }
    const opName = (mode === 'kchain-marginal') ? 'kchain' : 'jointchain';
    if (comps.length < 2) {
      diagnostics.push({
        severity: 'error',
        message: opName + ' requires ≥ 2 components (spec §06 line 192-266)',
        loc: expr.loc,
      });
      return T.failed(opName + ' arity');
    }
    const steps: any[] = [];
    const declaredInputs: any[] = [];
    for (const a of comps) {
      const name = (a && a.kind === 'ref' && a.ns === 'self') ? a.name : undefined;
      steps.push({ type: inferExpr(a, scopes), loc: a && a.loc, name });
      declaredInputs.push(_declaredBoundaryInputTypes(a));
    }
    const densityPrims = require('./density-prims.ts');
    const r = densityPrims.inferChainComposition(steps, mode,
      { labels, declaredInputs });
    for (const d of r.diagnostics) diagnostics.push(d);
    if (r.diagnostics.length === 0 && r.boundaryTypes) {
      checkChainStepBodies(comps, steps, r.boundaryTypes, scopes, opName);
    }
    return r.resultType;
  }

  // Re-check each chain step's body against the type the chain actually
  // feeds it. A step written as a lambda or an `fn`-style reification
  // declares no input types, so its params infer as `any` at the
  // definition site and its body type-checks against nothing. That is
  // how a third kchain step spelled `b -> Normal(mu = b, sigma = 1)`
  // used to pass: the chain feeds it the whole `[a, b]` pair (spec §06
  // dependent composition lowers `kchain(M, K1, K2)` to `c ~ K2([a, b])`),
  // `mu` received a 2-vector, and the sampler produced NaN with no
  // diagnostic. Binding the params to the fed type and re-inferring the
  // body puts the located `Normal: kwarg "mu" expects real` error back.
  //
  // Same mechanism as the polymorphic-at-call-site re-inference in
  // `inferUserCall`: build a scope of param name → actual type, then
  // report new errors at the chain's use of the step. Drop definition-site
  // duplicates before moving the remaining errors to the application.
  function checkChainStepBodies(comps: any[], steps: any[],
      boundaryTypes: any[], scopes: any, opName: string) {
    for (let i = 1; i < comps.length; i++) {
      const fed = boundaryTypes[i];
      if (fed == null || fed.kind === 'deferred' || fed.kind === 'any') continue;
      // The input list also preserves the defining module through exported aliases.
      const { inputs } = steps[i].type;
      const definition = kernelBodies.get(inputs)?.find(k => k.type.inputs === inputs);
      const ir = definition?.rhs ?? _reifiedStepIR(comps[i]);
      if (ir == null) continue;
      const params = ir.params || [];
      const paramKwargs = ir.paramKwargs || [];
      // Only an UNDECLARED boundary is re-checked. A step that declares
      // its input types (`functionof(body, theta = theta)`) already had
      // its body checked against them, and the boundary matcher above
      // has confirmed the fed type unifies with the declaration.
      const declared = params.some((p: any, j: number) => {
        const kw = paramKwargs[j];
        return !!(kw && ir.kwargs && ir.kwargs[kw]);
      });
      if (declared) continue;
      const scope = _chainStepScope(params, paramKwargs, fed, ir.orderedInputs, steps[0].type.inputs);
      if (scope == null) continue;
      const before = diagnostics.length;
      inferCallBody(ir.body, definition?.module ?? loweredModule, scope, steps[i].loc, scopes);
      _dropDuplicateDiagnostics(before);
      // A step at index ≥ 2 is fed the CAT of two or more left variates, so
      // "expects real, got array of real" here is almost always a step that
      // meant the previous state alone. Name the construct that means that,
      // or the reader sees only a shape mismatch they did not write.
      if (i >= 2) _appendPrevOnlyHint(before, opName, i);
      // Keep each check's refusal policy. Only its application owns the error.
      for (let k = before; k < diagnostics.length; k++) diagnostics[k].loc = steps[i].loc;
      _dropDuplicateDiagnostics(before);
    }
  }

  /** Append the `markovchain` route to every diagnostic the body re-check
   *  just added. §06 gives `jointchain`/`kchain` the cat feed
   *  (`c ~ K3([a, b])`) and gives `markovchain(kernel, init, n)` the
   *  prev-only feed, so a prev-only step in a chain is a wrong-construct
   *  error, not just a wrong-shape one. */
  function _appendPrevOnlyHint(before: number, opName: string, i: number) {
    for (let k = before; k < diagnostics.length; k++) {
      diagnostics[k].message += ' — ' + opName + ' feeds step ' + i
        + ' the `cat` of every variate to its left (spec §06 dependent '
        + 'composition: `c ~ K3([a, b])`). A step that means the PREVIOUS '
        + 'state alone is `markovchain(kernel, init, n)`';
    }
  }

  /** A step's params bound to the type the chain feeds it, or null when the
   *  fed type does not bind — in which case the boundary matcher has already
   *  reported it and there is nothing to re-check. Same split as the matcher:
   *  an interface admitting one positional input takes the whole result;
   *  otherwise records bind by field name (spec §04/§06). */
  function _chainStepScope(params: any[], paramKwargs: any[], fed: any, orderedInputs: any, first: any[] = []) {
    const scope = new Map<string, any>();
    // §04 additional arguments prevent auto-splatting even when the record
    // fields happen to match the step's parameters.
    if (first.length > 1) {
      scope.set(params[0], fed);
      for (let j = 1; j < first.length; j++) scope.set(params[j], first[j].type);
      return scope;
    }
    if (T.acceptsPositional({ params, orderedInputs }, 1)) {
      scope.set(params[0], fed);
      return scope;
    }
    // Both guards below hold the invariant the boundary matcher establishes —
    // a multi-input boundary needs a record whose field names are exactly this
    // step's input names. Returning null rather than trusting it keeps a change
    // to either rule degrading to a skipped re-check instead of reading
    // `fields` off a non-record.
    if (fed.kind !== 'record') return null;
    for (let j = 0; j < params.length; j++) {
      const name = paramKwargs[j] || params[j];
      if (!Object.prototype.hasOwnProperty.call(fed.fields, name)) return null;
      scope.set(params[j], fed.fields[name]);
    }
    return scope;
  }

  /** The type each of a chain step's boundary inputs DECLARES, by input name,
   *  or null when the step declares none.
   *
   *  Identifier boundaries in `paramSources` declare the type of their
   *  module node. Preserve that declaration when checking the `cat` of
   *  upstream variates that §06 dependent composition feeds to this step.
   *
   *  These types are advisory: the boundary walk applies them to structured
   *  fed values, and never writes them back onto the step's node.
   *  See `_applyDeclaredInputTypes` in density-prims for the gate. */
  function _declaredBoundaryInputTypes(comp: any): Map<string, any> | null {
    const ir = _reifiedStepIR(comp);
    if (!ir || !Array.isArray(ir.params) || !Array.isArray(ir.paramSources)) return null;
    const out = new Map<string, any>();
    for (let j = 0; j < ir.paramSources.length; j++) {
      const src = ir.paramSources[j];
      // A placeholder param lives in `%local` and names no module node, so it
      // declares nothing — the body re-check covers that spelling.
      if (!src || src.kind !== 'binding') continue;
      const t = _bindingValueType(src.name);
      if (t == null) continue;
      // paramKwargs carries the SURFACE name, which is the input name
      // `inferReification` published; key on it rather than on position.
      out.set(ir.paramKwargs[j], t);
    }
    return out.size > 0 ? out : null;
  }

  /** A module binding's type when it is a CONCRETE value type, else null. A
   *  non-value boundary is already the `functionof boundary must be a value`
   *  error at the definition site, and `any` / `deferred` constrain nothing,
   *  so neither is worth carrying to the chain boundary. */
  function _bindingValueType(name: any): any {
    // `inferBinding` is total — an unknown name types `failed`, which is not a
    // value — so this needs no existence guard of its own.
    const t = inferBinding(name);
    if (!T.isValue(t) || t.kind === 'any' || t.kind === 'deferred') return null;
    return t;
  }

  /** The `functionof` IR of a chain step written inline or bound to a
   *  name, or null when the step is anything else (a measure, a builtin
   *  call, a cross-module ref). `kernelof` and lambdas both lower to
   *  `functionof` before this pass runs. */
  function _reifiedStepIR(comp: any): any {
    if (!comp) return null;
    if (comp.kind === 'call' && comp.op === 'functionof' && comp.body) return comp;
    if (comp.kind === 'ref' && comp.ns === 'self') {
      const b = loweredModule.bindings.get(comp.name);
      const rhs = b && b.rhs;
      if (rhs && rhs.kind === 'call' && rhs.op === 'functionof' && rhs.body) {
        return rhs;
      }
    }
    return null;
  }

  /** Drop diagnostics added since `before` that repeat one already
   *  present — the re-inference walks a body the definition-site pass
   *  walked too, so its unrelated errors would otherwise double up. */
  function _dropDuplicateDiagnostics(before: number) {
    if (diagnostics.length <= before) return;
    const key = (d: any) => d.severity + '\0' + d.message + '\0'
      + JSON.stringify(d.loc || null);
    const seen = new Set<string>();
    for (let i = 0; i < before; i++) seen.add(key(diagnostics[i]));
    const kept = diagnostics.slice(before).filter((d: any) => {
      const k = key(d);
      if (seen.has(k)) return false;
      seen.add(k);
      return true;
    });
    diagnostics.length = before;
    for (const d of kept) diagnostics.push(d);
  }

  function inferTuple(expr: any, scopes: any) {
    const args = expr.args || [];
    return T.tuple(args.map((a: any) => inferExpr(a, scopes)));
  }

  // Lebesgue(support = S) / Counting(support = S). The support
  // is a set expression whose value-type drives the result's measure-domain
  // (cartpow → array, cartprod → record/tuple, stdsimplex/ordered/zerosum →
  // array<real,n>).
  // Falls back to the default scalar when the support shape can't be
  // statically resolved (e.g. the support is itself a binding ref).
  function inferReferenceMeasure(expr: any, scopes: any, defaultElem: any) {
    const args   = expr.args || [];
    const kwargs = expr.kwargs || {};
    let support = null;
    // Spec §06 form is `Lebesgue(support = S)`, but keep accepting a
    // single positional support per the calling-convention rule.
    if ('support' in kwargs)        support = kwargs.support;
    else if (args.length === 1)     support = args[0];
    if (!support) return T.measure(defaultElem);
    const supportType = inferExpr(support, scopes);
    if (supportType.kind === 'record' || supportType.kind === 'table') {
      const message = expr.op + ': support must be a set, got ' + T.show(supportType);
      diagnostics.push({ severity: 'error', message, loc: support.loc || expr.loc });
      return T.failed(message);
    }
    const t = setValueType(support, scopes);
    return T.measure(t || defaultElem);
  }

  // truncate(M, S) — spec §06: "restricts the support of measure `M` to the set
  // `S`: ν(A) = M(A ∩ S)". That intersection is only meaningful when `S` lives
  // in the same space as `M`'s variate. A region whose members have a DIFFERENT
  // structural kind (a scalar measure against a set of vectors, say) intersects
  // `M`'s space nowhere, so ν is the zero measure and a downstream `normalize`
  // is undefined — §06 gives no meaning to the spelling.
  //
  // §06 states the measure-theoretic definition and no typing rule, so the
  // diagnostic is derived from the maths rather than quoted. It is deliberately
  // conservative in the house style of the §08 domain-contract checks below:
  // it fires only when BOTH sides resolve to a concrete structural kind and
  // those kinds differ. An unresolved region, an `any`/`deferred` domain, or a
  // same-kind mismatch (a 2-vector region on a 3-vector measure) all pass here
  // — the first two are not proven wrong, and the last is left to the
  // classifiers that already read dimensions.
  //
  // Without this, `truncate(Normal(0,1), cartprod(interval(0,2)))` typed
  // silently as `measure<real>` and then died in the materialiser with an
  // unlocated "no derivation for '<binding>'" naming the wrong binding.
  // The mass and valueset passes re-infer an inner node, so a nested spelling
  // (`normalize(truncate(…))`) reaches inferTruncate more than once. Report the
  // mismatch on each node at most once.
  const truncateKindReported = new WeakSet<any>();

  function inferTruncate(expr: any, scopes: any): any {
    const args = expr.args || [];
    if (args.length !== 2) return arityError('truncate', 2, args.length, expr.loc);
    const baseT: any = inferExpr(args[0], scopes);
    if (baseT && baseT.kind === 'failed') return T.failed('truncate cascade');
    const regionElem: any = setValueType(args[1], scopes);
    const kindOf = (t: any) => (t && (t.kind === 'scalar' || t.kind === 'array'
      || t.kind === 'record') ? t.kind : null);
    const domainKind = baseT && baseT.kind === 'measure' ? kindOf(baseT.domain) : null;
    const regionKind = kindOf(regionElem);
    if (domainKind && regionKind && domainKind !== regionKind) {
      if (truncateKindReported.has(expr)) {
        return T.failed('truncate region/variate kind mismatch');
      }
      truncateKindReported.add(expr);
      diagnostics.push({
        severity: 'error',
        message: 'truncate(M, S): the region S is a set of ' + regionKind
          + ' values but M has a ' + domainKind + ' variate ('
          + T.show(baseT.domain) + ' vs ' + T.show(regionElem) + '). Spec §06 '
          + 'defines truncate as ν(A) = M(A ∩ S), which is the zero measure '
          + 'when S lies outside M\'s space. Note that a one-component '
          + 'positional cartprod over a scalar set is a set of LENGTH-1 '
          + 'VECTORS (spec §03 with the §07 cat rule) — write the bare set '
          + 'for a scalar variate.',
        loc: expr.loc,
      });
      return T.failed('truncate region/variate kind mismatch');
    }
    return baseT && baseT.kind === 'measure' ? baseT : T.measure(T.deferred());
  }

  function inferGetField(expr: any, scopes: any): any {
    const args = expr.args || [];
    if (args.length !== 2) {
      return arityError('get_field', 2, args.length, expr.loc);
    }
    const recT: any = inferExpr(args[0], scopes);
    if (recT && recT.kind === 'failed') return T.failed('get_field cascade');
    // Tables and records share the dot-access shape `r.col` (spec §03):
    // column access on a table returns the column AS A VECTOR (array of
    // the column-element type and length nrows); field access on a
    // record returns the field value directly.
    if (recT && recT.kind === 'table' && recT.columns) {
      const nameIR = args[1];
      if (!nameIR || nameIR.kind !== 'lit' || typeof nameIR.value !== 'string') {
        return T.failed('get_field name must be a literal string');
      }
      if (!(nameIR.value in recT.columns)) {
        diagnostics.push({
          severity: 'error',
          message: `get_field: '${nameIR.value}' is not a column of ${T.show(recT)}`,
          loc: expr.loc,
        });
        return T.failed('get_field unknown column');
      }
      // A table-valued column accesses as the sub-table itself; a vector
      // column accesses as a vector of its element type (spec §03).
      const colT = recT.columns[nameIR.value];
      return (colT && colT.kind === 'table') ? colT : T.array(1, [recT.nrows], colT);
    }
    // `any` / `deferred` recipients (common in user-fn bodies where
    // the param's type isn't pinned at definition — the param defaults
    // to `any` until B5's polymorphic-at-call-site re-infers the body
    // with the actual call-site type) flow through as deferred result.
    // This lets `row -> row.col` body-infer without a spurious error
    // when row's type is unknown statically.
    if (recT && (recT.kind === 'any' || recT.kind === 'deferred')) {
      return T.deferred();
    }
    if (!recT || recT.kind !== 'record' || !recT.fields) {
      diagnostics.push({
        severity: 'error',
        message: 'get_field expects a record-typed expression; got ' + T.show(recT),
        loc: args[0].loc || expr.loc,
      });
      return T.failed('get_field bad arg');
    }
    const nameIR = args[1];
    if (!nameIR || nameIR.kind !== 'lit' || typeof nameIR.value !== 'string') {
      return T.failed('get_field name must be a literal string');
    }
    if (!(nameIR.value in recT.fields)) {
      diagnostics.push({
        severity: 'error',
        message: `get_field: '${nameIR.value}' is not a field of ${T.show(recT)}`,
        loc: expr.loc,
      });
      return T.failed('get_field unknown field');
    }
    return recT.fields[nameIR.value];
  }

  // `oneBased` distinguishes the two callers that share this inferrer:
  //   - the engine-internal `tuple_get` op (multi-LHS decomposition) carries
  //     a 0-BASED slot — call with oneBased=false (the default);
  //   - surface `t[i]` lowers to `get(t, i)` with a 1-BASED index (spec §04)
  //     and is redirected here from `inferGet` with oneBased=true.
  // The runtime mirrors this: `tuple_get` indexes the JS array directly
  // (0-based) while `get` on a tuple subtracts one (1-based). Conflating the
  // two silently shifted heterogeneous/nested tuple element types by one.
  function inferTupleGet(expr: any, scopes: any, oneBased: boolean = false): any {
    const args = expr.args || [];
    if (args.length !== 2) {
      return arityError('tuple_get', 2, args.length, expr.loc);
    }
    const tupleT: any = inferExpr(args[0], scopes);
    if (tupleT && tupleT.kind === 'failed') return T.failed('tuple_get cascade');
    if (!tupleT || tupleT.kind !== 'tuple') {
      diagnostics.push({
        severity: 'error',
        message: 'tuple_get expects a tuple-typed expression; got ' + T.show(tupleT),
        loc: args[0].loc || expr.loc,
      });
      return T.failed('tuple_get bad arg');
    }
    // Slot must be a literal int — the lowering pass always emits one.
    const slotIR = args[1];
    if (!slotIR || slotIR.kind !== 'lit' || typeof slotIR.value !== 'number') {
      return T.failed('tuple_get slot must be a literal index');
    }
    const raw = slotIR.value | 0;          // as written (1-based for `get`)
    const i = oneBased ? raw - 1 : raw;     // resolved 0-based array index
    if (i < 0 || i >= tupleT.elems.length) {
      diagnostics.push({
        severity: 'error',
        message: `tuple index ${raw} out of range for ${T.show(tupleT)}`,
        loc: expr.loc,
      });
      return T.failed('tuple_get out of range');
    }
    return tupleT.elems[i];
  }

  // -------------------------------------------------------------------
  // get / get0: array & record element / subset / slice access
  // -------------------------------------------------------------------
  //
  // Shape-precise inference for the array case. For each selector
  // position k we know exactly how it affects the result:
  //
  //   {const all}            — keeps dim k                (shape[k] kept)
  //   {const only}           — drops dim k; STATIC ERROR
  //                            if shape[k] is known and ≠ 1
  //   {axis name}            — drops dim k                (axis env at runtime)
  //   {lit number}           — drops dim k
  //   {call vector …}        — subset selection: keeps dim k with
  //                            new length = args.length
  //   unresolved selector    — rank depends on scalar vs index array
  //
  // Unselected tail dims (when k < rank) are kept verbatim.
  //
  // The container type may be array, record, tuple, or unknown
  // (deferred / any). The array branch is the only one that performs
  // shape inference today; the others either redirect (record →
  // inferGetField shape, tuple → inferTupleGet shape) or fall back
  // to deferred. This keeps the function focused on the singleton-
  // axis static check that motivated it without expanding the
  // typeinfer surface across all container kinds.

  function inferGet(expr: any, scopes: any) {
    const args = expr.args || [];
    if (args.length < 2) {
      return arityError(expr.op, '≥ 2', args.length, expr.loc);
    }
    const containerT: any = inferExpr(args[0], scopes);
    if (containerT && containerT.kind === 'failed') return T.failed('get cascade');
    if (isGuess(containerT)) return T.deferred();

    // Tuple integer-index: redirect to tuple_get's existing inferrer.
    // `get` (surface `t[i]`) is 1-based (spec §04/§07); `get0` is the
    // zero-based variant (spec §07 "get0 = zero-based variant of get"), so
    // resolve the slot base off the op — mirrors the runtime's
    // `oneBased = (op === 'get')` in sampler.evaluateCall. (Hardcoding 1-based
    // here rejected `get0(t, 0)` — the determiniser's `(value, rngstate)`
    // sample-tuple projection — as out-of-range.)
    if (containerT && containerT.kind === 'tuple'
        && args.length === 2
        && args[1].kind === 'lit'
        && typeof args[1].value === 'number') {
      return inferTupleGet(expr, scopes, expr.op === 'get');
    }

    // Record single-field access: redirect to get_field's shape rule.
    // Subset selection (array of strings) → deferred for v0.1.
    if (containerT && containerT.kind === 'record') {
      if (args.length === 2 && args[1].kind === 'lit'
          && typeof args[1].value === 'string') {
        return inferGetField(expr, scopes);
      }
      return T.deferred();
    }

    // Table access (spec §03):
    //   - get(t, i) (integer literal/integer expr) → record per row.
    //   - get(t, all) (whole row axis) → array of the row record, length nrows.
    //   - get(t, "col") → array of column-element type, length = nrows.
    //   - get(t, ["c1","c2"]) → table sub-selection (deferred for v0.1).
    if (containerT && containerT.kind === 'table') {
      if (args.length === 2 && args[1].kind === 'lit'
          && typeof args[1].value === 'string') {
        // Column access — same shape as get_field.
        return inferGetField(expr, scopes);
      }
      if (args.length === 2 && args[1].kind === 'lit'
          && typeof args[1].value === 'number') {
        // Row access — a record over the column names (table columns
        // become nested records; spec §03).
        return T.rowRecordType(containerT);
      }
      if (args.length === 2 && args[1].kind === 'const' && args[1].name === 'all') {
        // Whole row axis (`t[:]`) → array of the row record, length = nrows
        // (the runtime returns exactly this; sampler get(t, all)).
        return T.array(1, [containerT.nrows], T.rowRecordType(containerT));
      }
      if (args.length === 2) {
        // Row access via expression (axis or computed int). Conservative:
        // a row is a record over the table's columns.
        const selT: any = inferExpr(args[1], scopes);
        if (selT && selT.kind === 'scalar' && selT.prim === 'integer') {
          return T.rowRecordType(containerT);
        }
      }
      return T.deferred();
    }

    if (containerT && containerT.kind === 'array') {
      // Nested arrays (`[[1,2],[3,4]]` lowers to vector(vector(…))) carry
      // a rank-1 outer with an array-typed elem; for indexing purposes
      // multi-index access follows `A[i, j] ≡ A[i][j]`. Flatten the axis
      // lengths for selector validation, but preserve nested result types.
      const flat = _flattenArrayType(containerT);
      const rank = flat.rank;
      const shape = flat.shape;
      const sels = args.slice(1);
      if (sels.length > rank) {
        diagnostics.push({
          severity: 'error',
          message: `${expr.op}: too many selectors (${sels.length}) `
            + `for rank-${rank} array`,
          loc: expr.loc,
        });
        return T.failed('get over-selected');
      }
      const selectedShape: any[] = new Array(rank).fill(null);
      let unknownAxes = 0;
      for (let k = 0; k < sels.length; k++) {
        const sel = sels[k];
        if (sel && sel.kind !== 'const' && sel.kind !== 'axis') {
          const selT: any = inferExpr(sel, scopes);
          if (isGuess(selT)) {
            unknownAxes++;
            continue;
          }
          if (_isRealTyped(selT, true)) {
            return realIndexError(expr, k, sel, selT);
          }
        }
        const dim = shape[k];
        if (sel && sel.kind === 'const' && sel.name === 'all') {
          selectedShape[k] = dim;                    // keep dim
          continue;
        }
        if (sel && sel.kind === 'const' && sel.name === 'only') {
          // Static singleton-axis check: when the dim's length is
          // statically known and ≠ 1, this is a static error per
          // spec §07 "Singleton-axis indexing with `only`".
          if (typeof dim === 'number' && dim !== 1) {
            diagnostics.push({
              severity: 'error',
              message: `${expr.op}: 'only' selector requires the indexed `
                + `axis to have length 1, got length ${dim}`,
              loc: sel.loc || expr.loc,
            });
            return T.failed('only on non-singleton');
          }
          continue;                                   // drop dim
        }
        if (sel && sel.kind === 'axis') {
          continue;                                   // drop dim (axis env at runtime)
        }
        if (sel && sel.kind === 'lit' && typeof sel.value === 'number') {
          continue;                                   // drop dim (integer index)
        }
        if (sel && sel.kind === 'call' && sel.op === 'vector') {
          // Subset selection — new dim length = number of vector args
          // (or %dynamic if the args list is variadic at runtime).
          selectedShape[k] = Array.isArray(sel.args) ? sel.args.length : '%dynamic';
          continue;
        }
        // Array-valued selector (array-of-indices subset selection / gather,
        // spec §07): `A[idx]` where `idx` is any rank-1 integer array — a
        // named binding (`theta[person]`), an `indicesof`, etc. The result
        // dim length is the INDEX array's length, not the indexed array's.
        // Without this the dim was dropped with no length, so a gather whose
        // index is a ref (not an inline `[...]`) lost its axis — and an
        // expression of two such gathers (`theta[person] .- b[item]`, no
        // literal-length operand to anchor it) inferred a %dynamic broadcast
        // axis, mis-sizing the downstream density variate footprint.
        {
          const selT: any = inferExpr(sel, scopes);
          if (selT && selT.kind === 'array' && Array.isArray(selT.shape)
              && selT.shape.length === 1) {
            selectedShape[k] = selT.shape[0];
            continue;
          }
        }
      }
      // Tail dims that weren't selected stay verbatim.
      for (let k = sels.length; k < rank; k++) selectedShape[k] = shape[k];
      // §03: an array element can itself be an array, not an implicit matrix.
      // Rebuild each surviving array layer after dropping selected axes.
      let axis = 0;
      function selectedType(t: any): any {
        if (t.kind !== 'array') return t;
        const dims = selectedShape.slice(axis, axis + t.rank).filter(d => d !== null);
        axis += t.rank;
        const elem = selectedType(t.elem);
        return dims.length ? T.array(dims.length, dims, elem) : elem;
      }
      if (!unknownAxes) return selectedType(containerT);
      if (flat.elem?.kind !== 'scalar') return T.deferred();
      // §07 get/scatter: a scalar index drops one axis and an index
      // array keeps it. Every unresolved selector can do either.
      const minRank = selectedShape.filter(d => d !== null).length;
      return { ...T.deferred(), minRank, maxRank: minRank + unknownAxes };
    }

    // Deferred / any / tvector / measure — no shape inference yet.
    return T.deferred();
  }

  // scatter / scatter0 (spec §07 "Field and element access"): the transpose of
  // get. The result has shape `size` and the element type of `values`; each
  // selector is an integer index, a rank-1 integer index array, `all` or
  // `only`, and `values` has one axis per index array or `all`, in selector order.
  function inferScatter(expr: any, scopes: any) {
    const op = expr.op;
    const args = expr.args || [];
    if (args.length < 3) return arityError(op, '≥ 3', args.length, expr.loc);
    const base = op === 'scatter0' ? 0 : 1;
    const fail = (message: string, loc: any) => {
      diagnostics.push({ severity: 'error', message: op + ': ' + message, loc: loc || expr.loc });
      return T.failed(op + ' refused');
    };
    const sizeIR = args[1];
    const sizeT: any = inferExpr(sizeIR, scopes);
    if (sizeT?.kind === 'failed') return T.failed(op + ' cascade');
    // Read a literal or fixed size whole, so a non-positive axis is refused
    // (resolveIntegerVectorShape folds only non-negative sizes).
    let sizeValues: any[] | null = null;
    const lit = literalIntFromIR(sizeIR);
    if (lit != null) sizeValues = [lit];
    else if (sizeIR?.kind === 'call' && sizeIR.op === 'vector' && Array.isArray(sizeIR.args)) {
      const items = sizeIR.args.map(literalIntFromIR);
      if (items.every((x: any) => x != null)) sizeValues = items;
    }
    if (!sizeValues && resolveFixed) {
      const v: any = resolveFixed(sizeIR);
      if (typeof v === 'number') sizeValues = [v];
      else if (v && Array.isArray(v.shape) && v.shape.length === 1 && v.data) sizeValues = Array.from(v.data);
    }
    if (sizeValues?.some((n: any) => !(n >= 1))) {
      return fail('`size` must be a positive integer or a vector of positive integers, got '
        + (sizeT?.kind === 'scalar' ? String(sizeValues[0]) : '[' + sizeValues.join(', ') + ']'), sizeIR.loc);
    }
    const dims: any[] | null = sizeValues
      ? sizeValues.map(Number) : resolveIntegerVectorShape(sizeIR);
    const rank: number | null = dims ? dims.length
      : sizeT?.kind === 'scalar' && sizeT.prim === 'integer' ? 1
      : sizeT?.kind === 'array' && sizeT.rank === 1 && typeof sizeT.shape[0] === 'number' ? sizeT.shape[0]
      : null;
    const sels = args.slice(2);
    if (rank != null && sels.length !== rank) {
      return fail('expects one selector per result axis (' + rank + '), got ' + sels.length, expr.loc);
    }
    const literalIndex = (ir: any, k: number): any => {
      const i = literalIntFromIR(ir);
      const dim = dims ? dims[k] : null;
      if (i == null || typeof dim !== 'number' || (i >= base && i < dim + base)) return null;
      return fail('index ' + i + ' out of range [' + base + ', ' + (dim - 1 + base) + '] for result axis '
        + (k + 1), ir.loc);
    };
    const kept: any[] = [];
    let keptKnown = true;
    for (let k = 0; k < sels.length; k++) {
      const sel = sels[k];
      const dim = dims ? dims[k] : '%dynamic';
      if (sel.kind === 'const' && sel.name === 'all') { kept.push(dim); continue; }
      if (sel.kind === 'const' && sel.name === 'only') {
        if (typeof dim === 'number' && dim !== 1) {
          return fail("'only' selector requires the result axis to have length 1, got length " + dim, sel.loc);
        }
        continue;
      }
      const selT: any = inferExpr(sel, scopes);
      if (selT?.kind === 'failed') return T.failed(op + ' cascade');
      if (_isRealTyped(selT, true)) {
        return realIndexError(expr, k, sel, selT);
      }
      if (selT?.kind === 'scalar' && selT.prim === 'integer') {
        const refused = literalIndex(sel, k);
        if (refused) return refused;
        continue;
      }
      if (selT?.kind === 'array' && selT.rank === 1 && selT.elem?.kind === 'scalar'
          && selT.elem.prim === 'integer') {
        if (sel.kind === 'call' && sel.op === 'vector') {
          for (const item of sel.args || []) {
            const refused = literalIndex(item, k);
            if (refused) return refused;
          }
        }
        kept.push(selT.shape[0]);
        continue;
      }
      if (selT?.kind === 'array') {
        return fail('index array ' + (k + 1) + ' must have one axis of integers, got ' + T.show(selT), sel.loc);
      }
      if (selT?.kind === 'scalar' || selT?.kind === 'record' || selT?.kind === 'tuple') {
        return fail('selector ' + (k + 1) + ' must be an integer, an integer vector, `all` or `only`, got '
          + T.show(selT), sel.loc);
      }
      keptKnown = false;
    }
    const valuesT: any = inferExpr(args[0], scopes);
    if (valuesT?.kind === 'failed') return T.failed(op + ' cascade');
    const cell = valuesT?.kind === 'array' ? _flattenArrayType(valuesT).elem : valuesT;
    if (cell?.kind === 'scalar' && cell.prim === 'boolean') {
      return fail('`values` must be numeric, got ' + T.show(valuesT), args[0].loc);
    }
    if (keptKnown && valuesT && (valuesT.kind === 'scalar' || valuesT.kind === 'array')) {
      const expected = '[' + kept.join(', ') + ']';
      if (!kept.length && valuesT.kind === 'array') {
        return fail('`values` must be a scalar when every selector is a single index, got '
          + T.show(valuesT), args[0].loc);
      }
      if (kept.length && valuesT.kind === 'scalar') {
        return fail('`values` must be an array of shape ' + expected + ', got ' + T.show(valuesT), args[0].loc);
      }
      if (valuesT.kind === 'array' && valuesT.elem?.kind === 'array') {
        return fail('`values` is a vector of vectors (spec §03), not an array with one axis per selected '
          + 'axis; wrap it with `rowstack(...)`', args[0].loc);
      }
      if (valuesT.kind === 'array' && (valuesT.rank !== kept.length
          || kept.some((n, i) => typeof n === 'number' && typeof valuesT.shape[i] === 'number'
            && n !== valuesT.shape[i]))) {
        return fail('`values` must have shape ' + expected + ', got ' + T.show(valuesT), args[0].loc);
      }
    }
    // A polymorphic wrapper only reveals the element type at the call site.
    const elem = cell?.kind === 'scalar' ? cell : T.any();
    if (dims) return T.array(dims.length, dims, elem);
    if (rank != null) return T.array(rank, new Array(rank).fill('%dynamic'), elem);
    return T.deferred();
  }

  // Flatten nested array types for INDEX-DEPTH resolution only:
  // `array(1, [m], array(1, [n], T))` looks like
  // `array(2, [m, n], T)` for the purpose of `inferGet`'s multi-d
  // indexing sugar (spec §05/§07: `A[i, j]` ≡ `A[i][j]` is defined
  // on both flat arrays and arrays of arrays). The flattening here
  // is ONLY for resolving the element type after N selectors and
  // discovering axis lengths in aggregate bodies — it does NOT
  // collapse the spec §03 semantic distinction between a flat matrix
  // and a vector-of-vectors at any other site.
  //
  // Callers that care about the spec-§03 distinction (matrix-input
  // signature unification, metricsum's "arrays of scalars"
  // Expression restrictions, the runtime requireMatrix guard) must
  // inspect the ORIGINAL un-flattened type, not the result of this
  // helper. See e.g. `inferMetricsum` which checks `metricT.elem`
  // directly for the strict scalar-element invariant.
  function _flattenArrayType(t: any): any {
    if (!t || t.kind !== 'array') return t;
    const dims: any[] = [...t.shape];
    let elem: any = t.elem;
    while (elem && elem.kind === 'array') {
      for (const d of elem.shape) dims.push(d);
      elem = elem.elem;
    }
    return { kind: 'array', rank: dims.length, shape: dims, elem };
  }

  // -------------------------------------------------------------------
  // aggregate(f_reduction, output_axes, expr) — spec §04 §sec:aggregate
  // -------------------------------------------------------------------
  //
  // Shape inference: the output's rank = output_axes.length; each
  // axis's length comes from the first get/get0 indexing position in
  // `expr` where the container's shape is statically known. When any
  // axis length is unknown, fall back to '%dynamic' for that
  // dimension (the rank stays known).
  //
  // Element type: the result type of `expr`. For the standard
  // arithmetic-on-reals case this is REAL; for richer cases it
  // follows whatever the body's inferred type is. Every eligible
  // reduction is scalar-in / scalar-out, so the body's element type
  // passes through unchanged — except for the three whose result type
  // is fixed by the reduction rather than the body (`median`, `lany`,
  // `lall`), which `inferAggregate` overrides.

  // Shared core for `aggregate` and `metricsum` shape inference. Both
  // ops carry the same `(axes_vector, body)` shape (modulo the first arg
  // — reducer ref for aggregate, metric ref for metricsum — neither of
  // which affects output shape or element type). The function returns
  // `{ axisNames, lengths, elemT }` on success or `null` to signal a
  // deferred / non-canonical IR shape. Callers add op-specific side
  // effects (aggregate's `aggregateShape.annotate` for the runtime
  // broadcast-reduce evaluator; metricsum has none — its IR gets rewritten
  // to a fresh aggregate at lift time which gets annotated lazily by
  // `aggregateShape.getCanonical`).
  //
  // Per-axis lengths come from get/get0 indexings in the body whose
  // container's shape is statically known. A repeated axis label (e.g.
  // `A[.i, .i]` — the diagonal/trace) binds ONE length across every index
  // position per spec §04 line 853; a statically-known mismatch is a hard
  // diagnostic here (formerly first-seen-wins, which then silently read
  // out of bounds at runtime). A `%dynamic` occurrence upgrades to a later
  // concrete length. Variance markers on body axes (only legal inside
  // metricsum) don't affect length discovery — `A[.mu^]` and `A[.mu_]`
  // both index the same axis-name slot on the same stored array.
  function _inferAxisAggregateShape(axesIR: any, bodyIR: any, scopes: any): {
    axisNames: string[];
    lengths: Record<string, number | '%dynamic'>;
    elemT: any;
  } | null {
    if (!axesIR || axesIR.kind !== 'call' || axesIR.op !== 'vector') {
      return null;
    }
    const axisNames: string[] = [];
    for (const a of axesIR.args || []) {
      if (!a || a.kind !== 'axis') return null;
      axisNames.push(a.name);
    }
    inferExpr(bodyIR, scopes);  // populate meta.type on sub-calls

    const lengths: Record<string, number | '%dynamic'> = {};
    function walk(n: any) {
      if (!n || typeof n !== 'object') return;
      // Don't descend into a nested aggregate / metricsum — their axes
      // are in a separate scope per spec §05. Both ops' axes are
      // lexically scoped to the immediately enclosing aggregation, so
      // we treat the boundary identically regardless of which one we
      // started in.
      if (n.kind === 'call' && (n.op === 'aggregate' || n.op === 'metricsum')) return;
      if (n.kind === 'call' && (n.op === 'get' || n.op === 'get0')) {
        const innerArgs = n.args || [];
        if (innerArgs.length >= 2) {
          const container = innerArgs[0];
          // `inferRef` doesn't write `meta.type` on its way back, so
          // reading from `container.meta.type` misses refs. Re-infer
          // the container directly — cheap, side-effect-free.
          let containerT: any;
          try { containerT = inferExpr(container, scopes); }
          catch (_) { containerT = null; }
          if (containerT && containerT.kind === 'array') {
            const flat = _flattenArrayType(containerT);
            // A guessed shape (an operand was unresolved) is no evidence of a length.
            const guessed = isGuess(containerT);
            const sels = innerArgs.slice(1);
            for (let k = 0; k < sels.length; k++) {
              const s = sels[k];
              if (!s || s.kind !== 'axis') continue;
              const dim = flat.shape[k];
              const thisLen: number | '%dynamic' =
                (typeof dim === 'number' && !guessed) ? dim : '%dynamic';
              if (!(s.name in lengths)) {
                lengths[s.name] = thisLen;
                continue;
              }
              // Repeated axis label — spec §04 line 853 binds ONE length
              // across every index position. A statically-known mismatch
              // is a hard diagnostic (formerly first-seen-wins, which then
              // silently read out of bounds at runtime). A `%dynamic`
              // occurrence upgrades to a later concrete length; both
              // dynamic stays dynamic (runtime re-resolves).
              const prev = lengths[s.name];
              if (typeof prev === 'number' && typeof thisLen === 'number'
                  && prev !== thisLen) {
                diagnostics.push({
                  severity: 'error',
                  message: `axis '.${s.name}' is indexed at conflicting lengths `
                    + `(${prev} and ${thisLen}) — spec §04 binds one length per `
                    + `axis label, so a repeated index like [.${s.name}, .${s.name}] `
                    + `requires equal-length dimensions`,
                  loc: s.loc || (n as any).loc,
                });
              } else if (prev === '%dynamic' && typeof thisLen === 'number') {
                lengths[s.name] = thisLen;
              }
            }
          }
        }
      }
      // Recurse into children — but not into the special 'op',
      // 'name', 'ns' string fields.
      for (const k of Object.keys(n)) {
        if (k === 'loc' || k === 'kind' || k === 'op'
            || k === 'name' || k === 'ns') continue;
        const v = n[k];
        if (v && typeof v === 'object') {
          if (Array.isArray(v)) v.forEach(walk);
          else walk(v);
        }
      }
    }
    walk(bodyIR);

    // Element type: best-effort. If we have a meta.type on the body and
    // it's a scalar (or array of scalars), pass that through; else
    // default to REAL (the most common contraction result type).
    const bodyT: any = bodyIR && bodyIR.meta && bodyIR.meta.type;
    const elemT = (bodyT && (bodyT.kind === 'scalar')) ? bodyT : T.REAL;
    return { axisNames, lengths, elemT };
  }

  function inferAggregate(expr: any, scopes: any) {
    const args = expr.args || [];
    if (args.length !== 3) return T.deferred();
    const shape = _inferAxisAggregateShape(args[1], args[2], scopes);
    if (!shape) return T.deferred();
    // P1 (engine-concepts §11 / TODO): bake the canonical form onto
    // the IR so the runtime broadcast-reduce evaluator (single-point
    // AND atom-batched) doesn't re-walk the body. The annotation lives
    // on `expr.meta.aggregateCanonical`; the runtime reads it through
    // aggregate-shape.getCanonical and only re-resolves axis lengths
    // that typeinfer left as `%dynamic`. Metricsum doesn't run this
    // path — its IR gets rewritten to a fresh aggregate at lift time
    // which gets annotated lazily.
    const canonical = aggregateShape.annotate(expr, shape.lengths);
    const outShape = shape.axisNames.map((n) =>
      n in shape.lengths ? shape.lengths[n] : '%dynamic');
    // `elemT` is the BODY's element type, which most reductions pass
    // through. `median` does not: even n averages the two middle order
    // statistics, so an integer body reduces to a real (§07's median
    // entry). `lany` / `lall` are the lor- / land-reduction, so they
    // yield a boolean whatever the body was.
    //
    // `var` and `std` have the same mismatch (both are real-valued over
    // an integer body) and are NOT corrected here — that predates this
    // list and is recorded in TODO-flatppl-js.md rather than changed
    // alongside the new heads.
    const RESULT_TYPE_OVERRIDE: Record<string, any> = {
      median: T.REAL, lany: T.BOOLEAN, lall: T.BOOLEAN,
    };
    const fArg = args[0];
    const fname = (fArg && (fArg.name || fArg.op)) || '';
    // §04 only contracted axes contribute to the size of each reduction.
    const elemT = fname === 'maximum' || fname === 'minimum'
      ? extremumType(shape.elemT, canonical.reduceAxes.map((a: string) => shape.lengths[a]))
      : RESULT_TYPE_OVERRIDE[fname] || shape.elemT;
    // Empty output_axes (spec §04 §sec:aggregate: "The bracketed axis
    // list may be empty for full reduction to a scalar") returns the
    // body's scalar element type directly — rank-0 arrays aren't a
    // distinct type in FlatPIR.
    if (shape.axisNames.length === 0) return elemT;
    return T.array(shape.axisNames.length, outShape, elemT);
  }

  // Metricsum type inference (spec §04 §sec:metricsum). Shape-wise
  // identical to aggregate(sum, [stripped_axes], body) — the all-upper
  // canonical storage rule means the rank-N result has the same shape
  // as the sum-aggregate contraction over the same axis lengths.
  // Delegates to `_inferAxisAggregateShape` for the shared work;
  // metricsum-specific bits stay here:
  //   1. No `aggregateShape.annotate` call — the post-lift aggregate IR
  //      is a different node and gets its annotation lazily.
  //   2. Enforces spec §sec:metricsum "Expression restrictions" via
  //      type-shape inference: metric + every variance-marked-axis-
  //      indexed container must be arrays of scalars; body must produce
  //      a scalar value. These checks are TYPE-AWARE — the engine has
  //      full shape inference at typeinfer time, so a non-scalar body
  //      or a tensor-of-tensors metric surfaces here as a parse-time
  //      diagnostic rather than a silent miscomputation at runtime.
  function inferMetricsum(expr: any, scopes: any) {
    const args = expr.args || [];
    if (args.length !== 3) return T.deferred();
    const shape = _inferAxisAggregateShape(args[1], args[2], scopes);
    if (!shape) return T.deferred();

    // ─── Static check: spec §sec:metricsum "Expression restrictions" ───
    // (a) The metric argument must be a rank-2 array of scalars. Spec
    //     §sec:metricsum: "It must be a square, symmetric, and
    //     invertible rank-2 array." Per spec §03, a nested vec-of-vec
    //     `array(1, …, array(1, …, scalar))` is NOT a matrix; the user
    //     must wrap with `rowstack(...)` to make it one. Check the
    //     UN-FLATTENED type so the vec-of-vec form fails here with a
    //     diagnostic pointing the user at the explicit lift.
    const metricT: any = inferExpr(args[0], scopes);
    if (metricT && metricT.kind !== 'failed') {
      const isDeferred = (metricT.kind === 'deferred'
                        || metricT.kind === 'any' || metricT.kind === 'var');
      if (!isDeferred) {
        if (metricT.kind !== 'array') {
          diagnostics.push({
            severity: 'error',
            message: 'metricsum: metric must be a rank-2 array of scalars, got '
              + T.show(metricT),
            loc: args[0].loc,
          });
          return T.failed('metricsum metric not array');
        }
        // Strict: metric.elem must be a scalar (NOT an array — that
        // would be a vector-of-vectors per spec §03).
        const metricElem = metricT.elem;
        const metricElemDeferred = metricElem && (metricElem.kind === 'deferred'
          || metricElem.kind === 'any' || metricElem.kind === 'var');
        if (metricElem && metricElem.kind === 'array') {
          diagnostics.push({
            severity: 'error',
            message: 'metricsum: metric is a vector-of-vectors '
              + '(' + T.show(metricT) + ') per spec §03; metricsum requires '
              + 'a rank-2 array of scalars. Wrap with `rowstack(...)` (rows = '
              + 'inner vectors) or `colstack(...)` (columns = inner vectors) '
              + 'to commit the storage-order interpretation.',
            loc: args[0].loc,
          });
          return T.failed('metricsum metric is vec-of-vec');
        }
        if (metricElem && metricElem.kind !== 'scalar' && !metricElemDeferred) {
          diagnostics.push({
            severity: 'error',
            message: 'metricsum: metric must be an array of scalars, got '
              + T.show(metricT),
            loc: args[0].loc,
          });
          return T.failed('metricsum metric not array-of-scalars');
        }
      }
    }

    // (b) Each container indexed by a variance-marked axis in the body
    // must be an array of scalars. We walk the body looking for
    // get/get0 calls whose selector list contains an axis with a
    // variance marker — those are the metricsum-specific accesses.
    let varianceContainerOK = true;
    const bodyIR = args[2];
    function checkVarianceContainers(n: any) {
      if (!n || typeof n !== 'object' || !varianceContainerOK) return;
      if (Array.isArray(n)) { for (const c of n) checkVarianceContainers(c); return; }
      // Stop at nested aggregate / metricsum (separate scope).
      if (n.kind === 'call' && (n.op === 'aggregate' || n.op === 'metricsum')) return;
      if (n.kind === 'call' && (n.op === 'get' || n.op === 'get0')) {
        const innerArgs = n.args || [];
        if (innerArgs.length >= 2) {
          const sels = innerArgs.slice(1);
          let hasVarianceAxis = false;
          for (const s of sels) {
            if (s && s.kind === 'axis' && s.variance) { hasVarianceAxis = true; break; }
          }
          if (hasVarianceAxis) {
            const container = innerArgs[0];
            let containerT: any;
            try { containerT = inferExpr(container, scopes); }
            catch (_) { containerT = null; }
            if (containerT && containerT.kind !== 'failed') {
              const cDeferred = (containerT.kind === 'deferred'
                || containerT.kind === 'any' || containerT.kind === 'var');
              if (!cDeferred && containerT.kind === 'array') {
                // Spec §sec:metricsum "Expression restrictions":
                // "metric itself and all arrays indexed with
                // co-/contravariant axis names in `expr` must be
                // arrays of scalars." Per spec §03, a vec-of-vec
                // (array-of-array) is NOT an array of scalars; check
                // the UN-FLATTENED elem directly.
                const elem = containerT.elem;
                const elemDeferred = elem && (elem.kind === 'deferred'
                  || elem.kind === 'any' || elem.kind === 'var');
                if (elem && elem.kind === 'array') {
                  diagnostics.push({
                    severity: 'error',
                    message: 'metricsum: variance-marked-axis container is a '
                      + 'vector-of-vectors (' + T.show(containerT) + ') per '
                      + 'spec §03; metricsum body containers must be flat '
                      + 'arrays of scalars. Wrap with `rowstack(...)` (rows = '
                      + 'inner vectors) or `colstack(...)` (columns = inner '
                      + 'vectors) to commit the storage-order interpretation.',
                    loc: (container && container.loc) || n.loc,
                  });
                  varianceContainerOK = false;
                  return;
                }
                if (elem && elem.kind !== 'scalar' && !elemDeferred) {
                  diagnostics.push({
                    severity: 'error',
                    message: 'metricsum: arrays indexed by a variance-marked '
                      + 'axis must have scalar elements, got ' + T.show(containerT),
                    loc: (container && container.loc) || n.loc,
                  });
                  varianceContainerOK = false;
                  return;
                }
              }
            }
          }
        }
      }
      for (const k of Object.keys(n)) {
        if (k === 'loc' || k === 'kind' || k === 'op'
            || k === 'name' || k === 'ns') continue;
        const v = n[k];
        if (v && typeof v === 'object') {
          if (Array.isArray(v)) v.forEach(checkVarianceContainers);
          else checkVarianceContainers(v);
        }
      }
    }
    checkVarianceContainers(bodyIR);
    if (!varianceContainerOK) return T.failed('metricsum tensor not array-of-scalars');

    // (c) The body must produce scalar values for all combinations of
    // axis indices. `_inferAxisAggregateShape` already called inferExpr
    // on bodyIR, so its meta.type is set. If it resolved to non-scalar
    // (record, array, measure, tuple, …), emit a diagnostic. Deferred /
    // any / failed are silently passed through (already-failed cases
    // suppressed for cascade hygiene).
    const bodyT: any = bodyIR && bodyIR.meta && bodyIR.meta.type;
    if (bodyT && bodyT.kind !== 'failed') {
      const bodyDeferred = (bodyT.kind === 'deferred'
        || bodyT.kind === 'any' || bodyT.kind === 'var');
      if (!bodyDeferred && bodyT.kind !== 'scalar') {
        diagnostics.push({
          severity: 'error',
          message: 'metricsum: body must produce a scalar value, got ' + T.show(bodyT),
          loc: bodyIR.loc,
        });
        return T.failed('metricsum non-scalar body');
      }
    }

    const outShape = shape.axisNames.map((n) =>
      n in shape.lengths ? shape.lengths[n] : '%dynamic');
    if (shape.axisNames.length === 0) return shape.elemT;
    return T.array(shape.axisNames.length, outShape, shape.elemT);
  }

  function inferVector(expr: any, scopes: any) {
    // `(call vector e1 e2 …)` — the array's length is the number of
    // arguments (statically known); the element type is the unifying
    // type of the elements. Empty vectors get an %any element type.
    //
    // Elements unify under SCALAR PROMOTION (spec §03's `booleans ⊂
    // integers ⊂ reals ⊂ complexes` lattice): `[1, 2.0]` is a real
    // vector, `[1, -3, 28]` stays integer. Strict `T.unify` would
    // refuse the first case because integer ≠ real as type constants;
    // `T.unifyArith` is the scalar-promoting variant the binary-arith
    // path already uses for `add` / `sub` / etc. Same rule across all
    // numeric contexts.
    const args = expr.args || [];
    if (args.length === 0) return T.array(1, [0], T.any());
    const elemTypes = args.map((a: any) => inferExpr(a, scopes));
    let s = new Map();
    let elem = elemTypes[0];
    for (let i = 1; i < elemTypes.length; i++) {
      if (elem === elemTypes[i] && elem.kind === 'scalar') continue;
      // Try strict structural unify first (records / measures / etc.);
      // fall back to scalar-promoting `unifyArith` so `[1, 2.0]` lifts
      // to real and `[1, -3, 28]` stays integer. `T.unify` returns the
      // new subst Map; `T.unifyArith` returns {result, subst}.
      let nextSubst: any = T.unify(elem, elemTypes[i], s);
      let nextElem: any = elem;
      if (nextSubst == null) {
        const r: any = T.unifyArith(elem, elemTypes[i], s);
        if (r != null) {
          nextSubst = r.subst;
          nextElem = r.result;
        }
      }
      if (nextSubst == null) {
        diagnostics.push({
          severity: 'error',
          message: 'array element type mismatch: '
            + T.show(elem) + ' vs ' + T.show(elemTypes[i]),
          loc: args[i].loc || expr.loc,
        });
        return T.failed('array element mismatch');
      }
      s = nextSubst;
      elem = T.substitute(nextElem, s);
    }
    const elemT = T.substitute(elem, s);
    // Spec §04: no measure / kernel / likelihood / function inside an array.
    checkContainerElem(elemT, expr.loc, 'array', 'element');
    return T.array(1, [args.length], elemT);
  }

  // `rnginit(seed)` — spec §07 admits TWO seed forms: a byte vector
  // (integers in {0, …, 255}) and a single integer in {0, …, 2^64 - 1},
  // which "denotes the byte vector of the 8-byte little-endian unsigned
  // encoding of n". The signature table holds one argument type per slot,
  // so the two-form domain is decided here instead.
  //
  // Only the TYPE is decided here. The seed's RANGE is a runtime refusal in
  // the sampler, exactly as the byte vector's {0, …, 255} element range
  // already is — `rnginit([1, 2, 300])` and `rnginit(-7)` both type-check
  // and both throw when evaluated.
  function inferRngInit(expr: any, scopes: any) {
    const args = expr.args || [];
    if (args.length !== 1) return arityError('rnginit', 1, args.length, expr.loc);
    const at: any = inferExpr(args[0], scopes);
    if (at && at.kind === 'failed') return T.failed('rnginit arg type (cascade)');
    // A type variable or %any argument is not decided against.
    if (at && (at.kind === 'any' || at.kind === 'var' || at.kind === 'deferred')) {
      return T.RNGSTATE;
    }
    const isScalarSeed = at && at.kind === 'scalar' && at.prim === 'integer';
    const isVectorSeed = at && at.kind === 'array' && at.rank === 1
      && at.elem && at.elem.kind === 'scalar' && at.elem.prim === 'integer';
    if (isScalarSeed || isVectorSeed) return T.RNGSTATE;
    diagnostics.push({
      severity: 'error',
      message: 'rnginit: arg 1 expects a byte vector (array of integer) or an '
        + 'integer seed, got ' + T.show(at)
        + ' — spec §07 `rnginit` accepts a seed byte vector or a single integer '
        + 'in {0, …, 2^64 - 1}',
      loc: args[0].loc || expr.loc,
    });
    return T.failed('rnginit arg type');
  }

  // -------------------------------------------------------------------
  // Reification: functionof / kernelof / fn
  // -------------------------------------------------------------------
  //
  // Per spec §sec:functionof and §sec:kernelof:
  //   * functionof(body, kw=...) reifies body into a callable. If body
  //     is value-typed, the result is a function; if measure-typed, a
  //     kernel.
  //   * kernelof(body, kw=...) ≡ functionof(lawof(body), kw=...) —
  //     always produces a kernel; the body must be value-typed.
  //   * fn(body) lowers to functionof with placeholder parameters
  //     extracted from the body's holes.
  //
  // The function's parameters carry the type of their boundary. For a
  // placeholder boundary (`par = _par_`), the parameter's type is %any
  // (the placeholder is `elementof(anything)` per spec). For an
  // elementof-bound boundary (`par = _some_elementof`), it's the value
  // type of that elementof's set. For a stochastic-bound boundary
  // (`theta1 = theta1`), the parameter type is the boundary expression's
  // structural type — the spec says boundaries are substituted with
  // `elementof(valueset(boundary))` whose value type follows the
  // boundary's domain.

  // ---- Numeric arithmetic with shape polymorphism -------------------
  //
  // Binary: scalar+scalar → scalar; matching-shape arrays elementwise;
  // scalar/array broadcast. Unary: shape-preserving. Comparisons
  // produce boolean of the broadcast shape.

  // broadcast(fn, A1, A2, …) — propagates the broadcast shape of the
  // data args AND the function's per-cell result type. The function
  // arg supplies the elementwise op (value-fn or kernel constructor;
  // see spec §04 higher-order).
  //
  // Per-arg classification distinguishes the spec's two array kinds:
  //
  //   - Flat tensor: `array(rank=k, shape=[...], elem=scalar)`.
  //     All k axes are loop axes; per cell the callable sees a
  //     scalar. `rowstack(...)` matrices, literal `[1, 2, 3]` flat
  //     vectors, broadcast results.
  //
  //   - Nested vector: `array(rank=1, shape=[N], elem=array(...))`.
  //     The outer rank-1 axis is the loop axis; per cell the
  //     callable receives the inner array WHOLE. This is the
  //     Ref-wrap idiom in the type system: `[C]` where `C` is a
  //     vector lifts to `array(1, [1], array(1, [k], real))`.
  //     §03 spec: "Vectors of vectors are not interpreted as
  //     matrices implicitly" — the two types are genuinely
  //     distinct.
  //
  // Outer-shape unification follows the spec rule: all collection
  // args must have the same OUTER rank; per axis sizes must be
  // equal or 1 (singleton broadcast).
  //
  // Two callable shapes the lowerer produces:
  //   - synthetic `functionof` (from dotted operators / `fn(...)`):
  //     re-infer the body with per-cell types in scope.
  //   - bare ref to a user-defined callable (`f.(args)` →
  //     `broadcast(f, args...)` keeps the ref): use the callable's
  //     declared result type, monomorphic-at-definition (the same
  //     simplification `inferUserCall` makes for scalar calls).
  // Anything else falls back to deferred.
  // For a BARE measure-producing builtin head under `broadcast`
  // (e.g. `Normal.(means, sigmas)`, `Binomial.(n, p)`), the per-cell
  // result is the head applied to the per-cell arg types. A bare
  // distribution constructor IS a (Markov) kernel (spec §06 uniform
  // kernel extension, §04 functionof-of-measure; engine-concepts §19),
  // so broadcasting it yields an array-valued measure exactly like a
  // user kernel does. Returns the per-cell measure type, or null if
  // `opName` is not a measure-producing builtin. Best-effort tvar
  // binding (e.g. `Dirac(value=T)`); shape/type mismatches in the cell
  // args are not diagnosed here (the result type is all we need).
  function inferMeasureHeadCellResult(opName: any, cellTypes: any): any {
    if (opName === 'locscale' && cellTypes.length === 3) {
      return locscaleType(cellTypes[0], cellTypes[1], cellTypes[2]);
    }
    const sig: any = T.signatureOf(opName);
    if (!sig || !T.isMeasure(sig.result)) return null;
    let s = new Map();
    // Distributions are kwargs-only (sig.args === null) but accept
    // positional binding (spec §05); map the per-cell arg types onto the
    // declared params in order.
    const params: any[] = (sig.args && sig.args.length)
      ? sig.args
      : (sig.kwargs ? Object.keys(sig.kwargs).map((k) => sig.kwargs[k]) : []);
    const m = Math.min(params.length, cellTypes.length);
    for (let i = 0; i < m; i++) {
      const next = T.unify(params[i], cellTypes[i], s);
      if (next != null) s = next;
    }
    return T.substitute(sig.result, s);
  }

  // Resolve a broadcast head to the BUILT-IN op name it applies per cell,
  // or null when the head is anything else. Two IR shapes reach here, the
  // same two `_maybeFastBroadcasted` unpacks:
  //
  //   1. `broadcast(functionof(<op>(_arg1_, …)), A, …)` — what `op.(…)`,
  //      the dotted operators, and `broadcast(<builtin>, …)` all lower to
  //      (lower.ts `_synthOpFunctionof`).
  //   2. `broadcast(<ref to op>, A, …)` — a bare head, either a builtin name
  //      (the shape a FlatPIR reader produces) or a `self` ref to a
  //      user-defined `functionof` binding, which is inlined one level. That
  //      inlining is what makes `tot = fn(sum(_))` / `tot.(v)` refuse where
  //      the equivalent inline `fn(sum(_)).(v)` does; the dissolver inlines a
  //      user-fn head on the same reasoning.
  //
  // Deliberately narrow: the body must be the head applied to the head's
  // own params, in declared order. A COMPOUND body (`functionof(add(sum(
  // _arg1_), 1.0))`) resolves to its OUTERMOST op only, so an inner
  // collection-domain call in a compound body is not covered by the domain
  // rule below — that is the same scope the Rust rule has, and it is
  // recorded as a LEFT item in TODO-flatppl-js.md.
  function broadcastHeadOpName(fn: any, inlineDepth = 0): string | null {
    if (!fn) return null;
    if (fn.kind === 'ref' && fn.ns === 'self') {
      if (builtins.ALL_KNOWN.has(fn.name)) return fn.name;
      // One level of user-fn inlining. FlatPPL bindings are a DAG, so a
      // chain terminates, but the depth cap keeps this cheap and makes the
      // recursion obviously finite.
      if (inlineDepth > 0) return null;
      const b = loweredModule.bindings.get(fn.name);
      const bodyIR = b && b.rhs;
      if (!bodyIR || bodyIR.kind !== 'call' || bodyIR.op !== 'functionof') return null;
      return broadcastHeadOpName(bodyIR, inlineDepth + 1);
    }
    if (fn.kind !== 'call' || fn.op !== 'functionof') return null;
    const body = fn.body;
    if (!body || body.kind !== 'call' || typeof body.op !== 'string') return null;
    if (body.kwargs && Object.keys(body.kwargs).length > 0) return null;
    const params: any[] = Array.isArray(fn.params) ? fn.params : [];
    const bodyArgs: any[] = body.args || [];
    if (!params.length || bodyArgs.length !== params.length) return null;
    for (let i = 0; i < bodyArgs.length; i++) {
      const ba = bodyArgs[i];
      if (!ba || ba.kind !== 'ref') return null;
      if (ba.ns !== '%local' && ba.ns !== 'self') return null;
      if (ba.name !== params[i]) return null;
    }
    return body.op;
  }

  // Spec §07: a head whose Domains cell admits only collections has no meaning
  // at a SCALAR argument — §03 defines no rank-0 array. Same table, same
  // reasoning and same first-argument key as `refuseCollectionDomainHead`
  // below, applied where the call is written plainly rather than under a
  // `broadcast`. Returns a `failed` type when a diagnostic was pushed, else
  // null.
  //
  // Fifteen of the table's heads declare their collection slot `any()` in
  // `types.ts` — the type AST cannot express "array of any rank" — so the
  // signature check admits a scalar and the runtime then reduces over nothing:
  // `sum(2.0)` was 0, `prod(2.0)` was 1, `lany(true)` was false, `lall(true)`
  // was true, `mean`/`var`/`std`/`maximum`/`minimum` were null, `median`/
  // `quantile`/`lengthof`/`tile` undefined, `sizeof`/`indicesof`/`indicesof0`/
  // `transpose`/`adjoint` an empty array, `rowstack` an empty 0x0 matrix. Every
  // one of those is a silent wrong answer, not a refusal.
  //
  // Closing it here also closes the broadcast half's one remaining gap. A
  // COMPOUND body — `fn(sum(_) + 1.0)`, whose outermost node is `add` — never
  // resolves to `sum` in `broadcastHeadOpName`, so the dotted refusal did not
  // see it and `fn(sum(_) + 1.0).(v)` evaluated to `[1.0, 1.0]` over
  // `v = [1.0, 2.0]`. `inferBroadcast` infers the body per cell with each param
  // bound to its cell type, so this gate fires on the inner `sum` with the
  // diagnostic on that node. The nested reading stays legal in both halves: an
  // ARRAY cell is in `sum`'s domain, so `fn(sum(_) + 1.0).(vv)` still answers
  // [7, 16] over `[[1,2,3],[4,5,6]]`.
  //
  // Only the SCALAR case. `needsNestedCell`'s stricter "collection of
  // collections" reading stays on the broadcast half, where the head is known
  // to be receiving a cell; a bare `rowstack(<flat vector>)` is a separate
  // pre-existing wrong answer recorded in flatppl-dev/TODO-flatppl-js.md.
  // A size, count or index is an integer (§07 rows, §03 "Cartesian power"),
  // and a real value is not a member of an integer set even when integral
  // (§03 "Scalar value categories and sets"). Positional index, keyword name,
  // and whether an integer vector is also admitted.
  const INTEGER_SLOTS: Record<string, Array<[number, string, boolean]>> = {
    fill: [[1, 'size', true]],
    zeros: [[0, 'size', true]],
    ones: [[0, 'size', true]],
    tile: [[1, 'size', true]],
    cartpow: [[1, 'size', true]],
    stdsimplex: [[0, 'n', false]],
    ordered: [[0, 'n', false]],
    zerosum: [[0, 'n', false]],
    onehot: [[0, 'i', false], [1, 'n', false]],
    scatter: [[1, 'size', true]],
    scatter0: [[1, 'size', true]],
  };
  function _isRealTyped(t: any, allowVector: boolean): boolean {
    if (t?.kind === 'scalar') return t.prim === 'real' || t.prim === 'complex';
    return allowVector && t?.kind === 'array' && t.rank === 1 && _isRealTyped(t.elem, false);
  }
  // A selector's own size arguments may be valid even when its result
  // is not an index. Cache that error separately from realSlotVerdicts.
  const realIndices = new WeakMap<object, any>();
  function realIndexError(expr: any, k: number, sel: any, type: any) {
    if (!realIndices.has(sel)) {
      realIndices.set(sel, _realSlotError(expr.op, 'index ' + (k + 1), type, true, sel.loc || expr.loc));
    }
    return realIndices.get(sel);
  }
  function _realSlotError(op: string, slot: string, t: any, allowVector: boolean, loc: any): any {
    diagnostics.push({ severity: 'error', loc,
      message: op + ': `' + slot + '` must be an integer' + (allowVector ? ' or an integer vector' : '')
        + ', got ' + T.show(t) + '; a real value is not a member of an integer set, even when '
        + 'integral (spec §03 "Scalar value categories and sets"), so write an integer or use `integer(…)`' });
    return T.failed(op + ' real ' + slot);
  }
  // §07 "Scalar restrictions and constructors": `integer(x)` and `boolean(x)`
  // return `x` when it is in the set, "otherwise a static error". A written
  // number, or one fixed bindings and literal arithmetic fold to (`y = 2.5`,
  // `2.5 + 0.0`, `inf`), decides that here.
  function _refuseLiteralOutsideRestriction(expr: any): any {
    if (expr.op !== 'integer' && expr.op !== 'boolean') return null;
    const a = (expr.args || [])[0];
    if (!a) return null;
    let value: any = a.kind === 'lit' ? a.value : undefined;
    if (value === undefined && resolveFixed) {
      try { value = resolveFixed(a); } catch (_) { value = undefined; }
    }
    if (typeof value !== 'number' || Number.isNaN(value)) return null;
    const inSet = expr.op === 'integer' ? Number.isInteger(value) : value === 0 || value === 1;
    if (inSet) return null;
    if (realSlotVerdicts.has(expr)) return realSlotVerdicts.get(expr);
    const shown = value === Infinity ? 'inf' : value === -Infinity ? '-inf' : String(value);
    diagnostics.push({ severity: 'error', loc: a.loc || expr.loc,
      message: expr.op + ': ' + shown + ' is not in `' + expr.op + 's`, and spec §07 "Scalar '
        + 'restrictions and constructors" makes that a static error' });
    const verdict = T.failed(expr.op + ' literal outside its set');
    realSlotVerdicts.set(expr, verdict);
    return verdict;
  }

  // §07 `in`: "The type of x must match the element type of set S". A value
  // widens along §03's booleans ⊂ integers ⊂ reals (and into complexes), so
  // `2 in reals` holds, but `2.0 in integers` and `1 in booleans` do not type:
  // a real value is not a member of an integer set, even when integral.
  const SCALAR_RANK: Record<string, number> = { boolean: 0, integer: 1, real: 2, complex: 3 };
  function _leafPrim(t: any): string | null {
    if (t?.kind === 'scalar') return t.prim in SCALAR_RANK ? t.prim : null;
    if (t?.kind === 'array') return _leafPrim(t.elem);
    return null;
  }
  function _refuseMembershipType(expr: any, scopes: any): any {
    if (expr.op !== 'in' || (expr.args || []).length !== 2) return null;
    const [x, set] = expr.args;
    const xT: any = inferExpr(x, scopes);
    const sT: any = setValueType(set, scopes);
    const xp = _leafPrim(xT), sp = _leafPrim(sT);
    if (!xp || !sp || SCALAR_RANK[xp] <= SCALAR_RANK[sp]) return null;
    if (realSlotVerdicts.has(expr)) return realSlotVerdicts.get(expr);
    diagnostics.push({ severity: 'error', loc: x.loc || expr.loc,
      message: 'in: x is ' + T.show(xT) + ', but the set\'s element type is ' + T.show(sT)
        + '; spec §07: "The type of x must match the element type of set S"'
        + (sp === 'integer' || sp === 'boolean' ? ', so convert with `' + sp + '(…)` first' : '') });
    const verdict = T.failed('in: element type mismatch');
    realSlotVerdicts.set(expr, verdict);
    return verdict;
  }

  // A call can be typed more than once (inline, and as a set); report it once.
  const realSlotVerdicts = new WeakMap<any, any>();
  function _refuseRealIntegerSlot(expr: any, scopes: any): any {
    const slots = INTEGER_SLOTS[expr.op];
    if (!slots) return null;
    if (realSlotVerdicts.has(expr)) return realSlotVerdicts.get(expr);
    let verdict: any = null;
    const args = expr.args || [], kwargs = expr.kwargs || {};
    for (const [i, name, allowVector] of slots) {
      const ir = i < args.length ? args[i] : kwargs[name];
      if (!ir) continue;
      const t: any = inferExpr(ir, scopes);
      // A stochastic size gets the phase refusal, which names the draw.
      if (_isRealTyped(t, allowVector) && !_stochasticDependency(ir)) {
        verdict = _realSlotError(expr.op, name, t, allowVector, ir.loc || expr.loc);
        break;
      }
    }
    realSlotVerdicts.set(expr, verdict);
    return verdict;
  }

  function _refuseBareCollectionDomainCall(expr: any, scopes: any): any {
    const head = expr.op;
    if (!collectionDomain.isCollectionDomainHead(head)) return null;
    const args = expr.args || [];
    if (args.length === 0) return null;
    // Probing the argument's type re-runs inference on it, which would emit any
    // diagnostic of its own twice — once here and once on the real path below.
    // Roll the log back to what it was and let the real path report them.
    const mark = diagnostics.length;
    const argT: any = inferExpr(args[0], scopes);
    diagnostics.length = mark;
    // Only a resolved scalar or record decides. `failed` is a cascade, and `any` /
    // `deferred` is the common shape of an untyped `functionof` boundary, whose
    // argument may be a collection at every actual use.
    if (!argT || (argT.kind !== 'scalar' && argT.kind !== 'record')) return null;
    const cellRow = collectionDomain.domainCellFor(head)!;
    diagnostics.push({
      severity: 'error',
      message: head + ': spec §07 "' + cellRow.section + '" gives `' + head
        + '` the domain ' + cellRow.domains + ' — argument 1 here is '
        + T.show(argT) + (argT.kind === 'scalar' ? ', and spec §03 defines no rank-0 array' : '')
        + '; pass a collection',
      loc: expr.loc,
    });
    return T.failed(head + ': collection-domain head over a non-collection');
  }

  // Spec §04 + §07: a broadcast hands its head one ELEMENT, and a head whose
  // §07 Domains cell admits only collections has no meaning at a scalar
  // element — §03 defines no rank-0 array. Full reasoning, the table, the two
  // carve-outs (`min`/`max`, `cat`) and the four heads that need a NESTED cell
  // live in collection-domain-heads.ts. Returns true when a diagnostic was
  // pushed.
  //
  // Keys on the FIRST argument's domain: every head in the table takes its
  // collection there, which is what makes one argument enough to decide. A
  // later argument out of domain is NOT reached — see the note in
  // collection-domain-heads.ts. A cell that satisfies the head's domain is
  // LEGAL (§03's vectors-of-vectors sentence) and falls through to the ordinary
  // per-cell inference below; an unresolved cell decides nothing, so it falls
  // through too.
  function refuseCollectionDomainHead(
    expr: any, fn: any, cellTypes: any[], argClassif: any[],
  ): boolean {
    const head = broadcastHeadOpName(fn);
    if (head == null || !collectionDomain.isCollectionDomainHead(head)) return false;
    const cell = cellTypes[0];
    if (!cell) return false;
    // Why this cell is out of the head's domain, or null if it is not.
    let why: string | null = null;
    if (cell.kind === 'scalar') {
      why = 'spec §03 defines no rank-0 array';
    } else if (collectionDomain.needsNestedCell(head)
               && cell.kind === 'array' && cell.elem && cell.elem.kind === 'scalar') {
      // §07 asks this head for a collection OF collections; a flat array of
      // scalars is not one, and §03 keeps the two distinct.
      why = 'spec §03 keeps a vector of vectors distinct from a flat array';
    }
    if (why === null) return false;
    const cellRow = collectionDomain.domainCellFor(head);
    const remedy = collectionDomain.AGGREGATE_ELIGIBLE_HEADS.has(head)
      ? 'use the bare `' + collectionDomain.bareFormFor(head)
        + '` to reduce the whole collection, or `aggregate(' + head
        + ', [<axes>], …)` to reduce along chosen axes (spec §04 '
        + '"Multi-axis aggregation")'
      : 'use the bare `' + collectionDomain.bareFormFor(head) + '`';
    // Argument 1 may be a HELD CONSTANT rather than an iterated collection
    // (`quantile.(0.5, vv)` — §04 "Non-collection inputs" holds a scalar
    // constant while the collection args are iterated). Saying "the elements
    // here are …" would then describe the constant as if it were a cell.
    const isHeld = !(argClassif[0] && argClassif[0].collection);
    const found = isHeld
      ? 'argument 1 here is ' + T.show(cell) + ', held constant and never iterated'
      : 'the elements here are ' + T.show(cell)
        + (cell.kind === 'scalar' ? ' scalars' : '');
    diagnostics.push({
      severity: 'error',
      message: head + ': a broadcast applies its head to one ELEMENT (spec §04 '
        + '"Broadcasting"), and spec §07 "' + cellRow!.section + '" gives `'
        + head + '` the domain ' + cellRow!.domains + ' — ' + found + ', and '
        + why + '; ' + remedy,
      loc: expr.loc,
    });
    return true;
  }

  // The head's input names, in the head's own declared order, or null when
  // they cannot be resolved. Needed for the keyword spelling only: spec §04
  // "Broadcasting" says "Keyword arguments bind inputs by name. If the
  // callable has a declared positional order, positional binding is also
  // permitted", so a keyword call has to be re-ordered onto the head's
  // parameters before the positional phases below can run.
  //
  // §04 binds keyword arguments by NAME, so only a head that declares surface
  // names can take them. `paramKwargs` holds those names; `params` holds the
  // internal placeholders, which no call site can write. Every lowered and
  // PIR-read `functionof` pushes the two in lockstep, so the array is either
  // absent or dense and the runtime binder's per-index `params[i]` fallback
  // (marked defensive there) has nothing to mirror here.
  function broadcastHeadParamNames(fn: any, scopes: any): string[] | null {
    if (fn.kind === 'call') {
      if (fn.op !== 'functionof') return null;   // computed head
      // Only a synthesized reification (the weight wrapper in `derivations`)
      // omits paramKwargs, and one is never a broadcast head.
      /* c8 ignore next -- defensive */
      if (!fn.paramKwargs) return null;
      return fn.paramKwargs.slice();
    }
    if (fn.kind !== 'ref') return null;
    const t: any = inferExpr(fn, scopes);
    if (T.isCallable(t)) return t.inputs.map((inp: any) => inp.name);
    // A bare builtin head (`Normal`, `Binomial`, `sqrt`, …) has no binding and
    // shadows to a `failed` type here; its declared input names are its
    // signature's kwargs, in declaration order — the same order
    // `inferMeasureHeadCellResult` binds them positionally.
    const sig: any = fn.ns === 'self' ? T.signatureOf(fn.name) : null;
    return sig ? Object.keys(sig.kwargs) : null;
  }

  function inferBroadcast(expr: any, scopes: any): any {
    const args = expr.args || [];
    /* c8 ignore next 2 -- defensive: the analyzer refuses a headless
       `broadcast(a = A)` before it lowers, so args[0] is always the head */
    if (args.length < 1) return T.deferred();

    // Phase 0: the data args, in the head's parameter order. Positional
    // (`broadcast(f, A, B)`) is already in that order; keyword
    // (`broadcast(f, a = A, b = B)`) is re-ordered onto the head's declared
    // inputs. The two spellings never mix — `lower._lowerBroadcast` emits
    // kwargs only when the surface call used them, and the runtime binder
    // takes the same either/or.
    const kwargs: any = expr.kwargs || {};
    const kwNames: string[] = Object.keys(kwargs);
    const isRecordHead = args[0]?.kind === 'ref' && args[0].ns === 'self'
      && args[0].name === 'record';
    let dataArgs: any[];
    let dataNames: string[] | null = null;
    if (kwNames.length > 0) {
      // The record constructor declares its field names at the call site.
      const paramNames = isRecordHead ? kwNames : broadcastHeadParamNames(args[0], scopes);
      if (!paramNames) return T.deferred();
      // A parameter with no argument, or a keyword naming no parameter of the
      // head, is an ill-formed call the runtime binder throws on. Infer no
      // type for it rather than typing a call that cannot run.
      if (kwNames.some(name => !paramNames.includes(name))
          || kwNames.length + args.length - 1 > paramNames.length) return T.deferred();
      dataArgs = [];
      dataNames = [];
      for (const [i, name] of paramNames.entries()) {
        if (i < args.length - 1 && kwargs[name]) return T.failed('broadcast duplicate input');
        const src = i < args.length - 1 ? args[i + 1] : kwargs[name];
        if (!src) {
          diagnostics.push({ severity: 'error', loc: expr.loc,
            message: 'broadcast: missing argument "' + name + '"' });
          return T.failed('broadcast input interface');
        }
        dataArgs.push(src);
        dataNames.push(name);
      }
    } else {
      if (args.length < 2) return T.deferred();
      dataArgs = args.slice(1);
    }

    // Phase 1: infer each data arg's type.
    const dataTypes: any[] = [];
    for (let i = 0; i < dataArgs.length; i++) {
      const t = inferExpr(dataArgs[i], scopes);
      if (t && t.kind === 'failed') return T.failed('broadcast cascade');
      dataTypes.push(t);
    }

    // §04 "Disallowed inputs": records and tuples are not allowed as operands of `broadcast`; a table
    // row reaching the callable as a record is unaffected, and auto-splatting applies to the callable at
    // each per-element call, never to the operands of `broadcast`.
    for (let i = 0; i < dataTypes.length; i++) {
      const t = dataTypes[i];
      if (t && (t.kind === 'record' || t.kind === 'tuple')) {
        diagnostics.push({ severity: 'error', loc: dataArgs[i]?.loc || expr.loc,
          message: 'broadcast: operand ' + (i + 1) + ' is ' + (t.kind === 'record' ? 'a record' : 'a tuple')
            + ' (' + T.show(t) + '); records and tuples are not allowed as operands of `broadcast`, which '
            + 'neither iterates nor holds them constant (spec §04 "Disallowed inputs"). Broadcast over '
            + 'a table to give the function one record per row, or pass the fields as separate operands.' });
        return T.failed('broadcast record or tuple operand');
      }
    }

    // §04 holds a measure operand constant. With scalar shift/scale there
    // is no collection axis, so dotted locscale is the ordinary §06 call.
    // Keep the variate domain: an iid measure is not an array of measures.
    const head = args[0];
    const builtinLocscale = head?.name === 'locscale'
      && (head.kind === 'const' || (head.kind === 'ref' && head.ns === 'self'
        && !loweredModule.bindings.has(head.name)));
    if (builtinLocscale && dataTypes.length === 3
        && T.isMeasure(dataTypes[0])
        && dataTypes[1]?.kind === 'scalar' && dataTypes[2]?.kind === 'scalar') {
      const domainKind = dataTypes[0].domain?.kind;
      if (domainKind === 'array' || domainKind === 'table'
          || domainKind === 'record' || domainKind === 'tuple') {
        return locscaleScalarShiftError(expr.loc);
      }
      if (domainKind !== 'scalar') return T.deferred();
      // Match the ordinary locscale pre-pass's literal-scale validation.
      const scale = dataArgs[2];
      if (scale?.kind === 'lit' && typeof scale.value === 'number'
          && (scale.value === 0 || !Number.isFinite(scale.value))) {
        diagnostics.push({ severity: 'error', loc: scale.loc || expr.loc,
          message: 'locscale() scale must be a nonzero finite value; a zero or '
            + 'non-finite scale is a degenerate, non-invertible affine map (spec §06 "Engine contract for '
            + '`pushfwd` density evaluation": affine maps with nonzero scaling)' });
        return T.failed('locscale degenerate literal scale');
      }
      return dataTypes[0];
    }

    // §04 "Non-collection inputs": "If there are no collection arguments,
    // `broadcast` behaves like a single function or kernel call." A dotted
    // measure op over measures, sets and scalars is that one call on the whole
    // measure, so type it as the call. Its refusal names the reading and the
    // kernel spelling, since the per-element program is a kernel broadcast.
    const builtinMeasureOp = head && typeof head.name === 'string'
      && builtins.MEASURE_OPS.has(head.name) && builtins.MEASURE_PRODUCING.has(head.name)
      && (head.kind === 'const' || (head.kind === 'ref' && head.ns === 'self'
        && !loweredModule.bindings.has(head.name)));
    const isCollection = (t: any) => t && (t.kind === 'array' || t.kind === 'table' || t.kind === 'tvector');
    // A set operand (`interval(...)`) types through setValueType, not inferExpr.
    // Only an operand KNOWN to be no collection counts; an unknown or deferred
    // type may be an array, which broadcast iterates.
    const known = (t: any, i: number) => (t && ['scalar', 'measure', 'kernel', 'function', 'likelihood'].includes(t.kind))
      || setValueType(dataArgs[i], scopes) != null;
    if (builtinMeasureOp && dataTypes.length > 0 && !dataTypes.some(isCollection)
        && dataTypes.every(known)) {
      const before = diagnostics.length;
      const single = { kind: 'call', op: head.name, args: dataArgs, loc: expr.loc };
      const t = inferExpr(single, scopes);
      for (let i = before; i < diagnostics.length; i++) {
        const d = diagnostics[i];
        if (d.severity !== 'error' || d.message.includes('has no collection operand')) continue;
        d.message += ' `' + head.name + '.(…)` has no collection operand, so broadcast holds its '
          + 'measures and sets constant and this is one call on the whole array-valued measure '
          + '(spec §04 "Broadcasting"). To apply ' + head.name + ' to each element, broadcast a '
          + 'kernel: `broadcast(fn(' + head.name + '(Normal(_, 1.0), …)), mu)`.';
      }
      // A node inferred twice (its operands above, or a density op's own
      // re-inference) would report the same refusal again; keep the first.
      const seen = new Set(diagnostics.slice(0, before).map((d: any) => d.message + '@' + JSON.stringify(d.loc)));
      for (let i = diagnostics.length - 1; i >= before; i--) {
        if (seen.has(diagnostics[i].message + '@' + JSON.stringify(diagnostics[i].loc))) diagnostics.splice(i, 1);
      }
      return t;
    }

    // Phase 2: per-arg classification — collection (outer shape +
    // cell type) or held-constant.
    function classifyArg(t: any): any {
      if (isGuess(t)) t = T.deferred();
      if (t && t.kind === 'array') {
        if (t.elem && t.elem.kind === 'array') {
          // Nested vector: outer rank-1 axis is the loop axis; the
          // inner array is what the callable sees per cell.
          return { collection: true, outerShape: [t.shape[0]], cellType: t.elem };
        }
        // Flat tensor: all axes are loop axes; cell type = scalar elem.
        return { collection: true, outerShape: t.shape.slice(), cellType: t.elem };
      }
      if (t && t.kind === 'table') {
        // Spec §03: "When a table is passed to broadcast, it is
        // traversed row-wise and each row treated as a record passed
        // to the function used in the broadcast." Outer axis = nrows;
        // per cell the callable sees a record over the table's
        // columns.
        return {
          collection: true,
          outerShape: [t.nrows],
          cellType: T.rowRecordType(t),
        };
      }
      if (t && t.kind === 'scalar') {
        return { collection: false, cellType: t };
      }
      if (t && (t.kind === 'any' || t.kind === 'deferred')) {
        // An untyped formal may be scalar or collection-valued. Infer the
        // head's result kind, but leave the outer shape unresolved until
        // inferUserCall supplies the concrete argument types (spec §04).
        return { collection: false, cellType: t, unknownShape: true };
      }
      // measure / failed / etc.
      return null;
    }
    const argClassif: any[] = [];
    for (const [i, t] of dataTypes.entries()) {
      const c = builtinLocscale && i === 0 && T.isMeasure(t)
        ? { collection: false, cellType: t } : classifyArg(t);
      if (c == null) return T.deferred();
      argClassif.push(c);
    }

    // Each element is an argument to the constructor, so a matrix parameter's
    // element must be a matrix too.
    const matrixParams = (head?.kind === 'const' || (head?.kind === 'ref' && head.ns === 'self'
      && !loweredModule.bindings.has(head.name))) ? MATRIX_PARAMS[head.name] : undefined;
    if (matrixParams) {
      const names = broadcastHeadParamNames(head, scopes) || [];
      for (const [i, c] of argClassif.entries()) {
        if (matrixParams.includes(names[i]) && isVectorOfVectors(c.cellType)) {
          return matrixParamError(head.name, names[i], dataArgs[i]);
        }
      }
    }

    // Phase 3: outer-shape unification across collection args.
    // Spec §04: same OUTER rank required; per-axis sizes must be
    // equal or 1 (singleton broadcast).
    let outerShape: any[] | null = null;
    let hasCollection = false;
    for (const c of argClassif) {
      if (!c.collection) continue;
      hasCollection = true;
      if (outerShape === null) {
        outerShape = c.outerShape.slice();
        continue;
      }
      if (c.outerShape.length !== outerShape.length) {
        // Rank mismatch — spec violation. Stay deferred so the
        // runtime evaluator surfaces the precise error at the
        // broadcast call site.
        return T.deferred();
      }
      const merged: any[] = [];
      for (let a = 0; a < outerShape.length; a++) {
        const ai = outerShape[a], bi = c.outerShape[a];
        // Singleton expansion takes precedence over %dynamic: a size-1
        // axis expands to the OTHER axis's length, even when that length
        // is dynamic. (Checking %dynamic first would wrongly collapse
        // `%dynamic ∧ 1` to 1 — e.g. `transport.(xs, [pars])` with xs of
        // length n=%dynamic and a singleton [pars] must stay %dynamic,
        // not become length 1.)
        if (ai === 1) merged.push(bi);
        else if (bi === 1) merged.push(ai);
        else if (ai === '%dynamic') merged.push(bi);
        else if (bi === '%dynamic') merged.push(ai);
        else if (ai === bi) merged.push(ai);
        else return T.deferred();
      }
      outerShape = merged;
    }

    // A held false scalar only fails a broadcast if at least one cell runs.
    if (dataArgs.length === 2 && argClassif[1].cellType?.prim === 'boolean'
        && (!outerShape || outerShape.every((n: any) => n > 0))
        && broadcastHeadOpName(head) === 'checked') {
      checkFixedCondition(dataArgs[1], scopes);
    }

    // Phase 4: resolve cell-result type via the callable.
    let cellTypes = argClassif.map((c) => c.cellType);
    let cellSources = dataArgs;
    const fn = args[0];
    const iface = inferExpr(fn, scopes);
    if (!kwNames.length && T.isCallable(iface) && !T.acceptsPositional(iface, cellTypes.length)) {
      const row = cellTypes.length === 1 && cellTypes[0];
      const decision = row?.kind === 'record'
        && require('./builtin-param-names.ts').namedDecision(iface, Object.keys(row.fields));
      if (!decision?.order) {
        diagnostics.push({ severity: 'error', loc: expr.loc,
          message: 'broadcast: inputs do not match the callable interface' });
        return T.failed('broadcast input interface');
      }
      cellTypes = decision.order.map((name: string) => row.fields[name]);
      cellSources = decision.order.map((name: string) => splatFieldSource(dataArgs[0], name));
      dataNames = decision.order;
    }
    // Domain gate first: a §07 collection-domain head over a scalar cell is
    // a static error, not a type to infer. Runs before the callable is
    // resolved so the diagnostic names the domain rather than whatever the
    // head's signature slot happens to accept — several of these heads
    // declare `any()` in `types.ts` (the type AST cannot say "array of any
    // rank"), which is what let a scalar cell type-check and produce a
    // silent whole-collection answer.
    if (refuseCollectionDomainHead(expr, fn, cellTypes, argClassif)) {
      return T.failed('broadcast: collection-domain head over a scalar element');
    }
    // A broadcast over nested arrays hands the head a cell this typing peels one layer short of the
    // runtime's, so the §07 operator domains do not judge operators applied to such a cell.
    const nestedCells = dataTypes.some((t: any) => t?.kind === 'array' && t.elem?.kind === 'array');
    let elem: any = T.deferred();
    if (nestedCells) operatorDomainsOff++;
    const outerSpan = broadcastSpan;
    broadcastSpan = expr.loc || dataArgs[0]?.loc || outerSpan;
    try {
    if (isRecordHead && kwNames.length > 0) {
      // §04: a bare record head has the same row schema as record-returning
      // functions, even when no cell runs because the broadcast is empty.
      elem = T.record(Object.fromEntries(kwNames.map((name, i) => [name, cellTypes[i]])));
    } else if (builtinLocscale) {
      elem = inferMeasureHeadCellResult('locscale', cellTypes);
    } else if (fn && fn.kind === 'call' && fn.op === 'functionof'
        && fn.body && Array.isArray(fn.params)) {
      const localScope = new Map<string, any>();
      for (let i = 0; i < fn.params.length && i < cellTypes.length; i++) {
        localScope.set(fn.params[i], cellTypes[i]);
      }
      elem = inferExpr(fn.body, scopes.concat([localScope]));
    } else if (fn && fn.kind === 'ref') {
      // Any ref: a module-local binding, a cross-module member, or a
      // callable-typed parameter of an enclosing reification. §04 ties the
      // result to WHAT the head is, not to where it was written.
      const calleeType: any = inferExpr(fn, scopes);
      if (T.isCallable(calleeType)) {
        const builtin = fn.ns === 'self' && !loweredModule.bindings.has(fn.name)
          ? inferMeasureHeadCellResult(fn.name, cellTypes) : null;
        elem = builtin || calleeType.result;
        if (calleeType.kind === 'function') {
          const kwargs: Record<string, any> = {};
          for (let i = 0; i < cellTypes.length; i++) {
            const name = dataNames?.[i] || calleeType.inputs?.[i]?.name;
            if (name) kwargs[name] = { __splatType: cellTypes[i], __splatExpr: cellSources[i] };
          }
          elem = inferUserCall({ kind: 'call', target: fn, args: [], kwargs, loc: expr.loc }, scopes);
        }
      } else {
        // Not a user-defined callable binding. A bare builtin
        // measure-producing head (`Normal`, `Binomial`, …) shadows to
        // `failed`/non-callable here; treat it as the kernel it is and
        // infer the head applied to the per-cell arg types, so the
        // measure-wrap below tightens `Normal.(…)` to an array-valued
        // measure (spec §04/§06; engine-concepts §19). This is also what
        // lets a `(n,p) -> Binomial.(n,p)` lambda reify to a kernel:
        // its body's broadcast now types as a measure, so inferReification
        // makes the lambda a kernelType rather than a function.
        const headResult = (fn.ns === 'self')
          ? inferMeasureHeadCellResult(fn.name, cellTypes) : null;
        if (headResult) elem = headResult;
        else return T.deferred();
      }
    } else {
      // Computed/dynamic head, or anything not matching the forms above
      // — conservative defer (downstream consumers accept a deferred
      // broadcast result via the passthrough).
      return T.deferred();
    }
    if (elem && elem.kind === 'failed') return T.failed('broadcast cascade');
    if (argClassif.some((c) => c.unknownShape)) {
      if (!hasCollection) {
        // Keep a generic kernel callable measure-valued without claiming its
        // variate is scalar. A value broadcast likewise has no proven shape.
        return elem?.kind === 'measure' ? T.measure(T.deferred()) : T.deferred();
      }
      // A known collection fixes the outer rank, but its singleton axes
      // can still expand when the unknown argument's shape becomes known.
      outerShape = outerShape!.map((dim) => dim === 1 ? '%dynamic' : dim);
    }

    // Kernel-broadcast result type (spec §04 "broadcast(kernel, ...)
    // returns an array-valued measure: the independent product measure
    // of the kernel applications at each array position"). At the type
    // level: a measure over an array whose shape is the broadcast outer
    // shape and whose element type is the kernel's per-cell variate
    // type. Mirrors how iid is typed (see inferIid).
    //
    // P2 — populate the three-shape decomposition. The outer broadcast
    // shape is `batchShape` (conditionally-independent cells, NOT iid
    // replicates per Pyro/TFP convention); the inner kernel's
    // `eventShape` carries through; sampleShape stays empty.
    if (elem && elem.kind === 'measure') {
      // The distribution signature does not capture vector lengths. Match
      // its length parameter to a cell, including through a direct wrapper.
      if (elem.domain?.kind === 'array' && elem.domain.rank === 1) {
        const head = resolveBindingRefs(fn);
        const reif = head?.op === 'functionof' ? head : null;
        const op = reif?.body?.op ?? (head?.ns === 'self' ? head.name : null);
        const spec = MULTIVARIATE_VECTOR_DIST_LEN[op];
        if (spec) {
          const [name, pos] = spec;
          let arg = cellTypes[pos];
          if (reif) {
            const source = reif.body.kwargs?.[name] ?? reif.body.args?.[pos];
            arg = source?.kind === 'ref' ? cellTypes[reif.params.indexOf(source.name)] : null;
          }
          if (arg?.kind === 'array' && arg.rank === 1) {
            elem = { ...elem, domain: { ...elem.domain, shape: arg.shape.slice() } };
          }
        }
      }
      if (!hasCollection) return elem;   // no outer axis ⇒ single call
      const batchShape = outerShape!.slice();
      const eventShape = Array.isArray(elem.eventShape) ? elem.eventShape.slice() : [];
      const sampleShape = Array.isArray(elem.sampleShape) ? elem.sampleShape.slice() : [];
      return T.measure(
        T.array(outerShape!.length, outerShape!.slice(), elem.domain),
        { sampleShape, batchShape, eventShape });
    }

    } finally {
      broadcastSpan = outerSpan;
      if (nestedCells) operatorDomainsOff--;
    }
    // Phase 5: combine for the value-broadcast (non-kernel) case.
    const concrete = elem && elem.kind !== 'deferred' && elem.kind !== 'any';
    if (!hasCollection) {
      // No collection args ⇒ single call; result = cell-result.
      return concrete ? elem : T.deferred();
    }
    if (elem?.kind === 'record') {
      if (outerShape!.length !== 1) {
        diagnostics.push({ severity: 'error', loc: expr.loc,
          message: 'record-valued broadcast requires one axis (spec §04)' });
        return T.failed('multi-axis record broadcast');
      }
      return recordRowsTable(elem, outerShape![0]);
    }
    // Default to real for unknown cell types — broadcast is by design
    // numeric, and downstream consumers (viewer plot-routing, materialise
    // shape checks) need a concrete elem to dispatch on. This matches the
    // assumption every other broadcast path in the engine already makes.
    const elemFinal = concrete ? elem : T.REAL;
    return T.array(outerShape!.length, outerShape!.slice(), elemFinal);
  }

  function inferArith2(expr: any, scopes: any): any {
    const args = expr.args || [];
    if (args.length !== 2) return arityError(expr.op, 2, args.length, expr.loc);
    const aT: any = inferExpr(args[0], scopes);
    const bT: any = inferExpr(args[1], scopes);
    if (aT.kind === 'failed' || bT.kind === 'failed') return T.failed(expr.op + ' cascade');
    // `div` / `mod` (elementary) and `pow` (operator-equivalent, "scalars")
    // are scalar-only in §07, so only `add` / `sub` / `mul` reach unifyArith's
    // array and broadcast cases.
    if (SCALAR_ONLY_OPS.has(expr.op)) {
      const refused = checkScalarOnlyOperands(expr.op, [aT, bT], args);
      if (refused) return refused;
    }
    // §07 "Operator-equivalent functions" Domains cells, stated once in operator-domains.ts.
    if (expr.op === 'add' || expr.op === 'sub' || expr.op === 'mul' || expr.op === 'pow') {
      const refused = operatorDomainError(expr.op, [aT, bT], expr.loc);
      if (refused) return refused;
    }
    // `mod` and `div` are integer-domain (spec §07: `mod(a, b) = a − b·⌊a/b⌋`,
    // `div(a, b) = ⌊a/b⌋`, both over `integers` with `b ≠ 0`). The general
    // arith ladder (unifyArith) admits reals, so enforce the integer
    // restriction here: a real (or complex) operand is a static error rather
    // than a silent fractional result. Real division is the separate `divide`
    // op, which keeps its `(real, real) → real` signature and is NOT checked.
    // Booleans embed into integers (spec §03 `booleans ⊂ integers ⊂ reals`),
    // so they pass; deferred/any/type-var operands are left to runtime (can't
    // disprove integer statically). The `b ≠ 0` precondition is NOT enforced
    // statically — a zero divisor yields a non-finite IEEE result at runtime.
    if (expr.op === 'mod' || expr.op === 'div') {
      const elemPrim = (t: any): string | null => {
        if (!t) return null;
        if (t.kind === 'scalar') return t.prim;
        if (t.kind === 'array') return elemPrim(t.elem);
        return null;
      };
      const operands = [aT, bT];
      for (let i = 0; i < operands.length; i++) {
        const p = elemPrim(operands[i]);
        if (p === 'real' || p === 'complex') {
          diagnostics.push({
            severity: 'error',
            message: expr.op + ': operands must be integer (spec §07 integer '
              + 'domain), but argument ' + (i + 1) + ' has type '
              + T.show(operands[i]) + (expr.op === 'div'
                ? ' — use `divide` for real division' : ''),
            loc: (args[i] && args[i].loc) || expr.loc,
          });
          return T.failed(expr.op + ' non-integer operand');
        }
      }
    }
    if (expr.op === 'mul') {
      // A product can contract or add axes. Neither operand alone determines
      // its rank, so do not adopt the other operand's type via unifyArith.
      if (isGuess(aT) || isGuess(bT)) return T.deferred();
      const products = transposedProduct(aT, bT);
      if (products) return products;
    }
    const r: any = T.unifyArith(aT, bT, new Map());
    if (r == null) {
      diagnostics.push({
        severity: 'error',
        message: expr.op + ': operand types ' + T.show(aT) + ' and '
          + T.show(bT) + ' are not numerically compatible',
        loc: expr.loc,
      });
      return T.failed(expr.op + ' shape mismatch');
    }
    // `unifyArith` takes the other operand's type when one is unresolved; that is a guess, which
    // the §07 domains must not judge later.
    const guess = isGuess(aT) || isGuess(bT);
    return guess ? asGuess(r.result) : r.result;
  }

  // The result of the `mul` pairs §07 lists with a transposed vector: the inner product
  // (transposed vector, vector) is a scalar, the outer product (vector, transposed vector) a
  // matrix, and (transposed vector, matrix) or a scalar on either side a transposed vector.
  // Null for every other pair.
  function transposedProduct(aT: any, bT: any): any {
    const ka = operandKind(aT), kb = operandKind(bT);
    const elem = (): any => {
      const joined: any = T.unifyArith(leafOf(aT), leafOf(bT), new Map());
      return joined ? joined.result : T.REAL;
    };
    if (ka === 'tvector' && kb === 'vector') return elem();
    if (ka === 'vector' && kb === 'tvector') {
      return T.array(2, [extentOf(aT, 0) ?? '%dynamic', extentOf(bT, 0) ?? '%dynamic'], elem());
    }
    if (ka === 'tvector' && kb === 'matrix') return T.tvector(extentOf(bT, 1) ?? '%dynamic', elem());
    if (ka === 'scalar' && kb === 'tvector') return T.tvector(extentOf(bT, 0) ?? '%dynamic', elem());
    if (ka === 'tvector' && kb === 'scalar') return T.tvector(extentOf(aT, 0) ?? '%dynamic', elem());
    return null;
  }
  function leafOf(t: any): any {
    return t && (t.kind === 'array' || t.kind === 'tvector') ? leafOf(t.elem) : t;
  }

  // A violation of an operator-equivalent function's §07 domain, reported at the call.
  let operatorDomainsOff = 0;
  // The span of the enclosing `broadcast`: its per-cell call of a builtin head is a synthesised
  // body that carries no span of its own.
  let broadcastSpan: any = null;
  function operatorDomainError(op: string, types: any[], loc: any, refusesEvaluation = false): any {
    if (operatorDomainsOff > 0) return null;
    loc = loc || broadcastSpan;
    const why = operatorDomainViolation(op, types);
    if (!why) return null;
    diagnostics.push({ severity: 'error', message: why, loc, ...(refusesEvaluation ? { refusesEvaluation: true } : {}) });
    return T.failed(op + ' outside its domain');
  }

  function inferArith1(expr: any, scopes: any) {
    const args = expr.args || [];
    if (args.length !== 1) return arityError(expr.op, 1, args.length, expr.loc);
    const aT = inferExpr(args[0], scopes);
    if (aT.kind === 'failed') return T.failed(expr.op + ' cascade');
    // §07's elementary functions are scalar-only, so only `neg` / `pos` reach
    // the array lift below.
    if (SCALAR_ONLY_OPS.has(expr.op)) {
      const refused = checkScalarOnlyOperands(expr.op, [aT], args);
      if (refused) return refused;
    }
    if (expr.op === 'neg') {
      const refused = operatorDomainError('neg', [aT], expr.loc);
      if (refused) return refused;
    }
    // §07 lists only real domains for these rows (log2, log10, floor, …).
    if (_leafPrim(aT) === 'complex' && !COMPLEX_VALUED_OPS.has(expr.op)
        && !(expr.op === 'neg' || expr.op === 'pos' || expr.op === 'abs' || expr.op === 'abs2')) {
      diagnostics.push({ severity: 'error', message: expr.op + ': arg 1 expects real, got complex', loc: args[0].loc });
      return T.failed(expr.op + ' complex operand');
    }
    // Scalar in → scalar out; array in → array out (shape preserved).
    // Per-op element-type rule:
    //   - INT_CAST  (floor/ceil/round): real → integer.
    //   - PRESERVING (neg/pos/abs/abs2): preserve integer/real
    //     unchanged; complex → real for abs/abs2 (modulus is real-
    //     valued), preserve for neg/pos (negation/identity of a
    //     complex is complex). Spec §03's scalar hierarchy
    //     (booleans ⊂ integers ⊂ reals): unary negation of an
    //     integer is mathematically an integer. Widening to real
    //     here (the pre-2026-05-29 behaviour) made `-3` mismatch
    //     `28` in an array-literal element unification — see
    //     commit 5c889a5's literal-fold workaround. With the
    //     element-type preserved we no longer need that workaround
    //     to clear the unification.
    //   - the rest: real, or complex for a complex argument of a
    //     COMPLEX_VALUED_OPS row.
    const isIntCast    = (expr.op === 'floor' || expr.op === 'ceil' || expr.op === 'round');
    const isPreserving = (expr.op === 'neg' || expr.op === 'pos'
                          || expr.op === 'abs' || expr.op === 'abs2');
    function elemTypeFor(scalarPrim: string): any {
      if (isIntCast) return T.INTEGER;
      if (isPreserving) {
        if (scalarPrim === 'integer') return T.INTEGER;
        if (scalarPrim === 'complex') {
          // abs/abs2 of complex → real; neg/pos of complex → complex.
          return (expr.op === 'abs' || expr.op === 'abs2') ? T.REAL : T.COMPLEX;
        }
        return T.REAL;
      }
      if (scalarPrim === 'complex' && COMPLEX_VALUED_OPS.has(expr.op)) return T.COMPLEX;
      return T.REAL;
    }
    function liftElemwise(t: any): any {
      if (t.kind === 'scalar') return elemTypeFor(t.prim);
      if (t.kind === 'array')  return T.array(t.rank, t.shape.slice(),
                                              liftElemwise(t.elem));
      if (t.kind === 'deferred' || t.kind === 'any' || t.kind === 'var') return t;
      return null;
    }
    const out = liftElemwise(aT);
    if (out == null) {
      diagnostics.push({
        severity: 'error',
        message: expr.op + ': operand must be numeric (scalar or array of scalars), got ' + T.show(aT),
        loc: args[0].loc,
      });
      return T.failed(expr.op + ' bad operand');
    }
    return isGuess(aT) ? asGuess(out) : out;
  }

  // divide(a, b) — §07 "Operator-equivalent functions": "scalars, array-scalar,
  // transposed-vector–scalar (real or complex)". The dividend carries the
  // shape; the divisor is a scalar in all three forms, so a non-scalar arg 2
  // is refused (§07 lists no scalar-array or array-array division — that
  // spelling is `divide.(a, b)`).
  function inferDivide(expr: any, scopes: any): any {
    // No `|| []` fallback: the parser always populates `args` on a call node,
    // and the unreachable arm reads as an uncovered branch.
    const args = expr.args;
    if (args.length !== 2) return arityError('divide', 2, args.length, expr.loc);
    const aT: any = inferExpr(args[0], scopes);
    const bT: any = inferExpr(args[1], scopes);
    if (aT.kind === 'failed' || bT.kind === 'failed') return T.failed('divide cascade');
    const refused = operatorDomainError('divide', [aT, bT], expr.loc);
    if (refused) return refused;
    if (isGuess(aT)) return T.deferred();
    if (!_isNonScalarOperand(aT)) {
      // Scalar quotient: real, or complex when either operand is (§07 "real or complex").
      const joined: any = T.unifyArith(aT, bT, new Map());
      if (joined == null || joined.result?.kind !== 'scalar') return inferGenericCall(expr, scopes);
      return joined.result.prim === 'complex' ? T.COMPLEX : T.REAL;
    }
    // Array-scalar / tvector-scalar: the quotient keeps the dividend's shape.
    // Element type promotes through the same numeric ladder as the scalar
    // form, so a complex operand on either side gives a complex quotient.
    function leafElem(t: any): any {
      if (t.kind === 'array' || t.kind === 'tvector') return leafElem(t.elem);
      return t;
    }
    const elemR: any = T.unifyArith(leafElem(aT), bT, new Map());
    if (elemR == null) {
      diagnostics.push({
        severity: 'error',
        message: 'divide: operand types ' + T.show(aT) + ' and ' + T.show(bT)
          + ' are not numerically compatible',
        loc: expr.loc,
      });
      return T.failed('divide element type');
    }
    // §07's quotient is real (or complex) even over an integer dividend, so an
    // integer leaf widens rather than staying integer.
    const elem = (elemR.result && elemR.result.kind === 'scalar'
                  && elemR.result.prim === 'complex') ? T.COMPLEX : T.REAL;
    function rebuild(t: any): any {
      if (t.kind === 'array') return T.array(t.rank, t.shape.slice(), rebuild(t.elem));
      if (t.kind === 'tvector') return T.tvector(t.length, rebuild(t.elem));
      return elem;
    }
    return rebuild(aT);
  }

  function inferComparison(expr: any, scopes: any): any {
    // §07 gives every comparison the domain `reals` — scalars only,
    // unlike `add`/`sub` whose domain column reads "scalars or arrays of
    // same shape". With §05's "No implicit operator broadcasting", an
    // array operand reaches a comparison only through `broadcast`
    // (`gt.(v, s)`, `v .> s`), which the elementwise value-ops impls
    // already serve. Refuse it here: ARITH_OPS.gt is scalar `a > b`, so
    // an accepted array collapsed to a scalar `false` while this
    // function typed the result as a boolean array.
    const args = expr.args || [];
    if (args.length !== 2) return arityError(expr.op, 2, args.length, expr.loc);
    const aT: any = inferExpr(args[0], scopes);
    const bT: any = inferExpr(args[1], scopes);
    if (aT.kind === 'failed' || bT.kind === 'failed') return T.failed(expr.op + ' cascade');
    for (let i = 0; i < 2; i++) {
      const t = i === 0 ? aT : bT;
      if (t.kind === 'array') {
        diagnostics.push({
          severity: 'error',
          message: expr.op + ': arg ' + (i + 1) + ' expects a scalar, got '
            + T.show(t) + ' — comparisons are scalar-only (spec §07); apply one '
            + 'elementwise with broadcast, as `' + expr.op + '.(a, b)`',
          loc: args[i].loc || expr.loc,
        });
        return T.failed(expr.op + ' array operand');
      }
    }
    const refused = operatorDomainError(expr.op, [aT, bT], expr.loc);
    if (refused) return refused;
    const r: any = T.unifyArith(aT, bT, new Map());
    if (r == null) {
      diagnostics.push({
        severity: 'error',
        message: expr.op + ': operand types ' + T.show(aT) + ' and '
          + T.show(bT) + ' are not comparable',
        loc: expr.loc,
      });
      return T.failed(expr.op + ' shape mismatch');
    }
    // Result is boolean with the same shape as r.result.
    if (r.result.kind === 'array') {
      return T.array(r.result.rank, r.result.shape.slice(), T.BOOLEAN);
    }
    return T.BOOLEAN;
  }

  // ---- iid: shape-aware `iid(M, n)` ---------------------------------
  //
  // Per spec §sec:iid: produces measure<array<1, [n], M.domain>> when
  // n is statically known; %dynamic otherwise. We resolve n via
  // literal and binding-ref folding so common cases (`n = 10;
  // iid(M, n)`) yield concrete shapes for downstream shape checks.
  // pushfwd(f, M) — pushforward of measure / kernel M through fn f
  // (spec §06). Result type tracks arg 2:
  //   - M a measure → result is a measure (over f's codomain).
  //   - M a kernel  → result is a kernel (same kernel inputs, new
  //                   codomain measure).
  //   - otherwise   → defer (no specific check; downstream
  //                   classifier validates structural shape).
  //
  // The variate type of f's codomain isn't statically tracked
  // here — defaults to real, which covers the common case (most
  // pushfwd uses produce real-valued measures: log-Cauchy, Pareto-
  // via-exp, affine-transformed Normals). Per-call bijection
  // annotations could later refine this; the classifier validates
  // the f / M shapes structurally at routing time.
  // Vector/matrix forms and scoped callbacks retain locscale until lift.
  // Scalar affine arithmetic may promote a discrete base's numeric type.
  function inferLocscale(expr: any, scopes: any): any {
    const args = expr.args || [];
    if (args.length !== 3) return arityError('locscale', '3', args.length, expr.loc);
    const baseT = inferExpr(args[0], scopes);  // base measure
    const shiftT = inferExpr(args[1], scopes);
    const scaleT = inferExpr(args[2], scopes);
    // §07 `add` takes operands of one shape, so x ↦ scale·x + shift over a
    // vector variate needs a vector shift. The dotted form refuses alike.
    const domainKind = T.isMeasure(baseT) ? baseT.domain?.kind : null;
    if (shiftT?.kind === 'scalar' && (domainKind === 'array' || domainKind === 'table'
        || domainKind === 'record' || domainKind === 'tuple')) {
      return locscaleScalarShiftError(expr.loc);
    }
    const n = domainKind === 'array' && baseT.domain.rank === 1 ? baseT.domain.shape?.[0] : null;
    const k = shiftT?.kind === 'array' && shiftT.rank === 1 ? shiftT.shape?.[0] : null;
    if (Number.isInteger(n) && Number.isInteger(k) && n !== k) {
      diagnostics.push({ severity: 'error', loc: expr.loc,
        message: 'locscale: a shift of length ' + k + ' does not match the variate of length ' + n
          + '; shift and scale must be value-compatible with the variate (spec §06)' });
      return T.failed('locscale shift length');
    }
    return locscaleType(baseT, shiftT, scaleT);
  }

  function locscaleScalarShiftError(loc: any): any {
    diagnostics.push({ severity: 'error', loc,
      message: 'locscale: a scalar shift is incompatible with a non-scalar '
        + 'variate (spec §06); use iid(locscale(M, shift, scale), size) '
        + 'for independent scalar location-scale transforms' });
    return T.failed('locscale scalar shift over non-scalar variate');
  }

  /** §06 affine result type, shared by scalar and broadcast cell inference. */
  function locscaleType(baseT: any, shiftT: any, scaleT: any): any {
    // Preserve the shape of a non-scalar base. When the base is unresolved,
    // defer rather than fabricating a scalar measure for a vector variate.
    if (T.isMeasure(baseT)) {
      if (baseT.domain?.kind === 'scalar' && shiftT?.kind === 'scalar'
          && scaleT?.kind === 'scalar') {
        const product = T.unifyArith(baseT.domain, scaleT, new Map());
        const result = product && T.unifyArith(product.result, shiftT, product.subst);
        if (result) return T.measure(result.result, { mass: baseT.mass });
      }
      return baseT;
    }
    return T.deferred();
  }

  // A bare built-in `f` (or a bijection whose forward is one) maps the variate
  // as `f(x)`, so its §07 domain decides the codomain. A scalar-domain `f` over
  // an array variate is ill-typed: the elementwise map is the broadcast, which
  // the model writes as `fn(f.(_))` (§04 "Broadcasting"). An array-domain `f`
  // such as `neg` gives its own codomain for the variate.
  function _builtinMapCodomain(fExpr: any, inputType: any, scopes: any, loc: any): any {
    const head = forwardMap(fExpr);
    if (!head || head.kind !== 'ref' || head.ns !== 'self'
        || loweredModule.bindings.has(head.name)) return null;
    const name = head.name;
    if (SCALAR_ONLY_OPS.has(name) && _isNonScalarOperand(inputType)) {
      diagnostics.push({
        severity: 'error', loc,
        message: 'pushfwd: the map `' + name + '` takes a scalar, and the base measure\'s '
          + 'variate is ' + T.show(inputType) + '; write the elementwise map `fn('
          + name + '.(_))` (spec §04 "Broadcasting")',
        refusesEvaluation: true,
      });
      return T.failed('pushfwd scalar map over an array');
    }
    const param = '%pushfwd_variate';
    const scope = new Map([[param, inputType]]);
    const savedLen = diagnostics.length;
    const t: any = inferExpr({ kind: 'call', op: name, args: [{ kind: 'ref', ns: '%local', name: param }] },
      scopes.concat([scope]));
    diagnostics.length = savedLen;
    return T.isValue(t) ? t : null;
  }

  /** §06 tilt keeps B's variate and a common named kernel interface. */
  function inferTilt(expr: any, scopes: any): any {
    const args = expr.args || [];
    if (args.length !== 2) return arityError('tilt', 2, args.length, expr.loc);
    const parts = args.map((a: any) => jointComponent(a, scopes, 'tilt operand', a.loc));
    if (parts.some((p: any) => !p || p.failed)) return T.failed('tilt operand');
    const [m, b] = parts;
    if (T.unify(m.domain, b.domain, new Map()) == null) {
      diagnostics.push({ severity: 'error', loc: expr.loc,
        message: 'tilt: operands must have the same variate type and shape (spec §06)' });
      return T.failed('tilt variate');
    }
    if (m.inputs.length && b.inputs.length
        && (m.inputs.length !== b.inputs.length || m.inputs.some((a: any) => {
          const other = b.inputs.find((x: any) => x.name === a.name);
          return !other || T.unify(a.type, other.type, new Map()) == null;
        }))) {
      diagnostics.push({ severity: 'error', loc: expr.loc,
        message: 'tilt: non-nullary operands must have the same named input interface (spec §06)' });
      return T.failed('tilt interface');
    }
    const inputs = unionKernelInputs([m.inputs, b.inputs]);
    const result = T.measure(b.domain, { mass: T.MASS_NORMALIZED });
    return inputs.length ? T.kernelType(inputs, result) : result;
  }

  function inferPushfwd(expr: any, scopes: any): any {
    const args = expr.args || [];
    if (args.length < 2) return arityError('pushfwd', 'at least 2', args.length, expr.loc);
    const hasExtras = args.length > 2 || Object.keys(expr.kwargs || {}).length > 0;
    // arg 0 is the function, applied as `f(x)` to the variate (§04 "Explicit
    // callback parameters"). A callable of several inputs takes a record,
    // table or tuple variate by auto-splatting and refuses any other variate,
    // so its check waits for the base measure's domain.
    inferExpr(args[0], scopes);
    const m2 = inferExpr(args[1], scopes);
    const codomain = (domain: any) => {
      if (!hasExtras && isGuess(domain)) return null;
      if (!hasExtras && bareBuiltinCallable(forwardMap(args[0]), scopes)) {
        return _builtinMapCodomain(args[0], domain, scopes, expr.loc);
      }
      const extras = args.slice(2), keywords = expr.kwargs || {};
      const inputs = additionalInputs(args[0], [domain], extras, keywords, scopes, 'pushfwd', expr.loc);
      if (!inputs) return T.failed('pushfwd additional arguments');
      const before = diagnostics.length;
      const cod = inferCallback(args[0], inputs, scopes, 'pushfwd', expr.loc);
      reportCallErrors(before, expr.loc);
      const fn = resolveBindingRefs(args[0]);
      if (hasExtras && fn?.op === 'bijection') {
        // The inverse and the log-volume bind the same additional arguments.
        const inverse = additionalInputs(fn.args[1], [cod], extras, keywords, scopes, 'pushfwd inverse', expr.loc);
        if (inverse) inferCallback(fn.args[1], inverse, scopes, 'pushfwd inverse', expr.loc);
        const lv = inferExpr(fn.args[2], scopes);
        if (lv?.kind !== 'scalar') {
          const volume = additionalInputs(fn.args[2], [domain], extras, keywords, scopes, 'pushfwd logvolume', expr.loc);
          if (volume) inferCallback(fn.args[2], volume, scopes, 'pushfwd logvolume', expr.loc);
        }
      }
      return cod?.kind === 'failed' || T.isValue(cod) ? cod : null;
    };
    if (T.isMeasure(m2)) {
      const cod = codomain(m2.domain);
      if (cod?.kind === 'failed') return cod;
      // An unknown base variate cannot prove a scalar pushforward codomain.
      return T.measure(cod || (['deferred', 'any'].includes(m2.domain?.kind) ? T.deferred() : T.REAL));
    }
    if (m2 && m2.kind === 'kernel') {
      // pushfwd acts on the kernel's OUTPUT measures (spec §06); preserve the
      // input signature, specialize the output variate to f's codomain.
      const outMeasure = m2.result;
      const baseDomain = (outMeasure && T.isMeasure(outMeasure)) ? outMeasure.domain : null;
      const cod = baseDomain ? codomain(baseDomain) : null;
      if (cod?.kind === 'failed') return cod;
      return { ...m2, result: T.measure(cod || T.REAL) };
    }
    if (m2 && m2.kind === 'failed') return T.failed('pushfwd cascade');
    // Permissive default — pushfwd OUTSIDE measure/kernel context
    // (e.g. inside a `fn(...)` body whose arg-types haven't been
    // resolved yet) defers rather than erroring.
    return T.deferred();
  }

  // §04 "Interface adaptation": relabel maps values to named fields and
  // lifts the same mapping to measure variates and callable results.
  function inferRelabel(expr: any, scopes: any): any {
    const args = expr.args || [];
    if (args.length !== 2) return arityError('relabel', '2', args.length, expr.loc);
    const baseT: any = inferExpr(args[0], scopes);
    inferExpr(args[1], scopes);  // names — infer so any refs resolve
    const names = literalStringVector(args[1]);
    const counted = relabelCountError(baseT, names, expr.loc);
    if (counted) return counted;
    return relabelType(baseT, names);
  }

  // §04: relabel gives one name per array element or record field (one name
  // wraps a scalar). A static count that differs has no reading, so refuse it
  // here rather than let a density walk fail on the leftover components.
  function relabelCountError(baseT: any, names: string[] | null, loc: any): any {
    if (names == null) return null;
    let t: any = baseT;
    if (T.isMeasure(t)) t = t.domain;
    else if (t && (t.kind === 'function' || t.kind === 'kernel')) t = T.isMeasure(t.result) ? t.result.domain : t.result;
    if (!t) return null;
    let count: any = null;
    if (t.kind === 'array' && t.rank === 1 && typeof t.shape[0] === 'number') count = t.shape[0];
    else if (t.kind === 'record') count = Object.keys(t.fields || {}).length;
    else if (t.kind === 'table') count = Object.keys(t.columns || {}).length;
    else if (t.kind === 'scalar') count = 1;
    if (count == null || count === names.length) return null;
    diagnostics.push({
      severity: 'error',
      message: 'relabel: ' + names.length + ' name' + (names.length === 1 ? '' : 's') + ' for '
        + T.show(t) + ', which has ' + count + ' component' + (count === 1 ? '' : 's')
        + '; give one name per array element or record field (spec §04 "Interface adaptation")',
      loc,
    });
    return T.failed('relabel name count');
  }

  function relabelType(baseT: any, names: string[] | null): any {
    if (T.isMeasure(baseT)) return T.measure(relabelType(baseT.domain, names), { mass: baseT.mass });
    if (baseT && (baseT.kind === 'function' || baseT.kind === 'kernel')) {
      return { ...baseT, result: relabelType(baseT.result, names) };
    }
    if (baseT && baseT.kind === 'failed')      return T.failed('relabel cascade');
    if (baseT && (baseT.kind === 'deferred' || baseT.kind === 'any')) return T.deferred();
    // value → record (spec §04 lines 482-507). When the names arg is a
    // literal [n1, n2, ...] (lowered as `vector(<string lit>, …)`) build a
    // field-typed record so downstream `get_field` sees the actual fields:
    //   - array base   → field per name, each the array element type;
    //   - record base  → rename existing field types by position;
    //   - scalar base  → single field carrying the scalar type.
    // Without literal names (dynamic), DEFER (permissive — matches the
    // pre-rule behaviour) rather than fabricating an empty / wrong record.
    if (T.isValue(baseT)) {
      if (names == null || names.length === 0) return T.deferred();
      const fields: Record<string, any> = {};
      if (baseT.kind === 'array') {
        const elemT = baseT.elem || T.deferred();
        for (const n of names) fields[n] = elemT;
        return T.record(fields);
      }
      if (baseT.kind === 'record' || baseT.kind === 'table') {
        const oldVals = Object.values(baseT.fields || baseT.columns || {});
        if (oldVals.length !== names.length) return T.deferred();
        names.forEach((n: string, i: number) => { fields[n] = oldVals[i]; });
        return baseT.kind === 'table' ? T.table(fields, baseT.nrows) : T.record(fields);
      }
      // scalar (or other single value) → single-field record.
      if (names.length === 1) { fields[names[0]] = baseT; return T.record(fields); }
      return T.deferred();
    }
    return T.deferred();
  }

  // Read a names argument that is a literal string vector — the lowered
  // form `vector(<string lit>, …)` (or a bare array IR). The `call`/`vector`
  // shape is the lowerer's output for a string ArrayLiteral (e.g. `["x","y"]`).
  // Returns the list of names, or null when any element isn't a static string literal.
  function literalStringVector(arg: any): string[] | null {
    if (!arg || arg.kind !== 'call' || arg.op !== 'vector' || !Array.isArray(arg.args)) {
      return null;
    }
    const out: string[] = [];
    for (const el of arg.args) {
      if (!el || el.kind !== 'lit' || typeof el.value !== 'string') return null;
      out.push(el.value);
    }
    return out;
  }

  function inferIid(expr: any, scopes: any): any {
    const args = expr.args || [];
    if (args.length < 2) return arityError('iid', '≥2', args.length, expr.loc);
    const measureT: any = inferExpr(args[0], scopes);
    if (!T.isMeasure(measureT)) {
      if (measureT && measureT.kind === 'failed') return T.failed('iid cascade');
      diagnostics.push({
        severity: 'error',
        message: 'iid: arg 1 expects a measure, got ' + T.show(measureT),
        loc: args[0].loc,
      });
      return T.failed('iid bad measure');
    }
    // Resolve dimensions: walk each n arg and try to fold to an
    // integer literal. Refs to integer-typed bindings remain
    // %dynamic for now (full constant folding via resolveConstant
    // could be promoted from orchestrator if we want).
    //
    // New spec: arg 1 may be a single positive int OR a vector of
    // positive ints. The vector-literal form (lowered as `vector(...)`)
    // is unpacked into per-axis dims here so downstream shape checks
    // see concrete dims. A fixed vector binding uses the shape resolver.
    const dims: any[] = [];
    let dimArgs = args.slice(1);
    if (dimArgs.length === 1
      && dimArgs[0].kind === 'call'
      && dimArgs[0].op === 'vector'
      && Array.isArray(dimArgs[0].args)) {
      dimArgs = dimArgs[0].args;
    }
    for (let i = 0; i < dimArgs.length; i++) {
      const arg = dimArgs[i];
      const dT = inferExpr(arg, scopes);
      // Type-check: each dim must be integer-promotable. Allow an
      // integer-array second arg too (the non-literal vector case).
      const s = T.unify(T.INTEGER, dT, new Map());
      if (s == null) {
        // Permit `iid(M, sizes)` where `sizes` is an integer array.
        if (dimArgs.length === 1 && dT && dT.kind === 'array') {
          dims.push(...(resolveIntegerVectorShape(arg) ?? ['%dynamic']));
          continue;
        }
        diagnostics.push({
          severity: 'error',
          message: 'iid: dim ' + (i + 1) + ' expects integer, got ' + T.show(dT),
          loc: arg.loc,
        });
        return T.failed('iid bad dim');
      }
      const resolved = resolveIntegerShape(arg);
      dims.push(resolved != null ? resolved : '%dynamic');
    }
    const rank = dims.length;
    // P2 — populate the sample-shape decomposition. iid prepends its
    // own dims to the inner measure's sampleShape (so nested iid
    // stacks: `iid(iid(M, 5), 3)` carries sampleShape = [3, 5]).
    // batchShape and eventShape pass through from the inner measure.
    const innerSample = Array.isArray(measureT.sampleShape) ? measureT.sampleShape : [];
    const sampleShape = dims.concat(innerSample);
    const batchShape  = Array.isArray(measureT.batchShape)  ? measureT.batchShape.slice()  : [];
    const eventShape  = Array.isArray(measureT.eventShape)  ? measureT.eventShape.slice()  : [];
    // G1 (spec §03): an array of records IS a table — type a single-axis iid
    // over a record-domain measure as table(columns = M's record fields,
    // nrows = n) so the variate unifies with table-typed data bindings.
    // Multi-axis (rank > 1) record-iid stays array-of-record: a table has one
    // row axis (§03 forbids higher-rank columns), so it's out of scope and the
    // static gate defers/refuses it.
    const domain = (rank === 1 && measureT.domain
      && measureT.domain.kind === 'record' && measureT.domain.fields)
      ? T.table(measureT.domain.fields, dims[0])
      : T.array(rank, dims, measureT.domain);
    return T.measure(domain, { sampleShape, batchShape, eventShape });
  }

  // §06 `markovchain(kernel, init, n)`: "The resulting measure is a measure
  // over arrays `[traj[1], ..., traj[n]]`, excluding the initial state", and
  // `init` is "a value in the state space". So the domain is `array(n)` of
  // INIT's type — the state type, which the kernel maps back to itself.
  // Reading it off `init` rather than off the kernel's result keeps the type
  // available for an inline kernel whose own result inference did not reach.
  // (§06 also gives a record state a TABLE trajectory; that state shape is
  // not lowered by this engine, so it types as a deferred domain rather than
  // an array of records this engine would then refuse to build.)
  function inferMarkovchain(expr: any, scopes: any): any {
    const args = expr.args || [];
    if (args.length < 3) return arityError('markovchain', 'at least 3', args.length, expr.loc);
    const kT: any = inferExpr(args[0], scopes);
    if (kT && kT.kind === 'failed') return T.failed('markovchain cascade');
    if (kT && kT.kind !== 'kernel' && kT.kind !== 'deferred' && kT.kind !== 'function') {
      diagnostics.push({
        severity: 'error',
        message: 'markovchain: arg 1 expects a Markov kernel '
          + '`(state) -> measure_over_state`, got ' + T.show(kT) + ' (spec §06)',
        loc: args[0].loc,
      });
      return T.failed('markovchain bad kernel');
    }
    const stateT: any = inferExpr(args[1], scopes);
    const nT: any = inferExpr(args[2], scopes);
    const inputs = additionalInputs(args[0], [stateT], args.slice(3), expr.kwargs || {}, scopes,
      'markovchain', expr.loc);
    if (!inputs) return T.failed('markovchain additional arguments');
    inferCallback(args[0], inputs, scopes, 'markovchain', expr.loc);
    if (T.unify(T.INTEGER, nT, new Map()) == null) {
      diagnostics.push({
        severity: 'error',
        message: 'markovchain: arg 3 (`n`) expects a positive integer, got '
          + T.show(nT) + ' (spec §06)',
        loc: args[2].loc,
      });
      return T.failed('markovchain bad n');
    }
    const n = resolveIntegerShape(args[2]);
    if (n != null && n <= 0) {
      diagnostics.push({
        severity: 'error',
        message: 'markovchain: `n` must be positive, got ' + n + ' (spec §06)',
        loc: args[2].loc,
      });
      return T.failed('markovchain bad n');
    }
    const dim = n != null ? n : '%dynamic';
    const lowerable = stateT
      && (stateT.kind === 'scalar' || stateT.kind === 'array');
    const domain = lowerable ? T.array(1, [dim], stateT) : T.deferred();
    return T.measure(domain, { sampleShape: [dim], batchShape: [], eventShape: [] });
  }

  // §06 `kscan(kernel, init, xs)`: "step $i$ is $\text{traj}_i \sim
  // \kappa(\text{traj}_{i-1}, \text{xs}_i)$ […] Trajectories have length
  // `lengthof(xs)`." So the domain is markovchain's — `array(len)` of `init`'s
  // type — with the length read off `xs`'s leading dim rather than folded from
  // a literal `n`. `xs` is exogenous DATA, so it never contributes to the
  // variate; a state shape this engine does not lower defers, exactly as in
  // `inferMarkovchain`.
  function inferKscan(expr: any, scopes: any): any {
    const args = expr.args || [];
    if (args.length < 2) return arityError('kscan', 'at least 2', args.length, expr.loc);
    const kT: any = inferExpr(args[0], scopes);
    if (kT && kT.kind === 'failed') return T.failed('kscan cascade');
    if (kT && kT.kind !== 'kernel' && kT.kind !== 'deferred' && kT.kind !== 'function') {
      diagnostics.push({
        severity: 'error',
        message: 'kscan: arg 1 expects a Markov kernel '
          + '`(state, ...) -> measure_over_state`, got ' + T.show(kT) + ' (spec §06)',
        loc: args[0].loc,
      });
      return T.failed('kscan bad kernel');
    }
    const stateT: any = inferExpr(args[1], scopes);
    if (args.length === 2 && Object.keys(expr.kwargs || {}).length === 0) {
      diagnostics.push({ severity: 'error', loc: expr.loc,
        message: 'kscan: at least one array or table input follows `init` (spec §06)' });
      return T.failed('kscan sequences');
    }
    // §04: `xs` follows `init` and is traversed; an optional final `p` is passed whole.
    const lengths: any[] = [];
    const sequences = { lengths, sizesFirst: true, unresolved: false };
    const inputs = additionalInputs(args[0], [stateT], args.slice(2), expr.kwargs || {}, scopes,
      'kscan', expr.loc, sequences);
    if (!inputs) return T.failed('kscan additional arguments');
    if (!lengths.length && !sequences.unresolved) {
      diagnostics.push({ severity: 'error', loc: expr.loc,
        message: 'kscan: at least one array or table input is required (spec §04 "Folds and scans")' });
      return T.failed('kscan sequences');
    }
    inferCallback(args[0], inputs, scopes, 'kscan', expr.loc);
    const known = lengths.filter(n => typeof n === 'number' && n !== 1);
    if (new Set(known).size > 1) {
      diagnostics.push({ severity: 'error', loc: expr.loc,
        message: 'kscan: the sequence inputs have unequal lengths ' + lengths.join(', ')
          + '; only length-one inputs repeat (spec §04)' });
      return T.failed('kscan sequence lengths');
    }
    const dim = lengths.length && lengths.every(n => typeof n === 'number') ? (known[0] ?? 1) : '%dynamic';
    const lowerable = stateT
      && (stateT.kind === 'scalar' || stateT.kind === 'array');
    const domain = lowerable ? T.array(1, [dim], stateT) : T.deferred();
    return T.measure(domain, { sampleShape: [dim], batchShape: [], eventShape: [] });
  }

  // Direct ksuperpose contracts all broadcast axes; its result is the
  // component measure. The expansion supplies the concrete cell arguments.
  function inferKsuperpose(expr: any, scopes: any): any {
    const args = expr.args || [];
    if (args.length < 2) return arityError('ksuperpose', 2, args.length, expr.loc);
    const wT = inferExpr(args[1], scopes);
    if (wT && wT.kind === 'failed') return T.failed('ksuperpose cascade');
    for (const arg of [...args.slice(2), ...Object.values(expr.kwargs || {})]) inferExpr(arg, scopes);
    const head = args[0];
    let result: any = T.deferred();
    if (head && head.kind === 'ref' && head.ns === 'self') {
      const headT: any = inferBinding(head.name);
      if (T.isCallable(headT)) result = headT.result;
      else {
        // A bare measure constructor is not a callable BINDING — the measure
        // only exists once it is called — so read its variate off the
        // signature, exactly as inferBroadcast's bare-builtin-head arm does.
        const cell = inferMeasureHeadCellResult(head.name, []);
        if (cell) result = cell;
      }
    } else if (head) {
      // An inline reification in the component slot — a lambda, a
      // `functionof` / `kernelof`. §04 makes a reification whose body is a
      // measure a Markov kernel, so its own result IS the per-component
      // variate measure.
      const headT: any = inferExpr(head, scopes);
      if (T.isCallable(headT)) result = headT.result;
    }
    return result;
  }

  // Resolve a shape-position IR expression to a non-negative integer
  // VECTOR if possible. Used by `fill`/`zeros`/`ones` whose single
  // arg may be an integer (rank-1 result) or an integer vector
  // (rank-N result, one dim per element). Tries literal forms first;
  // falls back to the resolver. Returns null if neither works.
  // Demand-driven fixed-value boundary (engine-concepts §17.1): a shape
  // position asked the resolver for a value and every input resolved (so
  // the computation is fixed-phase and computable in principle), but an
  // operation in it isn't implemented in simple-eval mode — so the shape
  // can't be folded. Per the demand-driven contract this is a hard error
  // (the value is genuinely needed for inference and should be
  // computable), NOT a silent %dynamic. A value that's merely
  // not-statically-known (external / elementof / draw / load_data) comes
  // back as `undefined`, never as UNSUPPORTED, and legitimately stays
  // %dynamic.
  function _shapeValueUncomputable(ir: any): null {
    const where = (ir && ir.kind === 'ref' && typeof ir.name === 'string')
      ? `the value of '${ir.name}'`
      : 'a value';
    // A draw is not an op gap: the resolver fails on the measure under it.
    // Name the real cause, a stochastic size.
    const stochastic = _stochasticDependency(ir);
    diagnostics.push({
      severity: 'error',
      message: stochastic
        ? `could not compute ${where}, needed here for type/shape inference — `
          + `${stochastic} is stochastic, but a size or count must be fixed`
        : `could not compute ${where}, needed here for type/shape `
          + `inference — it uses an operation not supported in fixed-phase `
          + `(simple) evaluation`,
      loc: (ir && ir.loc) || undefined,
    });
    return null;
  }

  // The first stochastic input of `ir`, described for a diagnostic: a ref to
  // a stochastic binding (phases are already transitive) or an inline draw.
  function _stochasticDependency(ir: any): string | null {
    if (ir == null || typeof ir !== 'object') return null;
    if (ir.kind === 'ref' && ir.ns === 'self') {
      return loweredModule.bindings.get(ir.name)?.phase === 'stochastic' ? `'${ir.name}'` : null;
    }
    if (ir.kind === 'call' && ir.op === 'draw') return 'an inline draw';
    const kids = [...(ir.args || []), ...Object.values(ir.kwargs || {}),
      ...(ir.fields || []).map((f: any) => f.value)];
    for (const k of kids) {
      const hit = _stochasticDependency(k);
      if (hit) return hit;
    }
    return null;
  }

  function resolveIntegerVectorShape(ir: any): number[] | null {
    // Literal integer → rank-1 of that length.
    const litInt = literalIntFromIR(ir);
    if (litInt != null && litInt >= 0) return [litInt];
    // Literal vector of integers → use as multi-dim shape directly.
    if (ir && ir.kind === 'call' && ir.op === 'vector'
        && Array.isArray(ir.args)) {
      const dims: number[] = [];
      for (const a of ir.args) {
        const d = literalIntFromIR(a);
        if (d == null || d < 0) return null;
        dims.push(d);
      }
      return dims;
    }
    // `lengthof(x)` is a scalar count → a rank-1 shape `[n]`. Delegate to
    // resolveIntegerShape so the array-of-arrays and table row-count
    // short-circuits apply here too (resolveFixed's shape-observer reads only
    // array types, so a table count would otherwise fall through to %dynamic —
    // e.g. `zeros(lengthof(t))`).
    if (ir && ir.kind === 'call' && ir.op === 'lengthof') {
      const n = resolveIntegerShape(ir);
      if (n != null) return [n];
    }
    // Resolver fallback. Result is either a number (rank-1 result)
    // or a shape-explicit Value carrying the dims (rank-N).
    if (!resolveFixed) return null;
    const v = resolveFixed(ir);
    if (v === (resolveFixed as any).UNSUPPORTED) { _shapeValueUncomputable(ir); return null; }
    if (typeof v === 'number' && Number.isInteger(v) && v >= 0) return [v];
    if (v && typeof v === 'object'
        && Array.isArray(v.shape) && v.shape.length === 1
        && v.data && typeof v.data.length === 'number') {
      const dims: number[] = [];
      for (let i = 0; i < v.data.length; i++) {
        const d = v.data[i] | 0;
        if (d < 0) return null;
        dims.push(d);
      }
      return dims;
    }
    return null;
  }

  // A size need not be constant to determine the rank. A scalar gives a
  // vector and a length-k integer vector gives k axes (§07).
  function arrayDimensions(size: any, scopes: any) {
    const dims = resolveIntegerVectorShape(size);
    if (dims) return dims;
    const t = inferExpr(size, scopes);
    if (isGuess(t)) return null;
    if (t.kind === 'scalar' && t.prim === 'integer') return ['%dynamic'];
    if (t.kind === 'array' && t.rank === 1 && t.elem?.prim === 'integer'
        && typeof t.shape[0] === 'number') return new Array(t.shape[0]).fill('%dynamic');
    return null;
  }

  // fill(value, shape) — result element type matches value's type;
  // result shape from the shape arg (integer → rank-1; vector → rank-N).
  function inferFill(expr: any, scopes: any) {
    const args = expr.args || [];
    if (args.length !== 2) return arityError('fill', 2, args.length, expr.loc);
    const vT = inferExpr(args[0], scopes);
    const dims = arrayDimensions(args[1], scopes);
    // A filled array keeps its cells as arrays: an array of arrays (§03).
    const elem = (vT && (vT.kind === 'scalar' || vT.kind === 'array')) ? vT : T.REAL;
    if (dims == null) return T.deferred();
    return T.array(dims.length, dims, elem);
  }

  // §07 splitblocks keeps the outer block grid distinct from each block.
  // Leave unresolved or invalid shapes to ordinary call checking and evaluation.
  function inferSplitblocks(expr: any, scopes: any) {
    const args = expr.args || [];
    if (args.length !== 2 || Object.keys(expr.kwargs || {}).length) return null;
    const input = inferExpr(args[0], scopes);
    if (input.kind !== 'array' || isGuess(input)) return null;
    const block = resolveIntegerVectorShape(args[1]);
    if (!block || block.length !== input.rank || block.some(size => size <= 0)) return null;
    const outer = [];
    for (let i = 0; i < block.length; i++) {
      const length = input.shape[i];
      if (typeof length === 'number' && length % block[i] !== 0) return null;
      outer.push(typeof length === 'number' ? length / block[i] : '%dynamic');
    }
    return T.array(input.rank, outer, T.array(input.rank, block, input.elem));
  }

  // zeros(shape) / ones(shape) — real-valued; same shape rule as fill.
  function inferZerosOnes(expr: any, scopes: any) {
    const args = expr.args || [];
    if (args.length !== 1) return arityError(expr.op, 1, args.length, expr.loc);
    const dims = arrayDimensions(args[0], scopes);
    if (dims == null) return T.deferred();
    return T.array(dims.length, dims, T.REAL);
  }

  // eye(n) / eye(n=n) — n×n identity matrix.
  function inferEye(expr: any, scopes: any) {
    const args = expr.args || [];
    const kwargs = expr.kwargs || {};
    const sizeIR = (args.length > 0) ? args[0]
      : (kwargs.n != null ? kwargs.n : null);
    if (!sizeIR) return arityError('eye', 1, args.length, expr.loc);
    // §07 "Array and table generation" gives `n` the domain positive integer.
    const nT: any = inferExpr(sizeIR, scopes);
    if (T.unify(T.INTEGER, nT, new Map()) == null) {
      return args.length > 0 ? argError('eye', 0, T.INTEGER, nT, sizeIR.loc)
        : kwargError('eye', 'n', T.INTEGER, nT, sizeIR.loc);
    }
    // resolveIntegerShape folds only sizes, so read a non-positive one from the
    // resolver directly, as for addaxes.
    const lit = literalIntFromIR(sizeIR) ?? (resolveFixed && resolveFixed(sizeIR));
    if (typeof lit === 'number' && lit < 1) {
      diagnostics.push({ severity: 'error', loc: sizeIR.loc,
        message: 'eye: spec §07 "Array and table generation" gives `n` the domain positive '
          + 'integer, but it is ' + lit });
      return T.failed('eye non-positive size');
    }
    const n = resolveIntegerShape(sizeIR);
    if (n == null) return T.array(2, ['%dynamic', '%dynamic'], T.REAL);
    return T.array(2, [n, n], T.REAL);
  }

  // Density-op shape check: run the type-mode consume/rest walker
  // over (measure-IR, variate-type) for logdensityof / densityof /
  // bayesupdate / likelihoodof calls. Surfaces shape mismatches as
  // parse-time diagnostics. Engine-concepts §17.3 — the type-mode
  // counterpart to density.ts's runtime empty-rest invariant.
  //
  // Op shapes:
  //   logdensityof(M, x)        — args[0]=M, args[1]=x
  //   densityof(M, x)            — args[0]=M, args[1]=x
  //   likelihoodof(K, x)         — args[0]=K (kernel), args[1]=x;
  //                                 we treat K's signature like M
  //   bayesupdate(L, prior)      — args[0]=L (likelihood object),
  //                                 args[1]=prior. The posterior's
  //                                 variate is just the prior's
  //                                 variate; the (kernel, observation)
  //                                 shape compatibility is checked at
  //                                 the INNER `likelihoodof(K, x)`
  //                                 call site (when L is built that
  //                                 way), so bayesupdate adds nothing
  //                                 new to the static check.
  function _checkDensityShapes(expr: any, scopes: any): void {
    if (expr.op === 'bayesupdate') return;   // see comment above
    const args = expr.args || [];
    if (args.length < 2) return;
    const mIR = args[0];
    // Infer in the call's own scopes: inside a fn/kernel body the variate
    // may read a `%local` parameter.
    const xT = inferExpr(args[1], scopes);
    if (!xT || xT.kind === 'failed' || xT.kind === 'deferred' || xT.kind === 'any') {
      return;   // can't statically determine variate type
    }
    // Resolve measure IR. If args[0] is a self-ref, look up the
    // binding's RHS (the actual measure expression). Otherwise use
    // as-is.
    const measureIR = _resolveMeasureIR(mIR);
    if (!measureIR) return;   // unresolved ref; defer to runtime
    const densityPrims = require('./density-prims.ts');
    const err = densityPrims.staticDensityShapeCheck(measureIR, xT);
    if (err) {
      diagnostics.push({
        severity: 'error',
        message: expr.op + ': ' + err,
        loc: expr.loc,
      });
    }
  }

  // For a self-ref to a binding, return that binding's RHS IR (the
  // measure expression). For an inline measure expression, return
  // it as-is. Returns null when the ref can't be resolved.
  function _resolveMeasureIR(ir: any): any {
    if (!ir) return null;
    if (ir.kind === 'ref' && ir.ns === 'self') {
      const b = loweredModule.bindings.get(ir.name);
      return (b && b.rhs) || null;
    }
    return ir;
  }

  /**
   * Refuse a `rowstack` / `colstack` call whose positional-argument count is
   * not one. §07 "Array and table operations" gives both rows the single
   * argument `vs` and spells its domain out twice — the table's Domains cell
   * reads "vector of equal-length vectors", and the entry says "The argument
   * `vs` is a vector of vectors, all of the same length" — so a vararg
   * spelling has no reading at all.
   *
   * Every other fixed-arity row in that table already refuses its own vararg
   * form through `inferGenericCall`'s count check. These two do not reach it:
   * they are intercepted by `inferRowstack` for the static-shape read, which
   * returned `deferred` on any other count and let the call through. The
   * runtime `ARITH_OPS.rowstack` takes one JS parameter and ignores the rest,
   * so `rowstack(a, b)` answered with an empty 0x0 matrix — a silent wrong
   * answer, and the shape a §03 matrix consumer then multiplies by.
   *
   * A zero-positional call lands here too, which is where the KEYWORD
   * spelling `rowstack(vs = …)` arrives. §04 "All built-in ordinary callables
   * … accept both positional and keyword arguments" makes that spelling
   * legal, but no ordinary §07 row supports it in this engine yet — `zeros`,
   * `reverse`, `tile` and the rest all refuse it in `inferGenericCall` — and
   * these two answered 0x0 instead. Refusing keeps them with their siblings;
   * the shared gap is recorded in flatppl-dev/TODO-flatppl-js.md.
   *
   * One vararg spelling never reaches here: a SCALAR first argument —
   * `rowstack(1, 2)` — is refused earlier by `_refuseBareCollectionDomainCall`,
   * which is sited before the op switch because it covers the whole §07
   * collection-domain table. That refusal cites the same §07 row, so the call
   * is located and quoted either way.
   */
  function refuseStackArity(expr: any, got: number) {
    const head = expr.op;
    const message = head + ': spec §07 "Array and table operations" gives `'
      + head + '` one argument, `vs` — "The argument `vs` is a vector of '
      + 'vectors, all of the same length" — got ' + got + ' positional '
      + 'argument(s); pass the vectors as one vector of vectors, as in `'
      + head + '([[1, 2, 3], [4, 5, 6]])`';
    diagnostics.push({ severity: 'error', message, loc: expr.loc });
    return T.failed(head + ' arity');
  }

  // Stacking preserves the vectors' element type. Their count and length
  // form the matrix dimensions; colstack places the vector length first.
  function inferRowstack(expr: any, scopes: any) {
    const args = expr.args || [];
    if (args.length !== 1) return refuseStackArity(expr, args.length);
    const outerIR = args[0];
    const outerT = inferExpr(outerIR, scopes);
    if (outerT?.kind === 'array' && outerT.rank === 1
        && outerT.elem?.kind === 'array' && outerT.elem.rank === 1) {
      const shape = [outerT.shape[0], outerT.elem.shape[0]];
      if (expr.op === 'colstack') shape.reverse();
      return T.array(2, shape, outerT.elem.elem);
    }
    if (outerIR && outerIR.kind === 'call' && outerIR.op === 'vector'
        && outerIR.args?.length === 0) {
      return T.array(2, [0, 0], T.REAL);
    }
    return T.array(2, ['%dynamic', '%dynamic'], T.REAL);
  }

  // onehot(i, n) — length-n vector with a 1 at position i, 0
  // elsewhere. The result shape's length comes from n; the value of
  // i doesn't affect the type.
  function inferOnehot(expr: any, scopes: any) {
    const args = expr.args || [];
    const kwargs = expr.kwargs || {};
    const nIR = (args.length >= 2) ? args[1]
      : (kwargs.n != null ? kwargs.n : null);
    if (!nIR) return arityError('onehot', 2, args.length, expr.loc);
    const n = resolveIntegerShape(nIR);
    if (n == null) return T.array(1, ['%dynamic'], T.REAL);
    return T.array(1, [n], T.REAL);
  }

  function literalIntFromIR(ir: any) {
    if (!ir) return null;
    if (ir.kind === 'lit' && ir.numType === 'integer') return ir.value;
    if (ir.kind === 'lit' && Number.isInteger(ir.value)) return ir.value;
    return null;
  }

  // Resolve a shape-position IR expression to a non-negative integer
  // if possible. Tries the cheap literal-extract first; falls back to
  // the resolver callback (set up via fixed-eval.makeResolver) when
  // const-eval is enabled by the caller. Per engine-concepts §17.1:
  // invoked ONLY at known shape positions, never at general
  // sub-expressions — and the source IR is left intact regardless.
  //
  // Includes the shape-only short-circuit for `length(x)` / `sizeof(x)`:
  // when the argument's inferred type already carries a literal shape,
  // we read it directly without invoking the resolver (avoids
  // materialising large arrays just to ask their length).
  function resolveIntegerShape(ir: any): number | null {
    const lit = literalIntFromIR(ir);
    if (lit != null) return lit;
    // Shape-only short-circuit: `length(x)` / `lengthof(x)` reads
    // the leading-axis length from x's inferred type. Works on ANY
    // x — ref, inline call, anything inferExpr can give a type for.
    // The principle the engine-concepts §17.1 design was built for
    // — most common shape-determining expression in real models, and
    // the only safe way to chain through expensive intermediates.
    // (`sizeof(x)` returns the shape *vector* and is handled by
    // resolveIntegerVectorShape, not here.)
    if (ir && ir.kind === 'call' && ir.op === 'lengthof'
        && Array.isArray(ir.args) && ir.args.length === 1) {
      const argT: any = inferExpr(ir.args[0], []);
      // Vector / array-of-arrays: the leading-axis length (rows of a
      // matrix, outer count of a vec-of-vec — spec §07 "number of
      // elements"). A rank-≥2 array's shape[0] is its outer length.
      if (argT && argT.kind === 'array'
          && Array.isArray(argT.shape) && argT.shape.length > 0
          && typeof argT.shape[0] === 'number') {
        return argT.shape[0];
      }
      // Table: the row count (spec §07 "rows (table)"), carried on the
      // table type as `nrows`. Without this, `lengthof(<table>)` in a
      // shape position (e.g. `zeros(lengthof(t))`) couldn't const-fold
      // — the table type isn't an `array`, so it fell through to the
      // resolver and the dependent shape went %dynamic / deferred.
      if (argT && argT.kind === 'table' && typeof argT.nrows === 'number') {
        return argT.nrows;
      }
    }
    // Fall back to the caller-supplied resolver (typically wired by
    // analyzer.ts via fixed-eval.makeResolver). Without a resolver
    // we conservatively report "unknown" and the type stays
    // %dynamic — same behaviour as before the const-eval pass.
    if (!resolveFixed) return null;
    const v = resolveFixed(ir);
    if (v === (resolveFixed as any).UNSUPPORTED) return _shapeValueUncomputable(ir);
    if (typeof v === 'number' && Number.isInteger(v) && v >= 0) return v;
    return null;
  }

  // Does this expression broadcast a MEASURE-producing head? Spec §04
  // "Broadcasting" makes broadcast dual: "`broadcast(function, ...)` returns
  // an array value" while "`broadcast(kernel, ...)` returns an array-valued
  // measure". So the answer is decided by the head alone, and it holds even
  // where `inferBroadcast` could not resolve a type (an unresolvable data arg,
  // a rank mismatch, a keyword that names no parameter of the head).
  //
  // Structural on purpose: the `kernelof` gate below needs the measure LAYER,
  // not a full type. Re-inferring the head would double every diagnostic the
  // argument produces, and a type is not even available for the shapes this
  // exists to catch. Mirrors `analyzer.isMeasureExpr`'s broadcast arm on the
  // lowered IR.
  function broadcastYieldsMeasure(ir: any): boolean {
    if (ir.kind !== 'call' || ir.op !== 'broadcast') return false;
    /* c8 ignore next 2 -- defensive: every lowered broadcast carries its head */
    const head = (ir.args || [])[0];
    if (!head) return false;
    // An inline reification head is a kernel when its body produces a measure
    // (§04 "Reifying measure-valued expressions to kernels").
    if (head.kind === 'call') {
      const body = head.op === 'functionof' ? head.body : null;
      return !!(body && body.kind === 'call'
        && builtins.MEASURE_PRODUCING.has(body.op));
    }
    if (head.kind === 'ref' && head.ns === 'self') {
      const b = loweredModule.bindings.get(head.name);
      // No binding ⇒ a bare builtin head. §04's kernel half is every
      // measure-producing one: a distribution constructor IS a kernel (§06
      // uniform kernel extension).
      if (!b) return builtins.MEASURE_PRODUCING.has(head.name);
      return !!(b.inferredType && b.inferredType.kind === 'kernel');
    }
    return false;
  }

  function inferReification(expr: any, scopes: any): any {
    // Only `functionof` reaches here — kernelof and fn are lowered
    // to functionof by lower.js. `expr.wasKernelof` marks the ones
    // that were written `kernelof`, which the §04 check below needs.
    const params      = expr.params      || [];   // scope-local names
    const paramKwargs = expr.paramKwargs || [];   // surface kwarg names
    const newScope: any = new Map();
    newScope.bindingNames = new Set(identifierBoundParams(expr) || []);
    newScope.autoInputs = expr.autoInputs;
    newScope.sameBindingTypes = true;
    for (let i = 0; i < params.length; i++) {
      let paramType = T.any();
      const kwName = paramKwargs[i];
      // Identifier boundaries live in paramSources after lowering. Preserve
      // their value types when substituting elementof(valueset(boundary))
      // (spec §04), before the new scope shadows the original binding.
      const source = expr.paramSources?.[i];
      const boundary = source?.kind === 'binding'
        ? { kind: 'ref', ns: 'self', name: source.name, loc: expr.loc } : null;
      if (boundary) {
        const boundaryT = inferExpr(boundary, scopes);
        if (T.isMeasure(boundaryT)) {
          diagnostics.push({
            severity: 'error',
            message: 'functionof boundary "' + kwName
              + '" must be a value, got ' + T.show(boundaryT),
            loc: expr.loc,
          });
          paramType = T.failed('functionof boundary type');
        } else if (T.isValue(boundaryT)) {
          paramType = boundaryT;
        }
        if (paramType !== boundaryT) newScope.sameBindingTypes = false;
      }
      newScope.set(params[i], paramType);
    }

    const innerScopes = scopes.concat([newScope]);

    // kernelof reifies a value node. Inspect its pre-lowering argument so
    // measure and kernel mistakes get a direct diagnostic at the source.
    const kernelofArg = (expr.wasKernelof && expr.body
      && expr.body.kind === 'call' && expr.body.op === 'lawof'
      && (expr.body.args || []).length === 1) ? expr.body.args[0] : null;
    if (kernelofArg) {
      const argT: any = inferExpr(kernelofArg, innerScopes);
      // §04 names only the measure case. A kernel body fails the same clause
      // one step earlier, so it gets its own wording rather than being told
      // it is a measure.
      const builtin = bareBuiltinCallable(kernelofArg, innerScopes);
      const what = (T.isMeasure(argT) || broadcastYieldsMeasure(kernelofArg))
        ? 'a measure'
        : (argT && argT.kind === 'kernel') || (builtin && builtins.MEASURE_PRODUCING.has(builtin))
          ? 'a kernel' : null;
      if (what) {
        const fix = what === 'a measure'
          ? 'use `functionof` to reify a measure node to a kernel directly, '
            + 'or pass the value you meant to take the law of'
          : 'a kernel is already a reified law — pass the value node you meant '
            + 'to reify, or drop the outer `kernelof`';
        diagnostics.push({
          severity: 'error',
          message: '`kernelof` reifies value nodes, but this argument is '
            + what + ' (spec §04: `x` must not be a measure); ' + fix,
          loc: kernelofArg.loc || expr.loc,
        });
        return T.failed('kernelof of a measure-layer argument');
      }
    }

    const bodyT: any = expr.body ? inferExpr(expr.body, innerScopes) : T.deferred();
    // Inputs use the *surface* keyword name from paramKwargs — that's
    // what call-site kwargs bind to. Types come from the scope.
    const inputs = params.map((p: any, i: any) => ({
      name: paramKwargs[i] || p,
      type: newScope.get(p),
    }));

    // Per spec §sec:functionof-measure: a functionof with a measure
    // body produces a kernel; with a value body, a function.
    const iface = expr.orderedInputs === false ? { orderedInputs: false } : {};
    if (T.isMeasure(bodyT) || T.isValue(bodyT)) {
      const type = { ...(T.isMeasure(bodyT) ? T.kernelType : T.funcType)(inputs, bodyT), ...iface };
      // Passing a function as an argument keeps the same type object. Keep
      // its definition too, so calling the parameter still checks the body.
      if (!scopes.length) definitions.set(type, { rhs: expr, module: loweredModule });
      if (type.kind === 'kernel' && inputs.some((input: any) => isGuess(input.type))) {
        kernelBodies.set(inputs, [{ type, rhs: expr, module: loweredModule }]);
      }
      return type;
    }
    if (bodyT.kind === 'failed') return T.failed('functionof cascade');
    return T.deferred();
  }

  // -------------------------------------------------------------------
  // User-defined call: resolve local and imported callable references.
  // -------------------------------------------------------------------

  function inferUserCall(expr: any, scopes: any): any {
    const head = expr.target;
    if (!head) return write(T.deferred(), expr);
    const member = require('./standard-modules.ts').standardModuleBinding(expr, loweredModule.bindings, 'rhs');
    if (member?.kind === 'distribution' && require('./regression.ts').NAMES.has(member.op)) {
      return write(inferGenericCall({ ...expr, target: undefined, op: member.op }, scopes), expr);
    }
    const local = head.ns === 'self';
    const reg = !local && loweredModule.moduleRegistry?.[head.ns];
    const calleeModule = local ? loweredModule : modules?.get(reg?.path)?.loweredModule;
    const callee = calleeModule?.bindings.get(head.name);
    if (local && !callee && T.hasSignature(head.name)) {
      return inferCall({ ...expr, target: undefined, op: head.name }, scopes);
    }

    // `broadcasted(f)` wrapper recognition. The lift rewrites
    // `bc(args)` (where bc = broadcasted(f)) to `broadcast(f, args)`
    // at runtime materialisation time — but that lift runs AFTER
    // typeinfer, so the call's IR still says `target=bc, args=...`.
    // Without this hook, the call types as deferred (callee's
    // inferred type is deferred — broadcasted(f) has no signature
    // and shouldn't, since the callable is fully polymorphic).
    //
    // Route the call through `inferBroadcast` directly. The wrapper
    // is just sugar at the type level: `broadcasted(f)(args)` ≡
    // `broadcast(f, args)` per spec §04.
    //
    // Direct form `broadcasted(f)(args)` (no via-binding) is NOT
    // handled here — it fails to lower (non-Identifier callee in
    // lower.ts) and stores as a lit-null placeholder. Use the
    // via-binding form `bc = broadcasted(f); bc(args)` to get
    // type-level routing.
    const b = local ? loweredModule.bindings.get(head.name) : null;
    if (b && b.rhs && b.rhs.kind === 'call' && b.rhs.op === 'broadcasted'
        && b.rhs.args && b.rhs.args.length === 1) {
      const f = b.rhs.args[0];
      const broadcastIR: any = {
        kind: 'call', op: 'broadcast',
        args: [f].concat(expr.args || []),
        kwargs: expr.kwargs,
        loc: expr.loc,
      };
      return write(inferBroadcast(broadcastIR, scopes), expr);
    }

    const calleeType: any = local ? inferBinding(head.name, scopes)
      : inferRef({ ...head, loc: expr.loc }, scopes);
    if (!T.isCallable(calleeType)) {
      if (!local && calleeType?.kind === 'failed' && callee?.inferredType?.kind === 'failed') {
        // The caller's diagnostics do not include dependency diagnostics.
        // Preserve a failed imported definition instead of laundering it
        // into Deferred, which downstream draw checks deliberately permit.
        const origin = callee.rhs?.loc;
        const cause = modules?.get(reg.path)?.diagnostics.find((d: any) =>
          d.severity === 'error' && d.loc?.start.line >= origin?.start.line
            && d.loc?.start.line <= origin?.end.line);
        diagnostics.push({ severity: 'error', loc: expr.loc,
          message: 'call to "' + head.ns + '.' + head.name + '" uses an invalid '
            + 'imported definition: ' + (cause?.message || calleeType.reason) });
        return write(calleeType, expr);
      }
      // Cascade silently when the callee already failed or is still
      // deferred (couldn't infer its type — e.g. unknown built-in,
      // standard module function not yet typed). Only error when we
      // positively know it's a non-callable (scalar / measure / etc.).
      if (calleeType && (calleeType.kind === 'failed' || calleeType.kind === 'deferred'
                         || calleeType.kind === 'any')) {
        return write(T.deferred(), expr);
      }
      diagnostics.push({
        severity: 'error',
        message: '"' + head.name + '" is not callable (got ' + T.show(calleeType) + ')',
        loc: expr.loc,
      });
      return write(T.failed('not callable'), expr);
    }

    return checkUserCall(expr, scopes, calleeType, callee, calleeModule, local, reg, calleeType.realResult);
  }

  /** Preserve the field's own phase when a mixed live/fixed record splats.
   * Whole-record evaluation would incorrectly make every field live. */
  function splatFieldSource(source: any, name: string): any {
    let record = source;
    const seen = new Set<string>();
    while (record?.kind === 'ref' && record.ns === 'self' && !seen.has(record.name)) {
      seen.add(record.name);
      const rhs = loweredModule.bindings.get(record.name)?.rhs;
      if (!rhs) break;
      record = rhs;
    }
    if (record?.kind === 'call' && ['record', 'table'].includes(record.op)) {
      const field = record.fields?.find((f: any) => f.name === name);
      if (field) return field.value;
    }
    return { kind: 'call', op: 'get_field', args: [source, { kind: 'lit', value: name }], loc: source?.loc };
  }

  // §06. Application and likelihood scoring bind each joint component
  // to the same named arguments, including shared inputs.
  function checkKernelBodies(inputs: any[], fields: any, op: string, loc: any) {
    for (const kernel of kernelBodies.get(inputs) || []) {
      const kwargs = Object.fromEntries(kernel.type.inputs.map(({ name }: any) =>
        [name, { __splatType: fields[name] }]));
      const call = { kind: 'call', target: { name: op }, kwargs, loc };
      checkUserCall(call, [], kernel.type, kernel, kernel.module, kernel.module === loweredModule, null);
    }
  }

  const lastScalarCall = new WeakMap<object, { scope: Map<string, any>; result: any }>();
  function checkUserCall(expr: any, scopes: any, calleeType: any, callee: any,
      calleeModule: any, local: boolean, reg: any, realResult?: any): any {
    const head = expr.target;
    // Check the available signature first. Direct reification bodies below
    // also receive the concrete argument types at this call site.
    const inputs = calleeType.inputs;
    let args   = expr.args   || [];
    let kwargs = expr.kwargs || {};

    // Decide from the interface first. A unary callable receives the whole
    // value, even if its domain later rejects that record or table.
    if (args.length === 1 && Object.keys(kwargs).length === 0
        && !T.acceptsPositional(calleeType, 1)) {
      const splatType = inferExpr(args[0], scopes);
      // A table's columns splat exactly like a record's fields (spec §04:
      // "of records and table columns"). `splatType.columns[k]` is the
      // COLUMN'S ELEMENT type (mirrors the table type representation used
      // by `inferGetField`/`inferTable`), so a vector column's per-input
      // type is the vector `array(1, [nrows], elem)`; a table-valued
      // column stays a table.
      const isRecord = splatType && splatType.kind === 'record' && splatType.fields;
      const isTable  = splatType && splatType.kind === 'table' && splatType.columns;
      // A tuple splats into positional arguments when the inputs are ordered; the
      // ordinary positional checks below then count and type each element.
      if (splatType && splatType.kind === 'tuple' && calleeType.orderedInputs !== false) {
        const count = splatType.elems.length;
        if (!T.acceptsPositional(calleeType, count)) {
          diagnostics.push({
            severity: 'error', loc: args[0].loc,
            message: 'call to "' + head.name + '" splats a sole positional tuple of ' + count
              + ' elements into positional arguments, but ' + head.name + ' requires '
              + inputs.length + ' inputs (spec §04)',
          });
          return write(T.failed('tuple splat arity'), expr);
        }
        args = _tupleSplatArgs(args[0], count);
      }
      if (isRecord || isTable) {
        const inputNames = new Set(inputs.map((i: any) => i.name));
        const fieldNames: string[] = isRecord
          ? Object.keys(splatType.fields) : Object.keys(splatType.columns);
        const fieldType = (k: string): any => isRecord ? splatType.fields[k]
          : (splatType.columns[k] && splatType.columns[k].kind === 'table')
            ? splatType.columns[k]
            : T.array(1, [splatType.nrows], splatType.columns[k]);
        // Synthesize per-field exprs by typing through `splatType` — no
        // AST rewrite here, just record the per-field types for the unify
        // loop. We re-key the call by field/column name.
        const splatKwargs: Record<string, any> = {};
        const unbindable: string[] = [];
        for (const k of fieldNames) {
          if (inputNames.has(k)) splatKwargs[k] = { __splatType: fieldType(k),
            __splatExpr: splatFieldSource(args[0], k) };
          else unbindable.push(k);
        }
        if (unbindable.length > 0) {
          const what = isTable ? 'table' : 'record';
          const whatNoun = isTable ? 'column' : 'field';
          diagnostics.push({
            severity: 'error',
            message: 'call to "' + head.name + '" splats a sole positional ' + what + ', but '
              + head.name + ' has no argument named '
              + unbindable.map((k) => '"' + k + '"').join(', ')
              + ' (spec §04: this callable does not admit one positional input)',
            loc: args[0].loc || expr.loc,
          });
        }
        // Splat regardless — an unbindable field/column does not turn the
        // call back into a whole-value positional bind. Inputs left
        // without a field fall through to the "missing argument"
        // diagnostic below.
        args = [];
        kwargs = splatKwargs;
      }
    }

    if (args.length && !T.acceptsPositional(calleeType, args.length)) {
      diagnostics.push({ severity: 'error', loc: expr.loc,
        message: 'call to "' + head.name + '" does not accept ' + args.length
          + ' positional arguments' });
      return write(T.failed('positional input interface'), expr);
    }
    if (inputs.length > 0 && args.length > inputs.length) {
      diagnostics.push({ severity: 'error',
        message: 'call to "' + head.name + '" expects ' + inputs.length
          + ' arguments, got ' + args.length + ' positional arguments', loc: expr.loc });
    }
    for (const key of inputs.length > 0 ? Object.keys(kwargs) : []) {
      const index = inputs.findIndex((input: any) => input.name === key);
      if (index < 0 || index < args.length) {
        diagnostics.push({ severity: 'error',
          message: 'call to "' + head.name + '" has '
            + (index < 0 ? 'unknown' : 'duplicate') + ' argument "' + key + '"',
          loc: expr.loc });
      }
    }

    // Positional first, then keyword. Spec allows both calling
    // conventions for user-defined callables with explicit boundaries.
    // Specialize real-preserving numerical functions from the same normalized
    // input types used for validation, after tuple/record splats. This also
    // promotes integer matrices to real outputs when elimination has fractions.
    const realNumeric = (t: any): boolean => t.kind === 'scalar'
      ? ['boolean', 'integer', 'real'].includes(t.prim)
      : t.kind === 'array' ? realNumeric(t.elem)
      : t.kind === 'record' ? Object.values(t.fields).every(realNumeric) : false;
    let realInputs = Boolean(realResult);
    const components = kernelBodies.get(inputs)?.some(k => k.type.inputs !== inputs);
    const actualInputs = calleeType.rhsResult || components ? new Map<string, any>() : null;
    for (let i = 0; i < inputs.length; i++) {
      const inp = inputs[i];
      let actual: any = null, actualLoc = expr.loc;
      if (i < args.length) {
        actual = inferExpr(args[i], scopes);
        actualLoc = args[i].loc;
      } else if (inp.name in kwargs) {
        const kw = kwargs[inp.name];
        if (kw && kw.__splatType) {
          // Came from auto-splat — type already resolved against the
          // record's field. No AST node to re-infer / locate.
          actual = kw.__splatType;
        } else {
          actual = inferExpr(kw, scopes);
          actualLoc = kw.loc;
        }
      } else {
        // Missing argument. Diagnostic but don't bail — the result
        // type doesn't depend on which inputs were supplied (we use
        // the function's declared result).
        diagnostics.push({
          severity: 'error',
          message: 'call to "' + head.name + '" missing argument "' + inp.name + '"',
          loc: expr.loc,
        });
        realInputs = false;
        continue;
      }
      actualInputs?.set(inp.name, actual);
      if (inp.fixed) {
        const supplied = i < args.length ? args[i] : kwargs[inp.name];
        const arg = supplied?.__splatExpr || supplied;
        // A generic callback's local boundary is checked when its body is
        // re-inferred with concrete arguments; it is not itself a live flag.
        if (arg && !arg.__splatType && !(arg.kind === 'ref' && arg.ns === '%local')
            && resolveFixed) {
          const fixedValue = resolveFixed(arg);
          if (fixedValue === undefined || fixedValue === resolveFixed.UNSUPPORTED) {
            diagnostics.push({ severity: 'error', loc: actualLoc,
              message: head.name + ': argument "' + inp.name + '" must be fixed' });
          }
        }
      }
      if (realInputs) realInputs = realNumeric(actual);
      if (actual && actual.kind !== 'failed') {
        const s = T.unify(inp.type, actual, new Map());
        if (s == null) {
          diagnostics.push({
            severity: 'error',
            message: head.name + ': arg "' + inp.name + '" expects ' + T.show(inp.type)
              + ', got ' + T.show(actual),
            loc: actualLoc,
          });
        }
      }
    }

    if (components && actualInputs && actualInputs.size === inputs.length) {
      checkKernelBodies(inputs, Object.fromEntries(actualInputs), head.name, expr.loc);
    }

    // Polymorphic-at-call-site (spec §sec:functionof). The
    // monomorphic `calleeType.result` was computed with each param
    // typed as `any` at the callee's definition site, which under-
    // specifies in general. Re-infer the body with the call-site's
    // actual arg types in scope; that tightens results like
    // `f([1.0, 2.0]) → array(...)` where the monomorphic path gave
    // `any`. Falls back to the monomorphic result when re-inference
    // doesn't sharpen (e.g. recursive calls — body inference re-enters
    // and bails to deferred via the visiting set — or when the
    // binding's IR isn't a functionof shape we can walk).
    const definition = definitions.get(calleeType);
    if (definition) {
      calleeModule = definition.module;
      local = calleeModule === loweredModule;
    }
    const calleeIR = definition?.rhs ?? callee?.rhs;
    if (calleeIR && calleeIR.kind === 'call' && calleeIR.op === 'functionof'
        && calleeIR.body && Array.isArray(calleeIR.params)
        && (!local || !visiting.has(head.name))) {
      const params = calleeIR.params;
      const paramKwargs = calleeIR.paramKwargs || [];
      const newScope: any = new Map<string, any>();
      newScope.bindingNames = new Set(identifierBoundParams(calleeIR) || []);
      for (let i = 0; i < params.length; i++) {
        let argT: any = T.any();
        if (i < args.length) {
          argT = inferExpr(args[i], scopes);
        } else {
          const kwName = paramKwargs[i] || params[i];
          if (kwName in kwargs) {
            const kw = kwargs[kwName];
            argT = (kw && kw.__splatType) ? kw.__splatType : inferExpr(kw, scopes);
          }
        }
        newScope.set(params[i], argT);
      }
      // §04: apply(f, x) may call apply(g, x) through f. Guard cycles
      // by the active callback definitions, independent of value shapes.
      const active = reinferring.get(calleeIR);
      if (active?.some(scope => params.every((p: string) =>
          definitions.get(scope.get(p))?.rhs === definitions.get(newScope.get(p))?.rhs))) {
        return write(calleeType.result, expr);
      }
      // A module-binding boundary was typed by its binding at the definition.
      // An argument of exactly that type, or of no known type, cannot make the
      // re-inferred body more precise than the definition's result, so reuse
      // it. Re-inferring a large kernel closure is costly. A module that has
      // already reported an error re-infers, because re-inference repeats the
      // body's diagnostics.
      const uninformative = (t: any) => t?.kind === 'deferred' || t?.kind === 'any';
      if (callResultReuse.enabled && local
          && calleeIR.paramSources?.every((s: any) => s?.kind === 'binding')
          && params.every((p: string, i: number) => uninformative(newScope.get(p))
            || T.equal(newScope.get(p), inputs[i]?.type))
          && !diagnostics.some((d: any) => d.severity === 'error')) {
        callResultReuse.hits++;
        return write(calleeType.result, expr);
      }
      // §04: a placeholder body sees only its argument types and its own
      // module. Repeated scalar calls can share one specialization. Keep
      // diagnostics and fresh type variables private to each call.
      const reuseScalar = callResultReuse.enabled && local && !diagnostics.length
        && calleeIR.paramSources?.every((s: any) => s?.kind === 'placeholder')
        && params.every((p: string) => newScope.get(p)?.kind === 'scalar');
      const previous = reuseScalar && lastScalarCall.get(calleeIR);
      if (previous && params.every((p: string) => previous.scope.get(p) === newScope.get(p))) {
        callResultReuse.hits++;
        return write(previous.result, expr);
      }
      const before = diagnostics.length;
      if (active) active.push(newScope);
      else reinferring.set(calleeIR, [newScope]);
      let polymorphic: any;
      try {
        polymorphic = inferCallBody(calleeIR.body, calleeModule, newScope, expr.loc);
      } finally {
        if (active) active.pop();
        else reinferring.delete(calleeIR);
      }
      if (polymorphic?.kind === 'failed') {
        diagnostics.push({ severity: 'error',
          message: 'call to "' + head.name + '": argument types make the body invalid ('
            + T.show(polymorphic) + ')', loc: expr.loc });
      }
      reportCallErrors(before, expr.loc);
      if (polymorphic?.kind === 'failed') return write(polymorphic, expr);
      // Only use the polymorphic result when it sharpens — i.e. is
      // concrete and not failed. If the body re-inference produces
      // failed / deferred / any, keep the monomorphic `calleeType.result`
      // so legacy behaviour (the diagnostic-free default-to-deferred
      // path) is preserved.
      if (polymorphic && polymorphic.kind !== 'failed'
          && polymorphic.kind !== 'deferred' && polymorphic.kind !== 'any') {
        if (reuseScalar && !diagnostics.length && polymorphic.kind === 'scalar') {
          lastScalarCall.set(calleeIR, { scope: newScope, result: polymorphic });
        }
        return write(polymorphic, expr);
      }
    }
    // Factorized solves and least squares preserve the RHS rank. The type
    // AST has no vector-or-matrix union, so validate that one numeric slot
    // here and derive its result from the ordinary normalized call inputs.
    if (calleeType.rhsResult) {
      const rule = calleeType.rhsResult, rhs = actualInputs!.get(rule.input);
      if (isGuess(rhs)) return write(T.deferred(), expr);
      if (rhs?.kind === 'array' && [1, 2].includes(rhs.rank)
          && rhs.elem?.kind === 'scalar' && T.unify(T.COMPLEX, rhs.elem, new Map()) !== null) {
        const rows = rule.rowsFrom ? actualInputs!.get(rule.rowsFrom)?.shape?.[rule.axis] : rhs.shape[0];
        return write(T.array(rhs.rank, [rows ?? '%dynamic', ...rhs.shape.slice(1)],
          realInputs ? T.REAL : T.COMPLEX), expr);
      }
      if (rhs.kind !== 'failed') {
        diagnostics.push({ severity: 'error', loc: expr.loc,
          message: head.name + ': argument "' + rule.input + '" must be a numeric vector or matrix' });
        return write(T.failed('solve right-hand side'), expr);
      }
    }
    return write(realInputs ? realResult : calleeType.result, expr);
  }

  // -------------------------------------------------------------------
  // Set-expression value-type resolution (used by elementof)
  // -------------------------------------------------------------------

  // The cat-shape rule (spec §07 `cat` / §06 positional `joint` / §03
  // positional `cartprod`) now lives in `shape-contract.ts` as the single
  // owner — reachable from the materialiser / density layers too, which must
  // not import typeinfer. `catShapeType` is its TYPE projection
  // (`typeOfShape ∘ catShape`): `null` → mixed-kind / unsupported component
  // (the caller diagnoses), a deferred type → under-resolved, else the
  // array/record type. Behaviour-identical to the former inline helper (pinned
  // by test/shape-contract.test.ts + the cat/joint/cartprod type suites).
  function catShapeType(parts: any[]): any {
    return SC.typeOfShape(SC.catShape(parts));
  }

  // Names `setValueType` is currently following, so a cyclic set binding
  // answers with the fallback instead of recursing forever.
  const setRefInProgress = new Set<string>();

  // The IR a self-ref set binding is bound to — `value-set.setExprValueset`'s
  // ref-following hook. That reader has its own hop cap, so no cycle guard
  // belongs here.
  const _resolveSetRef = (name: string): any => {
    const b = loweredModule.bindings.get(name);
    return (b && b.rhs) ? b.rhs : null;
  };

  function setValueType(expr: any, scopes: any): any {
    if (!expr) return null;
    if (expr.kind === 'const' && SET_VALUE_TYPES[expr.name] !== undefined) {
      return SET_VALUE_TYPES[expr.name];
    }
    if (expr.kind === 'ref' && expr.ns === 'self' && SET_VALUE_TYPES[expr.name] !== undefined) {
      return SET_VALUE_TYPES[expr.name];
    }
    // §04: "Expressions are single or nested calls that bind expressions
    // (literal or by name reference) to inputs of callables" — a name
    // reference is admitted wherever the expression is, so a set bound to a
    // name types exactly as its RHS. Without this,
    // `square = cartprod(interval(…), interval(…))` +
    // `Lebesgue(support = square)` fell back to the default scalar variate
    // while the inline spelling correctly gave a 2-vector.
    if (expr.kind === 'ref' && expr.ns === 'self') {
      if (setRefInProgress.has(expr.name)) return null;
      const b = loweredModule.bindings.get(expr.name);
      if (!b) return null;
      setRefInProgress.add(expr.name);
      try { return setValueType(b.rhs, scopes); }
      finally { setRefInProgress.delete(expr.name); }
    }
    if (expr.kind !== 'call') return null;
    // A set in a valueset position is typed here, not by inferExpr.
    const slotFailure = _refuseRealIntegerSlot(expr, scopes);
    if (slotFailure) return slotFailure;
    switch (expr.op) {
      case 'interval':   return T.REAL;
      // §04: relabel lifts to sets, so its members are the relabelled values.
      case 'relabel': {
        const inner: any = setValueType(expr.args && expr.args[0], scopes);
        if (inner == null || inner.kind === 'failed') return inner;
        const names = literalStringVector(expr.args[1]);
        return relabelCountError(inner, names, expr.loc) || relabelType(inner, names);
      }
      case 'stdsimplex':
      case 'ordered':
      case 'zerosum': {
        const n = expr.args && expr.args[0] && expr.args[0].kind === 'lit'
          && Number.isInteger(expr.args[0].value) ? expr.args[0].value : '%dynamic';
        return T.array(1, [n], T.REAL);
      }
      case 'cartpow': {
        const inner: any = setValueType(expr.args[0], scopes);
        if (inner == null) return null;
        // Per spec §03 sets: cartpow(S, size) where size is a
        // positive integer (1-D) or a vector of positive integers
        // (multi-axis shape). Vector form lowers to `vector(...)`
        // — unpack it the same way `iid` does, so the result type
        // carries one dim per axis rather than collapsing into a
        // single rank-1 dynamic shape.
        let dimArgs: any[] = (expr.args || []).slice(1);
        if (dimArgs.length === 1
            && dimArgs[0].kind === 'call'
            && dimArgs[0].op === 'vector'
            && Array.isArray(dimArgs[0].args)) {
          dimArgs = dimArgs[0].args;
        } else if (dimArgs.length === 1) {
          const dims = resolveIntegerVectorShape(dimArgs[0]) ?? ['%dynamic'];
          return T.array(dims.length, dims, inner);
        }
        // Engine-concepts §17.1 — const-eval-driven shape resolution.
        // Same pattern as `iid`: try literal first, then the resolver
        // callback (which short-circuits length/lengthof/sizeof through
        // the inferred type). Falls back to %dynamic when const-eval
        // can't prove a concrete integer.
        const dims = dimArgs.map((a: any) => {
          const v = resolveIntegerShape(a);
          return v != null ? v : '%dynamic';
        });
        return T.array(dims.length, dims, inner);
      }
      case 'cartprod': {
        const fields = expr.fields || null;
        if (fields && fields.length > 0) {
          const out: Record<string, any> = {};
          for (const f of fields) {
            const t = setValueType(f.value, scopes);
            if (t == null) return null;
            out[f.name] = t;
          }
          return T.record(out);
        }
        const elems = (expr.args || []).map((a: any) => setValueType(a, scopes));
        if (elems.some((e: any) => e == null)) return null;
        // Positional cartprod (spec §03 "Cartesian product"): "Each member is
        // the `cat` of one element per component set (so vector components
        // concatenate)" — NOT a tuple. Per the §07 cat rule, components must
        // share a structural kind (all scalar / all vector / all record);
        // mixing is not permitted. Per-position membership lives in the
        // value-set layer (`value-set.setExprValueset`'s cartprod arm), not
        // here — this slot carries the shape only.
        //
        // Arity 1 goes through the same rule, deliberately. §07 `cat(x)` is `x`
        // for a vector or a record but `vector(x)` for a scalar, so
        // `cartprod(cartpow(reals, 3))` collapses to the component (a theorem,
        // not a special case) while `cartprod(reals)` is the set of LENGTH-1
        // vectors. An arity-1 shortcut returning the component outright got the
        // scalar case wrong.
        const shaped = catShapeType(elems);
        if (shaped == null) {
          diagnostics.push({
            severity: 'error',
            message: 'cartprod: components must be all scalar sets, all vector '
              + 'sets, or all record sets with distinct fields — mixing structural '
              + 'kinds is not permitted (spec §07 cat)',
            loc: expr.loc,
          });
          return T.failed('cartprod mixed component kinds');
        }
        return shaped;
      }
    }
    return null;
  }

  // -------------------------------------------------------------------
  // Diagnostics helpers (suppress cascades when inputs already failed)
  // -------------------------------------------------------------------

  function arityError(op: any, expected: any, got: any, loc: any) {
    diagnostics.push({
      severity: 'error',
      message: op + ' expects ' + expected + ' positional argument(s), got ' + got,
      loc,
    });
    return T.failed(op + ' arity');
  }
  // _rowstackHint(expected, got) — when a matrix-input signature site
  // is fed a vector-of-vectors, append a §03-citing hint that points
  // the user at the explicit `rowstack(...)` / `colstack(...)` lift.
  // Returns the trailing hint string (possibly empty).
  function _rowstackHint(expected: any, got: any): string {
    // Expected: array(2, [...], scalar). Got: array(1, [...], array(...)).
    // Detect the "matrix-wanted, vec-of-vec-given" pattern at the
    // outermost level — the engine's matrix-input signatures all use
    // rank=2 with scalar elem, and vec-of-vec lowers to rank=1 with
    // array elem.
    if (!expected || expected.kind !== 'array' || expected.rank !== 2) return '';
    if (!expected.elem || expected.elem.kind !== 'scalar') return '';
    if (!got || got.kind !== 'array' || got.rank !== 1) return '';
    if (!got.elem || got.elem.kind !== 'array') return '';
    return ' — this is a vector-of-vectors per spec §03, not a matrix; '
      + 'wrap with `rowstack(...)` (rows = inner vectors) or `colstack(...)` '
      + '(columns = inner vectors) to commit the storage-order interpretation.';
  }

  // A non-scalar operand at a SCALAR_ONLY_OPS argument. One message for the
  // whole §07 table so the refusal reads the same whichever function it is.
  function scalarOnlyError(op: any, i: any, got: any, loc: any) {
    const cite = ELEMENTARY_OPS.has(op)
      ? 'spec §07 "Elementary functions": "All accept scalar arguments and '
        + 'return scalar results"'
      : SCALAR_CONSTRUCTOR_OPS.has(op)
        ? 'spec §07 "Scalar restrictions and constructors" gives `' + op
          + '` the domain "any scalar numeric"'
        : 'spec §07 "Operator-equivalent functions" gives `' + op
          + '` the domain "scalars (real or complex)"';
    diagnostics.push({
      severity: 'error',
      message: op + ': arg ' + (i + 1) + ' expects a scalar, got ' + T.show(got)
        + ' — ' + cite + '; the elementwise form is the dotted spelling, `'
        + op + '.(…)`',
      loc,
      // The evaluator's elementwise primitives would still give a value, so
      // the materialiser refuses the binding and its dependents.
      refusesEvaluation: true,
    });
    return T.failed(op + ' non-scalar operand');
  }
  // Whether `t` carries a shape §07's scalar-only domains do not admit.
  function _isNonScalarOperand(t: any): boolean {
    return t != null && (t.kind === 'array' || t.kind === 'tvector');
  }
  // Refuse every non-scalar operand of a SCALAR_ONLY_OPS call. Returns the
  // failed type, or null when all operands are admissible.
  function checkScalarOnlyOperands(op: any, argTypes: any[], args: any[]): any {
    for (let i = 0; i < argTypes.length; i++) {
      if (_isNonScalarOperand(argTypes[i])) {
        return scalarOnlyError(op, i, argTypes[i], args[i].loc);
      }
    }
    return null;
  }

  function argError(op: any, i: any, expected: any, got: any, loc: any) {
    if (got && got.kind === 'failed') return T.failed(op + ' arg type (cascade)');
    diagnostics.push({
      severity: 'error',
      message: op + ': arg ' + (i + 1) + ' expects ' + T.show(expected)
        + ', got ' + T.show(got) + _rowstackHint(expected, got),
      loc,
      // A real-only kernel (det, inv, trace, …) reads only the real part of a
      // complex operand and returns a plausible wrong number.
      ...(_leafPrim(expected) === 'real' && _leafPrim(got) === 'complex' ? { refusesEvaluation: true } : {}),
    });
    return T.failed(op + ' arg type');
  }
  function kwargError(op: any, k: any, expected: any, got: any, loc: any, position?: number) {
    if (got && got.kind === 'failed') return T.failed(op + ' kwarg type (cascade)');
    const message = op + ': ' + (position === undefined ? 'kwarg "' + k + '"' : 'arg ' + (position + 1) + ' ("' + k + '")')
      + ' expects ' + T.show(expected) + ', got ' + T.show(got) + _rowstackHint(expected, got);
    // An inline constructor can be inferred more than once; report it once.
    const key = message + '@' + JSON.stringify(loc?.start);
    if (!kwargReported.has(key)) {
      kwargReported.add(key);
      diagnostics.push({ severity: 'error', message, loc,
        // Named and positional parameters share the real-only kernel gate.
        ...(_leafPrim(expected) === 'real' && _leafPrim(got) === 'complex' ? { refusesEvaluation: true } : {}),
      });
    }
    return T.failed(op + ' kwarg type');
  }
  const kwargReported = new Set<string>();

  // ===================================================================
  // Value-set inference (spec §11 third `%meta` slot; engine-concepts
  // §17.3 valueset domain). Classifies every node's value into the
  // strongest statically known §03 set (a measure node's set is its
  // support), via the producer catalogue + a natural-extent fallback
  // (every value-typed node's set is at least its type's extent).
  // Mirrors flatppl-rust `flatppl-infer::call_valueset`; the vocabulary
  // + lattice live in `value-set.ts`. Runs BEFORE the mass pass — the
  // Lebesgue/Counting mass rule consumes set boundedness (§17.3
  // dependency order: valueset < normalization).
  // ===================================================================
  const vsetCache = new Map<string, any>();
  const vsetInProgress = new Set<string>();

  // resolveDim for stdsimplex(n) / cartpow(S, n): try the literal, then
  // the const-eval resolver (length/lengthof short-circuits included).
  const _resolveDim = (ir: any): any => {
    const v = resolveIntegerShape(ir);
    return v != null ? v : null;
  };

  // The §08 Domain/Support column → a value set. Keys on the op name, so
  // it works even where the measure TYPE is still `deferred`.
  // The static length of a rank-1-array node — from its inferred type
  // if annotated, else structurally (an inline `vector(...)` literal, or
  // a ref's binding type). typeinfer doesn't write `meta.type` on every
  // kwarg arg node, so the structural fallbacks are load-bearing.
  function _arrayLenOf(node: any): any {
    if (!node) return '%dynamic';
    const t = node.meta && node.meta.type;
    if (t && t.kind === 'array' && Array.isArray(t.shape) && t.shape.length === 1) return t.shape[0];
    if (node.kind === 'call' && node.op === 'vector' && Array.isArray(node.args)) return node.args.length;
    if (node.kind === 'ref' && loweredModule.bindings.has(node.name)) {
      const bt = loweredModule.bindings.get(node.name).inferredType;
      if (bt && bt.kind === 'array' && Array.isArray(bt.shape) && bt.shape.length === 1) return bt.shape[0];
    }
    return '%dynamic';
  }

  // The static length of a vector-typed parameter (named kwarg or
  // positional), for simplex / cartpow sizes.
  function _paramDim(ir: any, kw: string, posIdx: number): any {
    let arg = ir.kwargs && ir.kwargs[kw];
    if (!arg && Array.isArray(ir.args)) arg = ir.args[posIdx];
    return _arrayLenOf(arg);
  }

  function _vectorDimOf(ir: any): any { return _arrayLenOf((ir.args || [])[0]); }

  // Widen heterogeneous element sets to the strongest named set
  // containing all of them (mirrors Rust `join_scalar_sets`): so a
  // literal weight vector `[0.7, 0.3]` (singleton-interval elements)
  // widens to `nonnegreals`, letting `l1unit`'s simplex guard fire.
  const _VECTOR_JOIN_CANDIDATES = [
    vsLib.POSINTEGERS, vsLib.NONNEGINTEGERS, vsLib.INTEGERS, vsLib.UNITINTERVAL,
    vsLib.POSREALS, vsLib.NONNEGREALS, vsLib.REALS, vsLib.BOOLEANS, vsLib.COMPLEXES,
  ];
  function _joinScalarSets(sets: any[]): any {
    if (sets.length === 0) return null;
    const first = sets[0];
    if (first !== vsLib.UNKNOWN && sets.every((s) => vsLib.equal(s, first))) return first;
    for (const cand of _VECTOR_JOIN_CANDIDATES) {
      if (sets.every((s) => vsLib.subsetOf(s, cand))) return cand;
    }
    return null;
  }

  // Value set of a node, attaching `meta.valueset` on calls. Memoised on
  // the node (and via `vsetOfBinding` for refs). Producer rules +
  // natural-extent fallback.
  function valuesetOfExpr(ir: any): any {
    if (ir && ir.kind === 'call' && ir.meta && ir.meta.valueset !== undefined) {
      return ir.meta.valueset;
    }
    let vs = _computeValueset(ir);
    // Natural-extent fallback: a value-typed node's set is at least its
    // type's extent (spec §11 total discipline).
    if (vs === vsLib.UNKNOWN && ir && ir.kind === 'call' && ir.meta && ir.meta.type) {
      const nat = vsLib.naturalOf(ir.meta.type);
      if (nat !== vsLib.UNKNOWN) vs = nat;
    }
    if (ir && ir.kind === 'call' && ir.meta) ir.meta.valueset = vs;
    return vs;
  }

  function _computeValueset(ir: any): any {
    if (!ir) return vsLib.UNKNOWN;
    if (ir.kind === 'lit') return vsLib.literalValueset(ir);
    if (ir.kind === 'const') return vsLib.constValueset(ir.name);
    if (ir.kind === 'ref') {
      return loweredModule.bindings.has(ir.name) ? vsetOfBinding(ir.name) : vsLib.UNKNOWN;
    }
    if (ir.kind !== 'call') return vsLib.UNKNOWN;
    const op = ir.op;
    const args = ir.args || [];
    if (Object.prototype.hasOwnProperty.call(FIXED_IMAGE_OPS, op)) {
      return ir.meta?.type?.prim === 'complex' ? vsLib.COMPLEXES : FIXED_IMAGE_OPS[op];
    }
    switch (op) {
      // Parameters / loaded sets, and reference-measure supports.
      case 'elementof': case 'external':
        return vsLib.setExprValueset(args[0], _resolveDim, _resolveSetRef);
      case 'Lebesgue': case 'Counting':
        return vsLib.setExprValueset(supportArgOf(ir), _resolveDim, _resolveSetRef);
      // Drawing yields a value in the measure's support.
      case 'draw': return valuesetOfExpr(args[0]);
      case 'lawof': return valuesetOfExpr(args[0]);
      // Reweighting / truncation never grows the support.
      case 'normalize': return valuesetOfExpr(args[0]);
      case 'bayesupdate':
      case 'weighted': case 'logweighted': case 'tilt': return valuesetOfExpr(args[1]);
      case 'truncate': {
        const s = vsLib.setExprValueset(args[1], _resolveDim, _resolveSetRef);
        return s === vsLib.UNKNOWN ? valuesetOfExpr(args[0]) : s;
      }
      case 'iid': {
        const inner = valuesetOfExpr(args[0]);
        const t = ir.meta && ir.meta.type;
        if (inner !== vsLib.UNKNOWN && t && t.kind === 'measure'
            && t.domain && t.domain.kind === 'array'
            && Array.isArray(t.domain.shape) && t.domain.shape.length === 1) {
          return vsLib.cartpow(inner, t.domain.shape[0]);
        }
        return vsLib.UNKNOWN;
      }
      case 'record': {
        if (!ir.fields?.length || ir.meta?.type?.kind !== 'record') return vsLib.UNKNOWN;
        const sets = ir.fields.map((f: any) => valuesetOfExpr(f.value));
        return sets.includes(vsLib.UNKNOWN) ? vsLib.UNKNOWN
          : vsLib.cartprod(sets, ir.fields.map((f: any) => f.name));
      }
      case 'broadcast': {
        // §04: the inferred result supplies the axes, the cell call supplies
        // the range. Only a fixed range applies to every cell without knowing
        // the argument values at each position.
        const head = resolveBindingRefs(args[0]);
        const body = head?.op === 'functionof' ? head.body : null;
        const bare = head?.kind === 'ref' && head.ns === 'self' && !loweredModule.bindings.has(head.name);
        const member = head?.kind === 'ref' && head.ns !== 'self'
          ? require('./standard-modules.ts').standardModuleBinding(
            { kind: 'call', target: head }, loweredModule.bindings, 'rhs') : null;
        const cellOp = bare ? head.name : member?.kind === 'distribution' ? member.op : body?.op;
        if (typeof cellOp !== 'string') return vsLib.UNKNOWN;
        const type = ir.meta?.type;
        const domain = type?.kind === 'measure' ? type.domain : type;
        const axes = type?.kind === 'measure' ? type.batchShape ?? [] : domain?.shape ?? [];
        const cell = axes.length ? domain?.elem : domain;
        if (cell?.kind !== 'scalar' && !(cell?.kind === 'array' && cell.rank === 1
            && MULTIVARIATE_VECTOR_DIST_LEN[cellOp])) return vsLib.UNKNOWN;
        const set = type.kind === 'measure'
          ? distributionSupport(body ?? { op: cellOp }, { paramDim: () => cell.shape?.[0] ?? '%dynamic' })
          : FIXED_IMAGE_OPS[cellOp];
        if (!set || !vsLib.subsetOf(set, vsLib.naturalOf(cell))) return vsLib.UNKNOWN;
        return axes.reduceRight(vsLib.cartpow, set);
      }
      // Normalization functions (spec §07).
      case 'softmax':
      case 'l1unit': {
        const argSet = valuesetOfExpr(args[0]);
        const dim = _vectorDimOf(ir);
        const n = typeof dim === 'number' ? dim
          : (argSet?.vs === 'cartpow' || argSet?.vs === 'stdsimplex') ? argSet.n : dim;
        // §07 leaves empty inputs empty, with coordinate sum zero. A dynamic
        // length alone cannot prove nonemptiness; an actual simplex can.
        if (!(typeof n === 'number' ? n > 0 : argSet?.vs === 'stdsimplex')) return vsLib.UNKNOWN;
        if (op === 'l1unit'
            && !vsLib.subsetOf(argSet, vsLib.cartpow(vsLib.NONNEGREALS, '%dynamic'))) return vsLib.UNKNOWN;
        return vsLib.stdsimplex(n);
      }
      case 'vector': {
        const sets = args.map(valuesetOfExpr);
        const elem = _joinScalarSets(sets);
        return elem == null ? vsLib.UNKNOWN
          : vsLib.cartpow(elem, args.length);
      }
      default:
        if (ir.moduleDistribution || builtins.DISTRIBUTIONS.has(op) || require('./regression.ts').NAMES.has(op)) {
          return distributionSupport(ir, {
            paramDim: _paramDim, resolveDim: _resolveDim, resolveSetRef: _resolveSetRef,
          });
        }
        return vsLib.UNKNOWN;
    }
  }

  function vsetOfBinding(name: string): any {
    if (vsetCache.has(name)) return vsetCache.get(name);
    if (vsetInProgress.has(name)) return vsLib.UNKNOWN;
    const b = loweredModule.bindings.get(name);
    if (!b || !b.rhs) { vsetCache.set(name, vsLib.UNKNOWN); return vsLib.UNKNOWN; }
    vsetInProgress.add(name);
    const vs = valuesetOfExpr(b.rhs);
    vsetInProgress.delete(name);
    vsetCache.set(name, vs);
    return vs;
  }

  // Fill `meta.valueset` on every call node. Run before fillMasses.
  function fillValuesets() {
    const irWalk = require('./ir-walk.ts');
    const visit = (ir: any) => {
      if (!ir || typeof ir !== 'object') return;
      if (ir.kind === 'call' && ir.meta && ir.meta.valueset === undefined) {
        valuesetOfExpr(ir);
      }
      irWalk.forEachIRChild(ir, visit);
    };
    visitBindings(visit);
  }

  // ===================================================================
  // Domain-contract checks (spec §08 parameter domains; engine-concepts
  // §17.3 — a CONSUMER of the valueset domain). On top of the landed
  // valueset inference: a distribution parameter whose value set is
  // PROVABLY disjoint from the parameter's required domain is a static
  // error (e.g. `Normal(sigma = -1.0)`, `Beta(alpha = 0.0)`). Strictly
  // conservative — fires only on a proven violation (a non-positive real
  // literal, or a binding whose interval lies wholly outside), never on
  // a maybe (a bare `reals`/`unknown`/`deferred` parameter passes).
  //
  // Scalar params only. A vector param's element signs are not provable
  // here — a literal weight vector's value set widens to a named set
  // (`reals`) that has lost per-element negativity, and an array-typed
  // ref carries only its natural `cartpow(reals, …)` extent — so
  // Categorical/Dirichlet/Multinomial simplex contracts wait for a
  // per-element value set (TODO §11). Param names/positions mirror
  // `sampler.REGISTRY` (verified, not guessed).
  const _DOMAIN_CONTRACTS: Record<string, any[]> = {
    Normal:       [{ name: 'sigma', pos: 1, domain: vsLib.POSREALS, label: 'positive (a standard deviation)' }],
    LogNormal:    [{ name: 'sigma', pos: 1, domain: vsLib.POSREALS, label: 'positive' }],
    Exponential:  [{ name: 'rate',  pos: 0, domain: vsLib.POSREALS, label: 'positive (a rate)' }],
    Poisson:      [{ name: 'rate',  pos: 0, domain: vsLib.POSREALS, label: 'positive (a rate)' }],
    Gamma:        [{ name: 'shape', pos: 0, domain: vsLib.POSREALS, label: 'positive' },
                   { name: 'rate',  pos: 1, domain: vsLib.POSREALS, label: 'positive' }],
    InverseGamma: [{ name: 'shape', pos: 0, domain: vsLib.POSREALS, label: 'positive' },
                   { name: 'scale', pos: 1, domain: vsLib.POSREALS, label: 'positive' }],
    Beta:         [{ name: 'alpha', pos: 0, domain: vsLib.POSREALS, label: 'positive' },
                   { name: 'beta',  pos: 1, domain: vsLib.POSREALS, label: 'positive' }],
    Weibull:      [{ name: 'shape', pos: 0, domain: vsLib.POSREALS, label: 'positive' },
                   { name: 'scale', pos: 1, domain: vsLib.POSREALS, label: 'positive' }],
    Rayleigh:     [{ name: 'scale', pos: 0, domain: vsLib.POSREALS, label: 'positive' }],
    Pareto:       [{ name: 'shape', pos: 0, domain: vsLib.POSREALS, label: 'positive' },
                   { name: 'scale', pos: 1, domain: vsLib.POSREALS, label: 'positive' }],
    Cauchy:       [{ name: 'scale', pos: 1, domain: vsLib.POSREALS, label: 'positive' }],
    Laplace:      [{ name: 'scale', pos: 1, domain: vsLib.POSREALS, label: 'positive' }],
    Logistic:     [{ name: 's',     pos: 1, domain: vsLib.POSREALS, label: 'positive (a scale)' }],
    StudentT:     [{ name: 'nu',    pos: 0, domain: vsLib.POSREALS, label: 'positive (degrees of freedom)' }],
    ChiSquared:   [{ name: 'k',     pos: 0, domain: vsLib.POSREALS, label: 'positive (degrees of freedom)' }],
    GeneralizedNormal: [{ name: 'alpha', pos: 1, domain: vsLib.POSREALS, label: 'positive' },
                        { name: 'beta',  pos: 2, domain: vsLib.POSREALS, label: 'positive' }],
    NegativeBinomial:  [{ name: 'alpha', pos: 0, domain: vsLib.POSREALS, label: 'positive' },
                        { name: 'beta',  pos: 1, domain: vsLib.POSREALS, label: 'positive' }],
    NegativeBinomial2: [{ name: 'psi',   pos: 1, domain: vsLib.POSREALS, label: 'positive' }],
    Bernoulli:    [{ name: 'p', pos: 0, domain: vsLib.UNITINTERVAL, label: 'in the unit interval [0, 1]' }],
    Geometric:    [{ name: 'p', pos: 0, domain: vsLib.UNITINTERVAL, label: 'in the unit interval [0, 1]' }],
    Binomial:     [{ name: 'p', pos: 1, domain: vsLib.UNITINTERVAL, label: 'in the unit interval [0, 1]' }],
    // §07 "Elementary functions" states `posreals` ALONE for these four, with
    // no `complexes` beside it as `log` and `sqrt` carry. §03 "Sets" makes
    // `posreals` the half-line (0, +inf], which excludes 0, so a provably
    // non-positive argument is a domain violation the same way `Normal(sigma =
    // -1.0)` is.
    log2:         [{ name: 'x', pos: 0, domain: vsLib.POSREALS, label: 'positive (posreals; spec §07 log2 domain)' }],
    log10:        [{ name: 'x', pos: 0, domain: vsLib.POSREALS, label: 'positive (posreals; spec §07 log10 domain)' }],
    gamma:        [{ name: 'x', pos: 0, domain: vsLib.POSREALS, label: 'positive (posreals; spec §07 gamma domain)' }],
    loggamma:     [{ name: 'x', pos: 0, domain: vsLib.POSREALS, label: 'positive (posreals; spec §07 loggamma domain)' }],
  };

  // A value set PROVABLY disjoint from `domain`. Only an interval value
  // set (the form a real literal `-1.0` → `interval(-1,-1)` takes, or a
  // bounded binding) can prove it — every named set straddles 0. Posreals
  // excludes 0 (so `0.0` violates a `positive` param); nonnegreals admits
  // it; unitinterval admits `[0,1]`.
  function _provablyDisjoint(vs: any, domain: any): boolean {
    if (!vs || typeof vs !== 'object' || vs.vs !== 'interval') return false;
    const lo = vs.lo, hi = vs.hi;
    if (domain === vsLib.POSREALS || domain === vsLib.POSINTEGERS) return hi <= 0;
    if (domain === vsLib.NONNEGREALS || domain === vsLib.NONNEGINTEGERS) return hi < 0;
    if (domain === vsLib.UNITINTERVAL) return hi < 0 || lo > 1;
    if (domain?.vs === 'interval') return hi < domain.lo || lo > domain.hi;
    return false;
  }

  // §04 load-time substitution preserves the declared input domain. Read
  // that declaration in its own module: external's ordinary inferred type
  // may be deferred, and a named set belongs to the loaded namespace.
  function checkModuleSubstitutionTypes() {
    if (!modules?.size) return;
    const reg = loweredModule.moduleRegistry || {};
    for (const [name, b] of loweredModule.bindings) {
      if (b.rhs?.op !== 'load_module' || !b.rhs.assigns?.length) continue;
      const dep = modules.get(reg[name]?.path);
      if (!dep) continue;
      const depContext = createInferenceContext(dep.loweredModule, {
        modules, reuseInferred: true,
        resolveFixed: require('./fixed-eval.ts').makeResolver({ loweredModule: dep.loweredModule }),
      });
      for (const a of b.rhs.assigns) {
        const input = dep.loweredModule.bindings.get(a.name)?.rhs;
        if (input?.op !== 'external' && input?.op !== 'elementof') continue;
        const expected = depContext.setValueType(input.args?.[0], []);
        const actual = inferExpr(a.value, []);
        if (!expected || actual.kind === 'failed') continue;
        const loc = a.value.loc || b.rhs.loc;
        if (T.unify(expected, actual, new Map()) == null) {
          diagnostics.push({ severity: 'error', loc,
            message: `module '${name}' input '${a.name}' expects ${T.show(expected)}, got ${T.show(actual)} (spec §04)`,
          });
          continue;
        }
        // Keep the existing domain validator's conservative policy: only a
        // proven exclusion is an error. Literal bounds retain their exact
        // value here even when the published integer valueset is wider.
        let value = a.value;
        if (value.kind === 'ref') {
          const owner = value.ns === 'self' ? loweredModule
            : modules.get(reg[value.ns]?.path)?.loweredModule;
          value = owner?.bindings.get(value.name)?.rhs || value;
        }
        const vs = value.kind === 'lit' && typeof value.value === 'number'
          ? vsLib.interval(value.value, value.value)
          : value.meta?.valueset || vsLib.UNKNOWN;
        const domain = input.meta?.valueset;
        if (_provablyDisjoint(vs, domain)) {
          diagnostics.push({ severity: 'error', loc,
            message: `module '${name}' input '${a.name}' requires ${vsLib.toSexpr(domain)}, `
              + `but the substituted value is provably outside that domain (${vsLib.toSexpr(vs)}) (spec §04)`,
          });
        }
      }
    }
  }

  function checkDomainContracts() {
    const irWalk = require('./ir-walk.ts');
    const visit = (ir: any) => {
      if (!ir || typeof ir !== 'object') return;
      if (ir.kind === 'call' && _DOMAIN_CONTRACTS[ir.op]) {
        for (const c of _DOMAIN_CONTRACTS[ir.op]) {
          let arg = ir.kwargs && ir.kwargs[c.name];
          if (arg == null && Array.isArray(ir.args)) arg = ir.args[c.pos];
          if (arg == null) continue;
          const vs = valuesetOfExpr(arg);
          if (_provablyDisjoint(vs, c.domain)) {
            diagnostics.push({
              severity: 'error',
              message: `${ir.op}: parameter '${c.name}' must be ${c.label}, but its `
                + `value is provably outside that domain (value set `
                + `${vsLib.toSexpr(vs)}).`,
              loc: (arg.loc || ir.loc),
            });
          }
        }
      }
      irWalk.forEachIRChild(ir, visit);
    };
    visitBindings(visit);
  }

  function checkPushfwdDomainContracts() {
    const irWalk = require('./ir-walk.ts');
    // A forward integral needs a defined map. Only a density query needs
    // a single-valued inverse. Follow named measures as well as inline ones.
    const queries: any[] = [];
    // An inverse error is emitted later, after following density references.
    // Remember the owner of the map even when another binding queries it.
    const inverseChecks = new Map<any, any>();
    let owner: string;
    const options = { resolveFixed, resolveDim:_resolveDim, resolveSetRef:_resolveSetRef, paramDim:_paramDim };
    const resolve = (name:string) => loweredModule.bindings.get(name)?.rhs;
    const visit = (ir: any) => {
      if (!ir || typeof ir !== 'object') return;
      if (ir.kind === 'call' && ir.op === 'pushfwd' && Array.isArray(ir.args) && ir.args.length === 2) {
        let failure = mapDomainError(ir.args[0],ir.args[1],resolve,options);
        if (failure?.op === 'pow' && !failure.unsupported) {
          const forward = mapDomainError(ir.args[0],ir.args[1],resolve,{...options,forwardOnly:true});
          if (!forward || forward.unsupported) inverseChecks.set(ir, { failure, owner });
          failure = forward;
        }
        // A missing proof concerns the requested density only. The expanded
        // law is checked again after binding the inputs of a kernel.
        if (failure && !failure.unsupported) diagnostics.push({ severity:'error', loc: failure.loc || ir.loc, message:failure.message });
      }
      if (ir.op === 'densityof' || ir.op === 'logdensityof' || ir.op === 'likelihoodof') queries.push(ir);
      irWalk.forEachIRChild(ir, visit);
    };
    for (const [name, b] of loweredModule.bindings) {
      owner = name;
      const before = diagnostics.length;
      visit(b.rhs);
      qualifyDiagnostics(name, before);
    }
    if (!inverseChecks.size) return;
    const seen = new Set<any>();
    while (queries.length) {
      const ir = queries.pop();
      if (!ir || seen.has(ir)) continue;
      seen.add(ir);
      const inverse = inverseChecks.get(ir);
      if (inverse) {
        const { failure, owner } = inverse;
        diagnostics.push({ severity:'error', loc: failure.loc || ir.loc, message:failure.message });
        qualifyDiagnostics(owner, diagnostics.length - 1);
      }
      if (ir.kind === 'ref') queries.push(resolve(ir.name));
      irWalk.forEachIRChild(ir, (child: any) => { queries.push(child); });
    }
  }

  // ===================================================================
  // Cross-module reification scope (spec §04 "Reification and module
  // scope"). `functionof` / `kernelof` reify within the CURRENT module
  // only: a parametric value reached through a loaded-module reference
  // cannot become a reified input — neither by the automatic trace nor as
  // an explicit boundary node (directly or via a pure alias) — so such a
  // reification is a static error. A loaded module's CALLABLES and FIXED
  // values may still be used in the reified DAG (applied, or closed over);
  // only taking a cross-module PARAMETRIC value as an input is barred.
  // `lawof` is unrestricted (a measure has no input list), so it is not
  // checked here — only the functionof/kernelof input surface is.
  //
  // The phase of a cross-module binding is read from the dependency's
  // already-inferred `LoweredModule` (deps compile before this module —
  // mirrors `resolveUserModuleRef`'s stochastic-boundary check). Only
  // `load_module` deps carry parametric values; standard-module members
  // are engine-provided callables (always fixed), so they are never
  // flagged. Without a bundle the dep is unresolved → nothing is flagged
  // (editor-lint tolerance, matching the load_module rule).
  // ===================================================================
  function checkCrossModuleReification() {
    if (!modules) return;                       // no compile ctx — can't resolve deps
    const irWalk = require('./ir-walk.ts');

    // Phase of a `(%ref <alias> <name>)` cross-module value, via its
    // load_module dependency — or null if not a resolvable cross-module ref.
    function xmodRefPhase(node: any): string | null {
      if (!node || node.kind !== 'ref') return null;
      const ns = node.ns;
      if (!ns || ns === 'self' || ns === 'base' || ns === '%local') return null;
      const reg = loweredModule.moduleRegistry && loweredModule.moduleRegistry[ns];
      if (!reg || reg.kind !== 'load_module' || !reg.path) return null;
      const dep = modules.get(reg.path);
      if (!dep) return null;
      const db = dep.loweredModule.bindings.get(node.name);
      return db ? (db.phase || null) : null;
    }

    // Follow a node through PURE alias bindings (RHS is a bare ref) to its
    // terminal — so a boundary `p = a` with `a = m.theta` resolves to
    // `m.theta`, while `p = y` with `y = m.theta * 2` stops at the derived
    // current-module node `y` (which correctly CUTS the cross-module dep).
    function resolvePureAlias(node: any): any {
      const seen = new Set<string>();
      let cur = node;
      while (cur && cur.kind === 'ref' && cur.ns === 'self' && !seen.has(cur.name)) {
        seen.add(cur.name);
        const b = loweredModule.bindings.get(cur.name);
        if (!b || !b.rhs || b.rhs.kind !== 'ref') break;
        cur = b.rhs;
      }
      return cur;
    }

    // The cross-module parametric value a node designates (after pure
    // aliasing), or null. Callables (fixed) and fixed values are excluded
    // by the phase test — exactly the spec's "callables and fixed values
    // may be used" allowance.
    function xmodParamTarget(node: any): any {
      const t = resolvePureAlias(node);
      return xmodRefPhase(t) === 'parametric' ? t : null;
    }

    function reportXmod(t: any, loc: any, how: string) {
      diagnostics.push({
        severity: 'error',
        message: "'" + t.ns + '.' + t.name + "' is a parametric value from a loaded "
          + 'module and cannot become a reified input (' + how + '). `functionof` / '
          + '`kernelof` reify within the current module only — a loaded module’s '
          + 'callables and fixed values may be used in a reified DAG, but not its '
          + 'parametric values (spec §04 "Reification and module scope").',
        loc,
      });
    }

    // Automatic-trace clause (no explicit boundary): the trace back to
    // parametric leaves would make any cross-module parametric value an
    // input. Walk the reified body's ancestor closure WITHIN this module —
    // follow self-refs into their RHS (which also follows aliases), stop at
    // cross-module refs / placeholders, and do NOT descend into a nested
    // reification's body (its own scope, checked when its node is visited).
    // A clean trace is valid at every use. Trace failures again to report
    // each offending callable at its own source location.
    const cleanBindings = new Set<string>();
    function walkAutoTrace(body: any, reifLoc: any) {
      const seenBindings = new Set<string>();
      const reported = new Set<string>();
      const stack: any[] = [body];
      while (stack.length) {
        const node = stack.pop();
        if (!node || typeof node !== 'object') continue;
        if (node.kind === 'ref') {
          if (node.ns === 'self') {
            if (cleanBindings.has(node.name) || seenBindings.has(node.name)) continue;
            seenBindings.add(node.name);
            const b = loweredModule.bindings.get(node.name);
            if (b && b.rhs) stack.push(b.rhs);
            continue;
          }
          const t = xmodParamTarget(node);       // cross-module parametric leaf?
          if (t) {
            const key = t.ns + '.' + t.name;
            if (!reported.has(key)) {
              reported.add(key);
              reportXmod(t, reifLoc, 'reached by the automatic trace');
            }
          }
          continue;                              // %local / base / cross-module: leaf
        }
        if (node.kind === 'call' && node.op === 'functionof') continue;  // nested scope
        irWalk.forEachIRChild(node, (c: any) => stack.push(c));
      }
      if (!reported.size) for (const name of seenBindings) cleanBindings.add(name);
    }

    const visit = (ir: any) => {
      if (!ir || typeof ir !== 'object') return;
      if (ir.kind === 'call' && ir.op === 'functionof') {
        const hasBoundaries = ir.orderedInputs !== false && Array.isArray(ir.params) && ir.params.length > 0;
        if (hasBoundaries) {
          // Explicit-boundary clause. A boundary's origin is `paramSources`
          // (a bare FieldAccess boundary like `p = m.theta` is rejected at
          // lowering, so a cross-module boundary is always a local-binding
          // source that pure-aliases the cross-module value, e.g.
          // `a = m.theta; functionof(…, p = a)`). A `placeholder` source is
          // a fresh formal — never cross-module. A `binding` source whose
          // pure-alias chain lands on a cross-module parametric value
          // names it as an input → error; a DERIVED local binding
          // (`y = m.theta * 2`) stops the alias resolution at `y`, correctly
          // cutting the cross-module dependency.
          const srcs = ir.paramSources || [];
          const kws = ir.paramKwargs || [];
          for (let i = 0; i < srcs.length; i++) {
            const src = srcs[i];
            if (!src || src.kind !== 'binding') continue;
            const t = xmodParamTarget({ kind: 'ref', ns: 'self', name: src.name });
            if (t) reportXmod(t, ir.loc,
              "named as the explicit boundary input '" + (kws[i] || src.name) + "'");
          }
        } else {
          walkAutoTrace(ir.body, ir.loc);
        }
        // fall through: descend to find NESTED reifications (own scope/check)
      }
      irWalk.forEachIRChild(ir, visit);
    };
    visitBindings(visit);
  }

  // ===================================================================
  // Mass-class inference (spec §11 "Total-mass classes"; engine-concepts
  // §17.3 normalization domain). A second pass after the type walk: for
  // every measure-typed binding, classify its total mass by composing
  // the per-op rules over the measure expression, and emit the spec-§06
  // static error when `normalize` is applied to a measure whose mass is
  // null or (locally-)infinite. Mirrors flatppl-rust's `flatppl-infer`
  // `fill_mass`; the structural recursion parallels the numeric
  // `derivations.closedFormLogTotalmass` (two domains over the same §17
  // walk — a class here, a log-number there; a property test pins their
  // agreement). Conservative throughout: an unrecognised shape is
  // MASS_UNKNOWN, never a guessed class, so the normalize diagnostic
  // cannot false-positive.
  // ===================================================================
  const massCache = new Map<string, any>();
  const massInProgress = new Set<string>();
  // Per-NODE memo. Keyed by the IR node and NOT by its `meta.type`,
  // because unification SHARES one type object between nodes: in
  // `N = Normal(…); m2 = weighted(2.0, N)`, `m2`'s result type is the
  // very object that is `N`'s, so a `meta.type.mass` read answers with
  // whichever neighbour was classified last rather than with this
  // node's own class. The draw gate below rejects on that answer, so
  // reading a neighbour's class would refuse a correct model.
  const massNodeCache = new WeakMap<object, any>();
  const boundaryMasses = new Map<string, Map<any, any>>();
  const massCallActive = new Set<string>();
  const appliedBodyCache = new WeakMap<object, any>();

  /** Imported refinements belong to the dependency. */
  function importedBinding(ir: any): any {
    if (ir?.kind !== 'ref' || ir.ns === 'self' || ir.ns === '%local') return null;
    const path = loweredModule.moduleRegistry?.[ir.ns]?.path;
    return path && modules?.get(path)?.loweredModule.bindings.get(ir.name);
  }

  /** Preserve measure arguments through ordinary user functions such as id(M). */
  function appliedFunctionBody(ir: any): any {
    if (ir?.kind !== 'call' || ir.op || ir.target?.ns !== 'self') return null;
    if (appliedBodyCache.has(ir)) return appliedBodyCache.get(ir);
    const fn = loweredModule.bindings.get(ir.target.name)?.rhs;
    if (fn?.op !== 'functionof' || !fn.body) return null;
    const actuals = new Map<string, any>();
    for (let i = 0; i < (fn.params || []).length; i++) {
      const actual = ir.args?.[i] ?? ir.kwargs?.[fn.paramKwargs?.[i] || fn.params[i]];
      if (!actual) return null;
      actuals.set(fn.params[i], actual);
    }
    const body = require('./ir-walk.ts').mapIRScoped(fn.body, (node: any, shadowed: Set<string>) =>
      node?.kind === 'ref' && (node.ns === 'self' || node.ns === '%local')
        && !shadowed.has(node.name) && actuals.has(node.name)
        ? actuals.get(node.name) : node?.meta ? { ...node, meta: { ...node.meta } } : node);
    appliedBodyCache.set(ir, body);
    return body;
  }

  // Boundedness of a set expression (spec §03), for the Lebesgue /
  // Counting mass rule — read through the valueset layer (§17.3: mass
  // CONSUMES set facts; the set vocabulary + boundedness lattice have
  // ONE owner, `value-set.ts`). true / false / null (unknown).
  function setBounded(setIR: any): boolean | null {
    return vsLib.isBounded(vsLib.setExprValueset(setIR, _resolveDim, _resolveSetRef));
  }

  // Is this weight provably the identity scale — `weighted(1, M)` or
  // `logweighted(0, M)`, both of which give dν = dM (spec §06)? A LITERAL
  // only: a ref to a fixed scalar binding is a constant this pass does not
  // evaluate, so it is not provably one.
  function isIdentityScale(op: string, weightIR: any): boolean {
    if (!weightIR || weightIR.kind !== 'lit') return false;
    return weightIR.value === (op === 'logweighted' ? 0 : 1);
  }

  // A fixed-phase scalar weight rescales by a constant — preserving the
  // mass class (modulo normalized→finite). A parametric / stochastic
  // / function / inline weight does not qualify (spec §06 + Rust rule).
  function isFixedScalarWeight(weightIR: any): boolean {
    if (!weightIR) return false;
    if (weightIR.kind === 'lit' && typeof weightIR.value === 'number') return true;
    if (weightIR.kind === 'ref' && loweredModule.bindings.has(weightIR.name)) {
      const b = loweredModule.bindings.get(weightIR.name);
      return !!(b && b.phase === 'fixed'
        && b.inferredType && b.inferredType.kind === 'scalar');
    }
    return false;
  }

  // Mass class of a measure expression, composing the per-op rules.
  // Wrapper: memoise on the node (so a measure node is classified — and
  // its normalize diagnostic fired — exactly once across both fill
  // passes) and stamp the class onto the call's `meta.type` for %meta
  // emission.
  //
  // COPY-ON-WRITE, not mutation: `ir.meta.type` is not always this node's own
  // object. `inferWeighted` (and any op with the same "result is the same
  // measure type" shortcut) returns its base argument's type object verbatim
  // rather than a copy, so `weighted(0.3, n1)`'s own node and `n1`'s node end
  // up with `meta.type` pointing at ONE shared object. Mutating `.mass` in
  // place on that object stamps whichever node is classified LAST over every
  // other holder's already-correct class — `n1` standalone reports
  // `%normalized`, but once anything reaches `weighted(0.3, n1)` its `%finite`
  // overwrites `n1`'s own reported mass too, and any reader of `n1`'s
  // `inferredType.mass` (viewer, LSP hover, a conformance harness) sees a
  // value that depends on unrelated code elsewhere in the module. Replacing
  // the object here instead of writing through it means each node's stamp is
  // independent of processing order and of how many other nodes alias its
  // pre-stamp type object.
  function massOfExpr(ir: any): any {
    if (ir && typeof ir === 'object' && massNodeCache.has(ir)) {
      return massNodeCache.get(ir);
    }
    const m = _computeMass(ir);
    if (ir && typeof ir === 'object') massNodeCache.set(ir, m);
    if (ir && ir.kind === 'call' && ir.meta && ir.meta.type) {
      if (ir.meta.type.kind === 'measure') {
        ir.meta.type = { ...ir.meta.type, mass: m };
      } else if (ir.meta.type.kind === 'kernel'
          && ir.meta.type.result && ir.meta.type.result.kind === 'measure') {
        // A kernel-typed measure-algebra node (a `joint` over kernels) carries
        // its class on the OUTPUT measure — §11: a kernel's `%mass` is "the
        // total-mass class of the output measure, uniform over all inputs".
        ir.meta.type = { ...ir.meta.type, result: { ...ir.meta.type.result, mass: m } };
      }
    }
    return m;
  }

  // A shape no rule below covers is §11's `%deferred` ("not yet
  // inferred"), NOT `%unknown` ("nothing beyond s-finiteness known").
  // The two used to collapse onto UNKNOWN here, which was invisible while
  // the class was only `%meta` decoration; the draw gate makes it
  // load-bearing, since it rejects `unknown` and passes `deferred`. So an
  // op this pass has no rule for (a user call, a §09 catalogue member, a
  // shape added later) must answer `deferred` or the gate turns every gap
  // in mass inference into an error on a well-formed model. A rule that
  // RAN and concluded nothing still answers `unknown`.
  function _computeMass(ir: any, mass = massOfExpr, boundary = new Set<string>()): any {
    if (!ir) return T.MASS_DEFERRED;
    const imported = importedBinding(ir);
    if (imported) return imported.inferredType?.mass ?? T.MASS_DEFERRED;
    if (ir.kind === 'ref' && ir.ns === 'self' && loweredModule.bindings.has(ir.name)) {
      if (boundary.size === 0) return massOfBinding(ir.name);
      if (boundary.has(ir.name)) return T.MASS_DEFERRED;
      const binding = loweredModule.bindings.get(ir.name);
      return binding?.inferredType?.kind === 'measure'
        ? mass(binding.rhs) : T.MASS_DEFERRED;
    }
    if (ir.kind !== 'call') return T.MASS_DEFERRED;
    // APPLYING a kernel yields its output measure, and §11 makes a kernel's
    // `%mass` "the total-mass class of the output measure, uniform over all
    // inputs" — so an application carries the callee's class unchanged, at every
    // input. This arm is not decoration: `inferUserCall` returns the callee's
    // `result` type OBJECT itself, so falling through to `deferred` here STAMPED
    // that `deferred` back over the kernel's own class, and `deferred` is the
    // class the draw gate passes where `unknown` fails.
    if (ir.target && ir.target.ns === 'self' && !ir.op) {
      if (loweredModule.bindings.get(ir.target.name)?.inferredType?.kind === 'function') {
        const body = appliedFunctionBody(ir);
        if (body) {
          if (massCallActive.has(ir.target.name)) return T.MASS_UNKNOWN;
          for (const arg of [...(ir.args || []), ...Object.values(ir.kwargs || {})]) {
            if (isMeasureTyped(arg)) mass(arg);
          }
          massCallActive.add(ir.target.name);
          try { return mass(body); } finally { massCallActive.delete(ir.target.name); }
        }
      }
      return kernelOutputMass(ir.target.name, boundary);
    }
    const op = ir.op;
    const args = ir.args || [];

    // §09 ContinuedPoisson is a density-only measure. Its continuous
    // extension does not inherit Poisson's normalization.
    const target = op === 'broadcast' ? args[0] : ir.target;
    const member = ir.moduleDistribution ? op : target?.name === 'ContinuedPoisson'
      && require('./standard-modules.ts').standardModuleBinding(
        { kind: 'call', target }, loweredModule.bindings, 'rhs')?.op;
    if (member === 'ContinuedPoisson') return T.MASS_UNKNOWN;

    // Reference measures: finite on a bounded support, locally finite
    // on an unbounded one.
    if (op === 'Lebesgue' || op === 'Counting') {
      const b = setBounded(supportArgOf(ir));
      return b === true ? T.MASS_FINITE
        : b === false ? T.MASS_LOCALLY_FINITE
        : T.MASS_UNKNOWN;
    }
    // Every other distribution constructor — incl. Dirac, the named §08
    // distributions, and the Poisson processes (proper probability
    // measures over point configurations) — is normalized.
    if (builtins.DISTRIBUTIONS.has(op) || require('./regression.ts').NAMES.has(op)) return T.MASS_NORMALIZED;

    switch (op) {
      // Reification retains source mass so invalid draws cannot hide it.
      case 'lawof':
        return reifiedLawMass(args[0], boundary, mass);
      case 'tilt': return T.MASS_NORMALIZED;
      case 'normalize': {
        const base = mass(args[0]);
        if (base === T.MASS_NULL) {
          diagnostics.push({ severity: 'error',
            message: 'normalize: a measure with zero total mass cannot be normalized (spec §06)',
            loc: ir.loc });
        } else if (base === T.MASS_LOCALLY_FINITE) {
          diagnostics.push({ severity: 'error',
            message: 'normalize: a measure with infinite total mass cannot be normalized (spec §06)',
            loc: ir.loc });
        }
        return T.MASS_NORMALIZED;
      }
      // A markovchain trajectory is the product of its n transition measures
      // (spec §06 dependent composition), so the step kernel's class carries
      // to the trajectory exactly as `iid`'s base does — a probability kernel
      // gives a probability measure. The step is classified through its BODY.
      //
      // Unlike `broadcast` below, there is no bare-§08-distribution-name arm:
      // `broadcast(Normal, mu = …, sigma = …)` is a canonical spelling, but a
      // bare `Normal` is not a Markov kernel `(state) -> measure_over_state` —
      // it takes two parameters, not one state — so the classifier refuses it
      // and such an arm could only ever fire on a program that does not lower.
      // `kscan` is the same product over the same step kernel (§06), so it
      // classifies identically — the exogenous input changes which
      // distribution a step is, never its mass class.
      case 'markovchain':
      case 'kscan': {
        const resolved = resolveBindingRefs(args[0]);
        const step = (resolved && resolved.kind === 'call' && resolved.body)
          ? reifiedMass(resolved, boundary)
          : T.MASS_DEFERRED;
        return (step === T.MASS_NORMALIZED || step === T.MASS_NULL
          || step === T.MASS_FINITE || step === T.MASS_DEFERRED)
          ? step : T.MASS_UNKNOWN;
      }
      // iid is a homomorphism on the mass class (Nᵗʰ power preserves it).
      case 'iid': {
        const base = mass(args[0]);
        return (base === T.MASS_NORMALIZED || base === T.MASS_NULL
          || base === T.MASS_FINITE || base === T.MASS_LOCALLY_FINITE
          || base === T.MASS_DEFERRED)
          ? base : T.MASS_UNKNOWN;
      }
      // A broadcast call `D.(a, b)` is an independent product of one cell
      // measure per data cell (spec §04 "Broadcasting"), so the cell's
      // class carries to the product exactly as Rust's `broadcast_mass`
      // maps it. The cell measure is the broadcast HEAD applied at a cell:
      // a §08 distribution name is normalized, and a reified kernel /
      // functionof head classifies through its own body. Any other head
      // (a §09 catalogue member, an unresolved name) is not yet inferred.
      case 'broadcast': {
        const head = args[0];
        let cell = T.MASS_DEFERRED;
        if (head && head.kind === 'ref' && builtins.DISTRIBUTIONS.has(head.name)) {
          cell = T.MASS_NORMALIZED;
        } else if (head?.name === 'locscale' && (head.kind === 'const'
            || (head.kind === 'ref' && head.ns === 'self'
              && !loweredModule.bindings.has(head.name)))) {
          cell = mass(args[1]);
        } else {
          const resolved = resolveBindingRefs(head);
          if (resolved && resolved.kind === 'call' && resolved.body) {
            cell = reifiedMass(resolved, boundary);
          }
        }
        if (cell === T.MASS_NORMALIZED || cell === T.MASS_NULL
          || cell === T.MASS_FINITE || cell === T.MASS_DEFERRED) return cell;
        return T.MASS_UNKNOWN;
      }
      // Pushforward is mass-preserving: (f∗M)(whole) = M(whole). Measure
      // is arg 1 (`pushfwd(f, M)`); `locscale(m, …)` carries it at arg 0.
      case 'pushfwd':  return mass(args[1]);
      case 'locscale': return mass(args[0]);
      // weighted(w, M) / logweighted(g, M): a fixed scalar weight keeps
      // the class (normalized demotes to finite — the scale is no longer
      // one); any other weight is unknown.
      //
      // `deferred` may only ride out of here when the weight is provably
      // the IDENTITY scale. Total mass is w · mass(base), so proving it one
      // needs mass(base) = 1/w — and no rule establishes that for a base
      // with no class, so a weight other than one settles "not provably
      // normalized" on its own, whatever the base turns out to be. This
      // rule shipped the other way and the draw gate passed
      // `weighted(2.0, kchain(…))` silently: the class rode a `deferred`
      // base as if the scale did not matter. `unknown` rather than
      // `finite`, because an unclassified base may itself carry infinite
      // mass.
      case 'weighted':
      case 'logweighted': {
        const base = mass(args[1]);
        if (base === T.MASS_NULL) return T.MASS_NULL;
        if (isFixedScalarWeight(args[0])) {
          if (base === T.MASS_NORMALIZED || base === T.MASS_FINITE) return T.MASS_FINITE;
          if (base === T.MASS_LOCALLY_FINITE) return T.MASS_LOCALLY_FINITE;
          if (base === T.MASS_DEFERRED && isIdentityScale(op, args[0])) {
            return T.MASS_DEFERRED;
          }
          return T.MASS_UNKNOWN;
        }
        // A parametric / stochastic weight scales by an unknown factor,
        // so the total mass is unknown whatever the base's class is.
        return T.MASS_UNKNOWN;
      }
      // truncate(M, S) demotes a finite/normalized measure to finite;
      // a locally finite measure becomes finite only on a bounded S.
      //
      // A base with no class falls through to `unknown`, the same closed
      // answer the weighted rule above gives — and for the same reason,
      // which is NOT that a restriction cannot be a probability measure
      // (restricting a mass-5 measure to a region carrying exactly 1 is
      // one). It is that nothing here PROVES the restricted mass, and the
      // gate's rule is reject unless proven. Stating it as "a sub-measure,
      // therefore not a probability measure" is the false version of this
      // argument, and reasoning that way is what let the weighted rule err
      // open on the identical situation.
      case 'truncate': {
        const base = mass(args[0]);
        if (base === T.MASS_NULL) return T.MASS_NULL;
        if (base === T.MASS_NORMALIZED || base === T.MASS_FINITE) return T.MASS_FINITE;
        if (base === T.MASS_LOCALLY_FINITE) {
          return setBounded(args[1]) === true ? T.MASS_FINITE : T.MASS_UNKNOWN;
        }
        return T.MASS_UNKNOWN;
      }
      // superpose is measure addition; select is its discrete-mixture
      // sibling — both combine additively. A superposition whose weights
      // are PROVEN to sum to one is the exception: its total mass is
      // exactly one, so §11's `%normalized` applies rather than merely
      // `%finite`.
      case 'ksuperpose': {
        const head = resolveBindingRefs(args[0]);
        const component = head && head.kind === 'ref' && builtins.DISTRIBUTIONS.has(head.name)
          && head.name !== 'Lebesgue' && head.name !== 'Counting'
          ? T.MASS_NORMALIZED : componentMass(head, mass, boundary);
        if (valuesetOfExpr(args[1])?.vs !== 'stdsimplex') return T.MASS_DEFERRED;
        const operandType = (arg: any) => arg?.meta?.type || loweredModule.bindings.get(arg?.name)?.inferredType || inferExpr(arg, []);
        const wt = operandType(args[1]);
        const wshape = require('./ksuperpose-expand.ts').classifyType(wt)?.shape;
        const operands = [...args.slice(2), ...Object.values(ir.kwargs || {})];
        if (!wshape || operands.some((operand: any) => {
          const shape = require('./ksuperpose-expand.ts').classifyType(operandType(operand))?.shape;
          return !shape || (shape.length && (shape.length !== wshape.length
            || shape.some((n: any, i: number) => n !== 1
              && (typeof n !== 'number' || n !== wshape[i]))));
        })) return component === T.MASS_NORMALIZED ? T.MASS_DEFERRED : T.MASS_UNKNOWN;
        return component === T.MASS_NORMALIZED ? T.MASS_NORMALIZED : T.MASS_UNKNOWN;
      }
      case 'superpose':
        if (superposeIsProvablyNormalized(ir, mass)) return T.MASS_NORMALIZED;
        return additiveMass(args.map(mass));
      case 'select': {
        const br = ir.branches || [];
        const masses = br.map((b: any) =>
          mass(b && b.ir ? b.ir : (b && b.kind ? b
            : (b && b.ref ? { kind: 'ref', ns: 'self', name: b.ref } : null))));
        return additiveMass(masses);
      }
      // Independent product (joint / record-of-measures), qualified for
      // shared ancestry.
      case 'joint':
      case 'record': {
        const comps = Array.isArray(ir.fields)
          ? ir.fields.map((f: any) => f.value) : args;
        return jointMass(comps, mass, boundary);
      }
      // bayesupdate's mass is the evidence integral — a rule ran and it is
      // statically unknown.
      case 'bayesupdate':
        return T.MASS_UNKNOWN;
      // Dependent composition (spec §06 "Dependent composition"). BOTH ops
      // carry the base's class through Markov kernels, and for the same
      // one-line reason.
      //
      // `kchain(M, K1, …)` is the Kleisli bind `ν(B) = ∫ κ(a, B) dμ(a)`;
      // `jointchain(M, K1, …)` is `ν(A × B) = ∫_A κ(a, B) dμ(a)`, retaining
      // all variates. Evaluate either at the WHOLE space: a Markov kernel has
      // κ(a, whole) = 1 for every a, so the integrand collapses to the
      // constant 1 and `ν(whole) = ∫ 1 dμ = μ(whole)`. Total mass is
      // therefore the BASE's, exactly, for any base — normalized, finite or
      // infinite. Equivalently: `kchain` is `jointchain` with the
      // intermediate variate marginalized out, marginalization is a
      // projection pushforward, and the `pushfwd` rule above is
      // mass-preserving. A rule that gave the two different total masses
      // would contradict that rule.
      //
      // §06's "generally intractable" does NOT bear on this. It qualifies
      // evaluating `ν(B)` for a general `B` — the density marginal
      // `∫ densityof(K(a), x) dM(a)` of §06's density section, a function of
      // x. At `B = whole` there is no integral left to do. An earlier
      // revision transplanted that sentence onto the total-mass question and
      // so claimed `unknown` for a finite base, while performing this very
      // computation one line earlier for a normalized one. The `kchain` /
      // `jointchain` asymmetry is real but DENSITY-only.
      //
      // A component with no class yet leaves the chain `deferred` rather
      // than collapsing it to `unknown`. §11's `deferred` is "not yet
      // inferred", so answering `unknown` — which the draw gate REJECTS —
      // would turn every gap in a step kernel's own mass rules into an
      // error on a well-formed model. This is why the rule does not simply
      // test "all normalized".
      //
      // But a gap must not DISCARD a proof either, so the tests below run
      // settled verdicts first. An earlier revision short-circuited on
      // `deferred` before testing the kernels, which let one unclassified
      // component mask a sibling already proven non-Markov:
      // `kchain(N, KT_nonMarkov, KD)` answered `deferred` and passed the draw
      // gate while the same chain without `KD` answered `unknown` and failed
      // it. `deferred` is now reachable only when nothing else settles the
      // chain.
      case 'kchain':
      case 'jointchain': {
        // Keyword form (`jointchain(name = M, …)`) carries its components in
        // `fields`, positional form in `args` — as `joint` / `record` above.
        const comps = Array.isArray(ir.fields) && ir.fields.length > 0
          ? ir.fields.map((f: any) => f.value) : args;
        if (comps.length === 0) return T.MASS_DEFERRED;
        const masses = comps.map((c: any) => componentMass(c, mass, boundary));
        const base = masses[0];
        const kernels = masses.slice(1);
        // "Proven to be something other than a probability measure" — as
        // opposed to `deferred`, which proves nothing either way.
        const settledUnnormalized = (m: any) =>
          m !== T.MASS_NORMALIZED && m !== T.MASS_DEFERRED;
        // A step kernel proven non-Markov settles the chain whatever its
        // siblings are: the identities above need EVERY kernel Markov.
        if (kernels.some(settledUnnormalized)) return T.MASS_UNKNOWN;
        // Kernels not all PROVEN Markov, so neither identity applies. A base
        // already proven non-normalized still settles the chain — `unknown`
        // claims nothing, and a kernel gap must not suppress that proof (it
        // was suppressing the §06 normalize-of-infinite error on
        // `jointchain(Lebesgue(reals), <unclassified kernel>)`). Otherwise the
        // gap rides out as a gap.
        if (kernels.some((m: any) => m === T.MASS_DEFERRED)) {
          return settledUnnormalized(base) ? T.MASS_UNKNOWN : T.MASS_DEFERRED;
        }
        // Every kernel is Markov, so ν(whole) = μ(whole) for both ops: the
        // base's class carries through unchanged, a base gap included.
        return base;
      }
    }
    return T.MASS_DEFERRED;
  }

  // A joint multiplies component masses, including kernel output masses.
  function jointMass(comps: any[], mass = massOfExpr, boundary = new Set<string>()): any {
    return productMass(comps.map((c: any) =>
      isKernelTyped(c) ? componentMass(c, mass, boundary) : mass(c)));
  }

  // The output-measure class of a kernel BINDING, by name. A reified callable
  // carries that measure as `rhs.body`; a kernel built by a measure-algebra op
  // (`joint` over kernels) carries the kernel type on its own node instead, so
  // the node itself is classified. A non-kernel callee has no verdict to give.
  function kernelOutputMass(name: string, boundary = new Set<string>()): any {
    const b = loweredModule.bindings.get(name);
    if (!b || !b.rhs || !b.inferredType || b.inferredType.kind !== 'kernel') {
      return T.MASS_DEFERRED;
    }
    return reifiedMass(b.rhs, boundary);
  }

  /** §04 boundary inputs replace their ancestors before a law is reified. */
  function reifiedMass(ir: any, outer = new Set<string>()): any {
    const body = ir.body || ir;
    const boundary = new Set([...outer, ...(ir.params || [])]);
    if (boundary.size === 0) return massOfExpr(body);
    // Only the names stopped by the boundary affect this classification.
    // A chain of kernels reaches the same body through both its call and
    // its draw sources. Share the result only under the same boundary.
    const key = JSON.stringify([...boundary].sort());
    if (!boundaryMasses.has(key)) boundaryMasses.set(key, new Map());
    const cache = boundaryMasses.get(key)!;
    const mass = (node: any): any => {
      if (cache.has(node)) return cache.get(node);
      cache.set(node, T.MASS_UNKNOWN);
      const result = _computeMass(node, mass, boundary);
      cache.set(node, result);
      return result;
    };
    return mass(body);
  }

  /** Distinct draw nodes carry the joint source measure exactly once. */
  function drawSources(ir: any, boundary = new Set<string>()): any[] {
    const seen = new Set<any>();
    const draws: any[] = [];
    const pending = [{ node: ir, stop: boundary }];
    const { forEachIRChild } = require('./ir-walk.ts');
    while (pending.length) {
      const { node, stop } = pending.pop()!;
      if (!node || seen.has(node)) continue;
      seen.add(node);
      if (node.kind === 'ref' && node.ns === 'self') {
        if (!stop.has(node.name)) pending.push({ node: loweredModule.bindings.get(node.name)?.rhs, stop });
        continue;
      }
      if (node.kind !== 'call' || node.op === 'functionof') continue;
      if (node.op === 'draw') draws.push(node.args[0]);
      const start = pending.length;
      forEachIRChild(node, (child: any) => { pending.push({ node: child, stop }); });
      // Preserve source order when the same draw occurs under two boundaries.
      for (let i = start, j = pending.length - 1; i < j; i++, j--) {
        [pending[i], pending[j]] = [pending[j], pending[i]];
      }
      if (node.target?.ns === 'self') {
        const fn = loweredModule.bindings.get(node.target.name)?.rhs;
        if (fn?.body) pending.push({ node: fn.body, stop: new Set([...stop, ...(fn.params || [])]) });
      }
    }
    // Visit source measures before the draws that use them. The mass
    // cache can then answer nested laws without recursing down the chain.
    return draws.reverse();
  }

  /** A projection of an improper trace need not remain locally finite. */
  function reifiedLawMass(ir: any, boundary = new Set<string>(), mass = massOfExpr): any {
    const resolved = resolveBindingRefs(ir);
    const sources = drawSources(ir, boundary);
    const masses = sources.map(mass);
    if (isMeasureTyped(ir)) masses.push(mass(ir));
    if (masses.every((m: any) => m === T.MASS_NORMALIZED)) return T.MASS_NORMALIZED;
    if (isMeasureTyped(ir) && sources.length === 0) return masses[0];
    if (resolved?.op === 'draw' && sources.length === 1) return masses[0];
    if (masses.some((m: any) => m !== T.MASS_NORMALIZED && m !== T.MASS_DEFERRED)) {
      return T.MASS_UNKNOWN;
    }
    return T.MASS_DEFERRED;
  }

  function isKernelTyped(ir: any): boolean {
    if (ir && ir.kind === 'ref' && loweredModule.bindings.has(ir.name)) {
      const b = loweredModule.bindings.get(ir.name);
      return !!(b && b.inferredType && b.inferredType.kind === 'kernel');
    }
    return !!(ir && ir.meta && ir.meta.type && ir.meta.type.kind === 'kernel');
  }

  // Mass class of one `kchain` / `jointchain` component. The base may be a
  // measure or (kernel-first form) a kernel; every later component is a
  // transition kernel, whose class is the class of the measure it RETURNS —
  // a `normalized` kernel is a Markov kernel.
  //
  // A kernel's output mass is not readable off its type: the JS kernel type
  // carries `result`, and unification SHARES that type object between
  // nodes, so its `mass` slot is whichever neighbour was classified last
  // (the hazard `unprovableNormalization` documents). So the class comes off
  // the reified BODY instead — the same unwrapping the `broadcast` rule
  // performs on its head. A component that is neither a measure nor a
  // reified callable is "not yet inferred", not a verdict.
  function componentMass(ir: any, mass = massOfExpr, boundary = new Set<string>()): any {
    if (!ir || typeof ir !== 'object') return T.MASS_DEFERRED;
    if (isMeasureTyped(ir)) return mass(ir);
    const resolved = resolveBindingRefs(ir);
    if (resolved && resolved.kind === 'call' && resolved.body) {
      return reifiedMass(resolved, boundary);
    }
    return T.MASS_DEFERRED;
  }

  // ------------------------------------------------------------------
  // Is this `superpose(...)` PROVABLY a probability measure?
  //
  // The maths is forced. `superpose` is measure addition (spec §06
  // superpose: `ν(A) = M₁(A) + M₂(A) + …`) and `weighted(w, M)` scales by
  // `w` (spec §06 weighted: `dν = w · dM`), so a superposition of
  // `weighted(wᵢ, mᵢ)` with every `mᵢ` normalized has total mass `Σ wᵢ`.
  // Prove `Σ wᵢ = 1` and the sum is a probability measure. §06 words
  // superpose as "generally not normalized" and recommends
  // `normalize(superpose(weighted(w1, M1), weighted(w2, M2)))` for a
  // mixture — "generally" is what this reads: the normalize spelling
  // stays correct, and stays necessary for everything not proven here.
  //
  // Reads the argument SYNTAX, not the argument masses, and it has to:
  // the mass lattice has no "scaled by an unproven factor" element, so
  // `weighted(psi, m)` with a stochastic `psi` folds to `unknown` and the
  // weights are unrecoverable from the folded class.
  //
  // Requires ALL of: every argument is the positional `weighted(wᵢ, mᵢ)`
  // with `mᵢ` proven normalized; the weights sum to one by one of the three
  // decidable readings below; and every weight is provably in [0, 1], so
  // each component is a measure and the sum is a mixture rather than a
  // signed combination. Mirrors flatppl-rust
  // `superpose_is_provably_normalized`.
  // ------------------------------------------------------------------
  function superposeIsProvablyNormalized(ir: any, mass = massOfExpr): boolean {
    const args = ir.args || [];
    if (args.length === 0) return false;
    if (ir.kwargs && Object.keys(ir.kwargs).length > 0) return false;
    const weights: any[] = [];
    for (const arg of args) {
      const parts = weightedParts(arg);
      if (!parts) return false;
      if (mass(parts.base) !== T.MASS_NORMALIZED) return false;
      weights.push(parts.weight);
    }
    return literalWeightsSumToOne(weights) || complementPair(weights)
      || simplexWeightsCoverVector(weights);
  }

  /** §06: exhaust every coordinate of the same simplex node exactly once. */
  function simplexWeightsCoverVector(weights: any[]): boolean {
    let vector: any;
    const seen = new Set<number>();
    for (const weight of weights) {
      const node = resolveBindingRefs(weight);
      if (node?.op !== 'get' || node.args?.length !== 2) return false;
      const base = resolveBindingRefs(node.args[0]);
      const set = valuesetOfExpr(base);
      if ((vector && vector !== base) || set?.vs !== 'stdsimplex'
          || set.n !== weights.length) return false;
      const index = node.args[1];
      if (index?.kind !== 'lit' || !Number.isInteger(index.value)
          || index.value < 1 || index.value > weights.length || seen.has(index.value)) return false;
      seen.add(index.value);
      vector = base;
    }
    return weights.length > 0;
  }

  // `{weight, base}` of a `weighted(w, M)` call, looking through binding
  // references so a named component (`signal = weighted(w, m)`) reads the
  // same as an inline one. Positional two-argument spelling only: §04
  // lets a built-in take its arguments by keyword too, so
  // `weighted(weight = w, base = m)` is valid FlatPPL that this declines
  // to prove. `logweighted` is deliberately absent — its weight is
  // exp(logweight), so a sum of one is a different, non-linear question.
  function weightedParts(ir: any): { weight: any, base: any } | null {
    const node = resolveBindingRefs(ir);
    if (!node || node.kind !== 'call' || node.op !== 'weighted') return null;
    const args = node.args || [];
    if (args.length !== 2) return null;
    if (node.kwargs && Object.keys(node.kwargs).length > 0) return null;
    return { weight: args[0], base: args[1] };
  }

  // Follow `self`-namespace ref hops to the bound right-hand side.
  function resolveBindingRefs(ir: any): any {
    let node = ir;
    const seen = new Set();
    while (node?.kind === 'ref' && node.ns === 'self') {
      if (seen.has(node.name)) return null;
      seen.add(node.name);
      const b = loweredModule.bindings.get(node.name);
      if (!b || !b.rhs) break;
      node = b.rhs;
    }
    return node;
  }

  // All weights are non-negative literals whose DECLARED DECIMAL values
  // sum to exactly one.
  //
  // "Declared decimal" is the load-bearing choice, and it is neither f64
  // addition nor the exact value of the stored doubles. On three readings
  // of the same weights:
  //
  //   [0.3, 0.7]                  f64 addition gives exactly 1, the stored
  //                               doubles sum to 0.99999999999999994…, the
  //                               declared decimals sum to 1 → ACCEPTED.
  //   [0.3333333333333333] × 3    f64 addition gives exactly 1 (two
  //                               roundings land on it), the declared
  //                               decimals sum to 0.9999999999999999 →
  //                               REJECTED. An f64 fold would have accepted
  //                               a mixture whose weights, as written, do
  //                               not sum to one.
  //   [0.1] × 10                  declared decimals sum to 1 → ACCEPTED,
  //                               and this must not depend on f64 addition
  //                               happening to agree.
  //
  // So the proof is exact rational arithmetic over what the model says,
  // never over what a particular float width does with it — FlatPPL
  // mandates no precision, and this verdict must not move with the
  // engine's.
  function literalWeightsSumToOne(weights: any[]): boolean {
    const parsed = weights.map(decimalLiteral);
    if (parsed.some((p) => p === null)) return false;
    // A negative weight makes the component a signed measure, not a measure.
    if (parsed.some((p: any) => p.mantissa < 0n)) return false;
    const scale = Math.max(...parsed.map((p: any) => p.scale));
    let total = 0n;
    for (const p of parsed as any[]) {
      total += p.mantissa * (10n ** BigInt(scale - p.scale));
    }
    return total === 10n ** BigInt(scale);
  }

  // A numeric literal as its declared decimal value: `{mantissa, scale}`
  // denotes `mantissa / 10^scale`, exact in BigInt. null for a
  // non-literal, and for the exponent spellings (`1e-7`, `1e21`) whose
  // declared decimal this does not read.
  function decimalLiteral(ir: any): { mantissa: bigint, scale: number } | null {
    if (!ir || ir.kind !== 'lit' || typeof ir.value !== 'number'
        || !Number.isFinite(ir.value)) return null;
    // `String(x)` is the shortest decimal that round-trips, i.e. what the
    // model wrote — but it switches to exponent notation outside
    // 1e-6 … 1e21, which this declines rather than mis-read.
    const text = String(ir.value);
    if (text.indexOf('e') >= 0 || text.indexOf('E') >= 0) return null;
    const dot = text.indexOf('.');
    const intDigits = dot < 0 ? text : text.slice(0, dot);
    const fracDigits = dot < 0 ? '' : text.slice(dot + 1);
    return { mantissa: BigInt(intDigits + fracDigits), scale: fracDigits.length };
  }

  // The complement pattern: exactly two weights, `e` and `1 - e` with the
  // SAME `e`, where `e` is provably in [0, 1]. Then the weights sum to one
  // whatever `e` turns out to be — the one sum-to-one proof that survives
  // a stochastic or parametric weight.
  function complementPair(weights: any[]): boolean {
    if (weights.length !== 2) return false;
    return isComplementOf(weights[0], weights[1])
      || isComplementOf(weights[1], weights[0]);
  }

  // Is `wholeMinus` the expression `1 - part`, for the SAME `part`, with
  // `part` proven to lie in [0, 1]?
  //
  // **Structural equality is not value identity, and treating it as such
  // is unsound.** Two inline `draw(Uniform(interval(0.0, 1.0)))` subtrees
  // are syntactically identical and are two INDEPENDENT coordinates (§04:
  // each draw introduces its own stochastic node), so
  // `w₁ + (1 - w₂) = 1` holds only on a probability-zero event — yet the
  // pair would type normalized and lower as a law with no normalizer. A
  // silently wrong number, and worse than refusing.
  //
  // So identity needs one of two things, and structural equality alone is
  // neither: the SAME node (identity by construction), or a subtree with
  // no opaque value source written inside it, where the spelling does
  // determine the value.
  //
  // The legitimate spelling survives because a binding is one coordinate:
  // in `psi ~ Beta(…)` with weights `psi` and `1 - psi`, both compared
  // subtrees are `(%ref self psi)` — no source is written inside either,
  // and the `draw` sits in `psi`'s own binding, which this deliberately
  // does not enter.
  //
  // SCOPE NOTE: the opaque-free arm is WIDER than flatppl-design#80's
  // literal wording ("both occurrences of `e` are the same node"). It is
  // sound — an opaque-free subtree is deterministic in its refs, so two
  // occurrences denote one value — but it accepts spellings #80 as drafted
  // does not name (e.g. two separate `invlogit(eta)` subtrees). If #80
  // lands as written, either narrow this to node identity or get the wider
  // reading into the text.
  function isComplementOf(part: any, wholeMinus: any): boolean {
    const node = resolveBindingRefs(wholeMinus);
    if (!node || node.kind !== 'call' || node.op !== 'sub') return false;
    const args = node.args || [];
    if (args.length !== 2) return false;
    if (node.kwargs && Object.keys(node.kwargs).length > 0) return false;
    const one = args[0];
    if (!one || one.kind !== 'lit' || one.value !== 1) return false;
    const other = args[1];
    const sameValue = part === other
      || (!containsOpaqueValueSource(part) && !containsOpaqueValueSource(other));
    if (!sameValue || !irStructuralEq(part, other)) return false;
    // [0, 1] is exactly `unitinterval` (§11 value sets); `subsetOf` proves
    // containment or answers false, so an unconstrained weight is unproven.
    return vsLib.subsetOf(valuesetOfExpr(part), vsLib.UNITINTERVAL);
  }

  // Does this subtree contain a call whose value is a property of the NODE
  // rather than of the expression? Reading the spelling of one of these
  // tells you nothing about which value you get, so two occurrences of one
  // spelling may denote two different values (§04: each `draw` is its own
  // stochastic coordinate, each `elementof` leaf its own parameter).
  //
  // Does NOT follow binding references, and that is the point: one binding
  // is one coordinate, so two `(%ref self psi)` nodes denote the same
  // value however `psi` was produced. Only sources written INSIDE the
  // compared subtree defeat identity.
  function containsOpaqueValueSource(ir: any): boolean {
    if (!ir || typeof ir !== 'object') return false;
    if (ir.kind === 'call' && OPAQUE_VALUE_SOURCES.has(ir.op)) return true;
    const irWalk = require('./ir-walk.ts');
    let found = false;
    irWalk.forEachIRChild(ir, (child: any) => {
      found = found || containsOpaqueValueSource(child);
    });
    return found;
  }

  // Mass of a measure binding (memoised, cycle-guarded — refs resolve here).
  function massOfBinding(name: string): any {
    if (massCache.has(name)) return massCache.get(name);
    if (massInProgress.has(name)) return T.MASS_UNKNOWN;     // cycle → conservative
    const b = loweredModule.bindings.get(name);
    /* c8 ignore start -- defensive: a mass rule only recurses into a ref
       from a measure position, and every op that would put a KERNEL there
       (§06's uniform kernel extension over truncate / weighted / iid) is
       an arg-type error in this engine today, so no model reaches this. */
    if (!b || !b.inferredType || b.inferredType.kind !== 'measure') {
      // Not a measure binding at all: no mass verdict to give.
      massCache.set(name, T.MASS_DEFERRED);
      return T.MASS_DEFERRED;
    }
    /* c8 ignore stop */
    massInProgress.add(name);
    const before = diagnostics.length;
    const m = massOfExpr(b.rhs);
    qualifyDiagnostics(name, before);
    massInProgress.delete(name);
    massCache.set(name, m);
    return m;
  }

  // Fill the `mass` slot on every measure node and run the normalize
  // diagnostic. Idempotent; run once after the type walk.
  function fillMasses() {
    const irWalk = require('./ir-walk.ts');
    // Pass 1 — measure / kernel bindings. A measure binding's class
    // fills its top `inferredType`; a kernel's reified body (whose
    // `meta.type` aliases the kernel's `result` measure) fills the
    // kernel's output-mass class.
    for (const [name, b] of loweredModule.bindings) {
      if (b.inferredType && b.inferredType.kind === 'measure') {
        // Copy-on-write for the same reason as `massOfExpr` above: a bare
        // alias (`r = j`) or a pass-through op can leave `b.inferredType`
        // pointing at the SAME object another binding's `inferredType`
        // points at. Replacing it here, rather than writing `.mass` through
        // it, keeps this binding's own published type from being overwritten
        // by — or overwriting — a binding that merely shares its pre-stamp
        // object.
        b.inferredType = { ...b.inferredType, mass: massOfBinding(name) };
      } else if (b.inferredType && b.inferredType.kind === 'kernel'
          && b.inferredType.result && b.inferredType.result.kind === 'measure'
          && b.rhs) {
        // A reified callable carries its output measure as `rhs.body`. A
        // kernel built by a measure-algebra op (`joint` over kernels) has no
        // such body — its own node carries the kernel type instead. Either
        // way, read the computed class off `massOfExpr`'s RETURN value and
        // publish it onto THIS binding's own `inferredType.result` here,
        // explicitly — `massOfExpr` copies-on-write rather than mutating a
        // shared object in place (the fix for the cross-binding aliasing bug
        // above), so this can no longer rely on catching that mutation by
        // watching an object `rhs.body.meta.type` used to alias.
        const before = diagnostics.length;
        const m = reifiedMass(b.rhs);
        qualifyDiagnostics(name, before);
        const freshKernelType = {
          ...b.inferredType, result: { ...b.inferredType.result, mass: m },
        };
        b.inferredType = freshKernelType;
        // `b.rhs.meta.type` is this binding's OWN kernel-wrapper node (the
        // `functionof`/`kernelof` call, or the `joint`-over-kernels node when
        // there is no body) — deliberately kept aliased to `b.inferredType`
        // so %meta emission (which reads the IR node's own annotation, not
        // the binding's `inferredType`) sees the same class. Re-establishing
        // that alias here, on the freshly-built object, is intentional and
        // scoped to this ONE binding's two references to its own type — not
        // the cross-BINDING sharing the fix above eliminates.
        if (b.rhs.meta) b.rhs.meta.type = freshKernelType;
      }
    }
    // Pass 2 — every remaining inner measure node (the distribution
    // inside a `draw`, a likelihood / bayesupdate arg, a kernel body's
    // sub-measures) for complete %meta emission, and so a normalize
    // nested in a value binding still raises its diagnostic. The node
    // memo in `massOfExpr` keeps this idempotent with pass 1.
    const visit = (ir: any) => {
      if (!ir || typeof ir !== 'object') return;
      if (ir.kind === 'call' && ir.meta && ir.meta.type
          && ir.meta.type.kind === 'measure' && !massNodeCache.has(ir)) {
        massOfExpr(ir);
      }
      irWalk.forEachIRChild(ir, visit);
    };
    visitBindings(visit);
  }

  // ===================================================================
  // The draw and rand total-mass gate (spec §04 and §07)
  // ===================================================================
  //
  // Reject unnormalized sources. An unresolved mass remains deferred; a known unknown
  // class does not grant permission. The parser rewrites tilde to draw.
  function checkSamplingMass() {
    const irWalk = require('./ir-walk.ts');
    const visit = (ir: any) => {
      if (!ir || typeof ir !== 'object') return;
      if (ir.kind === 'call' && (ir.op === 'draw' || ir.op === 'rand')) {
        const arg = (ir.args || [])[0];
        const offending = unprovableNormalization(arg);
        if (offending) {
          diagnostics.push({ severity: 'error',
            message: ir.op + " requires a probability measure, but this argument's total mass is " + offending
              + (ir.op === 'draw' ? ' (spec §04).' : ' (spec §07).') + ' Wrap it in normalize(...) to state that intent '
              + '— ' + ir.op + ' never normalizes its argument',
            loc: (arg && arg.loc) || ir.loc });
        }
      }
      irWalk.forEachIRChild(ir, visit);
    };
    visitBindings(visit);
  }

  // Measure reification admits the same normalized sources as draw. Deferred
  // proofs stay deferred; reification cannot hide an invalid draw's mass.
  function checkLawofMass() {
    const irWalk = require('./ir-walk.ts');
    const visit = (ir: any) => {
      if (!ir || typeof ir !== 'object') return;
      if (ir.kind === 'call' && ir.op === 'lawof') {
        const arg = (ir.args || [])[0];
        const offending = unprovableNormalization(arg);
        if (offending) {
          diagnostics.push({ severity: 'error',
            message: 'lawof requires a %normalized measure (spec §04), but this argument\'s total mass is '
              + offending + '. Wrap it in normalize(...) to state that intent '
              + '— lawof never normalizes its argument',
            loc: (arg && arg.loc) || ir.loc });
        }
      }
      irWalk.forEachIRChild(ir, visit);
    };
    visitBindings(visit);
  }

  // The mass class of a measure-typed expression whose normalization could
  // not be established, spelled as the §11 `%mass` symbol to quote in the
  // diagnostic — null when the expression is not a measure, or is one whose
  // mass the caller must accept.
  //
  // Reads the class through `massOfExpr` / `massOfBinding` rather than off
  // `meta.type.mass` / `inferredType.mass`: those slots live on type objects
  // that unification SHARES between nodes and between bindings, so their
  // `mass` is whichever neighbour was classified last.
  function unprovableNormalization(ir: any): string | null {
    if (!ir || typeof ir !== 'object') return null;
    if (!isMeasureTyped(ir)) return null;
    const mass = ir.kind === 'ref' && ir.ns === 'self' && loweredModule.bindings.has(ir.name)
      ? massOfBinding(ir.name) : massOfExpr(ir);
    // Proven normalized, or not yet inferred — let it through.
    if (mass === T.MASS_NORMALIZED || mass === T.MASS_DEFERRED
      || mass === undefined) return null;
    // Every class string is its FlatPIR symbol without the sigil (§11).
    return '%' + mass;
  }

  // Is this expression measure-typed? A binding ref answers from the
  // binding's own type; any other node from its `meta.type`. Only the
  // `kind` discriminator is read, which unification does not vary across
  // the nodes that share a type object.
  function isMeasureTyped(ir: any): boolean {
    const imported = importedBinding(ir);
    if (imported) return imported.inferredType?.kind === 'measure';
    if (ir.kind === 'ref' && ir.ns === 'self' && loweredModule.bindings.has(ir.name)) {
      const b = loweredModule.bindings.get(ir.name);
      return !!(b && b.inferredType && b.inferredType.kind === 'measure');
    }
    return !!(ir.meta && ir.meta.type && ir.meta.type.kind === 'measure');
  }

  return { diagnostics, inferBinding, inferExpr, setValueType, fillValuesets, fillMasses, checkDomainContracts,
    checkModuleSubstitutionTypes,
    checkPushfwdDomainContracts, checkCrossModuleReification, checkSamplingMass,
    checkLawofMass };
}

// Mass of an independent product of components (spec §11; Rust
// `product_mass`). Null taints; all-normalized stays normalized; a
// finite factor demotes to finite; a locally-finite factor to locally
// finite; anything unknown is unknown.
function productMass(masses: any[]): any {
  if (masses.some((m) => m === T.MASS_NULL)) return T.MASS_NULL;
  // A factor with no class yet leaves the product with no class yet —
  // distinct from `unknown`, which the draw gate rejects.
  if (masses.some((m) => m === T.MASS_DEFERRED)) return T.MASS_DEFERRED;
  if (masses.every((m) => m === T.MASS_NORMALIZED)) return T.MASS_NORMALIZED;
  if (masses.every((m) => m === T.MASS_NORMALIZED || m === T.MASS_FINITE)) return T.MASS_FINITE;
  if (masses.every((m) =>
    m === T.MASS_NORMALIZED || m === T.MASS_FINITE || m === T.MASS_LOCALLY_FINITE)) {
    return T.MASS_LOCALLY_FINITE;
  }
  return T.MASS_UNKNOWN;
}

// Mass of a measure SUM (superpose / select). Unlike the product, a sum
// of unit masses is k (finite, not normalized): any unknown → unknown;
// any locally-finite → locally finite; all null → null; otherwise finite.
function additiveMass(masses: any[]): any {
  if (masses.length === 0) return T.MASS_NULL;
  if (masses.some((m) => m === T.MASS_UNKNOWN || m === undefined)) return T.MASS_UNKNOWN;
  // As in `productMass`: a summand with no class yet is a gap, not a
  // verdict of `unknown`.
  if (masses.some((m) => m === T.MASS_DEFERRED)) return T.MASS_DEFERRED;
  if (masses.some((m) => m === T.MASS_LOCALLY_FINITE)) return T.MASS_LOCALLY_FINITE;
  if (masses.every((m) => m === T.MASS_NULL)) return T.MASS_NULL;
  return T.MASS_FINITE;
}

// Built-ins whose value is a property of the NODE rather than of the
// expression. `draw` and `rand` are fresh coordinates; each `elementof`
// leaf is its own parameter (spec §04 "the leaf nodes become the inputs of
// the reified callable"); `external` / `load_data` are compile-time
// unknown. Mirrors flatppl-rust `is_opaque_value_source`.
//
// Deliberately wider than freshness alone: two `load_data` calls on one
// path do agree, but this set exists so a caller can decline to reason
// about the value at all.
const OPAQUE_VALUE_SOURCES = new Set([
  'draw', 'rand', 'elementof', 'external', 'load_data', 'rnginit', 'rngstate',
]);

// Structural equality of two IR expressions — conservative: `true` means
// the two spellings are identical, `false` means "not proven equal", never
// "proven different". Covers the value-expression forms a `weighted` weight
// can take (literals, set constants, refs, calls over args/kwargs); any
// node carrying another IR-bearing field (a reification body, select
// branches, record fields, …) answers false rather than guess at how to
// pair those positions up.
function irStructuralEq(a: any, b: any): boolean {
  if (a === b) return true;
  if (a?.kernelInput?.name !== b?.kernelInput?.name) return false;
  if (!a || !b || typeof a !== 'object' || typeof b !== 'object') return false;
  if (a.kind !== b.kind) return false;
  switch (a.kind) {
    case 'lit': return a.value === b.value && a.numType === b.numType;
    case 'const': return a.name === b.name;
    case 'ref': return a.ns === b.ns && a.name === b.name;
    case 'call': {
      if (a.op !== b.op) return false;
      // A ref-headed user call carries `target` as a fresh {ns, name}
      // object per call site, so it compares by its fields, never by
      // identity.
      const aT = a.target, bT = b.target;
      if (!!aT !== !!bT) return false;
      if (aT && (aT.ns !== bT.ns || aT.name !== bT.name)) return false;
      for (const node of [a, b]) {
        for (const field of ['callee', 'fields', 'body', 'branches',
          'selector', 'logweights', 'assigns', 'bijection']) {
          if (node[field] !== undefined) return false;
        }
      }
      const aArgs = a.args || [], bArgs = b.args || [];
      if (aArgs.length !== bArgs.length) return false;
      for (let i = 0; i < aArgs.length; i++) {
        if (!irStructuralEq(aArgs[i], bArgs[i])) return false;
      }
      const aKeys = Object.keys(a.kwargs || {}).sort();
      const bKeys = Object.keys(b.kwargs || {}).sort();
      if (aKeys.length !== bKeys.length) return false;
      for (let i = 0; i < aKeys.length; i++) {
        if (aKeys[i] !== bKeys[i]) return false;
        if (!irStructuralEq(a.kwargs[aKeys[i]], b.kwargs[bKeys[i]])) return false;
      }
      return true;
    }
    default: return false;
  }
}

// Internal "set" marker — not a user-facing type. elementof handles it.
function setMarker(name: any) { return { kind: 'set', name }; }

// =====================================================================
// Module-level reuse surface (#260 d): the per-distribution scalar
// support table + the pushfwd domain-restriction guards, EXPORTED so
// `derivations.ts`'s record-field diagonal-pushforward recognition
// reuses the identical catalogue `checkPushfwdDomainContracts` uses for
// an explicit `pushfwd(...)` node, rather than re-deriving distribution
// supports or domain rules for the implicit (record-field) case. Zero
// closure dependency beyond `vsLib` (module-level, top of file), so
// these live outside `inferTypes` and are called from inside it too
// (one call site each — `_computeValueset`'s default branch,
// `_checkOnePushfwdDomain`) with no behaviour change.
// =====================================================================

// Lebesgue/Counting take their support as a `support` kwarg or a lone
// positional arg (spec §06). Shared by the valueset + mass rules.
function supportArgOf(ir: any): any {
  if (ir.kwargs && ir.kwargs.support) return ir.kwargs.support;
  return (ir.args || [])[0] || null;
}

// Per-distribution support (spec §08). `opts.paramDim`/`opts.resolveDim`/
// `opts.resolveSetRef` are optional loweredModule-bound resolvers (array
// length / non-literal dimension lookups / a named set binding's RHS) that
// only `typeinfer`'s own call site can supply;
// a caller without a `LoweredModule` in scope (derivations.ts querying a
// record field's SCALAR stochastic ancestor) omits them — the Uniform /
// MvNormal / Dirichlet / Multinomial branches then degrade to whatever
// `vsLib.setExprValueset`'s literal-only fallback resolves (Uniform with
// literal bounds still resolves fine) or `vsLib.UNKNOWN` (vector dists —
// never a scalar bijection's ancestor in practice, so inert there).
function distributionSupport(
  ir: any, opts?: {
    paramDim?: (ir: any, kw: string, posIdx: number) => any,
    resolveDim?: (ir: any) => any,
    resolveSetRef?: (name: string) => any,
  },
): any {
  const op = ir.op;
  if (require('./regression.ts').NAMES.has(op)) {
    const n = ir.meta?.type?.domain?.shape?.[0] ?? '%dynamic';
    let elem = op === 'BernoulliLogitGLM' ? vsLib.BOOLEANS
      : op === 'GammaLogGLM' ? vsLib.NONNEGREALS
      : op === 'BetaLogitGLM' ? vsLib.UNITINTERVAL
      : op === 'CategoricalLogitGLM' || op === 'OrderedLogitGLM' ? vsLib.POSINTEGERS
      : require('./regression.ts').DISCRETE.has(op) ? vsLib.NONNEGINTEGERS : vsLib.REALS;
    if (op === 'BinomialLogitGLM') {
      const trials = opts?.resolveDim?.(ir.kwargs?.n ?? ir.args?.[1]);
      if (typeof trials === 'number') elem = vsLib.interval(0, trials);
    } else if (op === 'CategoricalLogitGLM' || op === 'OrderedLogitGLM') {
      const count = opts?.paramDim?.(ir, op === 'CategoricalLogitGLM' ? 'alpha' : 'cutpoints',
        op === 'CategoricalLogitGLM' ? 1 : 2);
      if (typeof count === 'number') elem = vsLib.interval(1, count + (op === 'OrderedLogitGLM' ? 1 : 0));
    }
    return vsLib.cartpow(elem, n);
  }
  switch (op) {
    case 'Uniform': return vsLib.setExprValueset(
      supportArgOf(ir), opts && opts.resolveDim, opts && opts.resolveSetRef);
    case 'Normal': case 'GeneralizedNormal': case 'Cauchy': case 'StudentT':
    case 'Logistic': case 'VonMises': case 'Laplace': return vsLib.REALS;
    case 'LogNormal': case 'InverseGamma':
    case 'Pareto': return vsLib.POSREALS;
    // Gamma/ChiSquared density is nonzero at x=0 (Gamma(1,β)=Exponential;
    // shape≤1 is finite/diverges there), so 0 is in the §08 support —
    // nonnegreals, like Exponential/Weibull. This is the DENSITY support
    // only; the HMC unconstraining transform still treats them as the
    // positive half-line (transforms.ts SUPPORT_BY_DIST), the x=0 boundary
    // being measure-zero — mirroring how Exponential is already handled.
    case 'ContinuedPoisson':
    case 'Exponential': case 'Weibull': case 'Rayleigh':
    case 'Gamma': case 'ChiSquared': return vsLib.NONNEGREALS;
    case 'Beta': return vsLib.UNITINTERVAL;
    case 'Bernoulli': return vsLib.BOOLEANS;
    case 'Categorical': return vsLib.POSINTEGERS;
    case 'Categorical0': case 'Binomial': case 'Geometric':
    case 'NegativeBinomial': case 'NegativeBinomial2': case 'Poisson':
      return vsLib.NONNEGINTEGERS;
    case 'MvNormal':
      return (opts && opts.paramDim) ? vsLib.cartpow(vsLib.REALS, opts.paramDim(ir, 'mu', 0)) : vsLib.UNKNOWN;
    case 'Dirichlet':
      return (opts && opts.paramDim) ? vsLib.stdsimplex(opts.paramDim(ir, 'alpha', 0)) : vsLib.UNKNOWN;
    case 'Multinomial':
      return (opts && opts.paramDim) ? vsLib.cartpow(vsLib.NONNEGINTEGERS, opts.paramDim(ir, 'p', 1)) : vsLib.UNKNOWN;
    default: return vsLib.UNKNOWN;
  }
}

// `pow` is guarded PARITY-AWARELY (#310): `pow(_, k)` is a bijection on all of
// ℝ only for an ODD positive integer `k` (cube root etc.), so those keep the
// (a)-shipped no-restriction behaviour (`pushfwd(fn(pow(_, 3)), Normal(0, 1))`
// still scores). For an EVEN or NON-INTEGER `k` the map is not injective on ℝ,
// so the single-branch inverse `y^(1/k)` is a silently-wrong density (misses a
// factor of 2) unless the base support is provably non-negative — spec §06/§07
// pairs `pow` with `sqrt` under nonnegreals. `_collectPathOps` adds `pow` to the
// guarded set ONLY for a non-odd-positive-integer exponent (see there); the
// guard below then requires nonnegreals, else refuses (refuse-don't-mislower).
// Check each operation on the image of its input, including transforms
// of record fields. A bound can prove inclusion. Only an exact range
// can prove that a map is undefined on part of the support.
function mapDomainError(forward:any, base:any, resolve:(name:string) => any, opts:any = {}) {
  const { resolveFixed, resolveDim:_resolveDim, resolveSetRef:_resolveSetRef = resolve, paramDim:_paramDim } = opts;
  const irWalk = require('./ir-walk.ts');
  function _resolveForwardReif(fExpr: any): any {
    const seen = new Set<string>();
    while (fExpr) {
      if (fExpr.op === 'bijection') fExpr = fExpr.args[0];
      else if (fExpr.kind === 'ref' && fExpr.ns === 'self' && !seen.has(fExpr.name)) {
        seen.add(fExpr.name);
        fExpr = resolve(fExpr.name);
      } else break;
    }
    return fExpr?.op === 'functionof' ? fExpr : null;
  }

  // Does `ir`'s sub-IR (including `ir` itself) contain a ref to the free
  // variable named `freeName`? (ns-agnostic, matching invertExpr's
  // default free-ref match in bijection-registry.ts.)
  function _irContainsName(ir: any, freeName: string, irWalk: any): boolean {
    if (!ir || typeof ir !== 'object') return false;
    if (ir.kind === 'ref' && ir.name === freeName) return true;
    // A lambda parameter of the same name shadows the free variable.
    if (ir.op === 'functionof' && Array.isArray(ir.params) && ir.params.includes(freeName)) return false;
    let found = false;
    irWalk.forEachIRChild(ir, (c: any) => { if (!found) found = _irContainsName(c, freeName, irWalk); });
    return found;
  }

  // Walks output→leaf following the single arg that (transitively)
  // contains the free ref, retaining the frozen operand of each step.
  // An unrecognized step leaves the image unknown to the next guard.
  type CellStep = { op: string, side: number, operand?: any };
  function _collectPathOps(body: any, freeName: string, into: CellStep[], irWalk: any,
      frozen: Map<string,any> = new Map(), active = new Set<any>()): void {
    const actual = (arg: any) => arg?.kind === 'ref' ? frozen.get(arg.name) ?? arg : arg;
    let cur = body;
    while (!(cur && cur.kind === 'ref' && cur.name === freeName)) {
      if (!cur || cur.kind !== 'call' || !Array.isArray(cur.args)) {
        into.push({op:'unknown', side:0});
        return;
      }
      let onPathIdx = -1;
      for (let i = 0; i < cur.args.length; i++) {
        if (_irContainsName(cur.args[i], freeName, irWalk)) {
          if (onPathIdx !== -1) {
            into.push({op:'unknown', side:0});
            return;
          }
          onPathIdx = i;
        }
      }
      if (onPathIdx === -1) {
        into.push({op:'unknown', side:0});
        return;
      }
      const cellFn = _broadcastCellFn(cur, onPathIdx);
      const target = cellFn ?? _resolveForwardReif(cur.callee ?? (cur.target && { kind:'ref', ...cur.target }));
      if (target) {
        const offset = cellFn ? 1 : 0;
        const param = target.params?.[onPathIdx - offset];
        if (!param || active.has(target)) { into.push({ op: 'unknown', side: 0 }); return; }
        const inputs = new Map<string,any>();
        target.params.forEach((name:string,i:number) => inputs.set(name, actual(cur.args[i+offset])));
        active.add(target);
        _collectPathOps(target.body, param, into, irWalk, inputs, active);
        active.delete(target);
      } else if (cur.op === 'pow') {
        // pow(base, k): only guard (nonnegreals) when the free var is in the
        // BASE (onPathIdx 0) and the exponent is not an odd positive integer.
        // pow(const, x) (free var in the exponent) is a different bijection and
        // is not the literal-exponent pow guarded here.
        const exponent = actual(cur.args[1]);
        const integralPower = opts.forwardOnly && exponent?.kind === 'lit' && Number.isInteger(exponent.value) && exponent.value > 0;
        into.push({ op: onPathIdx === 0 && !integralPower && _powExponentNeedsNonNegGuard(exponent) ? 'pow' : 'power',
          side: onPathIdx, operand: actual(cur.args[1-onPathIdx]) });
      } else {
        into.push({ op: cur.op ?? 'unknown', side: onPathIdx, operand: actual(cur.args[1-onPathIdx]) });
      }
      cur = cur.args[onPathIdx];
    }
  }

  function _broadcastCellFn(node: any, onPathIdx: number): any {
    const g = node.op === 'broadcast' && onPathIdx >= 1 ? node.args[0] : null;
    return g && g.op === 'functionof' && Array.isArray(g.params) && g.body ? g : null;
  }

  // The BARE-BUILTIN forward spelling of spec §06's own `pushfwd(exp, mu)`
  // example. The AST lift desugars it to `fn(op(_))` (lift.ts
  // `inlinePushfwdLift`), but PIR lowering leaves it as a plain ref to the
  // builtin, so `_resolveForwardReif` finds no reification and the domain
  // guard would skip the whole pushfwd. Returns the guarded op name for
  // `pushfwd(log, M)` / an alias of it, else null.
  //
  // Membership in PUSHFWD_DOMAIN_GUARDS is the whole test: that table IS the
  // set of domain-restricted §06 case-1 bijections. `pow` is excluded because
  // a bare `pow` is binary — it carries no literal exponent at f-position, so
  // it is not a unary forward and `_powExponentNeedsNonNegGuard` has nothing
  // to read. A user binding of the same name is left to the reif path above.
  function _bareBuiltinGuardOp(fExpr: any): string | null {
    if (!fExpr || fExpr.kind !== 'ref' || typeof fExpr.name !== 'string') return null;
    if (resolve(fExpr.name)) return null;
    const op = fExpr.name;
    if (op === 'pow' || !PUSHFWD_DOMAIN_GUARDS[op]) return null;
    return op;
  }

  // A guard must hold on every cell of every summand. A bound can
  // prove inclusion, but only an exact range can prove a violation.
  type CellSupport = { cells: any[], exact: boolean };
  const unknownSupport: CellSupport = { cells: [vsLib.UNKNOWN], exact: false };

  function _limits(set: any): number[] | null {
    if (set === vsLib.REALS) return [-Infinity, Infinity];
    if (set === vsLib.POSREALS || set === vsLib.NONNEGREALS) return [0, Infinity];
    if (set === vsLib.UNITINTERVAL) return [0, 1];
    if (set?.vs === 'interval') return [set.lo, set.hi];
    return null;
  }

  function _fixedCells(expr: any): number[] | null {
    let v = require('./ir-shared.ts').resolveConstant(expr, new Map(), new Set());
    if (v == null && resolveFixed && expr) {
      try { v = resolveFixed(expr); } catch { return null; }
    }
    const cells = typeof v === 'number' ? [v] : v?.data ?? v;
    return cells?.length && Array.from(cells).every(Number.isFinite) ? Array.from(cells) : null;
  }

  // Keep the ranges in variate order. Integer endpoints carry mass
  // even when a continuous interval with the same bounds would not.
  function _cells(set:any): any[] {
    if (set?.vs === 'cartprod') return set.elems.flatMap(_cells);
    if (set?.vs === 'cartpow') {
      const part = _cells(set.elem);
      return part.length === 1 ? part : Number.isSafeInteger(set.n)
        ? Array(set.n).fill(part).flat() : [vsLib.UNKNOWN];
    }
    if ([vsLib.INTEGERS,vsLib.NONNEGINTEGERS,vsLib.POSINTEGERS].includes(set)) {
      const lo = set === vsLib.INTEGERS ? -Infinity : set === vsLib.POSINTEGERS ? 1 : 0;
      return [{ ...vsLib.interval(lo,Infinity), discrete:true }];
    }
    return [_cellOf(set)];
  }

  // Product factors occupy consecutive cells. A sum in a factor offers
  // alternative ranges for the same cells, not additional coordinates.
  function _product(parts:CellSupport[][]): CellSupport[] {
    const cells = [];
    let exact = true;
    for (const choices of parts) {
      const size = choices[0]?.cells.length;
      if (!size || choices.some(p => p.cells.length !== size)) return [unknownSupport];
      exact &&= choices.every(p => p.exact);
      for (let i=0; i<size; i++) {
        const sets = choices.map(p => p.cells[i]);
        if (sets.length === 1) { cells.push(sets[0]); continue; }
        const ranges = sets.map(_limits);
        if (ranges.some(r => !r)) return [unknownSupport];
        const interval = vsLib.interval(Math.min(...ranges.map(r => r![0])),Math.max(...ranges.map(r => r![1])));
        // The hull is an enclosure. Gaps need not be charged.
        cells.push({ ...interval, discrete:sets.some(v => v.discrete || v.lo === v.hi) });
        exact = false;
      }
    }
    return [{cells,exact}];
  }

  function _appliedBody(fn:any, call:any): any {
    if (!fn?.body || !fn.params?.length) return null;
    const values = new Map<string,any>();
    fn.params.forEach((p:string,i:number) => {
      const arg = call.args?.[i] ?? call.kwargs?.[fn.paramKwargs?.[i] ?? p];
      if (arg) values.set(p,arg);
    });
    if (values.size !== fn.params.length) return null;
    return irWalk.mapIRScoped(fn.body, (n:any, shadowed:Set<string>) =>
      n?.kind === 'ref' && !shadowed.has(n.name) && values.has(n.name) ? values.get(n.name) : n);
  }

  function _set(arg:any) {
    // Broadcast cells can hold the runtime interval value directly.
    if (arg?.kind === 'lit' && arg.value?.kind === 'interval') {
      return vsLib.interval(arg.value.a, arg.value.b);
    }
    return vsLib.setExprValueset(arg, _resolveDim, _resolveSetRef, 0, (a:any) => _fixedCells(a)?.[0]);
  }

  // Keep the original integer index through every monotone image. A
  // cut selects indices, even when the locations are no longer affine.
  function _cutLattice(v:any, lo:number, hi:number, loOpen = false) {
    const at = v.at ?? ((i:number) => i);
    const first = v.first ?? v.lo, last = v.last ?? v.hi;
    // An infinite index gives a limit of the image, never a point of the law.
    if (hi === v.lo && !Number.isFinite(first) || lo === v.hi && !Number.isFinite(last)) {
      return { ...v, lo:Infinity, hi:-Infinity };
    }
    const start = Math.max(first,-Number.MAX_SAFE_INTEGER);
    const end = Math.min(last,Number.MAX_SAFE_INTEGER);
    function edge(lower:boolean): number | undefined {
      // §03 posreals excludes its lower endpoint. Search in the original
      // index, since a transformed lattice need not have unit spacing.
      const below = (x:number) => loOpen ? x <= lo : x < lo;
      if (lower && (!below(v.lo) || (lo === v.lo && !Number.isFinite(first)))) return first;
      if (!lower && hi >= v.hi) return last;
      const before = (i:number) => lower ? below(at(i)) : at(i) <= hi;
      if (start > end || (first < start && !before(start)) || (last > end && before(end))) return;
      let l = start, r = end;
      while (l <= r) {
        const mid = Math.floor((l+r)/2);
        if (before(mid)) l = mid+1;
        else r = mid-1;
      }
      return lower ? l : r;
    }
    const a = edge(true), b = edge(false);
    if (a == null || b == null) return;
    if (a > b || lo > hi) return { ...v, lo:Infinity, hi:-Infinity };
    return { ...v, first:a, last:b, lo:a === first ? v.lo : at(a), hi:b === last ? v.hi : at(b) };
  }

  function _baseCellSupports(mIR: any, seen: Set<string>, field?:string): CellSupport[] {
    while (mIR?.kind === 'ref' && mIR.ns === 'self' && !seen.has(mIR.name)) {
      seen.add(mIR.name);
      mIR = resolve(mIR.name);
    }
    if (mIR?.kind !== 'call') return [unknownSupport];
    const args = mIR.args || [];
    if (!mIR.op && (mIR.target || mIR.callee)) {
      const ref = mIR.callee ?? {kind:'ref', ...mIR.target};
      const fn = _resolveForwardReif(ref);
      if (!fn || seen.has(fn)) return [unknownSupport];
      seen.add(fn);
      return _baseCellSupports(_appliedBody(fn,mIR),seen,field);
    }
    switch (mIR.op) {
      case 'broadcast': {
        // §04 A kernel broadcast is a product of ordinary applications.
        // Bind each parameter at its own stride so a charged endpoint in
        // any cell reaches the same §06 guard as an ordinary call.
        const head = args[0];
        const fn = _resolveForwardReif(head);
        if (fn && seen.has(fn)) return [unknownSupport];
        if (fn) seen.add(fn);
        const op = head?.name ?? head?.value;
        if (!fn && !builtins.DISTRIBUTIONS.has(op)) return [unknownSupport];
        const axes = require('./kernel-broadcast-axes.ts');
        const keys = Object.keys(mIR.kwargs || {});
        const inputs = [...args.slice(1), ...Object.values(mIR.kwargs || {})];
        const params = inputs.map((arg,i) => {
          let value;
          try { value = resolveFixed?.(arg); } catch { /* The parameter may be live. */ }
          const cell = value == null || value === resolveFixed?.UNSUPPORTED
            ? null : axes.cellAccessor(value,false,1);
          return { name:String(i), collectionAxes:cell?.axes ?? [], cell };
        });
        // Shape errors belong to broadcast inference, before domain checking.
        let grid;
        try { grid = axes.resolveBroadcastAxes(params); } catch { return [unknownSupport]; }
        const n = grid.axes.reduce((a:number,b:number) => a*b,1);
        if (!n) return [];
        return _product(Array.from({length:n}, (_,i) => {
          const coord = axes.cellToCoord(i,grid.axes);
          // An unresolved cell still carries the kernel's parameter-independent
          // support. Never substitute a whole column for one parameter.
          const values = params.map(({name,cell}) => cell
            ? {kind:'lit',value:cell.accessor(0,axes.coordToOffset(coord,grid.strides[name]))}
            : {kind:'ref',ns:'%local',name});
          const kwargs = Object.fromEntries(keys.map((k,j) => [k,values[args.length-1+j]]));
          const call = {kind:'call',op,args:values.slice(0,args.length-1),kwargs};
          return _baseCellSupports(fn ? _appliedBody(fn,call) : call,new Set(seen),field);
        }));
      }
      case 'select': case 'superpose':
        return (mIR.branches ?? args).flatMap((m:any) => _baseCellSupports(m, new Set(seen),field));
      case 'iid': case 'normalize': case 'lawof': case 'draw':
        return _baseCellSupports(args[0], seen,field);
      case 'weighted': case 'logweighted': case 'bayesupdate': case 'tilt': {
        const weight = _fixedCells(args[0]);
        if (mIR.op === 'weighted' && weight?.[0] === 0 ||
            mIR.op === 'logweighted' && args[0]?.value === -Infinity) return [];
        const base = _baseCellSupports(args[1], seen,field);
        if (weight && (mIR.op === 'weighted' || mIR.op === 'logweighted')) return base;
        return base.map(input => ({ ...input, exact:false }));
      }
      case 'Binomial': case 'Bernoulli': case 'Categorical': case 'Categorical0': {
        const prob = _fixedCells(mIR.kwargs?.p ?? args[mIR.op === 'Binomial' ? 1 : 0]);
        if (mIR.op.startsWith('Categorical')) {
          const start = mIR.op === 'Categorical' ? 1 : 0;
          if (prob) return prob.flatMap((p,i) => p > 0
            ? [{cells:[vsLib.interval(i+start,i+start)],exact:true}] : []);
          const n = _paramDim?.(mIR,'p',0);
          const hi = Number.isSafeInteger(n) ? n-1+start : Infinity;
          return [{cells:[{...vsLib.interval(start,hi),discrete:true}],exact:false}];
        }
        const n = mIR.op === 'Bernoulli' ? 1 : _fixedCells(mIR.kwargs?.n ?? args[0])?.[0];
        const lo = prob?.[0] === 1 && n != null ? n : 0;
        const hi = prob?.[0] === 0 ? 0 : n ?? Infinity;
        return [{cells:[{...vsLib.interval(lo,hi),discrete:true}],exact:n != null && !!prob}];
      }
      case 'joint': case 'record':
        if (field == null && args.length) return _product(args.map((a:any) => _baseCellSupports(a,new Set(seen))));
        return _baseCellSupports(mIR.fields?.find((f:any) => f.name === field)?.value,seen);
      case 'Dirac': {
        const point = _fixedCells(mIR.kwargs?.value ?? args[0]);
        return point ? [{cells:point.map(v => vsLib.interval(v,v)),exact:true}] : [unknownSupport];
      }
      case 'truncate': {
        const cuts = _cells(_set(args[1]));
        return _baseCellSupports(args[0], seen,field).map(input => {
          // A single support describes every coordinate of a homogeneous
          // product. A positional cartprod supplies a cut per coordinate.
          if (cuts.length > 1 && input.cells.length > 1 && cuts.length !== input.cells.length) return unknownSupport;
          let exact = input.exact;
          const cells = Array.from({length:Math.max(cuts.length,input.cells.length)}, (_,i) => {
            const v = input.cells[input.cells.length === 1 ? 0 : i];
            const cut = cuts[cuts.length === 1 ? 0 : i];
            const bound = _limits(cut);
            if (!bound) { exact = false; return v; }
            const range = _limits(v);
            if (!range) { exact = false; return cut; }
            const lo = Math.max(bound[0],range[0]), hi = Math.min(bound[1],range[1]);
            const loOpen = cut === vsLib.POSREALS && lo === bound[0];
            if (loOpen && lo === hi) return vsLib.interval(Infinity,-Infinity);
            if (!v.discrete) return vsLib.interval(lo,hi);
            const lattice = input.exact && _cutLattice(v,lo,hi,loOpen);
            if (lattice) return lattice;
            exact = false;
            return { ...vsLib.interval(lo,hi), discrete:true };
          });
          return { cells, exact };
        }).filter(s => !s.cells.some((v:any) => v.lo > v.hi));
      }
      case 'locscale':
        // A matrix mixes cells. Its entries are not per-cell scales.
        if (_fixedCells(args[2])?.length !== 1) return [unknownSupport];
        return _baseCellSupports(args[0], seen).map(base =>
          _imageStep(_imageStep(base,{op:'mul',side:0,operand:args[2]}),{op:'add',side:0,operand:args[1]}));
      case 'pushfwd': {
        const bij = mIR.bijection;
        if (bij?.registryName === 'diagonal_affine') {
          const {scale, shift, shiftVector} = bij.paramIRs;
          return _baseCellSupports(args[1], seen).map(base =>
            _imageStep(_imageStep(base,{op:'mul',side:0,operand:scale}),{op:'add',side:0,operand:shiftVector ?? shift}));
        }
        // The lifted placeholder does not describe the image.
        if (bij?.registryName === 'affine' || bij?.stubForward) return [unknownSupport];
        const path: CellStep[] = [];
        const reif = _resolveForwardReif(args[0]);
        if (reif?.params?.length === 1 && reif.body) {
          const body = field == null ? reif.body : reif.body.fields?.find((f:any) => f.name === field)?.value;
          _collectPathOps(body, reif.params[0], path, irWalk);
        } else if (args[0]?.kind === 'ref' && !resolve(args[0].name)) {
          path.push({ op: args[0].name, side: 0 });
        } else return [unknownSupport];
        path.reverse();
        const source = path[0]?.op === 'get_field' ? path.shift()?.operand?.value : undefined;
        return _baseCellSupports(args[1],seen,source).map(base => path.reduce(_imageStep,base));
      }
      default: {
        const set = ['Uniform','Lebesgue','Counting'].includes(mIR.op)
          ? _set(supportArgOf(mIR))
          : distributionSupport(mIR, { paramDim: _paramDim, resolveDim: _resolveDim, resolveSetRef: _resolveSetRef });
        if (set !== vsLib.UNKNOWN) return [{ cells:_cells(set), exact:true }];
        // A derived draw has the image of its stochastic parent.
        const variable = args.filter((arg:any) => !_fixedCells(arg));
        if (variable.length === 1) {
          const side = args.indexOf(variable[0]);
          const step = {op:mIR.op,side,operand:args[1-side]};
          return _baseCellSupports(variable[0],seen).map(base => _imageStep(base,step));
        }
        return [unknownSupport];
      }
    }
  }

  // Each of these maps is monotone on its guarded interval. Use both
  // endpoints, including one-sided limits at the poles of a reciprocal.
  function _imageStep(input: CellSupport, step: CellStep): CellSupport {
    const { op, side, operand } = step;
    const fixedImage = FIXED_IMAGE_OPS[op];
    const unknown = fixedImage ? {cells:[fixedImage],exact:false} : unknownSupport;
    const coeff = operand ? _fixedCells(operand) : [1];
    if (!coeff || (input.cells.length > 1 && coeff.length > 1 && input.cells.length !== coeff.length)) return unknown;
    const cells = [];
    for (let i=0; i<Math.max(input.cells.length,coeff.length); i++) {
      const cell = input.cells[input.cells.length === 1 ? 0 : i];
      const limits = _limits(cell);
      if (!limits) return unknown;
      const [lo,hi] = limits;
      const c = coeff[coeff.length === 1 ? 0 : i];
      const reciprocal = (op === 'divide' && side) || ((op === 'pow' || op === 'power') && !side && c < 0);
      if (reciprocal && lo < 0 && hi > 0) return unknown;
      const image = (x:number):number => {
        switch (op) {
          case 'neg': return -x;
          case 'add': return x + c;
          case 'sub': return side ? c - x : x - c;
          case 'mul': return c*x;
          case 'divide': return side ? c/x : x/c;
          case 'power': case 'pow': return side ? c**x : x**c;
          case 'exp': case 'expm1': case 'log': case 'log1p': case 'log2': case 'log10':
          case 'acos': case 'asin': case 'acosh': case 'atanh':
          case 'sqrt': case 'atan': case 'sinh': case 'asinh': case 'tanh': return Math[op](x);
          case 'logit': return Math.log(x) - Math.log1p(-x);
          case 'invlogit': return 1/(1+Math.exp(-x));
          case 'probit': return -Math.SQRT2 * require('@stdlib/math-base-special-erfcinv')(2*x);
          case 'invprobit': return 0.5 * require('@stdlib/math-base-special-erfc')(-x/Math.SQRT2);
          default: return NaN;
        }
      };
      const a = image(lo === 0 ? 0 : lo), b = image(hi === 0 && lo < 0 ? -0 : hi);
      if (Number.isNaN(a) || Number.isNaN(b)) return unknown;
      const folds = op === 'power' && !side && c > 0 && c % 2 === 0 && lo < 0 && hi > 0;
      if (folds && cell.discrete) return unknown;
      const range = vsLib.interval(folds ? 0 : Math.min(a,b),Math.max(a,b));
      if (cell.discrete) {
        const at = cell.at ?? ((i:number) => i);
        const first = cell.first ?? lo, last = cell.last ?? hi;
        // Negate the index on a decreasing step to keep the lookup increasing.
        cells.push(a <= b
          ? {...range, discrete:true, first, last, at:(i:number) => image(at(i))}
          : {...range, discrete:true, first:-last, last:-first, at:(i:number) => image(at(-i))});
      } else cells.push(range);
    }
    return { cells, exact: input.exact };
  }

  function _cellOf(set: any): any {
    while (set && set.vs === 'cartpow') set = set.elem;
    if (set?.vs === 'zerosum') return set.n === 1 ? vsLib.interval(0,0) : vsLib.REALS;
    return set?.vs === 'stdsimplex' ? (set.n === 1 ? vsLib.interval(1,1) : vsLib.UNITINTERVAL) : set;
  }

  let deferred;
  function check(ops:CellStep[], loc:any) {
    if (!ops.some(step => PUSHFWD_DOMAIN_GUARDS[step.op] || step.op === 'divide' || step.op === 'power')) return;
    ops.reverse();
    const field = ops[0]?.op === 'get_field' ? ops.shift()?.operand?.value : undefined;
    const mIR = typeof base === 'function' ? base() : base;
    for (let support of _baseCellSupports(mIR, new Set(),field)) for (const step of ops) {
      const { op } = step;
      const coeff = step.operand && _fixedCells(step.operand);
      const power = op === 'pow' || op === 'power';
      const pole = op === 'divide' && step.side === 1 ||
        power && !step.side && (!coeff || coeff.some((v:number) => v < 0));
      const zeroDenominator = op === 'divide' && !step.side && coeff?.includes(0);
      const input = support;
      // A pole inside a continuous interval is null. A singleton or
      // lattice point at the pole must be tested before taking the image.
      const badPole = !pole ? -1 : input.cells.findIndex((v,i) => {
        if (power && coeff?.[coeff.length === 1 ? 0 : i] >= 0) return false;
        const limits = _limits(v);
        if (!limits) return true;
        const [lo,hi] = limits;
        if (lo > 0 || hi < 0) return false;
        if (lo === hi) return true;
        if (!v.discrete) return false;
        const atZero = input.exact && _cutLattice(v,0,0);
        return !atZero || atZero.lo <= atZero.hi;
      });
      if (zeroDenominator || badPole >= 0) {
        const cell = input.cells[badPole];
        const uncertain = zeroDenominator || !input.exact || !_limits(cell) ||
          power && !coeff || cell.discrete && !_cutLattice(cell,0,0);
        const reason = zeroDenominator ? 'zero scale or divisor is not a bijection'
          : uncertain ? 'unsupported domain check, cannot exclude a charged point at zero'
          : 'unsupported non-finite image of a point mass at zero';
        const failure = { loc, op, label:'nonzero', direct:step === ops[0], unsupported:true,
          message:"pushfwd: forward function uses '" + op + "': " + reason };
        if (!uncertain) return failure;
        deferred ??= failure;
      }
      const guard = PUSHFWD_DOMAIN_GUARDS[op];
      support = _imageStep(input,step);
      if (!guard) continue;
      const failed = input.cells.findIndex(v => {
        if (!_limits(v)) return true;
        // A singleton charges its endpoint, unlike a continuous interval.
        if (v?.vs === 'interval' && (v.discrete || v.lo === v.hi)) {
          if (v.lo === guard.lower && Number.isFinite(v.first ?? v.lo)) return true;
          if (v.hi === guard.upper && Number.isFinite(v.last ?? v.hi)) return true;
        }
        return !guard.isWithin(v);
      });
      if (failed === -1) continue;
      const set = input.cells[failed];
      // Only an exact support proves that some of it lies outside the domain.
      const failure = { loc, op, label:guard.label, direct:step === ops[0], unsupported:false };
      if (!input.exact || !_limits(set)) {
        deferred ??= { ...failure, unsupported:true, message: "pushfwd: unsupported domain check for '" + op
          + "': cannot prove its input stays " + guard.label };
        break;
      }
      // The interval test ignores endpoints of zero mass. A failure only
      // at a charged endpoint is different from leaving the real domain:
      // §07 defines infinite endpoint values for some transformations.
      if (guard.isWithin(set)) {
        const endpoint = Number.isFinite(set.first ?? set.lo) && set.lo === guard.lower
          ? set.lo : set.hi;
        const message = "pushfwd: forward function uses '" + op + "'";
        if (guard.infiniteEndpoint) return { ...failure, unsupported:true,
          message: message + ': unsupported infinite image of a point mass at ' + endpoint };
        return { ...failure, message: message + ', which requires its input to be '
          + guard.label + '. The input has a point mass at ' + endpoint + '.' };
      }
      if (!failure.direct) {
        return { ...failure, message: "pushfwd: forward function uses '" + op + "', which requires its input to be "
          + guard.label + ". The preceding map reaches " + vsLib.toSexpr(set) + "." };
      }
      return { ...failure, message: "pushfwd: forward function uses '" + op + "', which requires the base measure's "
        + "support to be " + guard.label + ", but the base's support is provably " + vsLib.toSexpr(set)
        + " — refuse rather than silently produce a sub-probability measure." };
    }
  }
  const reif = _resolveForwardReif(forward);
  if (!reif) {
    const bare = _bareBuiltinGuardOp(forward);
    return bare ? check([{ op: bare, side:0 }],forward.loc) ?? deferred : undefined;
  }
  if (reif.params?.length !== 1 || !reif.body) return;
  const outputs = reif.body.op === 'record' && reif.body.fields ? reif.body.fields.map((f:any) => f.value) : [reif.body];
  for (const body of outputs) {
    const ops: CellStep[] = [];
    _collectPathOps(body,reif.params[0],ops,irWalk);
    if (opts.onImage && outputs.length === 1) {
      // Use the same monotone maps for the forward error as for the
      // support. Each rounded result becomes the next operation's input.
      const steps = ops.slice().reverse();
      opts.onImage((point:ArrayLike<number>, previous?:any[]) => {
        let cells = previous ?? Array.from(point,v => vsLib.interval(v,v));
        for (const step of steps) {
          const image = _imageStep({cells,exact:true},step);
          if (!image.exact || image.cells.length !== point.length) return;
          cells = image.cells.map(({lo,hi}) =>
            vsLib.interval(lo-Math.abs(lo)*Number.EPSILON,hi+Math.abs(hi)*Number.EPSILON));
        }
        return cells;
      });
    }
    const failure = check(ops,body.loc);
    if (failure) return failure;
  }
  return deferred;
}

// §07 elementary functions whose result lies in one set whatever the input.
const FIXED_IMAGE_OPS: Record<string, any> = {
  exp: vsLib.POSREALS,
  sqrt: vsLib.NONNEGREALS, abs: vsLib.NONNEGREALS, abs2: vsLib.NONNEGREALS,
  softplus: vsLib.NONNEGREALS,
  invlogit: vsLib.UNITINTERVAL, invprobit: vsLib.UNITINTERVAL,
};

function signedUnit(v:any) {
  return v === vsLib.UNITINTERVAL || v?.vs === 'interval' && v.lo >= -1 && v.hi <= 1;
}

const PUSHFWD_DOMAIN_GUARDS: Record<string, {
  isWithin: (vs: any) => boolean, label: string, lower?: number, upper?: number, infiniteEndpoint?: boolean,
}> = {
  asin:   { isWithin: signedUnit, label: 'within [-1, 1]' },
  acos:   { isWithin: signedUnit, label: 'within [-1, 1]' },
  atanh:  { isWithin: signedUnit, lower:-1, upper:1, label: 'within (-1, 1)' },
  acosh:  { isWithin: v => v?.vs === 'interval' && v.lo >= 1, label: 'at least 1' },
  log:    { isWithin: isWithinPositiveDomain, lower:0, label: 'positive (posreals; spec §07 log domain)' },
  log2:   { isWithin: isWithinPositiveDomain, lower:0, label: 'positive (posreals; spec §07 log2 domain)' },
  log10:  { isWithin: isWithinPositiveDomain, lower:0, label: 'positive (posreals; spec §07 log10 domain)' },
  sqrt:   { isWithin: isWithinPositiveDomain, label: 'non-negative (nonnegreals; spec §07 sqrt domain)' },
  pow:    { isWithin: isWithinPositiveDomain, label: 'non-negative (nonnegreals; even/non-integer pow exponent, spec §06/§07 pow domain)' },
  log1p:  { isWithin: isWithinGtNegOneDomain, lower:-1, infiniteEndpoint:true, label: 'within (-1, inf) (spec §07 log1p domain)' },
  logit:  { isWithin: isWithinUnitDomain, lower:0, upper:1, infiniteEndpoint:true, label: 'within (0, 1) (spec §07 logit domain)' },
  probit: { isWithin: isWithinUnitDomain, lower:0, upper:1, infiniteEndpoint:true, label: 'within (0, 1) (spec §07 probit domain)' },
};

// `pow(base, k)` with the free variable in `base`: an ODD INTEGER literal
// exponent (`3`, `-1`; positive OR negative — x³, 1/x, 1/x³ …) is a bijection
// on ℝ (0 is measure-zero for a continuous base), so no domain guard is needed.
// The exemption is by literal type: a real literal (`3.0`) is guarded like
// every other exponent (even, non-integer, or non-literal), which is only a
// bijection on the non-negative half-line, so it must be domain-guarded to
// nonnegreals (§06). The
// exponent 0 (a constant map) is declined by invertExpr itself (#310), so it
// never scores regardless of this guard.
function _powExponentNeedsNonNegGuard(expNode: any): boolean {
  if (expNode && expNode.kind === 'lit' && typeof expNode.value === 'number'
      && expNode.numType === 'integer' && (expNode.value % 2 !== 0)) {
    return false;   // odd integer (any sign) → bijective on ℝ
  }
  return true;
}

// Mirrors invert.rs `is_positive_domain`: TRUE for the continuous sets
// whose boundary at 0 carries no probability mass (posreals, nonnegreals,
// unitinterval, or a known interval with lo >= 0) — i.e. "provably
// nonnegative, continuous". Used for both log/log10 (spec: posreals) and
// sqrt (spec: nonnegreals): the boundary point is measure-zero either way.
function isWithinPositiveDomain(vs: any): boolean {
  if (vs === vsLib.POSREALS || vs === vsLib.NONNEGREALS || vs === vsLib.UNITINTERVAL) return true;
  if (vs && vs.vs === 'interval') return vs.lo >= 0;
  return false;
}
// Mirrors invert.rs `is_gt_neg_one_domain`: `support ⊆ (−1, ∞)`.
function isWithinGtNegOneDomain(vs: any): boolean {
  if (vs === vsLib.POSREALS || vs === vsLib.NONNEGREALS || vs === vsLib.UNITINTERVAL) return true;
  if (vs && vs.vs === 'interval') return vs.lo >= -1;
  return false;
}
// Mirrors invert.rs `is_unit_domain`: `support ⊆ (0, 1)`.
function isWithinUnitDomain(vs: any): boolean {
  if (vs === vsLib.UNITINTERVAL) return true;
  if (vs && vs.vs === 'interval') return vs.lo >= 0 && vs.hi <= 1;
  return false;
}

module.exports = {
  inferTypes, inferExprInScope, _callResultReuse: callResultReuse,
  distributionSupport, supportArgOf, PUSHFWD_DOMAIN_GUARDS, mapDomainError, irStructuralEq,
  isWithinPositiveDomain, isWithinGtNegOneDomain, isWithinUnitDomain,
};
