'use strict';

// ir-shared.js — leaf IR utilities shared across the orchestrator
// decomposition (constant folding, IR→value resolution, self-ref
// collection, set parsing). The dependency ROOT of the split: depends
// only on lower/analyzer (+ a lazy sampler require for the general
// deterministic evaluator); NOTHING here requires lift/derivations/
// signatures/profile-plan/orchestrator, so it breaks all module
// cycles. orchestrator.js (and later derivations/profile-plan)
// re-bind these names from here; the public API is unchanged.

import type { IRNode } from './engine-types';

const { lowerExpr } = require('./lower.ts');
const { isMeasureExpr } = require('./analyzer.ts');
const { walkIR, forEachIRChild, forEachLetChild, identifierBoundParams } = require('./ir-walk.ts');

/**
 * Sharing-aware variant of `walkIRScoped` for IDEMPOTENT visitors.
 *
 * The lowered IR is a DAG: one binding's IR object is reached from many
 * parents, so `walkIRScoped` — a tree walk — re-walks a shared subtree once
 * per parent. On a graph-shaped model (an amplitude body reusing one isobar
 * across coherent terms) that costs a ~50x factor: 787 distinct objects
 * reached 40 102 times.
 *
 * Skipping a `(node, scope)` pair already visited is observationally
 * identical ONLY for a visitor whose effect is idempotent — one that unions
 * into a set, as `collectSelfRefs` does. A visitor that COUNTS occurrences, or
 * that accumulates per-occurrence state, would see fewer calls and a different
 * answer. That is why this stays private to the idempotent collector here
 * rather than becoming `walkIRScoped`'s default.
 *
 * The scope key is the active shadow SET OBJECT, not its contents. Descending
 * a reified body allocates a fresh `inner` set (matching `walkIRScoped`), so
 * two paths carrying equal-but-distinct shadow sets each get their own visited
 * set — fewer skips than a content-keyed scope would allow, never more.
 */
function walkIRScopedDeduped(
  node: any, visit: (n: any, shadowed: Set<string>) => void,
  includeLocals = false,
): void {
  const seenByScope = new Map<Set<string>, Set<any>>();
  function go(n: any, active: Set<string>) {
    if (!n || typeof n !== 'object') return;
    let seen = seenByScope.get(active);
    if (!seen) { seen = new Set(); seenByScope.set(active, seen); }
    if (seen.has(n)) return;
    seen.add(n);
    if (forEachLetChild(n, active, (child: any, scope: Set<string>) => go(child, scope))) {
      visit(n, active);
      return;
    }
    const bound = identifierBoundParams(n);
    const locals = includeLocals && (n.op === 'functionof' || n.op === 'kernelof') && n.params;
    if ((bound || locals) && n.body) {
      const inner = new Set(active);
      if (bound) for (const p of bound) inner.add(p);
      if (locals) for (const p of locals) inner.add('%local:' + p);
      forEachIRChild(n, (child: any) => go(child, child === n.body ? inner : active));
    } else {
      forEachIRChild(n, (child: any) => go(child, active));
    }
    visit(n, active);
  }
  go(node, new Set<string>());
}

/**
 * Resolve a measure-typed AST argument (the measure operand of
 * weighted / normalize / superpose, etc.) to a binding name we can
 * alias the new derivation to. Returns null when the argument isn't a
 * shape we currently support.
 *
 * Accepts:
 *   - Identifier(<name>) where <name>'s binding is a measure (per
 *     spec §sec:measure-algebra; uses isMeasureExpr to be robust to
 *     lawof bindings, alias chains, distribution constructors,
 *     weighted/normalize/superpose results, etc.)
 *   - CallExpr `lawof(<ident>)` — the spec's identity law gives
 *     `lawof(draw(m)) = m`, and our empirical-measure cache treats
 *     a variate and its underlying measure as the same atoms +
 *     weights, so we alias to the inner ident's cached measure
 *     directly. This is the spec-correct way to lift a value into a
 *     measure on the fly.
 *
 * Inline measure constructions (e.g. `weighted(0.5, Normal(0, 1))`,
 * or chains like `weighted(0.5, normalize(m))`) need anonymous
 * intermediate derivations and are deferred — the user can split
 * them into named bindings for now.
 */
function resolveMeasureBaseName(astNode: any, bindings: any) {
  if (!astNode) return null;
  if (astNode.type === 'Identifier' && bindings.has(astNode.name)) {
    return isMeasureExpr(astNode, bindings) ? astNode.name : null;
  }
  if (astNode.type === 'CallExpr'
      && astNode.callee && astNode.callee.type === 'Identifier'
      && astNode.callee.name === 'lawof'
      && Array.isArray(astNode.args) && astNode.args.length === 1) {
    const inner = astNode.args[0];
    if (inner && inner.type === 'Identifier' && bindings.has(inner.name)) {
      return inner.name;
    }
  }
  return null;
}

/**
 * Resolve an IR node to a constant numeric value, or null if it
 * doesn't reduce. Handles literal numerics, the named built-in
 * constants the evaluator knows, and refs to bindings whose RHS
 * itself reduces to a constant. Used by `weighted` / `logweighted`
 * derivations to pre-compute the log-shift at classification time
 * rather than at sample-render time. Cycle-guarded.
 */
function resolveConstant(
  ir: any, bindings: any, seen: Set<any>, fixedValues?: any,
): any {
  if (!ir) return null;
  if (ir.kind === 'lit') {
    if (typeof ir.value === 'number' && Number.isFinite(ir.value)) return ir.value;
    return null;
  }
  // A shared intermediate is a `let` name (let-view.ts): fold the expression
  // with each name read as its value.
  if (ir.kind === 'call' && ir.op === 'let') {
    return resolveConstant(require('./let-view.ts').letView(ir).expand(), bindings, seen, fixedValues);
  }
  if (ir.kind === 'const') {
    if (ir.name === 'pi')  return Math.PI;
    if (ir.name === 'e')   return Math.E;
    if (ir.name === 'inf') return Infinity;
    return null;
  }
  if (ir.kind === 'ref' && ir.ns === 'self') {
    // The orchestrator's pre-eval pass populates `fixedValues` for
    // every fixed-phase binding it can evaluate — including ones
    // whose RHS uses ops resolveConstant's own constant-fold table
    // doesn't recognise (e.g. `n = lengthof(arr)`). When a
    // fixedValue exists for this ref's name, use it directly: it
    // is by construction the value the surrounding derivation
    // would compute anyway, just already cached. This lets
    // classifyIid (and the other resolveConstant callers) accept
    // `iid(M, n)` written with `n` a binding ref to a fixed-phase
    // expression of arbitrary shape, not only refs whose RHS folds
    // through neg/add/sub/mul/div.
    if (fixedValues && typeof fixedValues.get === 'function'
        && fixedValues.has && fixedValues.has(ir.name)) {
      const v = fixedValues.get(ir.name);
      if (typeof v === 'number' && Number.isFinite(v)) return v;
      // Fall through if the cached value isn't a finite number —
      // the legacy fold path may still work for special cases.
    }
    // The cycle guard covers the current path only: `n + n` reads `n` twice
    // along sibling branches, which is no cycle.
    if (seen.has(ir.name)) return null;
    const b = bindings.get(ir.name);
    if (!b || !b.node || !b.node.value) return null;
    let bIR;
    try { bIR = lowerExpr(b.node.value); } catch (_) { return null; }
    return resolveConstant(bIR, bindings, new Set(seen).add(ir.name), fixedValues);
  }
  // Constant-fold small arithmetic. Crucially, the parser lowers a
  // negative literal `-3.5` to `(call neg (lit 3.5))`, so without this
  // we'd fail to recognise plain negative numbers as constants. The
  // operator set matches EVALUABLE_OPS so the language's evaluator
  // semantics agree at this level.
  if (ir.kind === 'call' && ir.op && Array.isArray(ir.args)) {
    const args = ir.args.map((a: any) => resolveConstant(a, bindings, seen, fixedValues));
    if (!args.some((v: any) => v == null)) {
      switch (ir.op) {
        case 'neg': if (args.length === 1) return -args[0]; break;
        case 'pos': if (args.length === 1) return args[0]; break;
        case 'add': if (args.length === 2) return args[0] + args[1]; break;
        case 'sub': if (args.length === 2) return args[0] - args[1]; break;
        case 'mul': if (args.length === 2) return args[0] * args[1]; break;
        case 'div': if (args.length === 2) return Math.floor(args[0] / args[1]); break;  // spec §07: ⌊a/b⌋
        default: break;
      }
    }
    return evaluateFixedCall(ir, fixedValues);
  }
  return null;
}

// An inline expression over fixed values (`lengthof(t)`, `lengthof(t.a)`,
// `sum(v)`) takes the value the runtime op gives it, so a size written inline
// resolves exactly as the same expression bound to a name does. This also
// carries the §22 dynamic-D MvNormal size `lengthof(<mu-ref>)`.
function evaluateFixedCall(ir: any, fixedValues?: any): number | null {
  if (!fixedValues || typeof fixedValues.has !== 'function') return null;
  const env: any = {};
  for (const r of collectSelfRefs(ir)) {
    if (!fixedValues.has(r)) return null;
    env[r] = fixedValues.get(r);
  }
  let v: any;
  try { v = require('./sampler.ts').evaluateExpr(ir, env); } catch (_) { return null; }
  if (v && typeof v === 'object' && Array.isArray(v.shape) && v.shape.length === 0
      && v.data && v.data.length === 1) v = v.data[0];
  return typeof v === 'number' && Number.isFinite(v) ? v : null;
}

/** §06 likelihood scores can reach either classification or the value
 * evaluator. A supported score has already expanded its kernel there. */
function broadcastLikelihoodLimitation(): Error {
  return require('./limitations.ts').unsupportedRoute('broadcast of a likelihood score over parameter points', 'density');
}

function isCallOp(ir: IRNode | null | undefined, op: string, expectedArgCount: number | null) {
  if (!ir || ir.kind !== 'call' || ir.op !== op || !Array.isArray(ir.args)) return false;
  if (expectedArgCount !== null && ir.args.length !== expectedArgCount) return false;
  return true;
}

function isSelfRef(ir: IRNode | null | undefined) {
  return !!ir && ir.kind === 'ref' && ir.ns === 'self';
}

// §13 A fixed query input keeps its type and shape. The caller supplies
// its contents on every call. Alias resolution has already run here.
function promotedInputs(module: any): string[] {
  const inputs = module.bindings.get('inputs')?.rhs;
  if (!inputs || !module.bindings.has('outputs')) return [];
  const args = inputs.op === 'tuple' ? inputs.args : [inputs];
  return args.filter((arg: any) => isSelfRef(arg) && module.bindings.get(arg.name)?.phase === 'fixed')
    .map((arg: any) => arg.name);
}

// THE catalogue of callable-producing binding types (the spec §04
// callable layer: function / kernel producers — never values or
// measures). One owner at the dependency root; consumers:
// `derivations.isCallableLikeBindingType` (re-export),
// `materialiser-shared.isFunctionLikeBinding` (binding-level wrapper),
// mc-recipe's generative-closure inliner. analyzer.absorbedPhaseOf
// carries a documented inline mirror of this list (analyzer is BELOW
// ir-shared in the require graph — ir-shared imports analyzer — so it
// cannot consume this export at load time). When a new callable
// producer lands, update here + the analyzer mirror.
function isCallableLikeBindingType(t: string | undefined): boolean {
  return t === 'fn' || t === 'functionof' || t === 'kernelof'
      || t === 'bijection' || t === 'fchain';
}

/**
 * Resolve a binding name through a chain of BARE ALIASES to its canonical
 * target (spec §04 "Aliasing is just assignment": `g = f` makes `g` a new
 * name for the SAME object). A bare alias is a binding whose AST value is a
 * single `Identifier`, so `g = f; h = g` resolves `h → g → f`, stopping at
 * the first non-alias binding (or a self-alias `g = g`). On a cycle
 * (`g = h; h = g`) it returns the ORIGINAL name so the caller refuses
 * cleanly instead of looping.
 *
 * THE one alias-chain follow shared by the callable consumers — inlineOnce's
 * call-head resolution (a call THROUGH an alias inlines the real callable)
 * and signatureOf (introspecting an aliased callable) — so an alias of a
 * callable IS callable everywhere, with no per-consumer chase. (Value /
 * measure refs are already canonicalised in the IR by alias-resolution; this
 * is the AST-level sibling for the callable layer, which classifies before
 * that IR pass runs.)
 */
function resolveCallableAlias(name: string, bindings: any): string {
  if (!bindings) return name;
  const seen = new Set<string>();
  let cur = name;
  while (!seen.has(cur)) {
    seen.add(cur);
    const b = bindings.get(cur);
    const v = b && b.node && b.node.value;
    const target = v?.type === 'Identifier' ? v.name
      : v?.type === 'FieldAccess' && v.object?.type === 'Identifier'
        && v.object.name === 'self' ? v.field : null;
    if (typeof target === 'string' && target !== cur) {
      cur = target;
      continue;
    }
    return cur;
  }
  return name;   // cycle — caller resolves `name` (still an alias) and refuses
}

/**
 * Convert a lowered IR expression to a concrete JS value (number,
 * array of values, plain object). Used by the viewer's bayesupdate /
 * logdensityof / likelihood materialisers to translate a recorded
 * `obsIR` (the AST shape of `observed_data` or `record(obs = ...)`,
 * etc.) into the JS value the density walker (density.ts) clamps against.
 *
 * Resolution order on `ref self <name>`:
 *   1. fixedValues, if supplied — pre-eval may have materialised a
 *      dynamically-computed value (rand result, tuple_get, etc.) we
 *      cannot reach through static IR recursion.
 *   2. Recursive walk into the referenced binding's lowered IR.
 *
 * Static fast paths (no sampler dependency, exact-shaped JS output):
 *   - { kind: 'lit', value: <number> }    → number
 *   - { kind: 'call', op: 'vector', args }→ array of resolved elements
 *   - { kind: 'call', op: 'record',
 *       fields: [{name, value}, ...] }    → plain object keyed by field
 *   - { kind: 'call', op: 'neg', args }   → negative
 *   - { kind: 'ref', ns: 'self', name }   → resolve as above
 *
 * Anything else (general deterministic expressions: `broadcast`,
 * arithmetic, `get`, nested compositions — e.g. kernel-broadcast
 * distribution parameters like `Gamma.(tau .+ 1.0, tau)`) is delegated
 * to the engine's real deterministic evaluator `sampler.evaluateExpr`,
 * with this resolver's own ref machinery (fixedValues → recursive
 * binding walk → cycle guard) supplied as the evaluator's env. This is
 * the same evaluator the orchestrator's fixed-phase pre-eval and the
 * worker use, so every value-position resolver in the engine agrees on
 * deterministic semantics. The fallback is strictly additive — inputs
 * that hit a static fast path are byte-for-byte unchanged; only inputs
 * that previously threw `unsupported op/kind` now resolve.
 *
 * Still throws on genuine errors (not an IR node, dependency cycles,
 * an expression the deterministic evaluator itself rejects). The
 * thrown message names the failure so the viewer can surface it
 * directly as a plot-time error rather than a silent failure.
 * Density observations opt into `preserveShape`: keep evaluated Values so
 * matrix/view/outerRank metadata survives point-mass support comparison.
 */
// The evaluator's `__resolveFnBody` hook over a binding table: the body and
// parameters of a fn / functionof / kernelof binding, or null.
function fnBodyResolver(bindings: any) {
  return function (name: any) {
    const b = bindings && bindings.get(name);
    if (!b || (b.type !== 'fn' && b.type !== 'functionof' && b.type !== 'kernelof')) return null;
    const fIR = b.ir;
    if (!fIR || fIR.kind !== 'call' || fIR.op !== 'functionof'
        || !Array.isArray(fIR.params) || !fIR.body) return null;
    return {
      body: fIR.body,
      resultType: b.inferredType?.result,
      params: fIR.params,
      paramKwargs: fIR.paramKwargs,
      orderedInputs: fIR.orderedInputs,
      paramName: fIR.params[0],
    };
  };
}

function resolveIRToValue(ir: any, bindings: any, fixedValues: any, preserveShape = false) {
  return walk(ir, new Set());
  function walk(ir: any, seen: Set<any>): any {
    if (!ir || typeof ir !== 'object') {
      throw new Error('resolveIRToValue: not an IR node');
    }
    if (ir.kind === 'lit' && typeof ir.value === 'number') return ir.value;
    if (ir.kind === 'ref' && ir.ns === 'self') {
      if (fixedValues && fixedValues.has(ir.name)) {
        // resolveIRToValue's documented output contract is plain JS
        // (not shape-tagged Values), so the engine-concepts §2.1
        // migration of producers to Values is invisible here.
        return preserveShape ? fixedValues.get(ir.name) : valueToPlain(fixedValues.get(ir.name));
      }
      // A failed binding reports its own cause, not the walk's re-evaluation.
      const failure = fixedValues?.failure?.(ir.name);
      if (failure) throw new Error(failure);
      if (seen.has(ir.name)) {
        throw new Error(`resolveIRToValue: cycle through '${ir.name}'`);
      }
      const b = bindings && bindings.get(ir.name);
      if (!b || !b.ir) {
        throw new Error(`resolveIRToValue: no IR for '${ir.name}'`);
      }
      const next = new Set(seen); next.add(ir.name);
      return walk(b.ir, next);
    }
    if (ir.kind === 'call') {
      if (ir.op === 'vector' && Array.isArray(ir.args)) {
        const out = new Array(ir.args.length);
        for (let i = 0; i < ir.args.length; i++) out[i] = walk(ir.args[i], seen);
        return out;
      }
      if (ir.op === 'record' && Array.isArray(ir.fields)) {
        const out: Record<string, any> = {};
        for (const f of ir.fields) out[f.name] = walk(f.value, seen);
        return out;
      }
      if (ir.op === 'neg' && typeof ir.args?.[0]?.value === 'number') return -ir.args[0].value;
      // Fall through to the general deterministic evaluator.
    }
    // General case: delegate to the engine's real deterministic
    // evaluator. `sampler.evaluateExpr(ir, env)` understands the full
    // value language (broadcast, arithmetic, get, functionof bodies,
    // …); we only need to answer its top-level `ref self`/`%local`
    // lookups, which we route back through `walk` so fixedValues, the
    // recursive binding walk, and cycle detection above are reused
    // verbatim. A Proxy gives evaluateExpr's `name in env` / `env[name]`
    // access without eagerly snapshotting the (possibly large)
    // fixedValues map.
    // Callables copy the env into a plain object per call, which keeps only
    // own properties. So the env lists every value a reachable function body
    // reads, as a lazy getter that resolves on first use.
    const env: any = { __resolveFnBody: fnBodyResolver(bindings) };
    const { walkIR } = require('./ir-walk.ts');
    const visited = new Set<string>();
    const memo = new Map<string, any>();
    const reach = (node: any) => walkIR(node, (n: any) => {
      const name = n.kind === 'ref' && n.ns === 'self' ? n.name
        : n.kind === 'call' && n.target?.ns === 'self' ? n.target.name : null;
      if (!name || visited.has(name)) return;
      visited.add(name);
      const b = bindings && bindings.get(name);
      const fn = fnBodyResolver(bindings)(name);
      if (fn) { reach(fn.body); return; }
      if (!(fixedValues && fixedValues.has(name)) && !(b && b.ir)) return;
      Object.defineProperty(env, name, {
        enumerable: true,
        // A `let` in the expression rebinds a name it shares with a binding.
        configurable: true,
        get() {
          if (!memo.has(name)) memo.set(name, walk({ kind: 'ref', ns: 'self', name }, seen));
          return memo.get(name);
        },
      });
    });
    reach(ir);
    const samplerLib = require('./sampler.ts');
    const value = samplerLib.evaluateExpr(ir, env);
    return preserveShape ? value : valueToPlain(value);
  }
}

/**
 * Normalize a `sampler.evaluateExpr` result back to `resolveIRToValue`'s
 * documented JS contract (number | nested array | plain object). The
 * evaluator returns plain numbers/arrays for most expressions but a
 * shape-tagged Value for some vector/matrix ops; callers of
 * resolveIRToValue (obsIR clamping, MvNormal mu/cov, kernel-broadcast
 * params) expect plain JS / will re-`asValue` it, so collapse Values to
 * row-major nested arrays here. Booleans pass through as-is (the array
 * caller coerces true/false → 1/0, matching the rest of the engine).
 */
function valueToPlain(v: any): any {
  if (v == null || typeof v === 'number' || typeof v === 'boolean') return v;
  if (Array.isArray(v)) return v.map(valueToPlain);
  // Shape-tagged Value → nested JS array (row-major), scalar → number.
  if (typeof v === 'object' && Array.isArray(v.shape)
      && v.data instanceof Float64Array) {
    // Densify structured Values (diag-stored, etc.) first. A diag-stored
    // matrix carries `data` of length D (the diagonal) but logical shape
    // [D, D]; the row-major walk below assumes dense storage of length
    // numel(shape), so reading a structured `data` directly produces
    // garbage (undefined / wrong entries). `eye(n)`, `diagmat(v)`, and
    // any other structured producer reach here via resolveIRToValue
    // (e.g. MvNormal cov, kernel-broadcast params). densify is a no-op
    // for already-dense Values.
    if (v.struct !== undefined) {
      const valueLib = require('./value.ts');
      v = valueLib.densify(v);
    }
    const data = v.data;
    const build = (axis: number, offset: number, stride: number): any => {
      if (axis === v.shape.length) return data[offset];
      const n = v.shape[axis];
      const inner = stride / n;
      const out = new Array(n);
      for (let i = 0; i < n; i++) out[i] = build(axis + 1, offset + i * inner, inner);
      return out;
    };
    const total = v.shape.reduce((a: number, b: number) => a * b, 1);
    return v.shape.length === 0 ? data[0] : build(0, 0, total);
  }
  return v;
}

/**
 * Collect the names of every (ref self <name>) inside an IR subtree.
 * Used by the worker / main thread to gather upstream sample arrays
 * before drawing or evaluating. Doesn't follow into reified scopes —
 * those introduce their own scope and their bodies aren't part of the
 * outer binding's data dependencies for sampling.
 */
/**
 * Collect every `self`-namespaced ref name reachable from `ir`,
 * recursing through every FlatPIR sub-position (args / kwargs /
 * fields / body / branches / selector / logweights / assigns —
 * single source of truth in `ir-walk.ts`).
 *
 * Critical for the worker-bound density / sampling pipeline: each
 * collected name becomes a per-atom refArray (or a fixedEnv push if
 * fixed-phase). Missing a sub-position here surfaces as "unbound
 * self reference '<name>'" at eval time — historically the failure
 * mode when `select` (superpose / mixture / ifelse lift) was added
 * to IR without updating every walker.
 */
function collectSelfRefs(ir: IRNode | null | undefined, includeCallTargets = false, includeLocals = false) {
  const seen = new Set<string>();
  // Scope-aware (spec §11 / engine-concepts §8): a `self` ref inside a
  // reified callable's body whose name is an IDENTIFIER-bound boundary
  // param of that callable designates the callable's INPUT — fed at
  // application, decoupled from the like-named module node (spec §04) —
  // NOT an outer-scope dependency. Collecting it would re-materialise
  // the module binding (the audit-§3 boundary-conflation class).
  // Placeholder params are `%local` and invisible to this collector
  // anyway; nesting-aware shadowing comes from walkIRScoped.
  //
  // The visitor only UNIONS names into `seen`, so re-visiting a shared
  // subtree can add nothing new — hence the sharing-aware walk, which skips a
  // `(node, scope)` pair it has already visited. See walkIRScopedDeduped.
  walkIRScopedDeduped(ir, (n: any, shadowed: Set<string>) => {
    if (!n) return;
    if (n.kind === 'ref' && (n.ns === 'self' || includeLocals && n.ns === '%local')) {
      if (!shadowed.has(n.ns === '%local' ? '%local:' + n.name : n.name)) seen.add(n.name);
      return;
    }
    if (includeCallTargets && n.kind === 'call' && n.target?.ns === 'self' && !shadowed.has(n.target.name)) {
      seen.add(n.target.name);
    }
    // The `mcmarginal` density node (density.walkMcMarginal) carries a
    // self-contained recipe in custom fields (inverseIR / ladjIR /
    // marginalDistIR) that `forEachIRChild` does NOT descend — the worker
    // supplies the retained/marginal/out refs internally. It declares the
    // refs it still needs from the env (frozen or per-atom θ) in
    // `externalRefs`; surface those so prepareDensityRefs resolves them.
    if (n.kind === 'call' && n.op === 'mcmarginal' && Array.isArray(n.externalRefs)) {
      for (const nm of n.externalRefs) seen.add(nm);
    }
  }, includeLocals);
  return seen;
}

function lowerSafe(ast: any): IRNode | null {
  try { return lowerExpr(ast); } catch (_) { return null; }
}

// Lifted call arguments can follow their readers in the binding map. Use the
// lowered expression's free references to evaluate dependencies first.
function orderedDerivedBindings(ctx: any, onLoweringFailure?: (name: string, err: unknown) => void,
  outputs?: Iterable<string>) {
  const ordered: Array<{ name: string; ir: IRNode }> = [];
  const visited = new Set<string>();
  const visit = (name: string) => {
    if (visited.has(name)) return;
    visited.add(name);
    const binding = ctx.bindings.get(name);
    if (!binding || binding.type === 'draw' || ctx.fixedValues?.has(name)) return;
    let ir = binding.ir;
    if (!ir) {
      const node = binding.node || binding;
      const rhs = binding.effectiveValue || node.value || node.effectiveValue;
      if (!rhs) return;
      try { ir = lowerExpr(rhs); } catch (err) { onLoweringFailure?.(name, err); return; }
    }
    for (const dep of collectSelfRefs(ir, true)) visit(dep);
    ordered.push({ name, ir });
  };
  if (ctx.bindings) for (const name of outputs ?? ctx.bindings.keys()) visit(name);
  return ordered;
}

const NAMED_SETS: Record<string, any> = {
  reals:           { kind: 'reals' },
  posreals:        { kind: 'posreals' },
  nonnegreals:     { kind: 'nonnegreals' },
  unitinterval:    { kind: 'interval', lo: 0, hi: 1 },
  integers:        { kind: 'integers' },
  posintegers:     { kind: 'posintegers' },
  nonnegintegers:  { kind: 'nonnegintegers' },
  booleans:        { kind: 'booleans' },
};

function parseSetIR(setIR: any, bindings: any, fixedValues?: any) {
  if (!setIR) return null;
  // A set with shared bounds is a `let` (let-view.ts).
  if (setIR.kind === 'call' && setIR.op === 'let') setIR = require('./let-view.ts').letView(setIR).top();
  if (setIR.kind === 'const' && NAMED_SETS[setIR.name])
    return NAMED_SETS[setIR.name];
  if (setIR.kind === 'ref' && setIR.ns === 'self' && NAMED_SETS[setIR.name])
    return NAMED_SETS[setIR.name];
  if (setIR.kind === 'call' && setIR.op === 'interval'
      && Array.isArray(setIR.args) && setIR.args.length === 2) {
    // Bounds resolve via the same constant-folder used elsewhere — so
    // `interval(-2.0, 2.0)` (which lowers `-2.0` to `(neg (lit 2.0))`),
    // `interval(0, inf)`, and `interval(LO, HI)` with constant-bound
    // refs all reduce to numeric bounds. The lazy fixed-value resolver
    // handles computed bindings outside the small arithmetic fold.
    const seen = new Set();
    const lo = resolveConstant(setIR.args[0], bindings || new Map(), seen, fixedValues);
    const hi = resolveConstant(setIR.args[1], bindings || new Map(), new Set(), fixedValues);
    if (typeof lo === 'number' && typeof hi === 'number') {
      return { kind: 'interval', lo, hi };
    }
  }
  // cartpow(base, n): the per-ELEMENT set of an array variate
  // (`elementof(cartpow(posreals, 2))`). Callers resolving a base/per-slot
  // set (resolveAxisBaseSet, per-axis range, auto-input defaults) want the
  // element support, so unwrap to `base` — the array arity is recovered
  // separately from the input's type/shape. Without this the whole cartpow
  // falls through to `null` and an array `elementof` silently loses its
  // element-set restriction (e.g. positivity).
  if (setIR.kind === 'call' && setIR.op === 'cartpow'
      && Array.isArray(setIR.args) && setIR.args.length >= 1) {
    return parseSetIR(setIR.args[0], bindings, fixedValues);
  }
  // §03 sets of real n-vectors, tested as a whole (density.inVectorSet).
  if (setIR.kind === 'call' && VECTOR_SET_OPS.has(setIR.op)
      && Array.isArray(setIR.args) && setIR.args.length === 1) {
    const n = resolveConstant(setIR.args[0], bindings || new Map(), new Set(), fixedValues);
    if (Number.isInteger(n) && n >= 1) return { kind: 'vectorset', set: setIR.op, n };
  }
  return null;
}

const VECTOR_SET_OPS = new Set(['stdsimplex', 'ordered', 'zerosum']);

const NAMED_SET_NAMES = new Set([
  'reals', 'posreals', 'nonnegreals', 'unitinterval',
  'integers', 'posintegers', 'nonnegintegers', 'booleans',
]);

// =====================================================================
// Static gates. Pure constant catalogues with zero dependencies — they
// live in the leaf so every split module (lift's evaluability check,
// derivations' discreteness/sampleability checks, the orchestrator
// core) shares one authority. orchestrator.js / derivations.js re-bind
// these via the facade.
// =====================================================================

// Distributions the worker's REGISTRY currently implements. Hardcoded
// here to avoid pulling sampler.js (and stdlib) into the main bundle.
// Mirrored in sampler.js's REGISTRY; if you add one there, add it here
// too. The orchestrator gates on this list — if a binding's RHS is a
// distribution we don't list, the chain comes back unsupported instead
// of failing later in the worker.
const SAMPLEABLE_DISTRIBUTIONS = new Set([
  'Normal', 'Exponential', 'Uniform', 'Logistic', 'Weibull', 'Rayleigh', 'Pareto',
  'LogNormal', 'Beta', 'Gamma', 'InverseGamma',
  'GeneralizedNormal', 'ChiSquared', 'VonMises', 'Laplace',
  'Cauchy', 'StudentT', 'Bernoulli', 'Binomial', 'Poisson',
  'Geometric', 'NegativeBinomial', 'NegativeBinomial2',
  'Categorical', 'Categorical0',
  'CrystalBall', 'DoubleSidedCrystalBall', 'Argus', 'RelativisticBreitWigner',
  'Voigtian', 'Landau', 'BifurcatedNormal',
  // Dirac is degenerate (zero entropy): the sampler emits the
  // 'value' kwarg verbatim N times. Listed here so measure-alias
  // bindings like `m = Dirac(value = 5)` get classified 'skip' and
  // resolved to a sample step at the target rather than failing
  // SAMPLEABLE_DISTRIBUTIONS gate. Identity rewrite for
  // `draw(Dirac(value=e))` lives in classifyForChain — at the
  // draw site we re-route to evaluate(e) rather than sampling.
  'Dirac',
]);

// §08 vector events drawn via the worker's per-atom measure walker.
// Scalar sampleN consumers must not mistake these for scalar columns.
const VECTOR_SAMPLE_N = new Set(['Dirichlet', 'Multinomial']);

// Vector laws outside sampleN need a separate per-cell materialiser.
//
// LOAD-BEARING for COMPOSITE-BODY MvNormal — do NOT empty/delete the
// MvNormal entry (status as of Phase 5.1 Session 5g). The §22 lift
// lowering rewrites a TOP-LEVEL static-D MvNormal to `pushfwd(affine,
// iid)`, but it CANNOT lower a composite-body MvNormal whose `mu` is a
// kernel-broadcast `%local` placeholder (e.g. `joint(loc = MvNormal(mu
// = m, cov = …))` or `broadcast(MvNormal, mu = mu_per_cell, …)`) — the
// placeholder isn't a module binding, so the gate has no static D to
// discover. Such MvNormal stays an IR node, and these four read sites
// rely on this set to flag it as a vector-output component:
//   - derivations.ts (`isBareVectorDist` bare-kernel-broadcast gate)
//   - mat-broadcast.ts (`_executeBareVectorOutputBroadcast` dispatch)
//   - kernel-broadcast-shape.ts (joint detector + nested-broadcast
//     detector component admission)
// Retirement is gated on follow-up 5h-B (teaching the composite
// detectors to recognise a lowered `pushfwd(<bij>, iid)` component) and
// is sequenced AFTER 5h-A; until then the materialise-time affine fold
// (mat-broadcast `_mvNormalFoldOverCells`, shared by the bare / nested /
// joint vector-output paths) already IS the §22 decomposition, so there
// is no simplification to gain by forcing it.
//
// The set is structurally distinct from SAMPLEABLE_DISTRIBUTIONS — a
// dist can't simultaneously belong to both (no worker REGISTRY entry
// AND no shared-scalar contract). Classifier order: bare-sampleable →
// bare-vector-output → composite-body recognisers → reject.
const VECTOR_OUTPUT_DISTRIBUTIONS = new Set([
  'MvNormal',
]);

// Numeric bounds of a scalar set descriptor (spec §03): `interval(lo, hi)` is
// closed (the parser gives `unitinterval` as one), `posreals` is (0, +inf],
// `nonnegreals` is [0, +inf]. No scalar set has an open upper end. An open lower
// end matters for a discrete base, whose atoms can sit exactly on it. The
// integer sets also require a whole, finite value: §03 admits `inf` only in the
// real sets. Null for other set kinds.
type SetBounds = { lo: number; hi: number; loOpen: boolean; integer: boolean };
function scalarSetBounds(setDescr: any): SetBounds | null {
  switch (setDescr?.kind) {
    case 'interval': return { lo: +setDescr.lo, hi: +setDescr.hi, loOpen: false, integer: false };
    case 'reals': return { lo: -Infinity, hi: Infinity, loOpen: false, integer: false };
    case 'posreals': return { lo: 0, hi: Infinity, loOpen: true, integer: false };
    case 'nonnegreals': return { lo: 0, hi: Infinity, loOpen: false, integer: false };
    case 'integers': return { lo: -Infinity, hi: Infinity, loOpen: false, integer: true };
    case 'posintegers': return { lo: 1, hi: Infinity, loOpen: false, integer: true };
    case 'nonnegintegers': return { lo: 0, hi: Infinity, loOpen: false, integer: true };
    default: return null;
  }
}

function inSetBounds(x: number, b: SetBounds): boolean {
  return (b.loOpen ? x > b.lo : x >= b.lo) && x <= b.hi && (!b.integer || Number.isInteger(x));
}

// Subset of the above whose density is over the counting reference (a
// pmf, integer atoms). Used by the worker to switch between KDE and
// integer-histogram density estimation.
const DISCRETE_DISTRIBUTIONS = new Set([
  'Bernoulli', 'Binomial', 'Poisson',
  'Geometric', 'NegativeBinomial', 'NegativeBinomial2',
  'Categorical', 'Categorical0',
]);

// Deterministic builtins whose call IRs the worker's evaluateExpr knows
// how to compute. Mirrors the operator desugaring in lower.js plus a
// small catalogue of safe scalar functions. Anything else lowered as
// `(call <op> ...)` is treated as unsupported, so a stray `joint(...)`
// or `disintegrate(...)` doesn't silently get scheduled.
//
// Keep in sync with sampler.js's evaluateExpr handler set. When the
// evaluator gains a new builtin (e.g. `pow`), add it both there and
// here.
const EVALUABLE_OPS = new Set([
  // Operator desugaring (BIN_OP_MAP / UN_OP_MAP in lower.js).
  // This list mirrors sampler.js's ARITH_OPS exactly. Extend both
  // sides together when adding ops (the static gate must match the
  // worker's evaluator).
  'add', 'sub', 'mul', 'div', 'divide', 'mod', 'neg', 'pos',
  'identity',
  'abs', 'abs2', 'exp', 'log', 'log2', 'log10', 'log1p', 'expm1', 'sqrt',
  'log1mexp', 'softplus', 'logaddexp',
  'sin', 'cos', 'tan',
  'asin', 'acos', 'atan', 'atan2',
  'sinh', 'cosh', 'tanh',
  'asinh', 'acosh', 'atanh',
  'floor', 'ceil', 'round',
  'pow',
  // Complex arithmetic (spec §03 / §07): constructor + accessors.
  'complex', 'real', 'imag', 'conj', 'cis',
  // Binary min/max and gamma/loggamma/link functions (spec §07
  // Elementary functions). All scalar→scalar (or scalar,scalar→scalar)
  // and dispatch through sampler.ARITH_OPS.
  'min', 'max',
  'gamma', 'loggamma',
  'logit', 'invlogit', 'probit', 'invprobit',
  // Comparisons → boolean.
  'lt', 'le', 'gt', 'ge', 'equal', 'unequal',
  // Predicates → boolean.
  'isfinite', 'isinf', 'isnan', 'iszero',
  // Set membership → boolean (spec §07 `x in S`). NOT an ARITH_OP: the second
  // arg is a SET descriptor (interval / named set), not a scalar, so it
  // dispatches through a dedicated evaluateCall case (like selectbins), and
  // isEvaluable skips the set arg (which isn't itself an evaluable value).
  // Reached as a value op in the deterministic floor: the determiniser lowers
  // `truncate(M, S)` to `ifelse(in(v, S), density, neg(inf))`.
  'in',
  // Logic / conditionals.
  'land', 'lor', 'lxor', 'lnot', 'ifelse',
  // Reductions over arrays (sampler.js implements the runtime ops). The
  // static gate for these is conservative: only mark the binding
  // evaluable when the operand is a static array (kind: 'array'
  // derivation) — handled by the array-evaluable check downstream.
  // Generic ref-to-stochastic-array isn't evaluable in the per-i
  // worker model since each atom's value would itself be an array.
  // Note: 'vector' deliberately omitted — leaves like `[mu, 1.0]`
  // (with stochastic refs) must NOT classify as evaluable, so the
  // existing array-derivation special case keeps owning that path.
  'sum', 'mean', 'prod', 'lengthof', 'sizeof', 'maximum', 'minimum', 'var', 'std',
  // Order statistics (spec §07). `quantile` is the one two-argument
  // member; its `p` is an ordinary evaluable scalar operand.
  'median', 'quantile',
  // Boolean reductions (spec §07) — the lor- / land-reduction of a
  // boolean array.
  'lany', 'lall',
  'indicesof', 'indicesof0',
  'cumsum', 'cumprod', 'cummax', 'cummin',
  // Norms and softmax family (spec §07). All single-arg, vector
  // input; *unit / softmax / logsoftmax return vectors, the rest
  // return scalars.
  'l1norm', 'l2norm', 'linfnorm', 'l1unit', 'l2unit',
  'logsumexp', 'softmax', 'logsoftmax',
  // Engine-internal projection emitted by the analyzer's multi-LHS
  // rewriter (`a, b = rand(...)`). sampler.evaluateCall handles it.
  'tuple_get', 'tuple',
  // Deterministic value-broadcast over a function ref + collection
  // args (spec §04 sec:higher-order; surface forms `a .+ b`,
  // `f.(args)` lower to `broadcast(f, args)`). sampler.evaluateCall
  // dispatches at line 5583+; kernel-broadcast (where the head is a
  // distribution constructor) is a different code path — it produces
  // an array-valued measure and is handled by classifyKernelBroadcast
  // / materialiser, not the value evaluator. The two cases never
  // collide because classifyKernelBroadcast requires the head be a
  // SAMPLEABLE_DISTRIBUTIONS member, which the function-broadcast
  // EVALUABLE path never sees.
  'broadcast',
  // §03 field access and record/table constructors are pure value
  // computations, including when their fields depend on sampled values.
  'get_field', 'record', 'table',
  // checked(value, condition) — spec §07 value-preserving assertion.
  // sampler.evaluateCall dispatches it inline (it carries a `condition`
  // kwarg the positional ARITH_OPS shape doesn't); listed here so a
  // fixed-phase `checked(...)` const-folds through the evaluator (and a
  // false condition raises its load-time static error) instead of
  // dead-ending as unsupported.
  'checked',
  // Unified element/subset/slice access (spec §07). `v[i]`, `A[i,j]`,
  // `A[:,j]`, `v[[1,3]]`, `get(r,"a")` all lower to `get` (1-based);
  // `get0` is the 0-based variant. Pure deterministic value ops —
  // sampler.evaluateCall dispatches both via a dedicated case. Added
  // so a fixed-phase expression containing indexing (e.g.
  // `Gamma(shape = tau[1] + 1.0, …)`) evaluates through the single
  // deterministic-evaluator authority instead of dead-ending.
  'get', 'get0',
  // scatter / scatter0: the transpose of get (spec §07), dispatched by the
  // same dedicated case because `all` / `only` are selector tokens.
  'scatter', 'scatter0',
  // Random-number primitives (spec §sec:random). All three are
  // ordinary value-typed functions whose phase propagates from
  // their inputs. sampler.evaluateCall dispatches each.
  'rnginit', 'rngstate', 'rand',
  // rand_succ(state): the composite-rand successor rngstate (split lane 1
  // of the parent key; engine-concepts §11). Engine-INTERNAL —
  // synthesised by the lift `rand_succ` rewrite for the state half of a
  // composite `rand`, never written in surface syntax. Value-typed (an
  // rngstate), so sampler.evaluateCall dispatches it like rand/rngstate,
  // NOT through ARITH_OPS.
  'rand_succ',
  // FlatPDL measure-eval primitives (spec §07 §sec:measure-eval-prims).
  // Per-kernel log-density, sampling, and canonical transports to/from
  // the standard uniform / standard normal references. Dispatch goes
  // through density-prims.ts (transports / logdensity) and sampler.ts
  // (the in-module measure walker, sampling).
  'builtin_logdensityof', 'builtin_sample',
  'builtin_touniform', 'builtin_fromuniform',
  'builtin_tonormal',  'builtin_fromnormal',
  // Shape functions (spec §07 Approximation functions). Pure value
  // ops; kwargs-shaped so they don't fit ARITH_OPS — sampler.evaluateCall
  // dispatches each via a dedicated case.
  'polynomial', 'bernstein', 'stepwise',
  // Binning (spec §07). bincounts produces an integer count array
  // from edges + data; kwargs-shaped, sampler.evaluateCall dispatches.
  // selectbins keeps whole bins whose interval intersects a region.
  'bincounts', 'selectbins',
  // Array generation (spec §07). All pure value ops over fixed-phase
  // arguments; dispatch through ARITH_OPS.
  'linspace', 'extlinspace', 'partition', 'reverse', 'addaxes',
  'fill', 'zeros', 'ones', 'eye', 'onehot',
  'rowstack', 'colstack', 'array',
  // Reshaping additions (spec §07)
  'tile', 'splitblocks', 'joinblocks',
  // Higher-order ops (spec §04 / §07). Dispatched via dedicated cases
  // in sampler.evaluateCall (not ARITH_OPS) because they evaluate a
  // referenced function's body per element. filter takes a unary
  // predicate; reduce / scan take binary accumulators; broadcast
  // takes an n-ary function and n equal-length arrays.
  'filter', 'reduce', 'scan', 'broadcast',
  // Scalar restrictors (spec §07).
  'boolean', 'integer', 'string',
  // Linear algebra (spec §07). All pure value ops on matrices /
  // vectors; dispatch through ARITH_OPS.
  'transpose', 'adjoint', 'trace', 'diagmat', 'self_outer', 'cross',
  'det', 'logabsdet', 'inv', 'linsolve', 'lower_cholesky',
  'row_gram', 'col_gram', 'quadform', 'qr',
  // Diagonal extract / block-matrix constructors (spec §07)
  'diag', 'blockdiagmat', 'bandedmat',
  // Signal-processing 1-D ops (spec §07)
  'conv', 'crosscorr',
  // Multi-axis aggregation (spec §04 §sec:aggregate). Pure
  // deterministic value op — phase joins its inputs. The materialiser
  // dispatches through a pattern table with a nested-loop interpreter
  // as fallback; both surface here through the standard `evaluate`
  // derivation.
  'aggregate',
  // Engine-internal metricsum runtime symmetry guard (engine-concepts
  // §23). Validating passthrough on the metric argument — pure value
  // op, phase matches its input. Registered here so `isEvaluable`
  // recognises it and the metricsum lift's synthetic
  // `__ms_checked_metric_N = _ms_check_symmetric(metric)` flows
  // through the standard `evaluate` derivation.
  '_ms_check_symmetric',
  // Engine-internal bijection inverses (bijection-registry.ts): pure scalar
  // value ops, each reading its argument once.
  '_signed_pow', '_image_gate',
]);

// =====================================================================
// Measure-IR canonicalisation. Pure (IR shape + binding.phase),
// zero-dependency, and shared by the orchestrator core and the
// derivation classifier — lives in the leaf so there's a single
// authority and no core<->derivations back-edge.
// =====================================================================

/**
 * Canonicalise measure-construction IRs so downstream classification,
 * sampling, and the viewer's plot dispatch all see a single normalized
 * shape per equivalence class. Pure: input IR is not mutated.
 *
 *   lawof(e)              ≡ Dirac(value = e)   ONLY when e is fixed-phase.
 *      (For deterministic e the law is a point mass at e. For
 *      stochastic e — e.g. `lawof(draw(m))` — the spec identity is
 *      lawof(draw(m)) ≡ m, NOT Dirac(value=draw_result), so we skip
 *      the rewrite. Spec §sec:variate-measure + §sec:lawof.)
 *
 *   Dirac(e)              ≡ Dirac(value = e)
 *      (Positional argument bound to the kwarg name per spec
 *      §sec:calling-convention: built-in callables accept both
 *      positional and keyword forms, with identical semantics.
 *      Purely syntactic — no phase check needed.)
 *
 * Applied at every entry point that classifies measure IRs
 * (classifyForChain, resolveMeasure, target-promotion,
 * classifyDerivation). After this point, fixed-phase lawof and
 * positional-Dirac don't appear as distinct measure surface forms —
 * only Dirac(value=...) remains, and the Dirac sampler / viewer text
 * path handles it uniformly.
 *
 * @param ir       IR node to (possibly) rewrite.
 * @param bindings Optional bindings map. When supplied, enables the
 *                 lawof rewrite by letting us check the phase of a
 *                 ref-arg. Without it, lawof passes through unchanged.
 */
function normalizeMeasureIR(ir: IRNode | null | undefined, bindings: any): IRNode | null | undefined {
  if (!ir || ir.kind !== 'call') return ir;
  const member = ir.target && bindings
    && require('./standard-modules.ts').standardModuleBinding(ir, bindings, 'ir');
  if (member?.kind === 'distribution' && member.op) {
    return { kind: 'call', op: member.op, args: ir.args, kwargs: ir.kwargs,
      moduleDistribution: true, loc: ir.loc };
  }
  if (ir.op === 'lawof'
      && Array.isArray(ir.args) && ir.args.length === 1
      && (!ir.kwargs || Object.keys(ir.kwargs).length === 0)) {
    if (isFixedPhaseValueIR(ir.args[0], bindings)) {
      return { kind: 'call', op: 'Dirac',
               kwargs: { value: ir.args[0] }, loc: ir.loc };
    }
  }
  if (ir.op === 'Dirac'
      && (!ir.kwargs || !Object.prototype.hasOwnProperty.call(ir.kwargs, 'value'))
      && Array.isArray(ir.args) && ir.args.length === 1) {
    return { kind: 'call', op: 'Dirac',
             kwargs: { value: ir.args[0] }, loc: ir.loc };
  }
  return ir;
}

// Conservative "this IR denotes a deterministic value" predicate used
// by normalizeMeasureIR's lawof rewrite. Literals and named constants
// are always fixed; refs are fixed iff they point at a binding with
// phase='fixed'. Anything else (calls, missing bindings) returns
// false — the rewrite skips them and the lawof stays in its original
// form for downstream phase-aware dispatch.
function isFixedPhaseValueIR(ir: any, bindings: any) {
  if (!ir) return false;
  if (ir.kind === 'lit' || ir.kind === 'const') return true;
  if (ir.kind === 'ref' && ir.ns === 'self' && bindings) {
    const b = bindings.get(ir.name);
    return !!(b && b.phase === 'fixed');
  }
  return false;
}

/** §06 scalar affine pushforward, after the caller has bound scoped operands. */
function scalarLocscalePushfwd(ir: IRNode): IRNode {
  const [base, shift, scale] = ir.args;
  const captured = new Set<string>();
  walkIR({ args: [shift, scale] }, (node: any) => {
    if (node.kind === 'ref') captured.add(node.name);
  });
  let paramName = '__locscale_input';
  while (captured.has(paramName)) paramName += '_';
  const point = { kind: 'ref', ns: '%local', name: paramName };
  const forward = { kind: 'call', op: 'add', args: [
    { kind: 'call', op: 'mul', args: [scale, point] }, shift,
  ] };
  const inverse = { kind: 'call', op: 'divide', args: [
    { kind: 'call', op: 'sub', args: [point, shift] }, scale,
  ] };
  const logVolume = { kind: 'call', op: 'log', args: [
    { kind: 'call', op: 'abs', args: [scale] },
  ] };
  const fn = { kind: 'call', op: 'functionof', body: forward,
    params: [paramName], paramKwargs: [paramName] };
  return { kind: 'call', op: 'pushfwd', args: [fn, base], bijection: {
    fForward: { body: forward, paramName },
    fInv: { body: inverse, paramName },
    logVolume: { kind: 'fn', body: logVolume, paramName: null },
  } };
}

module.exports = {
  promotedInputs,
  fnBodyResolver,
  scalarSetBounds,
  inSetBounds,
  scalarLocscalePushfwd,
  resolveMeasureBaseName,
  resolveConstant,
  evaluateFixedCall,
  broadcastLikelihoodLimitation,
  isCallOp,
  isSelfRef,
  isCallableLikeBindingType,
  resolveCallableAlias,
  resolveIRToValue,
  valueToPlain,
  collectSelfRefs,
  orderedDerivedBindings,
  lowerSafe,
  NAMED_SETS,
  parseSetIR,
  NAMED_SET_NAMES,
  normalizeMeasureIR,
  isFixedPhaseValueIR,
  SAMPLEABLE_DISTRIBUTIONS,
  VECTOR_OUTPUT_DISTRIBUTIONS,
  VECTOR_SAMPLE_N,
  DISCRETE_DISTRIBUTIONS,
  EVALUABLE_OPS,
};
