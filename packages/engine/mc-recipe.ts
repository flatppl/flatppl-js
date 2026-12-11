'use strict';

// =====================================================================
// mc-recipe — functor-law composition of a generative-composite measure
// into the canonical MC marginalising-pushforward density form.
// =====================================================================
//
// A generative likelihood whose per-event observation is a bijective
// pushforward of one RETAINED internal innovation but MARGINALISES a
// latent draw (the transport model) reaches density as a tree of nested
// broadcasts over an iid collection, e.g.
//
//   broadcast(post,                       # deterministic ÷2  (functionof)
//     broadcast(transport,                # generative kernel (internal Uniform)
//       iid(Normal(pars.mu, σ), n),       # latent collection to MARGINALISE
//       a, b))                            # scalars held constant across events
//
// `buildMcMarginalForm` re-expresses that tree as the canonical density
// form — applying the pushforward functor law (broadcast-over-iid =
// iid-of-pushforward; deterministic outer maps fold into the per-event
// map):
//
//   iid( mcmarginal{ inverseIR, ladjIR, outName, retainedRef,
//                    retainedInterval, marginalRef, marginalDistIR }, n )
//
// which density.walkIid factorises per-event into density.walkMcMarginal
// (spec §06 case-3 opt-in; engine-concepts §6). The retained inverse +
// forward LADJ are derived EXACTLY by bijection-registry.invertExpr.
//
// This is a pure IR→IR transform with NO sampling/materialiser
// dependency — reused by the density path (mat-density.matLogdensityof)
// now and by the dissolver later (the sampling-side functor-law
// canonicalisation, so sampling consumes the same per-event form).
//
// Returns null when the tree isn't the recognised v1 shape (exactly one
// invertible Uniform internal innovation + exactly one iid-collection
// latent); the caller then refuses (or falls through to closed-form).

const bijReg = require('./bijection-registry.ts');
const kbShape = require('./kernel-broadcast-shape.ts');
const shared = require('./ir-shared.ts');

const OUT_NAME = '__mc_z__';

// Function/kernel-like bindings are left as refs by the inliner — the
// catalogue is `ir-shared.isCallableLikeBindingType` (the one owner at
// the dependency root; this module already imports ir-shared, so the
// transform stays free of any materialiser dependency).

// Resolve a measure-position node to its FULLY-EXPANDED measure call.
// A `self`-ref is followed through a `draw(M)` to M, then deep-expanded
// via `expand` (orchestrator.expandMeasure) so kernel applications resolve
// to leaf dists — e.g. `xs = draw(__anon8)`, `__anon8 = iid(generator(pars), n)`
// expands to `iid(Normal(pars.mu, σ), n)`. Falls back to the raw binding
// IR when `expand` can't (non-measure bindings like a scalar operand).
function _resolveMeasure(node: any, bindings: any, expand: any): any {
  if (!node || node.kind !== 'ref' || node.ns !== 'self') return node;
  const b = bindings.has(node.name) ? bindings.get(node.name) : null;
  let nameToExpand = node.name;
  if (b && b.ir && b.ir.kind === 'call' && b.ir.op === 'draw'
      && Array.isArray(b.ir.args) && b.ir.args[0] && b.ir.args[0].kind === 'ref') {
    nameToExpand = b.ir.args[0].name;            // draw(M) → expand M
  }
  const expanded = (typeof expand === 'function') ? expand(nameToExpand) : null;
  if (expanded) return expanded;
  return (b && b.ir) || node;
}

// THE generative-closure inliner — inline module value bindings into a
// self-contained expression: draws, boundary formals, fixed-phase and
// function-like bindings stay as refs; every other value binding is
// inlined. Bounded recursion (spec §04 modules are DAGs). Shared by
// BOTH evaluation directions of a generative composite — the density
// recipe builders in this module and the sampling-side
// `mat-broadcast._executeGenerativeComposite` — so the two sides
// cannot drift on which refs a generative body closes over (the
// Phase-C functor-law unification's extract-the-shared-builder step;
// the full sampling re-expression stays deferred — it would change
// exact samples). `loc` provenance is preserved on cloned call nodes
// (diagnostics point at the original source).
function inlineGenerativeClosure(
  ir: any, bindings: any, drawNames: Set<string>, boundary: Set<string>,
): any {
  if (!ir || typeof ir !== 'object') return ir;
  if (ir.kind === 'ref' && ir.ns === 'self') {
    const nm = ir.name;
    if (drawNames.has(nm) || boundary.has(nm)) return ir;
    if (!bindings || !bindings.has || !bindings.has(nm)) return ir;
    const b = bindings.get(nm);
    if (!b || !b.ir || shared.isCallableLikeBindingType(b.type)
        || b.phase === 'fixed') {
      return ir;
    }
    return inlineGenerativeClosure(b.ir, bindings, drawNames, boundary);
  }
  if (ir.kind !== 'call') return ir;
  const out: any = { kind: 'call' };
  if (ir.op) out.op = ir.op;
  if (ir.target) out.target = ir.target;
  if (Array.isArray(ir.args)) out.args = ir.args.map((a: any) => inlineGenerativeClosure(a, bindings, drawNames, boundary));
  if (ir.kwargs) { out.kwargs = {}; for (const k in ir.kwargs) out.kwargs[k] = inlineGenerativeClosure(ir.kwargs[k], bindings, drawNames, boundary); }
  if (Array.isArray(ir.fields)) out.fields = ir.fields.map((f: any) => ({ ...f, value: inlineGenerativeClosure(f && f.value, bindings, drawNames, boundary) }));
  if (ir.loc) out.loc = ir.loc;
  return out;
}

// [lo,hi] from a Uniform(interval(lo,hi)) measure IR (constant bounds), else null.
function _uniformInterval(mIR: any, bindings: any): number[] | null {
  if (!mIR || mIR.kind !== 'call' || mIR.op !== 'Uniform') return null;
  let supp = (mIR.args && mIR.args[0]) || (mIR.kwargs && (mIR.kwargs.support || mIR.kwargs.set));
  if (supp && supp.kind === 'ref' && supp.ns === 'self' && bindings.has(supp.name)) {
    const sb = bindings.get(supp.name); if (sb && sb.ir) supp = sb.ir;
  }
  // A support with shared bounds is a `let` (let-view.ts).
  supp = require('./let-view.ts').letView(supp).top();
  if (!supp || supp.kind !== 'call' || supp.op !== 'interval') return null;
  const lo = shared.resolveConstant(supp.args[0], bindings, new Set());
  const hi = shared.resolveConstant(supp.args[1], bindings, new Set());
  if (typeof lo !== 'number' || typeof hi !== 'number') return null;
  return [lo, hi];
}

// Follow a draw binding `name = draw(ref M)` to M's measure IR, else null.
function _drawMeasureIR(name: string, bindings: any): any {
  const b = bindings.has(name) ? bindings.get(name) : null;
  if (!b || !b.ir || b.ir.kind !== 'call' || b.ir.op !== 'draw') return null;
  const arg = b.ir.args && b.ir.args[0];
  if (arg && arg.kind === 'ref' && arg.ns === 'self' && bindings.has(arg.name)) {
    const mb = bindings.get(arg.name);
    return (mb && mb.ir) ? mb.ir : arg;
  }
  return arg || null;
}

// Collect the draw-binding names reachable from an expression's `self`-refs
// (stopping AT a draw binding — its own measure is the leaf). Bounded by a
// visited set; spec §04 modules are DAGs.
function _collectDrawAncestors(ir: any, bindings: any, draws: Set<string>, seen: Set<string>): void {
  if (!ir || typeof ir !== 'object') return;
  if (ir.kind === 'ref' && ir.ns === 'self') {
    const nm = ir.name;
    if (seen.has(nm)) return;
    seen.add(nm);
    const b = bindings.has(nm) ? bindings.get(nm) : null;
    if (b && b.ir && b.ir.kind === 'call' && b.ir.op === 'draw') { draws.add(nm); return; }
    if (b && b.ir) _collectDrawAncestors(b.ir, bindings, draws, seen);
    return;
  }
  if (ir.kind !== 'call') return;
  if (Array.isArray(ir.args)) for (const a of ir.args) _collectDrawAncestors(a, bindings, draws, seen);
  if (ir.kwargs) for (const k in ir.kwargs) _collectDrawAncestors(ir.kwargs[k], bindings, draws, seen);
  if (Array.isArray(ir.fields)) for (const f of ir.fields) _collectDrawAncestors(f && f.value, bindings, draws, seen);
  if (ir.op === 'let') {
    for (const a of ir.assigns || []) _collectDrawAncestors(a && a.value, bindings, draws, seen);
    _collectDrawAncestors(ir.body, bindings, draws, seen);
  }
}

// True if `ir` contains a `draw` op anywhere (a non-deterministic body).
function _containsDraw(ir: any): boolean {
  if (!ir || typeof ir !== 'object') return false;
  if (ir.kind === 'call' && ir.op === 'draw') return true;
  if (Array.isArray(ir.args)) for (const a of ir.args) if (_containsDraw(a)) return true;
  if (ir.kwargs) for (const k in ir.kwargs) if (_containsDraw(ir.kwargs[k])) return true;
  if (Array.isArray(ir.fields)) for (const f of ir.fields) if (_containsDraw(f && f.value)) return true;
  if (ir.op === 'let') {
    for (const a of ir.assigns || []) if (_containsDraw(a && a.value)) return true;
    if (_containsDraw(ir.body)) return true;
  }
  return false;
}

// Substitute a parameter ref (a deterministic functionof formal) with
// `arg` throughout `body`. The formal is `%local` (placeholder form) or
// a `self` ref of the param's name (identifier-bound boundary input,
// spec-shaped bodies §11).
function _substLocal(body: any, paramName: string, arg: any): any {
  if (!body || typeof body !== 'object') return body;
  if (body.kind === 'ref' && body.name === paramName
      && (body.ns === '%local' || body.ns === 'self')) return arg;
  if (body.kind !== 'call') return body;
  const out: any = { kind: 'call' };
  if (body.op) out.op = body.op;
  if (body.target) out.target = body.target;
  if (Array.isArray(body.args)) out.args = body.args.map((a: any) => _substLocal(a, paramName, arg));
  if (body.kwargs) { out.kwargs = {}; for (const k in body.kwargs) out.kwargs[k] = _substLocal(body.kwargs[k], paramName, arg); }
  if (Array.isArray(body.fields)) out.fields = body.fields.map((f: any) => ({ ...f, value: _substLocal(f && f.value, paramName, arg) }));
  return out;
}

// Replace every kernel-parameter ref named in `values` at once, so an
// operand that mentions another parameter's name is not substituted again.
function _substAll(body: any, values: Map<string, any>): any {
  if (!body || typeof body !== 'object' || values.size === 0) return body;
  if (body.kind === 'ref' && (body.ns === '%local' || body.ns === 'self')
      && values.has(body.name)) return values.get(body.name);
  if (body.kind !== 'call') return body;
  const out: any = { ...body };
  if (Array.isArray(body.args)) out.args = body.args.map((a: any) => _substAll(a, values));
  if (body.kwargs) { out.kwargs = {}; for (const k in body.kwargs) out.kwargs[k] = _substAll(body.kwargs[k], values); }
  if (Array.isArray(body.fields)) out.fields = body.fields.map((f: any) => ({ ...f, value: _substAll(f && f.value, values) }));
  return out;
}

// Whether a broadcast operand is a scalar held constant, a collection or
// record, or of unknown shape. Only scalars are known to be held constant.
function _operandKind(ir: any, bindings: any, seen = new Set<string>()): 'scalar' | 'collection' | 'other' {
  if (!ir || typeof ir !== 'object') return 'other';
  if (ir.kind === 'lit') return typeof ir.value === 'number' ? 'scalar' : 'other';
  if (ir.kind === 'call' && ir.op === 'vector') return 'collection';
  if (ir.kind === 'ref' && ir.ns === 'self') {
    const b = bindings.has(ir.name) ? bindings.get(ir.name) : null;
    if (!b || seen.has(ir.name)) return 'other';
    const t = b.inferredType;
    if (t) return t.kind === 'scalar' ? 'scalar' : t.kind === 'array' || t.kind === 'table' ? 'collection' : 'other';
    seen.add(ir.name);
    return b.ir ? _operandKind(b.ir, bindings, seen) : 'other';
  }
  if (ir.kind === 'call' && ir.op === 'get_field' && ir.args?.[0]?.kind === 'ref'
      && ir.args[1]?.kind === 'lit') {
    const record = bindings.get(ir.args[0].name)?.inferredType;
    return record?.kind === 'record' && record.fields?.[ir.args[1].value]?.kind === 'scalar'
      ? 'scalar' : 'other';
  }
  if (ir.kind !== 'call' || !Array.isArray(ir.args) || ir.kwargs || ir.fields
      || !SCALAR_OPS.has(ir.op)) {
    return 'other';
  }
  return ir.args.every((a: any) => _operandKind(a, bindings, seen) === 'scalar') ? 'scalar' : 'other';
}

// Scalar-in, scalar-out operators an operand expression may combine.
const SCALAR_OPS = new Set(['add', 'sub', 'mul', 'divide', 'neg', 'pow', 'exp', 'log', 'abs', 'sqrt']);

/**
 * Re-express a generative-composite measure tree as
 * `iid(mcmarginal{…}, n)`, or return null if it isn't the v1 shape.
 *
 * `expand(name)` deep-expands a measure binding (orchestrator.expand-
 * Measure) so sub-measures resolve to leaf dists; supplied by the caller
 * (which holds the derivations).
 */
function buildMcMarginalForm(measureIR: any, bindings: any, expand: any): any {
  if (!bindings || !bindings.has) return null;
  // 1. Peel deterministic broadcast(f_det, inner) layers (outermost first),
  //    collecting their functionof bodies to fold into the per-event map.
  const detMaps: Array<{ paramName: string; body: any }> = [];
  let cur = _resolveMeasure(measureIR, bindings, expand);
  let guard = 0;
  while (cur && cur.kind === 'call' && cur.op === 'broadcast' && guard++ < 64) {
    const head = cur.args && cur.args[0];
    const headName = head && head.kind === 'ref' ? head.name : null;
    if (!headName) return null;
    // Generative kernel head → the per-event generative layer; build here.
    const gen = kbShape.detectGenerativeKernelBinding(headName, bindings);
    if (gen) return _buildFromGenerative(cur, gen, detMaps, bindings, expand);
    // Deterministic functionof head (no internal draw) → a pushforward map
    // to fold in; recurse into its single collection arg.
    const hb = bindings.get(headName);
    const hir = hb && hb.ir;
    if (!hir || hir.kind !== 'call' || hir.op !== 'functionof'
        || !Array.isArray(hir.params) || hir.params.length !== 1
        || !hir.body || _containsDraw(hir.body)) {
      return null;
    }
    detMaps.push({ paramName: hir.params[0], body: hir.body });
    cur = _resolveMeasure(cur.args[1], bindings, expand);
  }
  // No broadcast tree: the bare single-event form `m = lawof(z)` where z is a
  // value transform of stochastic ancestors. Only attempt it when nothing was
  // peeled (guard===0 — a measure with a half-peeled broadcast prefix is a
  // malformed generative composite, not a bare transform) and `cur` is a value
  // call (not a leaf measure/distribution — those have no draw ancestors and
  // _buildFromValueExpr returns null anyway, but the guard keeps intent clear).
  if (guard === 0 && cur && cur.kind === 'call') {
    return _buildFromValueExpr(cur, bindings);
  }
  return null;
}

// Bare single-event form: `m = lawof(z)` where z is a deterministic value
// transform of stochastic ancestors — at least one internal draw (the
// retained innovation, bijective in z) and exactly one MARGINALISED latent.
// This is the un-broadcasted sibling of _buildFromGenerative: there is no iid
// collection / broadcast axis (z is one scalar event), so the result is the
// bare `mcmarginal` node (NOT iid-wrapped) — density.walkMcMarginal scores the
// single event, marginalising the latent over its M in-worker MC samples
// (sampleLeafN + batched evaluateExprN). The broadcast/iid generative
// composites still take the batched per-event path above; this fallback only
// fires when there is no broadcast tree, so it never bypasses that batching.
//
// Draw classification is by-construction, not heuristic: invertExpr succeeds
// only for the draw z is a straight-line bijection of (it appears once on the
// path) — that is the retained innovation; the rest are marginalised.
function _buildFromValueExpr(exprIR: any, bindings: any): any {
  const draws = new Set<string>();
  _collectDrawAncestors(exprIR, bindings, draws, new Set<string>());
  // This form retains one draw and integrates one other draw.
  if (draws.size !== 2) return null;
  // Inline the value closure down to its draw leaves (draws stay refs).
  const recipe = inlineGenerativeClosure(exprIR, bindings, draws, new Set<string>());
  const OUT = { kind: 'ref', ns: '%mc', name: OUT_NAME };
  let retainedRef: string | null = null;
  let retainedInterval: number[] | null = null;
  let inv: any = null;
  const marginals: string[] = [];
  for (const dn of draws) {
    if (!retainedRef) {
      const r = bijReg.invertExpr({ outputExpr: recipe, freeRef: { name: dn }, outputValue: OUT });
      const ivl = r ? _uniformInterval(_drawMeasureIR(dn, bindings), bindings) : null;
      if (r && ivl) { retainedRef = dn; retainedInterval = ivl; inv = r; continue; }
    }
    marginals.push(dn);
  }
  if (!retainedRef || !inv || marginals.length !== 1) return null;   // v1 shape
  const marginalRef = marginals[0];
  const marginalDistIR = _drawMeasureIR(marginalRef, bindings);
  if (!marginalDistIR) return null;
  const ext = new Set<string>();
  for (const r of shared.collectSelfRefs(inv.inverseIR)) ext.add(r);
  for (const r of shared.collectSelfRefs(inv.ladjIR)) ext.add(r);
  for (const r of shared.collectSelfRefs(marginalDistIR)) ext.add(r);
  ext.delete(retainedRef);
  ext.delete(marginalRef);
  return {
    kind: 'call', op: 'mcmarginal',
    inverseIR: inv.inverseIR, ladjIR: inv.ladjIR, outName: OUT_NAME,
    retainedRef, retainedInterval, marginalRef, marginalDistIR,
    externalRefs: Array.from(ext),
  };
}

function _buildFromGenerative(genBcastIR: any, gen: any, detMaps: Array<{ paramName: string; body: any }>, bindings: any, expand: any): any {
  const params: string[] = gen.params || [];
  const internalDraws: Array<{ bindingName: string; distIR: any }> = gen.internalDraws || [];
  // v1: exactly one internal innovation (the retained draw).
  if (internalDraws.length !== 1) return null;
  const retainedRef = internalDraws[0].bindingName;
  const retainedInterval = _uniformInterval(internalDraws[0].distIR, bindings);
  if (!retainedInterval) return null;            // v1: Uniform innovation

  // Map the broadcast args to kernel params — positional in order, keyword
  // by the kernel's surface names (`broadcast(transport, x = xs, …)` is the
  // same broadcast, §04) — and find the iid-collection latent (the
  // marginalised draw), exactly one in v1.
  const posArgs: any[] = (genBcastIR.args || []).slice(1);
  const kwArgs: any = genBcastIR.kwargs || {};
  const surface: string[] = gen.paramKwargs || params;
  const argFor = (i: number) => (i < posArgs.length ? posArgs[i] : kwArgs[surface[i]]);
  let marginalRef: string | null = null;
  let marginalDistIR: any = null;
  let nIR: any = null;
  // Every other operand is held constant across events (§04 broadcasting:
  // non-collection inputs), so it replaces its kernel parameter in the recipe.
  const constants = new Map<string, any>();
  let perEvent: string | null = null;
  for (let i = 0; i < params.length; i++) {
    const arg = argFor(i);
    if (!arg) continue;
    const m = _resolveMeasure(arg, bindings, expand);
    if (m && m.kind === 'call' && m.op === 'iid') {
      if (marginalRef) return null;              // v1: a single marginalised latent
      marginalRef = params[i];
      marginalDistIR = m.args[0];                // per-event base measure (self-contained vs env)
      nIR = m.args[1];                           // iid count
      continue;
    }
    // A size-one axis expands by repetition (§04 broadcasting), so `[e]`
    // holds `e` constant. A second per-event operand would make the
    // parameter vary by event.
    const single = (ir: any) => ir?.kind === 'call' && ir.op === 'vector' && ir.args?.length === 1;
    const element = (ir: any) => {
      const named = ir.kind === 'ref' && ir.ns === 'self' ? bindings.get(ir.name)?.ir : null;
      return single(ir) ? ir.args[0] : single(named) ? named.args[0] : ir;
    };
    // A closure copy substitutes an adapter's placeholder for a boundary of
    // the same domain, so its shape is the copied original's.
    const original = arg.kind === 'ref' && bindings.get(arg.name)?.closureOf;
    const shapeOf = original ? { kind: 'ref', ns: 'self', name: original } : arg;
    const kind = _operandKind(element(shapeOf), bindings);
    if (kind === 'collection') { perEvent = perEvent || params[i]; continue; }
    if (kind !== 'scalar') return null;
    constants.set(params[i], element(arg));
  }
  if (!marginalRef || !marginalDistIR || !nIR) return null;
  if (perEvent) {
    const err: any = new Error(`Monte Carlo marginal: kernel input \`${perEvent}\` receives `
      + 'a per-event collection operand; only the one marginalised latent may vary by event');
    err.code = 'MC_UNSUPPORTED';
    throw err;
  }

  // Per-event recipe: inline the generative body, then fold the
  // deterministic outer maps in (functor law, innermost-first).
  const drawNames = new Set<string>(internalDraws.map((d) => d.bindingName));
  const boundary = new Set<string>(params);
  let recipe = inlineGenerativeClosure(gen.bodyValueExprIR, bindings, drawNames, boundary);
  recipe = _substAll(recipe, constants);
  for (let i = detMaps.length - 1; i >= 0; i--) {
    recipe = _substLocal(detMaps[i].body, detMaps[i].paramName, recipe);
  }

  // Exact inverse + forward LADJ in the retained innovation.
  const OUT = { kind: 'ref', ns: '%mc', name: OUT_NAME };
  const inv = bijReg.invertExpr({ outputExpr: recipe, freeRef: { name: retainedRef }, outputValue: OUT });
  if (!inv) return null;                          // not bijective in the retained draw

  // EXTERNAL refs the worker resolves from its env (session-fixed θ like
  // `pars`/`sigma`, or per-atom in a posterior): the free `self`-refs of the
  // recipe MINUS the internally-supplied retained / marginal draws (the
  // output placeholder is `%mc`-namespaced, never collected). The node's
  // recipe lives in custom fields `walkIR`/`collectSelfRefs` do not descend,
  // so this list is how the main-thread ref-collection (prepareDensityRefs)
  // sees through the otherwise-opaque node — see ir-shared.collectSelfRefs.
  const ext = new Set<string>();
  for (const r of shared.collectSelfRefs(inv.inverseIR)) ext.add(r);
  for (const r of shared.collectSelfRefs(inv.ladjIR)) ext.add(r);
  for (const r of shared.collectSelfRefs(marginalDistIR)) ext.add(r);
  ext.delete(retainedRef);
  ext.delete(marginalRef);

  const node = {
    kind: 'call', op: 'mcmarginal',
    inverseIR: inv.inverseIR, ladjIR: inv.ladjIR, outName: OUT_NAME,
    retainedRef, retainedInterval,
    marginalRef, marginalDistIR,
    externalRefs: Array.from(ext),
  };
  return { kind: 'call', op: 'iid', args: [node, nIR] };
}

module.exports = { buildMcMarginalForm, inlineGenerativeClosure, OUT_NAME };
