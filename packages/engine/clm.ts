'use strict';

// ════════════════════════════════════════════════════════════════════════
// Canonical Lowered Measure (CLM) — the single measure-lowering pass both
// the SAMPLE walker (materialiser / sampler) and the DENSITY walker
// (density.ts) will consume unchanged, so "sampling ≡ density" becomes a
// STRUCTURAL property rather than a hoped-for test invariant.
// Design: the `clm.ts` row in packages/engine/ARCHITECTURE.md.
//
// Today the engine walks the same measure IR along two independent paths
// (plus a third inliner in the viewer), each re-deriving the same five
// normalisation steps INCONSISTENTLY, so they drift (the measure-algebra
// audit's central finding). `lowerMeasure` performs those steps ONCE and
// emits one tagged node:
//
//   clm { kind:'call', op:'clm', body, inputs, reduce, mcOpts? }
//
//   body    — the expanded measure IR (existing node vocabulary only),
//             after, in FIXED ORDER: (1) draw/lawof peeled + (2) measure
//             refs expanded by name — both already done by expandMeasure;
//             (3) derived VALUE bindings transitively inlined to the
//             boundary set (computeClosureIR); (4) buildMcMarginalForm
//             applied LAST when body matches the generative-composite
//             shape.
//   inputs  — ordered { name, ns, source, shape }[]; `source` is one of
//             {kind:'boundary', from, field?, splat?} (fed from a caller
//             measure's atoms — the prior field / integration variable /
//             history column / product factor), {kind:'shared', ref} (the
//             only surviving getMeasure-as-boundary path, now EXPLICIT), or
//             {kind:'fixed', ref}. Each carries a shape/axis descriptor
//             (critique C — repeat-axis awareness is NOT optional).
//   reduce  — null for a plain product measure, or {kind:'marginal', method}
//             for kchain / lawof-of-record (H8) / mc-generative — replacing
//             the scattered isChain/naryKchain/mcForm booleans. `method` says
//             HOW the marginal is evaluated — the shared-ancestor marginal
//             admits no stochastic answer (see the H8 branch below for the
//             §06 anchor and the owner decision):
//               'logsumexp-logN'   — the vacuous no-op case where
//                                    every ancestor is a threaded record field
//               'analytic-gaussian'— the shared-ancestor closed form
//                                    (linear-gaussian.ts), carried on
//                                    reduce.gaussian
//               'analytic-mixture' — the same closed form per atom of an
//                                    ENUMERATED finite discrete ancestor,
//                                    carried on reduce.gaussian.mixture
//                                    (deterministic and exact, not MC)
//               'analytic-enumeration' — a finite chain prior summed against
//                                    the final kernel's exact leaf density
//               'analytic-exponential-variance' — Normal observations with
//                                    one shared Exponential variance
//               'scalar-predictive' — one hidden scalar integrated over
//                                    the joint observation likelihood
//               'refuse'           — a marginal this engine cannot close;
//                                    reduce.reason says why, and the density
//                                    consumer throws it
//
// Structural invariant the pass asserts: collectSelfRefs(body) ⊆
// {i.name for i in inputs} (callable refs excluded — they resolve by name,
// not by feeding), descending into .bijection (ir-walk prereq D / H4).
//
// Phases 2–6 LANDED: feedInputs + the consumers (matScore, the sampler/density
// clm branches) are live — clm is the production jointchain/kchain path. The
// ⊆ check THROWS (the Phase-6 assertion flip, main-thread per plan critique F):
// a lowering that cannot declare every body self-ref is not self-contained,
// and feeding it would silently re-materialise like-named module bindings
// (the audit-§3 boundary-conflation class). The dual guarantee:
//   lowerMeasure — every body ref is DECLARED (⊆ throw, here);
//   matScore + assertFedCoverage — every declared boundary the body
//   references is FED (coverage throw, after the extraRefArrays merge);
//   matClm — the body walk re-checks via the ctx._boundaryNames net.
// ════════════════════════════════════════════════════════════════════════

const orchestrator = require('./orchestrator.ts');
const shared = require('./materialiser-shared.ts');
const builtins = require('./builtins.ts');
const valueLib = require('./value.ts');
const irWalk = require('./ir-walk.ts');

// A scorable measure node (a distribution or measure-algebra op) vs a value
// transform. The stochastic-ancestor marginal (H8) applies only to a measure
// body — `lawof(Normal(theta,1))` → marginalise theta. A deterministic
// transform body, `lawof(z)` with z = f(stochastic…), is a PUSHFORWARD whose
// density needs the mc-marginal recipe (inverse + LADJ), not a plain
// logsumexp; applying the marginal there would mis-score it, so it is left to
// the mc-form path (and stays a loud refusal until that recogniser lands).
function _isMeasureNode(ir: any): boolean {
  return !!(ir && ir.kind === 'call' && ir.op
    && ((ir.op === 'broadcast' && (ir.args[0]?.kind === 'ref' || _isMeasureNode(ir.args[0]?.body)))
      || builtins.DISTRIBUTIONS.has(ir.op)
      || builtins.MEASURE_PRODUCING.has(ir.op)
      || builtins.MEASURE_OPS.has(ir.op)));
}

/** §04 Broadcasting. Expand a vector likelihood into scalar laws while
 * keeping its latent inputs symbolic. Fixed operands can be lifted bindings,
 * and dotted arithmetic is itself a broadcast of a function. */
function broadcastFactors(law: any, ctx: any, n?: number): any[] | null {
  let hasAxis = n != null;
  const expand = (node: any): any[] | null => {
    if (node.op === 'vector') {
      hasAxis = true;
      return node.args;
    }
    if (node.kind === 'ref' && node.ns === 'self') {
      const fixed = ctx.fixedValues?.get(node.name);
      if (fixed?.shape?.length) {
        if (fixed.shape.length !== 1) return null;
        hasAxis = true;
        // Keep the ref: a caller may override the binding or a value
        // it depends on. Literalizing a cell would hide that dependency.
        return Array.from({ length: fixed.shape[0] }, (_, i) =>
          ({ kind: 'call', op: 'get', args: [node, { kind: 'lit', value: i + 1 }] }));
      }
    }
    if (node.op !== 'broadcast') return [node];
    const [fn, ...args] = node.args;
    const keys = Object.keys(node.kwargs || {});
    const operands = [...args, ...Object.values(node.kwargs || {})].map(expand);
    if (!operands.every((a): a is any[] => !!a?.length)) return null;
    const size = Math.max(...operands.map(a => a.length), node === law ? n ?? 1 : 1);
    if (operands.some(a => a.length !== 1 && a.length !== size)) return null;
    if (fn.kind !== 'ref' && (fn.op !== 'functionof' || keys.length || fn.params.length !== args.length)) return null;
    return Array.from({ length: size }, (_, i) => {
      const values = operands.map(a => a[a.length === 1 ? 0 : i]);
      if (fn.kind === 'ref') return {
        kind: 'call', op: fn.name, args: values.slice(0, args.length),
        kwargs: Object.fromEntries(keys.map((k, j) => [k, values[args.length + j]])),
      };
      return irWalk.mapIRScoped(fn.body, (a: any, bound: Set<string>) => {
        const k = a.kind === 'ref' && !bound.has(a.name) ? fn.params.indexOf(a.name) : -1;
        return k < 0 ? a : values[k];
      });
    });
  };
  const cells = expand(law);
  return cells && hasAxis && (n == null || cells.length === n)
    && cells.every(m => require('./leaf-params.ts').leafParamIRs(m)) ? cells : null;
}

// Integrate the whole product once. Independent cell noises have private
// identities, while every occurrence of the parent still names the same draw.
function productFactors(ir: any, ctx: any, source = '%coord'): any {
  if (_isJointShaped(ir) && ir.fields) {
    // An iid field can itself make fresh copies of a reified law.
    // Leave those independent scopes to the existing field reduction.
    const fields = ir.fields.map((f: any, i: number) => f.value?.op === 'broadcast'
      ? { ...f, value: productFactors(f.value, ctx, (f.source ?? source + i) + ':') } : f);
    return fields.some((f: any, i: number) => f.value !== ir.fields[i].value) ? { ...ir, fields } : ir;
  }
  if (ir.op === 'iid' && ir.args[1]?.kind === 'lit' && Number.isSafeInteger(ir.args[1].value)
      && ir.args[1].value > 0 && ir.args[1].value <= 256) {
    return { kind: 'call', op: 'joint', args: Array.from({ length: ir.args[1].value }, (_, i) =>
      ({ ...ir.args[0], source: source + i })) };
  }
  if (ir.op !== 'broadcast') return ir;
  const cells = broadcastFactors(ir, ctx);
  return cells ? { kind: 'call', op: 'joint', args: cells.map((m, i) => ({ ...m, source: source + i })) } : ir;
}

// `record` and `joint` share the IR shape and the measure walkers treat them
// equivalently — derivations.expandMeasureIR canonicalises a `record`
// derivation to `joint` for exactly that reason. A reified inline body does
// NOT go through that canonicalisation: `kernelof(record(y = y), mu = mu)`
// keeps the surface `record` op, with each field's draw ref expanded to its
// distribution call. `record` is in none of the builtin measure-op sets, so
// `_isMeasureNode` rejects such a body and the shared-ancestor marginal below
// never runs — the latent is then fed as a prior DRAW and the query returns a
// seed-dependent number instead of the conditional density §06 asks for.
// Recognise the record spelling too. Every field value must itself be a
// measure, so a plain value record (not a measure at all) still declines.
function _isRecordOfMeasures(ir: any): boolean {
  return !!(ir && ir.kind === 'call' && ir.op === 'record'
    && Array.isArray(ir.fields) && ir.fields.length > 0
    && ir.fields.every((f: any) => _isMeasureNode(f.value)));
}

// Does this body carry named/positional components the marginal recogniser can
// split, in either the `joint` or the equivalent `record` spelling?
function _isJointShaped(ir: any): boolean {
  return !!(ir && ir.kind === 'call' && (ir.op === 'joint' || ir.op === 'record'));
}


// ── shape / axis descriptor (critique C) ────────────────────────────────
//
// Each clm input carries enough shape information for feedInputs (Phase 2)
// to lay it out correctly — crucially under the inflated repeat-block child
// ctx (iid(generative_kernel, n): sampleCount = N·k, repeatBlock = k) where
// VALUE-typed boundaries must tile atom-major and MEASURE-typed ones must
// fresh-redraw. The descriptor is best-effort static; feedInputs reconciles
// against the runtime measure it fetches.
//
//   kind        'scalar' | 'vector' | 'matrix' | 'record' | 'opaque'
//   perAtom     does the value vary per atom (a [N,…] column) or is it
//               atom-independent (a single value broadcast)?
//   repeatTile  'value'  — tile atom-major across the [N,k] repeat block
//               'measure'— the measure subtree redraws per (atom,cell)
//               'fixed'  — a fixed-phase value (session env; no tiling)
//   fields?     for kind:'record', the field labels (declaration order)
function describeInputShape(source: any, name: string, ctx: any): any {
  // Explicit boundary (a viewer preset / selected kernel input) carries its
  // value directly — describe it off the value, not off a binding. A free
  // input (the profile sweep axis) is left opaque (it is not fed).
  if (source.kind === 'explicit') return _describeValueShape(source.value);
  if (source.kind === 'free') {
    return { kind: 'opaque', perAtom: false, repeatTile: 'value', fields: null };
  }
  const bindings = ctx && ctx.bindings;
  const repeatTile = source.kind === 'fixed' ? 'fixed'
    : source.kind === 'shared' ? 'measure'
    : 'value';                                   // boundary atoms are values
  // Read the value kind off the source binding's inferred type where we can.
  let typeRef: string | null = null;
  if (source.kind === 'boundary') typeRef = source.from;
  else if (source.kind === 'shared' || source.kind === 'fixed') typeRef = source.ref;
  const b = typeRef != null && bindings && bindings.get ? bindings.get(typeRef) : null;
  const t = b && b.inferredType;
  let kind = 'scalar';
  let fields: string[] | null = null;
  const dom = t && t.kind === 'measure' ? t.domain : t;
  if (dom && dom.kind === 'record' && dom.fields) {
    // A boundary into a single record field is that field's kind; a whole
    // record source is 'record'.
    if (source.field != null && dom.fields[source.field]) {
      kind = _domKind(dom.fields[source.field]);
    } else {
      kind = 'record';
      fields = Object.keys(dom.fields);
    }
  } else if (dom) {
    kind = _domKind(dom);
  }
  return { kind, perAtom: source.kind !== 'fixed', repeatTile, fields };
}

function _isStochastic(b: any): boolean {
  return !!(b && b.phase === 'stochastic');
}

// ── singular joints ──────────────────────────────────────────────────────
//
// spec §06 "Singular joints", quoted verbatim from flatppl-design 52df5de:
//
//   "When one component's variate is determined by the others given the shared
//   ancestors (the same draw referenced twice, a deterministic transform of
//   another component), the joint law has no density w.r.t. the product
//   reference measure. Sampling is well-defined; a density query is a static
//   error where statically detectable, and is otherwise refused by the engine."
//
// The identity that decides this is the component's set of INDEPENDENT NOISE
// SOURCES: the draws it is a deterministic function of. Two components are
// singular exactly when those sets overlap, because then one is a function of
// the other given the shared ancestors. `lawof(a)` and `lawof(b)` for `a, b ~
// Normal(z, 1)` do NOT overlap (each carries its own noise) even though both
// trace through `z` — that is the correlated, absolutely-continuous case §06
// "Equivalent record law" wants retained.
//
// `joint(m, m)` over a CONSTRUCTOR measure does not overlap either, and this
// holds whether or not `m`'s parameters reach a draw. §06 "Joint composition"
// (verbatim, flatppl-design 9e35262): "A component contributes a fresh
// coordinate; a stochastic node shared between component traces (through a
// reified component — `lawof`, `kernelof` — or a stochastic constructor
// parameter) remains a single node of the composed trace." So for `z ~
// Normal(0, 1); q = Normal(mu = z, sigma = 0.6); joint(a = q, b = q)` the shared
// node is `z`, not the coordinate: the two coordinates are conditionally
// independent given `z`, and the law is the correlated compound one, not the
// singular diagonal. Naming the constructor once and using it twice must
// therefore behave exactly as writing it out twice does.
//
// The refusal is a RUNTIME one. §06 prefers "a static error where statically
// detectable", which this shape is; an analyzer diagnostic is a follow-up
// tracked in flatppl-dev/TODO-flatppl-js.md.
//
// This gate runs only on the DENSITY path (lowerMeasure is not the sampling
// route for a record/tuple measure), so sampling a singular joint stays legal.
//
// ── SINGULARITY IS INHERITED, SO THE CHECK RECURSES ─────────────────────
//
// The pair test above reads ONE component→binding map, so a singular joint one
// level down used to be invisible and the query answered with a finite number for
// a law that has none: `iid(S, 2)` over a singular `S` scored -3.8257541328186915
// (four independent standard normals), and `joint(inner = S, c = lawof(t))` scored
// -2.8268155996140187 (three of them) — the singular pair scored as two
// independent coordinates. Two constructs carry singularity outward:
//
//   `iid(M, size)` — §06 `iid` (verbatim, flatppl-design 9e35262) is the product
//   measure M^⊗N and "never shares nodes between copies", so the copies are
//   independent and the product is null exactly when M is.
//
//   a COMPONENT that is itself a singular joint or record law — §06 "Joint
//   composition" makes a record-valued component "a nested record under its
//   name", so the outer support is the inner curve crossed with the remaining
//   coordinates, still null in the product space.
//
// Hence `_refuseIfSingular` walks the derivation table: through an `iid`
// derivation to its base measure, and into every component binding. The path is
// carried into the message, because the offending pair is not at the level the
// user queried.
//
// This is the "otherwise refused by the engine" half only. `singular-joint.ts`
// implements the same inheritance rule statically, on the lowered IR, with a
// NARROWER pair predicate (a common scalar generator, both components Lebesgue-
// referenced). The two are deliberately not the same predicate — see that
// module's "RELATION TO clm._refuseIfSingular".

// Whether `name` binds a VARIATE of a draw rather than a measure. Both a `~`-draw
// and a constructor measure whose parameters reach one carry phase 'stochastic'
// (`q = Normal(mu = z, sigma = 0.6)` is stochastic-phase), so phase alone cannot
// separate them; the domain does. A variate has a value type (scalar / array /
// record) and a measure has `kind === 'measure'`, so a binding that HAS a type is
// classified by `kind !== 'measure'`.
//
// The untyped case is separate, and is why this is not simply that one test. A
// LIFTED anon constructor binding has no inferred type at all, and is a measure;
// answering it by absence-of-type alone would be FAIL-OPEN for anything else that
// arrived untyped, since a variate that lost its type would be read as a
// constructor, get a fresh coordinate, and score a singular joint instead of
// refusing it. Every stochastic binding without a type is an internal lifted name
// today, so the guard asserts exactly that rather than trusting it — a
// user-facing name arriving here untyped is a classification this function cannot
// make, and must not answer.
function _namesADraw(name: string, b: any): boolean {
  // A draw is a coordinate even if a fixed reified law's phase propagated to
  // its binding. Phase does not turn draw(M) into a value rename (§04).
  if (b && b.type === 'draw') return true;
  if (!_isStochastic(b)) return false;
  if (!b.inferredType) {
    if (!_isInternalName(name)) {
      throw new Error("clm: stochastic binding '" + name + "' has no inferred type, "
        + 'so it cannot be classified as a draw variate or a constructor measure. '
        + 'Only internal lifted names (__anon…, %…) are untyped here; a user-facing '
        + 'name reaching this point would be read as a constructor and would score '
        + 'a singular joint instead of refusing it');
    }
    // A REIFICATION-CLOSURE COPY (lift's boundary substitution, marked
    // `closureOf`) has no inferred type because typeinfer ran before it
    // existed, so its IR head is the only evidence it names a variate. `draw(M)`
    // is unambiguously one: without this the singular fan-out
    // `logdensityof(joint(K, K)(v), y)` SCORED a product of independent
    // coordinates where §06 "Singular joints" refuses.
    //
    // The `closureOf` marker is load-bearing, not decoration. Every ORDINARY
    // lifted anon is untyped and internal too, and an inline `draw(m)` in a
    // component position lifts to this same IR shape — but two syntactically
    // distinct `draw(m)` are two INDEPENDENT draws (§04 "Reification to
    // measures": "`joint(m, m)` is the product of two independent draws"), and
    // `_noiseRoots` resolves both up to `m`, so recognising them here refused a
    // scorable shape. A closure copy is the one case where the copy stands for a
    // specific model node under a substituted boundary.
    return !!(b.closureOf && b.ir && b.ir.kind === 'call' && b.ir.op === 'draw');
  }
  return b.inferredType.kind !== 'measure';
}

// Lifted/internal binding names, as `_displayName` and derivations.ts spell them.
function _isInternalName(name: string): boolean {
  return typeof name === 'string' && (name.startsWith('__anon') || name.startsWith('%'));
}

// The alias chain from `name` to its terminal binding, and whether any name on
// it binds a draw's variate — i.e. whether the component reifies a DRAW rather
// than naming a constructor measure. Phase lives on the user binding, not on the
// lifted anon sample, so the whole chain is inspected.
function _aliasChain(name: string, ctx: any, coordinate = false): { root: string; isDraw: boolean } {
  const derivations = ctx && ctx.derivations;
  let n = name;
  let isDraw = _namesADraw(n, ctx.bindings && ctx.bindings.get ? ctx.bindings.get(n) : null);
  for (let guard = 0; guard < 64; guard++) {
    // §04: draw(M) creates a coordinate, unlike a value rename. Structural
    // lookup still follows its measure, but noise identity must stop here.
    const b = ctx.bindings && ctx.bindings.get(n);
    if (coordinate && b && b.ir && b.ir.kind === 'call' && b.ir.op === 'draw') break;
    const d = derivations && derivations[n];
    if (!d || d.kind !== 'alias') break;
    n = d.from;
    if (_namesADraw(n, ctx.bindings && ctx.bindings.get ? ctx.bindings.get(n) : null)) isDraw = true;
  }
  return { root: n, isDraw };
}

// The child bindings a structural (record/tuple) derivation is built from, or
// null when `d` is not one.
function _structuralChildren(d: any): string[] | null {
  if (!d) return null;
  if (d.kind === 'record' && d.fields) return Object.keys(d.fields).map((k) => d.fields[k]);
  if (d.kind === 'tuple' && Array.isArray(d.elems)) return d.elems;
  return null;
}

// The independent noise sources `name` is a deterministic function of. Walks
// through `evaluate` (deterministic value) bindings only — a `sample` binding
// IS its own noise source and terminates the walk.
//
// A STRUCTURAL (record/tuple) binding is not a noise source either: it is a
// container, so its noise is the union of its children's. Without that branch a
// nested record contributed only its own lifted name, and a shared draw split
// across nesting levels was invisible to the pair test — `lawof(record(inner =
// record(a = y, b = t), c = y))` (support {(y,t,y)} ⊂ R³, genuinely singular)
// scored -2.7868155996140187, three normals with `y` counted twice. That is
// §06's "determined by the others given the shared ancestors" across a level,
// and it is a Hall deficiency needing a subset of size 3, which no PAIR of
// components can express until the container reports its children's roots.
//
// This is the COARSE pair predicate reaching one level further, so it inherits
// that predicate's overstatement: a FULL-RANK nested law (`u = y+n1; w = y+n2;
// record(inner = record(a = u, b = t), c = w)`) now also refuses, with the
// nullity claim that is false of it. Every such shape already refused for the
// ≥2-latent pushforward or marginalisation reason, so no number regresses — only
// the wording moves, and it moves onto clm's pre-existing wrong message (the
// factually-false-reason gap tracked in flatppl-dev/TODO-flatppl-js.md).
//
// What is NOT widened is the component CLASSIFIER. An INLINE field expression
// lifts to an untyped internal binding that `_namesADraw` reads as a constructor,
// so it reports no roots, and a Hall size-3 shape whose outer sibling is inline
// (`c = y + 0.0`) still scores. Widening that would drag in the Lebesgue ⊗
// Counting exemptions — `floor(y)`/`round(y)`/a boolean beside `y`, whose laws §06
// "Reference measure for product measures" gives a real density — and telling
// those they have no density contradicts the very section they rest on. That is
// the cost that makes the classifier the wrong thing to widen here.
//
// The one exception is REIFICATION-CLOSURE COPIES (`closureOf`, see
// `_namesADraw`), which are untyped for a different reason: lift created them
// after typeinfer ran, and each stands for one specific model node under a
// substituted boundary. An inline `draw(m)` is NOT one of those and still reads
// as a constructor, which is what keeps `lawof(record(a = draw(m), b = draw(m)))`
// — two independent draws — scorable.
function _noiseRoots(name: string, ctx: any, seen?: Set<string>): Set<string> {
  const out = new Set<string>();
  const visited = seen || new Set<string>();
  const { root } = _aliasChain(name, ctx, true);
  if (visited.has(root)) return out;
  visited.add(root);
  const d = ctx.derivations && ctx.derivations[root];
  if (d && d.kind === 'evaluate') {
    for (const ref of orchestrator.collectSelfRefs(d.ir)) {
      if (!_isStochastic(ctx.bindings && ctx.bindings.get ? ctx.bindings.get(ref) : null)) continue;
      for (const r of _noiseRoots(ref, ctx, visited)) out.add(r);
    }
    return out;
  }
  const children = _structuralChildren(d);
  if (children) {
    for (const child of children) {
      for (const r of _noiseRoots(child, ctx, visited)) out.add(r);
    }
    return out;
  }
  out.add(root);
  return out;
}

// The record/tuple derivation `input` names, following aliases (`L =
// lawof(record(…))` is an alias to the lifted record binding). Null when the
// input is not a named record/tuple measure.
function _jointComponents(input: any, ctx: any): Array<{ label: string; binding: string }> | null {
  if (typeof input !== 'string' || !ctx || !ctx.derivations) return null;
  const { root } = _aliasChain(input, ctx);
  const d = ctx.derivations[root];
  if (!d) return null;
  if (d.kind === 'record' && d.fields) {
    return Object.keys(d.fields).map((k) => ({ label: k, binding: d.fields[k] }));
  }
  if (d.kind === 'tuple' && Array.isArray(d.elems)) {
    return d.elems.map((e: string, i: number) => ({ label: '#' + (i + 1), binding: e }));
  }
  return null;
}

// A user-facing name for a noise root. A `~`-draw lowers to an anonymous
// sample binding with the user's name as a pure alias to it, so the root a
// draw-identity walk lands on is usually the internal name.
function _displayName(root: string, ctx: any): string {
  if (!root.startsWith('__anon') && !root.startsWith('%')) return root;
  const derivations = (ctx && ctx.derivations) || {};
  for (const nm of Object.keys(derivations)) {
    if (nm.startsWith('__anon') || nm.startsWith('%')) continue;
    if (derivations[nm].kind === 'alias' && _aliasChain(nm, ctx).root === root) return nm;
  }
  /* c8 ignore start -- unexercised: a genuinely anonymous intermediate no user
     binding aliases. Mirrors derivations.ts's _displayNameForRoot fallback; a
     `~`-draw always leaves the user's name as an alias to its anon sample. */
  return root;
  /* c8 ignore stop */
}

// The `iid` base measure `input` is a product of, or null when it is not an iid.
function _iidBase(input: any, ctx: any): string | null {
  if (typeof input !== 'string' || !ctx || !ctx.derivations) return null;
  const d = ctx.derivations[_aliasChain(input, ctx).root];
  return (d && d.kind === 'iid' && typeof d.from === 'string') ? d.from : null;
}

// Bound the walk the way the rest of this module does — `buildDerivations` has a
// real cycle detector, but an alias chain reaching here malformed must not hang.
const _SINGULAR_MAX_DEPTH = 64;

function _refuseIfSingular(input: any, ctx: any, depth?: number, via?: string[]): void {
  const d = depth || 0;
  if (d > _SINGULAR_MAX_DEPTH) return;
  const path = via || [];

  const base = _iidBase(input, ctx);
  if (base != null) {
    _refuseIfSingular(base, ctx, d + 1, path.concat(["the iid product's inner measure"]));
    return;
  }

  const comps = _jointComponents(input, ctx);
  if (!comps) return;
  // A component reports noise when it names a VARIATE (a draw or a transform of
  // one) or when it is a structural container of them. A CONSTRUCTOR measure
  // reports none — §06 "Joint composition": "A component contributes a fresh
  // coordinate" — which is what keeps `joint(a = q, b = q)` scoring.
  const noise = comps.map((c) => ((_aliasChain(c.binding, ctx).isDraw
    || _structuralChildren(ctx.derivations[_aliasChain(c.binding, ctx).root]))
    ? _noiseRoots(c.binding, ctx) : new Set<string>()));
  // Named projections share a container, but distinct factors need not
  // share noise. Use the same coordinate identity as measure expansion.
  const projected = new Set<string>();
  const factors = comps.map(c => require('./derivations.ts')
    .projectedDraw(c.binding, ctx.derivations, ctx.bindings, projected) !== c.binding);
  for (let i = 0; i < comps.length; i++) {
    for (let j = i + 1; j < comps.length; j++) {
      if (factors[i] && factors[j]) continue;
      for (const r of noise[i]) {
        if (!noise[j].has(r)) continue;
        // `path` is outermost-first, so it is reversed for the message: the
        // reader wants the offending level named first, then its containers.
        const where = path.length
          ? path.slice().reverse().join(', inside ') + ': ' : '';
        const err: any = new Error('density: ' + where
          + "joint components '" + comps[i].label
          + "' and '" + comps[j].label + "' are reified laws of the same draw — they "
          + "share the ancestor '" + _displayName(r, ctx) + "' with no independent "
          + 'noise separating them, so the joint law has no density w.r.t. the '
          + 'product reference measure (it concentrates on a lower-dimensional '
          + 'subset) — refused per spec §06 "Singular joints". Sampling this '
          + 'joint stays well-defined.');
        err.code = 'CLM_SINGULAR_JOINT';
        throw err;
      }
    }
  }

  for (const c of comps) {
    _refuseIfSingular(c.binding, ctx, d + 1, path.concat(["component '" + c.label + "'"]));
  }
}

// The COORDINATE identity of each of the body's joint components, aligned with
// the body's component order — the key the linear-Gaussian recogniser builds its
// node table on. A field carries its own `source`; a positional body carries
// none, so the tuple derivation's element order supplies them. `null` for a
// component whose identity is not recoverable: the recogniser refuses a
// multi-component body rather than risk double-counting a shared draw.
//
// A REIFIED component (`lawof(x)`) has the coordinate of the draw it reifies, so
// a component and a marginalised ancestor that are the same draw collapse to one
// node. A CONSTRUCTOR component instead contributes a fresh coordinate (§06
// "Joint composition": "A component contributes a fresh coordinate"), so it gets
// a synthesized key. Handing back the constructor's own binding name would make
// `joint(a = q, b = q)` two components on ONE key, which the recogniser reads as
// the same draw and refuses as singular — the shared node is `q`'s parameter, not
// the coordinate.
function _componentKeys(body: any, input: any, ctx: any): Array<string | null> | null {
  const isJoint = _isJointShaped(body);
  const fields = isJoint && Array.isArray(body.fields) ? body.fields : null;
  const args = isJoint && Array.isArray(body.args) ? body.args : null;
  if (!fields && !args) return null;                 // a scalar body — one component
  const comps = _jointComponents(input, ctx);
  const coordinate = (binding: any, i: number): string | null => {
    if (binding == null) return null;
    return _aliasChain(binding, ctx).isDraw ? binding : '%coord' + i;
  };
  if (fields) {
    const byLabel = new Map<string, string>();
    for (const c of (comps || [])) byLabel.set(c.label, c.binding);
    return fields.map((f: any, i: number) => coordinate(
      f.source != null ? f.source : byLabel.get(f.name), i));
  }
  if (!comps || comps.length !== args.length) return null;
  return comps.map((c, i) => coordinate(args[i].source ?? c.binding, i));
}

function _domKind(dom: any): string {
  if (!dom) return 'opaque';
  if (dom.kind === 'scalar') return 'scalar';
  if (dom.kind === 'array') return (dom.rank && dom.rank >= 2) ? 'matrix' : 'vector';
  if (dom.kind === 'record') return 'record';
  return 'opaque';
}

// Shape descriptor for an EXPLICIT boundary VALUE (a raw JS preset / selected
// kernel input, not a binding). A plain object that is not a Value (no
// shape/data fields) is a record param (the transport `pars` case); an array /
// Float64Array / Value is a vector; anything else a scalar. perAtom:false — the
// one value is broadcast across every atom.
function _describeValueShape(v: any): any {
  const base = { perAtom: false, repeatTile: 'value' as const, fields: null as any };
  if (v != null && typeof v === 'object'
      && !Array.isArray(v) && !(v.data instanceof Float64Array) && v.shape === undefined) {
    return Object.assign({}, base, { kind: 'record', fields: Object.keys(v) });
  }
  if (Array.isArray(v) || v instanceof Float64Array
      || (v && Array.isArray(v.shape) && v.data instanceof Float64Array)) {
    return Object.assign({}, base, { kind: 'vector' });
  }
  return Object.assign({}, base, { kind: 'scalar' });
}

/** §04: explicit kernel arguments cut even a copied law's ancestor graph.
 * A same-named field in an ordinary record never supplies this boundary. */
function lawBoundary(deriv: any, ctx: any) {
  return (name: string) => {
    const binding = ctx.bindings?.get(name);
    return binding?.absorbedByLaw && deriv.params.includes(binding.closureOf) ? binding.closureOf : name;
  };
}

/** §04 kernelof, §06 marginal density. Integrate a private selector input
 * before public labels are bound to prior fields. Only factor out the branch
 * densities when the hidden draw enters the condition alone. A joint that
 * also observes the draw must keep its conditional selection. */
function marginalSelector(body: any, inputs: Set<string>, ctx: any) {
  if (body.op !== 'select' || body.selectorInputs?.length !== 1 || !body.selector) return body;
  const [name] = body.selectorInputs;
  const given = (n: string) => inputs.has(n) || ctx.bindings.get(n)?.phase === 'fixed';
  if (!body.branches.every((b: any) => [...orchestrator.collectSelfRefs(b)].every(given))) return body;
  const parent = orchestrator.expandMeasure(name, ctx);
  if (!parent) return body;
  const law = shared.inlineBoundaryDerivations(parent, inputs, ctx, { valueLets: true });
  if (![...orchestrator.collectSelfRefs(law)].every(given)) return body;

  const lit = (value: any) => ({ kind: 'lit', value });
  const call = (op: string, ...args: any[]) => ({ kind: 'call', op, args });
  const condition = body.selector;
  let logweights;
  const atoms = require('./linear-gaussian.ts').enumerateFiniteMeasure(law, ctx, true)?.atoms;
  if (atoms?.length) {
    // At a discrete atom, evaluate the actual predicate, including equality.
    const terms = atoms.map((x: number) => ({
      test: irWalk.mapIRScoped(condition, (n: any, shadowed: Set<string>) =>
        n.ns === 'self' && n.name === name && !shadowed.has(name) ? lit(x) : n),
      mass: call('logdensityof', law, lit(x)),
    }));
    logweights = [true, false].map(branch => terms.map(({ test, mass }: any) =>
      call('ifelse', test, branch ? mass : lit(-Infinity), branch ? lit(-Infinity) : mass))
      .reduce((a: any, b: any) => call('logaddexp', a, b)));
  } else {
    const { REGISTRY } = require('./sampler-registry.ts');
    const entry = REGISTRY[law.op];
    if (!entry || (!entry.discrete && !require('./forward-cdf.ts').hasCdf(law.op))) return body;
    const { topOf } = require('./let-view.ts');
    let test = topOf(condition), negated = false;
    while (test.op === 'lnot') {
      negated = !negated;
      test = topOf(test.args[0]);
    }
    const opposite: Record<string, string> = { lt: 'ge', le: 'gt', gt: 'le', ge: 'lt' };
    if (!opposite[test.op]) return body;
    const affine = require('./weight-breakpoints.ts').affineParts(call('sub', ...test.args), name);
    if (!affine) return body;
    // On the count lattice a rounded quotient can lose a boundary atom.
    // Keep the original arithmetic, with the hidden draw local to the test.
    const predicate = entry.discrete && irWalk.mapIRScoped(test, (n: any, shadowed: Set<string>) =>
      n.ns === 'self' && n.name === name && !shadowed.has(name)
        ? { kind: 'ref', ns: '%local', name: '%selectorAtom' } : n);
    logweights = [test.op, opposite[test.op]].map(op =>
      call('_logAffineComparison', law, affine.scale, affine.shift, lit(op),
        ...(predicate ? [{ ...predicate, op }] : [])));
    if (negated) logweights.reverse();
  }
  return { ...body, selector: undefined, selectorInputs: [], logweights };
}

// An observation supplies all retained draws at once. Bind them before
// expanding the law so a predicate cannot read a fresh sample of its draw.
function observedLikelihood(law: any, obs: any, ctx: any, inputs: Set<string>) {
  if (law?.op !== 'lawof') return law;
  const { bindings } = ctx;
  const isSelfRef = (n: any) => n?.kind === 'ref' && n.ns === 'self';
  const points = new Map<string, any>();
  const tests: any[] = [];
  function strip(node: any, point: any): any {
    if (isSelfRef(node)) {
      if (points.has(node.name)) return node;
      points.set(node.name, point);
      const rhs = bindings.get(node.name)?.ir;
      if (rhs?.op === 'checked' || isSelfRef(rhs)) return strip(rhs, point);
    }
    if (node?.op === 'checked') {
      tests.push(node.kwargs?.condition ?? node.args[1]);
      return strip(node.kwargs?.value ?? node.args[0], point);
    }
    if (node?.op === 'record') {
      return { ...node, fields: node.fields.map((field: any) => ({ ...field,
        value: strip(field.value, { kind: 'call', op: 'get_field',
          args: [point, { kind: 'lit', value: field.name }] }) })) };
    }
    return node;
  }
  const value = strip(law.args[0], obs);
  if (!tests.length) return law;
  const keep = new Set([...inputs, ...points.keys()]);
  let body: any = { ...law, args: [value] };
  for (const test of tests) {
    const predicate = shared.inlineBoundaryDerivations(test, keep, ctx);
    for (const ref of orchestrator.collectSelfRefs(predicate)) {
      if (!keep.has(ref) && _isStochastic(bindings.get(ref))) {
        throw require('./limitations.ts').engineLimitation('a check on an integrated draw', 'density',
          'cannot establish the condition over its support');
      }
    }
    const condition = irWalk.mapIRScoped(predicate, (n: any, hidden: Set<string>) =>
      isSelfRef(n) && points.has(n.name) && !hidden.has(n.name) ? points.get(n.name) : n);
    const guard = { kind: 'call', op: 'checked', observationCheck: true, args: [{ kind: 'lit', value: 0 }, condition] };
    body = { kind: 'call', op: 'logweighted', args: [guard, body] };
  }
  return body;
}

// ── body construction ────────────────────────────────────────────────────
//
// (1)+(2) peel + expand-refs are done by expandMeasure. (3) computeClosureIR
// inlines derived value bindings to the boundary set. (4) buildMcMarginalForm
// rewrites a generative-composite tree into the canonical mcmarginal form.
function _buildBody(input: any, deriv: any, ctx: any, opts?: any): { body: any; boundarySet: Set<string>; mc: boolean } | null {
  // The boundary set: refs that are FED (not inlined). For bayesupdate the
  // kernel's boundary nodes (params); for kchain/jointchain the
  // prior step variates; otherwise empty (a plain product measure inlines
  // its derived values down to its own leaf refs, which become inputs).
  const boundarySet = _boundarySet(deriv, ctx);
  // EXPLICIT boundaries / free inputs (the viewer kernel/profile path —
  // spec §04 functionof boundary substitution): the caller-named inputs
  // are the cut exactly like a derivation's parametric inputs — derived
  // value bindings between the body and these names must inline DOWN TO
  // them (H5/H3: sweeping/feeding `theta` through `a = 5*theta` must
  // reach the leaf), and the names themselves are fed, never inlined.
  if (opts && opts.boundaries) {
    for (const nm in opts.boundaries) {
      if (Object.prototype.hasOwnProperty.call(opts.boundaries, nm)) boundarySet.add(_boundaryName(deriv, nm));
    }
  }
  if (opts && Array.isArray(opts.freeInputs)) {
    for (const nm of opts.freeInputs) boundarySet.add(nm);
  }
  // A likelihood adapter that applies one kernel scores that kernel's body.
  // Its boundaries are cut like inputs, then replaced by the adapter's
  // argument expressions (spec §04 boundary substitution).
  // Only the kernel body: lowering the posterior itself also reaches the prior,
  // whose like-named refs are module nodes.
  const applied = deriv && deriv.boundaryArgs
    && (input === deriv.bodyIR || input === deriv.bodyName) ? deriv.boundaryArgs : null;
  const cut = applied ? new Set([...boundarySet, ...Object.keys(applied)]) : boundarySet;
  // Selectors follow the same cut as the branch parameters. Use the actual
  // binding names here, before replacing them by public argument labels.
  const inputs = deriv?.params?.length && !applied ? new Set<string>(deriv.params) : cut;
  const likelihood = deriv?.obsIR && input === deriv.bodyIR
    ? observedLikelihood(input, deriv.obsIR, ctx, inputs) : input;
  const expanded = orchestrator.expandMeasure(likelihood, inputs.size
    ? { ...ctx, selectorBoundaries: inputs } : ctx);
  if (!expanded) return null;

  // (3)+(4) Generative-composite → canonical mcmarginal form, OR closed-form
  // boundary inlining — mutually exclusive, matching the legacy
  // `densIR = mcForm || inlineBoundaryDerivations(...)`. The mc-recipe peels
  // and FOLDS the deterministic layers into the per-event recipe itself
  // ("mc-form last" in spirit — it internalises the closure), so it consumes
  // the EXPANDED body; only when it doesn't fire do we inline derived value
  // bindings transitively down to the boundary set (multi-hop b ← a ← theta,
  // the single IR-space closure — critique E). On every non-generative,
  // no-derived-param shape both are no-ops, so body === expandMeasure(name)
  // (the green-fixture snapshot).
  let body = expanded;
  let mc = false;
  try {
    const mcr = require('./mc-recipe.ts');
    const form = mcr.buildMcMarginalForm(expanded, ctx.bindings,
      (nm: any) => orchestrator.expandMeasure(nm, ctx));
    if (form) { body = _inlineMcForm(form, cut, ctx); mc = true; }
  } catch (e: any) {
    // A shape the MC form recognises but cannot score refuses with its reason.
    if (e && e.code === 'MC_UNSUPPORTED') throw e;
    /* otherwise mc-recipe is best-effort here; density owns the hard path */
  }
  if (!mc) {
    // Inline derived value bindings transitively down to the boundary set
    // (multi-hop b ← a ← theta) so a deterministic field-dependent param
    // (`Beta(phi*kappa, …)`) is expressed via the fed/observed atoms rather
    // than fed as an independent `shared` column materialised from the prior
    // (which decouples it from the point being scored — a silent wrong
    // number for `logdensityof(lawof(record(...)), point)` whose boundary
    // set is empty). With no derived value bindings this is a no-op, so
    // body === expandMeasure(name) for the green-fixture shapes.
    const scoped = deriv?.params?.length ? { ...ctx, lawBoundary: lawBoundary(deriv, ctx) } : ctx;
    body = shared.inlineBoundaryDerivations(expanded, cut, scoped, { valueLets: true });
    body = marginalSelector(body, inputs, scoped);
  }
  if (applied) body = _bindAppliedBoundaries(body, applied, mc, ctx);

  return { body, boundarySet, mc };
}

// A likelihood score inside another kernel is a value at the caller's point.
// Close the inner kernel before substituting the caller's fields. The public
// names can differ from both the boundary bindings and the linked module names.
function nestedLikelihoodScore(deriv: any, ctx: any): any {
  if (deriv.kind === 'logdensityof') {
    _refuseIfSingular(deriv.measureName, ctx);
    const measure = orchestrator.expandMeasure(deriv.measureName, ctx);
    return measure && { kind: 'call', op: 'logdensityof', args: [measure, deriv.obsIR], expandedLikelihood: true };
  }
  function score(term: any): any {
    const inner = _buildBody(term.bodyIR || term.bodyName, term, ctx);
    if (!inner || inner.mc) return null;
    const applied = Object.create(null);
    term.params.forEach((name: string, i: number) => {
      const field = term.paramKwargs[i];
      applied[name] = { kind: 'call', op: 'get_field',
        args: [deriv.pointIR, { kind: 'lit', value: field.slice(field.lastIndexOf('$') + 1) }] };
    });
    const body = _bindAppliedBoundaries(inner.body, applied, false, ctx);
    return { kind: 'call', op: 'logdensityof', args: [body, term.obsIR], expandedLikelihood: true };
  }
  if (!deriv.subs) return score(deriv);
  const terms = deriv.subs.map((sub: any) => score({ ...sub, kind: 'likelihood_density' }));
  if (terms.some((term: any) => !term)) return null;
  return terms.reduce((a: any, b: any) => ({ kind: 'call', op: 'add', args: [a, b] }));
}

// The MC form keeps the recipe in fields the ordinary inliner does not walk.
// Inline derived value bindings there down to the cut, as the closed-form
// branch does for its body, so a constant operand such as `a = pars.a` is fed
// through its boundary `pars` rather than read as an underived input.
function _inlineMcForm(form: any, cut: Set<string>, ctx: any): any {
  const { collectSelfRefs } = require('./ir-shared.ts');
  const inline = (ir: any, keep: Set<string>) =>
    (ir ? shared.inlineBoundaryDerivations(ir, keep, ctx) : ir);
  const walk = (node: any): any => {
    if (!node || node.kind !== 'call') return node;
    if (node.op === 'mcmarginal') {
      const out = { ...node };
      // The recipe names its retained and marginalised draws by kernel
      // parameter, which may coincide with a module binding of the same name.
      const keep = new Set([...cut, node.retainedRef, node.marginalRef]);
      const fields = ['inverseIR', 'ladjIR', 'marginalDistIR'];
      for (const k of fields) out[k] = inline(node[k], keep);
      const ext = new Set<string>();
      for (const k of fields) for (const r of collectSelfRefs(out[k])) ext.add(r);
      ext.delete(node.retainedRef);
      ext.delete(node.marginalRef);
      out.externalRefs = Array.from(ext);
      return out;
    }
    if (node.op === 'iid' && Array.isArray(node.args)) {
      return { ...node, args: [walk(node.args[0]), ...node.args.slice(1).map((a: any) => inline(a, cut))] };
    }
    return node;
  };
  return walk(form);
}

// Replace an applied kernel's boundary refs with the call's arguments, then
// assert that nothing in the scored tree still reads a boundary. Lift copies a
// kernel whose closure would leave such a read, such as a marginalized latent
// draw, so a failure here is an engine bug, never a model error.
function _bindAppliedBoundaries(body: any, applied: Record<string, any>, mc: boolean, ctx: any): any {
  const reads = new Map<string, boolean>();
  const readsBoundary = (name: string): boolean => {
    if (Object.prototype.hasOwnProperty.call(applied, name)) return true;
    if (reads.has(name)) return reads.get(name)!;
    reads.set(name, false);
    const binding = ctx?.bindings?.get(name);
    const deps = binding?.bodyDeps || binding?.deps || [];
    const result = deps.some(readsBoundary);
    reads.set(name, result);
    return result;
  };
  // Refs the kernel's body keeps. Argument IRs are not walked: they read the
  // caller's scope, where a like-named module binding is not the boundary.
  const kept = new Set<string>();
  // One structural pass over every field, not only IR children: by-name
  // annotations such as `massFrom` and `branches[i].ref` sit outside them.
  // A private walker also keeps the shared IR mappers' call sites monomorphic.
  const memo = new Map<any, any>();
  function bind(node: any, shadowed: Set<string>): any {
    if (!node || typeof node !== 'object' || ArrayBuffer.isView(node)) return node;
    if (shadowed.size) return substitute(node, shadowed);
    if (memo.has(node)) return memo.get(node);
    const result = substitute(node, shadowed);
    memo.set(node, result);
    return result;
  }
  const substitute = (node: any, shadowed: Set<string>): any => {
    if (node.kind === 'call' && node.op === 'let')
      return irWalk.mapLetChildren(node, shadowed, bind);
    if (Array.isArray(node)) {
      let out: any[] | null = null;
      for (let i = 0; i < node.length; i++) {
        const r = bind(node[i], shadowed);
        if (r !== node[i]) (out || (out = node.slice()))[i] = r;
      }
      return out || node;
    }
    if (node.kind === 'ref' && (node.ns === 'self' || node.ns === '%local') && !shadowed.has(node.name)) {
      if (Object.prototype.hasOwnProperty.call(applied, node.name)) return applied[node.name];
      kept.add(node.name);
      return node;
    }
    if (node.kind !== 'ref' && typeof node.ref === 'string') kept.add(node.ref);
    // This substitution also targets %local refs, so nested placeholder
    // parameters shadow the caller's placeholders as well as module inputs.
    const bound = node.kind === 'call' && (node.op === 'functionof' || node.op === 'kernelof')
      ? node.params : irWalk.identifierBoundParams(node);
    const inner = bound && node.body ? new Set([...shadowed, ...bound])
      : node.paramName && node.body ? new Set([...shadowed, node.paramName]) : shadowed;
    let out: any = null;
    for (const k in node) {
      if (k === 'loc' || k === 'massFrom') continue;
      const r = bind(node[k], k === 'body' ? inner : shadowed);
      if (r !== node[k]) (out || (out = { ...node }))[k] = r;
    }
    const result = out || node;
    // A normalizer whose named inner measure reads a boundary carries the
    // substituted inner, so a fallback mass is taken at the argument.
    if (node.massFrom?.ref && readsBoundary(node.massFrom.ref)) {
      return { ...result, massFrom: { ...node.massFrom, ir: result.args[0] } };
    }
    return result;
  };
  const bound = bind(body, new Set());
  const leak = mc ? 'a Monte Carlo marginal' : [...kept].find(readsBoundary);
  if (leak) {
    throw new Error(`internal: an applied kernel's boundary still reaches its scored body through ${leak}`);
  }
  return bound;
}

// The `jointchain` a derivation IS, or the one it WRAPS through mass-only
// layers — else null.
//
// `weighted(3.0, <chain>)` and an alias to one expand to the chain's own body
// under a scalar log shift, so the chain's step variates are the same fed cut.
// Reading that cut off `deriv.kind` alone misses it: the variates then surface
// as undeclared body self-refs, the lowering refuses the shape as not
// self-contained (`CLM_SUBSET_VIOLATION` naming the chain's first step
// variate), `derivationRefsValid` turns the refusal into a dropped derivation,
// and the density query fails with the flat "no derivation".
//
// Marginal chains keep their reduction through the same wrappers; `_reduce`
// adds the wrapper's constant log weight after evaluating the integral.
function _chainOf(deriv: any, ctx: any): any {
  let d = deriv;
  // A hop cap rather than a cycle set: `buildDerivations` already prunes a
  // cyclic derivation, so this only bounds a pathological wrapper tower.
  for (let hop = 0; d && hop < 8; hop++) {
    if (d.kind === 'jointchain') {
      return Array.isArray(d.steps) ? d : null;
    }
    // Only a CONSTANT mass layer is transparent. A per-atom weight (`weightIR`)
    // is a function of the variate, not a shift on the chain.
    if (d.kind === 'weighted' ? !!d.weightIR : d.kind !== 'alias') break;
    d = ctx && ctx.derivations ? ctx.derivations[d.from] : null;
  }
  return null;
}

// §04: a likelihood point names public inputs. Only the corresponding
// nodes are cut in the body, even when a label names another node.
function _boundaryName(deriv: any, label: string): string {
  const i = deriv?.paramKwargs?.indexOf(label) ?? -1;
  return i < 0 ? label : deriv.params?.[i] ?? label;
}

// The fed-boundary names for a derivation, by kind.
function _boundarySet(deriv: any, ctx: any): Set<string> {
  const s = new Set<string>();
  if (!deriv) return s;
  if ((deriv.kind === 'bayesupdate' || deriv.kind === 'likelihood_density')
      && Array.isArray(deriv.paramKwargs)) {
    for (const [i, label] of deriv.paramKwargs.entries()) s.add(deriv.params?.[i] ?? label);
  } else if (_chainOf(deriv, ctx)) {
    // Prior step variates: the base var (+ its record fields) and every
    // non-final kernel step's variate are integration variables the kernel
    // bodies splat over. The 2-step kchain rewires its hole to the base
    // BINDING ref, so include that too.
    const chain = _chainOf(deriv, ctx);
    const base = chain.steps[0];
    if (base) {
      if (base.ref != null) s.add(base.ref);
      s.add(base.var);
      if (Array.isArray(base.baseFields)) for (const f of base.baseFields) s.add(f);
    }
    for (let i = 1; i < chain.steps.length; i++) s.add(chain.steps[i].var);
  }
  return s;
}

// A finite latent can be summed exactly even when the child is not
// Gaussian. Aliases of the same coordinate share one atom and one mass.
function enumerateMarginal(body: any, latents: string[], ctx: any,
                           keyOf: (name: string) => string, law: (name: string) => any) {
  if (!latents.length || body.kind !== 'call' || !builtins.DISTRIBUTIONS.has(body.op)) return null;
  const lg = require('./linear-gaussian.ts');
  let terms: any[] = [{ env: {}, logw: 0 }];
  const enumerated = new Map<string, string>();
  for (const name of latents) {
    const identity = keyOf(name);
    const previous = enumerated.get(identity);
    if (previous) {
      terms = terms.map(term => ({ ...term, env: { ...term.env, [name]: term.env[previous] } }));
      continue;
    }
    enumerated.set(identity, name);
    const support = lg.enumerateFiniteMeasure(law(name), ctx);
    if (!support || support.refuse || terms.length * support.atoms.length > 256) return null;
    terms = terms.flatMap(term => support.atoms.map((atom: number, i: number) => ({
      env: { ...term.env, [name]: atom }, logw: term.logw + support.logMass[i],
    })));
  }
  const fixed: any = {};
  for (const name of orchestrator.collectSelfRefs(body)) {
    if (latents.includes(name)) continue;
    const b = ctx.bindings.get(name);
    if (!b || b.phase !== 'fixed') return null;
    fixed[name] = orchestrator.resolveIRToValue(b.ir, ctx.bindings, ctx.fixedValues);
  }
  return { method: 'analytic-enumeration', body, terms: terms.filter(term => term.logw !== -Infinity), fixed };
}

// A product of marginal densities is valid only for disjoint draw graphs.
// Inspect the whole ancestry: a shared draw can be hidden behind either field.
function independentDraws(fields: any[], ctx: any): boolean {
  const draws = new Set<string>();
  for (const { source } of fields) {
    if (ctx.bindings.get(source)?.type !== 'draw') return false;
    const pending = new Set<string>([source]);
    for (const name of pending) {
      const b = ctx.bindings.get(name);
      if (!b?.ir) return false;
      if (b.type === 'draw') {
        if (draws.has(name)) return false;
        draws.add(name);
      }
      for (const ref of orchestrator.collectSelfRefs(b.ir)) pending.add(ref);
    }
  }
  return true;
}

// reduce: a marginalisation reduction lives on the node so consumers stop
// re-deriving it from isChain/naryKchain (and H10's samples[0] collapse goes
// away as a side effect of declaring it here). `over` names the prior measure
// integrated out (steps[0].ref for a 2-step kchain; the retained history for
// N-ary, reconstructed from steps by the consumer). bayesupdate is NOT a
// marginal reduce — it reweights prior atoms; its per-event MC marginal (when
// the likelihood is generative) rides mcmarginal inside body.
//
// §06 requires a closed form, finite discrete enumeration, or a static error.
// Give each fed chain boundary its actual prior law in a local context, then
// reuse the Gaussian recognizer. No sampling state enters the density result.
function _reduce(deriv: any, body: any, ctx: any, opts: any): any {
  const chain = _chainOf(deriv, ctx);
  if (chain && chain.marginalize) {
    deriv = chain;
    let logShift = 0;
    while (body && body.op === 'logweighted' && body.args?.length === 2) {
      const weight = orchestrator.resolveIRToValue(body.args[0], ctx.bindings, ctx.fixedValues);
      if (typeof weight !== 'number') break;
      logShift += weight;
      body = body.args[1];
    }
    const base = deriv.steps[0];
    const bindings = new Map<string, any>(ctx.bindings);
    const derivations = Object.assign({}, ctx.derivations);
    const local = { ...ctx, bindings, derivations };
    const latents: string[] = [];
    const identities = new Map<string, string>();
    const massIdentities = new Set<string>();
    const add = (name: string, law: any, identity = name) => {
      let shift = 0;
      while (law?.op === 'logweighted' && law.args?.length === 2) {
        const weight = orchestrator.resolveIRToValue(law.args[0], ctx.bindings, ctx.fixedValues);
        if (typeof weight !== 'number') break;
        shift += weight;
        law = law.args[1];
      }
      if (!massIdentities.has(identity)) logShift += shift;
      massIdentities.add(identity);
      // A reified deterministic value is a zero-noise node in the copied DAG.
      if (law && !_isMeasureNode(law)) law = { kind: 'call', op: 'Dirac', args: [law] };
      bindings.set(name, { name, phase: 'stochastic', ir: law });
      derivations[name] = { kind: 'sample', distIR: law };
      latents.push(name);
      identities.set(name, identity);
    };
    const history = _marginalHistoryBody(deriv, ctx);
    if (history && history.args) {
      history.args.forEach((law: any, i: number) => add(deriv.steps[i].var, law));
    } else if (deriv.steps.length === 2) {
      const law = orchestrator.expandMeasure(base.ref, ctx);
      if (law && law.fields) {
        const keys = _componentKeys(law, base.ref, ctx);
        law.fields.forEach((field: any, i: number) => {
          const key = keys && keys[i];
          add(field.name, field.value, key ? _aliasChain(key, ctx, true).root : field.name);
        });
      } else if (law?.op === 'joint' && law.args) {
        const keys = _componentKeys(law, base.ref, ctx);
        const names = law.args.map((_law: any, i: number) => '%chain:' + base.ref + ':' + i);
        law.args.forEach((part: any, i: number) => add(names[i], part,
          keys?.[i] ? _aliasChain(keys[i], ctx, true).root : names[i]));
        body = irWalk.mapIR(body, (ir: any) => ir?.kind === 'ref'
          && ir.ns === 'self' && ir.name === base.ref
          ? { kind: 'call', op: 'vector', args: names.map((name: string) => ({ kind: 'ref', ns: 'self', name })) }
          : ir);
      } else add(base.ref, law);
    }
    const blocked = new Set<string>(Object.keys(opts?.boundaries || {}));
    for (const name of opts?.freeInputs || []) blocked.add(name);
    const lg = require('./linear-gaussian.ts');
    const g = latents.length ? lg.normalMarginal(body, latents, local,
      blocked, { keyOf: (name: string) => identities.get(name)
        || _aliasChain(name, ctx, true).root }) : { method: 'refuse', reason: 'unsupported chain history' };
    const common = { kind: 'marginal', over: base.ref, marginalize: latents,
      chain: true, logShift };
    if (g.method !== 'refuse') return { ...common, ...g };

    const exact = !blocked.size && enumerateMarginal(body, latents, local,
      name => identities.get(name)!, name => derivations[name].distIR);
    if (exact) return { ...common, ...exact };
    return { ...common, ...g };
  }
  return null;
}

// Structural boundary inputs declared by the derivation kind, independent of
// whether they surface as body self-refs. The named record-kernel case threads
// its params as `%local` (so collectSelfRefs can't see them) yet the prior and
// its fields must still be declared so feedInputs materialises them and the
// marginal knows what to integrate over. Retained record-chain densities can
// instead supply these fields from the observed value (see _enumerateInputs).
function _structuralBoundaries(deriv: any, ctx: any): any[] {
  const out: any[] = [];
  if (!deriv) return out;
  const push = (name: any, from: any, field?: any) => {
    const src: any = { kind: 'boundary', from };
    if (field != null) src.field = field;
    out.push({ name, source: src });
  };
  if (deriv.kind === 'bayesupdate' && Array.isArray(deriv.paramKwargs)) {
    // §06: read every prior field by its public label and bind only its
    // own body node. Binding both names would overwrite a swapped input.
    for (const [i, label] of deriv.paramKwargs.entries()) {
      push(deriv.params?.[i] ?? label, deriv.from, label);
    }
  } else if (_chainOf(deriv, ctx)) {
    const chain = _chainOf(deriv, ctx);
    const base = chain.steps[0];
    if (base && base.ref != null) {
      push(base.ref, base.ref);                  // the prior measure itself
      if (Array.isArray(base.baseFields)) {
        for (const f of base.baseFields) push(f, base.ref, f);
      }
    }
    // Intermediate step variates are history columns; their precise `from`
    // (the materialised retained history) is reconstructed by the Phase-3
    // consumer — declare them against base.ref as a best-effort anchor.
    for (let i = 1; i < chain.steps.length - 1; i++) {
      const v = chain.steps[i].var;
      if (v != null) push(v, base && base.ref != null ? base.ref : null, v);
    }
  }
  return out;
}

// ── input enumeration + classification ────────────────────────────────────
//
// Every self-ref in body that is not a callable (resolved by name) becomes a
// declared input. The classification mirrors prepareDensityRefs (the function
// feedInputs replaces): fixed-phase → fixed; a fed boundary → boundary;
// otherwise a measure ref → shared (today's getMeasure path, now explicit).
function _enumerateInputs(body: any, deriv: any, boundarySet: Set<string>, ctx: any, opts?: any): { inputs: any[]; missing: string[] } {
  const bindings = ctx && ctx.bindings;
  const fixedValues = ctx && ctx.fixedValues;
  const inputs: any[] = [];
  const seen = new Set<string>();
  const missing: string[] = [];
  const priorFrom = _priorFrom(deriv, ctx);
  // Refs the BODY satisfies from its own observed value (see the exclusion
  // below). Read off the lowered body rather than off `deriv.kind`: a
  // markovchain density can be inlined into any enclosing measure — a record
  // law, a likelihood kernel, an alias, which `x ~ markovchain(…)` already
  // introduces — and then the enclosing kind is not 'markovchain'. Each
  // producer declares its own names on the node it emits (markovchain.densityIR
  // is the only one today), so this never has to guess from a name convention
  // that other kinds also use.
  const selfThreaded = new Set<string>();
  const visited = new Set<object>();
  function collectSelfThreaded(node: any): void {
    if (!node || visited.has(node)) return;
    visited.add(node);
    if (Array.isArray(node.selfThreaded)) {
      for (const name of node.selfThreaded) selfThreaded.add(name);
    }
    irWalk.forEachIRChild(node, collectSelfThreaded);
  }
  collectSelfThreaded(body);
  const bodyRefs = orchestrator.collectSelfRefs(body);
  const chain = opts?.density ? _chainOf(deriv, ctx) : null;
  const base = chain && !chain.marginalize ? chain.steps[0] : null;
  const observedRecordBase = base?.baseFields?.length > 0
    && base.baseFields.every((name: string) => selfThreaded.has(name))
    && !bodyRefs.has(base.ref) ? base.ref : null;

  const add = (name: string, source: any) => {
    if (seen.has(name)) return;
    seen.add(name);
    inputs.push({ name, ns: 'self', source, shape: describeInputShape(source, name, ctx) });
  };

  // 0. Explicit boundaries + free inputs (the viewer kernel/profile plot —
  //    spec §04 functionof boundary inputs). The caller supplies VALUES for
  //    named kernel inputs (fed via the ONE feedInputs contract,
  //    source.kind:'explicit', replacing the legacy viewer bake)
  //    and names a FREE input — the profile sweep axis — declared but left
  //    UNFED so the worker varies it per grid point. Added FIRST so a
  //    same-named body self-ref is already `seen` and not re-classified as
  //    shared/missing.
  const explicit = opts && opts.boundaries;
  if (explicit) {
    for (const nm in explicit) {
      if (Object.prototype.hasOwnProperty.call(explicit, nm)) {
        add(_boundaryName(deriv, nm), { kind: 'explicit', value: explicit[nm] });
      }
    }
  }
  if (opts && Array.isArray(opts.freeInputs)) {
    for (const nm of opts.freeInputs) add(nm, { kind: 'free' });
  }

  // 1. Declared structural boundaries (independent of body self-refs).
  for (const sb of _structuralBoundaries(deriv, ctx)) {
    if (opts?.density && selfThreaded.has(sb.name)) continue;
    // A retained record chain already scores its base fields at the observed
    // point. Feeding the unused aggregate would draw its prior, which need
    // not be normalizable. Marginal chains still need their integration input.
    if (sb.name === observedRecordBase) continue;
    add(sb.name, sb.source);
  }

  // 2. Remaining body self-refs: classify fixed / shared (the explicit
  //    surviving getMeasure path) / boundary, mirroring prepareDensityRefs.
  bodyRefs.forEach((n: string) => {
    if (seen.has(n)) return;
    const b = bindings && bindings.get ? bindings.get(n) : null;
    // Callable refs (fn / functionof / kernelof / bijection) resolve by name
    // at dispatch — they are NOT fed inputs and are excluded from the ⊆ set.
    if (shared.isFunctionLikeBinding(b)) return;
    // A markovchain's `s{j}` names its own PRECEDING TRAJECTORY POSITION, not
    // an outside measure: §06 makes step j's conditioning state the observed
    // element x_j, which `walkJointFieldsOrPositional` threads into the
    // overlay as it consumes the value. There is nothing to feed, so — like a
    // callable ref — it is excluded from the ⊆ set rather than declared.
    if (selfThreaded.has(n)) return;

    if (fixedValues && fixedValues.has(n)) {
      add(n, { kind: 'fixed', ref: n });
    } else if (boundarySet.has(n)) {
      add(n, { kind: 'boundary', from: priorFrom, field: n });
    } else if (b) {
      add(n, { kind: 'shared', ref: n });
    } else if (priorFrom != null && !builtins.ALL_KNOWN.has(n)) {
      // A synthetic prior-variate (s0 / __jc$j) the chain feeds.
      add(n, { kind: 'boundary', from: priorFrom, field: n });
    } else if (builtins.ALL_KNOWN.has(n)) {
      // A BUILT-IN name riding as a `self` ref (engine IR keeps builtins in
      // ref form — the §11 export divergence): `broadcast(Normal, …)` heads,
      // kernel constructors. Resolved BY NAME at dispatch (worker REGISTRY /
      // walker tables), never fed — excluded from the ⊆ set exactly like
      // callable bindings. Checked AFTER the bindings branch so a user
      // binding that shadows a builtin (spec §04) still classifies as
      // shared/boundary.
    } else {
      missing.push(n);     // names nothing we can feed — a real ⊆ gap.
    }
  });
  return { inputs, missing };
}

// The caller measure a derivation's boundaries are fed from.
function _priorFrom(deriv: any, ctx: any): string | null {
  if (!deriv) return null;
  if (deriv.kind === 'bayesupdate') return deriv.from || null;
  const chain = _chainOf(deriv, ctx);
  if (chain) {
    const base = chain.steps[0];
    return (base && base.ref != null) ? base.ref : null;
  }
  return null;
}

// A sum needs the marginal of each operand before it combines their
// densities against a common reference. Reuse the recognised scalar
// moments and enumeration masses in the ordinary density walker.
function scalarMarginalIR(g: any): any {
  if (!g || g.labels) return null;
  const blocks = g.mixture ?? [g];
  if (blocks.some((b: any) => b.meanIn || b.mean.length !== 1)) return null;
  const lit = (value: number) => ({ kind: 'lit', value, numType: 'real' });
  const branches = blocks.map((b: any) => ({
    kind: 'call', op: 'Normal', args: [lit(b.mean[0]), lit(Math.sqrt(b.cov[0][0]))],
  }));
  return g.mixture ? { kind: 'call', op: 'select', branches,
    logweights: blocks.map((b: any) => lit(b.logw)) } : branches[0];
}

/** §04. Expansion erases lawof, but mapping or reweighting its result
 * still integrates the ancestors of that law. Follow measure operands
 * only, leaving the enclosing operations' value parameters free. */
function wrappedMarginals(raw: any, ctx: any, opts: any) {
  const { argSignature } = require('./lift.ts');
  const pending = [raw?.op === 'lawof' ? raw.args[0] : raw];
  const seen = new Set<string>();
  const laws = [];
  let sum = false;
  while (pending.length) {
    let node = pending.pop();
    let name;
    while (node?.kind === 'ref' && node.ns === 'self' && !seen.has(node.name)) {
      name = node.name;
      seen.add(name);
      node = ctx.bindings?.get(name)?.ir;
    }
    if (node?.kind !== 'call') continue;
    if (node.op === 'lawof') {
      laws.push({ name, node });
      continue;
    }
    if (node.op === 'superpose') sum = true;
    if (node.op === 'joint') node.fields?.forEach((f: any) => pending.push(f.value));
    const sig = argSignature(node.op, node.args?.length ?? 0);
    node.args?.forEach((arg: any, i: number) => {
      if (sig?.[i] === 'measure') pending.push(arg);
    });
  }
  const reductions: any[] = [];
  let derivations;
  if (raw?.op === 'lawof' && !sum) return { reductions, derivations };
  for (const { name, node } of laws) {
    const law = lowerMeasure(name ?? node, ctx, { ...opts, derivation: undefined });
    if (!law) continue;
    // A reified draw from a normalized sum may already be closed.
    const distIR = name && opts?.density && (law.reduce
      ? sum && scalarMarginalIR(law.reduce.gaussian)
      : !law.inputs.length && !law.factors && !law.repeated && law.body);
    if (distIR) {
      // Substitute at the law binding only. A neighbouring constructor
      // may still read the very same ancestor as a free parameter.
      derivations ??= { ...ctx.derivations };
      derivations[name] = { kind: 'sample', distIR };
    } else if (law.reduce?.marginalize) reductions.push(law.reduce);
  }
  return { reductions, derivations };
}

// §04: a draw at a point can itself expose an otherwise hidden ancestor.
// In a reified record the observed value then supplies its sibling factors.
// A kernel application alone still conditions on that ancestor.
function reifyPoints(body: any, ctx: any, hidden: (name: string) => boolean): any {
  const point = (ir: any) => ir?.op === 'Dirac' ? ir.kwargs?.value ?? ir.args?.[0] : null;
  if (body?.op === 'joint' && body.fields) {
    const seen = new Set(body.fields.map((f: any) => f.source));
    const aliases = new Map<string, string>();
    const fields = body.fields.map((f: any) => {
      const v = point(f.value);
      if (v?.ns !== 'self' || seen.has(v.name) || !hidden(v.name)) return f;
      const law = orchestrator.expandMeasure(v.name, ctx);
      if (!law || !f.source) return f;
      seen.add(v.name);
      aliases.set(f.source, v.name);
      return { ...f, value: law, source: v.name };
    });
    // Siblings may refer to either the input or the draw of its point mass.
    return !aliases.size ? body : irWalk.mapIRScoped({ ...body, fields }, (node: any, shadowed: Set<string>) =>
      node?.ns === 'self' && aliases.has(node.name) && !shadowed.has(node.name)
        ? { ...node, name: aliases.get(node.name) } : node);
  }
  const value = point(body);
  if (!value) return body;
  const refs = [...orchestrator.collectSelfRefs(value)].filter(hidden);
  if (refs.length !== 1) return body;
  const [name] = refs;
  const law = orchestrator.expandMeasure(name, ctx);
  if (!law) return body;
  if (value.ns === 'self') return law;
  const fn = { kind:'call', op:'functionof', params:[name],
    body: irWalk.mapIRScoped(value, (n: any, shadowed: Set<string>) =>
      n?.ns === 'self' && n.name === name && !shadowed.has(name) ? { ...n, ns:'%local' } : n) };
  const bijection = require('./derivations.ts').derivedBijection(fn);
  if (!bijection || require('./typeinfer.ts').mapDomainError(fn, () => law, (id: string) => ctx.bindings.get(id)?.ir)) return body;
  return { kind:'call', op:'pushfwd', args:[fn, law], bijection };
}

// ── the pass ──────────────────────────────────────────────────────────────

/**
 * Lower a measure (by binding name or by IR) to its canonical clm node.
 * `ctx` is the materialiser/derivation context — { derivations, bindings,
 * fixedValues }. `opts.derivation` overrides the derivation lookup (for a
 * by-IR call). Returns null when the input doesn't expand to a measure.
 */
function lowerMeasure(input: any, ctx: any, opts?: any): any {
  const deriv = (opts && opts.derivation)
    || (typeof input === 'string' && ctx && ctx.derivations ? ctx.derivations[input] : null);
  // Check singular dependence within one reified law before inlining erases
  // its draw identities. Product components have separate law scopes.
  _refuseIfSingular(input, ctx);
  const built = _buildBody(input, deriv, ctx, opts);
  if (!built) return null;
  let { body, boundarySet, mc } = built;
  let reduce = _reduce(deriv, body, ctx, opts);
  let { inputs, missing } = _enumerateInputs(body, deriv, boundarySet, ctx, opts);

  // Only a law absorbs stochastic ancestors. A constructor's free parameters
  // remain inputs, including when another product component absorbs that draw.
  const root = typeof input === 'string'
    ? ctx.bindings?.get(_aliasChain(input, ctx, true).root) : null;
  let raw = typeof input === 'string' ? ctx.bindings?.get(input)?.ir : input;
  const seen = new Set<string>();
  while (raw?.kind === 'ref' && raw.ns === 'self' && !seen.has(raw.name)) {
    seen.add(raw.name);
    raw = ctx.bindings?.get(raw.name)?.ir;
  }
  const appliedLaw = ctx.bindings?.get(input)?.appliedLaw;
  // A point at a hidden draw is still random given the kernel's inputs.
  // Only an actual parameter of the current application is held fixed.
  const supplied = new Set<string>();
  function collectInputs(node: any) {
    if (node.kernelInput) for (const ref of orchestrator.collectSelfRefs(node)) supplied.add(ref);
  }
  const points: any[] = [];
  if (appliedLaw) irWalk.walkIR(body, (node: any) => {
    collectInputs(node);
    if (node.op === 'Dirac') points.push(node);
  });
  const hidden = (name: string) => !supplied.has(name) && ctx.bindings.get(name)?.type === 'draw';
  const reified = raw?.op === 'lawof' && points.every(point =>
    [...orchestrator.collectSelfRefs(point)].some(hidden));
  const initialBody = body;
  if (reified && !reduce && !mc && inputs.some((i: any) => i.source.kind === 'shared')) {
    const expanded = reifyPoints(body, ctx, hidden);
    if (expanded !== body) {
      body = shared.inlineBoundaryDerivations(expanded, boundarySet, ctx, { valueLets: true });
      ({ inputs, missing } = _enumerateInputs(body, deriv, boundarySet, ctx, opts));
    }
  }
  // A structural projection retains its source law's marginalization scope.
  // Its record/alias derivation contains only the selected draw references.
  let projectionBase = raw?.op === 'pushfwd' && ['record', 'alias'].includes(deriv?.kind)
    ? raw.args?.[1] : null;
  const projectionSeen = new Set<string>();
  while (projectionBase?.kind === 'ref' && projectionBase.ns === 'self'
      && !projectionSeen.has(projectionBase.name)) {
    projectionSeen.add(projectionBase.name);
    projectionBase = ctx.bindings?.get(projectionBase.name)?.ir;
  }
  const absorbs = raw?.op === 'lawof' || projectionBase?.op === 'lawof'
    || ['lawof', 'draw', 'record', 'array'].includes(root?.type);
  const sharedDraw = (i: any) => i.source.kind === 'shared'
    && _isStochastic(ctx.bindings?.get(i.source.ref));
  const { reductions: inherited, derivations } = (!absorbs || raw?.op === 'lawof')
      && inputs.some(sharedDraw) && !reduce && !projectionBase
    ? wrappedMarginals(raw, ctx, opts) : { reductions: [], derivations: null };
  if (derivations) {
    const closed = _buildBody(input, deriv, { ...ctx, derivations }, opts);
    if (!closed) return null;
    ({ body, boundarySet, mc } = closed);
    ({ inputs, missing } = _enumerateInputs(body, deriv, boundarySet, ctx, opts));
  }
  const stochastic = inputs.filter(sharedDraw);
  // Keep the source's reason when it cannot be integrated. Otherwise try
  // the exact reduction on the transformed body (e.g. an affine image).
  reduce ??= inherited.find(r => r.method === 'refuse') ?? null;
  // Reifying a hidden point can expose inputs of its parent law.
  if (appliedLaw && initialBody !== body) irWalk.walkIR(body, collectInputs);
  const absorbed = (i: any) => !supplied.has(i.source.ref) && (absorbs
    || inherited.some(r => r.marginalize.includes(i.source.ref))
    || ctx.bindings?.get(i.source.ref)?.absorbedByLaw);
  const free = stochastic.filter((i: any) => !absorbed(i));
  const iidBase = _iidBase(input, ctx);
  let repeated: any = null;
  // iid(lawof(x), n) makes independent copies of the marginal. A law
  // around iid(D(theta), n) draws theta once for the entire product.
  if (iidBase && !ctx.bindings.get(iidBase)?.absorbedByLaw) {
    const { derivation: _, ...childOpts } = opts || {};
    const inner = lowerMeasure(iidBase, ctx, childOpts);
    if (inner && (inner.reduce || inner.factors || inner.repeated)) {
      const iid = ctx.derivations[_aliasChain(input, ctx).root];
      repeated = { node: inner, dims: iid.dims };
    }
  }
  let factors: any[] | null = null;
  if (free.length > 0 && free.length < stochastic.length) {
    // Marginalize each product component in its own scope. A whole-body
    // Gaussian reduction would also integrate the other component's free input.
    const parts = raw?.op === 'joint' ? _jointComponents(input, ctx) : null;
    if (parts) {
      const { derivation: _, ...childOpts } = opts || {};
      let offset = 0;
      factors = parts.map(part => {
        const type = ctx.bindings?.get(part.binding)?.inferredType;
        const domain = type?.kind === 'measure' ? type.domain : type;
        const size = domain?.kind === 'scalar' ? 1
          : domain?.kind === 'array' && domain.rank === 1 ? domain.shape?.[0] : null;
        const selection = body.fields ? { field: part.label }
          : Number.isInteger(size) ? { offset, size, scalar: domain.kind === 'scalar' } : null;
        offset += size || 0;
        const node = lowerMeasure(part.binding, ctx, childOpts);
        return selection && node ? { selection, node } : null;
      });
      if (factors.some(factor => !factor)) factors = null;
    }
  }
  // A bayesupdate's likelihood is not reduced here, except for a caller that
  // scores it at points and names the prior latents the marginal is conditioned
  // on (`opts.inputMarginal`, from the MCMC scorer).
  if (!repeated && !factors && !reduce
      && (!deriv || deriv.kind !== 'bayesupdate' || opts?.inputMarginal)
      && (_isMeasureNode(body) || _isRecordOfMeasures(body) || (opts?.density && inherited.length > 0))) {
    const latents = stochastic.filter(absorbed);
    if (latents.length > 0) {
      const over = latents.map((i: any) => i.source.ref);
      // An ancestor that is itself one of the record's FIELDS is not
      // integrated out: the density walker threads that field's observed
      // value into the overlay by name/source (the hierarchical record law
      // p(a)·p(b|a)), making the per-atom scores constant and the reduction a
      // no-op. Only genuinely unexposed ancestors need a marginal.
      // §06 joint merges record components, so the fields of a record law
      // inside a positional joint are observed too.
      const exposed = new Set<string>();
      const expose = (node: any) => {
        if (node?.kind !== 'call') return;
        // A weight or a support restriction keeps the variate.
        if (node.op === 'weighted' || node.op === 'logweighted') return expose(node.args?.[1]);
        if (node.op === 'normalize' || node.op === 'truncate') return expose(node.args?.[0]);
        if (node.op !== 'joint' && node.op !== 'record') return;
        for (const f of (node.fields || [])) {
          // A field label does not bind a variable (§04).
          if (f.source != null) exposed.add(f.source);
          if (f.threadAs != null) exposed.add(f.threadAs);
        }
        if (!node.fields) (node.args || []).forEach(expose);
      };
      expose(body);
      const given = new Set<string>(opts?.inputMarginal?.scalars || []);
      const marg = over.filter((nm: string) => !exposed.has(nm) && !given.has(nm));
      // An mc-form body carries an `mcmarginal` recipe the worker integrates
      // in-batch (buildMcMarginalForm) — one of the THREE MC density sites this
      // wave leaves alone (the others: the bayesupdate/mc-generative routing
      // that consumes the same form, and `_reduce`'s own kchain/jointchain
      // marginal, which averages sampled prior atoms). All three are tracked in
      // flatppl-dev/TODO-flatppl-js.md; this branch keeps their reduction
      // untouched.
      if (opts?.inputMarginal && (marg.length === 0 || mc)) {
        // A scored likelihood with nothing of its own to integrate out, or one
        // an MC recipe already covers, keeps the unreduced body.
      } else if (marg.length === 0 || mc) {
        reduce = { kind: 'marginal', method: 'logsumexp-logN', over };
      } else {
        // Inputs the CALLER feeds instead of the model's own value: an explicit
        // boundary (the viewer's kernel/profile route) or the free profile axis.
        // The closed form reads constants out of bindings/fixedValues, so a
        // marginal that depends on one of these must refuse rather than answer
        // from the un-substituted value — the recogniser owns that check because
        // it is the one that knows which names the moments were built from.
        // A fed number, or a record of numbers, enters the closed form as an
        // input with its value (linear-gaussian.ts). Any other fed value, and a
        // free profile axis, still refuses: the closed form cannot see it.
        const substituted = new Set<string>();
        const lgInputs: any = { scalars: new Set<string>(), fields: new Map<string, Set<string>>(), values: {} };
        const feed = (name: string, value: any) => {
          if (typeof value === 'number' && Number.isFinite(value)) {
            lgInputs.scalars.add(name);
            lgInputs.values[name] = value;
            return true;
          }
          const plain = value !== null && typeof value === 'object' && !Array.isArray(value)
            && !ArrayBuffer.isView(value) && Object.getPrototypeOf(value) === Object.prototype;
          const keys = plain ? Object.keys(value) : [];
          if (!plain || keys.length === 0 || !keys.every(k => typeof value[k] === 'number' && Number.isFinite(value[k]))) {
            return false;
          }
          lgInputs.fields.set(name, new Set(keys));
          for (const k of keys) lgInputs.values[name + '.' + k] = value[k];
          return true;
        };
        for (const inp of inputs) {
          if (inp.source.kind !== 'explicit' && inp.source.kind !== 'free') continue;
          if (inp.source.kind === 'explicit' && feed(inp.name, inp.source.value)) {
            if (inp.source.localAlias) feed(inp.source.localAlias, inp.source.value);
            continue;
          }
          substituted.add(inp.name);
          if (inp.source.localAlias) substituted.add(inp.source.localAlias);
        }
        // The caller of a likelihood scorer (MCMC) names the prior latents the
        // marginal is conditioned on; their values arrive per point.
        for (const nm of opts?.inputMarginal?.scalars || []) lgInputs.scalars.add(nm);
        for (const nm in opts?.inputMarginal?.fields || {}) {
          lgInputs.fields.set(nm, new Set(opts.inputMarginal.fields[nm]));
        }
        for (const inp of free) substituted.add(inp.source.ref);
        const lg = require('./linear-gaussian.ts');
        const identity = {
          keyOf: (nm: string) => _aliasChain(nm, ctx, true).root,
          componentKeys: _componentKeys(body, input, ctx),
          children: (name: string) => _jointComponents(name, ctx),
          reified,
        };
        if (deriv?.params?.length) lgInputs.lawBoundary = lawBoundary(deriv, ctx);
        let law = body, logShift = 0;
        // An observation check depends only on the point and the kernel
        // inputs. Keep it outside the integral, with the other log shifts.
        const checks = [];
        while (law.op === 'logweighted') {
          const weight = law.args[0];
          if (weight?.observationCheck) checks.push(weight);
          else if (weight?.kind === 'lit' && !weight.kernelInput && Number.isFinite(weight.value)) {
            logShift += weight.value;
          } else break;
          law = law.args[1];
        }
        let marginal = lg.normalMarginal(law, marg, ctx, substituted, identity, lgInputs);
        if (marginal.method === 'refuse') {
          const product = productFactors(law, ctx);
          if (product !== law) {
            marginal = lg.normalMarginal(product, marg, ctx, substituted, identity, lgInputs);
          } else if (law.op === 'broadcast' && marg.length === 1 && !logShift) {
            // A fixed iid input gives each output cell a fresh ancestor.
            const name = marg[0];
            const d = ctx.derivations[_aliasChain(name, ctx).root];
            const [head, ...args] = law.args;
            const scalar = (x: any) => x.kind === 'lit' || (x.ns === 'self' && x.name === name);
            if (d?.kind === 'iid' && ctx.bindings.get(d.from)?.phase === 'fixed'
                && builtins.DISTRIBUTIONS.has(head.name)
                && [...args, ...Object.values(law.kwargs || {})].every(scalar)) {
              const cell = { kind: 'call', op: head.name, args, kwargs: law.kwargs };
              const local = { ...ctx, derivations: { ...ctx.derivations, [name]: ctx.derivations[d.from] } };
              const result = lg.normalMarginal(cell, marg, local, substituted, identity, lgInputs);
              if (result.gaussian) {
                repeated = { dims: d.dims, node: { body: cell, inputs, reduce: { kind: 'marginal', ...result } } };
              }
            }
          }
        }
        if (marginal.method === 'refuse' && !substituted.size && !lgInputs.scalars.size
            && !lgInputs.fields.size && !deriv?.params?.length && !opts?.inputMarginal) {
          marginal = enumerateMarginal(law, marg, ctx, identity.keyOf,
            name => orchestrator.expandMeasure(name, ctx)) ?? marginal;
          // §04 reifies the whole draw. This is the same predictive
          // integral as evidence for one parameter, with no supplied
          // inputs or further hidden ancestors.
          if (marginal.method === 'refuse' && marg.length === 1 && stochastic.length === 1
              && (law.op === 'broadcast' || law.op === 'iid' || law.bijection?.registryName === 'affine')
              && ctx.bindings.get(marg[0])?.inferredType?.kind === 'scalar') {
            const prior = orchestrator.expandMeasure(marg[0], ctx);
            if (prior && [...orchestrator.collectSelfRefs(prior)].every(n => ctx.bindings.get(n)?.phase === 'fixed')) {
              marginal = { method: 'scalar-predictive', prior, law };
            }
          }
        }
        if (checks.length) marginal.checks = checks;
        if (logShift) marginal.logShift = logShift;
        // Name the enclosing operation as written, before expansion
        // turns weights and normalization into the same log shift.
        if (marginal.method === 'refuse' && inherited.length && body.op === 'logweighted' && raw?.op) {
          marginal.reason = "the marginal cannot be computed through '" + raw.op + "'";
        }
        if (marginal.method === 'refuse' && raw?.op === 'lawof' && !appliedLaw
            && !opts?.inputMarginal && body.op === 'joint' && body.fields?.length > 1
            && independentDraws(body.fields, ctx)) {
          const { derivation: _, ...childOpts } = opts || {};
          const parts = body.fields.map((field: any) => ({
            selection: { field: field.name }, node: lowerMeasure(field.source, ctx, childOpts),
          }));
          if (parts.every((p: any) => p.node && p.node.reduce?.method !== 'refuse')) factors = parts;
        }
        if (!factors && !repeated) reduce = { kind: 'marginal', over, marginalize: marg, ...marginal };
      }
    }
  }

  // ⊆ invariant (Phase 6: THROW). With prereq D landed, collectSelfRefs
  // descends .bijection, so a non-empty `missing` is a REAL gap: a body
  // self-ref no declared input covers. Feeding such a body would fall back to
  // module-graph getMeasure resolution of the like-named binding — exactly the
  // boundary-conflation class the audit (§3) traced through ~10 operators.
  // Loud HERE, at the lowering on the main thread (plan critique F — the
  // worker cannot distinguish a shared ref from an unfed boundary), where
  // every caller (materialiser pipeline, viewer plot routing) already catches
  // and degrades per-target.
  if (missing.length > 0) {
    const label = typeof input === 'string' ? input : (deriv && deriv.kind) || '<ir>';
    const err: any = new Error('clm.lowerMeasure(' + label + '): body self-refs not covered '
      + 'by declared inputs: ' + JSON.stringify(missing)
      + ' — the lowering is not self-contained (⊆ invariant, audit §3); '
      + 'feeding it would re-materialise like-named module bindings');
    // Structured marker: the cascade-prune (derivationRefsValid) treats the
    // ⊆ violation as the authoritative not-plottable verdict, while every
    // OTHER lowering throw falls back to the legacy walk — matched by code,
    // not by message text.
    err.code = 'CLM_SUBSET_VIOLATION';
    throw err;
  }

  const node: any = { kind: 'call', op: 'clm', body, inputs, reduce };
  if (factors) node.factors = factors;
  if (repeated) node.repeated = repeated;
  if (opts?.density && !reduce?.chain && _containsMarginalChain(input, ctx)) {
    node.densityRefusal = 'a nested kchain density requires a closed form or finite '
      + 'discrete enumeration (spec §06); this composition is not supported';
  }
  if (mc) node.mc = true;          // body carries an mcmarginal recipe → MC opts
  // Explicit-boundary lowering (viewer kernel/profile plot): the boundary
  // VALUES are supplied by the caller and must be FED (matClm's feed path),
  // even when reduce is null — unlike a jointchain RETAIN, whose prior is
  // inlined into the body and needs no external feed. The flag forces the feed
  // path so the body's `%local`/`self` boundary refs resolve to the fed values.
  if (opts && (opts.boundaries || opts.freeInputs)) node.fed = true;

  // N-ary kchain marginal (engine-concepts §6 chain-associativity): the body is
  // the FINAL kernel only, with its hole rewired to a cat over the retained
  // history variates s0..s_{n-2} (`vector(ref s0, ref s1, …)`). Those variates
  // are NOT in `body`, so the sample side must reconstruct the retained
  // (n−1)-joint history and bind its columns (the density side does the same
  // via extraRefArrays). Expand a synthetic RETAIN history derivation through
  // the existing jointchain expander (no inline-logic duplication) and attach
  // its body IR; matClm materialises it (the dependent-threaded retain joint)
  // and binds s_i. 2-step marginals rewire their hole to base.ref directly and
  // need no history (matClm's boundary path covers them).
  const hist = _marginalHistoryBody(deriv, ctx);
  if (hist) node.marginalHistoryBody = hist;
  return node;
}

// Expansion can erase a nested chain's marginal boundary. Keep density demand
// separate from sampling, which can still draw through every such boundary.
function _containsMarginalChain(input: any, ctx: any): boolean {
  const pending = [input];
  const seen = new Set<string>();
  while (pending.length) {
    const node = pending.pop();
    if (typeof node === 'string') {
      if (seen.has(node)) continue;
      seen.add(node);
      const d = ctx.derivations?.[node];
      if (d?.kind === 'jointchain' && d.marginalize) return true;
      pending.push(ctx.bindings?.get(node)?.ir);
    } else if (node?.kind === 'ref' && node.ns === 'self') {
      pending.push(node.name);
    } else {
      if (node?.kind === 'call' && node.op === 'kchain') return true;
      irWalk.forEachIRChild(node, (child: any) => pending.push(child));
    }
  }
  return false;
}

/** The shared static/runtime density-demand gate; construction stays legal. */
function chainDensityRefusal(input: any, ctx: any, opts?: any): string | null {
  const node = lowerMeasure(input, ctx, { ...opts, density: true });
  if (node?.densityRefusal) return node.densityRefusal;
  return node?.reduce?.chain && node.reduce.method === 'refuse'
    ? 'kchain requires a closed form or finite discrete enumeration (spec §06); '
      + node.reduce.reason : null;
}

// Build the retained (n−1)-joint history body IR for an N-ary marginal kchain
// by expanding a synthetic RETAIN jointchain derivation through the existing
// expander. Mirrors matLogdensityof's `steps.slice(0, -1)` history. Returns
// null for non-chains, 2-step chains (base.ref suffices), labelled chains
// (matches expandMeasure's labelled-N-ary deferral), or when expansion fails.
function _marginalHistoryBody(deriv: any, ctx: any): any {
  if (!deriv || deriv.kind !== 'jointchain' || !deriv.marginalize) return null;
  const steps = deriv.steps;
  if (!Array.isArray(steps) || steps.length <= 2 || deriv.labels) return null;
  const histName = '__clmhist';
  const derivs = Object.assign({}, ctx.derivations, {
    [histName]: { kind: 'jointchain', marginalize: false, labels: null,
                  steps: steps.slice(0, -1) },
  });
  return orchestrator.expandMeasure(histName,
    { derivations: derivs, bindings: ctx.bindings });
}

// ── feedInputs: the ONE feeding contract (Phase 2) ────────────────────────
//
// Materialise each clm input and bind it into refArrays / fixedEnv exactly as
// the legacy matBayesupdate boundRefArrays loop + prepareDensityRefs did, so
// the result is byte-identical on the bayesupdate fixtures — but driven by the
// declared `inputs` instead of caller-specific knowledge, so sampler and
// density (and the viewer) feed identically. Reference-identity preserving:
// columns are bound BY REFERENCE (never `.slice()`d — a clone silently breaks
// propagateLogWeights' independence dedupe and reintroduces M4-class bugs).
//
// Per input source:
//   boundary — materialise `from` ONCE (getMeasure is cached); then per the
//              shape: 'record' (whole-record param) → measureToPerAtomRecords;
//              a present record field → measureToRefValue(parent.fields[field]);
//              a scalar parent → measureToRefValue(parent). Bound under the
//              body's input name.
//   shared   — getMeasure(ref) → measureToRefValue (the explicit getMeasure path).
//   fixed    — fixedValues.get(ref) → fixedEnv (pushed via setEnv merge by the
//              caller / matScore).
// An EXPLICIT boundary value (a viewer preset / selected kernel input) → the
// refArray entry the body's `%local`/`self` ref resolves to. Atom-independent
// (one value for every atom): a record becomes the per-atom-record array
// get_field consumes (matching measureToPerAtomRecords — N identical refs, the
// preset is constant across atoms); a scalar or tensor gets a leading atom
// axis with the same value repeated at every position.
function _explicitToRefValue(value: any, shape: any, ctx: any): any {
  const N = (ctx && ctx.sampleCount) || 1;
  // A record param → the per-atom-record array get_field consumes (atom-
  // independent: the same preset record for every atom).
  if (shape && shape.kind === 'record') {
    return new Array(N).fill(value);
  }
  // BROADCAST the constant to a per-atom column ([N, ...intrinsicShape]).
  // A refArray distribution parameter must have measureToRefValue's shape (a rank-0
  // Value is the FIXED-value/session-env contract, not the refArray one — the
  // worker's param path would read it as NaN).
  const v = valueLib._logicalDense(valueLib.asValue(value));
  if (!v.shape || v.shape.length === 0) {
    return valueLib.batchedScalar(new Float64Array(N).fill(v.data[0]));
  }
  const k = v.data.length;
  const repeat = (source: Float64Array) => {
    const data = new Float64Array(N * k);
    for (let i = 0; i < N; i++) data.set(source, i * k);
    return data;
  };
  const out: any = { shape: [N, ...v.shape], data: repeat(v.data) };
  if (v.im) out.im = repeat(v.im);
  if (v.dtype) out.dtype = v.dtype;
  // The atom axis is a new outermost level, so an atom of a vector of vectors
  // slices back to a vector of vectors.
  return valueLib.withAtomAxis(out, v);
}

function feedInputs(
  node: any, ctx: any,
): Promise<{ refArrays: any; fixedEnv: any; parents: any[] }> {
  const refArrays: Record<string, any> = {};
  const fixedEnv: Record<string, any> = {};
  // The fed parent MEASURES, for a caller that has to carry their importance
  // weights (matClm). A refArray column is per-atom POSITIONS only, so the
  // weight channel is lost the moment a parent is reduced to one — the caller
  // needs the measures themselves. Collected for every materialised parent,
  // weighted or not; `propagateLogWeights` ignores the unweighted ones.
  const parents: any[] = [];
  const byFrom = new Map<string, any[]>();
  const sharedRefs: string[] = [];

  // Referenced boundary inputs (C2, #73): a fieldless (positional-product)
  // parent variate has no per-field key to match a named boundary input
  // against, so bindOne's record/field branches below never fire for it —
  // only a whole-parent bind can feed it. That is unambiguous exactly when
  // the kernel body references a SINGLE boundary input (computed lazily,
  // reusing the same walk assertFedCoverage uses): gate on the REFERENCED
  // count, not the declared-input count, because a record-base prior
  // declares every field but the kernel may reference only some. Arity ≥2
  // is a later fix (#73) and is left to fall through to the existing throw.
  let _referencedBoundaryInputs: any[] | null = null;
  const referencedBoundaryInputs = (): any[] => {
    if (_referencedBoundaryInputs) return _referencedBoundaryInputs;
    const referenced = _referencedRefNames(node.body);
    const found = (node.inputs || []).filter((i: any) => {
      const s = i.source;
      return s && s.kind === 'boundary'
        && (referenced.has(i.name) || (s.localAlias && referenced.has(s.localAlias)));
    });
    _referencedBoundaryInputs = found;
    return found;
  };

  for (const inp of node.inputs || []) {
    const src = inp.source;
    if (!src) continue;
    if (src.kind === 'free') {
      continue;                       // the profile sweep axis — fed by the worker, not here
    } else if (src.kind === 'explicit') {
      // A viewer preset / selected kernel input: an atom-independent VALUE,
      // bound under the bare name (collectRefArrays merges _extraRefArrays by
      // name, so the body's `%local`/`self` ref resolves to it).
      refArrays[inp.name] = _explicitToRefValue(src.value, inp.shape, ctx);
      if (src.localAlias) refArrays[src.localAlias] = refArrays[inp.name];
    } else if (src.kind === 'fixed') {
      const nm = src.ref != null ? src.ref : inp.name;
      if (ctx.fixedValues && ctx.fixedValues.has(nm)) fixedEnv[nm] = ctx.fixedValues.get(nm);
    } else if (src.kind === 'shared') {
      sharedRefs.push(src.ref != null ? src.ref : inp.name);
    } else if (src.kind === 'boundary' && src.from != null) {
      if (!byFrom.has(src.from)) byFrom.set(src.from, []);
      byFrom.get(src.from)!.push(inp);
    }
  }

  const bindOne = (parent: any, inp: any) => {
    const src = inp.source;
    const name = inp.name;
    let val: any = null;
    if (inp.shape && inp.shape.kind === 'record' && parent && parent.fields) {
      // Whole-record param: each per-atom record object (field access resolves
      // per atom). e.g. transport `pars` = record(a,b,mu). The §06 parameter
      // point has one field per kernel input, so a prior field of the input's
      // name holds the record; otherwise the prior is that record itself.
      const own = src.field != null ? parent.fields[src.field] : null;
      val = shared.measureToPerAtomRecords(own && own.fields ? own : parent, name, 'feedInputs');
    } else if (parent && parent.fields && src.field != null && parent.fields[src.field]
        && (parent.fields[src.field].samples || parent.fields[src.field].value
          || parent.fields[src.field].fields || Array.isArray(parent.fields[src.field].elems))) {
      // A field is a scalar ensemble, a vector Value, a nested record, or a
      // tuple of scalar components (a vector field built as `joint(D1, D2)`),
      // which feeds as the [N, D] value its components form.
      val = shared.measureToRefValue(parent.fields[src.field], src.field, 'feedInputs');
    } else if (parent && parent.samples) {
      val = shared.measureToRefValue(parent, name, 'feedInputs');
    } else if (parent && !parent.fields && referencedBoundaryInputs().length === 1) {
      // Whole non-record parent variate feeding a kernel's lone referenced
      // boundary input — e.g. a positional `joint(...)` prior, which
      // materialises to a tuple (`.elems`, no top-level `.samples`/`.value`),
      // not the record (`.fields`) or scalar-ensemble (`.samples`) shapes the
      // branches above cover. measureToParamValue flattens `.value` /
      // composite-`.elems` / scalar-`.samples` alike into one atom-major
      // Value, so it's the general whole-variate bind for this case.
      val = shared.measureToParamValue(parent, name, 'feedInputs');
    } else {
      return;                         // nothing materialisable for this input
    }
    refArrays[name] = val;            // by reference — never clone
    if (src.localAlias && src.localAlias !== name) refArrays[src.localAlias] = val;
  };

  const froms = Array.from(byFrom.keys());
  return Promise.all(froms.map((f) => Promise.resolve(ctx.getMeasure(f))))
    .then((boundaryParents: any[]) => {
      for (let i = 0; i < froms.length; i++) {
        if (boundaryParents[i]) parents.push(boundaryParents[i]);
        for (const inp of byFrom.get(froms[i])!) bindOne(boundaryParents[i], inp);
      }
      return Promise.all(sharedRefs.map((r) => Promise.resolve(ctx.getMeasure(r))));
    })
    .then((measures: any[]) => {
      for (let i = 0; i < sharedRefs.length; i++) {
        if (measures[i]) parents.push(measures[i]);
        refArrays[sharedRefs[i]] =
          shared.measureToRefValue(measures[i], sharedRefs[i], 'feedInputs');
      }
      return { refArrays, fixedEnv, parents };
    });
}

// ── assertFedCoverage: the Phase-6 unfed-boundary throw (critique F) ─────
//
// matScore sends `body` + `refArrays` straight to the worker, which cannot
// distinguish a shared ref from an unfed boundary — so an unfed boundary
// there either dies with a cryptic "unbound self reference" or, worse,
// silently resolves from the CUMULATIVE WORKER SESSION ENV (the audit-H4
// ambient-state leak: crash-vs-wrong depended on materialisation order).
// This main-thread check closes that hole: every declared boundary /
// explicit input the body actually REFERENCES must have a fed column after
// the caller's overlay merge. Declared-but-unreferenced inputs are vacuous
// (no ref ⇒ no conflation) — a record-base prior declares every field but a
// kernel may consume only some. References are collected over BOTH
// namespaces (`self` and `%local`) because the `%local` param refs are
// exactly the ones collectSelfRefs — and hence the ⊆ check — cannot see.
function _referencedRefNames(body: any): Set<string> {
  const { walkIR } = require('./ir-walk.ts');
  const out = new Set<string>();
  walkIR(body, (n: any) => {
    if (n && n.kind === 'ref' && (n.ns === 'self' || n.ns === '%local')) out.add(n.name);
  });
  return out;
}

function assertFedCoverage(node: any, refArrays: any, where: string): void {
  if (!node || !Array.isArray(node.inputs)) return;
  let referenced: Set<string> | null = null;   // lazy — most paths fully fed
  for (const inp of node.inputs) {
    const src = inp.source;
    if (!src) continue;
    // shared/fixed resolve via getMeasure / session env; free is the worker-
    // fed profile sweep axis. Only fed-by-the-caller kinds can gap.
    if (src.kind !== 'boundary' && src.kind !== 'explicit') continue;
    if (refArrays && refArrays[inp.name] != null) continue;
    if (src.localAlias && refArrays && refArrays[src.localAlias] != null) continue;
    if (!referenced) referenced = _referencedRefNames(node.body);
    if (!referenced.has(inp.name)
        && !(src.localAlias && referenced.has(src.localAlias))) continue;
    throw new Error(where + ": declared boundary input '" + inp.name + "' is "
      + 'referenced by the lowered body but no fed column covers it — '
      + 'boundary inputs are fed by the caller (spec §04), never resolved '
      + 'from the worker session env or a like-named module binding '
      + '(audit §3/H4); this is a feed gap in the enclosing materialiser');
  }
}

module.exports = {
  lowerMeasure, broadcastFactors, feedInputs, describeInputShape, assertFedCoverage, chainDensityRefusal, nestedLikelihoodScore, scalarMarginalIR,
};
