'use strict';
// totalMassExpr — IR expression for the total mass Z(θ) of a superpose of
// weighted probability measures (06-measure-algebra §normalize/§superpose).
// Shared by the MCMC scorer (mcmc-density) and the IS density path (mat-density)
// so a normalize(...) whose mass depends on a latent is scored per-θ rather than
// baked as a materialised constant.
const orchestrator = require('./orchestrator.ts');
const { engineLimitation } = require('./limitations.ts');

// The density walker evaluates these CDF normalizers at the current atom.
// Both standalone density and MCMC must defer them rather than freeze a
// captured parameter's pooled mass during setup.
function canDeferTruncateNormalizer(inner: any): boolean {
  if (!inner || inner.kind !== 'call' || inner.op !== 'truncate'
      || !Array.isArray(inner.args) || inner.args.length !== 2) return false;
  const affine = scalarAffinePushfwd(inner.args[0]);
  const base = affine ? affine.leaf : inner.args[0];
  if (!base || base.kind !== 'call' || typeof base.op !== 'string') return false;
  const sampler = require('./sampler.ts');
  if (!sampler.isKnownDistribution(base.op)) return false;
  const hasCdf = require('./forward-cdf.ts').hasCdf(base.op);
  if (affine && !hasCdf) return false;
  // A discrete base's mass is a sum over the atoms in S (density.ts).
  if (!hasCdf && !sampler.lookupDistribution(base).discrete) return false;
  const set = require('./let-view.ts').topOf(inner.args[1]);
  return set?.kind === 'call' && set.op === 'interval' && set.args?.length === 2
    || (set?.kind === 'const' || set?.kind === 'ref' && set.ns === 'self')
      && (['reals', 'posreals', 'nonnegreals'].includes(set.name)
        || !affine && ['integers', 'posintegers', 'nonnegintegers'].includes(set.name));
}

// §06 locscale is the pushforward under x -> scale * x + shift, and its
// lowering keeps that forward map. Returns the leaf, shift and scale, or null.
// The mass of truncate(locscale(D, shift, scale), I) is D((I - shift) / scale).
function scalarAffinePushfwd(ir: any): { leaf: any; shift: any; scale: any } | null {
  if (ir?.kind !== 'call' || ir.args?.length !== (ir.op === 'locscale' ? 3 : 2)) return null;
  if (ir.op === 'locscale') return { leaf: ir.args[0], shift: ir.args[1], scale: ir.args[2] };
  const forward = ir.op === 'pushfwd' ? ir.bijection?.fForward : null;
  if (!forward?.body) return null;
  // A shared intermediate of the map is a `let` name (let-view.ts).
  const view = require('./let-view.ts').letView(forward.body);
  const body = view.resolve(view.ir);
  if (body?.kind !== 'call' || body.op !== 'add' || body.args?.length !== 2) return null;
  const product = view.resolve(body.args[0]), shift = body.args[1];
  if (product?.kind !== 'call' || product.op !== 'mul' || product.args?.length !== 2) return null;
  const scale = product.args[0], point = view.resolve(product.args[1]);
  const { walkIR } = require('./ir-walk.ts');
  const readsPoint = view.mentions((n: any) => {
    let found = false;
    walkIR(n, (m: any) => { if (m.kind === 'ref' && m.name === forward.paramName) found = true; });
    return found;
  });
  if (point?.kind !== 'ref' || point.name !== forward.paramName || readsPoint(scale) || readsPoint(shift)) return null;
  return { leaf: ir.args[1], shift: view.close(shift), scale: view.close(scale) };
}

// The preimage of [lo, hi] under x -> scale * x + shift. A negative scale
// swaps the bounds. Null for a zero or non-finite scale or shift.
function affinePreimage(lo: number, hi: number, shift: number, scale: number): [number, number] | null {
  if (!Number.isFinite(shift) || !Number.isFinite(scale) || scale === 0) return null;
  const a = (lo - shift) / scale, b = (hi - shift) / scale;
  return scale > 0 ? [a, b] : [b, a];
}

/** §06. Only positive fixed factors retain every positive-mass interval. */
function fixedLogFactor(ir: any, fixedValues?: any, allowZero = false): number | null {
  if ((ir?.op !== 'weighted' && ir?.op !== 'logweighted') || ir.args[0]?.op === 'functionof') return null;
  const body = ir.args[0];
  const env: Record<string, any> = {};
  for (const name of require('./ir-shared.ts').collectSelfRefs(body)) {
    if (!fixedValues?.has(name)) return null;
    env[name] = fixedValues.get(name);
  }
  let w: number;
  try { w = +require('./sampler.ts').evaluateExpr(body, env); }
  catch { return null; }
  if (allowZero && w === (ir.op === 'weighted' ? 0 : -Infinity)) return -Infinity;
  if (!Number.isFinite(w) || (ir.op === 'weighted' && w <= 0)) return null;
  return ir.op === 'weighted' ? Math.log(w) : w;
}

interface ScalarInterval {
  leaf: any;
  lo: number;
  hi: number;
  logFactor: number;
  forward(x: number): number;
  inverse(x: number): number;
}

/** §06. Actual interval of positive mass, unlike the reference retained by
 * truncate. Keep the map from the original leaf for interval probabilities. */
function scalarInterval(ir: any, fixedValues?: any): ScalarInterval | null {
  const { regionBounds, SUPPORT_BY_DIST } = require('./transforms.ts');
  const num = (x: any) => require('./ir-shared.ts').resolveConstant(x, new Map(), new Set(), fixedValues);
  if (ir?.op === 'weighted' || ir?.op === 'logweighted') {
    const base = scalarInterval(ir.args[1], fixedValues);
    if (base && base.lo >= base.hi && ir.args[0]?.op === 'functionof') return base;
    const factor = fixedLogFactor(ir, fixedValues);
    if (factor == null) return null;
    return base && { ...base, logFactor: base.logFactor + factor };
  }
  if (ir?.op === 'truncate') {
    const cut = regionBounds(ir.args[1], num);
    if (!cut || cut.some((x: any) => x == null)) return null;
    const base = scalarInterval(ir.args[0], fixedValues);
    return base && { ...base, lo: Math.max(base.lo, cut[0]), hi: Math.min(base.hi, cut[1]) };
  }
  if (ir?.op === 'pushfwd' || ir?.op === 'locscale') {
    const forward = ir.bijection?.fForward;
    const exp = forward?.body?.op === 'exp';
    const map = ir.op === 'locscale' ? { scale: num(ir.args[2]), shift: num(ir.args[1]) }
      : forward && require('./weight-breakpoints.ts').fixedAffine(exp ? forward.body.args[0] : forward.body, forward.paramName);
    if (!map || !Number.isFinite(map.scale) || !map.scale || !Number.isFinite(map.shift)) return null;
    const base = scalarInterval(ir.args[ir.op === 'locscale' ? 0 : 1], fixedValues);
    if (!base || !(base.lo < base.hi)) return null;
    const apply = (x: number) => exp ? Math.exp(map.scale * x + map.shift) : map.scale * x + map.shift;
    const a = apply(base.lo), b = apply(base.hi);
    return { ...base, lo: Math.min(a, b), hi: Math.max(a, b),
      forward: x => apply(base.forward(x)),
      inverse: y => base.inverse(((exp ? Math.log(y) : y) - map.shift) / map.scale) };
  }
  const identity = (x: number) => x;
  const leaf = { leaf: ir, logFactor: 0, forward: identity, inverse: identity };
  if (ir?.op === 'Pareto') {
    const params = require('./leaf-params.ts').leafParamIRs(ir);
    const scale = num(params?.paramIRs[params.entry.params.indexOf('scale')]);
    return scale > 0 ? { ...leaf, lo: scale, hi: Infinity } : null;
  }
  if (ir?.op === 'Uniform' || ir?.op === 'Lebesgue') {
    const bounds = regionBounds(require('./reference-support.ts').supportArg(ir), num);
    if (!bounds || bounds.some((x: any) => x == null)) return null;
    return { ...leaf, lo: bounds[0], hi: bounds[1] };
  }
  const support = SUPPORT_BY_DIST[ir?.op]?.();
  if (support?.kind === 'real') return { ...leaf, lo: -Infinity, hi: Infinity };
  if (support?.kind === 'positive') return { ...leaf, lo: 0, hi: Infinity };
  if (support?.kind === 'interval') return { ...leaf, lo: support.a, hi: support.b };
  return null;
}

// A point and every fixed image of it lie wholly inside or outside
// a restriction. Test the actual location, including vector coordinates.
function retainedPoint(base: any, set: any, ctx: any): boolean | null {
  if (!set) return null;
  const steps = [];
  while (base?.op === 'pushfwd' || base?.op === 'truncate') {
    steps.push(base);
    base = base.args[base.op === 'truncate' ? 0 : 1];
  }
  if (base?.op !== 'Dirac') return null;
  // The reference of a kernel may range over many points. A fixed
  // application has just its evaluated location, even for real inputs.
  const shared = require('./ir-shared.ts');
  const resolve = (x: any) => shared.resolveConstant(x, ctx.bindings ?? new Map(), new Set(), ctx.fixedValues);
  const support = require('./reference-support.ts');
  const inside = (cut: any, value: any) => {
    const bounds = shared.scalarSetBounds(shared.parseSetIR(cut, ctx.bindings, ctx.fixedValues));
    if (bounds && typeof value === 'number') return shared.inSetBounds(value, bounds);
    const region = support.resolveSupport(cut, resolve, (n: any) => ctx.bindings?.get(n.name)?.ir);
    return region && support.contains(region, value);
  };
  let value: any;
  try {
    value = shared.resolveIRToValue(base.kwargs?.value ?? base.args[0], ctx.bindings, ctx.fixedValues);
    for (const step of steps.reverse()) {
      if (step.op === 'truncate') {
        const kept = inside(step.args[1], value);
        if (!kept) return kept;
      } else {
        const forward = step.bijection?.fForward;
        if (!forward) return null;
        const body = require('./ir-walk.ts').mapIRScoped(forward.body, (n: any, bound: Set<string>) =>
          n.kind === 'ref' && n.name === forward.paramName && !bound.has(n.name) ? { kind: 'lit', value } : n);
        value = shared.resolveIRToValue(body, ctx.bindings, ctx.fixedValues);
      }
    }
  } catch { return null; }
  return inside(set, value);
}

// A zero sample estimate is not a certificate. Only count occupied atoms
// or intersect actual continuous supports, retaining parameter validation.
function emptyRestriction(ir: any, fixedValues?: any): boolean {
  if (ir?.op !== 'truncate') return false;
  const interval = scalarInterval(ir, fixedValues);
  if (!interval) {
    const atoms = require('./discrete-product.ts').discreteInterval(ir, fixedValues);
    return atoms != null && atoms.lo > atoms.hi;
  }
  if (!(interval.lo >= interval.hi)) return false;
  const leaf = constantLeafParams(interval.leaf, (x: any) =>
    require('./ir-shared.ts').resolveConstant(x, new Map(), new Set(), fixedValues));
  if (!leaf) return interval.leaf.op === 'Lebesgue';
  if (leaf.kernel === 'Uniform') return leaf.input.lo < leaf.input.hi;
  require('./param-domains.ts').checkParams(leaf.kernel, Object.keys(leaf.input), leaf.input);
  return true;
}

function additiveTerms(ir: any): any[] | null {
  return ir?.op === 'superpose' ? ir.args
    : ir?.op === 'select' && ir.logweights == null && ir.selectorName == null ? ir.branches : null;
}

// §06. Distribute restrictions and weights over addition. A restriction
// acts on the base, and successive weights multiply on the same variate.
function massForm(ir: any, fixedValues?: any, bindings?: any): any {
  const cut = ir?.op === 'truncate';
  if (!cut && ir?.op !== 'weighted' && ir?.op !== 'logweighted') return ir;
  const base = massForm(ir.args[cut ? 0 : 1], fixedValues, bindings);
  const wrap = (m: any) => ({ ...ir, args: cut ? [m, ir.args[1]] : [ir.args[0], m] });
  const terms = additiveTerms(base);
  if (terms) return { kind: 'call', op: 'superpose', args: terms.map(wrap) };
  // Integrate w on the image as w ∘ f on the original coordinates.
  // Keeping the exponential in the expression lets quadrature combine
  // it with the log density before it can overflow in the tail.
  const fn = ir.args[0];
  if (!cut && base?.op === 'pushfwd' && fn?.op === 'functionof' && fn.params?.length === 1) {
    // Mapped counts use their own lattice and inverse-image checks.
    let leaf = base.args[1];
    while (['normalize', 'weighted', 'logweighted', 'pushfwd'].includes(leaf?.op)) {
      leaf = leaf.args[leaf.op === 'normalize' ? 0 : 1];
    }
    if (!scalarInterval(leaf, fixedValues)) return ir;
    // A total mass needs only the forward map, even for many-to-one images.
    const map = base.args[0]?.kind === 'ref' ? bindings?.get(base.args[0].name)?.ir : base.args[0];
    const forward = base.bijection?.fForward
      ?? (map?.op === 'functionof' && map.params.length === 1 && { body: map.body, paramName: map.params[0] });
    if (!forward) return ir;
    const { mapIRScoped } = require('./ir-walk.ts');
    const param = fn.params[0];
    const image = mapIRScoped(forward.body, (n: any, bound: Set<string>) =>
      n?.kind === 'ref' && n.name === forward.paramName && !bound.has(n.name) ? { ...n, name: param } : n);
    const body = mapIRScoped(fn.body, (n: any, bound: Set<string>) =>
      n?.kind === 'ref' && n.name === param && !bound.has(param) ? image : n);
    return massForm({ ...ir, args: [{ ...fn, body }, base.args[1]] }, fixedValues, bindings);
  }
  if (base?.op === 'weighted' || base?.op === 'logweighted') {
    const [fn, leaf] = base.args;
    const outer = ir.args[0];
    if (cut && leaf?.op !== 'Lebesgue' || !cut && outer?.op === 'functionof'
        && fixedLogFactor(base, fixedValues, true) != null) {
      checkWeightSupport(base, fixedValues);
      return { ...base, args: [fn, massForm(wrap(leaf), fixedValues, bindings)] };
    }
    if (!cut && outer?.op === 'functionof' && fn?.op === 'functionof'
        && outer.params?.length === 1 && fn.params?.length === 1 && outer.params[0] === fn.params[0]) {
      checkWeightSupport(base, fixedValues);
      checkWeightSupport(ir, fixedValues);
      // A product of two negative factors is not a valid weight. Take
      // logs separately unless a nonnegative product is already proved.
      const counts = require('./discrete-product.ts');
      const polynomial = ir.op === 'weighted' && base.op === 'weighted'
        && counts.discreteInterval(leaf, fixedValues)
        && (outer.body.op === 'exp' || counts.positiveDegree(outer.body, outer.params[0]) != null)
        && (fn.body.op === 'exp' || counts.positiveDegree(fn.body, fn.params[0]) != null);
      const factor = (m: any) => polynomial || m.op === 'logweighted' ? m.args[0].body
        : { kind: 'call', op: 'log', args: [m.args[0].body] };
      const call = (op: string, ...args: any[]) => ({ kind: 'call', op, args });
      // The outer weight has no domain obligation where the inner law
      // vanishes. Bind the inner log weight once, even for long chains.
      const lw = { kind: 'ref', ns: '%local', name: '%inner_log_weight' };
      const zero = { kind: 'lit', value: -Infinity };
      const body = polynomial ? call('mul', factor(ir), factor(base)) : call('exp', {
        kind: 'call', op: 'let', assigns: [{ name: lw.name, value: factor(base) }],
        body: call('ifelse', call('equal', lw, zero), zero, call('add', lw, factor(ir))),
      });
      return { ...ir, op: 'weighted', args: [{ ...outer, body }, leaf] };
    }
  }
  return base === ir.args[cut ? 0 : 1] ? ir : wrap(base);
}

/** §06. Check the range of a fixed weight over each component
 * separately. A gap in a sum or an excluded atom cannot invalidate a weight. */
function checkWeightSupport(ir: any, fixedValues?: any) {
  if (ir?.op !== 'weighted' && ir?.op !== 'logweighted') return;
  const fn = ir.args[0];
  if (fn?.op !== 'functionof' || fn.params?.length !== 1) return;
  const log = ir.op === 'logweighted';
  if (log && fn.body?.op !== 'log') return;
  const trig = !log && (fn.body?.op === 'sin' || fn.body?.op === 'cos');
  const { fixedWeightBody, countWeight, fixedAffine, decimalAtomWeight } = require('./weight-breakpoints.ts');
  const arg = fixedWeightBody(log || trig ? fn.body.args[0] : fn.body, fn.params[0], fixedValues);
  const map = fixedAffine(arg, fn.params[0]);
  if (map && !map.scale) return;
  const invalid = (base: any): boolean => {
    if (base?.op === 'normalize') return invalid(base.args[0]);
    const shift = fixedLogFactor(base, fixedValues);
    if (shift != null) return shift !== -Infinity && invalid(base.args[1]);
    // On a continuous interval a nonzero polynomial has only
    // finitely many zeros. On a lattice the same zero could remove an entire atom.
    if (base?.op === 'weighted' && base.args[0]?.op === 'functionof' && scalarInterval(base.args[1], fixedValues)) {
      const f = base.args[0];
      const { polynomialCoefficients, decimalWeight } = require('./weight-breakpoints.ts');
      const p = polynomialCoefficients(f.body, f.params[0]);
      if (p?.some((c: any) => Math.abs(decimalWeight(c, f.params[0], 0)) > 0)) return invalid(base.args[1]);
    }
    if (base?.op === 'superpose') return base.args.some(invalid);
    if (base?.op === 'select' && base.logweights == null && base.selectorName == null) {
      return base.branches.some(invalid);
    }
    const interval = scalarInterval(base, fixedValues);
    if (!interval) {
      if (!map) return false;
      const count = !trig && countWeight(base, arg, fn.params[0], fixedValues);
      if (!count || count.atoms.hi < count.atoms.lo) return false;
      const slope = count.body === arg ? map : fixedAffine(count.body, fn.params[0]);
      if (!slope) return false;
      const end = slope.scale > 0 ? count.atoms.lo : count.atoms.hi;
      const exact = decimalAtomWeight(count.body, fn.params[0], end);
      return (exact ?? slope.scale * end + slope.shift) < 0;
    }
    const { lo, hi } = interval;
    if (!(lo < hi)) return false;
    if (!map) return !trig && require('./weight-breakpoints.ts').negativeMinimum(arg, fn.params[0], lo, hi);
    if (trig) {
      // Write cosine as a shifted sine. The first negative half-period
      // meeting the phase interval begins at π + 2kπ and ends at 2(k+1)π.
      const shift = map.shift + (fn.body.op === 'cos' ? Math.PI / 2 : 0);
      const a = map.scale * (map.scale > 0 ? lo : hi) + shift;
      const b = map.scale * (map.scale > 0 ? hi : lo) + shift;
      if (b - a >= 2 * Math.PI) return true;
      const start = 2 * Math.PI * Math.floor(a / (2 * Math.PI));
      const phase = Math.max(a, start + Math.PI) / 2 + Math.min(b, start + 2 * Math.PI) / 2;
      return a < phase && phase < b && Math.sin(phase) < 0;
    }
    const end = map.scale > 0 ? lo : hi;
    if (!Number.isFinite(end)) return true;
    // A rounded endpoint alone (e.g. 0.3 − 0.1·3) can appear negative.
    // Confirm the sign inside the negative part of the interval.
    const root = -map.shift / map.scale;
    const x = end / 2 + Math.max(lo, Math.min(root, hi)) / 2;
    return lo < x && x < hi && map.scale * x + map.shift < 0;
  };
  if (!invalid(ir.args[1])) return;
  const err: any = new Error(log ? 'logweighted: the log weight is NaN on a set of positive mass'
    : 'weighted: §06 requires a non-negative weight throughout the support');
  err.modelRefusal = true;
  throw err;
}

// Build an IR EXPRESSION for the total mass Z of a measure IR, as a function of
// the current point θ (the weights may reference latents). Returns null when
// the structure isn't a closed-form mass we can express symbolically.
//
// Recognised: a superpose of weighted probability measures — the
// (logweights-null) `select{branches}` lowering or a bare `superpose{args}`,
// each branch `weighted(w_i, M_i)` with M_i a SAMPLEABLE_DISTRIBUTIONS leaf
// (total mass 1) or a constant-parameter `truncate` of one (total mass the CDF
// difference over the interval). Then Z(θ) = Σ_i w_i·Z_i. This is the ONLY case where
// a normalize's mass genuinely depends on a latent yet is closed-form (the
// Gaussian-mixture `normalize(superpose(weighted(theta, …), weighted(1-theta,
// …)))`); baking a CONSTANT Z there (materialised once) silently mis-scores
// every θ ≠ the materialised point — the normalizer's −N·log Z(θ) term fails to
// cancel the θ the weights put in the numerator. Spec §06: normalize(M) density
// shifts by −log totalmass(M), evaluated at the scored θ.
function totalMassExpr(ir: any): any {
  if (!ir || ir.kind !== 'call') return null;
  const op = ir.op;
  // Pushforward changes coordinates, not total mass (§06). locscale may
  // remain scoped until its callback arguments are bound.
  if (op === 'locscale' && ir.args?.length === 3) return totalMassExpr(ir.args[0]);
  if (op === 'pushfwd' && ir.args?.length === 2) return totalMassExpr(ir.args[1]);
  if (op === 'iid') {
    const count = iidCount(ir);
    if (count == null) return null;
    if (count === 0) return { kind: 'lit', value: 1 };
    const mass = totalMassExpr(ir.args[0]);
    return mass == null ? null : { kind: 'call', op: 'pow',
      args: [mass, { kind: 'lit', value: count }] };
  }
  // superpose / logweights-null select: Σ component masses. A select with
  // explicit logweights or a retain-mode selectorName is NOT a raw additive
  // superpose — fall back to the constant bake rather than guess its mass.
  const comps = (op === 'select' && ir.logweights == null && ir.selectorName == null)
    ? ir.branches
    : (op === 'superpose' ? ir.args : null);
  if (Array.isArray(comps) && comps.length === 0) return { kind: 'lit', value: 0 };
  if (Array.isArray(comps) && comps.length > 0) {
    let acc: any = null;
    for (const c of comps) {
      const m = totalMassExpr(c);
      if (m == null) return null;
      acc = (acc == null) ? m : { kind: 'call', op: 'add', args: [acc, m] };
    }
    return acc;
  }
  // joint(M₁, …) is the INDEPENDENT PRODUCT (§06 "Joint composition":
  // "(M1⊗M2)(A×B) = M1(A)·M2(B)"), so its mass is ∏ᵢ mass(Mᵢ) — 1 for a joint
  // of probability measures. Without this arm a `weighted(theta, joint(…))`
  // had no expression at all and fell to the θ-CONSTANT materialised bake,
  // which mis-scores every θ but the materialised one and (on the sampling
  // side) tilted E[θ] to 3.4464 against a prior mean of 3.0.
  if (op === 'joint') {
    // Keyword form carries `fields: [{name, value}]`, positional form `args`.
    const parts: any[] = Array.isArray(ir.fields)
      ? ir.fields.map((f: any) => f.value) : ir.args;
    /* c8 ignore next -- defensive: a `joint` node always carries one of the two */
    if (!Array.isArray(parts) || parts.length === 0) return null;
    let acc: any = null;
    for (const p of parts) {
      const m = totalMassExpr(p);
      if (m == null) return null;
      acc = (acc == null) ? m : { kind: 'call', op: 'mul', args: [acc, m] };
    }
    return acc;
  }
  if (op === 'weighted' && Array.isArray(ir.args) && ir.args.length === 2) {
    // A function-of-variate weight (`weighted(x -> w(x), M)`, spec §06 — the
    // §12 generic-density idiom; derivations.ts's expandMeasureIR rewraps a
    // function-of-variate weight into this exact `functionof` shape, #307)
    // is NOT a scalar mass factor: mass(weighted(w, M)) here is ∫ w(x) dM(x),
    // not a pointwise value multiplying mass(M). Treating `ir.args[0]` as a
    // per-θ scalar (the mixture-branch case this function targets) would
    // hand a bare `functionof` node to the worker's scalar evaluator — fail
    // closed (defer to the runtime massFrom/quadrature path) rather than
    // mis-scoring the generic-density normalizer as a mixture weight.
    if (ir.args[0] && ir.args[0].kind === 'call' && ir.args[0].op === 'functionof') {
      return null;
    }
    const inner = totalMassExpr(ir.args[1]);
    if (inner == null) return null;
    // mass(weighted(w, M)) = w · mass(M)
    return { kind: 'call', op: 'mul', args: [ir.args[0], inner] };
  }
  // A superpose branch with a LITERAL weight lowers to logweighted(logw, M)
  // (the log-space form) rather than weighted(w, M); a mixture with any
  // literal-weight component therefore presents as
  // select{ weighted(θ, ·), logweighted(0, ·) }. mass(logweighted(logw, M)) =
  // exp(logw)·mass(M). Without this branch totalMassExpr returned null for
  // such a mixture, dropping the whole normalize to the θ-constant materialised
  // Z bake.
  if (op === 'logweighted' && Array.isArray(ir.args) && ir.args.length === 2) {
    // A callable logweight contributes an integral, just like a callable
    // ordinary weight. It is not a scalar mass multiplier.
    if (ir.args[0] && ir.args[0].kind === 'call' && ir.args[0].op === 'functionof') {
      return null;
    }
    const inner = totalMassExpr(ir.args[1]);
    if (inner == null) return null;
    return { kind: 'call', op: 'mul', args: [{ kind: 'call', op: 'exp', args: [ir.args[0]] }, inner] };
  }
  // truncate(M, S) restricts the support: §06 "Support restriction" gives
  // "ν(A) = M(A ∩ S). Does not normalize automatically", so the truncated
  // measure's TOTAL mass is M(S) — for a scalar leaf over interval(a, b) the
  // CDF difference F(b) − F(a), not 1. Without this arm a mixture with a
  // truncate component had no Σ_i w_i expression at all: the sampling route
  // fell to the POOLED divisor and `normalize` left the residue Z(θ_i)/E[Z] on
  // the atom weights, while the density route baked the materialised superpose's
  // logTotalmass at one θ. On the §06 mixture spelling with a Beta(2, 5) mixing
  // weight that read E[y] = 7.8501 (pooled 7.8550) against the exact
  // 7.7783296397108580, with E[p] tilted to 0.27692 off the prior's 2/7.
  if (op === 'truncate' && Array.isArray(ir.args) && ir.args.length === 2) {
    const logMass = truncateLogMassExpr(ir);
    if (logMass != null) return { kind: 'call', op: 'exp', args: [logMass] };
    const m = truncateMassLit(ir.args[0], ir.args[1]);
    if (m == null) return null;
    return m;
  }
  // A probability-measure leaf has total mass 1, and so does a §04 kernel
  // broadcast of one: an independent product of probability measures.
  if ((orchestrator.SAMPLEABLE_DISTRIBUTIONS && orchestrator.SAMPLEABLE_DISTRIBUTIONS.has(op))
      || require('./regression.ts').NAMES.has(op)) {
    return { kind: 'lit', value: 1 };
  }
  if (isProbabilityBroadcast(ir)) return { kind: 'lit', value: 1 };
  // §06 normalize returns a probability measure.
  if (op === 'normalize') return { kind: 'lit', value: 1 };
  return null;
}

function isProbabilityBroadcast(ir: any): boolean {
  const head = ir?.op === 'broadcast' ? ir.args?.[0] : null;
  return head?.kind === 'ref' && !!orchestrator.SAMPLEABLE_DISTRIBUTIONS?.has(head.name);
}

// Keep scalar factors in log space: exp(±1000) is not representable, but
// normalize(logweighted(±1000, M)) is well-defined for a probability M.
function logTotalMassExpr(ir: any): any {
  if (!ir || ir.kind !== 'call') return null;
  if (ir.op === 'iid') {
    const count = iidCount(ir);
    if (count == null) return null;
    if (count === 0) return { kind: 'lit', value: 0 };
    const mass = logTotalMassExpr(ir.args[0]);
    return mass == null ? null : { kind: 'call', op: 'mul',
      args: [{ kind: 'lit', value: count }, mass] };
  }
  if (ir.op === 'truncate') {
    const box = productBoxLogMass(ir);
    if (box != null) return { kind: 'lit', value: box };
    const logMass = truncateLogMassExpr(ir);
    if (logMass != null) return logMass;
  }
  if (ir.op === 'locscale' && ir.args?.length === 3) return logTotalMassExpr(ir.args[0]);
  if (ir.op === 'pushfwd' && ir.args?.length === 2) return logTotalMassExpr(ir.args[1]);
  if ((ir.op === 'weighted' || ir.op === 'logweighted') && ir.args?.length === 2) {
    const weight = ir.args[0];
    if (weight?.kind === 'call' && weight.op === 'functionof') return null;
    const inner = logTotalMassExpr(ir.args[1]);
    if (inner == null) return null;
    const factor = ir.op === 'weighted'
      ? { kind: 'call', op: 'log', args: [weight] } : weight;
    return { kind: 'call', op: 'add', args: [factor, inner] };
  }
  // §06 superpose adds masses. Keep the sum in log space as well as each
  // factor: log(exp(theta) + exp(theta)) must remain theta + log(2),
  // including finite theta whose exponential overflows or underflows.
  const components = ir.op === 'superpose' ? ir.args
    : ir.op === 'select' && ir.logweights == null && ir.selectorName == null
      ? ir.branches : null;
  if (Array.isArray(components) && components.length > 0) {
    const terms = components.map(logTotalMassExpr);
    if (terms.some((term: any) => term == null)) return null;
    return { kind: 'call', op: 'logsumexp',
      args: [{ kind: 'call', op: 'vector', args: terms }] };
  }
  const mass = totalMassExpr(ir);
  return mass == null ? null : { kind: 'call', op: 'log', args: [mass] };
}

// Expanded iid nodes carry the resolved product shape. Leave unresolved sizes
// to the existing fallback rather than treating a shape vector as a scalar.
function iidCount(ir: any): number | null {
  if (ir.args?.length !== 2) return null;
  const size = ir.args[1];
  const axes = size?.kind === 'call' && size.op === 'vector' ? size.args : [size];
  if (!Array.isArray(axes) || !axes.every((a: any) =>
    a?.kind === 'lit' && Number.isSafeInteger(a.value) && a.value >= 0)) return null;
  const count = axes.reduce((n: number, a: any) => n * a.value, 1);
  return Number.isSafeInteger(count) ? count : null;
}

/** §06 closed restriction masses shared by the linear and log builders. */
function truncateLogMassExpr(ir: any): any {
  const tilt = require('./tilt.ts');
  const ordered = tilt.orderedTruncation(ir);
  if (ordered) return { kind: 'lit', value: -tilt.logFactorial(ordered.tiltLaw.n) };
  return positiveCountLogMassExpr(ir);
}

// For these nonnegative count laws, [1, inf] retains exactly 1 - P(0).
// Keep live parameters and expm1: small positive masses must not round to zero.
function positiveCountLogMassExpr(ir: any): any | null {
  if (ir.op !== 'truncate' || ir.args?.length !== 2) return null;
  const base = ir.args[0], set = require('./let-view.ts').topOf(ir.args[1]);
  if (!['Poisson', 'NegativeBinomial'].includes(base?.op)
      || set?.op !== 'interval' || set.args?.length !== 2) return null;
  const { resolveConstant } = require('./ir-shared.ts');
  const bounds = set.args.map((x: any) => resolveConstant(x, new Map(), new Set()));
  if (bounds[0] !== 1 || bounds[1] !== Infinity) return null;
  const bound = require('./leaf-params.ts').leafParamIRs(base);
  if (!bound || bound.paramIRs.some((x: any) => x == null)) return null;
  const call = (op: string, ...args: any[]) => ({ kind: 'call', op, args });
  const lit = (value: number | boolean) => ({ kind: 'lit', value });
  const [first, second] = bound.paramIRs;
  const logP0 = base.op === 'Poisson' ? call('neg', first)
    : call('neg', call('mul', first, call('log1p', call('divide', lit(1), second))));
  let valid: any = lit(true);
  for (const parameter of bound.paramIRs) {
    const positive = call(base.op === 'Poisson' ? 'ge' : 'gt', parameter, lit(0));
    valid = call('land', valid, call('land', positive, call('isfinite', parameter)));
  }
  return call('ifelse', valid, call('log', call('neg', call('expm1', logP0))), lit(NaN));
}

// M(S) for `truncate(M, S)` as a rewrite-time LITERAL, or null when this arm
// cannot express it (the caller then keeps whatever route it had).
//
// WHY A LITERAL AND NOT AN EXPRESSION IN θ. The IR's scalar evaluator carries
// no CDF primitive, so F(b) − F(a) can only be emitted as a number. That fixes
// the accepted set: the base must be a scalar leaf whose parameters are all
// CONSTANTS, and the set a bounded-or-unbounded `interval` with constant
// bounds. A truncate whose base parameters or bounds move with a latent is
// declined here and keeps its existing route: the sampling route keeps the
// pooled divisor, which is what it already had, and a BARE
// `normalize(truncate(D(θ), S))` is re-resolved per density call by
// mcmc-density's `canDeferTruncateNormalizer` (that gate requires the truncate
// to sit directly under the `normalize`, so it does NOT cover a truncate
// component inside a mixture — that shape keeps the pooled divisor and is the
// narrowed open row in test/normalize-pooled-divisor.test.ts).
//
// The θ-DEPENDENCE this arm restores is the enclosing weight's: the mass of
// `superpose(weighted(p, truncate(B, S)), weighted(1 − p, C))` is
// `p·M(S) + (1 − p)`, which moves with p through a literal M(S).
function truncateMassLit(baseIR: any, setIR: any): any | null {
  // 1-D `interval` only. Gate on the op before calling `parseTruncationBox`:
  // that function THROWS for a record-form cartprod and above its dimension
  // cap, and a throw here would turn a shape that samples today into a
  // refusal. An N-D truncation is a Lebesgue-box mass, not a CDF difference.
  setIR = require('./let-view.ts').topOf(setIR);
  if (!setIR || setIR.kind !== 'call' || setIR.op !== 'interval') return null;
  // Required lazily: mat-density requires this module at load time.
  const { parseTruncationBox } = require('./mat-density.ts');
  const axes = parseTruncationBox(setIR);
  if (!axes || axes.length !== 1) return null;
  let { lo, hi } = axes[0];
  // Successive scalar restrictions intersect before taking the CDF
  // difference. An image may reverse the two endpoints.
  if (baseIR?.op === 'truncate') {
    const interval = scalarInterval(baseIR);
    if (!interval || interval.logFactor !== 0) return null;
    lo = Math.max(lo, interval.lo);
    hi = Math.min(hi, interval.hi);
    if (!(lo < hi)) return null;
    const a = interval.inverse(lo), b = interval.inverse(hi);
    lo = Math.min(a, b);
    hi = Math.max(a, b);
    baseIR = interval.leaf;
  }
  const affine = scalarAffinePushfwd(baseIR);
  if (affine) {
    const { resolveConstant } = require('./ir-shared.ts');
    const num = (x: any) => resolveConstant(x, new Map(), new Set());
    const preimage = affinePreimage(lo, hi, num(affine.shift), num(affine.scale));
    if (!preimage) return null;
    [lo, hi] = preimage;
    baseIR = affine.leaf;
  }
  const base = constantLeafParams(baseIR);
  if (!base) return null;
  const forwardCdf = require('./forward-cdf.ts');
  // Eleven registered continuous kernels have no CDF row (GeneralizedNormal,
  // VonMises, the §09 HEP densities, Dirac), so this is a real decline and not
  // a formality.
  if (!forwardCdf.hasCdf(base.kernel)) return null;
  const Z = forwardCdf.intervalProbability(base.kernel, base.input, lo, hi);
  // §06 normalize leaves the result undefined at Z = 0, and the callers all
  // have their own loud refusal for a non-finite −log Z; decline rather than
  // emit a literal that makes the shift ±∞ from inside an algebraic sum, where
  // one zero-mass component would poison a mixture whose other components are
  // fine.
  if (!(Z > 0) || !Number.isFinite(Z)) return null;
  return { kind: 'lit', value: Z };
}

// A continuous scalar distribution leaf whose every parameter is a CONSTANT,
// as `{ kernel, input }` keyed by the SPEC parameter names — the keys
// `forward-cdf`'s CDF table reads. null for anything else.
//
// Parameters bind through `leaf-params.leafParamIRs`, the shared §04 spelling
// rule: reading `kwargs` alone declines the POSITIONAL spelling
// `Normal(0.0, 1.0)` and mis-keys an alias, so two spellings of one measure
// would take different mass routes and disagree — measured: the positional
// mixture kept the θ-constant bake (−5.7411 at θ = 0.9 against the exact
// −7.6256546896974614) while the keyword spelling of the same model was exact.
function constantLeafParams(ir: any, resolve?: (x: any) => any): { kernel: string; input: Record<string, number> } | null {
  const { leafParamIRs } = require('./leaf-params.ts');
  const bound = leafParamIRs(ir);
  if (!bound) return null;
  const entry = bound.entry;
  // A DISCRETE base's restricted mass counts the atoms in S, which the
  // continuous CDF difference gets wrong (it drops an atom on a closed lower
  // end). Decline: the materialised mass route counts atoms exactly.
  if (entry.discrete) return null;
  const { resolveConstant } = require('./ir-shared.ts');
  const num = (x: any) => {
    const v = resolve ? resolve(x) : resolveConstant(x, new Map(), new Set());
    return typeof v === 'number' ? v : NaN;
  };
  // `Uniform` declares one parameter, `support`, and takes its bounds from an
  // `interval` inside it (sampler-registry's `customResolveParams`), while the
  // CDF row reads `lo`/`hi`. Map it here so a truncated Uniform is not the one
  // hole in this arm's accepted set.
  if (ir.op === 'Uniform') {
    const sup = require('./let-view.ts').topOf(bound.paramIRs[0]);
    if (!sup || sup.kind !== 'call' || sup.op !== 'interval'
        || !Array.isArray(sup.args) || sup.args.length !== 2) return null;
    const lo = num(sup.args[0]);
    const hi = num(sup.args[1]);
    if (!Number.isFinite(lo) || !Number.isFinite(hi)) return null;
    return { kernel: 'Uniform', input: { lo, hi } };
  }
  const input: Record<string, number> = {};
  for (let i = 0; i < entry.params.length; i++) {
    const v = num(bound.paramIRs[i]);
    // A parameter that moves with a latent has no constant here, so the whole
    // arm declines and the caller keeps its existing route.
    if (!Number.isFinite(v)) return null;
    input[entry.params[i]] = v;
  }
  return { kernel: bound.kernel, input };
}

function intervalIR(lo: number, hi: number) {
  const posInf = { kind: 'const', name: 'inf' };
  const args = [lo, hi].map(value => value === Infinity ? posInf : value === -Infinity
    ? { kind: 'call', op: 'neg', args: [posInf] } : { kind: 'lit', value });
  return { kind: 'call', op: 'interval', args };
}

// A strictly increasing n-tuple chooses n distinct atoms once each.
// e[j] is the log of the jth elementary symmetric sum of their masses.
type OrderedDraw = {
  lo: number; inclusion: Float64Array[]; rates?: number[];
  continuous?: any; locations?: number[]; map?: (k: number) => number;
};
// Update backwards so each point enters at most once. Retain the
// conditional inclusion probabilities only for drawing.
function includePoint(e: Float64Array, lp: number, top: number, draw?: OrderedDraw) {
  const { logadd } = require('./discrete-product.ts');
  const row = draw && new Float64Array(top + 1);
  for (let j = top; j > 0; j--) {
    const included = lp + e[j - 1];
    e[j] = logadd(e[j], included);
    if (row && included !== -Infinity) row[j] = Math.exp(included - e[j]);
  }
  if (row) draw!.inclusion.push(row);
}

function orderedCountLogMass(atoms: any, n: number, draw?: OrderedDraw, weighted?: any, ctx?: any): number | null {
  const { support, LOG_TOL, MAX_TERMS } = require('./discrete-product.ts');
  const { builtinLogdensityof } = require('./density-prims.ts');
  const { kernel, input, lo, hi, logFactor } = atoms;
  if (hi - lo + 1 < n) return -Infinity;
  if (draw) draw.lo = lo;
  const right = support(atoms).right;
  // Callable weights change the tail ratio. Sum successive blocks
  // with the ordinary scalar normalizer and bound the whole suffix.
  const block = (a: number, b: number, visit?: any) => {
    const cut = intervalIR(a, b);
    const law = { kind: 'call', op: 'truncate', args: [weighted, cut] };
    return require('./mat-density.ts').fixedComponentLogMass(law, ctx, visit);
  };
  let end = lo - 1;
  const terms = new Map<number, number>();
  if (n > MAX_TERMS) throw new Error('ordered count sum exceeds the work limit');
  const e = new Float64Array(n + 1).fill(-Infinity);
  e[0] = 0;
  for (let k = lo; k <= hi; k++) {
    if ((k - lo) * n >= MAX_TERMS || !Number.isSafeInteger(k)) throw new Error('ordered count sum exceeds the work limit');
    if (weighted && k > end) {
      end = Math.min(hi, k + Math.max(n, k - lo) - 1);
      terms.clear();
      if (block(k, end, (i: number, lp: number) => terms.set(i, lp)) == null) return null;
    }
    const lp = weighted ? (terms.get(k) ?? -Infinity) : builtinLogdensityof(kernel, input, k);
    const top = Math.min(n, k - lo + 1);
    includePoint(e, lp, top, draw);
    if (hi === Infinity) {
      let tail;
      if (weighted) {
        if (k !== end) continue;
        const rest = block(k + 1, Infinity);
        if (rest == null) return null;
        if (rest === -Infinity) break;
        tail = rest - logFactor;
      } else {
        const ratio = right(k);
        if (ratio >= 0) continue;
        tail = lp + ratio - Math.log(-Math.expm1(ratio));
      }
      // Log concavity gives e_{n-j}/e_n <= (e_{n-1}/e_n)^j.
      // Thus including the tail increases e_n by at most a factor
      // exp(tailMass * e_{n-1}/e_n).
      if (tail + e[n - 1] - e[n] < LOG_TOL) break;
    }
  }
  return e[n] + n * logFactor;
}

// The continuous part of mass c contributes c^j/j! to the jth strict
// order. Each distinct point of mass p then contributes a factor (1+p*z)
// to the generating series, since an ordered tuple can use it only once.
function orderedMixture(terms: any[], n: number, ctx: any, draw?: OrderedDraw): number | null {
  const { logadd, MAX_TERMS } = require('./discrete-product.ts');
  const { fixedComponentLogMass } = require('./mat-density.ts');
  const continuous = [], points = new Map<number, number>();
  let c = -Infinity;
  for (let term of terms) {
    let factor = 0;
    for (;;) {
      const shift = fixedLogFactor(term, ctx.fixedValues, true);
      if (shift == null) break;
      factor += shift;
      term = term.args[1];
    }
    if (factor === -Infinity) continue;
    if (term.op === 'Dirac') {
      const x = require('./ir-shared.ts').resolveConstant(term.kwargs?.value ?? term.args[0],
        ctx.bindings ?? new Map(), new Set(), ctx.fixedValues);
      if (!Number.isFinite(x)) return null;
      points.set(x, logadd(points.get(x) ?? -Infinity, factor));
    } else {
      if (!require('./tilt.ts').continuousScalar(term, false) && !scalarInterval(term, ctx.fixedValues)) return null;
      const mass = fixedComponentLogMass(term, ctx);
      if (mass == null) return null;
      if (mass === -Infinity) continue;
      c = logadd(c, mass + factor);
      continuous.push(factor === 0 ? term : { kind: 'call', op: 'logweighted', args: [{ kind: 'lit', value: factor }, term] });
    }
  }
  if (!points.size) return n*c - require('./tilt.ts').logFactorial(n);
  if (n*points.size > MAX_TERMS) throw new Error('ordered point sum exceeds the work limit');
  const e = new Float64Array(n + 1);
  for (let j = 1; j <= n; j++) e[j] = e[j-1] + c - Math.log(j);
  for (const lp of points.values()) includePoint(e, lp, n, draw);
  if (draw) {
    draw.locations = [...points.keys()];
    if (continuous.length) draw.continuous = continuous.length === 1 ? continuous[0]
      : { kind: 'call', op: 'superpose', args: continuous };
  }
  return e[n];
}

function orderedProductLogMass(law: any, n: number, ctx: any, draw?: OrderedDraw): number | null {
  law = massForm(law, ctx.fixedValues, ctx.bindings);
  const factor = fixedLogFactor(law, ctx.fixedValues, true);
  if (law.op === 'normalize' || factor != null) {
    const base = law.args[factor == null ? 0 : 1];
    const mass = orderedProductLogMass(base, n, ctx, draw);
    if (mass == null) return null;
    const divisor = factor == null ? require('./mat-density.ts').fixedComponentLogMass(base, ctx) : -factor;
    if (divisor == null) return null;
    if (factor == null && !Number.isFinite(divisor)) throw new Error('normalize: total mass must be positive and finite (spec §06)');
    return mass - n * divisor;
  }
  const terms = additiveTerms(law);
  if (terms) return orderedMixture(terms, n, ctx, draw);
  const { discreteInterval } = require('./discrete-product.ts');
  const weighted = ['weighted', 'logweighted'].includes(law.op) && law.args[0]?.op === 'functionof' ? law : null;
  const atoms = discreteInterval(weighted ? law.args[1] : law, ctx.fixedValues);
  if (atoms) return orderedCountLogMass(atoms, n, draw, weighted, ctx);
  if (law.op === 'Dirac') return n === 1 ? 0 : -Infinity;
  if (law.op === 'pushfwd') {
    const base = law.args[1], forward = law.bijection?.fForward;
    const affine = forward && require('./weight-breakpoints.ts').fixedAffine(forward.body, forward.paramName);
    const counts = affine?.scale && discreteInterval(base, ctx.fixedValues);
    if (counts) {
      if (draw) draw.map = k => affine.scale*k + affine.shift;
      return orderedCountLogMass(counts, n, draw);
    }
    // Clamping an atomless variable folds a whole tail into one atom.
    const fn = law.args[0].kind === 'ref' ? ctx.bindings?.get(law.args[0].name)?.ir : law.args[0];
    const body = fn?.body;
    if (['min', 'max'].includes(body?.op) && body.args.length === 2) {
      const i = body.args.findIndex((a: any) => a.kind === 'ref' && a.name === fn.params[0]);
      if (i < 0) return null;
      const value = require('./ir-shared.ts').resolveConstant(body.args[1-i],
        ctx.bindings ?? new Map(), new Set(), ctx.fixedValues);
      if (!Number.isFinite(value)) return null;
      const intervals = [intervalIR(-Infinity, value), intervalIR(value, Infinity)];
      if (body.op === 'min') intervals.reverse();
      const cut = (region: any) => ({ kind: 'call', op: 'truncate', args: [base, region] });
      const lp = require('./mat-density.ts').fixedComponentLogMass(cut(intervals[0]), ctx);
      if (lp == null) return null;
      const point = { kind: 'call', op: 'Dirac', args: [{ kind: 'lit', value }] };
      return orderedMixture([cut(intervals[1]), { kind: 'call', op: 'logweighted',
        args: [{ kind: 'lit', value: lp }, point] }], n, ctx, draw);
    }
  }
  return orderedMixture([law], n, ctx, draw);
}

// Resolve a fixed vector broadcast to the same scalar factors for
// integration and drawing from per-coordinate restrictions.
function broadcastFactors(base: any, ctx: any): any[] | null {
  const { resolveIRToValue } = require('./ir-shared.ts');
  const { leafParamIRs } = require('./leaf-params.ts');
  const p = leafParamIRs({ ...base, op: base.args[0].name, args: base.args.slice(1) });
  if (!p) return null;
  const { cellAccessor, resolveBroadcastAxes } = require('./kernel-broadcast-axes.ts');
  const inputs: { name: string; collectionAxes: number[]; accessor: (i: number, j: number) => number }[] = [];
  for (const [k, x] of p.paramIRs.entries()) {
    let value;
    try { value = resolveIRToValue(x, ctx.bindings, ctx.fixedValues, true); }
    catch { return null; }
    const { axes, accessor } = cellAccessor(value, false, 1);
    inputs.push({ name: p.entry.params[k], collectionAxes: axes, accessor });
  }
  const { axes, strides } = resolveBroadcastAxes(inputs);
  if (axes.length !== 1) return null;
  const laws = [];
  for (let i = 0; i < axes[0]; i++) {
    const args = [];
    for (const { name, accessor } of inputs) {
      const value = accessor(0, i * strides[name][0]);
      if (!Number.isFinite(value)) return null;
      args.push({ kind: 'lit', value });
    }
    laws.push({ kind: 'call', op: p.kernel, args });
  }
  return laws;
}

// Independent continuous coordinates have Pr(X < Y) = E[F_X(Y)].
// Distinct laws need their own ordering probability, not a permutation
// factor. Integrating over the probability coordinate retains both tails.
function orderedPairLogMass(laws: any[], num: (x: any) => any): number | null {
  const [x, y] = laws.map(law => constantLeafParams(law, num));
  const { cdf, hasCdf } = require('./forward-cdf.ts');
  const { QUANTILE } = require('./inverse-cdf.ts');
  if (!x || !y || !hasCdf(x.kernel) || !QUANTILE[y.kernel]) return null;
  for (const { kernel, input } of [x, y]) {
    if (kernel !== 'Uniform') require('./param-domains.ts').checkParams(kernel, Object.keys(input), input);
    else if (!(input.hi > input.lo)) return null;
  }
  if (x.kernel === 'Normal' && y.kernel === 'Normal') {
    return require('./special-functions.ts').log_ndtr(
      (y.input.mu - x.input.mu) / Math.hypot(x.input.sigma, y.input.sigma));
  }
  const { endpointIntegral } = require('./scalar-quadrature.ts');
  const failure = () => engineLimitation('the order probability of two independent laws', 'totalmass');
  const at = (u: number) => cdf(x.kernel, QUANTILE[y.kernel](u, y.input), x.input);
  const p = endpointIntegral((u: number) => (at(u/2) + at(1-u/2)) / 2, 1e-12, false, failure);
  if (!(p > 0)) {
    const a = scalarInterval(laws[0]), b = scalarInterval(laws[1]);
    if (!a || !b || a.lo < b.hi) throw failure();
  }
  return Math.log(p);
}

// For independent scalar coordinates the integral over a box factors. Resolve
// fixed parameters only. A moving bound or parameter needs a per-draw mass.
function productBoxLogMass(ir: any, ctx: any = {}, draw?: OrderedDraw): number | null {
  if (ir?.op !== 'truncate') return null;
  const [base, cut] = ir.args;
  const factor = fixedLogFactor(base, ctx.fixedValues, true);
  if (factor != null) {
    const inner = productBoxLogMass({ ...ir, args: [base.args[1], cut] }, ctx, draw);
    return inner == null ? null : factor + inner;
  }
  const { resolveConstant } = require('./ir-shared.ts');
  const { resolveSupport, supportArg, logVolume } = require('./reference-support.ts');
  const num = (x: any) => resolveConstant(x, ctx.bindings ?? new Map(), new Set(), ctx.fixedValues);
  const support = (x: any) => resolveSupport(x, num, (r: any) => ctx.bindings?.get(r.name)?.ir);
  const box = support(cut);
  const ordered = box?.kind === 'vectorset' && box.set === 'ordered';
  if (!box || !ordered && !['power', 'product'].includes(box.kind)) return null;
  const width = (s: any) => s?.kind === 'power' ? s.n : s?.parts?.length;
  const axis = (s: any, i: number) => s.kind === 'power' ? s.elem : s.parts[i];
  const n = ordered ? box.n : width(box);
  const { hasCdf, logIntervalProbability } = require('./forward-cdf.ts');
  const interval = (b: any, a: any, uniform: boolean) => {
    if (b?.kind !== 'interval' || !(b.lo < b.hi)) return null;
    const vol = logVolume({ kind: 'interval', lo: Math.max(b.lo, a.lo), hi: Math.min(b.hi, a.hi) });
    return uniform ? (Number.isFinite(logVolume(b)) ? vol - logVolume(b) : null) : vol;
  };
  const cell = (law: any, a: any): number | null => {
    const shift = fixedLogFactor(law, ctx.fixedValues, true);
    if (shift != null) {
      const inner = cell(law.args[1], a);
      return inner == null ? null : shift + inner;
    }
    if (law.op === 'Uniform' || law.op === 'Lebesgue') {
      return interval(support(supportArg(law)), a, law.op === 'Uniform');
    }
    const p = constantLeafParams(law, num);
    if (p && hasCdf(p.kernel)) return logIntervalProbability(p.kernel, p.input, a.lo, a.hi);
    const region = intervalIR(a.lo, a.hi);
    return require('./mat-density.ts').fixedComponentLogMass({ kind: 'call', op: 'truncate', args: [law, region] }, ctx);
  };
  let same = false;
  let mass: (i: number, a: any) => number | null;
  // A common interval and strict ordering commute. Restrict each
  // coordinate before accounting for ties and permutations.
  if (base.op === 'truncate' && base.args[1]?.op === 'ordered' && box.kind === 'power'
      && cut.op === 'cartpow' && base.args[0]?.op === 'iid' && iidCount(base.args[0]) === n
      && num(base.args[1].args[0]) === n) {
    const law = { kind: 'call', op: 'truncate', args: [base.args[0].args[0], cut.args[0]] };
    const mass = orderedProductLogMass(law, n, ctx, draw);
    if (draw && !draw.inclusion.length) draw.continuous = law;
    return mass;
  }
  if (base.op === 'iid' && iidCount(base) === n) {
    if (ordered) return orderedProductLogMass(base.args[0], n, ctx, draw);
    same = true;
    mass = (_, a) => cell(base.args[0], a);
  } else if (base.op === 'joint' && base.args?.length === n && !base.fields?.length) {
    if (ordered) return !draw && n === 2 ? orderedPairLogMass(base.args, num) : null;
    mass = (i, a) => cell(base.args[i], a);
  } else if (!ordered && (base.op === 'Uniform' || base.op === 'Lebesgue')) {
    const s = support(supportArg(base));
    if (width(s) !== n) return null;
    same = s.kind === 'power';
    mass = (i, a) => interval(axis(s, i), a, base.op === 'Uniform');
  } else if (isProbabilityBroadcast(base)) {
    const laws = broadcastFactors(base, ctx);
    if (!laws || laws.length !== n) return null;
    if (ordered) {
      if (laws.every(law => law.args.every((x: any, i: number) => x.value === laws[0].args[i].value))) {
        return orderedProductLogMass(laws[0], n, ctx, draw);
      }
      // In an exponential race, each next index wins with its rate
      // divided by the remaining total. The waiting times are independent.
      if (laws[0].op !== 'Exponential') return !draw && n === 2 ? orderedPairLogMass(laws, num) : null;
      let total = 0, logMass = 0;
      const rates = new Array(n);
      for (let i = n - 1; i >= 0; i--) {
        const rate = laws[i].args[0].value;
        if (!(rate > 0)) return null;
        total += rate;
        rates[i] = total;
        logMass += Math.log(rate) - Math.log(total);
      }
      if (draw) draw.rates = rates;
      return logMass;
    }
    mass = (i, a) => cell(laws[i], a);
  } else return null;
  let sum = 0;
  for (let i = 0; i < n; i++) {
    const a = axis(box, i);
    if (a.kind !== 'interval' || !(a.lo <= a.hi)) return null;
    const logMass = mass(i, a);
    if (logMass == null || Number.isNaN(logMass)) return null;
    if (same && box.kind === 'power') return n * logMass;
    sum += logMass;
  }
  return sum;
}

// A pooled ensemble mass can only serve as a constant density divisor when
// the unresolved measure has no parameter dependence. Run this after the
// supported algebraic and quadrature builders, which can retain that
// dependence explicitly. A miss here is a support limit, not proof that the
// integral varies: refuse conservatively instead of changing likelihood ratios.
//
// The refusal is an ENGINE LIMITATION, not a model error: §06 defines
// normalize(M) as M shifted by −log totalmass(M) at the SCORED θ, so a
// θ-dependent mass is perfectly valid FlatPPL. Only this engine's mass
// builders fall short of it, so the error carries the `ENGINE_LIMITATION`
// code (see `limitations.ts`) and names the route that hit the gap. Both
// callers reach the same construct by different paths, so `route` is theirs
// to supply.
function assertFixedMassFallback(inner: any, ctx: any, route: string): void {
  const { walkIRScoped } = require('./ir-walk.ts');
  const { isCallableLikeBindingType } = require('./ir-shared.ts');
  const seen = new Set<string>();
  const unresolved = new Set<string>();
  const visit = (ir: any, scope: Set<string>) => {
    walkIRScoped(ir, (n: any, shadowed: Set<string>) => {
      // Ref-headed calls hold their target outside the walker's IR children.
      const ref = n.kind === 'ref' ? n : n.kind === 'call' ? n.target : null;
      if (!ref || ref.ns !== 'self' || shadowed.has(ref.name)) return;
      if (ctx && ctx.fixedValues && ctx.fixedValues.has(ref.name)) return;
      const b = ctx && ctx.bindings && ctx.bindings.get(ref.name);
      if (b && isCallableLikeBindingType(b.type) && b.ir) {
        // A callable's free captures still belong to the enclosing measure.
        // Keep boundary shadowing when following the referenced definition.
        const key = ref.name + '\0' + [...shadowed].sort().join('\0');
        if (!seen.has(key)) {
          seen.add(key);
          visit(b.ir, shadowed);
        }
        return;
      }
      unresolved.add(ref.name);
    }, scope);
  };
  visit(inner, new Set());
  if (unresolved.size > 0) {
    throw engineLimitation(
      'normalize over a parameter-dependent total mass', route,
      'unresolved: ' + [...unresolved].sort().join(', ')
      + '; a pooled divisor would change likelihood ratios, spec §06');
  }
}

// `truncateMassLit` is exported for derivations.ts's `closedFormLogTotalmass`,
// which certifies a dropped structural-projection component's total mass and
// needs the same exact CDF difference. The two callers must not diverge: one
// arm computing M(S) means one accepted set and one refusal boundary.
// Materialise each fallback normalizer's inner measure once. A normalizer
// inside an applied kernel names a module binding that reads the kernel's
// boundary, so it carries its substituted inner IR instead (clm.ts).
function massFromMeasures(nodes: any[], ctx: any): Promise<any[]> {
  const byName = new Map<string, Promise<any>>();
  return Promise.all(nodes.map((node: any) => {
    if (node.massFrom.ir) return require('./materialiser.ts').materialiseMeasureIR(node.massFrom.ir, ctx);
    const name = node.massFrom.ref;
    if (!byName.has(name)) byName.set(name, Promise.resolve(ctx.getMeasure(name)));
    return byName.get(name);
  }));
}

module.exports = { broadcastFactors, productBoxLogMass, totalMassExpr, logTotalMassExpr, positiveCountLogMassExpr,
  truncateMassLit, assertFixedMassFallback, canDeferTruncateNormalizer, massFromMeasures,
  scalarAffinePushfwd, affinePreimage, isProbabilityBroadcast, fixedLogFactor, scalarInterval, checkWeightSupport,
  additiveTerms, emptyRestriction, retainedPoint, massForm, iidCount };
