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
  if (allowZero && ir.op === 'weighted') require('./materialiser-shared.ts').checkWeight(w);
  if (allowZero && ir.op === 'logweighted' && Number.isNaN(w)) invalidWeight(true);
  if (allowZero && w === (ir.op === 'weighted' ? 0 : -Infinity)) return -Infinity;
  if (!Number.isFinite(w) || (ir.op === 'weighted' && w <= 0)) return null;
  return ir.op === 'weighted' ? Math.log(w) : w;
}

function fixedExpression(node: any, fixedValues?: any) {
  const { createIRMapper } = require('./ir-walk.ts');
  const expand = createIRMapper((n: any): any => {
    if (n?.kind !== 'ref' || n.ns !== 'self') return n;
    const expr = fixedValues?.expression?.(n.name);
    return expr ? expand(expr) : n;
  });
  return expand(node);
}

/** §06. For support checks, keep the expression that defined a finite
 * endpoint. The quadrature and the sampler still use numeric bounds. */
function boundaryExpressions(region: any, bounds: number[], fixedValues?: any) {
  const set = region?.op === 'let' ? require('./let-view.ts').letView(region).expand() : region;
  if (set?.op !== 'interval' || set.args.every((n: any) => n.kind === 'lit')) return;
  return (x: number) => {
    const edge = set.args[bounds.indexOf(x)];
    if (!edge || edge.kind === 'lit') return;
    return fixedExpression(edge, fixedValues);
  };
}

interface ScalarInterval {
  boundary?: (x: number) => any;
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
    const edge = boundaryExpressions(ir.args[1], cut, fixedValues);
    return base && { ...base, lo: Math.max(base.lo, cut[0]), hi: Math.min(base.hi, cut[1]),
      boundary: x => cut.includes(x) ? edge?.(x) : base.boundary?.(x) };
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
    return { ...base, boundary: undefined, lo: Math.min(a, b), hi: Math.max(a, b),
      forward: x => apply(base.forward(x)),
      inverse: y => base.inverse(((exp ? Math.log(y) : y) - map.shift) / map.scale) };
  }
  const identity = (x: number) => x;
  const leaf = { leaf: ir, logFactor: 0, forward: identity, inverse: identity };
  if (ir?.op === 'GeneralizedNormal') return { ...leaf, lo: -Infinity, hi: Infinity };
  if (ir?.op === 'VonMises') {
    const params = require('./leaf-params.ts').leafParamIRs(ir);
    const mu = num(params?.paramIRs[0]);
    return Number.isFinite(mu) ? { ...leaf, lo: mu - Math.PI, hi: mu + Math.PI } : null;
  }
  if (ir?.op === 'Pareto') {
    const params = require('./leaf-params.ts').leafParamIRs(ir);
    const scale = num(params?.paramIRs[params.entry.params.indexOf('scale')]);
    return scale > 0 ? { ...leaf, lo: scale, hi: Infinity } : null;
  }
  if (ir?.op === 'Uniform' || ir?.op === 'Lebesgue') {
    const region = require('./reference-support.ts').supportArg(ir);
    const bounds = regionBounds(region, num);
    if (!bounds || bounds.some((x: any) => x == null)) return null;
    return { ...leaf, lo: bounds[0], hi: bounds[1], boundary: boundaryExpressions(region, bounds, fixedValues) };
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
    const descriptor = shared.parseSetIR(cut, ctx.bindings, ctx.fixedValues);
    if (typeof value === 'boolean') value = Number(value);
    if (descriptor?.kind === 'booleans') return value === 0 || value === 1;
    const bounds = shared.scalarSetBounds(descriptor);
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
  return leaf.kernel !== 'Uniform' || leaf.input.lo < leaf.input.hi;
}

function additiveTerms(ir: any): any[] | null {
  return ir?.op === 'superpose' ? ir.args
    : ir?.op === 'select' && ir.logweights == null && ir.selectorName == null ? ir.branches : null;
}

// Partition an image restriction into disjoint source intervals. Keep
// the image on each piece for any outer weight. In particular |x| <= h
// is a single interval, so a point at zero is never counted twice.
function restrictImage(image: any, region: any, fixedValues: any, bindings: any) {
  const fn = image.args[0].kind === 'ref' ? bindings?.get(image.args[0].name)?.ir : image.args[0];
  if (fn?.params?.length !== 1) return null;
  const source = image.args[1];
  const { parseSetIR, scalarSetBounds } = require('./ir-shared.ts');
  const bounds = scalarSetBounds(parseSetIR(region, bindings, fixedValues));
  const continuous = scalarInterval(source, fixedValues);
  if (!bounds || bounds.integer || !continuous && (bounds.loOpen
      || !require('./discrete-product.ts').discreteInterval(source, fixedValues))) return null;
  let { lo, hi } = bounds, body = fn.body;
  const wave = body.op === 'sin' || body.op === 'cos';
  const step = body.op === 'floor';
  if (body.op === 'pow' && body.args[1]?.value === 2) {
    body = body.args[0];
    lo = Math.sqrt(Math.max(0,lo));
    hi = hi < 0 ? -1 : Math.sqrt(hi);
  } else if (body.op !== 'abs' && !step && !wave) return null;
  if ((step || wave) && !continuous) return null;
  const line = require('./weight-breakpoints.ts').fixedAffine(
    wave || step || body.op === 'abs' ? body.args[0] : body, fn.params[0]);
  if (!line?.scale) return null;
  const piece = (a: number, b: number) => {
    const x = (a-line.shift)/line.scale, y = (b-line.shift)/line.scale;
    const set = intervalIR(Math.min(x,y), Math.max(x,y));
    return { ...image, args: [fn, { kind: 'call', op: 'truncate', args: [source, set] }] };
  };
  if (wave && continuous) {
    // Each period has one increasing and one decreasing branch.
    const a = line.scale*continuous.lo + line.shift, b = line.scale*continuous.hi + line.shift;
    const phase = body.op === 'sin' ? Math.PI/2 : 0, period = 2*Math.PI;
    const start = Math.floor((Math.min(a,b)-phase)/period), end = Math.floor((Math.max(a,b)-phase)/period);
    if (!Number.isSafeInteger(start) || !Number.isSafeInteger(end)
        || end-start >= require('./discrete-product.ts').MAX_TERMS) return null;
    const parts = [];
    const lower = Math.acos(Math.min(1,hi)), upper = Math.acos(Math.max(-1,lo));
    if (lower < upper) for (let k = start; k <= end; k++) {
      const t = phase + k*period;
      parts.push(piece(t+lower,t+upper),piece(t+period-upper,t+period-lower));
    }
    return { kind: 'call', op: 'superpose', args: parts };
  }
  if (step) {
    lo = Math.ceil(lo);
    hi = Math.floor(hi);
  }
  if (lo > hi || !step && hi < 0) return { kind: 'call', op: 'superpose', args: [] };
  if (step) return piece(lo,hi+1);
  if (lo <= 0) return piece(-hi,hi);
  return { kind: 'call', op: 'superpose', args: [piece(-hi,-lo),piece(lo,hi)] };
}

// §06. Distribute restrictions and weights over addition. A restriction
// acts on the base, and successive weights multiply on the same variate.
function massForm(ir: any, fixedValues?: any, bindings?: any): any {
  const cut = ir?.op === 'truncate';
  if (!cut && ir?.op !== 'weighted' && ir?.op !== 'logweighted') return ir;
  const base = massForm(ir.args[cut ? 0 : 1], fixedValues, bindings);
  if (cut && base?.op === 'pushfwd') return restrictImage(base, ir.args[1], fixedValues, bindings) ?? ir;
  const wrap = (m: any) => ({ ...ir, args: cut ? [m, ir.args[1]] : [ir.args[0], m] });
  const terms = additiveTerms(base);
  if (terms) return { kind: 'call', op: 'superpose', args: terms.map(wrap) };
  // A fixed selector mixes branch integrals in the same proportions as
  // the original measure. A live indicator must retain its dependence.
  if ((cut || ir.args[0]?.op === 'functionof') && base?.op === 'select' && base.selectorName
      && base.logweights?.length === base.branches.length) {
    const parts = [];
    for (const [i,logWeight] of base.logweights.entries()) {
      if (logWeight.op !== 'log') return ir;
      const p = require('./ir-shared.ts').resolveConstant(logWeight.args[0],bindings ?? new Map(),new Set(),fixedValues);
      if (p == null || !(p >= 0 && p <= 1)) return ir;
      if (p) parts.push({ kind: 'call', op: 'logweighted',
        args: [{ kind: 'lit', value: Math.log(p) },wrap(base.branches[i])] });
    }
    return { kind: 'call', op: 'superpose', args: parts };
  }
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
    if (!scalarInterval(leaf, fixedValues) && !additiveTerms(leaf)
        && (base.bijection?.fInv || !require('./discrete-product.ts').discreteInterval(leaf, fixedValues))) return ir;
    // A total mass needs only the forward map, even for many-to-one images.
    const map = base.args[0]?.kind === 'ref' ? bindings?.get(base.args[0].name)?.ir : base.args[0];
    const forward = base.bijection?.fForward
      ?? (map?.op === 'functionof' && map.params.length === 1 && { body: map.body, paramName: map.params[0] });
    if (!forward) return ir;
    // An exponential waiting time in whole bins is geometric:
    // Pr(floor(aX) ≥ k) = exp(-rate*k/a).
    if (forward.body?.op === 'floor' && base.args[1].op === 'Exponential') {
      const line = require('./weight-breakpoints.ts').fixedAffine(forward.body.args[0],forward.paramName);
      const p = constantLeafParams(base.args[1]);
      if (line?.scale > 0 && line.shift === 0 && p && p.input.rate > 0) {
        const value = -Math.expm1(-p.input.rate/line.scale);
        if (value > 0 && value < 1) return wrap({ kind: 'call', op: 'Geometric', args: [{ kind: 'lit', value }] });
      }
    }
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

function negativeAffine(scale: number, shift: number, lo: number, hi: number) {
  if (!(lo < hi)) return false;
  if (!scale) return shift < 0;
  const end = scale > 0 ? lo : hi;
  if (!Number.isFinite(end)) return true;
  if (scale * end + shift >= 0) return false;
  // A rounded endpoint alone (e.g. 0.3 − 0.1·3) can appear negative.
  // Confirm the sign inside the negative part of the interval.
  const x = end / 2 + Math.max(lo, Math.min(-shift / scale, hi)) / 2;
  return lo < x && x < hi && scale * x + shift < 0;
}

// Check the endpoints and, for a convex quadratic, the interior vertex.
// When cancellation obscures the sign, use the original decimal expression.
function negativeQuadratic(a: number, b: number, c: number, lo: number, hi: number): boolean | null {
  if (a === 0) return negativeAffine(b, c, lo, hi);
  if (a > 0 && b === 0 && c >= 0) return false;
  if (a > 0 && 2*a*lo < -b && -b < 2*a*hi) {
    const d = 4*a*c - b*b;
    return Math.abs(d) > 4*Number.EPSILON*(Math.abs(4*a*c) + b*b) ? d < 0 : null;
  }
  for (const x of [lo, hi]) {
    if (!Number.isFinite(x)) {
      if (a < 0) return true;
      continue;
    }
    const w = (a*x + b)*x + c;
    if (Math.abs(w) <= 4*Number.EPSILON*((Math.abs(a*x)+Math.abs(b))*Math.abs(x)+Math.abs(c))) return null;
    if (w < 0) return true;
  }
  return false;
}

// Horner interval evaluation can certify a positive weight without
// isolating its stationary points. Split loose bounds, then leave zeros
// and cancellation to the full decimal check.
function positivePolynomial(c: number[], lo: number, hi: number, splits: number): boolean {
  let lower = c[c.length - 1], upper = lower;
  const radius = Math.max(Math.abs(lo), Math.abs(hi));
  let scale = Math.abs(lower);
  for (let j = c.length - 2; j >= 0; j--) {
    const l = lower * lo, r = lower * hi, s = upper * lo, t = upper * hi;
    lower = Math.min(l, r, s, t) + c[j];
    upper = Math.max(l, r, s, t) + c[j];
    scale = scale * radius + Math.abs(c[j]);
  }
  if (lower > (2 * c.length * Number.EPSILON) * scale) return true;
  if (!splits || !(upper > 0) || !Number.isFinite(scale)) return false;
  const mid = lo / 2 + hi / 2;
  return mid > lo && mid < hi && positivePolynomial(c, lo, mid, splits - 1)
    && positivePolynomial(c, mid, hi, splits - 1);
}

function invalidWeight(log: boolean): never {
  const err: any = new Error(log ? 'logweighted: the log weight is NaN on a set of positive mass'
    : 'weighted: §06 requires a non-negative weight throughout the support. The integral cannot use negative or NaN weights.');
  err.modelRefusal = true;
  throw err;
}

type WeightFrame = { refArrays: any; N: number; baseEnv?: any; overlay?: any };
type SupportCheck = (frame: WeightFrame) => void;
const liveChecks = new WeakMap<object, SupportCheck>();

/** §06. A fixed non-negative polynomial factor can have isolated zeros.
 * Removing it preserves the sign test almost everywhere on an interval.
 * Keep the original weight for the mass and the point density. */
function varyingSign(body: any, param: string, lo: number, hi: number): any {
  const { polynomialCoefficients, negativeMinimum, decimalWeight } = require('./weight-breakpoints.ts');
  const strip = (n: any): any => {
    if (n.op === 'exp' && polynomialCoefficients(n.args[0],param,undefined,true)) return null;
    if (n.op === 'mul') {
      const a = strip(n.args[0]), b = strip(n.args[1]);
      return !a ? b : !b ? a : { ...n, args: [a, b] };
    }
    const p = polynomialCoefficients(n, param);
    if (!p || !p.some((c: any) => Math.abs(decimalWeight(c, param, 0)) > 0)) return n;
    return negativeMinimum(n, param, lo, hi) ? n : null;
  };
  return strip(body) ?? body;
}

// Strictly increasing functions preserve the sign of a difference,
// even where both operands round to the same floating-point endpoint.
function sameSign(body: any, axis?: WeightAxis) {
  const { edgeDifference } = require('./weight-breakpoints.ts');
  const signs = new Map<any,any>();
  const signOf = (n:any):any => {
    if (signs.has(n)) return signs.get(n);
    let result = n;
    if (axis && ['exp','invlogit','invprobit','softplus'].includes(n.op)
        && require('./weight-breakpoints.ts').weightRange(n.args[0], axis.name, axis.lo, axis.hi, undefined, true)) {
      result = { kind: 'lit', value: 1 };
    } else if (n.op === 'mul' || n.op === 'divide') {
      const [x,y] = n.args, a = signOf(x), b = n.op === 'mul' ? signOf(y) : y;
      if (a !== x || b !== y) result = { ...n, args: [a,b] };
    } else if (n.op === 'pow' && Number.isSafeInteger(n.args[1].value) && n.args[1].value % 2 === 1) {
      result = signOf(n.args[0]);
    } else if (n.op === 'sub') {
      const [x,y] = n.args;
      if (x.op === y.op && ['invlogit','exp','softplus','invprobit'].includes(x.op))
        result = edgeDifference(x.args[0],y.args[0]);
      else if (axis && x.value === 1 && y.op === 'exp')
        result = { kind: 'call', op: 'neg', args: y.args };
    }
    signs.set(n,result);
    return result;
  };
  return signOf(body);
}

type WeightAxis = Pick<ScalarInterval, 'lo' | 'hi' | 'boundary'> & { name: string };

/** §06. A negative value on a face of a continuous polynomial extends into
 * the support. On an infinite ray use the leading coefficient instead.
 * For affine dependence this eliminates that coordinate exactly. Keep the
 * last coordinate symbolic to catch arbitrarily short interior intervals. */
function negativeOnSupport(body: any, axes: WeightAxis[], coefficient: (n: any) => any): boolean {
  const { polynomialCoefficients, polynomialTurns, negativeMinimum, boundaryWeight } = require('./weight-breakpoints.ts');
  const { mapIR } = require('./ir-walk.ts');
  // A scalar comparison partitions the support into two open intervals.
  // An isolated endpoint of either interval has zero continuous mass.
  let split: any;
  mapIR(body, (n: any) => {
    if (n?.op === 'ifelse' && !split) split = n;
    return n;
  });
  if (split) {
    const [test, yes, no] = split.args;
    if (!['lt','le','gt','ge'].includes(test.op)) return false;
    const [a,b] = test.args;
    const [ref, cut] = a.kind === 'ref' ? [a,b] : [b,a];
    const axis = axes.find(t => t.name === ref.name);
    if (!axis || ref.kind !== 'ref' || !Number.isFinite(cut.value)) return false;
    const left = (test.op === 'lt' || test.op === 'le') === (ref === a);
    const branch = (value: any, lo: number, hi: number) => lo < hi &&
      negativeOnSupport(mapIR(body, (n: any) => n === split ? value : n),
        axes.map(t => t === axis ? { ...t, lo, hi } : t), coefficient);
    // A computed bound can coincide with the cut even when their
    // floating-point values differ, leaving one branch empty.
    const distance = (x: number) => {
      const edge = axis.boundary?.(x);
      const gap = { kind: 'call', op: 'sub', args: [ref,cut] };
      return (edge && boundaryWeight(gap, (n: any) => n === ref, edge)) ?? x - cut.value;
    };
    return distance(axis.lo) < 0 && branch(left ? yes : no, axis.lo, Math.min(axis.hi, cut.value))
      || distance(axis.hi) > 0 && branch(left ? no : yes, Math.max(axis.lo, cut.value), axis.hi);
  }

  const sign = sameSign(body, axes[0]);
  if (axes.length === 1) {
    const { name, lo, hi } = axes[0];
    return negativeMinimum(sign, name, lo, hi, true, axes[0].boundary, coefficient);
  }
  for (const t of axes) {
    const p = polynomialCoefficients(sign, t.name, undefined, true);
    if (!p) continue;
    const rest = axes.filter(v => v !== t);
    if (p.length === 1) return negativeOnSupport(p[0], rest, coefficient);
    // A derivative independent of the other coordinate gives interior
    // extrema even when the weight is nonlinear in both coordinates.
    const turns = polynomialTurns(sign, t.name, p) ?? [];
    for (const x of [t.lo, ...turns, t.hi]) {
      if (!(t.lo <= x && x <= t.hi)) continue;
      const leading = p[p.length-1];
      const bound = t.boundary?.(x) ?? { kind: 'lit', value: x };
      const edge = Number.isFinite(x)
        ? mapIR(sign, (n: any) => n?.kind === 'ref' && n.name === t.name ? bound : n)
        : x < 0 && p.length % 2 === 0 ? { kind: 'call', op: 'neg', args: [leading] } : leading;
      if (negativeOnSupport(edge, rest, coefficient)) return true;
    }
    if (p.length === 2) return false;
  }
  return false;
}

/** §06. Resolve a scalar law without requesting a density for a record
 * or a deterministic transform. Those need not have densities at all. */
function samplingLaw(name: string, ctx: any) {
  const { terminal } = require('./materialiser-shared.ts').peelAliasNormalize(name, ctx.derivations);
  if (terminal?.kind === 'sample') return terminal.distIR;
  if (terminal?.kind === 'lebesgue') return terminal.measureIR;
  if (terminal?.kind === 'truncate' || terminal?.kind === 'pushfwd') return orchestrator.expandMeasure(name, ctx);
}

/** §06. Sampling ranges over the prior, while a point query supplies its
 * own parameters. Only use actual sampling laws with known intervals.
 * Unresolved supports and other expressions keep their per-point checks. */
function checkSamplingWeights(ir: any, ctx: any, source = (name: string): any => samplingLaw(name, ctx)) {
  const { fixedWeightBody, polynomialCoefficients } = require('./weight-breakpoints.ts');
  const interval = (base: any) => scalarInterval(base?.op === 'normalize' ? base.args[0] : base, ctx.fixedValues);
  const visit = (law: any): void => {
    if (law?.op === 'normalize' || law?.op === 'iid' || law?.op === 'truncate') return visit(law.args[0]);
    if (law?.op === 'joint') return law.fields?.forEach((f: any) => visit(f.value));
    if (law?.op === 'superpose') return law.args.forEach(visit);
    if (law?.op !== 'weighted' && law?.op !== 'logweighted') return;
    const [fn, base] = law.args;
    visit(base);
    const param = fn.op === 'functionof' ? fn.params[0] : '';
    const raw = param ? fn.body : fn;
    const log = law.op === 'logweighted';
    if (log && raw.op !== 'log') return;
    const domain = interval(base);
    if (!domain || !(domain.lo < domain.hi)) return;
    const definitions = new Map<any,any>();
    const body = fixedWeightBody(log ? raw.args[0] : raw, param, ctx.fixedValues, definitions);
    const names = orchestrator.collectSelfRefs(body);
    names.delete(param);
    if (names.size !== 1) return;
    const [name] = names;
    const prior = interval(source(name));
    if (!prior || !(prior.lo < prior.hi)) return;
    const axes = [{ name, lo: prior.lo, hi: prior.hi, boundary: prior.boundary }];
    if (param) axes.unshift({ name: param, lo: domain.lo, hi: domain.hi, boundary: domain.boundary });
    const coefficient = (n: any) => {
      if (!definitions.has(n)) return n;
      const expr = fixedExpression(definitions.get(n), ctx.fixedValues);
      return polynomialCoefficients(expr, '')?.length === 1 ? expr : n;
    };
    if (negativeOnSupport(body, axes, coefficient)) invalidWeight(log);
  };
  visit(ir);
}

// Keep the expression, never the coefficients. The same likelihood is
// scored at many different parameter points and sometimes in a batch.
function parameterCheck(ir: any, names: string[], body: any, param: string): SupportCheck {
  const { polynomialCoefficients, logisticArgument, reduceWeight, weightRange, negativeMinimum, weightScale, edgeDifference } = require('./weight-breakpoints.ts');
  const interval = scalarInterval(ir.args[1]);
  const view = require('./let-view.ts').letView(body);
  body = reduceWeight(view.expand(),param);
  // A logistic or exponential of a finite polynomial is positive. For
  // 1 - exp(g), the sign condition is exactly -g >= 0.
  const offset = body.op === 'add' && body.args.find((x: any) => x.kind === 'lit' && x.value >= 0);
  const term = offset ? body.args.find((x: any) => x !== offset) : body;
  const complement = body.op === 'sub' && body.args[0].value === 1 && body.args[1]?.op === 'exp';
  const [,core] = weightScale(body);
  const equivalent = sameSign(core);
  const sign = equivalent !== core ? equivalent
    : complement ? { kind: 'call', op: 'neg', args: body.args[1].args } : body;
  const reduced = interval && sign.op === 'mul'
    ? varyingSign(sign, param, interval.lo, interval.hi) : sign;
  const factor = offset ? term : reduced;
  const even = factor?.op === 'pow' && Number.isInteger(factor.args[1].value)
    && factor.args[1].value > 0 && factor.args[1].value % 2 === 0;
  const positive = factor?.op === 'exp' || even ? factor.args[0] : logisticArgument(factor);
  const p = interval && polynomialCoefficients(positive || reduced, param, undefined, true);
  const unbounded = interval && !(Number.isFinite(interval.lo) && Number.isFinite(interval.hi));
  // The general check evaluates only the selected atom. Keep vectors
  // and records intact until their scalar fields have been read.
  const checkAt = ({ refArrays, baseEnv, overlay }: WeightFrame, i: number) => {
    const { isValue, _sliceRow } = require('./value.ts');
    const fixed = new Map<string, any>();
    for (const name of names) {
      const col = refArrays?.[name];
      const v = overlay?.[name] ?? (col == null ? baseEnv?.[name]
        : isValue(col) && col.shape.length ? _sliceRow(col, i) : col[i] ?? col);
      if (v == null) return;
      fixed.set(name, isValue(v) && !v.shape.length ? v.data[0] : v);
    }
    // On an unbounded interval Horner bounds can involve 0 * infinity.
    // Keep the original factors and enclose them at the current point.
    // Use the full extrema check if the enclosure cannot settle the sign.
    if (interval && (!p || (unbounded && p.length > 3))) {
      const range = weightRange(body, param, interval.lo, interval.hi, fixed);
      if (range && range[0] >= 0 && range[1] >= range[0]) return;
    }
    checkWeightSupport(ir, fixed);
  };
  const at = (col: any, i: number) => typeof col === 'number' ? col : col[col.length === 1 ? 0 : i];
  // Prove the sign of a contrast before rounding either CDF. For A >= B
  // the logistic ratio is bounded below by min(1,exp(u-v)). For any
  // increasing CDF, u >= v suffices. Failure to prove the bound leaves
  // the ordinary range check in charge (a floor can offset a deficit).
  if (interval && !body.weightGuard) {
    const [amplitude,n] = weightScale(term);
    if (amplitude > 0 && n.op === 'sub') {
      const [a,u] = weightScale(n.args[0]), [b,v] = weightScale(n.args[1]);
      // At equal amplitudes with no floor the sign of the edge
      // difference is exact. Use its polynomial check below.
      if ((a > b || (offset && a === b)) && b > 0 && u.op === v.op && (u.op === 'invlogit' || u.op === 'invprobit')) {
        const delta = edgeDifference(u.args[0],v.args[0]);
        const line = polynomialCoefficients(delta,param,1,true);
        const bound = u.op === 'invlogit' ? Math.log(b/a) : 0;
        if (line && (line.length === 1 || line[1]?.value === 0)) {
          const d = line[0];
          if (d.kind === 'lit' && d.value >= bound) return () => {};
          // On a half-line the first CDF can dominate the full
          // amplitude of the second, even with the edges reversed.
          const first = polynomialCoefficients(u.args[0],param,1,true);
          const slope = first?.[1]?.value;
          const end = slope > 0 ? interval.lo : interval.hi;
          const floor = Number.isFinite(slope) && Number.isFinite(end) && a > b
            ? u.op === 'invprobit' ? require('./inverse-cdf.ts').probit(b/a) : Math.log(b/(a-b))
            : Infinity;
          return frame => {
            const { refArrays, N, baseEnv, overlay } = frame;
            const read = (v:any) => {
              const col = require('./sampler.ts').evaluateExprN(v,refArrays,N,baseEnv,overlay ? {overlay} : undefined);
              return col.data ?? col;
            };
            const values = read(d);
            let intercepts;
            for (let i=0;i<N;i++) {
              if (at(values,i) >= bound) continue;
              if (Number.isFinite(floor)) {
                intercepts ??= read(first![0]);
                if (slope*end + at(intercepts,i) >= floor) continue;
              }
              checkAt(frame,i);
            }
          };
        }
      }
    }
  }
  if (p && interval && interval.lo < interval.hi && interval.logFactor !== -Infinity) {
    const { lo, hi } = interval;
    const { evaluateExprN } = require('./sampler.ts');
    // Collect by powers of the parameter as well as by powers of x.
    // If each coefficient is nonnegative on the box, any nonnegative
    // parameter works, even at shared zeros of the expanded polynomial.
    const basis = !positive && names.length === 1 && p.length > 2
      && polynomialCoefficients(reduced, names[0], undefined, true);
    const nonnegative = (f: any) => polynomialCoefficients(f, param) && !negativeMinimum(f, param, lo, hi);
    const op = (op: string, ...args: any[]) => ({ kind: 'call', op, args });
    // Certify each direction from zero independently. A nonnegative
    // slope proves the whole ray. Otherwise convexity in the parameter
    // gives the interval between any two certified endpoints.
    let certified: ((v: number) => boolean) | undefined;
    if (basis?.length > 1) {
      const [c,b,a] = basis;
      if (basis.length === 2 && nonnegative(c)) {
        const extent = (d: any) => nonnegative(d) ? Infinity : nonnegative(op('add', c, d)) ? 1 : 0;
        const upper = extent(b), lower = -extent(op('neg', b));
        certified = v => v >= lower && v <= upper;
      } else if (basis.every(nonnegative)) certified = v => v >= 0;
      else if (basis.length === 3 && nonnegative(a) && nonnegative(c)
          && nonnegative(op('sub', op('mul', { kind: 'lit', value: 4 }, op('mul', a, c)), op('mul', b, b)))) {
        certified = Number.isFinite;
      }
    }
    // Drop factors x^k of even degree, or any degree on the positive half-line.
    // Never strip a coefficient that only rounds to zero at a parameter point.
    let first = 0;
    if (!positive) {
      while (first + 1 < p.length && p[first].kind === 'lit' && p[first].value === 0) first++;
      if (lo < 0 && first % 2) first--;
    }
    const residual = p.slice(first).map(view.reclose);
    return frame => {
      const { refArrays, N, baseEnv, overlay } = frame;
      const read = (expr: any) => {
        if (!expr) return 0;
        if (expr.kind === 'lit') return expr.value;
        const col = evaluateExprN(expr, refArrays, N, baseEnv, overlay ? { overlay } : undefined);
        return col.data?.length === 1 ? col.data[0] : col.data ?? col;
      };
      if (certified) {
        const col = read({ kind: 'ref', ns: 'self', name: names[0] });
        const valid = (v: number) => Number.isFinite(v) && certified(v);
        if (typeof col === 'number' ? valid(col) : col.every(valid)) return;
      }
      if (first && residual.length > 1 || p.length > 3 || positive) {
        const columns = residual.map(read);
        const count = columns.every((v: any) => typeof v === 'number') ? Math.min(1, N) : N;
        const coeff = new Array<number>(columns.length);
        for (let i = 0; i < count; i++) {
          for (let j = 0; j < columns.length; j++) coeff[j] = at(columns[j], i);
          if (positive ? !coeff.every(Number.isFinite) : unbounded || !positivePolynomial(coeff, lo, hi, 8)) checkAt(frame, i);
        }
        return;
      }
      const a = read(residual[2]), b = read(residual[1]), c = read(residual[0]);
      const fixed = typeof a === 'number' && typeof b === 'number' && typeof c === 'number';
      const count = fixed ? Math.min(1, N) : N;
      for (let i = 0; i < count; i++) {
        const ai = at(a, i), bi = at(b, i), ci = at(c, i);
        const negative = Number.isFinite(ai) && Number.isFinite(bi) && Number.isFinite(ci)
          ? negativeQuadratic(ai, bi, ci, lo, hi) : null;
        if (negative == null) checkAt(frame, i);
        else if (negative) invalidWeight(ir.op === 'logweighted');
      }
    };
  }
  // A range proof for all real coefficients is independent of the
  // number of draws. Keep the point check for non-finite inputs.
  const range = interval && weightRange(sign, param, interval.lo, interval.hi, undefined, true);
  const certified = range && range[0] >= 0 && range[1] >= range[0];
  return frame => {
    if (certified && names.every(name => {
      const value = frame.overlay?.[name] ?? frame.refArrays?.[name] ?? frame.baseEnv?.[name];
      return Number.isFinite(value) || (value?.data ?? value)?.every?.(Number.isFinite);
    })) return;
    // A fixed record or a shared vector is one parameter point, even
    // when the score is broadcast over many data or importance draws.
    const varies = names.some(name => frame.refArrays?.[name] != null && frame.overlay?.[name] == null);
    const count = varies ? frame.N : Math.min(1, frame.N);
    for (let i = 0; i < count; i++) checkAt(frame, i);
  };
}

/** §06. Check the range of a weight over each component
 * separately. A gap in a sum or an excluded atom cannot invalidate a weight. */
function checkWeightSupport(ir: any, fixedValues?: any, frame?: WeightFrame): void {
  if (ir?.op !== 'weighted' && ir?.op !== 'logweighted') return;
  const fn = ir.args[0];
  if (fn?.op !== 'functionof' || fn.params?.length !== 1) return;
  const log = ir.op === 'logweighted';
  // A product f(x) exp(g(x)) scores as log(f(x)) + g(x). The sign
  // obligation on f holds over the whole support in either spelling.
  const logTerm = log && fn.body?.op === 'add' ? fn.body.args.find((x: any) => x.op === 'log') : fn.body;
  if (log && logTerm?.op !== 'log') return;
  const check = frame && liveChecks.get(ir);
  if (frame && check) return check(frame);
  const { fixedWeightBody, countWeight, fixedAffine, decimalAtomWeight } = require('./weight-breakpoints.ts');
  const { collectSelfRefs } = require('./ir-shared.ts');
  const raw = log ? logTerm.args[0] : fn.body;
  // Keep let bindings when there is no external value to substitute.
  // Inlining a shared coefficient makes scalar evaluation revisit every path.
  const arg = fixedValues?.size && [...collectSelfRefs(raw)].some(name => name !== fn.params[0] && fixedValues.has(name))
    ? fixedWeightBody(raw, fn.params[0], fixedValues) : raw;
  const names: Set<string> = collectSelfRefs(arg);
  names.delete(fn.params[0]);
  if (names.size) {
    if (!frame) return;
    const validate = parameterCheck(ir, [...names], arg, fn.params[0]);
    liveChecks.set(ir, validate);
    return validate(frame);
  }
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
      const count = countWeight(base, arg, fn.params[0], fixedValues);
      if (!count || count.atoms.hi < count.atoms.lo) return false;
      const slope = count.body === arg ? map : fixedAffine(count.body, fn.params[0]);
      if (!slope) return false;
      const end = slope.scale > 0 ? count.atoms.lo : count.atoms.hi;
      const exact = decimalAtomWeight(count.body, fn.params[0], end);
      return (exact ?? slope.scale * end + slope.shift) < 0;
    }
    const { lo, hi } = interval;
    if (!(lo < hi)) return false;
    if (!map || interval.boundary) return require('./weight-breakpoints.ts').negativeMinimum(
      sameSign(arg), fn.params[0], lo, hi, false, interval.boundary);
    return negativeAffine(map.scale, map.shift, lo, hi);
  };
  if (invalid(ir.args[1])) invalidWeight(log);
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
    return truncateLogMassExpr(ir) ?? truncateMassLit(ir.args[0], ir.args[1], true);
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

// M(S) or log M(S) for `truncate(M, S)` as a rewrite-time LITERAL, or null when this arm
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
function truncateMassLit(baseIR: any, setIR: any, log = false): any | null {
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
  if (log) {
    const logZ = forwardCdf.logIntervalProbability(base.kernel, base.input, lo, hi);
    return Number.isFinite(logZ) ? { kind: 'lit', value: logZ } : null;
  }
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
  // Validate the §08 parameters before any mass formula can erase a sign.
  require('./param-domains.ts').checkParams(bound.kernel, entry.params, input);
  return { kernel: bound.kernel, input };
}

function intervalIR(lo: number, hi: number) {
  const posInf = { kind: 'const', name: 'inf' };
  const args = [lo, hi].map(value => value === Infinity ? posInf : value === -Infinity
    ? { kind: 'call', op: 'neg', args: [posInf] } : { kind: 'lit', value });
  return { kind: 'call', op: 'interval', args };
}

// Intersect repeated closed intervals before lowering a product to its
// factors. This keeps the primitive law available to the CDF sampler.
function intersectCuts(ir: any, ctx: any): any {
  if (ir.op !== 'truncate' || ir.args[0].op !== 'truncate') return ir;
  const [base, outer] = ir.args;
  const [law, inner] = base.args;
  const num = (x: any) => require('./ir-shared.ts').resolveConstant(x, ctx.bindings, new Set(), ctx.fixedValues);
  const power = outer.op === 'cartpow' && inner.op === 'cartpow'
    && num(outer.args[1]) != null && num(outer.args[1]) === num(inner.args[1]);
  const shared = require('./ir-shared.ts');
  const [a, b] = [inner, outer].map(cut => {
    const set = power ? cut.args[0] : cut;
    if (set?.op === 'cartpow') return null;
    return shared.scalarSetBounds(shared.parseSetIR(set,ctx.bindings,ctx.fixedValues));
  });
  if (!a || !b || a.integer || b.integer) return ir;
  let lo = Math.max(a.lo,b.lo);
  if (lo === 0 && (a.loOpen || b.loOpen)) {
    const leaf = power && law.op === 'iid' ? law.args[0] : law;
    if (require('./discrete-product.ts').discreteInterval(leaf,ctx.fixedValues)) lo = 1;
    else if (!scalarInterval(leaf,ctx.fixedValues)) return ir;
  }
  const region = intervalIR(lo, Math.min(a.hi,b.hi));
  const cut = power ? { ...outer, args: [region, outer.args[1]] } : region;
  return intersectCuts({ ...ir, args: [law, cut] }, ctx);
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

// A mixed order can be decided entirely in a remote count tail, even
// when that tail is negligible relative to the unconstrained mass.
// Retain atoms down to the smallest representable relative probability.
function visitOrderAtoms(atoms: any, visit: (k: number, lp: number) => void) {
  const { discreteProductLogZ, LOG_TOL } = require('./discrete-product.ts');
  discreteProductLogZ([atoms], true, visit, Math.log(Number.MIN_VALUE) + LOG_TOL);
}

// The continuous part of mass c contributes c^j/j! to the jth strict
// order. Each distinct point of mass p then contributes a factor (1+p*z)
// to the generating series, since an ordered tuple can use it only once.
function orderedMixture(terms: any[], n: number, ctx: any, draw?: OrderedDraw): number | null {
  const { logadd, MAX_TERMS, discreteInterval } = require('./discrete-product.ts');
  const { fixedComponentLogMass } = require('./mat-density.ts');
  const continuous = [], points = new Map<number, number>();
  let c = -Infinity, openImage = false;
  for (let term of terms) {
    let factor = 0;
    for (;;) {
      const shift = fixedLogFactor(term, ctx.fixedValues, true);
      if (shift == null) break;
      factor += shift;
      term = term.args[1];
    }
    if (factor === -Infinity) continue;
    const image = term.op === 'pushfwd';
    const atoms = discreteInterval(image ? term.args[1] : term, ctx.fixedValues);
    if (atoms) {
      const fn = image && (term.args[0].kind === 'ref' ? ctx.bindings?.get(term.args[0].name)?.ir : term.args[0]);
      const forward = image && (term.bijection?.fForward ?? (fn?.params?.length === 1
        && { body: fn.body, paramName: fn.params[0] }));
      if (image && !forward) return null;
      const body = forward && require('./weight-breakpoints.ts').fixedWeightBody(forward.body, forward.paramName, ctx.fixedValues);
      if (body && require('./ir-shared.ts').collectSelfRefs(body).size) return null;
      let last = -Infinity;
      visitOrderAtoms(atoms, (k: number, lp: number) => {
        last = Math.max(last,k);
        const x = body ? +require('./sampler.ts').evaluateExpr(body, { [forward.paramName]: k }) : k;
        if (!Number.isFinite(x)) throw engineLimitation('ordered', 'non-finite image');
        points.set(x, logadd(points.get(x) ?? -Infinity, factor + atoms.logFactor + lp));
      });
      // If the whole retained prefix ties, an unvisited atom might
      // still break the tie. Only a saturated upper clamp rules it out.
      if (body && atoms.hi === Infinity) {
        const capped = body.op === 'min' && body.args.length === 2
          && body.args.some((v: any) => v.kind === 'ref' && v.name === forward.paramName)
          && body.args.some((v: any) => v.kind === 'lit' && v.value <= last);
        if (!capped) openImage = true;
      }
    } else if (term.op === 'Dirac') {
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
  if (openImage && c === -Infinity && points.size < n) return null;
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

// A clamp maps each clipped tail onto one atom. Keep these atoms
// separate from the restriction to the unchanged, continuous interval.
function clampedParts(fn: any, base: any, ctx: any): any[] | null {
  const body = fn?.body;
  if (fn?.params?.length !== 1 || !['min','max'].includes(body?.op) || !scalarInterval(base, ctx.fixedValues)) return null;
  let lo = -Infinity, hi = Infinity, arg = body;
  const num = (x: any) => require('./ir-shared.ts').resolveConstant(x, ctx.bindings ?? new Map(), new Set(), ctx.fixedValues);
  while (['min', 'max'].includes(arg.op) && arg.args.length === 2) {
    const i = arg.args.findIndex((a: any) => Number.isFinite(num(a)));
    if (i < 0) return null;
    const value = num(arg.args[i]);
    if (arg.op === 'min') hi = Math.min(hi, value);
    else lo = Math.max(lo, value);
    if (lo >= hi) return null;
    arg = arg.args[1-i];
  }
  if (arg.kind !== 'ref' || arg.name !== fn.params[0]) return null;
  const cut = (a: number,b: number) => ({ kind: 'call', op: 'truncate', args: [base, intervalIR(a,b)] });
  const terms: any[] = [cut(lo,hi)];
  for (const value of [lo,hi]) if (Number.isFinite(value)) {
    const tail = value === lo ? cut(-Infinity,lo) : cut(hi,Infinity);
    const lp = require('./mat-density.ts').fixedComponentLogMass(tail, ctx);
    if (lp == null) return null;
    const point = { kind: 'call', op: 'Dirac', args: [{ kind: 'lit', value }] };
    terms.push({ kind: 'call', op: 'logweighted', args: [{ kind: 'lit', value: lp }, point] });
  }
  return terms;
}

// floor(a*X+b) puts an atom in each integer bin. Expand around the
// median until the two omitted tails together satisfy the same symmetric
// sum bound as the count-law path.
function orderedBins(base: any, line: any, n: number, ctx: any, draw?: OrderedDraw): number | null {
  const { LOG_TOL, MAX_TERMS } = require('./discrete-product.ts');
  const { intervalProbability, hasCdf, truncatedQuantile } = require('./forward-cdf.ts');
  const support = scalarInterval(base, ctx.fixedValues);
  if (!support || support.forward !== support.inverse || !(support.lo < support.hi)) return null;
  const { leaf, lo, hi } = support;
  const p = constantLeafParams(leaf, (x: any) => require('./ir-shared.ts').resolveConstant(
    x,ctx.bindings ?? new Map(),new Set(),ctx.fixedValues));
  if (!p || !hasCdf(p.kernel) || n > MAX_TERMS) return null;
  const mass = (a: number,b: number) => {
    const x = (a-line.shift)/line.scale, y = (b-line.shift)/line.scale;
    return intervalProbability(p.kernel,p.input,Math.max(lo,Math.min(x,y)),Math.min(hi,Math.max(x,y)));
  };
  const e = new Float64Array(n+1).fill(-Infinity);
  e[0] = 0;
  let left = Math.floor(line.scale*truncatedQuantile(p.kernel,0.5,p.input,lo,hi) + line.shift);
  let right = left, k = left;
  if (draw) draw.locations = [];
  for (let count = 1; count*n <= MAX_TERMS && Number.isSafeInteger(k); count++) {
    includePoint(e, Math.log(mass(k,k+1)), Math.min(count,n), draw);
    draw?.locations?.push(k);
    const a = mass(-Infinity,left), b = mass(right+1,Infinity);
    if (Math.log(a+b) + e[n-1] - e[n] < LOG_TOL || !a && !b && Number.isFinite(lo) && Number.isFinite(hi)) {
      return e[n] + n*support.logFactor;
    }
    if (!a && !b) return null;
    k = a > b ? --left : ++right;
  }
  return null;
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
    if (discreteInterval(base, ctx.fixedValues)) return orderedMixture([law], n, ctx, draw);
    // Clamping an atomless variable folds a whole tail into one atom.
    const fn = law.args[0].kind === 'ref' ? ctx.bindings?.get(law.args[0].name)?.ir : law.args[0];
    const body = fn?.body;
    if (fn?.params?.length === 1 && scalarInterval(base, ctx.fixedValues)) {
      const input = body?.op === 'abs' || body?.op === 'floor' ? body.args[0] : body;
      const line = require('./weight-breakpoints.ts').fixedAffine(input, fn.params[0]);
      if (line && !line.scale && n > 1) return -Infinity;
      if (line?.scale && body.op === 'floor') return orderedBins(base, line, n, ctx, draw);
      if (line?.scale) return orderedProductLogMass(base, n, ctx, draw);
    }
    const parts = clampedParts(fn, base, ctx);
    if (parts) return orderedMixture(parts, n, ctx, draw);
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

// Condition on the middle coordinate. For a pair this integrates F_X(Y),
// and for a triple F_X(Y) S_Z(Y). Split at each support boundary so a
// short overlap cannot be skipped by the integration nodes.
function orderedIndependent(laws: any[], ctx: any, num: (x: any) => any, bounds?: any, draw?: OrderedDraw): number | null {
  const { hasCdf, intervalProbability, truncatedQuantile } = require('./forward-cdf.ts');
  const { discreteInterval, logadd } = require('./discrete-product.ts');
  const { endpointIntegral } = require('./scalar-quadrature.ts');
  const failure = () => engineLimitation('the order probability of independent laws', 'totalmass');
  let shift = 0;
  const cells = laws.map(law => {
    for (;;) {
      const factor = fixedLogFactor(law, ctx.fixedValues, true);
      if (factor == null) break;
      shift += factor;
      law = law.args[1];
    }
    const uniform = law.op === 'Uniform' && scalarInterval(law, ctx.fixedValues);
    const p = uniform ? { kernel: 'Uniform', input: { lo: uniform.lo, hi: uniform.hi } as Record<string, number> }
      : constantLeafParams(law, num);
    if (!p || !hasCdf(p.kernel)) return null;
    if (p.kernel === 'Uniform' && !(p.input.hi > p.input.lo)) return null;
    return p;
  });
  const [x,y,z] = cells;
  if (!bounds && cells.every(p => p?.kernel === 'Exponential')) {
    // At each step of the race, the next index wins in proportion to its rate.
    let rate = 0;
    if (draw) draw.rates = new Array(cells.length);
    for (let i = cells.length - 1; i >= 0; i--) {
      rate += cells[i]!.input.rate;
      if (draw) draw.rates![i] = rate;
      shift += Math.log(cells[i]!.input.rate) - Math.log(rate);
    }
    return shift;
  }
  if (draw || laws.length !== 2 && laws.length !== 3) return null;
  if (!bounds && laws.length === 2) {
    if (x?.kernel === 'Normal' && y?.kernel === 'Normal') {
      return shift + require('./special-functions.ts').log_ndtr(
        (y.input.mu - x.input.mu) / Math.hypot(x.input.sigma, y.input.sigma));
    }
    if (!x || !y) {
      // Strict count comparisons exclude ties. Accumulate in location
      // order since the discrete summation starts near the mode.
      const [a,b] = laws.map(law => discreteInterval(law, ctx.fixedValues));
      if (!a && !x || !b && !y) return null;
      const terms = (d: any) => {
        const points: [number, number][] = [];
        visitOrderAtoms(d, (k: number, lp: number) => points.push([k, lp + d.logFactor]));
        return points.sort((u,v) => u[0]-v[0]);
      };
      let total = -Infinity;
      if (a && b) {
        const first = terms(a);
        let prefix = -Infinity, i = 0;
        for (const [k,lp] of terms(b)) {
          while (i < first.length && first[i][0] < k) prefix = logadd(prefix, first[i++][1]);
          total = logadd(total, prefix + lp);
        }
      } else {
        const p = x ?? y!;
        for (const [k,lp] of terms(a ?? b)) {
          total = logadd(total, lp + Math.log(intervalProbability(p.kernel, p.input,
            a ? k : -Infinity, a ? Infinity : k)));
        }
        total += shift - (a ?? b).logFactor;
      }
      if (total === -Infinity && (!a || !b || a.lo < b.hi)) throw failure();
      return total;
    }
  }
  if (!x || !y || cells.length === 3 && !z) return null;
  const lo = bounds?.lo ?? -Infinity, hi = bounds?.hi ?? Infinity;
  const edges = [lo, hi];
  for (const law of laws) {
    const support = scalarInterval(law, ctx.fixedValues);
    if (support) for (const v of [support.lo, support.hi]) if (v > lo && v < hi) edges.push(v);
  }
  edges.sort((a,b) => a-b);
  let probability = 0;
  for (let i = 1; i < edges.length; i++) {
    const left = edges[i-1], right = edges[i];
    const mass = intervalProbability(y.kernel, y.input, left, right);
    if (mass === 0 || !intervalProbability(x.kernel, x.input, lo, right)
        || z && !intervalProbability(z.kernel, z.input, left, hi)) continue;
    const at = (u: number) => {
      const t = truncatedQuantile(y.kernel, u, y.input, left, right);
      return intervalProbability(x.kernel, x.input, lo, t) * (z ? intervalProbability(z.kernel, z.input, t, hi) : 1);
    };
    probability += mass * endpointIntegral((u: number) => (at(u/2) + at(1-u/2)) / 2, 1e-12, false, failure);
  }
  if (!(probability > 0)) {
    const a = scalarInterval(laws[0]), b = scalarInterval(laws[1]);
    if (lo < hi && (!a || !b || a.lo < b.hi)) throw failure();
  }
  return shift + Math.log(probability);
}

// MvNormal lowers to an affine image of independent standard normals.
// Retain that factorization so cancellation in a difference of correlated
// coordinates happens before squaring.
function gaussianImage(base: any, ctx: any) {
  const b = base?.bijection;
  if (base?.op !== 'pushfwd' || b?.registryName !== 'affine' || base.args[1]?.op !== 'iid') return null;
  const n = iidCount(base.args[1]);
  const leaf = constantLeafParams(base.args[1].args[0]);
  if (!n || leaf?.kernel !== 'Normal' || leaf.input.mu !== 0 || leaf.input.sigma !== 1) return null;
  const { resolveIRToValue } = require('./ir-shared.ts');
  const values = require('./value.ts');
  const read = (ir: any) => values._logicalDense(values.asValue(resolveIRToValue(ir, ctx.bindings, ctx.fixedValues, true)));
  try {
    const L = read(b.paramIRs.L), mean = read(b.paramIRs.b);
    if (L.shape.length !== 2 || L.shape[0] !== n || L.shape[1] !== n
        || mean.shape.length !== 1 || mean.shape[0] !== n) return null;
    return { n, mean: mean.data, L: L.data };
  } catch { return null; }
}

function gaussianPairMass(g: any, ordered: boolean, a: any, b: any) {
  const [mu,nu] = g.mean, [r,s,t,u] = g.L;
  if (ordered) {
    const sd = Math.hypot(r-t, s-u);
    return sd > 0 ? require('./special-functions.ts').log_ndtr((nu-mu)/sd) : null;
  }
  if (a.kind !== 'interval' || b.kind !== 'interval' || s !== 0 || !(r > 0 && u > 0)) return null;
  const { intervalProbability, truncatedQuantile } = require('./forward-cdf.ts');
  const { endpointIntegral } = require('./scalar-quadrature.ts');
  const normal = { mu: 0, sigma: 1 };
  const lo = (a.lo-mu)/r, hi = (a.hi-mu)/r;
  const first = intervalProbability('Normal', normal, lo, hi);
  if (lo >= hi || b.lo >= b.hi) return -Infinity;
  const failure = () => engineLimitation('totalmass', 'Gaussian box');
  if (!(first > 0)) throw failure();
  const at = (p: number) => intervalProbability('Normal',
    { mu: nu + t*truncatedQuantile('Normal', p, normal, lo, hi), sigma: u }, b.lo, b.hi);
  const second = endpointIntegral((p: number) => (at(p/2) + at(1-p/2))/2, 1e-12, false, failure);
  if (!(second > 0)) throw failure();
  return Math.log(first) + Math.log(second);
}

function simplexParams(law: any, ctx: any): number[] | null {
  const dirichlet = law.op === 'Dirichlet';
  const name = dirichlet ? 'alpha' : 'p';
  const param = law.kwargs?.[name] ?? law.args?.[dirichlet ? 0 : 1];
  let values;
  try { values = require('./ir-shared.ts').resolveIRToValue(param, ctx.bindings, ctx.fixedValues); }
  catch { return null; }
  if (!Array.isArray(values) || !values.length || !values.every(Number.isFinite)) return null;
  require('./param-domains.ts').checkParam(law.op, name, values);
  return values;
}

// For independent scalar coordinates the integral over a box factors. Resolve
// fixed parameters only. A moving bound or parameter needs a per-draw mass.
function productBoxLogMass(ir: any, ctx: any = {}, draw?: OrderedDraw): number | null {
  if (ir?.op !== 'truncate') return null;
  const [base, cut] = ir.args;
  const factor = fixedLogFactor(base, ctx.fixedValues, true);
  if (factor != null) {
    const inner = productBoxLogMass({ ...ir, args: [base.args[1], cut] }, ctx, draw);
    return inner == null ? null : productLogMass(factor, inner);
  }
  const { resolveConstant } = require('./ir-shared.ts');
  const { resolveSupport, supportArg, logVolume } = require('./reference-support.ts');
  const num = (x: any) => resolveConstant(x, ctx.bindings ?? new Map(), new Set(), ctx.fixedValues);
  const support = (x: any) => resolveSupport(x, num, (r: any) => ctx.bindings?.get(r.name)?.ir);
  const box = support(cut);
  if (box?.kind === 'record' && base.op === 'joint' && base.fields?.length === box.fields.length) {
    const parts = base.fields.map((f: any) => cut.fields?.find((c: any) => c.name === f.name)?.value);
    if (!parts.every(Boolean)) return null;
    return productBoxLogMass({ ...ir, args: [{ kind: 'call', op: 'joint', args: base.fields.map((f: any) => f.value) },
      { kind: 'call', op: 'cartprod', args: parts }] }, ctx, draw);
  }
  const ordered = box?.kind === 'vectorset' && box.set === 'ordered';
  if (!box || !ordered && !['power', 'product'].includes(box.kind)) return null;
  const width = (s: any) => s?.kind === 'power' ? s.n : s?.parts?.length;
  const axis = (s: any, i: number) => s.kind === 'power' ? s.elem : s.parts[i];
  const n = ordered ? box.n : width(box);
  // A uniform simplex shifted by lower bounds has the same shape,
  // scaled in its n−1 free dimensions by the remaining coordinate sum.
  if (!ordered && base.op === 'Dirichlet' && n > 1) {
    const alpha = simplexParams(base, ctx);
    if (alpha?.length !== n || !alpha?.every(x => x === 1)) return null;
    let remaining = 1;
    for (let i = 0; i < n; i++) {
      const range = require('./ir-shared.ts').scalarSetBounds(axis(box,i));
      if (!range || range.hi < 1) return null;
      remaining -= Math.max(0,range.lo);
    }
    return (n-1)*Math.log(Math.max(0,remaining));
  }
  if (!draw && base.op === 'pushfwd' && n === 2) {
    const g = gaussianImage(base, ctx);
    if (g?.n === n) return gaussianPairMass(g, ordered, !ordered && axis(box, 0), !ordered && axis(box, 1));
  }
  const { hasCdf, logIntervalProbability } = require('./forward-cdf.ts');
  const interval = (b: any, a: any, uniform: boolean) => {
    const bounds = require('./ir-shared.ts').scalarSetBounds(b);
    if (!bounds || bounds.integer || !(bounds.lo < bounds.hi)) return null;
    const vol = logVolume({ kind: 'interval', lo: Math.max(bounds.lo, a.lo), hi: Math.min(bounds.hi, a.hi) });
    return uniform ? (Number.isFinite(logVolume(b)) ? vol - logVolume(b) : null) : vol;
  };
  const cell = (law: any, a: any): number | null => {
    if (law.kind === 'ref') {
      law = ctx.bindings?.get(law.name)?.ir;
      if (!law || law.kind !== 'call') return null;
    }
    const shift = fixedLogFactor(law, ctx.fixedValues, true);
    if (shift != null) {
      const inner = cell(law.args[1], a);
      return inner == null ? null : productLogMass(shift, inner);
    }
    if (law.op === 'Uniform' || law.op === 'Lebesgue') {
      return interval(support(supportArg(law)), a, law.op === 'Uniform');
    }
    const p = constantLeafParams(law, num);
    if (p && hasCdf(p.kernel)) return logIntervalProbability(p.kernel, p.input, a.lo, a.hi);
    const region = a.loOpen ? { kind: 'const', name: 'posreals' } : intervalIR(a.lo, a.hi);
    return require('./mat-density.ts').fixedComponentLogMass({ kind: 'call', op: 'truncate', args: [law, region] }, ctx);
  };
  let same = false;
  let mass: (i: number, a: any) => number | null;
  // A common interval and strict ordering commute. Restrict each
  // coordinate before accounting for ties and permutations.
  if (!draw && base.op === 'truncate' && base.args[1]?.op === 'ordered' && box.kind === 'power'
      && base.args[0]?.op === 'joint' && base.args[0].args?.length === n && num(base.args[1].args[0]) === n) {
    const bounds = require('./ir-shared.ts').scalarSetBounds(box.elem);
    return bounds && orderedIndependent(base.args[0].args, ctx, num, bounds);
  }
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
    if (ordered) return !draw ? orderedIndependent(base.args, ctx, num) : null;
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
      return orderedIndependent(laws, ctx, num, undefined, draw);
    }
    mass = (i, a) => cell(laws[i], a);
  } else return null;
  let sum = 0;
  for (let i = 0; i < n; i++) {
    const a = require('./ir-shared.ts').scalarSetBounds(axis(box, i));
    if (!a || a.integer || !(a.lo <= a.hi)) return null;
    const logMass = mass(i, a);
    if (logMass == null || Number.isNaN(logMass)) return null;
    if (same && box.kind === 'power') return n * logMass;
    sum = productLogMass(sum, logMass);
  }
  return sum;
}

// A null factor makes the product null even if another factor is unbounded.
// Preserve invalid inputs, which cannot define a measure.
function productLogMass(left: number, right: number) {
  if (Number.isNaN(left) || Number.isNaN(right)) return NaN;
  return left === -Infinity || right === -Infinity ? -Infinity : left + right;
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

module.exports = { simplexParams, clampedParts, gaussianImage, intersectCuts, broadcastFactors, productBoxLogMass, productLogMass, totalMassExpr, logTotalMassExpr, positiveCountLogMassExpr,
  truncateMassLit, assertFixedMassFallback, canDeferTruncateNormalizer, massFromMeasures,
  scalarAffinePushfwd, affinePreimage, isProbabilityBroadcast, fixedLogFactor, scalarInterval, checkWeightSupport, checkSamplingWeights, samplingLaw,
  additiveTerms, emptyRestriction, retainedPoint, massForm, iidCount };
