'use strict';
// A normalized law with a live weight needs log Z at the current parameter
// point. The density and draw paths must use the same expression. Integrate
// in closed form where possible, otherwise use the fixed-point integrator.
const { crnWeightIsThetaDependent, _checkBudget } = require('./crn-normalize.ts');

const _lit = (v: number) => ({ kind: 'lit', value: v });
const _call = (op: string, ...args: any[]) => ({ kind: 'call', op, args });

type LeafShape = {
  weightParams: string[];
  weightBody: any;
  logSpace: boolean;
  kernel: string;
  input: Record<string, number>;
};

// Recognise `normalize(weighted(<functionof>, <continuous scalar leaf>))` and
// its log-space spelling `logweighted`. null for every other shape, which
// leaves the caller's existing route in place.
function leafRecognize(node: any, ctx: any): LeafShape | null {
  if (!node || node.kind !== 'call' || node.op !== 'normalize'
      || !Array.isArray(node.args) || node.args.length !== 1) return null;
  const inner = node.args[0];
  if (!inner || inner.kind !== 'call'
      || (inner.op !== 'weighted' && inner.op !== 'logweighted')
      || !Array.isArray(inner.args) || inner.args.length !== 2) return null;
  const fn = inner.args[0];
  // §06 weight arity: a scalar variate takes a ONE-parameter weight. A constant
  // weight (no `functionof`) is a scalar mass factor and belongs to
  // normalize-mass's algebraic arm, which is exact.
  if (!fn || fn.kind !== 'call' || fn.op !== 'functionof'
      || !Array.isArray(fn.params) || fn.params.length !== 1 || !fn.body) return null;
  // Only the weight may vary in this reduction.
  const { asScalarFactor } = require('./mat-density.ts');
  const base = asScalarFactor(inner.args[1], null);
  if (!base) return null;
  const invcdf = require('./inverse-cdf.ts');
  if (!invcdf.hasQuantile(base.kernel)) return null;
  const shape: LeafShape = {
    weightParams: fn.params.slice(), weightBody: fn.body,
    logSpace: inner.op === 'logweighted',
    kernel: base.kernel, input: base.input,
  };
  // Fixed parameters already go through the ordinary mass resolver.
  if (!crnWeightIsThetaDependent(
    { weightParams: shape.weightParams, weightBody: shape.weightBody, axes: [] }, ctx)) {
    return null;
  }
  return shape;
}

// E[p(X)] = p(E[X]) + p₂ Var[X] for a quadratic. Evaluate the original
// expression at the mean to preserve centred squares. On a half-line or
// the whole line a valid quadratic cannot have negative curvature.
function polynomialMoment(shape: LeafShape): any | null {
  const { kernel, input, weightParams: [param], weightBody } = shape;
  const { polynomialCoefficients } = require('./weight-breakpoints.ts');
  const p = polynomialCoefficients(weightBody, param, kernel === 'Beta' ? 1 : 2, true);
  if (!p) return null;
  let mean: number, variance = 0;
  if (kernel === 'Normal') {
    mean = input.mu;
    variance = input.sigma ** 2;
  } else if (kernel === 'Exponential' || kernel === 'Gamma') {
    mean = (input.shape ?? 1) / input.rate;
    variance = mean / input.rate;
  } else if (kernel === 'Beta') {
    mean = input.alpha / (input.alpha + input.beta);
  } else return null;
  if (!Number.isFinite(mean) || (p[2] && !(variance > 0 && Number.isFinite(variance)))) return null;
  const atMean = require('./ir-walk.ts').mapIR(weightBody, (n: any) =>
    n?.kind === 'ref' && n.name === param ? _lit(mean) : n);
  return _call('log', p[2] ? _call('add', atMean, _call('mul', p[2], _lit(variance))) : atMean);
}

// For log w = c + b x + a x², the tilted Normal has precision
// D/σ² and mode (μ + b σ²)/D, with D = 1 - 2a σ². Evaluate the original
// exponent at the mode to avoid cancellation across a narrow peak.
function logMoment(shape: LeafShape): any | null {
  const { kernel, input, weightParams: [param], weightBody } = shape;
  const { exponentialWeight, polynomialCoefficients } = require('./weight-breakpoints.ts');
  const g = shape.logSpace ? weightBody : exponentialWeight(weightBody, param);
  if (!g) {
    const moment = polynomialMoment(shape);
    if (moment) return moment;
    // Expectation distributes over a constant background and a tilt.
    if (weightBody.op === 'add' || weightBody.op === 'sub') {
      const [x, y] = weightBody.args;
      const add = weightBody.op === 'add';
      const [c, term] = add && y.kind === 'lit' ? [y, x] : [x, y];
      if (c.kind === 'lit' && c.value > 0 && term.op === 'exp') {
        const m = logMoment({ ...shape, weightBody: term.args[0], logSpace: true });
        const lc = _lit(Math.log(c.value));
        if (m) return add ? _call('logaddexp', lc, m)
          : _call('add', lc, _call('log1mexp', _call('sub', m, lc)));
      }
    }
    return null;
  }
  const p = polynomialCoefficients(g, param, 2, true);
  if (!p) return null;
  const [c, b = _lit(0), a] = p;
  if ((kernel === 'Exponential' || kernel === 'Gamma') && !a) {
    const ratio = _call('divide', b, _lit(input.rate));
    return _call('ifelse', _call('ge', ratio, _lit(1)), _lit(Infinity),
      _call('sub', c, _call('mul', _lit(input.shape ?? 1), _call('log1p', _call('neg', ratio)))));
  }
  if (kernel !== 'Normal') return null;
  const { mu, sigma } = input;
  const square = (x: any) => _call('pow', x, _lit(2));
  if (!a) return _call('add', _call('add', c, _call('mul', b, _lit(mu))),
    _call('mul', _lit(0.5), square(_call('mul', b, _lit(sigma)))));
  const d = _call('sub', _lit(1), _call('mul', a, _lit(2 * sigma * sigma)));
  const mode = _call('divide', _call('add', _lit(mu), _call('mul', b, _lit(sigma * sigma))), d);
  const peak = require('./ir-walk.ts').mapIR(g, (n: any) =>
    n?.kind === 'ref' && n.name === param ? mode : n);
  const z = _call('divide', _call('sub', mode, _lit(mu)), _lit(sigma));
  return _call('ifelse', _call('le', d, _lit(0)), _lit(Infinity),
    _call('sub', peak, _call('mul', _lit(0.5), _call('add', square(z), _call('log', d)))));
}

// The weight is a sum of products. Keep data-dependent coefficients in
// the usual expression graph. Compute the mean of a fixed term only once.
type Profile = 'difference' | 'sigmoid' | 'gaussian' | 'reciprocal' | 'exp' | 'cos' | 'sin' | 'softplus' | 'sqrt';
type Factor = { op: Profile; index: number };
type Term = { amplitude: number; mean?: number; shift?: number; factors?: Factor[] };
type Base = Pick<LeafShape, 'kernel' | 'input'>;
type Axis = {
  lo: number; hi: number; mode: number;
  point: (t: number) => number;
  inverse: (x: number) => number;
  density: (t: number) => number;
};

const { integral } = require('./scalar-quadrature.ts');
const gammaln = require('@stdlib/math-base-special-gammaln');
const axes = new WeakMap<Base, Axis>();

// Work in the natural coordinate of the fixed law. Parameter changes
// move cuts in x, so each change of variable must supply its inverse.
// The omitted tail probability is at most exp(-t).
function integrationAxis({ kernel, input }: Base, t: number): Axis | null {
  const identity = (x: number) => x;
  if (kernel === 'Normal' || kernel === 'LogNormal') {
    const { mu, sigma } = input, h = Math.sqrt(2*(t+Math.LN2));
    return { lo: -h, hi: h, mode: 0,
      point: kernel === 'Normal' ? z => mu + sigma*z : z => Math.exp(mu + sigma*z),
      inverse: kernel === 'Normal' ? x => (x-mu)/sigma : x => x > 0 ? (Math.log(x)-mu)/sigma : -Infinity,
      density: z => Math.exp(-0.5*z*z) / Math.sqrt(2*Math.PI) };
  }
  if (kernel === 'Exponential' || kernel === 'Gamma') {
    const { shape: k = 1, rate } = input;
    // Gamma(k,1) has upper tail <= exp(-t) at k + sqrt(2 k t) + t.
    const hi = k === 1 ? t : k + Math.sqrt(2*k*t) + t;
    const c = gammaln(k);
    if (k < 1) {
      // z = (rate*x)^(k/2) absorbs the endpoint singularity.
      const power = 2/k;
      return { lo: 0, hi: hi**(1/power), mode: 1,
        point: z => z**power/rate, inverse: x => (rate*x)**(1/power),
        density: z => power*z*Math.exp(-c-z**power) };
    }
    return { lo: 0, hi, mode: k-1, point: z => z/rate, inverse: x => rate*x,
      density: k === 1 ? z => Math.exp(-z) : z => Math.exp((k-1)*Math.log(z) - z - c) };
  }
  if (kernel === 'Beta') {
    const { alpha: a, beta: b } = input;
    const c = gammaln(a+b) - gammaln(a) - gammaln(b);
    if (Math.min(a,b) < 1) {
      // In log odds the two tails decay as exp(a z) and exp(-b z).
      const u = c+t+Math.LN2;
      return { lo: Math.min(0,(Math.log(a)-u)/a), hi: Math.max(0,(u-Math.log(b))/b),
        mode: Math.log(a/b), point: z => sigmoid(z), inverse: x => Math.log(x)-Math.log1p(-x),
        density: z => Math.exp(c-a*softplus(-z)-b*softplus(z)) };
    }
    return { lo: 0, hi: 1, mode: a+b === 2 ? 0.5 : (a-1)/(a+b-2),
      point: identity, inverse: identity,
      density: z => Math.exp(c + (a-1)*Math.log(z) + (b-1)*Math.log1p(-z)) };
  }
  if (kernel === 'StudentT' && input.nu >= 1 && Number.isFinite(input.nu)) {
    const k = input.nu, scale = Math.sqrt(k);
    const c = Math.exp(gammaln((k+1)/2) - gammaln(k/2)) / Math.sqrt(Math.PI);
    return { lo: -Math.PI/2, hi: Math.PI/2, mode: 0,
      point: z => scale*Math.tan(z), inverse: x => Math.atan(x/scale),
      density: z => c*Math.cos(z)**(k-1) };
  }
  return null;
}

function sigmoid(z: number) { return 1/(1+Math.exp(-z)); }
function softplus(z: number) { return z > 0 ? z+Math.log1p(Math.exp(-z)) : Math.log1p(Math.exp(z)); }

type Fn = (x: number) => number;

// Each smooth factor supplies the cuts where it varies. Resolve narrow
// features in their own units, even if a panel would miss them entirely.
function profileMean(base: Base, factors: Factor[], arg: (i: number) => number,
    tail = Number.EPSILON): number {
  // A linearly growing factor needs a smaller tail probability. For
  // example, a lognormal first moment lives around z = sigma, not zero.
  const growth = factors.filter(f => f.op === 'sqrt' || f.op === 'softplus').length;
  const t = -Math.log(tail);
  const shift = base.kernel === 'LogNormal' ? growth*base.input.sigma : 0;
  const fixed = !growth && tail === Number.EPSILON;
  const axis = fixed && axes.get(base) || integrationAxis(base, growth ? (Math.sqrt(4*t)+shift)**2/2 : t);
  if (!axis) return NaN;
  if (fixed) axes.set(base, axis);
  const { lo, hi, mode, point, inverse, density } = axis;
  const cuts = [lo, hi];
  if (lo < mode && mode < hi) cuts.push(mode);
  if (shift > 0) cuts.push(shift);
  const cut = (x: number) => {
    const z = inverse(x);
    if (lo < z && z < hi) cuts.push(z);
  };
  let weight: Fn | undefined;
  for (const { op, index: j } of factors) {
    const a = arg(j), b = arg(j+1);
    if (!Number.isFinite(a) || !Number.isFinite(b)) return NaN;
    let f: Fn;
    if (op === 'difference') {
      if (a !== 0 || b >= 0) return NaN;
      const scale = -Math.expm1(b);
      f = () => scale;
    } else if (op === 'gaussian' || op === 'reciprocal' || op === 'sqrt') {
      const h = arg(j+2);
      if (!Number.isFinite(h)) return NaN;
      if (op === 'gaussian') {
        if (!(a < 0 && h <= 0)) return NaN;
        const radius = Math.sqrt(-t/a);
        if (b-radius === b || b+radius === b) return NaN;
        cut(b-radius); cut(b); cut(b+radius);
        f = x => Math.exp(h + a*(x-b)**2);
      } else {
        if (!(a > 0 && h > 0)) return NaN;
        const radius = Math.sqrt(h/a);
        if (b-radius === b || b+radius === b) return NaN;
        cut(b-radius); cut(b); cut(b+radius);
        f = op === 'sqrt' ? x => Math.sqrt(h+a*(x-b)**2) : x => 1/(h+a*(x-b)**2);
      }
    } else if (op === 'sin' || op === 'cos') {
      // Guard against aliasing. Leave unbounded frequencies to the
      // general integrator rather than extrapolating a smooth panel.
      const span = Math.abs(a*(point(hi)-point(lo)));
      if (!(span < 512*Math.PI)) return NaN;
      const n = Math.ceil(span / (2*Math.PI));
      for (let k=1; k<n; k++) cut(point(lo) + (point(hi)-point(lo))*(k/n));
      f = op === 'cos' ? x => Math.cos(a*x+b) : x => Math.sin(a*x+b);
    } else {
      if (a) {
        cut(-b/a);
        cut((t-b)/a);
        cut((-t-b)/a);
      }
      if (op === 'exp') {
        if (b > 0 || a > 0 || point(lo) < 0) return NaN;
        f = x => Math.exp(a*x+b);
      } else if (op === 'softplus') f = x => softplus(a*x+b);
      else f = x => sigmoid(a*x+b);
    }
    const prev = weight;
    weight = prev ? x => prev(x)*f(x) : f;
  }
  cuts.sort((x,y) => x-y);
  const g = (z: number) => weight!(point(z)) * density(z);
  let mass = 0;
  for (let i=1; i<cuts.length; i++) {
    if (cuts[i] !== cuts[i-1]) mass += integral(g, cuts[i-1], cuts[i], 1, 2e-13, tail);
  }
  // An absolute tail bound suffices only relative to the integral.
  if (mass === 0 || Math.abs(mass) >= tail / 2e-13) return mass;
  if (tail !== Number.EPSILON || !Number.isFinite(mass)) return NaN;
  return profileMean(base, factors, arg, Math.abs(mass)*Number.EPSILON || Number.MIN_VALUE);
}

/** Express a sum as scalar multiples of fixed or moving functions of x.
 * Unsupported terms leave the entire integral to the general resolver. */
function linearMass(node: any, shape: LeafShape): any | null {
  const { weightParams: [param] } = shape;
  const base = { kernel: shape.kernel, input: shape.input };
  const { logisticArgument, polynomialCoefficients, weightRange } = require('./weight-breakpoints.ts');
  const { forEachIRChild, mapIR } = require('./ir-walk.ts');
  const view = require('./let-view.ts').letView(shape.weightBody);
  const body = view.expand();
  const varying = new Set<any>(), live = new Set<any>();
  mapIR(body, (n: any) => {
    if (n?.kind === 'ref') (n.name === param ? varying : live).add(n);
    forEachIRChild(n, (v: any) => {
      if (varying.has(v)) varying.add(n);
      if (live.has(v)) live.add(n);
    });
    return n;
  });
  const inner = node.args[0], args = [inner], terms: Term[] = [];
  // Separate amplitudes before constructing the integrand. A product
  // shares one integral and one set of panels across all its factors.
  function factor(n: any, term: Term): boolean {
    const [x,y] = n.args ?? [];
    const amplitude = term.amplitude;
    const scaled = (v: any) => { args[amplitude] = _call('mul', args[amplitude], v); };
    const sigmoid = logisticArgument(n);
    const add = (op: Profile, ...coefficients: any[]) => {
      term.factors!.push({ op, index: args.length });
      args.push(...coefficients);
      return true;
    };
    if (!varying.has(n)) { scaled(n); return true; }
    if (!sigmoid && n.op === 'mul') return factor(x,term) && factor(y,term);
    if (!sigmoid && n.op === 'divide' && !varying.has(y)) {
      args[amplitude] = _call('divide', args[amplitude], y);
      return factor(x,term);
    }
    if (n.op === 'sub' && !sigmoid) {
      // A difference of parallel logistic transitions is a product.
      // Neither tail requires subtraction of rounded probabilities.
      const u = logisticArgument(x), v = logisticArgument(y);
      if (!u || !v) return false;
      const a = polynomialCoefficients(u, param, 1, true);
      const b = polynomialCoefficients(v, param, 1, true);
      if (a?.length !== 2 || b?.length !== 2) return false;
      add('sigmoid', a[1], a[0]);
      add('sigmoid', _call('neg', b[1]), _call('neg', b[0]));
      return add('difference', _call('sub', b[1], a[1]), _call('sub', b[0], a[0]));
    }
    const reciprocal = !sigmoid && n.op === 'divide' && !varying.has(x);
    if (!sigmoid && !reciprocal && !['exp','sqrt','cos','sin','softplus'].includes(n.op)) return false;
    const g = sigmoid || (reciprocal ? y : x);
    const p = polynomialCoefficients(g, param, 2, true);
    if (!p) return false;
    if (p.length <= 2 && !reciprocal && n.op !== 'sqrt') {
      return add(sigmoid ? 'sigmoid' : n.op, p[1] ?? _lit(0), p[0]);
    }
    if (p.length !== 3 || !(reciprocal || n.op === 'exp' || n.op === 'sqrt')) return false;
    // Evaluate the original polynomial at the vertex. Subtracting
    // expanded coefficients can erase the height of a narrow peak.
    const c = _call('divide', p[1], _call('mul', _lit(-2), p[2]));
    const at = mapIR(g, (v: any) => v?.kind === 'ref' && v.name === param ? c : v);
    if (reciprocal) scaled(x);
    return add(reciprocal ? 'reciprocal' : n.op === 'exp' ? 'gaussian' : 'sqrt', p[2], c, at);
  }
  function collect(n: any, coeff: any): boolean {
    if (!varying.has(n)) {
      terms.push({ amplitude: args.push(_call('mul', coeff, n))-1, mean: 1 });
      return true;
    }
    const [x,y] = n.args ?? [];
    if (!logisticArgument(n)) {
      if (n.op === 'add' || n.op === 'sub' && !(logisticArgument(x) && logisticArgument(y))) {
        return collect(x, coeff) && collect(y, n.op === 'add' ? coeff : _call('neg', coeff));
      }
      if (n.op === 'mul' && (!varying.has(x) || !varying.has(y))) {
        const [scale, term] = varying.has(x) ? [y,x] : [x,y];
        return collect(term, _call('mul', coeff, scale));
      }
      if (n.op === 'divide' && !varying.has(y)) return collect(x, _call('divide', coeff, y));
    }
    const amplitude = args.push(coeff)-1;
    if (!live.has(n)) {
      // A signed basis may have a non-negative linear combination.
      // Translate by its lower bound for the fixed positive integral.
      const support = require('./normalize-mass.ts').scalarInterval(inner.args[1]);
      const range = support && weightRange(n, param, support.lo, support.hi);
      if (!range || !Number.isFinite(range[0])) return false;
      const shift = Math.min(0,range[0]);
      const fn = { ...inner.args[0], body: !shift ? n : _call('sub', n, _lit(shift)) };
      const measure = { ...inner, args: [fn, inner.args[1]] };
      let log: number | null;
      try { log = require('./mat-density.ts').weightedLeafQuadLogZ({ args: [measure] }, {}, true); }
      catch { return false; }
      if (log == null) return false;
      const mean = Math.exp(log) + shift;
      if (!Number.isFinite(mean)) return false;
      terms.push({ amplitude, mean, shift });
      return true;
    }
    const term: Term = { amplitude, factors: [] };
    terms.push(term);
    return factor(n, term);
  }
  if (!collect(body, _lit(1))) return null;
  for (let i=1; i<args.length; i++) args[i] = view.reclose(args[i]);
  return { ..._call('_leafLogMass', ...args), base, terms };
}

// In a remote tail even Z can underflow. Centre the integral before
// evaluating it. The Normal exponential tilt shifts the mean by a σ².
// For the exponential density shift to the transition and integrate the
// two decaying halves in units of their own decay rates.
function logisticLogMass(base: Base, slope: number, intercept: number): number | null {
  const { kernel, input } = base;
  if (kernel === 'Normal') {
    const a = slope * input.sigma, b = slope * input.mu + intercept;
    if (b + a*a < 0) {
      const shifted = -intercept - a*a;
      const mean = profileMean(base, [{ op:'sigmoid', index:0 }], i => i ? shifted : -slope);
      if (mean > 0) return b + 0.5*a*a + Math.log(mean);
    }
  }
  if (kernel === 'Exponential' && slope > input.rate && intercept < 0) {
    const k = slope / input.rate, c = -intercept/k, a = k-1;
    const edge = -Math.log(Number.EPSILON);
    const side = (s: number, hi: number) => {
      const end = Math.min(hi, edge/s);
      // Beyond the transition σ(s z) differs from 1 by at most epsilon.
      return integral((z: number) => Math.exp(-z)*sigmoid(s*z), 0, end)
        + Math.exp(-end)*(-Math.expm1(end-hi));
    };
    const left = side(k/a, c*a)/a;
    const right = side(k, Infinity);
    return Math.log(left+right) - c;
  }
  return null;
}

function linearLogMass(ir: any, read: (node: any) => number): number | null {
  const base: Base = ir.base;
  const arg = (i: number) => read(ir.args[i]);
  let sum = 0, magnitude = 0;
  try {
    for (const { amplitude: j, mean, factors, shift } of ir.terms as Term[]) {
      let v = arg(j);
      if (factors) {
        if (factors.length === 1 && factors[0].op === 'sigmoid' && ir.terms.length === 1 && v > 0) {
          const index = factors[0].index;
          const log = logisticLogMass(base, arg(index), arg(index+1));
          if (log != null) return Math.log(v)+log;
        }
        const mass = profileMean(base, factors, arg);
        if (!mass) magnitude += Math.abs(v);
        v *= mass;
      } else {
        if (shift) magnitude += Math.abs(v*shift);
        v *= mean!;
      }
      sum += v;
      magnitude += Math.abs(v);
    }
  } catch { return null; }
  return Number.isFinite(sum) && sum > Math.sqrt(Number.EPSILON)*magnitude ? Math.log(sum) : null;
}

function leafLogMassExpr(node: any, ctx: any): any | null {
  const shape = leafRecognize(node, ctx);
  if (!shape) return null;
  _checkBudget(shape.weightBody);
  const moment = logMoment(shape);
  if (moment) {
    _checkBudget(moment);
    return moment;
  }
  if (!shape.logSpace) {
    const linear = linearMass(node, shape);
    if (linear) {
      _checkBudget(linear);
      return linear;
    }
  }
  // A weight with a discontinuity: split ∫₀¹ at u = F(b(θ)) for each breakpoint
  // b (piecewise-mass.ts), since the fixed graded nodes cannot see a window
  // that moves with θ. Refuse a test of the variate with no breakpoint.
  const piecewise = require('./piecewise-mass.ts');
  const bp = piecewise.weightBreakpoints(shape.weightBody, shape.weightParams[0], false);
  if (bp.refuse) {
    throw new Error('normalize(weighted(w, ' + shape.kernel + ')): the weight depends on a latent '
      + 'and has ' + bp.refuse + ', which gives no breakpoint to split Z(θ) at (spec §06).');
  }
  if (bp.exprs.length > 0) {
    const at = piecewise.variesBetweenCuts(shape.weightBody, shape.weightParams[0], false);
    if (at !== null) throw piecewise.variesError(shape.kernel, at);
    const expr = piecewise.leafMassExpr(shape.weightParams[0], shape.weightBody, shape.kernel,
      shape.input, bp.exprs, shape.logSpace);
    _checkBudget(expr);
    return _call('log', expr);
  }
  // The weight's references must remain visible to the batched evaluator.
  // A fixed grid can miss an entire peak as the parameters move.
  return _call('_leafLogMass', node.args[0]);
}

module.exports = { leafLogMassExpr, leafRecognize, linearLogMass };
