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
type Profile = 'difference' | 'sigmoid' | 'gaussian' | 'reciprocal' | 'exp' | 'cos' | 'sin' | 'softplus' | 'sqrt'
  | 'invprobit' | 'probitInterval' | 'complement' | 'power' | 'log1p' | 'hazard' | 'abs' | 'expRoot'
  | 'atan' | 'ramp' | 'expPower' | 'doubleExp' | 'cosh';
type Factor = { op: Profile | 'magnitude' | 'halfLine'; index: number; pair?: number; width?: number; count?: number };
type Term = { amplitude: number; mean?: number; shift?: number; factors?: Factor[] };
type Base = Pick<LeafShape, 'kernel' | 'input'>;
type Axis = {
  lo: number; hi: number; mode: number;
  linearScale?: number;
  point: (t: number) => number;
  inverse: (x: number) => number;
  density: (t: number) => number;
  logDensity?: (t: number) => number;
};

const { integral } = require('./scalar-quadrature.ts');
const { logIntervalProbability } = require('./forward-cdf.ts');
const gammaln = require('@stdlib/math-base-special-gammaln');
const erfc = require('@stdlib/math-base-special-erfc');
const axes = new WeakMap<Base, Axis>();
const { _logaddexp: logaddexp } = require('./value-ops.ts');
const { log_ndtr } = require('./special-functions.ts');

// Work in the natural coordinate of the fixed law. Parameter changes
// move cuts in x, so each change of variable must supply its inverse.
// The omitted tail probability is at most exp(-t).
function integrationAxis({ kernel, input }: Base, t: number, growth = 0): Axis | null {
  const identity = (x: number) => x;
  if (kernel === 'Uniform') {
    const {lo,hi} = input, width = hi-lo;
    return {lo,hi,mode:lo+width/2,linearScale:1,point:identity,inverse:identity,
      density:() => 1/width, logDensity:() => -Math.log(width)};
  }
  if (kernel === 'Laplace') {
    const { location, scale } = input;
    return { lo: -t, hi: t, mode: 0, linearScale: scale, point: z => location+scale*z,
      inverse: x => (x-location)/scale, density: z => 0.5*Math.exp(-Math.abs(z)),
      logDensity: z => -Math.LN2-Math.abs(z) };
  }
  if (kernel === 'InverseGamma') {
    // z = log(scale/x). The left tail of x^g f(x) decays as exp((k-g)z).
    const {shape:k,scale} = input, m = k-growth;
    if (!(m > 0)) return null;
    const c = gammaln(k);
    return { lo: Math.log(m)-1-t/m, hi: Math.log(k+Math.sqrt(2*k*t)+t), mode: Math.log(k),
      point: z => scale*Math.exp(-z), inverse: x => x > 0 ? Math.log(scale/x) : Infinity,
      density: z => Math.exp(k*z-Math.exp(z)-c), logDensity: z => k*z-Math.exp(z)-c };
  }
  if (kernel === 'Normal' || kernel === 'LogNormal') {
    const { mu, sigma } = input, h = Math.sqrt(2*(t+Math.LN2));
    return { lo: -h, hi: h, mode: 0, linearScale: kernel === 'Normal' ? sigma : undefined,
      point: kernel === 'Normal' ? z => mu + sigma*z : z => Math.exp(mu + sigma*z),
      inverse: kernel === 'Normal' ? x => (x-mu)/sigma : x => x > 0 ? (Math.log(x)-mu)/sigma : -Infinity,
      density: z => Math.exp(-0.5*z*z) / Math.sqrt(2*Math.PI),
      logDensity: z => -0.5*z*z-0.5*Math.log(2*Math.PI) };
  }
  if (kernel === 'ChiSquared') {
    const gamma = integrationAxis({kernel:'Gamma', input: {shape:input.shape ?? input.k/2, rate:1}}, t)!;
    const { point, inverse } = gamma;
    return { ...gamma, point: z => 2*point(z), inverse: x => inverse(x/2) };
  }
  if (kernel === 'Weibull' || kernel === 'Rayleigh') {
    // The cumulative hazard is exponential. Its power absorbs the
    // singularity at zero while keeping both endpoints smooth.
    const k = input.shape ?? 2, scale = kernel === 'Rayleigh' ? input.scale*Math.SQRT2 : input.scale;
    const power = Number.isInteger(k) ? 1 : Number.isInteger(2*k) ? 2 : Math.max(2,Math.ceil(4/k));
    const d = k*power;
    if (!(d > 0 && d <= 16)) return null;
    return { lo: 0, hi: t**(1/d), mode: 1,
      point: z => scale*z**power, inverse: x => x > 0 ? (x/scale)**(1/power) : 0,
      logDensity: z => Math.log(d)+(d-1)*Math.log(z)-z**d,
      density: z => {
        const q = z**(d-1);
        return d*q*Math.exp(-z*q);
      } };
  }
  if (kernel === 'Exponential' || kernel === 'Gamma') {
    const { shape: k = 1, rate } = input;
    // Gamma(k,1) has upper tail <= exp(-t) at k + sqrt(2 k t) + t.
    const hi = k === 1 ? t : k + Math.sqrt(2*k*t) + t;
    const c = gammaln(k);
    if (k < 1 || !Number.isInteger(k) && k < 4) {
      // z = (rate*x)^(k/2) absorbs the endpoint singularity.
      const power = k < 1 ? 2/k : 2;
      return { lo: 0, hi: hi**(1/power), mode: 1,
        point: z => z**power/rate, inverse: x => (rate*x)**(1/power),
        logDensity: z => Math.log(power)+(k*power-1)*Math.log(z)-c-z**power,
        density: z => power*z**(k*power-1)*Math.exp(-c-z**power) };
    }
    return { lo: 0, hi, mode: k-1, point: z => z/rate, inverse: x => rate*x,
      logDensity: z => k === 1 ? -z : (k-1)*Math.log(z)-z-c,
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
        density: z => Math.exp(c-a*softplus(-z)-b*softplus(z)),
        logDensity: z => c-a*softplus(-z)-b*softplus(z) };
    }
    return { lo: 0, hi: 1, mode: a+b === 2 ? 0.5 : (a-1)/(a+b-2),
      point: identity, inverse: identity,
      density: z => Math.exp(c + (a-1)*Math.log(z) + (b-1)*Math.log1p(-z)),
      logDensity: z => c + (a === 1 ? 0 : (a-1)*Math.log(z)) + (b === 1 ? 0 : (b-1)*Math.log1p(-z)) };
  }
  if ((kernel === 'StudentT' && input.nu >= 1 && Number.isFinite(input.nu))
      || kernel === 'Cauchy' || kernel === 'HalfCauchy') {
    const k = input.nu ?? 1, scale = input.scale ?? Math.sqrt(k), loc = input.location ?? 0;
    const half = kernel === 'HalfCauchy';
    const c = k === 1 ? (half ? 2 : 1)/Math.PI
      : Math.exp(gammaln((k+1)/2) - gammaln(k/2)) / Math.sqrt(Math.PI);
    if (growth && k-growth < 1) {
      if (!(k > growth)) return null;
      // On the sinh axis the density is proportional to cosh(z)^(-k).
      // Allow for the g powers of cosh consumed by the growing weight.
      const h = Math.acosh(Math.exp(t/(k-growth)));
      if (!Number.isFinite(h)) return null;
      return { lo:-h, hi:h, mode:0, point:z => scale*Math.sinh(z),
        inverse:x => Math.asinh(x/scale), density:z => c*Math.cosh(z)**(-k) };
    }
    return { lo: half ? 0 : -Math.PI/2, hi: Math.PI/2, mode: 0,
      point: z => loc + scale*Math.tan(z), inverse: x => Math.atan((x-loc)/scale),
      density: k === 1 ? () => c : z => c*Math.cos(z)**(k-1) };
  }
  // Quantiles alone bound the omitted probability, not a growing moment.
  if (growth) return null;
  // For a continuous law without a simpler change of variable, use
  // log odds. Read the small probability directly on either side.
  const q = require('./inverse-cdf.ts').QUANTILE[kernel];
  const { CDF, UPPER_QUANTILE, survival } = require('./forward-cdf.ts');
  const upper = UPPER_QUANTILE[kernel];
  if (q && upper && CDF[kernel] && kernel !== 'Dirac') return {
    lo: -t-Math.LN2, hi: t+Math.LN2, mode: 0,
    point: z => z < 0 ? q(sigmoid(z),input) : upper(sigmoid(-z),input),
    inverse: x => Math.log(CDF[kernel](x,input))-Math.log(survival(kernel,x,input)),
    density: z => sigmoid(z)*sigmoid(-z),
  };
  return null;
}

function sigmoid(z: number) { return 1/(1+Math.exp(-z)); }
function softplus(z: number) { return z > 0 ? z+Math.log1p(Math.exp(-z)) : Math.log1p(Math.exp(z)); }

type Fn = (x: number) => number;

// For X conditional on a mixing precision G, the Fourier factor has
// mean exp(-s² Var(X|G)/2). This avoids resolving infinitely many
// oscillations at either end of the arctangent coordinate.
function fourier(base: Base, op: string, a: number, b: number): number | null {
  const { kernel, input } = base;
  const wave = op === 'sin' ? Math.sin : Math.cos;
  if (kernel === 'Normal') return wave(b+a*input.mu)*Math.exp(-0.5*(a*input.sigma)**2);
  if (kernel === 'Cauchy') return wave(b+a*input.location)*Math.exp(-Math.abs(a*input.scale));
  if (kernel === 'LogNormal' && a) {
    // Shift the standard Gaussian contour by iπ sign(a)/(2σ).
    // exp(i a X) becomes exp(-|a| X). Only the Gaussian phase
    // oscillates. For small σ the shift would amplify roundoff.
    const v = Math.sign(a)*Math.PI/(2*input.sigma);
    if (Math.exp(v*v/2)*Number.EPSILON > 2e-13) return null;
    const h = Math.sqrt(v*v-2*Math.log(Number.EPSILON));
    const centre = Math.log(Math.abs(a))+input.mu;
    const g = (z:number) => wave(b-v*z)*Math.exp((v*v-z*z)/2-Math.exp(centre+input.sigma*z));
    const cut = Math.max(-h,Math.min(h,-centre/input.sigma));
    return (integral(g,-h,cut)+integral(g,cut,h))/Math.sqrt(2*Math.PI);
  }
  if (kernel !== 'StudentT') return null;
  const k = input.nu/2;
  if (!a || !wave(b)) return wave(b);
  if (k === 0.5) return wave(b)*Math.exp(-Math.abs(a));
  const { point, density, inverse, lo, hi, mode } =
    integrationAxis({kernel:'Gamma',input:{shape:k,rate:1}},-Math.log(Number.EPSILON))!;
  const d = k*a*a/2;
  const f = (z: number) => density(z)*Math.exp(-d/point(z));
  const cuts = [lo,mode,inverse(d),hi].filter(v => lo <= v && v <= hi).sort((x,y)=>x-y);
  let total = 0;
  for (let i=1;i<cuts.length;i++) if (cuts[i]>cuts[i-1])
    total += integral(f,cuts[i-1],cuts[i],1,2e-13,Number.EPSILON);
  return wave(b)*total;
}

// Each smooth factor supplies the cuts where it varies. Resolve narrow
// features in their own units, even if a panel would miss them entirely.
function profileMean(base: Base, factors: Factor[], arg: (i: number) => number,
    tail = Number.EPSILON): number {
  // A linearly growing factor needs a smaller tail probability. For
  // example, a lognormal first moment lives around z = sigma, not zero.
  let growth = 0;
  for (const {op,index} of factors) {
    if (op === 'sqrt' || op === 'softplus' || op === 'log1p') growth++;
    if (op === 'magnitude') growth += arg(index+2);
    if (op === 'power') growth += Math.max(0,arg(index+2))*arg(index+3);
    if (factors.length === 1 && (op === 'cos' || op === 'sin')) {
      const value = fourier(base,op,arg(index),arg(index+1));
      if (value != null) return value;
    }
  }
  if (growth > 8) return NaN;
  const t = -Math.log(tail);
  const shift = base.kernel === 'LogNormal' ? growth*base.input.sigma : 0;
  const fixed = !growth && tail === Number.EPSILON;
  let extent = growth ? (Math.sqrt(4*t)+shift)**2/2 : t;
  if (growth && base.kernel === 'InverseGamma') {
    // When the turn-on moves beyond the ordinary tail, keep the same
    // relative bound measured from that point in the log coordinate.
    for (const {index:i} of factors) {
      const centre = -arg(i+1)/arg(i);
      if (centre>0 && Number.isFinite(centre)) extent = Math.max(extent,
        2*t+base.input.shape*Math.log(centre/base.input.scale));
    }
  }
  const axis = fixed && axes.get(base) || integrationAxis(base, extent, growth);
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
  type Integrand = (x: number, z: number) => number;
  let weight: Integrand | undefined;
  // Measure displacement from the transition in the quadrature coordinate.
  // Forming a*x+b after adding the location of a narrow shifted profile
  // loses low bits at every node and defeats the panel error estimate.
  function affine(a: number, b: number, fn: Fn): Integrand {
    if (axis?.linearScale && a) {
      const centre = inverse(-b/a), slope = a*axis.linearScale;
      if (centre >= lo && centre <= hi && Number.isFinite(slope)) {
        return (_, z) => fn(slope*(z-centre));
      }
    }
    return x => fn(a*x+b);
  }
  let scale = 1;
  for (const { op, index: j, count = 1 } of factors) {
    const a = arg(j), b = arg(j+1);
    if (!Number.isFinite(a) || !Number.isFinite(b)) return NaN;
    let f: Integrand;
    if (op === 'difference') {
      if (a !== 0 || b >= 0) return NaN;
      scale *= (-Math.expm1(b))**count;
      continue;
    } else if (op === 'gaussian' || op === 'reciprocal' || op === 'sqrt') {
      const h = arg(j+2);
      if (!Number.isFinite(h)) return NaN;
      if (op === 'gaussian') {
        if (!(a < 0 && h <= 0)) return NaN;
        const radius = Math.sqrt(-t/a);
        if ((b-radius === b || b+radius === b) && lo < inverse(b) && inverse(b) < hi) return NaN;
        cut(b-radius); cut(b); cut(b+radius);
        f = x => Math.exp(h + a*(x-b)**2);
      } else {
        if (!(a > 0 && h > 0)) return NaN;
        const radius = Math.sqrt(h/a);
        if (b-radius === b || b+radius === b) return NaN;
        cut(b-radius); cut(b); cut(b+radius);
        const k = op === 'sqrt' ? 0.5 : arg(j+3);
        if (op === 'reciprocal' && !(k < 0 && Number.isFinite(k))) return NaN;
        // A power sharpens the peak on the scale radius / sqrt(|k|).
        if (k < -1) {
          const width = radius / Math.sqrt(-k);
          if (b-width === b || b+width === b) return NaN;
          cut(b-width); cut(b+width);
        }
        f = k === 0.5 ? x => Math.sqrt(h+a*(x-b)**2)
          : k === -1 ? x => 1/(h+a*(x-b)**2) : x => (h+a*(x-b)**2)**k;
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
      if (op === 'exp' || op === 'complement') {
        if ((b > 0 && op === 'complement') || (a > 0 && !(base.kernel === 'Beta' && a+b <= 0))
            || Math.min(point(lo),point(hi)) < 0) return NaN;
        f = op === 'exp' ? x => Math.exp(a*x+b) : x => -Math.expm1(a*x+b);
      } else if (op === 'magnitude' || op === 'halfLine') {
        if (a) cut(-b/a);
        const k = op === 'magnitude' ? arg(j+2) : 0;
        f = affine(a,b, k ? u => Math.abs(u)**k : u => +(u > 0));
      } else if (op === 'power') {
        // A monomial in x followed by an affine map and a power.
        // Split at equal terms, on both sides for even powers.
        const k = arg(j+2), d = arg(j+3);
        const half = Math.min(point(lo),point(hi)) >= 0;
        if (!(a >= 0 && b >= 0 && (b > 0 || k >= 0) && (half || d%2 === 0 || k>=0 && Number.isInteger(k)))) return NaN;
        if (a && b) {
          const r = (b/a)**(1/d);
          cut(r);
          if (!half) cut(-r);
        }
        const power = d === 1 ? (x: number) => x : d === 2 ? (x: number) => x*x
          : d === 4 ? (x: number) => (x*x)*(x*x) : (x: number) => x**d;
        f = k === -1 ? x => 1/(a*power(x)+b) : x => (a*power(x)+b)**k;
      } else if (op === 'log1p') {
        if (Math.min(a*point(lo),a*point(hi))+b < 0 || a < 0) return NaN;
        if (a) cut(1/a);
        f = x => Math.log1p(a*x+b);
      } else if (op === 'expRoot') {
        if (!(a <= 0 && b === 0 && Math.min(point(lo),point(hi)) >= 0)) return NaN;
        if (a) cut((t/a)**2);
        f = x => Math.exp(a*Math.sqrt(x));
      } else if (op === 'abs') {
        const c = arg(j+2);
        if (!(c < 0)) return NaN;
        cut((-b+t/c)/a); cut((-b-t/c)/a);
        f = x => Math.exp(c*Math.abs(a*x+b));
      } else if (op === 'hazard') {
        f = affine(a, b, u => -Math.expm1(-Math.exp(u)));
      } else if (op === 'doubleExp') {
        f = affine(a, b, u => Math.exp(-Math.exp(u)));
      } else if (op === 'atan') {
        f = affine(a, b, Math.atan);
      } else if (op === 'cosh') {
        if (base.kernel !== 'Normal' || factors.length !== 1) return NaN;
        return Math.cosh(a*base.input.mu+b)*Math.exp(0.5*(a*base.input.sigma)**2);
      } else if (op === 'ramp') {
        if (!(a > 0 && b >= 0 && Math.min(point(lo),point(hi)) >= 0)) return NaN;
        cut((1-b)/a);
        f = x => Math.min(1,a*x+b);
      } else if (op === 'expPower') {
        const k = arg(j+2);
        if (!(k > 0 && a >= 0 && b >= 0 && Math.min(point(lo),point(hi)) >= 0)) return NaN;
        if (a) cut((t**(1/k)-b)/a);
        f = x => Math.exp(-((a*x+b)**k));
      } else if (op === 'probitInterval') {
        const c = arg(j+2), d = arg(j+3);
        if (c !== a || !(b > d)) return NaN;
        if (a) cut(-d/a);
        f = x => Math.exp(normalInterval(a*x+d,a*x+b));
      } else if (op === 'invprobit') {
        f = affine(a, b, u => 0.5*erfc(-u/Math.SQRT2));
      } else if (op === 'softplus') f = affine(a, b, softplus);
      else f = affine(a, b, sigmoid);
    }
    if (count > 1) {
      const gate = f;
      f = (x,z) => gate(x,z)**count;
    }
    const prev = weight;
    weight = prev ? (x,z) => prev(x,z)*f(x,z) : f;
  }
  cuts.sort((x,y) => x-y);
  const root = factors.some(f => f.op === 'expRoot');
  if (root && lo < 0) return NaN;
  const g = (z: number) => weight!(point(z),z) * density(z);
  const integrate = root ? (u: number) => 2*u*g(u*u) : g;
  let mass = 0;
  for (let i=1; i<cuts.length; i++) {
    if (cuts[i] !== cuts[i-1]) mass += integral(integrate, root ? Math.sqrt(cuts[i-1]) : cuts[i-1],
      root ? Math.sqrt(cuts[i]) : cuts[i], 1, 2e-13, tail);
  }
  // An absolute tail bound suffices only relative to the integral.
  if (mass === 0 || Math.abs(mass) >= tail / 2e-13) return scale*mass;
  if (tail !== Number.EPSILON || !Number.isFinite(mass)) return NaN;
  return profileMean(base, factors, arg, Math.abs(mass)*Number.EPSILON || Number.MIN_VALUE);
}

/** Express a sum as scalar multiples of fixed or moving functions of x.
 * Unsupported terms leave the entire integral to the general resolver. */
function linearMass(node: any, shape: LeafShape): any | null {
  const { weightParams: [param] } = shape;
  // Use one shape and rate for every Gamma scale.
  const base = shape.kernel === 'ChiSquared'
    ? { kernel:'Gamma', input:{ shape:shape.input.k/2, rate:0.5 } }
    : { kernel: shape.kernel, input: shape.input };
  const { logisticArgument, polynomialCoefficients, reduceWeight, weightRange } = require('./weight-breakpoints.ts');
  const { forEachIRChild, mapIR } = require('./ir-walk.ts');
  const view = require('./let-view.ts').letView(shape.weightBody);
  const reduced = reduceWeight(view.expand(),param);
  const body = reduced.weightGuard ? reduced.args[1] : reduced;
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
    const add = (op: Factor['op'], ...coefficients: any[]) => {
      term.factors!.push({ op, index: args.length });
      args.push(...coefficients);
      return true;
    };
    if (!varying.has(n)) { scaled(n); return true; }
    if (n.kind === 'ref') return add('power',_lit(1),_lit(0),_lit(1),_lit(1));
    // Evaluate the original polynomial at the vertex. Subtracting
    // expanded coefficients can erase the height of a narrow peak.
    const quadratic = (op: Profile, g: any, p: any[], ...extra: any[]) => {
      const c = _call('divide', p[1], _call('mul', _lit(-2), p[2]));
      const at = mapIR(g, (v: any) => v?.kind === 'ref' && v.name === param ? c : v);
      return add(op, p[2], c, at, ...extra);
    };
    const power = (u: any, k: any): boolean => {
      if (u.op === 'pow' && k.value === -1 && Number.isInteger(u.args[1].value))
        return power(u.args[0],_lit(-u.args[1].value));
      if (u.op === 'pow' && u.args[0].kind === 'ref' && !varying.has(u.args[1]))
        return add('power',_lit(1),_lit(0),_call('mul',k,u.args[1]),_lit(1));
      if (u.op === 'add' && !varying.has(k)) {
        const [v,c] = varying.has(u.args[0]) ? u.args : [u.args[1],u.args[0]];
        if (v.op === 'pow' && Number.isInteger(v.args[1].value) && v.args[1].value > 0 && !varying.has(c)) {
          const d = v.args[1], line = polynomialCoefficients(v.args[0],param,1,true);
          if (line?.length === 2 && (line[0].value === 0 || v.args[0].op === 'divide'
              && v.args[0].args[0].kind === 'ref' && v.args[0].args[0].name === param))
            return add('power',_call('pow',line[1],d),c,k,d);
        }
      }
      const p = !varying.has(k) && polynomialCoefficients(u,param,undefined,true);
      if (p?.length === 3 && (k.value < 0 || k.op === 'neg'))
        return quadratic('reciprocal',u,p,k);
      return p?.length >= 2 && p.slice(1,-1).every((v:any) => v.kind === 'lit' && v.value === 0)
        && add('power',p.at(-1),p[0],k,_lit(p.length-1));
    };
    const affine = (op: Factor['op'], t: any, ...extra: any[]) => {
      const p = polynomialCoefficients(t,param,1,true);
      return p?.length === 2 && add(op,p[1],p[0],...extra);
    };
    if (n.op === 'abs') return affine('magnitude',x,_lit(1));
    if (n.op === 'ifelse' && (y.value === 0 || n.args[2].value === 0)
        && ['lt','le','gt','ge'].includes(x.op)) {
      // On a continuous support an open and a closed cut have equal
      // mass. The point evaluator retains the original comparison.
      const [l,r] = x.args;
      const rising = (x.op === 'gt' || x.op === 'ge') !== (y.value === 0);
      return affine('halfLine',rising ? _call('sub',l,r) : _call('sub',r,l))
        && factor(y.value === 0 ? n.args[2] : y,term);
    }
    if (n.op === 'pow') {
      if (x.kind !== 'ref' && y.value > 0 && y.value%2 === 0 && affine('magnitude',x,y)) return true;
      if (power(x,y)) return true;
      // Keep the edges of a powered window together even if both
      // CDFs round to one. Its sign belongs to the amplitude.
      if (!Number.isSafeInteger(y.value) || y.value <= 0) return false;
      const start = term.factors!.length;
      const outer = args[amplitude];
      args[amplitude] = _lit(1);
      if (!factor(x,term)) return false;
      args[amplitude] = _call('mul',outer,_call('pow',args[amplitude],y));
      const group = term.factors!.slice(start);
      if (group.every(f => ['sigmoid','difference','invprobit','probitInterval'].includes(f.op))) {
        for (const f of group) f.count = (f.count ?? 1)*y.value;
      } else if (y.value === 2) term.factors!.push(...group);
      else return false;
      return true;
    }
    if (!sigmoid && n.op === 'mul') return factor(x,term) && factor(y,term);
    if (n.op === 'add' && !sigmoid) {
      const p = polynomialCoefficients(n,param,undefined,true);
      if (p?.length >= 2 && p.slice(1,-1).every((v:any) => v.kind === 'lit' && v.value === 0))
        return add('power',p.at(-1),p[0],_lit(1),_lit(p.length-1));
    }
    if (!sigmoid && n.op === 'divide' && !varying.has(y)) {
      args[amplitude] = _call('divide', args[amplitude], y);
      return factor(x,term);
    }
    if (!sigmoid && n.op === 'divide' && varying.has(x)) {
      return factor(x,term) && power(y,_lit(-1));
    }
    const complement = n.op === 'sub' && x.kind === 'lit' && x.value === 1 && y.op === 'exp';
    if (n.op === 'neg' && x.op === 'expm1') return affine('complement',x.args[0]);
    if (n.op === 'exp' && x.op === 'neg') {
      const t = x.args[0];
      if (t.op === 'exp') return affine('doubleExp',t.args[0]);
      if (t.op === 'pow' && !Number.isInteger(t.args[1].value) && !varying.has(t.args[1]))
        return affine('expPower',t.args[0],t.args[1]);
    }
    if (n.op === 'atan') return affine('atan',x);
    if (n.op === 'cosh') return affine('cosh',x);
    if (n.op === 'min' && x.value === 1) return affine('ramp',y);
    if (n.op === 'sub' && !sigmoid && !complement) {
      // A difference of parallel logistic transitions is a product.
      // Neither tail requires subtraction of rounded probabilities.
      const probit = x.op === 'invprobit' && y.op === 'invprobit';
      const u = probit ? x.args[0] : logisticArgument(x), v = probit ? y.args[0] : logisticArgument(y);
      if (!u || !v) return false;
      const a = polynomialCoefficients(u, param, 1, true);
      const b = polynomialCoefficients(v, param, 1, true);
      if (a?.length !== 2 || b?.length !== 2) return false;
      const gap = polynomialCoefficients(require('./weight-breakpoints.ts').edgeDifference(v,u),param,1,true);
      if (!gap) return false;
      // Separate orientation from magnitude. The scalar amplitude can
      // reverse the sign of a window as both endpoints move.
      const reversed = _call('lt',_lit(0),gap[0]);
      const hi = _call('max',a[0],b[0]), lo = _call('min',a[0],b[0]);
      scaled(_call('ifelse',reversed,_lit(-1),_lit(1)));
      if (probit) return add('probitInterval', a[1],hi,b[1],lo);
      const k = term.factors!.length;
      add('sigmoid', a[1],hi);
      add('sigmoid', _call('neg', b[1]), _call('neg',lo));
      const [left,right] = term.factors!.slice(k);
      left.pair = right.index;
      right.pair = left.index;
      left.width = right.width = args.length+1;
      return add('difference',gap[1] ?? _lit(0),_call('neg',_call('abs',gap[0])));
    }
    if (!sigmoid && n.op === 'divide') {
      scaled(x);
      return power(y,_lit(-1));
    }
    if (n.op === 'exp' && x.op === 'mul') {
      const [u,v] = varying.has(x.args[0]) ? x.args : [x.args[1],x.args[0]];
      if (u.op === 'sqrt' && u.args[0].kind === 'ref' && !varying.has(v)) return add('expRoot',v,_lit(0));
      if (u.op === 'abs' && !varying.has(v)) return affine('abs',u.args[0],v);
    }
    if (n.op === 'exp' && (x.op === 'divide' || x.op === 'neg')) {
      const abs = x.args[0].op === 'neg' ? x.args[0].args[0] : x.args[0];
      if (abs.op === 'abs' && !varying.has(x.args[1])) {
        const p = polynomialCoefficients(abs.args[0],param,1,true);
        if (p?.length === 2) return add('abs',p[1],p[0],x.op === 'neg' ? _lit(-1)
          : _call('divide',_lit(x.args[0].op === 'neg' ? -1 : 1),x.args[1]));
      }
    }
    const hazard = complement && y.args[0].op === 'neg' && y.args[0].args[0].op === 'exp';
    const op = n.op === 'log1p' && x.op === 'exp' ? 'softplus' : hazard ? 'hazard' : complement ? 'complement' : n.op;
    if (!sigmoid && !['exp','sqrt','cos','sin','softplus','log1p','invprobit','complement','hazard'].includes(op)) return false;
    const g = sigmoid || (hazard ? y.args[0].args[0].args[0]
      : complement ? y.args[0] : n.op === 'log1p' && x.op === 'exp' ? x.args[0] : x);
    const p = polynomialCoefficients(g, param, 2, true);
    if (n.op === 'sqrt' && p?.length === 2) return add('power',p[1],p[0],_lit(0.5),_lit(1));
    if (!p) return false;
    if (p.length <= 2 && n.op !== 'sqrt') {
      return add(sigmoid ? 'sigmoid' : op, p[1] ?? _lit(0), p[0]);
    }
    return p.length === 3 && (n.op === 'exp' || n.op === 'sqrt')
      && quadratic(n.op === 'exp' ? 'gaussian' : 'sqrt',g,p);
  }
  function collect(n: any, coeff: any): boolean {
    if (!varying.has(n)) {
      terms.push({ amplitude: args.push(_call('mul', coeff, n))-1, mean: 1 });
      return true;
    }
    const [x,y] = n.args ?? [];
    if (n.op === 'neg' && x.op !== 'expm1') return collect(x, _call('neg',coeff));
    if (!logisticArgument(n)
        && !(n.op === 'sub' && x.value === 1 && y.op === 'exp')) {
      if (n.op === 'add' || n.op === 'sub' && !(x.op === y.op && ['invlogit','invprobit'].includes(x.op))) {
        return collect(x, coeff) && collect(y, n.op === 'add' ? coeff : _call('neg', coeff));
      }
      if (n.op === 'mul' && (!varying.has(x) || !varying.has(y))) {
        const [scale, term] = varying.has(x) ? [y,x] : [x,y];
        return collect(term, _call('mul', coeff, scale));
      }
      if (n.op === 'mul') {
        // Distribute a single offset over the other factors. Keep
        // arbitrary products of sums factored.
        const [u,v] = x.op === 'add' ? [x,y] : [y,x];
        if (u.op === 'add' && v.op !== 'add' && !varying.has(u.args[0])) {
          const rest = _call('mul',u.args[1],v);
          varying.add(rest);
          if (live.has(u.args[1]) || live.has(v)) live.add(rest);
          return collect(v,_call('mul',coeff,u.args[0])) && collect(rest,coeff);
        }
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
  const guard = reduced.weightGuard ? args.push(view.reclose(reduced.args[0]))-1 : undefined;
  return { ..._call('_leafLogMass', ...args), base, terms, guard };
}

// In a remote tail even Z can underflow. Centre the integral before
// evaluating it. The Normal exponential tilt shifts the mean by a σ².
// For the exponential density shift to the transition and integrate the
// two decaying halves in units of their own decay rates.
function logisticLogMass(base: Base, slope: number, intercept: number, offset: number): number | null {
  const { kernel, input } = base;
  const c0 = intercept-offset;
  if (kernel === 'Normal') {
    const a = slope * input.sigma, b = slope * input.mu + intercept;
    if (b + a*a < 0) {
      const shifted = -intercept - a*a;
      const mean = profileMean(base, [{ op:'sigmoid', index:0 }], i => i ? shifted : -slope);
      if (mean > 0) return c0 + slope*input.mu + 0.5*a*a + Math.log(mean);
    }
  }
  if ((kernel === 'Exponential' || kernel === 'Gamma') && intercept < 0 && slope < input.rate) {
    // σ(t) = exp(t) σ(-t). Move exp(s x) into the Gamma rate.
    const r = input.rate-slope, k = input.shape ?? 1;
    if (intercept + slope*k/r < 0) {
      const tilted = { kernel, input: { ...input, rate:r } };
      const mean = profileMean(tilted,[{op:'sigmoid',index:0}],i => i ? -intercept : -slope);
      if (mean > 0) return c0 - k*Math.log1p(-slope/input.rate) + Math.log(mean);
    }
  }
  if (kernel === 'Exponential' && slope === input.rate && intercept < 0)
    return c0 + Math.log(softplus(-intercept));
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
    return Math.log(left+right) - (c+offset);
  }
  // For a remote Gamma transition, factor out the density at its
  // centre. Work in distances from it to retain the low bits even
  // when the centre is many standard deviations above the mean.
  if (kernel === 'Gamma' && slope > input.rate && intercept < 0) {
    const c = -intercept/slope, k = input.shape, r = input.rate;
    const span = -2*Math.log(Number.EPSILON);
    if (c*(slope-r) > 2*span && c*r > 2*Math.max(k,span) && k >= 0.5) {
      const side = (sign:number,rate:number) => integral((u:number) =>
        Math.exp((k-1)*Math.log1p(sign*u/(rate*c))-u)*sigmoid(slope*u/rate), 0,span);
      const v = side(-1,slope-r)/(slope-r)+side(1,r)/r;
      return k*Math.log(r)-gammaln(k)+(k-1)*Math.log(c)-(c*r+offset)+Math.log(v);
    }
  }
  // Conditioning on a standard logistic E gives E[S((E-b)/a)],
  // where S is the base survival probability. Integrate in E when
  // the transition lies beyond the resolved upper tail of the base.
  if (slope > 0 && intercept < Math.log(Number.EPSILON)) {
    const {logIntervalProbability} = require('./forward-cdf.ts');
    const logS = (e: number) => logIntervalProbability(kernel,input,(e-intercept)/slope,Infinity);
    const anchor = logS(0);
    // When the base tail is lighter than the gate, the integral need
    // not be concentrated near the edge. Use the base coordinate then.
    if (anchor > intercept && anchor < 0) {
      const span = -Math.log(Number.EPSILON);
      const g = (e: number) => Math.exp(logS(e)-anchor-softplus(e)-softplus(-e));
      // Survival increases to the left. The absolute bound 1 suffices
      // there. Split in doubling intervals so no panel misses the mode.
      let sum = integral(g,0,span), stop = span-anchor;
      if (kernel === 'Gamma' && slope > input.rate && input.shape >= 1)
        stop = Math.min(stop, (span-Math.log1p(-input.rate/slope))/(1-input.rate/slope));
      for (let l=0,r=Math.min(span,stop); l<stop; l=r,r=Math.min(2*r,stop)) {
        sum += integral(g,-r,-l,1,2e-12,Number.EPSILON);
      }
      if (Number.isFinite(sum) && sum > 0) return (anchor-offset)+Math.log(sum);
    }
  }
  if (kernel === 'Beta' && intercept + Math.max(0,slope) < 0 && Math.abs(slope)<-Math.log(Number.EPSILON)) {
    const top = Math.max(0,slope);
    const v = [slope,-top,-slope,-intercept];
    // The exponential factor uses the end of the interval as origin.
    const mean = profileMean(base,[{op:'exp',index:0},{op:'sigmoid',index:2}],i => v[i]);
    if (mean > 0) return c0+top+Math.log(mean);
  }
  return null;
}

const standardNormal = {mu:0,sigma:1};
function normalInterval(lo:number, hi:number): number {
  return logIntervalProbability('Normal', standardNormal,lo,hi);
}

// At the critical Gamma rate the exponential tail cancels the leading
// exponential of the gate. Integrate the remaining power up to the
// transition, then integrate only its smooth correction in local units.
function criticalGamma(k:number, c:number, offset:number, op:string): number | null {
  const d = -2*Math.log(Number.EPSILON);
  if (!(c > 2*d && c > 2*k)) return null;
  const edge = integral((t:number) => Math.exp((k-1)*Math.log1p(t/c)-t)
    * (op === 'softplus' ? softplus(t) : sigmoid(t)), -d,d,2);
  return -(c+offset)+k*Math.log(c)-gammaln(k+1)
    +Math.log(Math.exp(k*Math.log1p(-d/c))+k*edge/c);
}

// softplus(t) = E[(t-E)₊] for a standard logistic E. Integrating a
// truncated first moment keeps the tail resolved even when the gate
// width is less than one unit in the last place at the threshold.
function logNormalTurn(input:Base['input'], a:number, b:number) {
  const {mu,sigma} = input;
  const m = mu + sigma*sigma/2;
  const moment = (e:number) => {
    const x = (e-b)/a;
    if (x<=0) return logaddexp(m,Math.log(-x));
    const l = Math.log(x), z = (l-mu)/sigma;
    const first = m+log_ndtr(sigma-z);
    return first+Math.log(-Math.expm1(l+log_ndtr(-z)-first));
  };
  const h = moment(0), span = -Math.log(Number.EPSILON);
  if (!Number.isFinite(h)) return null;
  const f = (e:number) => Math.exp(moment(e)-h-softplus(e)-softplus(-e));
  // For e < 0 the moment is at most E[X] + |e|/a.
  const limit = 2*(span+Math.max(0,m-h,-Math.log(a)-h));
  const tol = Math.max(2e-13,Math.abs(h)*32*Number.EPSILON);
  let area = integral(f,0,span,1,tol);
  for (let l=0,r=span;l<limit;l=r,r=Math.min(limit,2*r)) area += integral(f,-r,-l,1,tol);
  return Math.log(a)+h+Math.log(area);
}

// At a distant rising edge integrate in displacement from that edge.
// Both logistic and complementary log-log gates satisfy g(t) <= min(1,exp(t)).
// Thus the left tail is bounded even without a density bound. On the right
// a falling factor gives the same bound, or all gates saturate and the
// remaining integral is the survival probability of the base law.
function translatedMass(base:Base, factors:Factor[], arg:(i:number)=>number, offset:number) {
  const span = -Math.log(Number.EPSILON);
  let centre = 0, slope = 0, tilt = 0, shift = 0;
  // Only the two edges of the same interval share a gap. Parallel
  // edges in another factor have their own displacement.
  let anchorIndex = -1;
  for (const {op,index:i,count=1} of factors) {
    const a=arg(i), b=arg(i+1);
    if (op === 'exp' && a <= 0) { tilt += a; shift += b; }
    else if (op === 'difference' && a === 0 && b < 0) {
      shift += count*Math.log(-Math.expm1(b));
    } else if (op === 'sigmoid' || op === 'hazard') {
      if (a > 0 && -b/a > centre) { centre = -b/a; slope = a; anchorIndex=i; }
    } else return null;
  }
  if (!(slope+tilt > 0 && centre*(slope+tilt) > 2*span)) return null;
  const {kernel,input} = base;
  const law = require('./sampler-registry.ts').REGISTRY[kernel];
  if (!law?.logpdfFn) return null;
  const params = law.params.map((p:string) => input[p]);
  const pdf = (t:number) => law.logpdfFn(centre+t,...params);
  const anchor = pdf(0);
  const depth = 2*span+Math.max(0,-anchor)*(1+4*Number.EPSILON)+Math.log1p(slope);
  const lo = -depth/(slope+tilt);
  if (!(lo > -centre)) return null;
  let hi = tilt < 0 ? -depth/tilt : Infinity, stop = 0;
  const cuts = [lo,0], logs:Fn[] = [];
  for (const {op,index:i,pair,width,count=1} of factors) {
    if (op !== 'sigmoid' && op !== 'hazard') continue;
    const a=arg(i), b=arg(i+1);
    const d = i === anchorIndex ? 0 : pair === anchorIndex ? -arg(width!) : a*centre+b;
    if (a < 0) hi = Math.min(hi,(depth+d)/(-a-tilt));
    if (a > 0) stop = Math.max(stop,(span+Math.log(count)-d)/a);
    if (!a) return null;
    cuts.push(-d/a);
    logs.push(op === 'sigmoid' ? t => -count*softplus(-a*t-d) : t => {
      const u = a*t+d;
      return u < -span ? u : Math.log(-Math.expm1(-Math.exp(u)));
    });
  }
  const saturated = hi === Infinity;
  if (saturated) hi = stop;
  if (!(hi > 0 && Number.isFinite(hi))) return null;
  // Keep the density ratio in local coordinates for exponential tails.
  const rate = input.rate ?? (kernel === 'Laplace' && centre+lo >= input.location ? 1/input.scale : 0);
  const relative = rate && (kernel === 'Gamma' || kernel === 'Exponential' || kernel === 'Laplace')
    ? (t:number) => ((input.shape ?? 1)-1)*Math.log1p(t/centre)-rate*t : (t:number) => pdf(t)-anchor;
  const score = (t:number) => {
    let v = relative(t)+tilt*t;
    for (const f of logs) v += f(t);
    return v;
  };
  // Split long panels geometrically, including those for which the
  // distance to the edge exceeds the resolution of a peak search.
  for (let x=span/slope; x>0 && x<Math.max(-lo,hi); x*=2) cuts.push(-x,x);
  cuts.push(hi);
  const left = logIntegral(t => score(-t),cuts.filter(t => t>=lo && t<=0).map(t => -t).sort((a,b)=>a-b));
  const right = logIntegral(score,cuts.filter(t => t>=0 && t<=hi).sort((a,b)=>a-b));
  if (left == null || right == null) return null;
  let mass = logaddexp(left,right)+anchor;
  if (saturated) {
    const tail = require('./forward-cdf.ts').logIntervalProbability(kernel,input,centre+hi,Infinity);
    if (!Number.isFinite(tail)) return null;
    mass = logaddexp(mass,tail);
  }
  return mass > span-depth ? mass+(shift-offset)+tilt*centre : null;
}

function tiltedProduct(base: Base, factors: Factor[], arg: (i:number)=>number, offset: number) {
  if (factors.some(({op,index:i}) => (op === 'sigmoid' || op === 'hazard') && arg(i+1) < 2*Math.log(Number.EPSILON))
      && (factors.length > 1 || factors[0].count || factors[0].op === 'hazard')) {
    const local = translatedMass(base,factors,arg,offset);
    if (local != null) return local;
  }
  if (factors.some(f => f.count)) return null;
  if (factors.length === 1) {
    const {op,index:i}=factors[0];
    const a=arg(i), b=arg(i+1);
    if (b < Math.log(Number.EPSILON) && a > 0) {
      if (base.kernel === 'LogNormal' && op === 'softplus') return logNormalTurn(base.input,a,b);
      if (base.kernel === 'Gamma' && a === base.input.rate && (op === 'softplus' || op === 'sigmoid'))
        return criticalGamma(base.input.shape,-b,offset,op);
    }
    if (op === 'invprobit' && a > 0 && b < Math.log(Number.EPSILON) && base.kernel !== 'Normal') {
      // Φ(ax+b) = P(Z <= ax+b). Integrating the base survival against
      // the independent Z remains well scaled past the last CDF value.
      const { logIntervalProbability } = require('./forward-cdf.ts');
      const survival = (z:number) => logIntervalProbability(base.kernel,base.input,(z-b)/a,Infinity);
      const h=Math.sqrt(2*(-Math.log(Number.EPSILON)-survival(0)));
      if (Number.isFinite(h)) {
        const score=(z:number) => survival(z)-0.5*(z*z+Math.log(2*Math.PI));
        const mass=logIntegral(score,[-h,Math.max(-h,b),0,h]);
        if (mass!=null) return mass-offset;
      }
    }
    // Split a two-sided exponential at its location. On each half,
    // integrate by parts: E[f(b+aX)] = f(b) + a/r E[f'(b+aX)].
    if (b < Math.log(Number.EPSILON) && ['sigmoid','softplus'].includes(op)
        && (base.kernel === 'Laplace' || base.kernel === 'Exponential') && a !== 0) {
      const centre=b+a*(base.input.location ?? 0);
      const half = (s:number,r:number) => {
        const leaf = {kernel:'Exponential',input:{rate:r}};
        const part = logisticLogMass(leaf,s,centre,offset);
        if (part==null || op==='sigmoid') return part;
        const first = centre-offset;
        if (s<0) return first+Math.log1p(s/r*Math.exp(part-first));
        return logaddexp(first,Math.log(s/r)+part);
      };
      if (base.kernel === 'Exponential') return half(a,base.input.rate);
      if (centre < Math.log(Number.EPSILON)) {
        const pos = half(a,1/base.input.scale), neg = half(-a,1/base.input.scale);
        if (pos!=null && neg!=null) return logaddexp(pos,neg)-Math.LN2;
      }
    }
  }
  const gate = factors.find(f => f.op === 'sigmoid');
  if (!gate || factors.length > 2) return null;
  const s = arg(gate.index), b = arg(gate.index+1);
  const other = factors.length === 2 ? factors[factors[0] === gate ? 1 : 0] : null;
  if (!other) return logisticLogMass(base,s,b,offset);
  const j = other.index, a = arg(j), m = arg(j+1);
  if (other.op === 'gaussian' && a < 0) {
    const centre = m-s/(2*a);
    if (b+s*centre < 0) {
      const v = [-s,-b,a,centre,0];
      const mean = profileMean(base,[{op:'sigmoid',index:0},{op:'gaussian',index:2}],i => v[i]);
      if (mean > 0) return (b-offset)+arg(j+2)+s*(m-s/(4*a))+Math.log(mean);
    }
  }
  if (other.op === 'exp' && (base.kernel === 'Exponential' || base.kernel === 'Gamma')) {
    const r = base.input.rate-a, k = base.input.shape ?? 1;
    if (r > 0) {
      const log = logisticLogMass({kernel:base.kernel,input:{...base.input,rate:r}},s,b,offset);
      if (log != null) return m-k*Math.log1p(-a/base.input.rate)+log;
    }
  }
  return null;
}

// Limit of -log f(x) / |x| in both tails, for densities on the whole
// line. A quadratic tail absorbs any linear tilt, a power tail none.
function linearTailRate({ kernel, input }: Base): number | undefined {
  if (kernel === 'Normal') return Infinity;
  if (kernel === 'Laplace') return 1/input.scale;
  if (kernel === 'StudentT' || kernel === 'Cauchy') return 0;
  return undefined;
}

// Integrate a positive product as one log density. Scaling the factors
// separately loses the part where the rising weight and falling density
// balance. The scale of each panel is its own maximum, in base coordinates.
function logProfile(base: Base, factors: Factor[], arg: (i:number)=>number, offset: number): number | null {
  const { kernel, input } = base;
  const tailRate = linearTailRate(base);
  const span = -Math.log(Number.EPSILON);
  const logs: Fn[] = [], edges: number[] = [];
  let growth = 0, slope = 0, depth = 0, shift = 0, centreSum = 0, displacement = 0;
  let lower = -Infinity, upper = Infinity;
  for (const {op,index:i,count=1} of factors) {
    const a = arg(i), b = arg(i+1);
    if (!Number.isFinite(a+b)) return null;
    if (op === 'magnitude') {
      const k = arg(i+2);
      if (a) edges.push(-b/a);
      growth += k;
      logs.push(x => k*Math.log(Math.abs(a*x+b)));
      continue;
    }
    if (op === 'halfLine') {
      if (a > 0) lower = Math.max(lower,-b/a);
      else if (a < 0) upper = Math.min(upper,-b/a);
      else return null;
      continue;
    }
    if (op === 'power') {
      const k = arg(i+2), d = arg(i+3);
      if (!(k >= 0 && a >= 0 && b >= 0 && d > 0 && Number.isInteger(d))) return null;
      if (d%2 && !(b === 0 && k%2 === 0) && ['Normal','Laplace','StudentT','Cauchy'].includes(kernel)) return null;
      growth += k*d;
      logs.push(x => k*Math.log(Math.abs(a*x**d+b)));
      continue;
    }
    if (op === 'exp') {
      if (a > 0 && tailRate === undefined && kernel !== 'Beta') return null;
      slope += Math.abs(a);
      if (a < 0 && kernel === 'LogNormal') {
        // On x <= 1/|a| this factor is at least exp(b-1). Include
        // that part of the lower tail even for an extreme tilt.
        const z = (-Math.log(-a)-input.mu)/input.sigma;
        depth += 1-log_ndtr(z);
      }
      shift += b;
      logs.push(x => a*x);
      continue;
    }
    if (op === 'complement' && a <= 0 && b <= 0) {
      logs.push(x => Math.log(-Math.expm1(a*x+b)));
      continue;
    }
    if (op === 'difference') {
      if (a !== 0 || !(b < 0)) return null;
      shift += count*Math.log(-Math.expm1(b));
      continue;
    }
    if (op !== 'sigmoid' && op !== 'softplus' && op !== 'hazard' && op !== 'invprobit' && op !== 'probitInterval') return null;
    if (a) edges.push(-b/a,(-b-span)/a,(-b+span)/a);
    if (op === 'probitInterval' || op === 'invprobit') {
      const d = op === 'probitInterval' ? arg(i+3) : -Infinity;
      if (op === 'probitInterval' && (arg(i+2) !== a || !(d < b))) return null;
      if (kernel === 'Normal' && factors.length === 1 && count === 1) {
        // P(Z <= aX+b) and its interval form use the same Normal Z-aX.
        const s = Math.hypot(1,a*input.sigma);
        return normalInterval((a*input.mu+d)/s,(a*input.mu+b)/s)-offset;
      }
      if (a && Number.isFinite(d)) edges.push(-d/a);
      // At the base mean a Gaussian CDF can already be in its
      // quadratic tail. A linear tilt bound alone omits the mode.
      if (a && kernel === 'Normal') {
        const z = a*input.mu;
        const distance = Math.max(0,-b-z,d+z);
        displacement = Math.max(displacement,distance/(Math.abs(a)*input.sigma));
      }
      logs.push(x => count*normalInterval(a*x+d,a*x+b));
      depth += count*Math.max(0,-b,d)**2/2;
      continue;
    }
    slope += count*Math.abs(a);
    if (op === 'softplus') growth++;
    // Split off b in the left tail before adding a*x. This remains
    // accurate even when b is so large that b+a*x rounds back to b.
    const centre = b < -span ? b : 0;
    centreSum += count*centre;
    depth -= count*centre;
    logs.push(x => {
      const u = a*x, t = u+b;
      if (t < -span) return count*(u+(b-centre));
      if (op === 'sigmoid') return count*(-softplus(-t)-centre);
      return Math.log(op === 'softplus' ? softplus(t) : -Math.expm1(-Math.exp(t)))-centre;
    });
  }
  shift += centreSum-offset;
  // An exponential tilt bounds the displacement of the mode. In a
  // lighter tail use this bound even if the gate is arbitrarily far away.
  let t = 2*(span+depth);
  if (kernel === 'Normal') t = (2*Math.sqrt(span)+input.sigma*slope+displacement)**2/2;
  if (kernel === 'Weibull' && input.shape > 1 && factors.every(f => f.op !== 'invprobit' && f.op !== 'probitInterval'))
    t = Math.min(t,4*span+(2*slope*input.scale)**(input.shape/(input.shape-1)));
  if (kernel === 'Beta') t = 2*span+Math.abs(slope);
  const angular = tailRate === 0;
  if (tailRate !== undefined && tailRate < Infinity) {
    if (angular && !factors.some(f => f.op === 'exp')) return null;
    // At either end the gate and the base must absorb any exponential
    // growth. Measure the tail length in units of the remaining decay.
    for (const sign of [-1,1]) {
      let rate=0;
      for (const f of factors) {
        const a = sign*arg(f.index);
        if (f.op === 'exp') rate += a;
        // A Gaussian interval or the falling tail of its CDF dominates
        // every linear tilt. The angular map includes the entire tail.
        if (angular && (f.op === 'probitInterval' && a !== 0 || f.op === 'invprobit' && a < 0))
          rate = -Infinity;
        if (f.op === 'sigmoid' || f.op === 'softplus' || f.op === 'hazard') rate += (f.count ?? 1)*Math.min(0,a);
      }
      if (angular && rate > 0) return null;
      if (!angular && rate > 0) {
        const decay = 1-rate/tailRate;
        if (!(decay > 0)) return null;
        t = Math.max(t,2*(span+depth)/decay);
      }
    }
    if (angular) t = 2*span;
  }
  const axis = integrationAxis(base,t,growth);
  if (!axis || !Number.isFinite(axis.hi-axis.lo)) return null;
  // A vanishing density on the integration axis can conceal the mode.
  // Only the compact angular coordinate needs no log density.
  if (!axis.logDensity && !angular) return null;
  const {mode,point,inverse,density,logDensity} = axis;
  const lo = Number.isFinite(lower) ? Math.max(axis.lo,inverse(lower)) : axis.lo;
  const hi = Number.isFinite(upper) ? Math.min(axis.hi,inverse(upper)) : axis.hi;
  if (!(lo < hi)) return null;
  const cuts = [lo,hi,mode,...edges.map(inverse),inverse(0)].filter(z=>z>=lo && z<=hi).sort((a,b)=>a-b);
  const score = (z:number) => {
    let v = logDensity ? logDensity(z) : Math.log(density(z));
    const x = point(z);
    for (const f of logs) v += f(x);
    return v;
  };
  const log = logIntegral(score,cuts);
  return log == null ? null : shift+log;
}

function logIntegral(score: Fn, cuts: number[]): number | null {
  const span = -Math.log(Number.EPSILON);
  let log = -Infinity;
  const panels = [];
  for (let i=1;i<cuts.length;i++) {
    const l=cuts[i-1], r=cuts[i];
    if (l === r) continue;
    // Locate the peak within the smooth piece, then measure widths
    // outwards in powers of two. A long empty panel must not hide a peak.
    let low=l, high=r;
    const left=score(l), right=score(r);
    for (let j=0;j<80;j++) {
      const d=(high-low)/3;
      if (low+d === low || high-d === high) break;
      const a=score(low+d), b=score(high-d);
      if (a < b || a === b && left < right) low+=d;
      else high-=d;
    }
    // At a boundary mode even a short final bracket can span many
    // log units. Integrate out from the highest sampled point.
    const centre=(low+high)/2, h=Math.max(score(centre),left,right);
    const mid=h===left ? l : h===right ? r : centre;
    if (h === -Infinity) continue;
    if (!Number.isFinite(h)) return null;
    // For an extreme log density the bounds from the bracket and the
    // whole panel can already round to the same floating-point value.
    if (h+Math.log(r-l)===h && low<mid && mid<high &&
        Math.min(score(mid),Math.max(score(low),score(high)))+Math.log(Math.min(high-mid,mid-low)) === h) {
      log=logaddexp(log,h+Math.log(r-l));
      continue;
    }
    panels.push({l,r,mid,h,bound:h+Math.log(r-l)});
  }
  // Resolve the largest panels first. A far tail that cannot affect
  // the sum need not be integrated at the precision of its own peak.
  panels.sort((a,b) => b.bound-a.bound);
  for (const {l,r,mid,h,bound} of panels) {
    if (bound < log-span) break;
    let mass=0;
    for (const end of [l,r]) {
      const length=Math.abs(end-mid), sign=Math.sign(end-mid);
      let step=length;
      while (step>0 && score(mid+sign*step)<h-span) {
        if (mid+sign*step === mid) return null;
        step/=2;
      }
      const f=(u:number) => Math.exp(score(mid+sign*u)-h);
      for (let a=0,b=step; a<length; a=b,b=Math.min(2*b,length)) {
        if (b<=a) return null;
        mass+=integral(f,a,b,1,Math.max(2e-13,Math.abs(h)*8*Number.EPSILON),Number.EPSILON*(b-a));
        if (b<length && score(mid+sign*b)<h-span) break;
      }
    }
    const part=h+Math.log(mass);
    if (!Number.isFinite(part)) return null;
    log = logaddexp(log,part);
  }
  return Number.isFinite(log) ? log : null;
}

// On a bounded support the maximum probit argument can itself be
// far into the left tail. For top = -t and distance D to that edge,
// exp(t²/2) E[Φ(-t-|a|D)] is the integral of
// exp(-z-z²/(2t²)) P(D ≤ z/(t|a|)) / (t √(2π)) over z ≥ 0.
function edgeMass(base:Base, bounds:number[], a:number, b:number) {
  const [lo,hi] = bounds, t = -(b+a*(a>0 ? hi : lo));
  const {logEdgeProbability} = require('./forward-cdf.ts');
  const edge = (z:number) => logEdgeProbability(base.kernel,base.input,lo,hi,a>0,z/t/Math.abs(a));
  // Integrating on [1,2] alone gives a lower bound exp(-3) P(D ≤ 1/(t|a|)).
  const end = 3-Math.log(Number.EPSILON)-edge(1);
  if (!Number.isFinite(end)) return null;
  const cut = t*Math.abs(a)*(hi-lo);
  // The CDF can have a square-root singularity at either endpoint.
  // z = cut sin²(u) smooths both. Beyond the support the CDF is one.
  const top = cut<=end ? Math.PI/2 : Math.asin(Math.sqrt(end/cut));
  let log = logIntegral(u => {
    const z=cut*Math.sin(u)**2;
    return edge(z)-z-0.5*(z/t)**2+Math.log(cut*Math.sin(2*u));
  }, [0,top]);
  if (log != null && cut<end) {
    const tail=logIntegral(z=>-z-0.5*(z/t)**2,[cut,end]);
    if (tail == null) return null;
    log=logaddexp(log,tail);
  }
  return log == null ? null : log-Math.log(t)-0.5*Math.log(2*Math.PI);
}

function linearLogMass(ir: any, read: (node: any) => number): number | null {
  const base: Base = ir.base;
  const arg = (i: number) => read(ir.args[i]);
  if (ir.guard && !arg(ir.guard)) return null;
  const offset = ir.offset ? arg(ir.offset) : 0;
  let sum = 0, magnitude = 0, remote = -Infinity, subtract = -Infinity;
  try {
    for (const { amplitude: j, mean, factors, shift } of ir.terms as Term[]) {
      let v = arg(j);
      if (v === 0) continue;
      if (factors) {
        if (ir.probitBounds && offset < 0) {
          const i = factors[0].index;
          const log = edgeMass(base,ir.probitBounds,arg(i),arg(i+1));
          if (log == null) return null;
          return Math.log(v)+log;
        }
        // A power and an exponential change the Gamma shape and rate.
        if (v > 0 && ir.terms.length === 1 && (base.kernel === 'Exponential' || base.kernel === 'Gamma')
            && factors.every(f => f.op === 'exp' || f.op === 'power'
              && arg(f.index) === 1 && arg(f.index+1) === 0)) {
          const { shape = 1, rate } = base.input;
          let k = shape, r = rate, c = 0;
          for (const {op,index:i} of factors) {
            if (op === 'exp') { r -= arg(i); c += arg(i+1); }
            else k += arg(i+2)*arg(i+3);
          }
          if (k > 0 && r > 0) return Math.log(v)+c+gammaln(k)-gammaln(shape)
            +shape*Math.log(rate)-k*Math.log(r);
        }
        const tilted = tiltedProduct(base,factors,arg,offset);
        if (tilted != null) {
          if (v<0) subtract = logaddexp(subtract,Math.log(-v)+tilted);
          else remote = logaddexp(remote,Math.log(v)+tilted);
          continue;
        }
        if (factors.some(({op,index:i,count}) => count || op === 'probitInterval' || op === 'halfLine'
            || op === 'invprobit' && (base.kernel === 'Normal' || arg(i+1) < -Math.sqrt(-Math.log(Number.EPSILON)))
            || op === 'exp' && (linearTailRate(base) !== undefined
              || base.kernel === 'LogNormal' && -arg(i)*Math.exp(base.input.mu)>-Math.log(Number.EPSILON))
            || ['sigmoid','softplus','hazard'].includes(op) && arg(i+1)<Math.log(Number.EPSILON))) {
          const log = logProfile(base,factors,arg,offset);
          if (log != null) {
            if (v<0) subtract = logaddexp(subtract,Math.log(-v)+log);
            else remote = logaddexp(remote,Math.log(v)+log);
            continue;
          }
        }
        const mass = profileMean(base, factors, arg);
        if (mass > 0 && mass < Number.MIN_VALUE / Number.EPSILON) return null;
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
  // Integrals can come from different numerical coordinates. Combine
  // both signs in log units before testing for loss to cancellation.
  if (!Number.isFinite(sum)) return null;
  if (sum>0) remote = logaddexp(remote,Math.log(sum)-offset);
  if (sum<0) subtract = logaddexp(subtract,Math.log(-sum)-offset);
  if (!(remote > subtract)) return null;
  const value = remote + Math.log(-Math.expm1(subtract-remote));
  const norm = logaddexp(subtract,Math.log(magnitude)-offset);
  return value > norm + Math.log(Number.EPSILON)/2 ? value : null;
}

// A common factor may cancel only in the normalized law. In particular
// log σ(sx + b) and log Z both contain b in the far left tail. Remove
// that term before either addition rounds away the entire log density.
// The unnormalized law and totalmass keep their original scale.
function leafNormalization(node: any, ctx: any, logMass = leafLogMassExpr(node, ctx)) {
  if (!logMass) return null;
  const inner = node.args[0];
  const plain = { logMass, inner };
  if (logMass.guard || logMass.terms?.length !== 1) return plain;
  const { factors, amplitude } = logMass.terms[0] as Term;
  if (!factors?.some(f => f.op === 'sigmoid' || f.op === 'softplus' || f.op === 'invprobit')) return plain;
  const { args, base } = logMass;
  const { evaluateFixedCall } = require('./ir-shared.ts');
  const fixed = new Map();
  const constant = (v: any) => evaluateFixedCall(v, fixed);
  const scale = constant(args[amplitude]);
  if (!(scale > 0 && Number.isFinite(scale))) return plain;
  const fn = inner.args[0];
  const x = {kind:'ref',ns:'%local',name:fn.params[0]};
  let offset: any = _lit(0), w = _lit(Math.log(scale));
  let probitBounds;
  const combine = (a:any,b:any) => a.value === 0 ? b : _call('add',a,b);
  for (const {op,index:i,count=1} of factors) {
    const a=args[i], b=args[i+1], u=_call('mul',a,x);
    const t=_call('add',u,b);
    let log;
    if (op === 'invprobit' && factors.length === 1 && count === 1) {
      const bounds = require('./normalize-mass.ts').scalarInterval(inner.args[1]);
      const s = constant(a);
      if (!bounds || !Number.isFinite(bounds.hi-bounds.lo) || !s || !Number.isFinite(s)) return plain;
      probitBounds = [bounds.lo,bounds.hi];
      const edge = s > 0 ? bounds.hi : bounds.lo;
      const top = _call('add',b,_lit(s*edge)), d = _call('mul',a,_call('sub',x,_lit(edge)));
      const remote = _call('lt',top,_lit(-Math.sqrt(-Math.log(Number.EPSILON))));
      offset = _call('ifelse',remote,_call('mul',_lit(-0.5),_call('mul',top,top)),_lit(0));
      log = _call('ifelse',remote,_call('_logProbitAtEdge',top,d),_call('_logNormalCDF',t));
    } else if (op === 'sigmoid' || op === 'softplus') {
      // Only remove a common exponential when the base admits the
      // tilt or the product contains a decaying Gaussian.
      const s=constant(a);
      if (!Number.isFinite(s)) return plain;
      if (!['Normal','Beta','Uniform'].includes(base.kernel)
          && !(base.kernel === 'Weibull' && base.input.shape>1)
          && !(['Exponential','Gamma'].includes(base.kernel) && s<=base.input.rate)
          && !(base.kernel === 'Laplace' && Math.abs(s)*base.input.scale<=1)
          && !factors.some(f=>f.op==='gaussian')) return plain;
      const remote = _call('lt',b,_lit(Math.log(Number.EPSILON)));
      offset = combine(offset,_call('ifelse',remote,count === 1 ? b : _call('mul',_lit(count),b),_lit(0)));
      const ordinary = op === 'sigmoid' ? _call('neg',_call('softplus',_call('neg',t)))
        : _call('log',_call('softplus',t));
      const scaled = op === 'sigmoid' ? _call('sub',u,_call('softplus',t))
        : _call('ifelse',_call('lt',t,_lit(Math.log(Number.EPSILON))),u,_call('sub',ordinary,b));
      log = _call('ifelse',remote,scaled,ordinary);
    } else if (op === 'gaussian' && constant(a)<0) {
      log = _call('add',args[i+2],_call('mul',a,_call('pow',_call('sub',x,b),_lit(2))));
    } else if (op === 'exp') log=t;
    else if (op === 'power') {
      const k=constant(args[i+2]), d=constant(args[i+3]);
      if (!(k>0 && constant(a)>0 && constant(b)>=0 && (d%2===0 || k%2===0))) return plain;
      const v=_call('add',b,_call('mul',a,_call('pow',x,_lit(d))));
      log=_call('mul',_lit(k),_call('log',_call('abs',v)));
    } else return plain;
    w=combine(w,count === 1 ? log : _call('mul',_lit(count),log));
  }
  return {
    logMass:{...logMass,probitBounds,offset:args.length,args:[...args,offset]},
    inner:{...inner,op:'logweighted',args:[{...fn,body:w},inner.args[1]]},
  };
}

// A scalar interval has the same changing profiles as any probability
// leaf. Keep the volume of the reference outside the expectation.
function intervalProfile(node: any, shape: LeafShape) {
  const {lo,hi} = shape.input;
  const inner = node.args[0];
  const ref = _call('Uniform',_call('interval',_lit(lo),_lit(hi)));
  const normalized = _call('normalize',{...inner,args:[inner.args[0],ref]});
  const expr = linearMass(normalized, shape);
  if (!expr) return null;
  _checkBudget(expr);
  const scaled = leafNormalization(normalized,null,expr)!;
  return scaled.logMass === expr ? { logMass:expr }
    : { logMass:expr, logShift:scaled.logMass, logWeight:scaled.inner.args[0].body };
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

module.exports = { leafNormalization, leafLogMassExpr, leafRecognize, linearLogMass, intervalProfile };
