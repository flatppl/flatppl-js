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
  if (kernel === 'Exponential' && !a) {
    const ratio = _call('divide', b, _lit(input.rate));
    return _call('ifelse', _call('ge', ratio, _lit(1)), _lit(Infinity),
      _call('sub', c, _call('log1p', _call('neg', ratio))));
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

// §06. Linearity lets us integrate a fixed shape once, even when its
// amplitude changes with each draw. Keep the coefficients and the scales
// of moving terms in ordinary IR so each evaluator sees the same inputs.
type Profile = 'sigmoid' | 'gaussian' | 'reciprocal';
type Term = { amplitude: number; mean?: number; profile?: Profile };
type Base = { loc: number; scale: number; mode: number;
  a?: number; b?: number; logFactor?: number };

/** A fixed density in standard coordinates. */
function standardBase({ kernel, input }: LeafShape): Base | null {
  if (kernel === 'Normal' && input.sigma > 0) {
    return { loc: input.mu, scale: input.sigma, mode: 0 };
  }
  const gamma = require('@stdlib/math-base-special-gammaln');
  if (kernel === 'Exponential' || kernel === 'Gamma') {
    const k = input.shape ?? 1;
    if (!(k >= 1 && input.rate > 0)) return null;
    return { mode: k-1,
      loc: 0, scale: 1/input.rate, a: k-1, logFactor: -gamma(k) };
  }
  if (kernel === 'Beta') {
    const { alpha: a, beta: b } = input;
    if (!(a >= 1 && b >= 1)) return null;
    return { mode: a+b === 2 ? 0.5 : (a-1)/(a+b-2),
      loc: 0, scale: 1, a: a-1, b: b-1, logFactor: gamma(a+b)-gamma(a)-gamma(b) };
  }
  return null;
}

/** Resolve a transition or peak in units of its own width. Each profile
 * is bounded by one. If the omitted base mass is large relative to
 * the result, extend the interval before using the log-space solver. */
function profileMean(base: Base, kind: Profile, a: number, b: number, tail = Number.EPSILON**2): number {
  const { mode, logFactor, a: u, b: v } = base;
  // Normal: P(|X| > h) ≤ 2 exp(-h²/2). For Gamma(k,1), the MGF gives
  // P(X > k + sqrt(2 k t) + t) ≤ exp(-t).
  const t = -Math.log(tail);
  const hi = u == null ? Math.sqrt(2*(t+Math.LN2))
    : v == null ? u+1 + Math.sqrt(2*(u+1)*t) + t : 1;
  const lo = u == null ? -hi : 0;
  const density = u == null ? (x: number) => Math.exp(-0.5*x*x) / Math.sqrt(2*Math.PI)
    : v != null ? (x: number) => Math.exp(logFactor! + u*Math.log(x) + v*Math.log1p(-x))
    : u === 0 ? (x: number) => Math.exp(-x)
    : (x: number) => Math.exp(logFactor! + u*Math.log(x) - x);
  const f = kind === 'sigmoid' ? (x: number) => 1/(1+Math.exp(-(a*x+b)))
    : kind === 'gaussian' ? (x: number) => Math.exp(-((a*x+b)**2))
    : (x: number) => 1/(1+(a*x+b)**2);
  if (!a) return f(0);
  const cuts = [lo, hi];
  if (mode > lo && mode < hi) cuts.push(mode);
  const edge = kind === 'sigmoid' ? t : kind === 'gaussian' ? Math.sqrt(t) : 1;
  for (const z of [-edge, 0, edge]) {
    const x = (z-b)/a;
    if (x > lo && x < hi) cuts.push(x);
  }
  cuts.sort((x, y) => x-y);
  const { integral } = require('./scalar-quadrature.ts');
  const g = (x: number) => f(x) * density(x);
  let mass = 0;
  for (let i = 1; i < cuts.length; i++) {
    if (cuts[i] === cuts[i-1]) continue;
    mass += integral(g, cuts[i-1], cuts[i], 1, 2e-13, tail);
  }
  if (mass > tail / Number.EPSILON) return mass;
  if (tail !== Number.EPSILON**2 || !Number.isFinite(mass)) return NaN;
  return profileMean(base, kind, a, b, mass * Number.EPSILON / 2 || Number.MIN_VALUE);
}

/** Express a sum as scalar multiples of fixed or moving functions of x.
 * Unsupported terms leave the entire integral to the general resolver. */
function linearMass(node: any, shape: LeafShape): any | null {
  const { weightParams: [param] } = shape;
  const base = standardBase(shape);
  const { logisticArgument, polynomialCoefficients, weightRange } = require('./weight-breakpoints.ts');
  const { forEachIRChild, mapIR } = require('./ir-walk.ts');
  const body = require('./let-view.ts').letView(shape.weightBody).expand();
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
  function collect(n: any, coeff: any): boolean {
    if (!varying.has(n)) {
      terms.push({ amplitude: args.push(_call('mul', coeff, n))-1, mean: 1 });
      return true;
    }
    const [x,y] = n.args ?? [];
    if (n.op === 'add' || n.op === 'sub') {
      return collect(x, coeff) && collect(y, n.op === 'add' ? coeff : _call('neg', coeff));
    }
    if (n.op === 'mul' && (!varying.has(x) || !varying.has(y))) {
      const [factor, term] = varying.has(x) ? [y,x] : [x,y];
      return collect(term, _call('mul', coeff, factor));
    }
    if (n.op === 'divide' && !varying.has(y)) return collect(x, _call('divide', coeff, y));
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
      // Separate terms need not be integrable even when the sum is.
      let log: number | null;
      try { log = require('./mat-density.ts').weightedLeafQuadLogZ({ args: [measure] }, {}, true); }
      catch { return false; }
      if (log == null) return false;
      const mean = Math.exp(log) + shift;
      if (!Number.isFinite(mean) || Math.abs(mean) <= -shift*Math.sqrt(Number.EPSILON)) return false;
      terms.push({ amplitude, mean });
      return true;
    }
    // Only a moving profile needs a change to standard coordinates.
    if (!base) return false;
    const sigmoid = logisticArgument(n);
    if (sigmoid) {
      const p = polynomialCoefficients(sigmoid, param, 1, true);
      if (!p) return false;
      terms.push({ amplitude, profile:'sigmoid' });
      args.push(p[1] ?? _lit(0), p[0]);
      return true;
    }
    // Complete the square once. Read the original function at the
    // vertex instead of subtracting nearly equal expanded coefficients.
    const gaussian = n.op === 'exp';
    if (!gaussian && !(n.op === 'divide' && !varying.has(x))) return false;
    const g = gaussian ? x : y;
    const p = polynomialCoefficients(g, param, 2, true);
    if (p?.length !== 3) return false;
    const c = _call('divide', p[1], _call('mul', _lit(-2), p[2]));
    const at = mapIR(g, (v: any) => v?.kind === 'ref' && v.name === param ? c : v);
    terms.push({ amplitude, profile: gaussian ? 'gaussian' : 'reciprocal' });
    if (!gaussian) args[amplitude] = _call('mul', coeff, x);
    args.push(p[2], c, at);
    return true;
  }
  if (!collect(body, _lit(1))) return null;
  return { ..._call('_leafLogMass', ...args), base, terms };
}

/** §06. Sample and score with the same coefficients at the current point.
 * An ill-conditioned sum or unresolved panel needs the full solver. */
function linearLogMass(ir: any, read: (node: any) => number): number | null {
  const base: Base = ir.base;
  let sum = 0, magnitude = 0;
  for (const { amplitude: j, mean, profile } of ir.terms as Term[]) {
    let v = read(ir.args[j]);
    if (profile) {
      let a = read(ir.args[j+1]), b = read(ir.args[j+2]);
      if (profile === 'sigmoid') b += a * base.loc;
      else {
        const height = read(ir.args[j+3]);
        if (profile === 'gaussian') {
          if (!(a < 0)) return null;
          a = Math.sqrt(-a);
          const factor = Math.exp(height);
          if (!factor) return null;
          v *= factor;
        } else {
          if (!(a > 0 && height > 0)) return null;
          a = Math.sqrt(a / height);
          v /= height;
        }
        b = a * (base.loc - b);
      }
      a *= base.scale;
      if (!Number.isFinite(a) || !Number.isFinite(b)) return null;
      try { v *= profileMean(base, profile, a, b); }
      catch { return null; }
    } else v *= mean!;
    sum += v;
    magnitude += Math.abs(v);
  }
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
