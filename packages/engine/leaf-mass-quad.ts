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

// A logistic weight is bounded by one. Integrate in standard coordinates,
// splitting at its inflection and both edges of the transition. Bound the
// omitted tails relative to a lower bound on Z from one side of zero.
function logisticLogMass(normal: boolean, a: number, b: number): number | null {
  const sigmoid = (x: number) => 1 / (1 + Math.exp(-x));
  const lower = normal ? 0.5 * sigmoid(b) : (1 - Math.exp(-1)) * sigmoid(b + Math.min(a, 0));
  const tail = lower * Number.EPSILON;
  if (!(tail / 2 > 0) || !Number.isFinite(a) || !Number.isFinite(b)) return null;
  const end = normal ? Math.sqrt(-2 * Math.log(tail / 2)) : -Math.log(tail);
  const start = normal ? -end : 0;
  const cuts = [start, end];
  if (normal) cuts.push(0);
  if (a) {
    const edge = -Math.log(tail);
    for (const t of [-edge, 0, edge]) {
      const x = (t - b) / a;
      if (x > start && x < end) cuts.push(x);
    }
  }
  cuts.sort((x, y) => x - y);
  const f = (x: number) => sigmoid(a*x + b) * (normal
    ? Math.exp(-0.5*x*x) / Math.sqrt(2*Math.PI) : Math.exp(-x));
  const { integral } = require('./scalar-quadrature.ts');
  let mass = 0;
  for (let i = 1; i < cuts.length; i++) {
    mass += integral(f, cuts[i-1], cuts[i], 1, 2e-13, tail);
  }
  return mass > 0 && Number.isFinite(mass) ? Math.log(mass) : null;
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
  if (!shape.logSpace && (shape.kernel === 'Exponential' || shape.kernel === 'Normal')) {
    const { logisticArgument, polynomialCoefficients } = require('./weight-breakpoints.ts');
    const arg = logisticArgument(shape.weightBody);
    const p = arg && polynomialCoefficients(arg, shape.weightParams[0], 1, true);
    if (p) {
      const [b, a = _lit(0)] = p;
      const normal = shape.kernel === 'Normal';
      const slope = _call('mul', a, _lit(normal ? shape.input.sigma : 1 / shape.input.rate));
      const offset = normal ? _call('add', b, _call('mul', a, _lit(shape.input.mu))) : b;
      return { ..._call('_leafLogMass', node.args[0], slope, offset), logisticBase: shape.kernel };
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

module.exports = { leafLogMassExpr, leafRecognize, logisticLogMass };
