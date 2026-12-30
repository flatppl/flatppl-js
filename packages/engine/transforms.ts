'use strict';
const values = require('./value.ts');

// Constrained <-> unconstrained bijections and their log-Jacobians, for the
// gradient-free (MH) and gradient (NUTS) samplers. Standard Stan transforms.
// Scalar transforms here; the vector sets have `simplexTransform`,
// `orderedTransform` and `zerosumTransform`.

/** §03 charts take finite proposals into the relative interior. If rounding
 * hits a bound, the nearest interior double is one step away. For negative
 * doubles the bit patterns run in reverse order. */
function nextUp(x: number): number {
  if (x === 0) return Number.MIN_VALUE;
  const f = new Float64Array([x]);
  const bits = new BigUint64Array(f.buffer);
  bits[0] += x > 0 ? 1n : -1n;
  return f[0];
}

/** The distance between two finite endpoints may overflow before the log. */
function logDistance(a: number, b: number): number {
  return b - a === Infinity ? Math.LN2 + Math.log(b / 2 - a / 2) : Math.log(b - a);
}

function transformFor(support: any) {
  switch (support.kind) {
    case 'real':
      return {
        unconstrain: (theta: number) => theta,
        constrain:   (y: number) => y,
        logDetJ:     (_y: number) => 0,
      };
    case 'positive':
      // y = log theta ; theta = exp y ; d theta/dy = exp y.
      // A prior draw of zero still needs a finite starting coordinate.
      return {
        unconstrain: (theta: number) => Math.log(theta > 0 ? theta : 1e-300),
        constrain:   (y: number) => Math.max(Number.MIN_VALUE, Math.exp(y)),
        logDetJ:     (y: number) => y,
      };
    case 'greaterThan': {
      // lower-bounded half-line [lo, ∞): theta = lo + exp(y); y = log(theta − lo).
      // (The shifted `positive` transform — the image of a positive/real base
      // under a monotone-increasing pushforward with a finite low end, e.g. the
      // Pareto `pushfwd(0.1·exp, Exponential)` ⇒ [0.1, ∞).)
      const lo = support.lo, first = nextUp(lo);
      return {
        unconstrain: (theta: number) => theta > lo ? logDistance(lo, theta) : Math.log(1e-300),
        constrain:   (y: number) => Math.max(first, lo + Math.exp(y)),
        logDetJ:     (y: number) => y,
      };
    }
    case 'lessThan': {
      // upper-bounded half-line (−∞, hi]: theta = hi − exp(y); y = log(hi − theta).
      const hi = support.hi, last = -nextUp(-hi);
      return {
        unconstrain: (theta: number) => theta < hi ? logDistance(theta, hi) : Math.log(1e-300),
        constrain:   (y: number) => Math.min(last, hi - Math.exp(y)),
        logDetJ:     (y: number) => y,
      };
    }
    case 'interval': {
      const a = support.a, b = support.b, w = b - a;
      const first = nextUp(a), last = -nextUp(-b);
      if (first > last) throw new Error('interval chart: no representable interior value');
      // theta = a + w*sigmoid(y) ; y = logit((theta-a)/w)
      // log|d theta/dy| = log w + log sigmoid(y) + log sigmoid(-y)
      const logWidth = logDistance(a, b);
      return {
        unconstrain: (theta: number) => {
          // Keep the finite starts for boundary draws. For interior values,
          // taking logs separately avoids rounding the proportion to 0 or 1.
          if (theta <= a) return Math.log(1e-12 / (1 - 1e-12));
          if (theta >= b) return Math.log((1 - 1e-12) / 1e-12);
          return logDistance(a, theta) - logDistance(theta, b);
        },
        constrain: (y: number) => {
          // Measure from the nearer endpoint to retain small tail distances
          // even when the sigmoid itself would round to one.
          // Width and denominator can overflow independently.
          const den = 1 + Math.exp(Math.abs(y));
          const d = !Number.isFinite(den) ? Math.exp(logWidth - Math.abs(y))
            : Number.isFinite(w) ? w / den : b / den - a / den;
          return Math.max(first, Math.min(last, y > 0 ? b - d : a + d));
        },
        logDetJ:   (y: number) => logWidth - Math.abs(y) - 2 * Math.log1p(Math.exp(-Math.abs(y))),
      };
    }
    default:
      throw new Error(`transforms: no scalar transform for support kind '${support.kind}'`);
  }
}

// Parse a FlatPPL set/region IR to its scalar [lo, hi] endpoints. The single
// source of truth for "what interval does this region IR denote" — both the
// sampler's Uniform support (sampler-registry.regionBoundsFromIR) and the
// MCMC constraining transform's Uniform support (model-spec.uniformSupportFromDistIR)
// route through here so the recognised region shapes can't drift apart.
// `resolveArg(argIR) -> number` evaluates an interval endpoint expr in the
// caller's own context (the sampler uses sampler.evaluateExpr; model-spec uses
// orchestrator.resolveIRToValue). Returns [lo, hi] (possibly infinite for the
// half-line/real consts) or null when the IR is not a recognised region — the
// caller decides whether infinite/missing bounds are acceptable.
function regionBounds(ir: any, resolveArg: (a: any) => number): [number, number] | null {
  if (!ir) return null;
  // A region with shared bounds is a `let` (let-view.ts).
  if (ir.kind === 'call' && ir.op === 'let') ir = require('./let-view.ts').letView(ir).top();
  if (ir.kind === 'call' && ir.op === 'interval'
      && Array.isArray(ir.args) && ir.args.length === 2) {
    return [resolveArg(ir.args[0]), resolveArg(ir.args[1])];
  }
  if (ir.kind === 'const') {
    switch (ir.name) {
      case 'reals':        return [-Infinity, Infinity];
      case 'posreals':     return [0, Infinity];
      case 'nonnegreals':  return [0, Infinity];
      case 'unitinterval': return [0, 1];
    }
  }
  return null;
}

function simplexTransform(K: number) {
  // Stan stick-breaking: K-simplex <-> R^{K-1}.
  const sig = (x: number) => 1 / (1 + Math.exp(-x));
  const logSig = (x: number) => -Math.log1p(Math.exp(-x));
  return {
    unconstrain(p: Float64Array): Float64Array {
      const y = new Float64Array(K - 1);
      let remaining = 1;
      for (let k = 0; k < K - 1; k++) {
        // A prior draw can put an exact 0 (or an exact 1) in a coordinate, and
        // logit(0) = −∞ makes every downstream logπ NaN. Clamp the breaking
        // proportion away from the endpoints.
        let zk = remaining > 1e-300 ? p[k] / remaining : 0.5;
        if (!(zk > 1e-12)) zk = 1e-12;
        if (zk > 1 - 1e-12) zk = 1 - 1e-12;
        y[k] = Math.log(zk / (1 - zk)) + Math.log(K - 1 - k); // offset so y=0 is uniform
        remaining -= remaining * zk;
      }
      return y;
    },
    constrain(y: Float64Array): Float64Array {
      const p = new Float64Array(K);
      let remaining = 1;
      for (let k = 0; k < K - 1; k++) {
        const zk = sig(y[k] - Math.log(K - 1 - k));
        p[k] = remaining * zk;
        remaining -= p[k];
      }
      // Roundoff in the running subtraction can leave a tiny negative residue;
      // a negative coordinate is off the simplex and would score NaN, so floor
      // it at 0 (which scores −∞ and is rejected).
      p[K - 1] = remaining > 0 ? remaining : 0;
      return p;
    },
    logDetJ(y: Float64Array): number {
      // sum over breaks: log zk + log(1-zk) + log(remaining before break k)
      let remaining = 1, acc = 0;
      for (let k = 0; k < K - 1; k++) {
        const x = y[k] - Math.log(K - 1 - k);
        const zk = sig(x);
        acc += logSig(x) + logSig(-x) + Math.log(remaining);
        remaining -= remaining * zk;
      }
      return acc;
    },
  };
}

// §03 "Ordered vectors" <-> R^K, Stan's ordered transform: x1 = y1, xk =
// x(k-1) + exp(yk). ordered(K) is open in R^K, so its reference measure is plain
// Lebesgue on R^K. The Jacobian is lower triangular with diagonal
// (1, exp(y2), ..., exp(yK)), so log|det J| = y2 + ... + yK.
function orderedTransform(K: number) {
  return {
    unconstrain(x: Float64Array): Float64Array {
      const y = new Float64Array(K);
      y[0] = x[0];
      for (let k = 1; k < K; k++) {
        // A tie unconstrains to a large-but-finite gap, as in `positive`.
        const gap = x[k] - x[k - 1];
        y[k] = Math.log(gap > 1e-300 ? gap : 1e-300);
      }
      return y;
    },
    constrain(y: Float64Array): Float64Array {
      const x = new Float64Array(K);
      x[0] = y[0];
      for (let k = 1; k < K; k++) x[k] = x[k - 1] + Math.exp(y[k]);
      return x;
    },
    logDetJ(y: Float64Array): number {
      let acc = 0;
      for (let k = 1; k < K; k++) acc += y[k];
      return acc;
    },
  };
}

// §03 "Zero-sum vectors" <-> R^(K-1). The reference measure of zerosum(K) is the
// coordinate Lebesgue measure of x1..x(K-1), with xK = -(x1 + ... + x(K-1)).
// This chart is that coordinate map itself, so log|det J| = 0. Stan's isometric
// sum-to-zero transform instead targets the surface measure, a different constant.
function zerosumTransform(K: number) {
  return {
    unconstrain(x: Float64Array): Float64Array {
      return Float64Array.from(x.subarray(0, K - 1));
    },
    constrain(y: Float64Array): Float64Array {
      const x = new Float64Array(K);
      let sum = 0;
      for (let k = 0; k < K - 1; k++) { x[k] = y[k]; sum += y[k]; }
      x[K - 1] = -sum;
      return x;
    },
    logDetJ(_y: Float64Array): number { return 0; },
  };
}

/** Cartesian chart: a trailing (real, imag) axis, with unit Jacobian. */
function complexTransform(shape: number[]) {
  const width = values.numel(shape);
  return {
    unconstrain(value: any): Float64Array {
      const v = values._logicalDense(values.asValue(value));
      if (v.shape.length !== shape.length || shape.some((n, i) => n !== v.shape[i])) {
        throw new Error('model-view: complex latent shape differs from its support');
      }
      const y = new Float64Array(2 * width);
      for (let i = 0; i < width; i++) {
        y[2 * i] = v.data[i];
        y[2 * i + 1] = v.im?.[i] ?? 0;
      }
      return y;
    },
    constrain(at: (index: number) => number): any {
      if (shape.length === 0) return { re: at(0), im: at(1) };
      const re = new Float64Array(width), im = new Float64Array(width);
      for (let i = 0; i < width; i++) { re[i] = at(2 * i); im[i] = at(2 * i + 1); }
      return values.complexValue(re, im, shape);
    },
  };
}

const SUPPORT_BY_DIST: Record<string, (params?: any) => any> = {
  Normal:       () => ({ kind: 'real' }),
  Cauchy:       () => ({ kind: 'real' }),
  Logistic:     () => ({ kind: 'real' }),
  Laplace:      () => ({ kind: 'real' }),
  StudentT:     () => ({ kind: 'real' }),
  Exponential:  () => ({ kind: 'positive' }),
  Gamma:        () => ({ kind: 'positive' }),
  InverseGamma: () => ({ kind: 'positive' }),
  LogNormal:    () => ({ kind: 'positive' }),
  HalfCauchy:   () => ({ kind: 'positive' }),
  HalfNormal:   () => ({ kind: 'positive' }),
  Weibull:      () => ({ kind: 'positive' }),
  Rayleigh:     () => ({ kind: 'positive' }),
  ChiSquared:   () => ({ kind: 'positive' }),
  Beta:         () => ({ kind: 'interval', a: 0, b: 1 }),
  // Uniform handled below (needs bounds from params).
};

function supportOf(distOp: string, params?: any) {
  if (distOp === 'Uniform') {
    // Uniform's support is the SET passed as `support` (spec 08-distributions
    // "Uniform"): `Uniform(interval(0.1, 20))` is supported on [0.1, 20], not
    // [0, 1]. supportOf only sees resolved scalar params, and an `interval`
    // set does not resolve to {a, b} here — so a caller that has the
    // distribution IR must extract the bounds itself (model-spec's
    // uniformSupportFromDistIR) and pass them in. Refuse rather than silently
    // default to [0, 1]: that default constrained the MCMC of every
    // bounded-Uniform latent into (0, 1), capping scale parameters at 1.
    const a = params && typeof params.a === 'number' ? params.a : NaN;
    const b = params && typeof params.b === 'number' ? params.b : NaN;
    if (!Number.isFinite(a) || !Number.isFinite(b)) {
      throw new Error(
        "transforms.supportOf: Uniform support bounds unavailable — the caller "
        + "must extract the interval from the distribution's support set "
        + '(model-spec.uniformSupportFromDistIR) and pass {a, b}');
    }
    return { kind: 'interval', a, b };
  }
  if (distOp === 'Dirichlet') return { kind: 'simplex' };
  const f = SUPPORT_BY_DIST[distOp];
  if (!f) throw new Error(`transforms: no continuous support known for distribution '${distOp}' (NUTS/MH-continuous cannot transform it)`);
  return f(params);
}

module.exports = {
  transformFor, simplexTransform, orderedTransform, zerosumTransform, complexTransform,
  supportOf, SUPPORT_BY_DIST, regionBounds,
};
