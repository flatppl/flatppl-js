// packages/engine/forward-cdf.ts
'use strict';
// Forward CDF ladder — companion to inverse-cdf.ts. Needed by the nested prior
// transform for TRUNCATED priors: a truncate(D, [lo,hi]) latent maps a cube
// coord u through F_D^{-1}(F_D(lo) + u·(F_D(hi)-F_D(lo))), which needs F_D.
const stdlibErfc     = require('@stdlib/math-base-special-erfc');
const { regularizedGamma, logRegularizedGamma, inverseRegularizedGamma, log1mexp } = require('./incomplete-gamma.ts');
const { log_ndtr } = require('./special-functions.ts');
const { regularizedBeta } = require('./incomplete-beta.ts');
const stdlibBetaincinv = require('@stdlib/math-base-special-betaincinv');
const { QUANTILE, probit, numericalQuantile } = require('./inverse-cdf.ts');

// Φ(x) = ½ erfc(−x/√2).
function normCdf(x: number): number { return 0.5 * stdlibErfc(-x / Math.SQRT2); }

// Close to the Weibull scale, raising the rounded ratio x/scale to
// the shape can magnify a single ulp into an order-one change. In the
// exact subtraction range, keep the displacement through the logarithm.
function nearLogRatio(x: number, scale: number, dx = 0): number | null {
  return Math.abs(x - scale) < Math.min(x, scale) ? Math.log1p(((x - scale) + dx) / scale) : null;
}

function weibullHazard(x: number, shape: number, scale: number): number {
  const ratio = nearLogRatio(x, scale);
  return ratio == null ? Math.pow(x / scale, shape) : Math.exp(shape * ratio);
}

const CDF: Record<string, (x: number, q: any) => number> = {
  Normal:      (x, q) => normCdf((x - q.mu) / q.sigma),
  LogNormal:   (x, q) => x <= 0 ? 0 : normCdf((Math.log(x) - q.mu) / q.sigma),
  Exponential: (x, q) => x <= 0 ? 0 : -Math.expm1(-q.rate * x),
  Uniform:     (x, q) => x <= q.lo ? 0 : (x >= q.hi ? 1 : (x - q.lo) / (q.hi - q.lo)),
  Beta:        (x, q) => x <= 0 ? 0 : (x >= 1 ? 1 : regularizedBeta(q.alpha, q.beta, x)),
  Gamma:       (x, q) => x <= 0 ? 0 : regularizedGamma(q.shape, q.rate * x),
  Cauchy:      (x, q) => Math.atan2(q.scale, q.location - x) / Math.PI,
  HalfCauchy:  (x, q) => x <= 0 ? 0 : 2 * Math.atan(x / q.scale) / Math.PI,
  HalfNormal:  (x, q) => x <= 0 ? 0 : 2 * normCdf(x / q.sigma) - 1,
  Logistic:    (x, q) => 1 / (1 + Math.exp(-(x - q.mu) / q.s)),
  Weibull:     (x, q) => x <= 0 ? 0 : -Math.expm1(-weibullHazard(x, q.shape, q.scale)),
  Rayleigh:    (x, q) => x <= 0 ? 0 : -Math.expm1(-0.5 * (x / q.scale) ** 2),
  Pareto:      (x, q) => x < q.scale ? 0 : 1 - Math.pow(q.scale / x, q.shape),
  Laplace:     (x, q) => { const z = (x - q.location) / q.scale; return z < 0 ? 0.5 * Math.exp(z) : 1 - 0.5 * Math.exp(-z); },
  // X~IG(shape,scale) ⇔ scale/X ~ Gamma(shape, rate=1) ⇒ F_X(x)=1-P(shape,scale/x).
  InverseGamma: (x, q) => x <= 0 ? 0 : regularizedGamma(q.shape, q.scale / x, true),
  // ChiSquared(k) ≡ Gamma(shape=k/2, rate=1/2): F(x) = P(k/2, x/2). Verified vs
  // scipy.stats.chi2(df=k).cdf.
  ChiSquared: (x, q) => x <= 0 ? 0 : regularizedGamma(q.k / 2, x / 2),
  // Standard StudentT(nu): F(x) = 1 - ½·I_z(nu/2,½) for x>0, ½·I_z(nu/2,½) for
  // x≤0, with z = nu/(nu+x²) (symmetric in x so the same z serves both
  // tails). Verified vs scipy.stats.t(df=nu).cdf across nu∈{3,10} incl. tails.
  StudentT: (x, q) => {
    if (q.nu === Infinity) return normCdf(x);
    const z = q.nu / (q.nu + x * x);
    const half = 0.5 * regularizedBeta(q.nu / 2, 0.5, z);
    return x > 0 ? 1 - half : half;
  },
};

// Complementary CDFs must be evaluated directly: 1-F(x) loses an entire
// representable tail once F(x) rounds to one (spec §06 support restriction).
const SURVIVAL: Record<string, (x: number, q: any) => number> = {
  Normal: (x, q) => normCdf((q.mu - x) / q.sigma),
  LogNormal: (x, q) => x <= 0 ? 1 : normCdf((q.mu - Math.log(x)) / q.sigma),
  Exponential: (x, q) => x <= 0 ? 1 : Math.exp(-q.rate * x),
  Uniform: (x, q) => x <= q.lo ? 1 : x >= q.hi ? 0 : (q.hi - x) / (q.hi - q.lo),
  Beta: (x, q) => x <= 0 ? 1 : x >= 1 ? 0 : regularizedBeta(q.alpha, q.beta, x, true),
  Gamma: (x, q) => x <= 0 ? 1 : regularizedGamma(q.shape, q.rate * x, true),
  Cauchy: (x, q) => Math.atan2(q.scale, x - q.location) / Math.PI,
  HalfCauchy: (x, q) => x <= 0 ? 1 : 2 * Math.atan2(q.scale, x) / Math.PI,
  HalfNormal: (x, q) => x <= 0 ? 1 : stdlibErfc(x / (q.sigma * Math.SQRT2)),
  Logistic: (x, q) => 1 / (1 + Math.exp((x - q.mu) / q.s)),
  Weibull: (x, q) => x <= 0 ? 1 : Math.exp(-weibullHazard(x, q.shape, q.scale)),
  Rayleigh: (x, q) => x <= 0 ? 1 : Math.exp(-0.5 * (x / q.scale) ** 2),
  Pareto: (x, q) => x < q.scale ? 1 : Math.pow(q.scale / x, q.shape),
  Laplace: (x, q) => { const z = (x - q.location) / q.scale; return z > 0 ? 0.5 * Math.exp(-z) : 1 - 0.5 * Math.exp(z); },
  InverseGamma: (x, q) => x <= 0 ? 1 : regularizedGamma(q.shape, q.scale / x),
  ChiSquared: (x, q) => x <= 0 ? 1 : regularizedGamma(q.k / 2, x / 2, true),
  StudentT: (x, q) => CDF.StudentT(-x, q),
};

// Invert the survival probability directly, without rounding 1-p to one.
const UPPER_QUANTILE: Record<string, (p: number, q: any) => number> = {
  Normal: (p, q) => q.mu - q.sigma * probit(p),
  LogNormal: (p, q) => Math.exp(q.mu - q.sigma * probit(p)),
  Exponential: (p, q) => -Math.log(p) / q.rate,
  Uniform: (p, q) => q.hi - p * (q.hi - q.lo),
  Beta: (p, q) => stdlibBetaincinv(p, q.alpha, q.beta, true),
  Gamma: (p, q) => inverseRegularizedGamma(q.shape, p, true) / q.rate,
  Cauchy: (p, q) => q.location + q.scale / Math.tan(Math.PI * p),
  HalfCauchy: (p, q) => q.scale / Math.tan(Math.PI * p / 2),
  HalfNormal: (p, q) => -q.sigma * probit(p / 2),
  Logistic: (p, q) => q.mu + q.s * (Math.log1p(-p) - Math.log(p)),
  Weibull: (p, q) => q.scale * Math.pow(-Math.log(p), 1 / q.shape),
  Rayleigh: (p, q) => q.scale * Math.sqrt(-2 * Math.log(p)),
  Pareto: (p, q) => q.scale / Math.pow(p, 1 / q.shape),
  Laplace: (p, q) => p < 0.5 ? q.location - q.scale * Math.log(2 * p)
    : q.location + q.scale * Math.log(2 * (1 - p)),
  InverseGamma: (p, q) => q.scale / inverseRegularizedGamma(q.shape, p),
  ChiSquared: (p, q) => 2 * inverseRegularizedGamma(q.k / 2, p, true),
  StudentT: (p, q) => -QUANTILE.StudentT(p, q),
};
function hasCdf(distOp: string): boolean { return Object.prototype.hasOwnProperty.call(CDF, distOp); }
function cdf(distOp: string, x: number, params: any): number {
  const f = CDF[distOp];
  if (!f) throw new Error(`forward-cdf: no CDF for '${distOp}'`);
  // The registered scalar laws have CDF limits 0 and 1 at infinity (§08).
  // Special functions such as gammainc may instead return NaN there.
  if (x === -Infinity) return 0;
  if (x === Infinity) return 1;
  return f(x, params);
}

function survival(distOp: string, x: number, params: any): number {
  if (x === -Infinity) return 1;
  if (x === Infinity) return 0;
  return SURVIVAL[distOp](x, params);
}

/** Mass of a scalar interval under a registered probability law (§06 truncate). */
function intervalProbability(distOp: string, params: any, lo: number, hi: number): number {
  if (lo >= hi) return 0;
  const Flo = cdf(distOp, lo, params);
  return Flo >= 0.5
    ? survival(distOp, lo, params) - survival(distOp, hi, params)
    : cdf(distOp, hi, params) - Flo;
}

/** §06 restriction for scalar laws whose CDF is on the sampler constructor.
 * Reflect the right tail of symmetric laws before taking a difference or
 * inverting it, so neither endpoint has to round to a CDF of one. */
function constructorInterval(kernel: string, dist: any, lo: number, hi: number) {
  const right = (kernel === 'GeneralizedNormal' || kernel === 'VonMises') && lo >= dist.mean;
  const reflect = (x: number) => dist.mean + (dist.mean - x);
  const F = (x: number) => x === -Infinity ? 0 : x === Infinity ? 1 : dist.cdf(x);
  const start = F(right ? reflect(hi) : lo);
  const mass = lo >= hi ? 0 : F(right ? reflect(lo) : hi) - start;
  const quantile = (u: number) => right
    ? reflect(dist.quantile(start + (1 - u) * mass))
    : dist.quantile(start + u * mass);
  return { mass, quantile };
}

// In cumulative hazard coordinates a tail starting at lo is a unit
// exponential. Keep its absolute log probability separate from the
// conditional CDF, which only depends on the increment over the cut.
function exponentialCut(distOp: string, params: any, lo: number, hi: number) {
  if (distOp === 'Laplace' && (lo >= params.location || hi <= params.location)) {
    const right = lo >= params.location;
    const edge = right ? lo : hi;
    return {
      logStart: -Math.LN2 - Math.abs(edge - params.location) / params.scale,
      width: (hi - lo) / params.scale,
      reverse: !right,
      inverse: (z: number) => edge + (right ? z : -z) * params.scale,
    };
  }
  lo = Math.max(0, lo);
  if (distOp === 'Exponential' || (distOp === 'Gamma' && params.shape === 1)) {
    const rate = params.rate > 0 && Number.isFinite(params.rate) ? params.rate : NaN;
    return { logStart: -rate * lo, width: rate * (hi - lo),
      inverse: (z: number) => lo + z / rate };
  }
  if (distOp !== 'Weibull' && distOp !== 'Rayleigh') return null;
  const shape = distOp === 'Rayleigh' ? 2 : params.shape;
  const scale = distOp === 'Rayleigh' ? Math.SQRT2 * params.scale : params.scale;
  if (!(shape > 0 && scale > 0)) return null;
  const start = weibullHazard(lo, shape, scale);
  // Avoid subtracting nearly equal powers at neighbouring cuts.
  const width = start > 0 && hi < 2 * lo
    ? start * Math.expm1(shape * Math.log1p((hi - lo) / lo))
    : weibullHazard(Math.max(0, hi), shape, scale) - start;
  return { logStart: -start, width,
    inverse: (z: number) => scale * (start + z) ** (1 / shape) };
}

/** §06/§08 interval log mass. Keep small tails in log space even when the
 * probability itself is below the floating-point range. */
function logIntervalProbability(distOp: string, params: any, lo: number, hi: number): number {
  if (lo >= hi) return -Infinity;
  if (distOp === 'LogNormal') {
    if (hi <= 0) return -Infinity;
    return logIntervalProbability('Normal', params, lo <= 0 ? -Infinity : Math.log(lo), Math.log(hi));
  }
  if (distOp === 'Normal') {
    const { mu, sigma } = params;
    if (!(sigma > 0) || !Number.isFinite(sigma) || !Number.isFinite(mu)) return NaN;
    // As in the Normal density, the residual can overflow even though
    // its standardized value is finite.
    const standardize = (x: number) => Number.isFinite(x) && !Number.isFinite(x - mu)
      ? x / sigma - mu / sigma : (x - mu) / sigma;
    const a = standardize(lo), b = standardize(hi);
    if (hi === Infinity) return log_ndtr(-a);
    if (lo === -Infinity) return log_ndtr(b);
    // Narrow intervals can lose even the difference of the two logs.
    // Integrate the midpoint expansion through φ'' when the omitted
    // fourth-order relative term is below machine precision.
    const width = (hi - lo) / sigma, mid = a / 2 + b / 2;
    if (width * Math.max(1, Math.abs(mid)) < Number.EPSILON ** 0.25) {
      return Math.log(hi - lo) - Math.log(sigma) - Math.log(2 * Math.PI) / 2
        - (mid / 2) * mid + Math.log1p(((mid * width) ** 2 - width ** 2) / 24);
    }
    // Reflect right tails so neither endpoint rounds to a CDF of one.
    const upper = log_ndtr(a >= 0 ? -a : b);
    const lower = log_ndtr(a >= 0 ? -b : a);
    return upper + log1mexp(lower - upper);
  }
  const cut = exponentialCut(distOp, params, lo, hi);
  if (cut) return cut.width <= 0 ? -Infinity : cut.logStart + log1mexp(-cut.width);
  const mass = intervalProbability(distOp, params, lo, hi);
  if (distOp === 'Gamma' && mass < 2 ** -1022 && hi > Math.max(0, lo)) {
    const { shape, rate } = params;
    const a = rate * Math.max(lo, 0), b = rate * hi;
    const upper = a >= shape;
    const large = logRegularizedGamma(shape, upper ? a : b, upper);
    const small = logRegularizedGamma(shape, upper ? b : a, upper);
    return large + log1mexp(small - large);
  }
  return Math.log(mass);
}

// The distance to the right endpoint can be much smaller than one
// ulp of the endpoint. Reflect before taking the CDF in that case.
function logEdgeProbability(kernel:string, input:any, lo:number, hi:number, right:boolean, width:number) {
  if (width >= hi-lo) return 0;
  if (kernel === 'Beta') {
    const {alpha:a,beta:b} = input;
    return require('./incomplete-beta.ts').logRegularizedBeta(right ? b : a, right ? a : b, width);
  }
  if (kernel === 'Uniform') return Math.log(width)-Math.log(hi-lo);
  return right ? logIntervalProbability(kernel,input,hi-width,hi)
    : logIntervalProbability(kernel,input,lo,lo+width);
}

// F⁻¹(F(lo) + u·(F(hi)-F(lo))) — the quantile of D restricted to [lo,hi].
// Prefers inverse-cdf.ts's closed-form/library quantile (rungs 1-2); falls back
// to its numericalQuantile (rung 3, bracketed on [lo,hi]) for a distOp — e.g.
// plain Cauchy — that has a forward CDF here but no registered inverse there.
function truncatedQuantile(distOp: string, u: number, params: any, lo: number, hi: number): number {
  // Clip the conditional cube coordinate, never its tiny absolute tail mass.
  u = Math.max(1e-15, Math.min(1 - 1e-15, u));
  const Flo = cdf(distOp, lo, params);
  const mass = intervalProbability(distOp, params, lo, hi);
  if (mass < 2 ** -1022) {
    const cut = exponentialCut(distOp, params, lo, hi);
    if (cut && cut.width > 0) {
      const z = -Math.log1p((cut.reverse ? 1 - u : u) * Math.expm1(-cut.width));
      return Math.max(lo, Math.min(hi, cut.inverse(z)));
    }
  }
  if (distOp === 'Gamma' && mass < 2 ** -1022) {
    lo = Math.max(0, lo);
    const logMass = logIntervalProbability(distOp, params, lo, hi);
    if (Number.isFinite(logMass)) {
      return numericalQuantile((x: number) =>
        Math.exp(logIntervalProbability(distOp, params, lo, x) - logMass), u, lo, hi, 0);
    }
  }
  if (distOp === 'LogNormal' && mass < 2 ** -1022) {
    const z = truncatedQuantile('Normal', u, params, lo <= 0 ? -Infinity : Math.log(lo), Math.log(hi));
    return Math.max(lo, Math.min(hi, Math.exp(z)));
  }
  if (distOp === 'Normal' && mass < 2 ** -1022) {
    // Subnormal (or zero) absolute probabilities cannot resolve the
    // conditional quantile. Invert P([lo,x])/P([lo,hi]) instead (§06).
    const logMass = logIntervalProbability(distOp, params, lo, hi);
    if (Number.isFinite(logMass)) {
      // Measure from the constrained mode, even for an infinite endpoint.
      // Shifting a Normal tail out by dσ reduces its mass by at least the
      // factor exp(-d²/2), so these bounds bracket the requested quantile.
      const mode = Math.min(hi, Math.max(lo, params.mu));
      const radius = params.sigma * Math.sqrt(-2 * Math.log(Math.min(u, 1 - u)));
      return numericalQuantile((x: number) =>
        Math.exp(logIntervalProbability(distOp, params, lo, x) - logMass),
        u, Math.max(lo, mode - radius), Math.min(hi, mode + radius), 0);
    }
  }
  if (!(mass > 0)) throw new Error('Cannot compute a conditional quantile because the interval probability is zero or outside the numeric range');
  let result: number;
  if (Flo >= 0.5) {
    const Slo = survival(distOp, lo, params), Shi = survival(distOp, hi, params);
    result = UPPER_QUANTILE[distOp]((1 - u) * Slo + u * Shi, params);
  } else if (QUANTILE[distOp]) {
    result = QUANTILE[distOp](Flo + u * mass, params);
  } else {
    result = numericalQuantile((x: number) => (cdf(distOp, x, params) - Flo) / mass, u, lo, hi);
  }
  // An inverse can land a few ulps across an endpoint at extreme cube values.
  return Math.max(lo, Math.min(hi, result));
}
// A discrete law's mass on a scalar set counts the integer atoms the set
// contains (§06 truncate: ν(A) = M(A ∩ S)), so a closed end keeps its atom.
// `below` is the largest atom left out under the set, `upTo` the largest kept.
function discreteSetEnds(b: { lo: number; hi: number; loOpen: boolean }) {
  return { below: b.loOpen ? Math.floor(b.lo) : Math.ceil(b.lo) - 1,
    upTo: Math.floor(b.hi) };
}

function discreteSetProbability(cdfAt: (k: number) => number,
    b: { lo: number; hi: number; loOpen: boolean }): number {
  const { below, upTo } = discreteSetEnds(b);
  if (upTo <= below) return 0;
  return (Number.isFinite(b.hi) ? cdfAt(upTo) : 1) - (Number.isFinite(b.lo) ? cdfAt(below) : 0);
}

module.exports = { cdf, hasCdf, nearLogRatio, intervalProbability, constructorInterval, logIntervalProbability, logEdgeProbability, truncatedQuantile, CDF, survival, UPPER_QUANTILE,
  discreteSetEnds, discreteSetProbability };
