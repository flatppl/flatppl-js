'use strict';

// Sampler distribution registry — all built-in measure kernels plus
// the per-call dispatch helpers (lookupDistribution / resolveParams),
// the Philox PRNG bridge, and the structural-set → numeric-bounds
// helper used by `Uniform`'s `customResolveParams`.
//
// Each REGISTRY entry holds:
//   - `params`:   ordered FlatPPL parameter names (spec)
//   - `aliases`:  spec-name → alternate-name map (empty for v1)
//   - `discrete`: true for counting-reference measures (Bernoulli /
//                 Binomial / Poisson / Geometric / NegativeBinomial /
//                 NegativeBinomial2 / Categorical / Categorical0)
//   - `Ctor`:     analytical constructor (.pdf / .cdf / .quantile / …)
//   - `randFn`:   `.factory(...params, opts)` returning a sampler closure
//   - `logpdfFn`: positional `(x, ...params) → log p(x)` density
//   - `customResolveParams`: optional hook for non-numeric surface params
//                            (e.g. `Uniform(support = interval(lo, hi))`)
//
// Standard modules add distributions by pushing into this REGISTRY
// (see TODO §09). The split here keeps that growth-prone surface
// isolated from the evaluator core in sampler.ts.

const rng      = require('./rng.ts');
const valueLib = require('./value.ts');
const transforms = require('./transforms.ts');
const paramDomains = require('./param-domains.ts');
const { PARTICLE_PHYSICS_PARAMS } = require('./builtins.ts');
const { logBesselI0 } = require('./bessel.ts');
const { nearLogRatio } = require('./forward-cdf.ts');

// Same primitive @stdlib's own random-base-beta/lib/validate.js uses to
// reject a non-positive-number alpha/beta, so the Beta two-gamma
// workaround (below) can reproduce @stdlib's own validation on the one
// region that never reaches @stdlib's factory to get it for free.
const isPositiveNumber = require('@stdlib/assert-is-positive-number').isPrimitive;

// Math special functions for gamma / loggamma / erf-based math.
const stdlibGammaln     = require('@stdlib/math-base-special-gammaln');
const stdlibBetaln      = require('@stdlib/math-base-special-betaln');
const stdlibLog1pmx     = require('@stdlib/math-base-special-log1pmx');
// @stdlib's own `ln` (not native Math.log). The scalar Exponential path
// goes through @stdlib/random-base-exponential, whose transform is
// `-ln(1 - u) / lambda` using THIS ln; the batched randNExponential must
// use the same primitive to stay bit-exact (the two ln impls differ in
// the last ULP on ~1.6% of inputs).
const stdlibLn          = require('@stdlib/math-base-special-ln');
const stdlibErfcinv     = require('@stdlib/math-base-special-erfcinv');
// Regularized lower incomplete gamma P(s, x): `gammainc(x, s)` (x = upper
// limit of integration, s = shape). Used for the Argus normalization.
const stdlibGammainc    = require('@stdlib/math-base-special-gammainc');
const stdlibGammaincinv = require('@stdlib/math-base-special-gammaincinv');
// Regularized incomplete beta I_x(a, b): the negative binomial CDF.
const stdlibBetainc     = require('@stdlib/math-base-special-betainc');

// Distribution constructors (analytical PDF/CDF/quantile/mean/etc.)
const Normal      = require('@stdlib/stats-base-dists-normal-ctor');
const Exponential = require('@stdlib/stats-base-dists-exponential-ctor');
const Uniform     = require('@stdlib/stats-base-dists-uniform-ctor');
const LogNormal   = require('@stdlib/stats-base-dists-lognormal-ctor');
const Beta        = require('@stdlib/stats-base-dists-beta-ctor');
const Gamma       = require('@stdlib/stats-base-dists-gamma-ctor');
const Cauchy      = require('@stdlib/stats-base-dists-cauchy-ctor');
const StudentT    = require('@stdlib/stats-base-dists-t-ctor');
const Bernoulli   = require('@stdlib/stats-base-dists-bernoulli-ctor');
const Binomial    = require('@stdlib/stats-base-dists-binomial-ctor');
const Poisson     = require('@stdlib/stats-base-dists-poisson-ctor');

// Random-sample factories.
// Normal / LogNormal sample via the spec-canonical inverse-CDF transport
// (`probit`, Φ⁻¹) defined below — NOT stdlib's ziggurat normal — so the
// scalar randFn loop and the batched randNFn kernel consume the same
// Philox uniform stream and agree byte-for-byte (see randNormal /
// randNNormal below). The other dists keep their stdlib samplers.
const randExponential = require('@stdlib/random-base-exponential');
const randUniform     = require('@stdlib/random-base-uniform');
const randBeta        = require('@stdlib/random-base-beta');
const randGamma       = require('@stdlib/random-base-gamma');
const randCauchy      = require('@stdlib/random-base-cauchy');
const randT           = require('@stdlib/random-base-t');
const randBernoulli   = require('@stdlib/random-base-bernoulli');
const randBinomial    = require('@stdlib/random-base-binomial');
const stdlibRandPoisson = require('@stdlib/random-base-poisson');

// Log-density / log-mass functions (Lebesgue or counting reference).
const LN_TWO_PI = 1.8378770664093453; // ln(2 pi), stdlib's constant
function normalLogConstant(sigma: number): number {
  return (-0.5) * ((2.0 * stdlibLn(sigma)) + LN_TWO_PI);
}
// Normal scores its standardized residual, not stdlib's -(x - mu)^2 / (2 sigma^2):
// at sigma = 1e300 that form multiplies -0 by inf and returns nan.
function normalScore(x: number, mu: number, sigma: number, normalizer: number): number {
  if (Number.isNaN(x) || Number.isNaN(mu) || Number.isNaN(sigma) || sigma < 0) return NaN;
  if (sigma === 0) return x === mu ? Infinity : -Infinity;
  const difference = x - mu;
  // x - mu can overflow while (x - mu) / sigma is finite.
  const z = Number.isFinite(difference) || !Number.isFinite(x) || !Number.isFinite(mu)
    ? difference / sigma
    : x / sigma - mu / sigma;
  // (0.5 z) z keeps z^2 / 2 finite where z^2 alone would overflow.
  return normalizer - (0.5 * z) * z;
}
function logpdfNormal(x: number, mu: number, sigma: number): number {
  return normalScore(x, mu, sigma, normalLogConstant(sigma));
}
// The prepared form stdlib's logpdf offers, used by the batched scorers.
logpdfNormal.factory = function (mu: number, sigma: number) {
  const normalizer = normalLogConstant(sigma);
  return (x: number) => normalScore(x, mu, sigma, normalizer);
};
const logpdfExponential = require('@stdlib/stats-base-dists-exponential-logpdf');
const logpdfUniform     = require('@stdlib/stats-base-dists-uniform-logpdf');
const logpdfLogNormal   = require('@stdlib/stats-base-dists-lognormal-logpdf');
const logpdfBeta        = require('@stdlib/stats-base-dists-beta-logpdf');
const stdlibLogpdfGamma = require('@stdlib/stats-base-dists-gamma-logpdf');
const logpdfCauchy      = require('@stdlib/stats-base-dists-cauchy-logpdf');
const logpdfT           = require('@stdlib/stats-base-dists-t-logpdf');
const pmfBernoulli      = require('@stdlib/stats-base-dists-bernoulli-pmf');
const logpmfBinomial    = require('@stdlib/stats-base-dists-binomial-logpmf');

// Bernoulli ships pmf only — wrap with Math.log. For two atoms this is
// numerically fine; if stdlib adds -logpmf-bernoulli in the future we
// can switch over without touching callers.
function logpmfBernoulli(x: any, p: any) {
  return Math.log(pmfBernoulli(x, p));
}

// =====================================================================
// Synthetic distributions (no stdlib backing)
// =====================================================================

// Dirac point-mass measure. There's no stdlib distribution to wrap, so
// we synthesise the same shape (Ctor + factory + logpdf) the rest of
// the registry uses, so makeSampler / makeAnalytical / density all
// dispatch generically without special-casing Dirac at the call sites.
const randDirac = {
  factory: function() {
    const args = Array.prototype.slice.call(arguments);
    if (args.length === 1 && args[0] && typeof args[0] === 'object'
        && ('prng' in args[0] || 'seed' in args[0])) {
      return function parametricDiracSampler(value: any) { return value; };
    }
    const value = args[0];
    return function staticDiracSampler() { return value; };
  },
};

function DiracCtor(this: any, value: any) {
  this.value = +value;
  this.mean = +value;
  this.variance = 0;
  this.stdev = 0;
  this.support = [+value, +value];
}
DiracCtor.prototype.pdf      = function(x: any) { return x === this.value ? 1 : 0; };
DiracCtor.prototype.logpdf   = function(x: any) { return x === this.value ? 0 : -Infinity; };
DiracCtor.prototype.cdf      = function(x: any) { return x < this.value ? 0 : 1; };
DiracCtor.prototype.quantile = function(this: any, _p: any) { return this.value; };

// §08 includes rate zero. stdlib rejects it in both factory forms.
const randPoisson = {
  factory: function(...args: any[]) {
    if (args.length === 0 || (args.length === 1 && typeof args[0] === 'object')) {
      const draw = stdlibRandPoisson.factory(...args);
      return (rate: number) => rate === 0 ? 0 : draw(rate);
    }
    if (args[0] === 0) return () => 0;
    return stdlibRandPoisson.factory(...args);
  },
};

function PoissonCtor(this: any, rate: number) {
  if (rate !== 0) return new Poisson(rate);
  DiracCtor.call(this, 0);
  this.pmf = DiracCtor.prototype.pdf;
  this.logpmf = DiracCtor.prototype.logpdf;
}
PoissonCtor.prototype = Object.create(DiracCtor.prototype);

// One prng function per factory call, shared by every consumer inside it —
// an inner stdlib factory, a local `prng()` call, or several of each. `opts`
// carries either `prng` (an external generator, e.g. the Philox bridge) or
// `seed`; a `{ prng }` object built fresh from `opts.prng` at each call site
// used to lose `seed` outright (#591), and building a SEPARATE seeded
// generator per inner factory (`randGamma.factory(opts)` next to
// `randPoisson.factory(opts)`) would trace the same underlying sequence
// twice and correlate draws that must be independent. Resolve one generator
// here and thread that single `{ prng }` through every consumer instead.
function _sharedPrng(opts: any) {
  if (opts.prng) return opts.prng;
  if ('seed' in opts) return randUniform.factory(0, 1, { seed: opts.seed });
  return Math.random;
}

// Synthetic Logistic, Weibull and Rayleigh — no stdlib packages installed.
// Both have simple closed-form inverse-CDFs.
function uClip(u: any) {
  if (u <= 0)            return Number.EPSILON;
  if (u >= 1 - 1e-16)    return 1 - Number.EPSILON;
  return u;
}

// Standard-normal quantile Φ⁻¹ (spec §07 `probit`): Φ⁻¹(p) = −√2·erfc⁻¹(2p).
// This is the one normal-sampling primitive shared by the scalar randFn
// factories and the batched randNNormal kernel — driving both off the
// same Φ⁻¹ over the same Philox uniform stream is what makes the two
// paths bit-exact (the same role stdlibLn plays for Exponential). The
// uniform is uClip'd first: nextUniform ∈ [0, 1−2⁻³²] can return exactly
// 0, and Φ⁻¹(0) = −∞; uClip maps that to the smallest positive double so
// a draw stays finite. Both paths clip identically, so they still agree.
function _probit(u: number): number {
  return -Math.SQRT2 * stdlibErfcinv(2 * uClip(u));
}

// Inverse-CDF Normal / LogNormal sample factories — drop-in replacements
// for stdlib's ziggurat `random-base-normal` / `-lognormal`, matching the
// dual factory API the sampler relies on (sampler.ts):
//
//   factory(mu, sigma, { prng })  → () => draw          (rand / makeSampler /
//                                                         bulk-uniform adapter)
//   factory({ prng })             → (mu, sigma) => draw  (makeParametricSampler,
//                                                         per-draw params)
//
// One uniform per draw → x = μ + σ·Φ⁻¹(u); LogNormal exponentiates. The
// per-draw transform is byte-identical to randNNormal's vectorised form.
function _makeInvCdfNormalFactory(xform: (z: number, mu: number, sigma: number) => number) {
  return {
    factory: function (...args: any[]): (...drawParams: number[]) => number {
      const prng = args[args.length - 1].prng;
      if (args.length === 1) {
        // Parametric form: params supplied at each draw.
        return (mu: number, sigma: number) => xform(_probit(prng()), mu, sigma);
      }
      // Baked-param form.
      const mu = args[0];
      const sigma = args[1];
      return () => xform(_probit(prng()), mu, sigma);
    },
  };
}

const randNormal    = _makeInvCdfNormalFactory((z, mu, sigma) => mu + sigma * z);
const randLogNormal = _makeInvCdfNormalFactory((z, mu, sigma) => Math.exp(mu + sigma * z));

// Logistic(mu, s): pdf = exp(-z)/(s·(1+exp(-z))²), Q(p) = μ + s·log(p/(1−p))
const randLogistic = {
  factory: function () {
    const args = Array.prototype.slice.call(arguments);
    const o = args[args.length - 1];
    const opts = (o && typeof o === 'object' && ('prng' in o || 'seed' in o))
      ? o : {};
    const prng = _sharedPrng(opts);
    if (args.length === 1 && args[0] === opts) {
      return function parametricLogisticSampler(mu: any, s: any) {
        const u = uClip(prng());
        return +mu + (+s) * Math.log(u / (1 - u));
      };
    }
    const mu = +args[0], s = +args[1];
    return function staticLogisticSampler() {
      const u = uClip(prng());
      return mu + s * Math.log(u / (1 - u));
    };
  },
};

function LogisticCtor(this: any, mu: any, s: any) {
  this.mu = +mu; this.s = +s;
  this.mean = +mu;
  this.variance = (s * s) * (Math.PI * Math.PI) / 3;
  this.stdev = Math.sqrt(this.variance);
  this.support = [-Infinity, Infinity];
}
LogisticCtor.prototype.pdf = function(this: any, x: any) {
  return Math.exp(logpdfLogistic(x, this.mu, this.s));
};
LogisticCtor.prototype.logpdf = function(this: any, x: any) {
  return logpdfLogistic(x, this.mu, this.s);
};
LogisticCtor.prototype.cdf = function(this: any, x: any) {
  return 1 / (1 + Math.exp(-(x - this.mu) / this.s));
};
LogisticCtor.prototype.quantile = function(this: any, p: any) {
  if (p <= 0) return -Infinity;
  if (p >= 1) return Infinity;
  return this.mu + this.s * Math.log(p / (1 - p));
};
function logpdfLogistic(x: any, mu: any, s: any) {
  // The density is symmetric in z; use the decaying exponential in both tails.
  const z = Math.abs((x - mu) / s);
  return -z - Math.log(s) - 2 * Math.log1p(Math.exp(-z));
}

// Weibull(shape, scale): pdf = (k/λ)·(x/λ)^{k−1}·exp(−(x/λ)^k) for x ≥ 0
const randWeibull = {
  factory: function () {
    const args = Array.prototype.slice.call(arguments);
    const o = args[args.length - 1];
    const opts = (o && typeof o === 'object' && ('prng' in o || 'seed' in o))
      ? o : {};
    const prng = _sharedPrng(opts);
    if (args.length === 1 && args[0] === opts) {
      return function parametricWeibullSampler(k: any, lambda: any) {
        const u = uClip(prng());
        return (+lambda) * Math.pow(-Math.log(1 - u), 1 / (+k));
      };
    }
    const k = +args[0], lambda = +args[1];
    return function staticWeibullSampler() {
      const u = uClip(prng());
      return lambda * Math.pow(-Math.log(1 - u), 1 / k);
    };
  },
};

function WeibullCtor(this: any, shape: any, scale: any) {
  this.k = +shape; this.lambda = +scale;
  this.support = [0, Infinity];
  _tableTransport(this, 'Weibull', { shape: this.k, scale: this.lambda });
}
WeibullCtor.prototype.pdf = function(this: any, x: any) {
  if (x < 0) return 0;
  if (x === 0) return this.k === 1 ? 1 / this.lambda : (this.k > 1 ? 0 : Infinity);
  const z = x / this.lambda;
  return (this.k / this.lambda) * Math.pow(z, this.k - 1) * Math.exp(-Math.pow(z, this.k));
};
WeibullCtor.prototype.logpdf = function(this: any, x: any) {
  return logpdfWeibull(x, this.k, this.lambda);
};
function logpdfWeibull(x: any, k: any, lambda: any, dx = 0) {
  if (x < 0) return -Infinity;
  if (x === 0) {
    if (k === 1) return -Math.log(lambda);
    return k > 1 ? -Infinity : Infinity;
  }
  const logZ = nearLogRatio(x, lambda, dx);
  if (logZ != null) return Math.log(k / lambda) + (k - 1) * logZ - Math.exp(k * logZ);
  const z = x / lambda;
  return Math.log(k / lambda) + (k - 1) * Math.log(z) - Math.pow(z, k);
}

// Rayleigh(scale σ): pdf = (x/σ²)·exp(−x²/(2σ²)) for x ≥ 0, 0 at x = 0.
// Inverse-CDF sampler: x = σ·√(−2·log(1−u)).
const randRayleigh = {
  factory: function () {
    const args = Array.prototype.slice.call(arguments);
    const o = args[args.length - 1];
    const opts = (o && typeof o === 'object' && ('prng' in o || 'seed' in o))
      ? o : {};
    const prng = _sharedPrng(opts);
    if (args.length === 1 && args[0] === opts) {
      return function parametricRayleighSampler(sigma: any) {
        const u = uClip(prng());
        return (+sigma) * Math.sqrt(-2 * Math.log1p(-u));
      };
    }
    const sigma = +args[0];
    return function staticRayleighSampler() {
      const u = uClip(prng());
      return sigma * Math.sqrt(-2 * Math.log1p(-u));
    };
  },
};

function RayleighCtor(this: any, scale: any) {
  this.sigma = +scale;
  this.support = [0, Infinity];
}
RayleighCtor.prototype.pdf = function(this: any, x: any) {
  if (x <= 0) return 0;
  const z = x / this.sigma;
  return (z / this.sigma) * Math.exp(-0.5 * z * z);
};
RayleighCtor.prototype.logpdf = function(this: any, x: any) {
  return logpdfRayleigh(x, this.sigma);
};
RayleighCtor.prototype.cdf = function(this: any, x: any) {
  if (x <= 0) return 0;
  const z = x / this.sigma;
  return -Math.expm1(-0.5 * z * z);
};
RayleighCtor.prototype.quantile = function(this: any, p: any) {
  if (p <= 0) return 0;
  if (p >= 1) return Infinity;
  return this.sigma * Math.sqrt(-2 * Math.log1p(-p));
};
function logpdfRayleigh(x: any, sigma: any) {
  if (x <= 0) return -Infinity;
  const z = x / sigma;
  return Math.log(z) - Math.log(sigma) - 0.5 * z * z;
}

// Pareto(shape α, scale θ): pdf = α·θ^α / x^(α+1) for x ≥ θ, else 0.
// Inverse-CDF sampler: x = θ·(1−u)^(−1/α). Matches Distributions.jl Pareto(α, θ).
const randPareto = {
  factory: function () {
    const args = Array.prototype.slice.call(arguments);
    const o = args[args.length - 1];
    const opts = (o && typeof o === 'object' && ('prng' in o || 'seed' in o))
      ? o : {};
    const prng = _sharedPrng(opts);
    if (args.length === 1 && args[0] === opts) {
      return function parametricParetoSampler(alpha: any, scale: any) {
        const u = uClip(prng());
        return (+scale) * Math.pow(1 - u, -1 / (+alpha));
      };
    }
    const alpha = +args[0], scale = +args[1];
    return function staticParetoSampler() {
      const u = uClip(prng());
      return scale * Math.pow(1 - u, -1 / alpha);
    };
  },
};
function ParetoCtor(this: any, shape: any, scale: any) {
  this.alpha = +shape; this.xm = +scale;
  this.support = [+scale, Infinity];
}
ParetoCtor.prototype.pdf = function(this: any, x: any) {
  if (x < this.xm) return 0;
  return (this.alpha / x) * Math.pow(this.xm / x, this.alpha);
};
ParetoCtor.prototype.logpdf = function(this: any, x: any) {
  if (x < this.xm) return -Infinity;
  return Math.log(this.alpha) + this.alpha * Math.log(this.xm)
       - (this.alpha + 1) * Math.log(x);
};
ParetoCtor.prototype.cdf = function(this: any, x: any) {
  if (x <= this.xm) return 0;
  return 1 - Math.pow(this.xm / x, this.alpha);
};
ParetoCtor.prototype.quantile = function(this: any, p: any) {
  if (p <= 0) return this.xm;
  if (p >= 1) return Infinity;
  return this.xm * Math.pow(1 - p, -1 / this.alpha);
};
function logpdfPareto(x: any, alpha: any, scale: any) {
  if (x < scale) return -Infinity;
  return Math.log(alpha) + alpha * Math.log(scale) - (alpha + 1) * Math.log(x);
}

// GeneralizedNormal(mean, alpha, beta) — canonical scaled-gamma +
// Rademacher construction:  Y ~ Gamma(1/β, 1), R = ±1, X = μ + R·α·Y^(1/β)
const randGeneralizedNormal = {
  factory: function () {
    const args = Array.prototype.slice.call(arguments);
    const o = args[args.length - 1];
    const opts = (o && typeof o === 'object' && ('prng' in o || 'seed' in o))
      ? o : {};
    const prng = _sharedPrng(opts);
    if (args.length === 1 && args[0] === opts) {
      const inner = randGamma.factory({ prng });
      return function parametricGenNormalSampler(mean: any, alpha: any, beta: any) {
        const y = inner(1 / beta, 1);
        const r = prng() < 0.5 ? -1 : 1;
        return mean + r * alpha * Math.pow(y, 1 / beta);
      };
    }
    const mean  = +args[0];
    const alpha = +args[1];
    const beta  = +args[2];
    const inner = randGamma.factory(1 / beta, 1, { prng });
    return function staticGenNormalSampler() {
      const y = inner();
      const r = prng() < 0.5 ? -1 : 1;
      return mean + r * alpha * Math.pow(y, 1 / beta);
    };
  },
};

function GeneralizedNormalCtor(this: any, mean: any, alpha: any, beta: any) {
  this.mean  = +mean;
  this.alpha = +alpha;
  this.beta  = +beta;
  this.support = [-Infinity, Infinity];
}
GeneralizedNormalCtor.prototype.pdf = function(this: any, x: any) {
  return Math.exp(this.logpdf(x));
};
GeneralizedNormalCtor.prototype.logpdf = function(this: any, x: any) {
  const a = this.alpha, b = this.beta;
  const z = Math.abs(x - this.mean) / a;
  return Math.log(b) - Math.log(2 * a) - stdlibGammaln(1 / b) - Math.pow(z, b);
};
// |X - mean|^beta / alpha^beta ~ Gamma(1/beta, 1), so each tail is half an
// upper regularized gamma. Truncation samples by inverting this CDF.
GeneralizedNormalCtor.prototype.cdf = function(this: any, x: any) {
  const z = (x - this.mean) / this.alpha;
  const tail = 0.5 * stdlibGammainc(Math.pow(Math.abs(z), this.beta), 1 / this.beta, true, true);
  return z < 0 ? tail : 1 - tail;
};
GeneralizedNormalCtor.prototype.quantile = function(this: any, p: any) {
  if (p === 0.5) return this.mean;
  const tail = p < 0.5 ? p : 1 - p;
  const r = Math.pow(stdlibGammaincinv(2 * tail, 1 / this.beta, true), 1 / this.beta);
  return this.mean + (p < 0.5 ? -r : r) * this.alpha;
};
function logpdfGeneralizedNormal(x: any, mean: any, alpha: any, beta: any) {
  const z = Math.abs(x - mean) / alpha;
  return Math.log(beta) - Math.log(2 * alpha)
       - stdlibGammaln(1 / beta) - Math.pow(z, beta);
}

// InverseGamma(shape, scale): 1/Y where Y ~ Gamma(shape, rate=scale).
const randInverseGamma = {
  factory: function () {
    const args = Array.prototype.slice.call(arguments);
    const o = args[args.length - 1];
    const opts = (o && typeof o === 'object' && ('prng' in o || 'seed' in o))
      ? o : {};
    const prng = _sharedPrng(opts);
    if (args.length === 1 && args[0] === opts) {
      const inner = randGamma.factory({ prng });
      return function parametricInverseGammaSampler(shape: any, scale: any) {
        const y = inner(+shape, +scale);
        return 1 / y;
      };
    }
    const shape = +args[0], scale = +args[1];
    const inner = randGamma.factory(shape, scale, { prng });
    return function staticInverseGammaSampler() { return 1 / inner(); };
  },
};

// Beta, working around an upstream defect in @stdlib/random-base-beta@0.2.2.
//
// Its lib/beta.js:44 routes `alpha === beta && alpha > 1.5` to
// lib/sample1.js, a normal-proposal rejection sampler. Because the else at
// sample1.js:64 rejects outright, that branch's second squeeze must be an
// upper bound on the exact acceptance probability
//
//   R(s) = (1 - s²/(2A))^A · e^{s²/2},   A = alpha-1,   |s| <= sqrt(2A)
//
// but sample1.js:63 adds the second-order term to the LOWER squeeze
// `1 - s⁴/(8α-12)` instead of building the bound from `1 - s⁴/(8α-8)`, so
// the coded bound sits below R over a wide band of s. Draws that should be
// accepted are rejected, which depletes the near-extreme mass and biases
// the variance LOW while leaving the mean exact: -3.1 % at alpha = 2,
// -32 % at 1.6, -97 % as alpha -> 1.5⁺. Verified by integrating the
// accepted density; see TODO-flatppl-js.md.
//
// So that ONE region draws via two standard gammas instead —
// X ~ Gamma(a, 1), Y ~ Gamma(b, 1) ⇒ X/(X+Y) ~ Beta(a, b). The branch test
// mirrors theirs exactly, so every other parameter region still delegates
// to @stdlib and its draws stay bit-identical to before this workaround.
// Revert to plain `randBeta` once the dependency ships a fix.
function _betaHitsUpstreamDefect(alpha: number, beta: number) {
  return alpha === beta && alpha > 1.5;
}

// The affected region below never calls `randBeta.factory`, so it never
// gets @stdlib's own `alpha`/`beta` validation for free the way the
// unaffected region's delegation does. Reproduce it here, on the RAW
// (uncoerced) arguments, so a bad param throws the same way regardless
// of which region it lands in.
function _validateBetaParams(rawAlpha: any, rawBeta: any) {
  if (!isPositiveNumber(rawAlpha)) {
    throw new TypeError('invalid argument. First argument must be a positive number. Value: `' + rawAlpha + '`.');
  }
  if (!isPositiveNumber(rawBeta)) {
    throw new TypeError('invalid argument. Second argument must be a positive number. Value: `' + rawBeta + '`.');
  }
}

const randBetaFixed = {
  factory: function () {
    const args = Array.prototype.slice.call(arguments);
    const lastIdx = args.length - 1;
    // `seed` as well as `prng`: @stdlib's factory accepts either, so a
    // `{ seed }`-only options object is a real options object. Testing for
    // `prng` alone silently dropped it and both STATIC branches then ran off
    // @stdlib's default-seeded generator, so two factories built with the
    // same seed produced DIFFERENT draws — the caller's seed had no effect.
    // `randDirac` already tests both keys; this is the same test.
    const o = args.length > 0 ? args[lastIdx] : null;
    const opts = (o && typeof o === 'object' && ('prng' in o || 'seed' in o))
      ? o : {};
    if (args.length === 1 && typeof args[0] === 'object' && args[0] !== null) {
      // Parametric form: params arrive per draw, so the branch test does
      // too. Build the @stdlib closure eagerly and unconditionally —
      // constructing it consumes one uniform (it seeds its own normal
      // generator off the prng), so deferring it would shift the stream
      // for the unaffected params this path must leave untouched.
      //
      // Detected by arity and type alone, not by an rng-key lookup on
      // the sole argument — a `{ seed }` (no `prng`) options object is
      // still the parametric form, and this recognises it the same way
      // @stdlib's own `randBeta.factory` does.
      const upstream = randBeta.factory(args[0]);
      let gamma: any = null;
      // No `_validateBetaParams` here, unlike the static affected branch
      // below: this is PARITY with @stdlib, not a gap. @stdlib validates
      // once at `factory()` construction time but its returned per-draw
      // closure does not re-validate its own `alpha`/`beta` arguments
      // (confirmed: `randBeta.factory({prng})(-1,-1)` gives `NaN`, not a
      // throw) — so `upstream(alpha, beta)` on the line above already
      // skips validation on every unaffected call through this same
      // closure. Adding it only to the affected branch below would make
      // this closure inconsistent with itself, stricter on one branch
      // than the other and stricter than @stdlib, in a per-draw hot path.
      return function parametricBetaSampler(alpha: any, beta: any) {
        if (!_betaHitsUpstreamDefect(+alpha, +beta)) return upstream(alpha, beta);
        if (gamma === null) gamma = randGamma.factory(args[0]);
        const x = gamma(+alpha, 1), y = gamma(+beta, 1);
        return x / (x + y);
      };
    }
    const alpha = +args[0], beta = +args[1];
    if (!_betaHitsUpstreamDefect(alpha, beta)) {
      // Delegate the caller's own arguments, uncoerced — @stdlib does its
      // own validation and must see what was actually passed, not the
      // `+`-coerced numbers used only for the branch test above.
      return randBeta.factory(args[0], args[1], opts);
    }
    // alpha === beta here, so one Gamma(alpha, 1) closure serves both
    // draws; consecutive draws off the same stream are independent. This
    // route never reaches `randBeta.factory`, so validate the raw args
    // ourselves first — @stdlib would have rejected a non-positive-number
    // `alpha`/`beta` (e.g. an array or a numeric string) before ever
    // getting here, and this path must refuse the same way.
    _validateBetaParams(args[0], args[1]);
    const gamma = randGamma.factory(alpha, 1, opts);
    return function staticBetaSampler() {
      const x = gamma(), y = gamma();
      return x / (x + y);
    };
  },
};

/** Plot and primitive transports use the CDF and quantile tables that truncated
 * sampling uses. Their forms keep both tails, where a library form such as
 * `1 - exp(-x)`, `erfinv(2p - 1)` or `1/2 + atan(z)/pi` rounds a tail
 * probability away against 1 or 1/2. The Ctor retains its other stats. */
function _tableTransport(dist: any, name: string, params: any): any {
  Object.defineProperties(dist, {
    cdf: { value: (x: number) => require('./forward-cdf.ts').cdf(name, x, params) },
    quantile: {
      value: (p: number) => (p >= 0 && p <= 1
        ? require('./inverse-cdf.ts').QUANTILE[name](p, params) : NaN),
    },
  });
  return dist;
}
function NormalCtor(mu: number, sigma: number): any {
  return _tableTransport(new Normal(mu, sigma), 'Normal', { mu, sigma });
}
// §08: StudentT(inf) is exactly the standard Normal law.
function StudentTCtor(nu: number): any {
  return nu === Infinity ? NormalCtor(0, 1) : new StudentT(nu);
}
function logpdfStudentT(x: number, nu: number): number {
  return nu === Infinity ? logpdfNormal(x, 0, 1) : logpdfT(x, nu);
}
logpdfStudentT.factory = (nu: number) => nu === Infinity
  ? logpdfNormal.factory(0, 1) : logpdfT.factory(nu);
const randStudentT = {
  factory: (...args: any[]) => {
    const [nu, opts] = args;
    if (nu === Infinity) {
      const prng = opts?.prng ?? randT.factory(opts ?? {}).PRNG;
      return randNormal.factory(0, 1, { prng });
    }
    const draw = randT.factory(...args);
    if (typeof nu === 'number') return draw;
    // Both branches must advance the same stream when nu varies across atoms.
    const normal = randNormal.factory(0, 1, { prng: draw.PRNG });
    return (df: number) => df === Infinity ? normal() : draw(df);
  },
};
function ExponentialCtor(rate: number): any {
  return _tableTransport(new Exponential(rate), 'Exponential', { rate });
}
function LogNormalCtor(mu: number, sigma: number): any {
  return _tableTransport(new LogNormal(mu, sigma), 'LogNormal', { mu, sigma });
}
function CauchyCtor(location: number, scale: number): any {
  return _tableTransport(new Cauchy(location, scale), 'Cauchy', { location, scale });
}
// The library takes the logarithm after evaluating the unit-rate density.
// Below the normal float range, evaluate that term directly in log space.
function gammaTail(lp: number, x: number, shape: number, rate: number): number {
  if (lp - Math.log(rate) < -1022 * Math.LN2 && x > 0 && Number.isFinite(x) && shape > 0) {
    return shape*Math.log(rate) + (shape-1)*Math.log(x) - rate*x - stdlibGammaln(shape);
  }
  return lp;
}
function logpdfGamma(x: number, shape: number, rate: number): number {
  return gammaTail(stdlibLogpdfGamma(x, shape, rate), x, shape, rate);
}
logpdfGamma.factory = (shape: number, rate: number) => {
  const score = stdlibLogpdfGamma.factory(shape, rate);
  return (x: number) => gammaTail(score(x), x, shape, rate);
};
function GammaCtor(shape: number, rate: number): any {
  const dist = _tableTransport(new Gamma(shape, rate), 'Gamma', { shape, rate });
  Object.defineProperty(dist, 'logpdf', { value: logpdfGamma.factory(shape, rate) });
  return dist;
}

function InverseGammaCtor(this: any, shape: any, scale: any) {
  this.shape = +shape;
  this.scale = +scale;
  this.support = [0, Infinity];
  _tableTransport(this, 'InverseGamma', { shape: this.shape, scale: this.scale });
}
InverseGammaCtor.prototype.pdf = function(this: any, x: any) {
  if (x <= 0) return 0;
  return Math.exp(this.logpdf(x));
};
InverseGammaCtor.prototype.logpdf = function(this: any, x: any) {
  if (x <= 0) return -Infinity;
  const a = this.shape, b = this.scale;
  return a * Math.log(b) - stdlibGammaln(a) - (a + 1) * Math.log(x) - b / x;
};
function logpdfInverseGamma(x: any, shape: any, scale: any) {
  if (x <= 0) return -Infinity;
  return shape * Math.log(scale)
       - stdlibGammaln(shape)
       - (shape + 1) * Math.log(x)
       - scale / x;
}

// ChiSquared(k) ≡ Gamma(k/2, rate=0.5).
const randChiSquared = {
  factory: function () {
    const args = Array.prototype.slice.call(arguments);
    const o = args[args.length - 1];
    const opts = (o && typeof o === 'object' && ('prng' in o || 'seed' in o))
      ? o : {};
    const prng = _sharedPrng(opts);
    if (args.length === 1 && args[0] === opts) {
      const inner = randGamma.factory({ prng });
      return function parametricChiSquaredSampler(k: any) {
        return inner(k / 2, 0.5);
      };
    }
    const k = +args[0];
    const inner = randGamma.factory(k / 2, 0.5, { prng });
    return function staticChiSquaredSampler() { return inner(); };
  },
};

function ChiSquaredCtor(this: any, k: any) {
  this.k = +k;
  this.mean = +k;
  this.variance = 2 * (+k);
  this.stdev = Math.sqrt(this.variance);
  this.support = [0, Infinity];
  _tableTransport(this, 'ChiSquared', { k: this.k });
}
ChiSquaredCtor.prototype.pdf = function(this: any, x: any) {
  return Math.exp(this.logpdf(x));
};
ChiSquaredCtor.prototype.logpdf = function(this: any, x: any) {
  return logpdfChiSquared(x, this.k);
};
/** §08: use the Gamma density, including its right-hand value at zero. */
function logpdfChiSquared(x: number, k: number): number {
  return logpdfGamma(x, k / 2, 0.5);
}
logpdfChiSquared.factory = (k: number) => logpdfGamma.factory(k / 2, 0.5);

/** §08: put a reduced proposal in the representative interval (−π, π]. */
function _vmPeriod(angle: number): number {
  if (angle > Math.PI) return angle - 2 * Math.PI;
  if (angle <= -Math.PI) return angle + 2 * Math.PI;
  return angle;
}

// VonMises(mu, kappa) — Best & Fisher (1979) rejection sampler.
function _vmDraw(mu: any, kappa: any, prng: any) {
  const k = +kappa;
  const location = +mu;
  // Reduce the location before adding the proposal angle so even a large
  // location describes a direction without rounding away the random offset.
  const m = Math.abs(location) <= Math.PI ? location
    : Math.atan2(Math.sin(location), Math.cos(location));
  if (k < 1e-8) {
    return _vmPeriod(m + (prng() - 0.5) * 2 * Math.PI);
  }
  const a = 1 + Math.sqrt(1 + 4 * k * k);
  const b = (a - Math.sqrt(2 * a)) / (2 * k);
  const r = (1 + b * b) / (2 * b);
  for (let i = 0; i < 1000; i++) {
    const u1 = prng();
    const z = Math.cos(Math.PI * u1);
    const f = (1 + r * z) / (r + z);
    const c = k * (r - f);
    const u2 = prng();
    if (u2 < c * (2 - c) || u2 <= c * Math.exp(1 - c)) {
      const u3 = prng();
      const sign = (u3 - 0.5) < 0 ? -1 : 1;
      return _vmPeriod(m + sign * Math.acos(f));
    }
  }
  return _vmPeriod(m);
}

const randVonMises = {
  factory: function () {
    const args = Array.prototype.slice.call(arguments);
    const o = args[args.length - 1];
    const opts = (o && typeof o === 'object' && ('prng' in o || 'seed' in o))
      ? o : {};
    const prng = _sharedPrng(opts);
    if (args.length === 1 && args[0] === opts) {
      return function parametricVonMisesSampler(mu: any, kappa: any) {
        return _vmDraw(mu, kappa, prng);
      };
    }
    const mu = +args[0], kappa = +args[1];
    return function staticVonMisesSampler() { return _vmDraw(mu, kappa, prng); };
  },
};

function VonMisesCtor(this: any, mu: any, kappa: any) {
  this.mu = +mu;
  this.kappa = +kappa;
  this.mean = +mu;
  this.support = [+mu - Math.PI, +mu + Math.PI];
}
VonMisesCtor.prototype.pdf = function(this: any, x: any) {
  return Math.exp(this.logpdf(x));
};
VonMisesCtor.prototype.logpdf = function(this: any, x: any) {
  const k = this.kappa;
  return k * Math.cos(x - this.mu)
       - Math.log(2 * Math.PI) - logBesselI0(k);
};
// On the support [mu - pi, mu + pi], with t = x - mu,
//   F(x) = (t + pi) / (2 pi) + sum_n (I_n(kappa) / I_0(kappa)) sin(n t) / (n pi).
// The ratios I_n / I_{n-1} = 1 / (2n / kappa + I_{n+1} / I_n) come from a
// backward recurrence started past the last term above 1e-17: I_n / I_0 falls
// as exp(-n^2 / (2 kappa)) for large kappa and as (kappa / 2)^n / n! for small.
VonMisesCtor.prototype.cdf = function(this: any, x: any) {
  const t = x - this.mu;
  if (!(t > -Math.PI)) return Number.isNaN(t) ? NaN : 0;
  if (t >= Math.PI) return 1;
  const k = this.kappa;
  let s = 0;
  if (k > 0) {
    if (!this._besselRatios) {
      const n = 30 + Math.ceil(10 * Math.sqrt(k));
      const r = new Float64Array(n + 2);
      for (let j = n; j >= 1; j--) r[j] = 1 / (2 * j / k + r[j + 1]);
      for (let j = 2; j <= n; j++) r[j] *= r[j - 1];
      this._besselRatios = r;
    }
    const r = this._besselRatios;
    for (let j = 1; j < r.length - 1; j++) s += r[j] * Math.sin(j * t) / j;
  }
  return Math.min(1, Math.max(0, (t + Math.PI) / (2 * Math.PI) + s / Math.PI));
};
VonMisesCtor.prototype.quantile = function(this: any, p: any) {
  const { numericalQuantile } = require('./inverse-cdf.ts');
  return numericalQuantile((x: number) => this.cdf(x), p, this.mu - Math.PI, this.mu + Math.PI);
};
function logpdfVonMises(x: any, mu: any, kappa: any) {
  return kappa * Math.cos(x - mu)
       - Math.log(2 * Math.PI) - logBesselI0(kappa);
}

// Laplace(location, scale): inverse-CDF sampler.
const randLaplace = {
  factory: function () {
    const args = Array.prototype.slice.call(arguments);
    const o = args[args.length - 1];
    const opts = (o && typeof o === 'object' && ('prng' in o || 'seed' in o))
      ? o : {};
    const prng = _sharedPrng(opts);
    function draw(mu: any, b: any) {
      const u = prng() - 0.5;
      const s = u < 0 ? -1 : 1;
      const a = 1 - 2 * Math.abs(u);
      const ac = a < Number.EPSILON ? Number.EPSILON : a;
      return (+mu) - (+b) * s * Math.log(ac);
    }
    if (args.length === 1 && args[0] === opts) {
      return function parametricLaplaceSampler(mu: any, b: any) { return draw(mu, b); };
    }
    const mu = +args[0], b = +args[1];
    return function staticLaplaceSampler() { return draw(mu, b); };
  },
};

function LaplaceCtor(this: any, location: any, scale: any) {
  this.mu = +location;
  this.b = +scale;
  this.mean = +location;
  this.variance = 2 * (+scale) * (+scale);
  this.stdev = Math.sqrt(this.variance);
  this.support = [-Infinity, Infinity];
  _tableTransport(this, 'Laplace', { location: this.mu, scale: this.b });
}
LaplaceCtor.prototype.pdf = function(this: any, x: any) {
  return Math.exp(-Math.abs(x - this.mu) / this.b) / (2 * this.b);
};
LaplaceCtor.prototype.logpdf = function(this: any, x: any) {
  return -Math.log(2 * this.b) - Math.abs(x - this.mu) / this.b;
};
function logpdfLaplace(x: any, location: any, scale: any) {
  return -Math.log(2 * scale) - Math.abs(x - location) / scale;
}

// Geometric(p): number of failures until first success.
const randGeometric = {
  factory: function () {
    const args = Array.prototype.slice.call(arguments);
    const o = args[args.length - 1];
    const opts = (o && typeof o === 'object' && ('prng' in o || 'seed' in o))
      ? o : {};
    const prng = _sharedPrng(opts);
    function draw(p: any) {
      const pp = +p;
      if (pp <= 0) throw new Error('Geometric: p must be > 0');
      if (pp >= 1) return 0;
      const u = uClip(prng());
      return Math.floor(Math.log1p(-u) / Math.log1p(-pp));
    }
    if (args.length === 1 && args[0] === opts) {
      return function parametricGeometricSampler(p: any) { return draw(p); };
    }
    const p = +args[0];
    return function staticGeometricSampler() { return draw(p); };
  },
};

// The generalized inverse of a discrete CDF: the smallest integer k in
// [lo, hi] with cdf(k) >= p. Doubling then bisection keeps a heavy tail cheap.
function _discreteQuantile(cdf: (k: number) => number, p: number, lo: number, hi: number): number {
  if (Number.isNaN(p) || p < 0 || p > 1) return NaN;
  if (p === 1 && hi === Infinity) return Infinity;
  let a = lo - 1, b = lo, width = 1;
  while (b < hi && cdf(b) < p) { a = b; width *= 2; b = Math.min(hi, b + width); }
  while (b - a > 1) {
    const m = Math.floor((a + b) / 2);
    if (cdf(m) < p) a = m; else b = m;
  }
  return b;
}

function GeometricCtor(this: any, p: any) {
  this.p = +p;
  this.mean = (1 - this.p) / this.p;
  this.variance = (1 - this.p) / (this.p * this.p);
  this.stdev = Math.sqrt(this.variance);
  this.support = [0, Infinity];
}
GeometricCtor.prototype.pmf = function(this: any, k: any) {
  return Math.exp(logpdfGeometric(k, this.p));
};
GeometricCtor.prototype.logpmf = function(this: any, k: any) {
  return logpdfGeometric(k, this.p);
};
GeometricCtor.prototype.pdf    = function(k: any) { return this.pmf(k); };
// P(X <= k) = 1 - (1 - p)^(k + 1) for the failure count before a success.
GeometricCtor.prototype.cdf = function(this: any, k: any) {
  return k < 0 ? 0 : -Math.expm1((Math.floor(k) + 1) * Math.log1p(-this.p));
};
GeometricCtor.prototype.quantile = function(this: any, p: any) {
  return _discreteQuantile((k) => this.cdf(k), p, 0, Infinity);
};
GeometricCtor.prototype.logpdf = function(this: any, k: any) { return this.logpmf(k); };
function logpdfGeometric(x: any, p: any) {
  const k = +x;
  if (!Number.isInteger(k) || k < 0) return -Infinity;
  // At p=1 the atom at zero has mass one, not 0 * log(0) = NaN.
  return Math.log(p) + (k === 0 ? 0 : k * Math.log1p(-p));
}

// NegativeBinomial(alpha, beta) and NegativeBinomial2(mu, psi) —
// Gamma-Poisson mixture sampling.
const randNegativeBinomial = {
  factory: function () {
    const args = Array.prototype.slice.call(arguments);
    const o = args[args.length - 1];
    const opts = (o && typeof o === 'object' && ('prng' in o || 'seed' in o))
      ? o : {};
    const prng = _sharedPrng(opts);
    const innerGamma   = randGamma.factory({ prng });
    const innerPoisson = randPoisson.factory({ prng });
    function draw(alpha: any, beta: any, logBeta?: number) {
      const lambda = logBeta === undefined ? innerGamma(+alpha, +beta)
        : Math.exp(Math.log(innerGamma(+alpha, +alpha)) + Math.log(+alpha) - logBeta);
      return innerPoisson(lambda);
    }
    if (args.length === 1 && args[0] === opts) {
      return function parametricNBSampler(alpha: any, beta: any, logBeta?: number) { return draw(alpha, beta, logBeta); };
    }
    const alpha = +args[0], beta = +args[1];
    const logBeta = typeof args[2] === 'number' ? args[2] : undefined;
    return function staticNBSampler() { return draw(alpha, beta, logBeta); };
  },
};

function NegativeBinomialCtor(this: any, alpha: any, beta: any) {
  this.alpha = +alpha;
  this.beta = +beta;
  this.mean = this.alpha / this.beta;
  this.variance = this.alpha * (this.beta + 1) / (this.beta * this.beta);
  this.stdev = Math.sqrt(this.variance);
  this.support = [0, Infinity];
}
NegativeBinomialCtor.prototype.pmf = function(this: any, k: any) {
  return Math.exp(this.logpmf(k));
};
NegativeBinomialCtor.prototype.logpmf = function(this: any, k: any) {
  return _logpmfNegativeBinomial(k, this.alpha, this.beta);
};
NegativeBinomialCtor.prototype.pdf    = function(k: any) { return this.pmf(k); };
// The Gamma(alpha, rate beta)-Poisson mixture has success probability
// q = beta / (1 + beta), so P(X <= k) = I_q(alpha, k + 1).
NegativeBinomialCtor.prototype.cdf = function(this: any, k: any) {
  return k < 0 ? 0 : stdlibBetainc(this.beta / (1 + this.beta), this.alpha, Math.floor(k) + 1);
};
NegativeBinomialCtor.prototype.quantile = function(this: any, p: any) {
  return _discreteQuantile((k) => this.cdf(k), p, 0, Infinity);
};
NegativeBinomialCtor.prototype.logpdf = function(this: any, k: any) { return this.logpmf(k); };

// Spec §08: C(k+shape-1,k) = 1/(k*B(k,shape)), for k >= 2.
// Shift small shapes using B(k,a) = (k+a)/a * B(k,a+1), so the
// log-Beta primitive never evaluates Gamma at a subnormal argument.
function logNegativeBinomialCoefficient(k: number, shape: number): number {
  return shape < 1
    ? Math.log(shape) - Math.log(k) - Math.log(k + shape) - stdlibBetaln(k, shape + 1)
    : -Math.log(k) - stdlibBetaln(k, shape);
}

// Stirling's log-Gamma correction at x >= 10, supplied as 1/x to
// accommodate an overflowing sum. The next term is below 1.92e-14.
function negativeBinomialStirling(inv: number): number {
  const z = inv * inv;
  return inv * (1 / 12 + z * (-1 / 360 + z * (1 / 1260 + z * (-1 / 1680 + z / 1188))));
}

// For k,shape >= 10, center the exponent at the mean. The linear terms
// shape*u + k*v cancel analytically; both remaining log1pmx terms are
// nonpositive. This avoids subtracting log probabilities of size k+shape.
function logNegativeBinomialLarge(k: number, shape: number, u: number, v: number,
  logP: number, logQ: number): number {
  const a = u < -0.5 ? logP + Math.log1p(k / shape) - u : stdlibLog1pmx(u);
  const b = v < -0.5 ? logQ + Math.log1p(shape / k) - v : stdlibLog1pmx(v);
  const invSum = (1 / Math.max(k, shape)) / (1 + Math.min(k, shape) / Math.max(k, shape));
  return shape * a + k * b - 0.5 * (Math.log(2 * Math.PI) + Math.log(k) + Math.log1p(k / shape))
    + negativeBinomialStirling(invSum) - negativeBinomialStirling(1 / shape) - negativeBinomialStirling(1 / k);
}

// Retain the rounding residual in (k*beta-shape)/4 near the mean.
// Here k,shape >= 10 and k*beta/4 is in [shape/8,shape/2]. Rebalance
// before quartering k to preserve small beta and leave overflow headroom.
function negativeBinomialQuarterDifference(k: number, beta: number, shape: number): number {
  if (k > 2 ** 996) { k *= 2 ** -512; beta *= 2 ** 512; }
  if (beta > 2 ** 996) { beta *= 2 ** -512; k *= 2 ** 512; }
  k *= 0.25;
  const product = k * beta, splitter = 2 ** 27 + 1;
  const ck = splitter * k, kh = ck - (ck - k), kl = k - kh;
  const cb = splitter * beta, bh = cb - (cb - beta), bl = beta - bh;
  const error = ((kh * bh - product) + kh * bl + kl * bh) + kl * bl;
  return (product - shape * 0.25) + error;
}

function _logpmfNegativeBinomial(k: any, alpha: any, beta: any) {
  const ki = +k;
  if (!Number.isInteger(ki) || ki < 0) return -Infinity;
  const logP = beta >= 1 ? -Math.log1p(1 / beta) : Math.log(beta) - Math.log1p(beta);
  const logQ = -Math.log1p(beta);
  if (ki >= 10 && alpha >= 10) {
    const q = 1 / (1 + beta), p = beta >= 1 ? 1 - q : beta * q;
    const product = (ki * 0.25) * beta;
    let u: number, v: number;
    if (product >= alpha * 0.125 && product <= alpha * 0.5) {
      const delta = negativeBinomialQuarterDifference(ki, beta, alpha);
      u = (delta / alpha) * (4 * q);
      v = -(delta / ki) * (4 * q);
    } else {
      u = (ki / alpha) * p - q;
      v = (alpha / ki) * q - p;
    }
    return logNegativeBinomialLarge(ki, alpha, u, v, logP, logQ);
  }
  const massTerm = alpha * logP;
  if (ki === 0) return massTerm;
  const coefficient = ki === 1 ? Math.log(alpha) : logNegativeBinomialCoefficient(ki, alpha);
  return coefficient + ki * logQ + massTerm;
}
function logpdfNegativeBinomial(x: any, alpha: any, beta: any) {
  return _logpmfNegativeBinomial(x, alpha, beta);
}

const randNegativeBinomial2 = {
  factory: function () {
    const args = Array.prototype.slice.call(arguments);
    const o = args[args.length - 1];
    const opts = (o && typeof o === 'object' && ('prng' in o || 'seed' in o))
      ? o : {};
    const prng = _sharedPrng(opts);
    const innerGamma   = randGamma.factory({ prng });
    const innerPoisson = randPoisson.factory({ prng });
    function draw(mu: any, psi: any, logMean?: number) {
      const lambda = logMean === undefined ? innerGamma(+psi, (+psi) / (+mu))
        : Math.exp(Math.log(innerGamma(+psi, +psi)) + logMean);
      return innerPoisson(lambda);
    }
    if (args.length === 1 && args[0] === opts) {
      return function parametricNB2Sampler(mu: any, psi: any, logMean?: number) { return draw(mu, psi, logMean); };
    }
    const mu = +args[0], psi = +args[1];
    const logMean = typeof args[2] === 'number' ? args[2] : undefined;
    return function staticNB2Sampler() { return draw(mu, psi, logMean); };
  },
};

function NegativeBinomial2Ctor(this: any, mu: any, psi: any) {
  this.mu = +mu;
  this.psi = +psi;
  this.mean = +mu;
  this.variance = (+mu) + (+mu) * (+mu) / (+psi);
  this.stdev = Math.sqrt(this.variance);
  this.support = [0, Infinity];
}
NegativeBinomial2Ctor.prototype.pmf = function(this: any, k: any) {
  return Math.exp(this.logpmf(k));
};
NegativeBinomial2Ctor.prototype.logpmf = function(this: any, k: any) {
  return _logpmfNegativeBinomial2(k, this.mu, this.psi);
};
NegativeBinomial2Ctor.prototype.pdf    = function(k: any) { return this.pmf(k); };
// Success probability q = psi / (psi + mu): P(X <= k) = I_q(psi, k + 1).
NegativeBinomial2Ctor.prototype.cdf = function(this: any, k: any) {
  return k < 0 ? 0 : stdlibBetainc(this.psi / (this.psi + this.mu), this.psi, Math.floor(k) + 1);
};
NegativeBinomial2Ctor.prototype.quantile = function(this: any, p: any) {
  return _discreteQuantile((k) => this.cdf(k), p, 0, Infinity);
};
NegativeBinomial2Ctor.prototype.logpdf = function(this: any, k: any) { return this.logpmf(k); };
function _logpmfNegativeBinomial2(k: any, mu: any, psi: any) {
  const ki = +k;
  if (!Number.isInteger(ki) || ki < 0) return -Infinity;
  // Use the smaller ratio so finite parameters cannot overflow their odds.
  const ratio = mu / psi;
  const logQ = mu < psi ? Math.log(mu) - Math.log(psi) - Math.log1p(ratio)
    : -Math.log1p(psi / mu);
  const logP = psi < mu ? Math.log(psi) - Math.log(mu) - Math.log1p(psi / mu)
    : -Math.log1p(ratio);
  if (ki >= 10 && psi >= 10) {
    const scale = Math.max(psi, mu), denominator = psi / scale + mu / scale;
    const delta = ki - mu;
    const u = (delta / scale) / denominator;
    const v = -(delta / ki) * ((psi / scale) / denominator);
    return logNegativeBinomialLarge(ki, psi, u, v, logP, logQ);
  }
  const massTerm = ratio === 0 ? -mu : psi * logP;
  if (ki === 0) return massTerm;
  if (ki === 1) return Math.log(psi) + logQ + massTerm;
  // The same log-Beta coefficient as NegativeBinomial preserves the
  // finite large-shape limit without subtracting two nearly equal log-Gammas.
  return logNegativeBinomialCoefficient(ki, psi) + ki * logQ + massTerm;
}
function logpdfNegativeBinomial2(x: any, mu: any, psi: any) {
  return _logpmfNegativeBinomial2(x, mu, psi);
}

// Categorical / Categorical0 — synthesised cumulative-sum samplers.
function _catSample(p: any, prng: any, offset: any) {
  const arr = valueLib.isValue(p) ? p.data : p;
  let u = prng();
  if (u <= 0) u = Number.EPSILON;
  if (u >= 1) u = 1 - Number.EPSILON;
  let cum = 0;
  for (let i = 0; i < arr.length; i++) {
    cum += arr[i];
    if (u <= cum) return i + offset;
  }
  return (arr.length - 1) + offset;
}

function _catLogpmf(k: any, p: any, offset: any) {
  if (!Number.isInteger(k)) return -Infinity;
  const arr = valueLib.isValue(p) ? p.data : p;
  const idx = k - offset;
  if (idx < 0 || idx >= arr.length) return -Infinity;
  const pi = arr[idx];
  return pi > 0 ? Math.log(pi) : -Infinity;
}

const randCategorical = {
  factory: function () {
    const args = Array.prototype.slice.call(arguments);
    const o = args[args.length - 1];
    const opts = (o && typeof o === 'object' && ('prng' in o || 'seed' in o))
      ? o : {};
    const prng = _sharedPrng(opts);
    if (args.length === 1 && args[0] === opts) {
      return function parametricCategoricalSampler(p: any) {
        return _catSample(p, prng, 1);
      };
    }
    const p = args[0];
    return function staticCategoricalSampler() { return _catSample(p, prng, 1); };
  },
};

const randCategorical0 = {
  factory: function () {
    const args = Array.prototype.slice.call(arguments);
    const o = args[args.length - 1];
    const opts = (o && typeof o === 'object' && ('prng' in o || 'seed' in o))
      ? o : {};
    const prng = _sharedPrng(opts);
    if (args.length === 1 && args[0] === opts) {
      return function parametricCategorical0Sampler(p: any) {
        return _catSample(p, prng, 0);
      };
    }
    const p = args[0];
    return function staticCategorical0Sampler() { return _catSample(p, prng, 0); };
  },
};

// A probability vector arrives as a tensor value; the methods index its data.
function CategoricalCtor(this: any, p: any) {
  this.p = valueLib.isValue(p) ? p.data : p;
  this.support = [1, p.length];
}
CategoricalCtor.prototype.pmf = function(this: any, k: any) {
  const idx = (k | 0) - 1;
  return (idx < 0 || idx >= this.p.length) ? 0 : this.p[idx];
};
CategoricalCtor.prototype.logpmf = function(this: any, k: any) { return _catLogpmf(k, this.p, 1); };
CategoricalCtor.prototype.pdf    = function (k: any) { return this.pmf(k); };
CategoricalCtor.prototype.cdf = function(this: any, k: any) { return _catCdf(this.p, Math.floor(k)); };
CategoricalCtor.prototype.quantile = function(this: any, p: any) {
  return _discreteQuantile((k) => this.cdf(k), p, 1, this.p.length);
};
CategoricalCtor.prototype.logpdf = function(this: any, k: any) { return this.logpmf(k); };

function Categorical0Ctor(this: any, p: any) {
  this.p = valueLib.isValue(p) ? p.data : p;
  this.support = [0, p.length - 1];
}
Categorical0Ctor.prototype.pmf = function(this: any, k: any) {
  const idx = k | 0;
  return (idx < 0 || idx >= this.p.length) ? 0 : this.p[idx];
};
Categorical0Ctor.prototype.logpmf = function(this: any, k: any) { return _catLogpmf(k, this.p, 0); };
Categorical0Ctor.prototype.pdf    = function (k: any) { return this.pmf(k); };
Categorical0Ctor.prototype.cdf = function(this: any, k: any) { return _catCdf(this.p, Math.floor(k) + 1); };
Categorical0Ctor.prototype.quantile = function(this: any, p: any) {
  return _discreteQuantile((k) => this.cdf(k), p, 0, this.p.length - 1);
};

// Mass of the first `count` categories.
function _catCdf(p: any, count: number): number {
  let s = 0;
  for (let i = 0; i < Math.min(count, p.length); i++) s += p[i];
  return s;
}
Categorical0Ctor.prototype.logpdf = function(this: any, k: any) { return this.logpmf(k); };

function logpdfCategorical(x: any, p: any)  { return _catLogpmf(x, p, 1); }
function logpdfCategorical0(x: any, p: any) { return _catLogpmf(x, p, 0); }

/** §06 Dirac compares one complete atom, including §03 array structure and
 * ordered record fields. This is point-support equality, not the language's
 * scalar `equal` operator. Logical views and numeric storage are incidental. */
function sameDiracAtom(a: any, b: any): boolean {
  if (typeof a === 'boolean') a = +a;
  if (typeof b === 'boolean') b = +b;
  if (a == null || b == null || typeof a !== 'object' && typeof b !== 'object') return a === b;
  const numericContainer = (v: any) => valueLib.isValue(v) || ArrayBuffer.isView(v);
  if (numericContainer(a) || numericContainer(b)) {
    const numeric = (v: any) => typeof v === 'number' || Array.isArray(v) || numericContainer(v);
    if (!numeric(a) || !numeric(b)) return false;
    const x = valueLib._logicalDense(valueLib.asValue(a));
    const y = valueLib._logicalDense(valueLib.asValue(b));
    if (x.shape.length !== y.shape.length || x.shape.some((n: number, i: number) => n !== y.shape[i])
        || valueLib.outerRankOf(x) !== valueLib.outerRankOf(y)
        || (x.shape.length === 1 && valueLib.isTransposeView(x) !== valueLib.isTransposeView(y))) return false;
    for (let i = 0; i < x.data.length; i++) {
      if (x.data[i] !== y.data[i] || (x.im?.[i] ?? 0) !== (y.im?.[i] ?? 0)) return false;
    }
    return true;
  }
  if (Array.isArray(a) || Array.isArray(b)) {
    return Array.isArray(a) && Array.isArray(b) && a.length === b.length
      && a.every((v: any, i: number) => sameDiracAtom(v, b[i]));
  }
  if (typeof a !== 'object' || typeof b !== 'object') return false;
  const keys = Object.keys(a), other = Object.keys(b);
  return keys.length === other.length && keys.every((k, i) => k === other[i] && sameDiracAtom(a[k], b[k]));
}

function logpdfDirac(x: any, value: any) {
  return sameDiracAtom(x, value) ? 0 : -Infinity;
}

// =====================================================================
// REGISTRY
// =====================================================================

// Explicit batched samplers (commit 3, hybrid Option C). Each
// `randNFn(state, params, n, out?) → { state, out }` produces n iid
// draws in one bulk call — `rng.philoxN*` does the cipher amortization,
// and the per-atom transform is a vectorised loop over the pre-filled
// uniforms (no per-atom JS function dispatch). When a REGISTRY entry
// has a randNFn, the worker's static-params sampleN path picks it over
// the scalar `randFn` loop; absence falls back to the scalar path
// (optionally fed by `makeBulkUniformPrngAdapter` for cipher
// amortization alone).
//
// Normal (and LogNormal, which exponentiates Normal) draw one uniform per
// sample and map it through Φ⁻¹ (`_probit`), so uniform `i` produces
// normal `i` with no pairing or reshuffling — the same one-uniform-per-draw
// ordering as Uniform / Exponential, which is what keeps the batched and
// scalar paths bit-exact.

// Per-element parameter read for the randNFn transforms. A param column
// is either a plain number (the STATIC case — one value shared by every
// atom, the degenerate stride-0 broadcast) or a Float64Array of length n
// (the PER-I case — one value per atom, used by the materialiser's
// per-binding sampling when a distribution parameter references an
// upstream draw). Both callers run the SAME transform loop body, so there
// is exactly one leaf-math realisation per distribution — not a static
// kernel plus a separate per-i kernel (engine-concepts §11, Q2 fold).
//
// Bit-exactness corollary: with a scalar param, `_p(c, i)` returns the
// identical value on every iteration, so the loop is arithmetically (and
// byte-for-byte) identical to the old hoisted-scalar form. The static
// Uniform/Exponential bit-exact gate (sampler-batched.test.ts) pins this.
function _p(c: any, i: number): number {
  // A param COLUMN is a typed array (Float64Array) — read it per atom.
  // Anything else is a SCALAR: coerce with unary `+`, matching the
  // pre-fold `+params[k]` exactly. So a numeric scalar is byte-for-byte
  // identical to the old hoisted-scalar form, and a non-numeric scalar
  // (a boolean/string from a malformed param) coerces the WHOLE value
  // rather than mis-indexing it character-by-character. Keying on
  // ArrayBuffer.isView (not `typeof === 'number'`) keeps the static and
  // per-i paths agreeing on every input — one realisation, not two.
  return ArrayBuffer.isView(c) ? (c as any)[i] : +c;
}

function randNNormal(state: any, params: any, n: number, out?: Float64Array) {
  // params = [mu, sigma]; each is a scalar (static) or a Float64Array(n)
  // column (per-i). Inverse-CDF transport: x = mu + sigma·Φ⁻¹(u), one
  // uniform per draw. Bit-exact equivalent to the scalar randFn loop under
  // the same Philox state because (a) philoxNUniform is bit-exact
  // equivalent to n scalar nextUniform calls (same uniform stream + order),
  // (b) per-i changes only the affine params, and (c) both paths apply the
  // SAME `_probit` primitive (`uClip` + stdlib erfcinv) — exactly the
  // discipline that makes Exponential bit-exact via the shared `ln`.
  const mu = params[0];
  const sigma = params[1];
  const dest = out ?? new Float64Array(n);
  const r = rng.philoxNUniform(state, n, dest);
  for (let i = 0; i < n; i++) r.out[i] = _p(mu, i) + _p(sigma, i) * _probit(r.out[i]);
  return r;
}

function randNExponential(state: any, params: any, n: number, out?: Float64Array) {
  // params = [rate (= lambda)]; scalar (static) or Float64Array(n) (per-i).
  // Transform per stdlib: x = -ln(1 - u) / lambda. One uniform per draw.
  // Bit-exact equivalent to scalar randExponential under the same Philox
  // state because (a) philoxNUniform is bit-exact equivalent to n scalar
  // nextUniform calls (uniform stream + order identical), (b) per-i
  // changes only the divisor, and (c) we use @stdlib's `ln` here — the
  // SAME primitive scalar randExponential uses — not native Math.log.
  // Math.log differs from @stdlib ln in the last ULP on ~1.6% of inputs,
  // which broke the bit-exact gate before this used stdlibLn.
  const lambda = params[0];
  const dest = out ?? new Float64Array(n);
  const r = rng.philoxNUniform(state, n, dest);
  for (let i = 0; i < n; i++) r.out[i] = -stdlibLn(1 - r.out[i]) / _p(lambda, i);
  return r;
}

function randNUniform(state: any, params: any, n: number, out?: Float64Array) {
  // params = [a, b]  (lo, hi); each scalar (static) or Float64Array(n)
  // (per-i). One uniform per draw.
  // Transform per stdlib uniform.js: x = b*u + (1-u)*a — numerically
  // stable as written (vs. naive (b-a)*u + a) and bit-exact equivalent
  // to the scalar-loop path. The a/b reads live INSIDE the loop now (via
  // _p) so the per-i column case works; for scalar params each iteration
  // reads the same value, so the bytes are unchanged.
  const a = params[0];
  const b = params[1];
  const dest = out ?? new Float64Array(n);
  const r = rng.philoxNUniform(state, n, dest);
  for (let i = 0; i < n; i++) {
    const u = r.out[i];
    r.out[i] = _p(b, i) * u + (1 - u) * _p(a, i);
  }
  return r;
}

function randNLogNormal(state: any, params: any, n: number, out?: Float64Array) {
  // params = [mu, sigma]; x = exp(mu + sigma * z), z = Φ⁻¹(u) ~ Normal(0,1).
  // Reuses the inverse-CDF Normal kernel then exp-in-place.
  const r = randNNormal(state, params, n, out);
  for (let i = 0; i < n; i++) r.out[i] = Math.exp(r.out[i]);
  return r;
}

// ContinuedPoisson log-density on x ≥ 0 (spec §09):
//
//   λ^x e^{-λ} / Γ(x+1)   for x ≥ 0
//
// §09's row gives the domain `reals` and the support `nonnegreals`, and §08
// "Variate domain and support" makes the domain "the set over which density
// evaluation is defined (returning 0 outside the support)" — restated as
// "Density formulas below specify the value on the support only; outside the
// support the density is zero". So x < 0 is −∞, not the formula's value.
//
// Unmasked, the formula returns a FINITE number for every non-integer x < 0 —
// measured at λ = 3: −4.121671087258755 at x = −0.5, −5.51 at x = −1.5 —
// where the spec value is −∞. So a `shapesys` aux term at a negative γ carried
// a finite log-density and nothing excluded that half-space. The negative
// INTEGERS came out right by accident: `gammaln` has a pole at each of them and
// returns +∞, which the subtraction turns into −∞.
//
// `x >= 0` is written as `!(x >= 0)` so a NaN variate is refused rather than
// falling through the comparison into the formula.
function _continuedPoissonLogpdf(x: number, rate: number): number {
  // A nan rate gives nan, also outside the support. A nan variate stays outside it.
  if (Number.isNaN(rate)) return NaN;
  if (!(x >= 0)) return -Infinity;
  // §09 permits rate=0. Use the density limit, avoiding 0 * log(0).
  if (rate === 0) return x === 0 ? 0 : -Infinity;
  // §08 admits rate = +inf (nonnegreals is [0, +inf]). The density is zero at
  // every count; the formula would give x * inf - inf = nan.
  if (rate === Infinity) return -Infinity;
  if (x < 64) return x * Math.log(rate) - rate - stdlibGammaln(x + 1);

  // Loader (2002), equation 7: subtract the deviance and Stirling correction,
  // not two terms of order x*log(x). Five Stirling terms at x>=16 have
  // absolute truncation error <1.1e-16 (DLMF 5.11.1 and 5.11(ii)).
  const inverse = 1 / x, inverse2 = inverse * inverse;
  const correction = inverse * (1 / 12 + inverse2 * (-1 / 360 + inverse2 * (
    1 / 1260 + inverse2 * (-1 / 1680 + inverse2 / 1188))));
  const difference = x - rate;
  const v = (difference / (0.5 * x + 0.5 * rate)) * 0.5;
  let deviance: number;
  if (Math.abs(v) < 0.1) {
    // The odd-power deviance series avoids cancellation at the mean.
    const v2 = v * v;
    let series = 1 / 17;
    for (let denominator = 15; denominator >= 3; denominator -= 2) {
      series = 1 / denominator + v2 * series;
    }
    deviance = difference * v + (2 * (x * v)) * v2 * series;
  } else {
    const ratio = rate / x;
    const logRatio = ratio > 0 ? -Math.log(ratio) : Math.log(x) - Math.log(rate);
    deviance = x * logRatio + (rate - x);
  }
  return -deviance - 0.5 * Math.log(x) - 0.5 * Math.log(2 * Math.PI) - correction;
}

/** §08's integer support with §09's shared, stable Poisson arithmetic. */
function logpmfPoisson(x: number, rate: number): number {
  if (Number.isNaN(x) || Number.isNaN(rate) || rate < 0) return NaN;
  if (!Number.isInteger(x) || x < 0) return -Infinity;
  return _continuedPoissonLogpdf(x, rate);
}

// ContinuedPoisson is density-only (spec §09): the continuous extension of
// Poisson to the reals is not a probability measure and has no generator, so
// every sampling entry point throws rather than returning a bogus draw.
function _continuedPoissonNonGenerative(): never {
  throw new Error('ContinuedPoisson is density-only (spec §09): the continuous '
    + 'Poisson extension is not a probability measure and has no sampler — '
    + 'rand/draw(ContinuedPoisson) is undefined.');
}

// =====================================================================
// Particle-physics probability laws (spec §09). The numeric samplers and
// analytical CDF/quantile helpers live in hep-sampling.ts. ContinuedPoisson
// remains non-generative because it is not a probability measure.
// Each `logpdf` is the spec's normalized density; normalizations are
// closed-form (verified against scipy / numerical quadrature to ≲1e-12).
// =====================================================================

const _SQRT_2 = Math.SQRT2;

const hep = require('./hep-sampling.ts');

function _hepSampler(draw: (u: () => number, ...params: number[]) => number): any {
  return { factory: (...args: any[]) => {
    const last = args[args.length - 1];
    const opts = last && typeof last === 'object' ? args.pop() : {};
    const uniform = _sharedPrng(opts);
    return args.length === 0 ? (...params: number[]) => draw(uniform, ...params)
      : () => draw(uniform, ...args);
  } };
}

function _hepCtor(logpdf: any, support: (p: number[]) => number[], center: (p: number[]) => number,
    scale: (p: number[]) => number, exactCdf?: (...args: number[]) => number): any {
  return function(...params: number[]) {
    return hep.analytical(logpdf, params, support(params), center(params), scale(params), exactCdf);
  };
}

// One-sided Crystal Ball log-density (left power-law tail). Normalization
// N = σ·(C + D): C the tail integral (needs n > 1), D the Gaussian-core
// integral. Matches scipy.stats.crystalball to ~1e-12.
function _crystalBallLogpdf(x: number, m0: number, sigma: number, alpha: number, n: number): number {
  return hep.crystalLogpdf(x, m0, sigma, alpha, n);
}

// Double-sided Crystal Ball: independent power-law tails on both sides,
// each with its own σ. Normalization sums the two tail integrals and the
// two half-Gaussian core integrals.
function _doubleSidedCrystalBallLogpdf(
  x: number, m0: number, sigmaL: number, sigmaR: number,
  alphaL: number, alphaR: number, nL: number, nR: number,
): number {
  return hep.doubleCrystalLogpdf(x, m0, sigmaL, sigmaR, alphaL, alphaR, nL, nR);
}

// ARGUS log-density on (0, m0), including zero and positive slopes. Under
// u=1-(x/m0)^2, M=(m0²/2)∫₀¹u^p exp(cu)du.
function _argusLogpdf(x: number, resonance: number, slope: number, power: number): number {
  return _argusLogpdf.factory(resonance, slope, power)(x);
}
_argusLogpdf.factory = (resonance: number, slope: number, power: number) => {
  const logM = 2 * Math.log(resonance) - Math.LN2 + hep.argusLogIntegral(slope, power);
  return (x: number) => {
    if (x <= 0 || x >= resonance) return -Infinity;
    const u = 1 - (x / resonance) ** 2;
    return Math.log(x) + power * Math.log(u) + slope * u - logM;
  };
};

// Relativistic Breit–Wigner log-density on x > 0. Normalization M is
// closed-form (spec §09): M = π√(m²+γ)/(2√2·m·Γ·γ), γ = √(m²(m²+Γ²)).
function _relativisticBreitWignerLogpdf(x: number, mean: number, width: number): number {
  if (x <= 0) return -Infinity;
  const m = mean, G = width;
  const gamma = Math.sqrt(m * m * (m * m + G * G));
  const logM = Math.log(Math.PI * Math.sqrt(m * m + gamma) / (2 * _SQRT_2 * m * G * gamma));
  return -Math.log((x * x - m * m) ** 2 + m * m * G * G) - logM;
}

// Split (bifurcated) normal log-density — already normalized.
function _bifurcatedNormalLogpdf(x: number, mean: number, sigmaL: number, sigmaR: number): number {
  const s = x < mean ? sigmaL : sigmaR;
  return 0.5 * Math.log(2 / Math.PI) - Math.log(sigmaL + sigmaR)
    - (x - mean) * (x - mean) / (2 * s * s);
}

// Landau density φ((x−x0)/xi)/xi. CERN G110 DENLAN rational approximation
// (Kölbig & Schorr), also used by ROOT's TMath::Landau. See the engine README
// and the §09 conformance tests for comparisons with the defining integral.
const _LANDAU_P1 = [0.4259894875, -0.1249762550, 0.03984243700, -0.006298287635, 0.001511162253];
const _LANDAU_Q1 = [1.0, -0.3388260629, 0.09594393323, -0.01608042283, 0.003778942063];
const _LANDAU_P2 = [0.1788541609, 0.1173957403, 0.01488850518, -0.001394989411, 0.0001283617211];
const _LANDAU_Q2 = [1.0, 0.7428795082, 0.3153932961, 0.06694219548, 0.008790609714];
const _LANDAU_P3 = [0.1788544503, 0.09359161662, 0.006325387654, 0.00006611667319, -0.000002031049101];
const _LANDAU_Q3 = [1.0, 0.6097809921, 0.2560616665, 0.04746722384, 0.006957301675];
const _LANDAU_P4 = [0.9874054407, 118.6723273, 849.2794360, -743.7792444, 427.0262186];
const _LANDAU_Q4 = [1.0, 106.8615961, 337.6496214, 2016.712389, 1597.063511];
const _LANDAU_P5 = [1.003675074, 167.5702434, 4789.711289, 21217.86767, -22324.94910];
const _LANDAU_Q5 = [1.0, 156.9424537, 3745.310488, 9834.698876, 66924.28357];
const _LANDAU_P6 = [1.000827619, 664.9143136, 62972.92665, 475554.6998, -5743609.109];
const _LANDAU_Q6 = [1.0, 651.4101098, 56974.73333, 165917.4725, -2815759.939];
const _LANDAU_A1 = [0.04166666667, -0.01996527778, 0.02709538966];
const _LANDAU_A2 = [-1.845568670, -4.284640743];

// Horner evaluation of degree-4 ratio p(t)/q(t) with the DENLAN coefficient
// layout (constant term first).
function _landauRatio(p: number[], q: number[], t: number): number {
  const num = p[0] + (p[1] + (p[2] + (p[3] + p[4] * t) * t) * t) * t;
  const den = q[0] + (q[1] + (q[2] + (q[3] + q[4] * t) * t) * t) * t;
  return num / den;
}

function _landauPdf(x: number, xi: number, x0: number): number {
  if (xi <= 0) return 0;
  const v = (x - x0) / xi;
  let den: number;
  if (v < -5.5) {
    const u = Math.exp(v + 1.0);
    if (u < 1e-10) return 0;
    den = 0.3989422803 * (Math.exp(-1 / u) / Math.sqrt(u))
      * (1 + (_LANDAU_A1[0] + (_LANDAU_A1[1] + _LANDAU_A1[2] * u) * u) * u);
  } else if (v < -1) {
    const u = Math.exp(-v - 1);
    den = Math.exp(-u) * Math.sqrt(u) * _landauRatio(_LANDAU_P1, _LANDAU_Q1, v);
  } else if (v < 1) {
    den = _landauRatio(_LANDAU_P2, _LANDAU_Q2, v);
  } else if (v < 5) {
    den = _landauRatio(_LANDAU_P3, _LANDAU_Q3, v);
  } else if (v < 12) {
    const u = 1 / v;
    den = u * u * _landauRatio(_LANDAU_P4, _LANDAU_Q4, u);
  } else if (v < 50) {
    const u = 1 / v;
    den = u * u * _landauRatio(_LANDAU_P5, _LANDAU_Q5, u);
  } else if (v < 300) {
    const u = 1 / v;
    den = u * u * _landauRatio(_LANDAU_P6, _LANDAU_Q6, u);
  } else {
    const u = 1 / (v - v * Math.log(v) / (v + 1));
    den = u * u * (1 + (_LANDAU_A2[0] + _LANDAU_A2[1] * u) * u);
  }
  return den / xi;
}

// Landau log-density: location-scale family over the standard Landau density,
// (1/s)φ((x−ℓ)/s). `loc`/`scale` are the location/scale arguments (the true mean
// and variance are undefined — heavy 1/x² tail), so `loc` is named for what it
// is, not `mean`. Spec §09.
function _landauLogpdf(x: number, loc: number, scale: number): number {
  const den = _landauPdf(x, scale, loc);
  return den > 0 ? Math.log(den) : -Infinity;
}

// Faddeeva function w(z) = e^{−z²}·erfc(−iz), real part only, for z in the
// upper half-plane (Im z > 0 — always true for a Voigt argument with Γ,σ > 0).
// Weideman (1994) rational approximation; coefficients precomputed for N=32
// (max |Re error| vs scipy.wofz ≈ 2.4e-14 over the relevant region).
const _FADDEEVA_L = 4.756828460010884;
const _FADDEEVA_A = [
  -1.3031797863050087e-12, 3.741077554722698e-12, 8.03033538228436e-12,
  -2.154353731437607e-11, -5.5442356114348654e-11, 1.1658254682023323e-10,
  4.153742716146919e-10, -5.231021437249246e-10, -3.208015140788758e-09,
  8.124888965682105e-10, 2.3797556759384297e-08, 2.2930439119439287e-08,
  -1.4813078912439695e-07, -4.1840763705308403e-07, 4.255833137922926e-07,
  4.401531731590925e-06, 6.821031944024978e-06, -2.1409619201869843e-05,
  -0.00013075449254623973, -0.00024532980270020207, 0.00039259136070070517,
  0.004519541105349235, 0.019006155784845408, 0.05730440352983719,
  0.1406071622689377, 0.29544451071508726, 0.5460139720639342,
  0.9019254893648, 1.345544169234545, 1.8256696296324815,
  2.2635372999002676, 2.5722534081245696,
];

function _faddeevaWRe(zr: number, zi: number): number {
  const L = _FADDEEVA_L;
  // L + i·z  and  L − i·z  (with i·z = −zi + i·zr).
  const numR = L - zi, numI = zr;     // L + i z
  const denR = L + zi, denI = -zr;    // L − i z
  const denMag = denR * denR + denI * denI;
  // Z = (L + i z)/(L − i z)
  const Zr = (numR * denR + numI * denI) / denMag;
  const Zi = (numI * denR - numR * denI) / denMag;
  // p = polyval(A, Z) — A[0] highest degree, Horner.
  let pr = _FADDEEVA_A[0], pi = 0;
  for (let k = 1; k < _FADDEEVA_A.length; k++) {
    const nr = pr * Zr - pi * Zi + _FADDEEVA_A[k];
    const ni = pr * Zi + pi * Zr;
    pr = nr; pi = ni;
  }
  // (L − i z)²
  const sqR = denR * denR - denI * denI, sqI = 2 * denR * denI;
  const sqMag = sqR * sqR + sqI * sqI;
  // 2p/(L − i z)²  (real part)
  const t1r = (2 * pr * sqR + 2 * pi * sqI) / sqMag;
  // (1/√π)/(L − i z)  (real part)
  const c = 1 / Math.sqrt(Math.PI);
  const t2r = c * denR / denMag;
  return t1r + t2r;
}

// Voigt profile log-density: Re(w((x−μ+iΓ/2)/(σ√2)))/(σ√(2π)). Already
// normalized (the Faddeeva form is the pdf). Matches scipy.special.voigt_profile.
function _voigtianLogpdf(x: number, mean: number, width: number, sigma: number): number {
  const denom = sigma * _SQRT_2;
  const zr = (x - mean) / denom;
  const zi = (width / 2) / denom;
  const val = _faddeevaWRe(zr, zi) / (sigma * Math.sqrt(2 * Math.PI));
  return Math.log(val);
}

const REGISTRY = {
  Normal: {
    params:   ['mu', 'sigma'],
    aliases:  {},
    discrete: false,
    Ctor:     NormalCtor,
    randFn:   randNormal,
    // Explicit batched path: x = mu + sigma·Φ⁻¹(u), one uniform per draw.
    // Bit-exact equivalent to the scalar randFn under the same initial
    // Philox state — both consume the same uniform stream (philoxNUniform
    // contract) and apply the same `_probit`, exactly as Exponential does
    // with its shared `ln`.
    randNFn:  randNNormal,
    logpdfFn: logpdfNormal,
    // §08: a compiled numeric cell has no Value parameters to unpack.
    // Keep domain diagnostics and infinite observations on the registry path.
    normalLogConstant,
    numericLogpdf(x: number, mu: number, sigma: number): number {
      return sigma > 0 && Number.isFinite(sigma) && Number.isFinite(mu) && Number.isFinite(x)
        ? logpdfNormal(x, mu, sigma) : REGISTRY.Normal.logpdfFn(x, mu, sigma);
    },
    // For quadrature x + dx is an unevaluated sum. Subtract the location
    // before adding the rounding residual, which may span several sigmas.
    logpdfOffset: (x: number, dx: number, q: any) => Number.isFinite(x - q.mu)
      ? logpdfNormal((x - q.mu) + dx, 0, q.sigma) : logpdfNormal(x, q.mu, q.sigma),
  },
  Exponential: {
    params:   ['rate'],
    aliases:  {},
    discrete: false,
    Ctor:     ExponentialCtor,
    randFn:   randExponential,
    // Explicit batched path: -ln(1-u)/lambda, one uniform per draw.
    // Bit-exact equivalent to scalar randExponential under the same
    // initial Philox state (philoxNUniform contract guarantees this).
    randNFn:  randNExponential,
    logpdfFn: logpdfExponential,
  },
  Uniform: {
    params:   ['support'],
    aliases:  {},
    discrete: false,
    Ctor:     Uniform,
    randFn:   randUniform,
    // Explicit batched path: b*u + (1-u)*a (stdlib's stable form).
    // Bit-exact equivalent to scalar randUniform.
    randNFn:  randNUniform,
    logpdfFn: logpdfUniform,
    customResolveParams: function (measureIR: any, env: any) {
      const kwargs = measureIR.kwargs || {};
      const positional = measureIR.args || [];
      const supportIR = ('support' in kwargs) ? kwargs.support
                      : (positional.length > 0 ? positional[0] : null);
      if (!supportIR) {
        throw new Error('sampler: Uniform missing support argument');
      }
      const [lo, hi] = regionBoundsFromIR(supportIR, env);
      if (!Number.isFinite(lo) || !Number.isFinite(hi)) {
        throw new Error('sampler: Uniform requires a bounded support, got ['
          + lo + ', ' + hi + ']');
      }
      return [lo, hi];
    },
  },
  Logistic: {
    params:   ['mu', 's'],
    aliases:  {},
    discrete: false,
    Ctor:     LogisticCtor,
    randFn:   randLogistic,
    logpdfFn: logpdfLogistic,
    logpdfOffset: (x: number, dx: number, q: any) => logpdfLogistic((x - q.mu) + dx, 0, q.s),
  },
  Weibull: {
    params:   ['shape', 'scale'],
    aliases:  {},
    discrete: false,
    Ctor:     WeibullCtor,
    randFn:   randWeibull,
    logpdfFn: logpdfWeibull,
    logpdfOffset: (x: number, dx: number, q: any) => logpdfWeibull(x, q.shape, q.scale, dx),
  },
  Rayleigh: {
    params:   ['scale'],
    aliases:  {},
    discrete: false,
    Ctor:     RayleighCtor,
    randFn:   randRayleigh,
    logpdfFn: logpdfRayleigh,
  },
  Pareto: {
    params:   ['shape', 'scale'],
    aliases:  {},
    discrete: false,
    Ctor:     ParetoCtor,
    randFn:   randPareto,
    logpdfFn: logpdfPareto,
  },
  LogNormal: {
    params:   ['mu', 'sigma'],
    aliases:  {},
    discrete: false,
    Ctor:     LogNormalCtor,
    randFn:   randLogNormal,
    // Explicit batched path: exp(mu + sigma·Φ⁻¹(u)). Bit-exact equivalent
    // to the scalar randFn — inherits Normal's shared-uniform, shared-Φ⁻¹
    // guarantee, then exponentiates in place.
    randNFn:  randNLogNormal,
    logpdfFn: logpdfLogNormal,
    logpdfOffset: (x: number, dx: number, q: any) => {
      const t = Math.log(x), dt = Math.log1p(dx/x);
      return logpdfNormal((t - q.mu) + dt, 0, q.sigma) - (t + dt);
    },
  },
  Beta: {
    params:   ['alpha', 'beta'],
    aliases:  {},
    discrete: false,
    Ctor:     Beta,
    randFn:   randBetaFixed,
    logpdfFn: logpdfBeta,
    // Reflection puts the distance to the closer boundary in the first
    // argument, even when the rounded abscissa is exactly one.
    logpdfOffset: (x: number, dx: number, q: any) => x > 0.5
      ? logpdfBeta((1 - x) - dx, q.beta, q.alpha) : logpdfBeta(x + dx, q.alpha, q.beta),
  },
  Gamma: {
    params:   ['shape', 'rate'],
    aliases:  {},
    discrete: false,
    Ctor:     GammaCtor,
    randFn:   randGamma,
    logpdfFn: logpdfGamma,
  },
  Cauchy: {
    params:   ['location', 'scale'],
    aliases:  {},
    discrete: false,
    Ctor:     CauchyCtor,
    randFn:   randCauchy,
    logpdfFn: logpdfCauchy,
    logpdfOffset: (x: number, dx: number, q: any) => logpdfCauchy((x - q.location) + dx, 0, q.scale),
  },
  StudentT: {
    params:   ['nu'],
    aliases:  {},
    discrete: false,
    Ctor:     StudentTCtor,
    randFn:   randStudentT,
    logpdfFn: logpdfStudentT,
  },
  Bernoulli: {
    params:   ['p'],
    aliases:  {},
    discrete: true,
    Ctor:     Bernoulli,
    randFn:   randBernoulli,
    logpdfFn: logpmfBernoulli,
    numericLogpdf(x: number, p: number): number {
      return Number.isFinite(x) && p >= 0 && p <= 1
        ? logpmfBernoulli(x, p) : REGISTRY.Bernoulli.logpdfFn(x, p);
    },
  },
  Binomial: {
    params:   ['n', 'p'],
    aliases:  {},
    discrete: true,
    Ctor:     Binomial,
    randFn:   randBinomial,
    logpdfFn: logpmfBinomial,
    numericLogpdf(x: number, n: number, p: number): number {
      return Number.isFinite(x) && Number.isInteger(n) && n > 0 && p >= 0 && p <= 1
        ? logpmfBinomial(x, n, p) : REGISTRY.Binomial.logpdfFn(x, n, p);
    },
  },
  GeneralizedNormal: {
    params:   ['mean', 'alpha', 'beta'],
    aliases:  {},
    discrete: false,
    Ctor:     GeneralizedNormalCtor,
    randFn:   randGeneralizedNormal,
    logpdfFn: logpdfGeneralizedNormal,
    logpdfOffset: (x: number, dx: number, q: any) => logpdfGeneralizedNormal((x - q.mean) + dx, 0, q.alpha, q.beta),
  },
  InverseGamma: {
    params:   ['shape', 'scale'],
    aliases:  {},
    discrete: false,
    Ctor:     InverseGammaCtor,
    randFn:   randInverseGamma,
    logpdfFn: logpdfInverseGamma,
  },
  ChiSquared: {
    params:   ['k'],
    aliases:  {},
    discrete: false,
    Ctor:     ChiSquaredCtor,
    randFn:   randChiSquared,
    logpdfFn: logpdfChiSquared,
  },
  VonMises: {
    params:   ['mu', 'kappa'],
    aliases:  {},
    discrete: false,
    Ctor:     VonMisesCtor,
    randFn:   randVonMises,
    logpdfFn: logpdfVonMises,
    logpdfOffset: (x: number, dx: number, q: any) => logpdfVonMises((x - q.mu) + dx, 0, q.kappa),
  },
  Laplace: {
    params:   ['location', 'scale'],
    aliases:  {},
    discrete: false,
    Ctor:     LaplaceCtor,
    randFn:   randLaplace,
    logpdfFn: logpdfLaplace,
    logpdfOffset: (x: number, dx: number, q: any) => logpdfLaplace((x - q.location) + dx, 0, q.scale),
  },
  Geometric: {
    params:   ['p'],
    aliases:  {},
    discrete: true,
    Ctor:     GeometricCtor,
    randFn:   randGeometric,
    logpdfFn: logpdfGeometric,
  },
  NegativeBinomial: {
    params:   ['alpha', 'beta'],
    aliases:  {},
    discrete: true,
    Ctor:     NegativeBinomialCtor,
    randFn:   randNegativeBinomial,
    logpdfFn: logpdfNegativeBinomial,
  },
  NegativeBinomial2: {
    params:   ['mu', 'psi'],
    aliases:  {},
    discrete: true,
    Ctor:     NegativeBinomial2Ctor,
    randFn:   randNegativeBinomial2,
    logpdfFn: logpdfNegativeBinomial2,
  },
  Categorical: {
    params:   ['p'],
    aliases:  {},
    discrete: true,
    Ctor:     CategoricalCtor,
    randFn:   randCategorical,
    logpdfFn: logpdfCategorical,
  },
  Categorical0: {
    params:   ['p'],
    aliases:  {},
    discrete: true,
    Ctor:     Categorical0Ctor,
    randFn:   randCategorical0,
    logpdfFn: logpdfCategorical0,
  },
  Poisson: {
    params:   ['rate'],
    aliases:  {},
    discrete: true,
    Ctor:     PoissonCtor,
    randFn:   randPoisson,
    logpdfFn: logpmfPoisson,
  },
  ContinuedPoisson: {
    params:   PARTICLE_PHYSICS_PARAMS.ContinuedPoisson,
    aliases:  {},
    discrete: false,
    // Density-only: no sampler, so exempt from the REGISTRY ⊆
    // SAMPLEABLE_DISTRIBUTIONS invariant (it is deliberately absent there).
    densityOnly: true,
    // Density-only (spec §09): logpdf(x; rate) = x·ln(rate) − rate − ln Γ(x+1)
    // for x ≥ 0, the continuous extension that agrees with Poisson's logpmf on
    // non-negative integer x. Not normalized, not generative — the sampler
    // stubs throw (see above).
    Ctor:     _continuedPoissonNonGenerative,
    randFn:   { factory: _continuedPoissonNonGenerative },
    logpdfFn: _continuedPoissonLogpdf,
  },
  CrystalBall: {
    params:   PARTICLE_PHYSICS_PARAMS.CrystalBall,
    aliases:  {},
    discrete: false,
    Ctor:     _hepCtor(_crystalBallLogpdf, () => [-Infinity, Infinity], p => p[0], p => p[1], hep.crystalCdf),
    randFn:   _hepSampler(hep.crystalBall),
    logpdfFn: _crystalBallLogpdf,
  },
  DoubleSidedCrystalBall: {
    params:   PARTICLE_PHYSICS_PARAMS.DoubleSidedCrystalBall,
    aliases:  {},
    discrete: false,
    Ctor:     _hepCtor(_doubleSidedCrystalBallLogpdf, () => [-Infinity, Infinity], p => p[0], p => Math.max(p[1], p[2]), hep.doubleCrystalCdf),
    randFn:   _hepSampler(hep.doubleCrystalBall),
    logpdfFn: _doubleSidedCrystalBallLogpdf,
  },
  Argus: {
    params:   PARTICLE_PHYSICS_PARAMS.Argus,
    aliases:  {},
    discrete: false,
    Ctor:     _hepCtor(_argusLogpdf, p => [0, p[0]], p => p[0] / 2, p => p[0]),
    randFn:   _hepSampler(hep.argus),
    logpdfFn: _argusLogpdf,
  },
  RelativisticBreitWigner: {
    params:   PARTICLE_PHYSICS_PARAMS.RelativisticBreitWigner,
    aliases:  {},
    discrete: false,
    Ctor:     _hepCtor(_relativisticBreitWignerLogpdf, () => [0, Infinity], p => p[0], p => p[1], hep.breitWignerCdf),
    randFn:   _hepSampler(hep.breitWigner),
    logpdfFn: _relativisticBreitWignerLogpdf,
  },
  Voigtian: {
    params:   PARTICLE_PHYSICS_PARAMS.Voigtian,
    aliases:  {},
    discrete: false,
    Ctor:     _hepCtor(_voigtianLogpdf, () => [-Infinity, Infinity], p => p[0], p => Math.max(p[1], p[2])),
    randFn:   _hepSampler(hep.voigtian),
    logpdfFn: _voigtianLogpdf,
  },
  Landau: {
    params:   PARTICLE_PHYSICS_PARAMS.Landau,
    aliases:  {},
    discrete: false,
    Ctor:     _hepCtor(_landauLogpdf, () => [-Infinity, Infinity], p => p[0], p => p[1]),
    randFn:   _hepSampler(hep.landau),
    logpdfFn: _landauLogpdf,
  },
  BifurcatedNormal: {
    params:   PARTICLE_PHYSICS_PARAMS.BifurcatedNormal,
    aliases:  {},
    discrete: false,
    Ctor:     _hepCtor(_bifurcatedNormalLogpdf, () => [-Infinity, Infinity], p => p[0], p => Math.max(p[1], p[2]), hep.bifurcatedCdf),
    randFn:   _hepSampler(hep.bifurcated),
    logpdfFn: _bifurcatedNormalLogpdf,
  },
  Dirac: {
    params:   ['value'],
    aliases:  {},
    discrete: false,
    Ctor:     DiracCtor,
    randFn:   randDirac,
    logpdfFn: logpdfDirac,
  },
};

// §08/§09: every consumer of a kernel's numeric parameters reaches them through
// these entry functions, so one wrapper per entry checks each parameter against
// its declared value set (`param-domains.ts`). A density or sampler outside the
// set raises instead of returning NaN or a plausible number. A prepared
// `logpdfFn.factory` checks once per parameter tuple.
function _installParamChecks(registry: Record<string, any>) {
  for (const [kernel, entry] of Object.entries(registry)) {
    if (!paramDomains.hasDeclaredSets(kernel)) continue;
    const names: string[] = entry.params;
    const check = (params: any[]) => {
      let numeric = params;
      // §07 scalar results (dot products, determinants, etc.) may retain a
      // rank-zero Value internally. Numeric kernel routines need its number.
      // Keep collections whole: only explicit broadcast iterates their axes.
      for (let i = 0; i < params.length; i++) {
        const value = params[i];
        if (valueLib.isValue(value) && value.shape.length === 0 && !value.im) {
          if (numeric === params) numeric = params.slice();
          numeric[i] = valueLib.asScalar(value);
        }
      }
      paramDomains.checkParams(kernel, names, numeric);
      return numeric;
    };
    const logpdf = entry.logpdfFn;
    const checkedLogpdf: any = function (x: any, ...params: any[]) {
      return logpdf(x, ...check(params));
    };
    if (typeof logpdf.factory === 'function') {
      checkedLogpdf.factory = (...params: any[]) => {
        return logpdf.factory(...check(params));
      };
    }
    entry.logpdfFn = checkedLogpdf;
    const Ctor = entry.Ctor;
    const CheckedCtor: any = function (this: any, ...params: any[]) {
      return new Ctor(...check(params));
    };
    CheckedCtor.prototype = Ctor.prototype;
    entry.Ctor = CheckedCtor;
    const randFn = entry.randFn;
    if (randFn && typeof randFn.factory === 'function') {
      // stdlib marks `factory` read-only, so the checked one is defined, not assigned.
      const checkedRand: any = Object.create(randFn);
      Object.defineProperty(checkedRand, 'factory', { value: (...args: any[]) => {
        const last = args[args.length - 1];
        const options = last && typeof last === 'object' && !Array.isArray(last)
          && !valueLib.isValue(last) && last.BYTES_PER_ELEMENT === undefined;
        const params = options ? args.slice(0, -1) : args;
        if (params.length === 0) {
          // A parametric sampler takes its parameters at each draw.
          const draw = randFn.factory(...args);
          return (...drawParams: any[]) => {
            return draw(...check(drawParams));
          };
        }
        const numeric = check(params);
        return options ? randFn.factory(...numeric, last) : randFn.factory(...numeric);
      }, writable: true, configurable: true, enumerable: true });
      entry.randFn = checkedRand;
    }
    const randN = entry.randNFn;
    if (typeof randN === 'function') {
      entry.randNFn = (state: any, params: any[], n: number, out?: Float64Array) => {
        return randN(state, check(params), n, out);
      };
    }
  }
}
_installParamChecks(REGISTRY);

// §03 "Note on infinities": `reals` admits `inf` and `-inf` as legal values,
// but "the reference measure is the ordinary Lebesgue measure on the
// finite-real part; the points ±∞ carry zero Lebesgue mass". So `±inf` lies
// outside the support of every univariate density, the density tends to 0
// there, and the log-density is `-inf`. A formula such as
// `(k - 1) log(x) - (x / lambda)^k` gives the IEEE artifact `inf - inf = NaN`
// instead. NaN stays NaN. A Dirac atom may itself be infinite, so it keeps its
// own rule.
function _infiniteScoresZero(x: any): boolean {
  return x === Infinity || x === -Infinity;
}
function _installInfiniteVariateRule(registry: any) {
  for (const [name, entry] of Object.entries(registry) as Array<[string, any]>) {
    const logpdf = entry.logpdfFn;
    if (name === 'Dirac' || typeof logpdf !== 'function') continue;
    const guarded: any = (x: any, ...params: any[]) =>
      _infiniteScoresZero(x) ? -Infinity : logpdf(x, ...params);
    if (typeof logpdf.factory === 'function') {
      guarded.factory = (...params: any[]) => {
        const prepared = logpdf.factory(...params);
        return (x: any) => (_infiniteScoresZero(x) ? -Infinity : prepared(x));
      };
    }
    entry.logpdfFn = guarded;
  }
}
_installInfiniteVariateRule(REGISTRY);

// =====================================================================
// Dispatch helpers
// =====================================================================

function isKnownDistribution(name: any) {
  return Object.prototype.hasOwnProperty.call(REGISTRY, name);
}

function listDistributions() {
  return Object.keys(REGISTRY);
}

// Every name a call may legally bind: the declared parameters plus their
// aliases. §04's name rule is symmetric — "A call with field or column names
// that do not match the callable's argument names is a static error" — so the
// recognition point and the post-splat resolver share one definition of the
// set and one error message. Keeping them separate is how the gaps arose: the
// batched resolver missed the check the scalar one had, and every marginal path
// missed it entirely.
//
// Memoised per entry: `lookupDistribution` runs on every recognised call, and
// the set depends only on the registry row, which is immutable after load.
//
// The alias branch mirrors both resolvers' own `entry.aliases[p]` lookup and so
// assumes one alternate name per parameter; an array-valued alias map would
// land in the set as an array and match nothing. Every registry `aliases` is
// `{}` today (see the header: "empty for v1"), so the branch is unreachable and
// the shape question is moot until a v2 entry declares one.
const _bindableCache = new WeakMap<object, Set<string>>();
function _bindableParamNames(entry: any): Set<string> {
  const hit = _bindableCache.get(entry);
  if (hit) return hit;
  const bindable = new Set<string>();
  for (const p of entry.params) {
    bindable.add(p);
    if (entry.aliases[p]) bindable.add(entry.aliases[p]);
  }
  _bindableCache.set(entry, bindable);
  return bindable;
}

function _surplusNameError(op: string, surplus: string[], entry: any) {
  return new Error(
    `sampler: '${op}' has no parameter `
    + surplus.map((k) => `'${k}'`).join(', ')
    + ` (parameters: ${entry.params.join(', ')})`
  );
}

// The valid hot path needs no key/filter arrays. Preserve own-key order for
// the error, allocating its list only when a surplus parameter exists.
function _checkParamNames(op: string, kwargs: any, entry: any): void {
  const bindable = _bindableParamNames(entry);
  let surplus: string[] | undefined;
  for (const k in kwargs) {
    if (Object.prototype.hasOwnProperty.call(kwargs, k) && !bindable.has(k)) {
      if (!surplus) surplus = [];
      surplus.push(k);
    }
  }
  if (surplus) throw _surplusNameError(op, surplus, entry);
}

function lookupDistribution(measureIR: any) {
  if (!measureIR || measureIR.kind !== 'call') {
    throw new Error(
      `sampler: expected a measure call IR, got kind=${measureIR?.kind}`
    );
  }
  const name = measureIR.op;
  const entry = (REGISTRY as any)[name];
  if (!entry) {
    throw new Error(
      `sampler: '${name}' is not a known distribution (or not yet implemented). ` +
      `Known: ${listDistributions().join(', ')}`
    );
  }
  // §04's name rule, checked where a distribution call is first RECOGNISED —
  // before any consumer reads a parameter by name. The two resolvers are not
  // the only such consumer: the shared-ancestor marginal paths
  // (`linear-gaussian._distParamIR`, and density.ts's broadcast parameter
  // resolution) read `mu`/`sigma`/`p`/`n` straight out of `kwargs` and never
  // resolve the full list, so a surplus name was silently ignored there —
  // `logdensityof(Normal(mu = t, sigma = 0.2, zz = 9.0), 1.1)` returned the
  // valid part's answer, and #134's chain joint and enumerated mixture
  // inherited the same blindness. Every one of those paths reaches its
  // parameters through this function, so one check here covers them all.
  //
  // Only the KEYWORD spelling is visible here: a splatted `Dist(record(...))`
  // still has empty `kwargs` at recognition time, so `resolveParams` keeps its
  // own post-splat check.
  if (measureIR.kwargs) {
    _checkParamNames(name, measureIR.kwargs, entry);
  }
  return entry;
}

// resolveParams + regionBoundsFromIR both need the deterministic
// value evaluator. The evaluator lives in sampler.ts (which also
// holds ARITH_OPS, evaluateCall, complex helpers, linalg, ...). The
// Load it after registry initialization. Retain the module, not the
// parameter values, so the atom loop avoids a module lookup per draw.
let evaluator: any;
function samplerEvaluator() {
  return evaluator ??= require('./sampler.ts');
}

function resolveParams(measureIR: any, entry: any, env: any) {
  if (typeof entry.customResolveParams === 'function') {
    return entry.customResolveParams(measureIR, env);
  }
  const { evaluateExpr } = samplerEvaluator();
  let kwargs = measureIR.kwargs || {};
  let positional = measureIR.args || [];

  // §04: ordinary unary constructors consume the argument whole, regardless
  // of its domain. Only multi-input constructors splat named fields/columns.
  if (entry.params.length !== 1 && positional.length === 1 && Object.keys(kwargs).length === 0) {
    const a0 = positional[0];
    if (a0 && a0.kind === 'call' && (a0.op === 'record' || a0.op === 'table')
        && Array.isArray(a0.fields)) {
      const byName: Record<string, any> = Object.create(null);
      for (const f of a0.fields) byName[f.name] = f.value;
      kwargs = byName;
      positional = [];
    }
  }

  // §04's name rule runs in BOTH directions. The per-parameter loop below
  // reads OUT of `kwargs`, so it only catches a parameter with nothing bound
  // to it. A SURPLUS name is invisible to it — `Normal(record(mu = 1.1,
  // sigma = 0.2, zz = 9.0))` scored as though `zz` had not been written.
  //
  // This check exists IN ADDITION to `lookupDistribution`'s because it runs
  // AFTER the splat: a `Dist(record(...))` call carries empty `kwargs` at
  // recognition time, so the record spelling is only checkable here.
  _checkParamNames(measureIR.op, kwargs, entry);

  const out: any[] = [];
  for (let i = 0; i < entry.params.length; i++) {
    const paramName = entry.params[i];
    let exprIR;
    if (paramName in kwargs) {
      exprIR = kwargs[paramName];
    } else if (entry.aliases[paramName] && entry.aliases[paramName] in kwargs) {
      exprIR = kwargs[entry.aliases[paramName]];
    } else if (i < positional.length) {
      exprIR = positional[i];
    } else {
      throw new Error(
        `sampler: '${measureIR.op}' missing parameter '${paramName}'`
      );
    }
    const value = evaluateExpr(exprIR, env);
    if (measureIR.op !== 'Dirac') {
      const sampler = samplerEvaluator();
      if (sampler.isRecordOperand(value)) {
        sampler.refuseRecordOperand(measureIR.op, `parameter "${paramName}"`, value, measureIR.loc);
      }
    }
    out.push(value);
  }
  return out;
}

function regionBoundsFromIR(ir: any, env: any) {
  if (!ir) throw new Error('regionBoundsFromIR: missing IR');
  const { evaluateExpr } = samplerEvaluator();
  // Recognised region shapes live in transforms.regionBounds (shared with the
  // MCMC constraining transform); endpoints evaluate in the sampler's env.
  const bounds = transforms.regionBounds(ir, (a: any) => evaluateExpr(a, env));
  if (!bounds && (ir.kind === 'ref' || ir.kind === 'lit')) {
    // FlatPDL kernel-input records carry hoisted or evaluated set values.
    const support = evaluateExpr(ir, env);
    if (support?.kind === 'interval') return [support.a, support.b];
  }
  if (!bounds) {
    throw new Error('regionBoundsFromIR: unsupported region shape (kind='
      + ir.kind + (ir.op ? ', op=' + ir.op : '') + ')');
  }
  return bounds;
}

// True iff `measureIR` is a registry distribution that has an explicit
// batched kernel (randNFn). The worker's per-i materialisation path uses
// this to dispatch: randNFn dists fold onto the single batched leaf math
// (makeBulkSampler perI mode); everything else keeps the per-draw scalar
// sampler. Never throws — a non-call / unknown op is simply not a
// randNFn dist.
function hasRandNFn(measureIR: any) {
  if (!measureIR || measureIR.kind !== 'call') return false;
  const entry = (REGISTRY as any)[measureIR.op];
  return !!entry && typeof entry.randNFn === 'function';
}

// Normalise one evaluateExprN result into a randNFn param column:
//   number / boolean       → a scalar (atom-independent stride-0 read)
//   Float64Array(count)    → a per-atom column
//   Value shape=[count]    → its .data (atom-batched scalar)
//   anything else          → null (signal: cannot batch-resolve, the
//                            caller should fall back to the scalar path)
//
// A vector-atom result (Value shape=[count, k]) is NOT a hard error: it
// falls back like everything else. The per-draw scalar path (the canonical
// handler — e.g. a nested-chain param that batch-evaluates to a per-atom
// vector but resolves to a scalar per atom) takes over, and if a parameter
// is genuinely a vector into a scalar distribution it fails loud THERE, at
// the same site it always has. Falling back is never silently wrong;
// throwing on this hot dispatch would regress paths the scalar sampler
// handles correctly.
function _normalizeParamColumn(result: any, count: number, op: string): any {
  if (typeof result === 'number') return result;
  if (typeof result === 'boolean') return +result;
  if (result && result.BYTES_PER_ELEMENT !== undefined && result.length === count) {
    return result;   // Float64Array(count) — per-atom scalar column
  }
  if (result && Array.isArray(result.shape) && result.data
      && result.data.BYTES_PER_ELEMENT !== undefined
      && result.shape.length === 1 && result.shape[0] === count
      && result.data.length === count) {
    return result.data;   // atom-batched scalar
  }
  return null;   // scalar-incompatible (vector-atom / unexpected) — fall back
}

function _columnAllFinite(col: any): boolean {
  if (typeof col === 'number') return Number.isFinite(col);
  for (let i = 0; i < col.length; i++) if (!Number.isFinite(col[i])) return false;
  return true;
}

// Per-i parameter resolution — the per-atom analogue of resolveParams.
// Each declared parameter expression is evaluated OVER THE BATCH via
// evaluateExprN, yielding a column that is either a plain number (the
// parameter is atom-independent, read as a stride-0 broadcast) or a
// Float64Array(count) (the parameter varies per atom, e.g. it references
// an upstream draw). Single-sources the kwargs>aliases>positional
// precedence and the Uniform custom-support handling with resolveParams,
// so the per-i caller never re-derives them.
//
// Returns null — a "cannot batch-resolve, fall back" SIGNAL, not an error
// — when a parameter can't be resolved as a scalar/column: a Uniform
// whose support is not interval(lo, hi), a non-finite Uniform bound, or
// any unexpected result shape. The caller (makeBulkSampler perI mode)
// turns null into { unhandled: true } and the worker keeps its per-draw
// scalar fallback (which reproduces the canonical error path for genuinely
// invalid params, and correctly handles cases like nested-chain params
// that batch-evaluate to a vector-atom but resolve to a scalar per atom).
// resolveParamsN never throws for a scalar-incompatible column — it falls
// back, so it can't regress a path the scalar sampler handles.
function resolveParamsN(
  measureIR: any, entry: any, refArrays: any, count: number, baseEnv: any,
) {
  const { evaluateExprN } = samplerEvaluator();
  const kwargs = measureIR.kwargs || {};
  const positional = measureIR.args || [];

  // Custom-resolve dists (Uniform): only the interval(lo, hi) support
  // shape can be batch-resolved; const-region / ref-region supports fall
  // back. Mirrors customResolveParams' kwargs.support|positional[0] pick.
  if (typeof entry.customResolveParams === 'function') {
    const supportIR = require('./let-view.ts').topOf(('support' in kwargs) ? kwargs.support
                    : (positional.length > 0 ? positional[0] : null));
    if (!supportIR || supportIR.kind !== 'call' || supportIR.op !== 'interval'
        || !Array.isArray(supportIR.args) || supportIR.args.length !== 2) {
      return null;   // non-interval support — fall back to the scalar path
    }
    const lo = _normalizeParamColumn(
      evaluateExprN(supportIR.args[0], refArrays, count, baseEnv), count, measureIR.op);
    const hi = _normalizeParamColumn(
      evaluateExprN(supportIR.args[1], refArrays, count, baseEnv), count, measureIR.op);
    if (lo === null || hi === null) return null;
    // Bounded support required (matches customResolveParams' finiteness
    // guard); a non-finite bound falls back so the scalar path raises the
    // canonical "requires a bounded support" error.
    if (!_columnAllFinite(lo) || !_columnAllFinite(hi)) return null;
    return [lo, hi];
  }

  // No surplus-name check here. Every call site obtains `entry` from
  // `lookupDistribution(measureIR)` on this same IR immediately beforehand, so
  // a surplus keyword has already thrown by the time this runs; a check here
  // would be unreachable. The invariant is load-bearing — a future caller that
  // resolves params without recognising the call first would reopen the gap
  // this resolver had, where `Normal(mu = t, sigma = 0.2, zz = 9.0)` drew the
  // same 4096 atoms as the spelling without `zz`.

  // Generic: iterate declared params with resolveParams' precedence.
  const out: any[] = [];
  for (let i = 0; i < entry.params.length; i++) {
    const paramName = entry.params[i];
    let exprIR;
    if (paramName in kwargs) {
      exprIR = kwargs[paramName];
    } else if (entry.aliases[paramName] && entry.aliases[paramName] in kwargs) {
      exprIR = kwargs[entry.aliases[paramName]];
    } else if (i < positional.length) {
      exprIR = positional[i];
    } else {
      throw new Error(
        `sampler: '${measureIR.op}' missing parameter '${paramName}'`
      );
    }
    const col = _normalizeParamColumn(
      evaluateExprN(exprIR, refArrays, count, baseEnv), count, measureIR.op);
    if (col === null) return null;
    out.push(col);
  }
  return out;
}

// =====================================================================
// Philox PRNG adapter — bridges pure-functional Philox to stdlib's
// stateful `opts.prng` callback contract.
// =====================================================================

function makePhiloxPrngAdapter(initialState: any) {
  let state = initialState;
  function prng() {
    const [u, next] = rng.nextUniform(state);
    state = next;
    return u;
  }
  prng.getState = () => state;
  prng._setState = (s: any) => { state = s; };
  return prng;
}

// =====================================================================
// Bulk-uniform PRNG adapter (commit 3, hybrid Option C).
//
// Pre-fills a Float64Array of `N * factor` uniforms via the bit-exact
// `rng.philoxNUniform` bulk path, then serves them via a per-call .prng
// closure that simply pops the buffer at i++. When the buffer drains
// (rejection-method dists consume variable uniforms per draw and may
// exhaust the pre-fill estimate), the adapter transparently refills
// from `rng.philoxNUniform` at the current state — bit-exact equivalent
// to a sequence of scalar `nextUniform` calls, so any stdlib transform
// closure built on top of this adapter produces samples identical to
// the scalar-loop path (no stream-byte drift for the bulk-adapter case).
//
// `factor` is the over-sampling multiple. 1 is tight (only safe for
// known-1U-per-draw dists); 4 is the audit's recommended default and
// matches the typical worst case for ziggurat-style rejection samplers.
// The cost of over-sampling is small: each extra uniform is ~one
// Float64 read + one cipher amortization, far below the per-call
// closure cost we're eliminating.
//
// Returns a prng closure with the same surface as
// `makePhiloxPrngAdapter` (.getState / ._setState).
//
// On state retrieval (.getState()), the adapter "rewinds" the unused
// tail of the pre-fill buffer: it returns the state that corresponds
// to the residue of uniforms not yet handed out, so the caller's
// next operation resumes seamlessly. This is achieved by running a
// SECOND `philoxNUniform` of size `consumedSoFar` from the initial
// state — bit-exact equivalence guarantees this lands on the same
// state that scalar-loop execution would have reached after the same
// number of `nextUniform` calls.

function makeBulkUniformPrngAdapter(initialState: any, n: number, factor?: number) {
  const f = factor != null ? (factor | 0) : 4;
  const _factor = f > 0 ? f : 4;

  // `baseState` is the cumulative "starting state" for the current
  // buffer. Each refill advances baseState to the state AFTER the
  // newly-filled buffer (returned by philoxNUniform), so a partial
  // consumption of the current buffer can be unwound by re-running a
  // smaller philoxNUniform from the PREVIOUS baseState.
  let prevBaseState: any = initialState;
  let baseState: any = initialState;
  let bufLen = 0;
  let cursor = 0;
  let buf: Float64Array | null = null;

  function _refill(requested: number) {
    const size = Math.max(requested, 1);
    prevBaseState = baseState;
    const r = rng.philoxNUniform(baseState, size);
    buf = r.out;
    bufLen = size;
    cursor = 0;
    baseState = r.state;
  }

  // Initial pre-fill — size = max(n * factor, 1).
  _refill(Math.max((n | 0) * _factor, 1));

  function prng() {
    if (cursor >= bufLen) {
      // Refill on demand; use the original (over-)sampling factor as a
      // rough heuristic for how much we still need.
      _refill(Math.max((n | 0) * _factor, 4));
    }
    return (buf as Float64Array)[cursor++];
  }

  // Materialise the state corresponding to "exactly `cursor` uniforms
  // consumed from `prevBaseState`". For cursor == bufLen this is just
  // baseState. For cursor < bufLen we re-run philoxNUniform at the
  // previous base for `cursor` outputs — bit-exact-equivalent to having
  // called scalar `nextUniform` exactly `cursor` times.
  prng.getState = function () {
    if (cursor === bufLen) return baseState;
    if (cursor === 0)       return prevBaseState;
    const r = rng.philoxNUniform(prevBaseState, cursor);
    return r.state;
  };
  prng._setState = function (s: any) {
    // Reset: a downstream caller is overriding our state. Discard the
    // buffer and reset both bases to the new state.
    prevBaseState = s;
    baseState = s;
    buf = null;
    bufLen = 0;
    cursor = 0;
  };
  return prng;
}

// =====================================================================
// stdlib distribution support normalization
// =====================================================================

function readSupport(dist: any) {
  const s = dist.support;
  if (Array.isArray(s)) return [s[0], s[1]];
  if (s && typeof s === 'object') {
    if ('lower' in s && 'upper' in s) return [s.lower, s.upper];
  }
  return [-Infinity, Infinity];
}

module.exports = {
  REGISTRY,
  isKnownDistribution,
  listDistributions,
  lookupDistribution,
  resolveParams,
  resolveParamsN,
  hasRandNFn,
  regionBoundsFromIR,
  makePhiloxPrngAdapter,
  makeBulkUniformPrngAdapter,
  readSupport,
};
