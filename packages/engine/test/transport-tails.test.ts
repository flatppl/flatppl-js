'use strict';

// builtin_touniform and builtin_fromuniform keep the tails (spec §07 transports).
// A library form such as `1/2 + atan(z)/pi`, `1 - exp(-x)` or `erfinv(2p - 1)`
// rounds a tail probability away against 1/2 or 1.
//
// Oracles are mpmath values at 60 digits (400 for the Cauchy quantile), computed
// outside the engine. Parameters: Cauchy and Normal and LogNormal and Laplace at
// (0.3, 1.5), Exponential(rate = 2), Weibull(shape = 1.7, scale = 2):
//   1/2 + atan((-400 - 0.3)/1.5)/pi                = 0.0011927619148926498
//   0.3 - 1.5/tan(pi*1e-300)                       = -4.77464829275686e+299
//   0.3 + 1.5*tan(pi*(1/2 - 2^-40))                = 524978131642.99945
//   0.3 + 1.5*ncdf^-1(1e-20)                       = -13.593510134697611
//   exp(0.3 + 1.5*ncdf^-1(1e-20))                  = 1.2485719063430356e-06
//   -expm1(-2*1e-20)                               = 2e-20
//   -log1p(-1e-20)/2                               = 5e-21
//   -expm1(-(1e-12/2)^1.7)                         = 1.2253185473487248e-21
//   2*(-log1p(-1e-20))^(1/1.7)                     = 3.4381444037171488e-12
//   0.3 + 1.5*log(2e-20)                           = -67.73783201898145

const { test } = require('node:test');
const assert = require('node:assert/strict');

const engine = require('../index.ts');
const orchestrator = require('../orchestrator.ts');

function evaluate(src: string): number {
  const r = engine.processSource(`flatppl_compat = "0.1"\n${src}`);
  const errors = r.diagnostics.filter((d: any) => d.severity === 'error').map((d: any) => d.message);
  assert.deepEqual(errors, [], src);
  return orchestrator.buildDerivations(r.bindings, r.loweredModule).fixedValues.get('v');
}

// `ulps` widens the bound where the value is `exp` of a computed argument y
// (`exp` itself, or `pow` as exp(k log z)): its relative error is |y| ulp.
function near(src: string, want: number, ulps = 4) {
  const got = evaluate(src);
  assert.ok(Math.abs(got - want) <= ulps * Number.EPSILON * Math.abs(want), `${src}: got ${got}, want ${want}`);
}

const cauchy = 'Cauchy, record(location = 0.3, scale = 1.5)';

test('normal transports keep upper probabilities smaller than machine epsilon', () => {
  // For Beta(1,b), S(x) = (1-x)^b. The normal survival at 9 is still positive.
  const beta = 'Beta, record(alpha=1.0, beta=20.0)';
  near(`v = builtin_fromnormal(${beta},9.0)`, -Math.expm1(Math.log(1.1285884059538422e-19) / 20));
  for (const law of [cauchy, beta, 'Gamma, record(shape=2.0, rate=1.0)',
    'Exponential, record(rate=2.0)', 'Logistic, record(mu=0.0, s=1.0)']) {
    near(`v = builtin_tonormal(${law},builtin_fromnormal(${law},9.0))`, 9, 20);
  }
});

test('the Cauchy transports keep both tails', () => {
  near(`v = builtin_touniform(${cauchy}, -400.0)`, 0.0011927619148926498);
  near(`v = builtin_fromuniform(${cauchy}, 1e-300)`, -4.77464829275686e+299);
  near(`v = builtin_fromuniform(${cauchy}, ${1 - 2 ** -40})`, 524978131642.99945);
});

test('the Cauchy transports reach the limits and reject a non-probability', () => {
  assert.equal(evaluate(`v = builtin_touniform(${cauchy}, -inf)`), 0);
  assert.equal(evaluate(`v = builtin_touniform(${cauchy}, inf)`), 1);
  assert.equal(evaluate(`v = builtin_fromuniform(${cauchy}, 0.0)`), -Infinity);
  assert.equal(evaluate(`v = builtin_fromuniform(${cauchy}, 1.0)`), Infinity);
  assert.ok(Number.isNaN(evaluate(`v = builtin_fromuniform(${cauchy}, 1.5)`)));
});

test('the other library transports keep the lower tail', () => {
  near('v = builtin_fromuniform(Normal, record(mu = 0.3, sigma = 1.5), 1e-20)', -13.593510134697611);
  near('v = builtin_fromuniform(LogNormal, record(mu = 0.3, sigma = 1.5), 1e-20)', 1.2485719063430356e-06,
    4 * 13.6);  // y = mu + sigma * probit(p)
  near('v = builtin_touniform(Exponential, record(rate = 2.0), 1e-20)', 2e-20);
  near('v = builtin_fromuniform(Exponential, record(rate = 2.0), 1e-20)', 5e-21);
  near('v = builtin_touniform(Weibull, record(shape = 1.7, scale = 2.0), 1e-12)', 1.2253185473487248e-21,
    4 * 48.2);  // y = 1.7 log(x / 2)
  near('v = builtin_fromuniform(Weibull, record(shape = 1.7, scale = 2.0), 1e-20)', 3.4381444037171488e-12,
    4 * 27.1);  // y = log(p) / 1.7
  near('v = builtin_fromuniform(Laplace, record(location = 0.3, scale = 1.5), 1e-20)', -67.73783201898145);
});
