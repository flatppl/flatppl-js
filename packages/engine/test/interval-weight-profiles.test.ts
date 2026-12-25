'use strict';
// §06. The uniform density cancels out of the normalized law, so the
// same integral against length applies to both interval references.
const { test } = require('node:test');
const assert = require('node:assert/strict');
const { ctxFor } = require('./_ctx-factory.ts');
const { buildLogPi } = require('../mcmc-density.ts');

const data = [0.3, 0.5, 0.9];

async function likelihood(base: string, weight: string, hi = 1) {
  const { ctx } = ctxFor(`a ~ Normal(0.0,1.0)
m = normalize(weighted((x,p)->${weight},${base}(interval(0.0,${hi}.0)),a))
y ~ iid(m,3)
L = likelihoodof(kernelof(y,a=a),[${data}])
post = bayesupdate(L,lawof(record(a=a)))`, 2);
  return (await buildLogPi(ctx, ctx.derivations.post)).likOf;
}

for (const base of ['Uniform', 'Lebesgue']) {
  test(`${base} integrates a moving Gaussian up to both interval edges`, async () => {
    const peak = 'exp(-0.5*((x-p)/0.2)^2)';
    const score = await likelihood(base, peak);
    const cdf = (z: number) => 0.5 * require('@stdlib/math-base-special-erfc')(-z / Math.SQRT2);
    for (const a of [-0.2, 0.5, 1.2]) {
      const z = 0.2 * Math.sqrt(2 * Math.PI) * (cdf((1-a)/0.2) - cdf(-a/0.2));
      const expected = data.reduce((s, x) => s - 0.5*((x-a)/0.2)**2 - Math.log(z), 0);
      assert.ok(Math.abs(score({ a }) - expected) < 1e-11);
    }
    const signed = await likelihood(base, peak + '-0.01');
    assert.throws(() => signed({ a: 0.1 }), /non-negative/);
  });

  test(`${base} integrates reciprocal squares only when the pole is outside`, async () => {
    // The primitive is x/(1+a*x). A pole at the upper edge still diverges.
    for (const weight of [
      '1.0/(1.0+p*x)^2', '(1.0/(1.0+p*x))^2', '1.0/((1.0+p*x)*(1.0+p*x))',
      '1.0/(1.0+2.0*p*x+p^2*x^2)', '(1.0+p*x)^(-2.0)', '(1.0+p*x)^(-1.0)*(1.0+p*x)^(-1.0)',
    ]) {
      const score = await likelihood(base, weight, 2);
      for (const [a, z] of [[-0.4999995, 2e6], [-0.25, 4], [0, 2], [0.5, 1]]) {
        const expected = data.reduce((s, x) => s - 2*Math.log1p(a*x) - Math.log(z), 0);
        const actual = score({ a });
        assert.ok(Math.abs(actual - expected) < 1e-11, `${weight}, ${a}: ${actual} vs ${expected}`);
      }
      for (const a of [-0.5, -0.7]) assert.throws(() => score({ a }), /quadrature|infinite mass|diverge/i);
    }
  });
}
