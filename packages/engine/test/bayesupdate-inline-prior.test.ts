'use strict';

// `buildLogPi` binds the likelihood point to the kernel's inputs by name from
// the prior's record fields (spec §06 `likelihoodof`), whether the prior is a
// named binding, an inline `lawof(record(...))`, or untyped.

const { test } = require('node:test');
const assert = require('node:assert/strict');
const { processSource } = require('../index.ts');
const { ctxFor } = require('./_ctx-factory.ts');
const { buildLogPi } = require('../mcmc-density.ts');

const MODEL = `
theta ~ Uniform(unitinterval)
y ~ Binomial(10, theta)
K = kernelof(record(y = y), theta = theta)
L = likelihoodof(K, record(y = 3))
`;
// Binomial(10, 0.3) pmf at 3 under the Uniform(unitinterval) prior density 1.
const CLOSED_FORM = Math.log(120 * 0.3 ** 3 * 0.7 ** 7);

async function logPi(prior: string, point: any) {
  const src = MODEL + prior;
  assert.deepEqual(processSource(src).diagnostics.filter((d: any) => d.severity === 'error'), []);
  const { ctx } = ctxFor(src, 4);
  const scorer = await buildLogPi(ctx, ctx.derivations.post);
  return { logPi: scorer.logPi(point), lik: scorer.likOf(point) };
}

test('a named record prior scores the closed form', async () => {
  const r = await logPi('prior = lawof(record(theta = theta))\npost = bayesupdate(L, prior)\n', { theta: 0.3 });
  assert.ok(Math.abs(r.logPi - CLOSED_FORM) < 1e-12);
  assert.ok(Math.abs(r.lik - CLOSED_FORM) < 1e-12);
});

test('an inline record prior scores the closed form', async () => {
  const r = await logPi('post = bayesupdate(L, lawof(record(theta = theta)))\n', { theta: 0.3 });
  assert.ok(Math.abs(r.logPi - CLOSED_FORM) < 1e-12);
  assert.ok(Math.abs(r.lik - CLOSED_FORM) < 1e-12);
});

test('an inline prior over several fields keeps every field in the point', async () => {
  const src = `
a ~ Normal(0, 1)
b ~ Normal(0, 1)
y ~ Normal(a + b, 1)
K = kernelof(record(y = y), a = a, b = b)
L = likelihoodof(K, record(y = 0.0))
post = bayesupdate(L, lawof(record(a = a, b = b)))
`;
  const { ctx } = ctxFor(src, 4);
  const scorer = await buildLogPi(ctx, ctx.derivations.post);
  const logN = (x: number) => -0.5 * Math.log(2 * Math.PI) - x * x / 2;
  const expected = logN(0.5) + logN(0.25) + logN(0.75);
  assert.ok(Math.abs(scorer.logPi({ a: 0.5, b: 0.25 }) - expected) < 1e-12);
});

test('an untyped prior still binds the point by name, never by a guessed shape', async () => {
  const { ctx } = ctxFor(MODEL + 'prior = lawof(record(theta = theta))\npost = bayesupdate(L, prior)\n', 4);
  const name = ctx.derivations.post.from;
  ctx.bindings.set(name, { ...ctx.bindings.get(name), inferredType: undefined });
  const scorer = await buildLogPi(ctx, ctx.derivations.post);
  assert.ok(Math.abs(scorer.likOf({ theta: 0.3 }) - CLOSED_FORM) < 1e-12);
  assert.ok(Math.abs(scorer.logPi({ theta: 0.3 }) - CLOSED_FORM) < 1e-12);
});

test('scalar Normal likelihood evidence integrates the prior at fixed data', async () => {
  for (const [prior, sigma, observed] of [
    ['Normal(0.0,1.0)', 1, 0.7],
    ['Normal(0.0,1.0)', 0.1, 0.7],
    ['Normal(0.0,1.0)', 0.01, 0.7],
    ['Poisson(2.0)', 1, 1],
  ] as const) {
    const { ctx } = ctxFor(`mu ~ ${prior}
      y ~ Normal(mu,${sigma})
      P = lawof(record(mu=mu))
      L = likelihoodof(kernelof(y,mu=mu),${observed})
      z = totalmass(bayesupdate(L,P))`, 2);
    const pdf = (x: number, s: number) => Math.exp(-0.5 * (x/s)**2) / (Math.sqrt(2*Math.PI) * s);
    let expected = pdf(observed, Math.hypot(1, sigma));
    if (prior.startsWith('Poisson')) {
      expected = 0;
      let p = Math.exp(-2);
      for (let k = 0; k < 60; k++) {
        expected += p * pdf(observed - k, sigma);
        p *= 2 / (k + 1);
      }
    }
    const actual = (await ctx.getMeasure('z')).samples[0];
    assert.ok(Math.abs(actual - expected) < 1e-13, `${actual} vs ${expected}`);
  }
});

test('an inline affine likelihood binds the named prior field for its evidence', async () => {
  const { ctx } = ctxFor(`K = mu -> Normal(2.0*mu+0.3,1.0)
    L = likelihoodof(K,0.7)
    z = totalmass(bayesupdate(L,joint(mu=Normal(0.0,1.0))))`, 2);
  // Marginal observation has mean 0.3 and variance 5.
  const expected = Math.exp(-(0.4**2) / 10) / Math.sqrt(10*Math.PI);
  assert.ok(Math.abs((await ctx.getMeasure('z')).samples[0] - expected) < 1e-13);
});

test('fixed scalar evidence integrates rate, scale, probability and repeated observations', async () => {
  // Gamma-Poisson predictive PMFs, the exponential rate integral
  // ∫ x exp(−3x) dx, and beta-binomial predictive PMFs.
  const exp = 'Exponential(1.0)', normal = 'Normal(0.0,1.0)';
  for (const [prior, likelihood, data, expected] of [
    ['Gamma(2.0,1.0)', 'Poisson(mu)', '3', 1/8],
    [exp, 'Poisson(mu)', '3', 1/16],
    [exp, 'Exponential(mu)', '2.0', 1/9],
    ['Beta(2.0,2.0)', 'Binomial(5,mu)', '3', 3/14],
    ['Uniform(interval(0.0,1.0))', 'Binomial(5,mu)', '3', 1/6],
    // Midpoint integration in log rate or log scale over [−40,20].
    // 2,000 and 20,000 panels agree to 15 places.
    [normal, 'Poisson(exp(mu))', '3', 0.08073888335970446],
    [exp, 'Normal(0.0,mu)', '0.5', 0.2620975976801241],
    // Twice the Normal convolution times Φ(0.7/√2).
    [`normalize(truncate(${normal},interval(0.0,inf)))`, 'Normal(mu,1.0)', '0.7', 0.3442536592239595],
    // The pair is jointly Normal with variance 2 and covariance 1.
    [normal, 'iid(Normal(mu,1.0),2)', '[0.5,1.5]', Math.exp(-7/12) / (2*Math.PI*Math.sqrt(3))],
  ] as const) {
    const { ctx } = ctxFor(`mu ~ ${prior}
      y ~ ${likelihood}
      L = likelihoodof(kernelof(y,mu=mu),${data})
      z = totalmass(bayesupdate(L,lawof(record(mu=mu))))`, 2);
    const actual = (await ctx.getMeasure('z')).samples[0];
    assert.ok(Math.abs(actual - expected) < 1e-12, `${prior}, ${likelihood}: ${actual} vs ${expected}`);
  }
});
