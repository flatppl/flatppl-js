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

test('Gaussian evidence integrates shared coordinates once and retains both mass factors', async () => {
  for (const [second, location, variance] of [
    ['0.0','mu+nu',3], ['mu','nu',3], ['0.0','mu',2],
  ] as const) {
    const { ctx } = ctxFor(`mu ~ Normal(0.0,1.0)
      nu ~ Normal(${second},1.0)
      y ~ Normal(${location},1.0)
      L = likelihoodof(kernelof(y,mu=mu,nu=nu),0.7)
      prior = weighted(3.0,lawof(record(mu=mu,nu=nu)))
      z = totalmass(weighted(2.0,bayesupdate(L,prior)))`, 2);
    const expected = 6*Math.exp(-0.49/(2*variance))/Math.sqrt(2*Math.PI*variance);
    assert.ok(Math.abs((await ctx.getMeasure('z')).samples[0] - expected) < 1e-12);
  }
});

test('sequential observations retain covariance from the shared prior', async () => {
  const { ctx } = ctxFor(`mu ~ Normal(0.0,1.0)
    y ~ Normal(mu,1.0)
    z ~ Normal(2.0*mu,1.0)
    L1 = likelihoodof(kernelof(y,mu=mu),0.5)
    L2 = likelihoodof(kernelof(z,mu=mu),1.5)
    P = lawof(record(mu=mu))
    a = totalmass(bayesupdate(L2,bayesupdate(L1,P)))
    b = totalmass(bayesupdate(joint_likelihood(L1,L2),P))`, 2);
  // Marginal covariance [[2,2],[2,5]] has determinant 6.
  const expected = Math.exp(-2.75/12)/(2*Math.PI*Math.sqrt(6));
  for (const name of ['a','b']) assert.ok(Math.abs((await ctx.getMeasure(name)).samples[0] - expected) < 1e-12);
});

test('Boolean observations are individual outcomes in the beta predictive integral', async () => {
  const { ctx } = ctxFor(`p ~ Beta(2.0,2.0)
    y ~ iid(Bernoulli(p),3)
    L = likelihoodof(kernelof(y,p=p),[true,false,true])
    z = totalmass(bayesupdate(L,lawof(record(p=p))))`, 2);
  // B(4,3)/B(2,2), without the binomial coefficient.
  assert.ok(Math.abs((await ctx.getMeasure('z')).samples[0] - 0.1) < 1e-12);
});

test('mass queries on hidden parameters integrate the marginal law', async () => {
  const { ctx } = ctxFor(`m ~ Normal(0.0,1.0)
    z ~ Normal(m,1.0)
    g ~ Gamma(2.0,1.0)
    k ~ Poisson(g)
    a = totalmass(weighted(fn(_^2),lawof(z)))
    b = totalmass(truncate(lawof(k),interval(0.0,1.0)))`, 2);
  // Var(z)=1+1. The Gamma-Poisson predictive law has p(0)=p(1)=1/4.
  assert.ok(Math.abs((await ctx.getMeasure('a')).samples[0] - 2) < 1e-12);
  assert.ok(Math.abs((await ctx.getMeasure('b')).samples[0] - 0.5) < 1e-12);
});

test('an unresolved nonlinear evidence integral never returns a sample average', async () => {
  const { ctx } = ctxFor(`mu ~ Normal(0.0,1.0)
    nu ~ Normal(0.0,1.0)
    y ~ Normal(mu^2+nu^2,1.0)
    L = likelihoodof(kernelof(y,mu=mu,nu=nu),0.7)
    z = totalmass(bayesupdate(L,lawof(record(mu=mu,nu=nu))))`, 2);
  await assert.rejects(ctx.getMeasure('z'), /uncertified mass/);
});

test('a Gaussian coordinate can be integrated conditionally on a random scale', async () => {
  // Both observations given t have variance 1+t² and mean zero.
  // At zero the remaining integral is asinh(1) / sqrt(2π).
  for (const law of ['Normal(mu,t)', 'Normal(mu*t,1.0)']) {
    const { ctx } = ctxFor(`mu ~ Normal(0.0,1.0)
      t ~ Uniform(interval(0.0,1.0))
      y ~ ${law}
      L = likelihoodof(kernelof(y,mu=mu,t=t),0.0)
      z = totalmass(bayesupdate(L,lawof(record(mu=mu,t=t))))`, 2);
    assert.ok(Math.abs((await ctx.getMeasure('z')).samples[0] - Math.asinh(1)/Math.sqrt(2*Math.PI)) < 1e-12);
  }
});

test('predictive densities account for independent, shared and correlated noise', async () => {
  // Integrate p(y|mu) against a standard Normal prior. For a bivariate
  // Normal evaluated at zero, only the covariance determinant is needed.
  for (const [law, data, expected] of [
    ['Normal.([mu,mu],[1.0,2.0])', '[0.0,0.0]', 1/(6*Math.PI)],
    ['Normal.(mu .* [1.0,2.0],1.0)', '[0.0,0.0]', 1/(2*Math.PI*Math.sqrt(6))],
    ['MvNormal([mu,mu],rowstack([[1.0,0.5],[0.5,1.0]]))', '[0.0,0.0]', 1/(Math.PI*Math.sqrt(7))],
    ['pushfwd(fn(exp(_)),Normal(mu,1.0))', '1.0', 1/Math.sqrt(4*Math.PI)],
    ['normalize(superpose(Normal(mu,1.0),Normal(0.0,1.0)))', '0.0', (1+Math.SQRT2)/(4*Math.sqrt(Math.PI))],
    // ∫ φ(x) φ(0.7−x)/Φ(x) dx on the real line.
    ['normalize(truncate(Normal(mu,1.0),interval(0.0,inf)))', '0.7', 0.5380156988682493],
  ] as const) {
    const { ctx } = ctxFor(`mu ~ Normal(0.0,1.0)
      y ~ ${law}
      L = likelihoodof(kernelof(y,mu=mu),${data})
      z = totalmass(bayesupdate(L,lawof(record(mu=mu))))`, 2);
    const actual = (await ctx.getMeasure('z')).samples[0];
    assert.ok(Math.abs(actual - expected) < 1e-12, `${law}: ${actual} vs ${expected}`);
  }
});

test('a uniform simplex gives equal probability to each multinomial count vector', async () => {
  const { ctx } = ctxFor(`p ~ Dirichlet([1.0,1.0,1.0])
    y ~ Multinomial(3,p)
    L = likelihoodof(kernelof(y,p=p),[0,1,2])
    z = totalmass(bayesupdate(L,lawof(record(p=p))))`, 2);
  assert.ok(Math.abs((await ctx.getMeasure('z')).samples[0] - 1/10) < 1e-12);
});
