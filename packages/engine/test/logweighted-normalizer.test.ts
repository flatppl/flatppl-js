'use strict';

// logweighted(f,M) and weighted(exp(f),M) define the same measure (§06).
// Exponential tilting of Normal(0,1) by exp(x) yields Normal(1,1).
const { ENGINE_LIMITATION } = require('../limitations.ts');
const { test } = require('node:test');
const assert = require('node:assert/strict');
const { ctxFor } = require('./_ctx-factory.ts');
const { buildLogPi } = require('../mcmc-density.ts');

test('a linked mixture keeps its rare component in log space', async () => {
  for (const weight of ['invlogit(x)', 'p', '1 - invlogit(-x)', '1.0 - q']) {
    const mixture = `
p = invlogit(x)
q = invlogit(-x)
m = normalize(superpose(weighted(${weight}, Bernoulli(0.5)), weighted(q, Dirac(0))))
`;
    const { ctx } = ctxFor('x = -1000.0\n' + mixture + 'lp = logdensityof(m, 1)', 1);
    assert.equal((await ctx.getMeasure('lp')).samples[0], -1000 - Math.LN2);

    const model = ctxFor('x ~ Normal(0, 1)\n' + mixture + `
y ~ m
K = kernelof(record(y=y), x=x)
L = likelihoodof(K, record(y=1))
posterior = bayesupdate(L, lawof(record(x=x)))
`, 1).ctx;
    const { likOf } = await buildLogPi(model, model.derivations.posterior);
    assert.equal(likOf({ x: -1000 }), -1000 - Math.LN2);
    assert.equal(likOf({ x: 0 }), -2 * Math.LN2);
  }
});

test('a supplied probability takes precedence over its link, including a zero weight', async () => {
  const { ctx } = ctxFor(`
x = elementof(reals)
p = invlogit(x)
a = p
m = weighted(a, Bernoulli(0.5))
f = functionof(m, a)
g = functionof(log(p), p)
zero = logdensityof(f(0.0), 1)
score = logdensityof(f(0.25), 1)
lp = g(0.25)
`, 1);
  assert.equal((await ctx.getMeasure('zero')).samples[0], -Infinity);
  assert.equal((await ctx.getMeasure('score')).samples[0], Math.log(0.125));
  assert.equal(ctx.fixedValues.get('lp'), Math.log(0.25));
});

test('fixed callable logweights use the same deterministic normalizer as weights', async () => {
  const exact = -0.5 * Math.log(2 * Math.PI) - 0.5 * 0.5 ** 2;
  for (const count of [1, 32]) {
    const { proc, ctx } = ctxFor(`flatppl_compat = "0.1"
m = normalize(logweighted(fn(_), Normal(0.0, 1.0)))
lp = logdensityof(m, 0.5)
`, count);
    assert.deepEqual(proc.diagnostics.filter((d: any) => d.severity === 'error'), []);
    const got = (await ctx.getMeasure('lp')).samples[0];
    assert.ok(Math.abs(got - exact) < 1e-8, `${got} versus ${exact} at N=${count}`);
  }
});

test('MCMC uses the same fixed leaf normalizer for both weight spellings', async () => {
  const exact = -0.5 * Math.log(2 * Math.PI) - 0.5 * 0.5 ** 2;
  for (const weight of ['weighted(fn(exp(_))', 'logweighted(fn(_)']) {
    const { proc, ctx } = ctxFor(`flatppl_compat = "0.1"
theta ~ Uniform(interval(0.5, 2.0))
m = normalize(${weight}, Normal(0.0, 1.0)))
y ~ m
K = kernelof(record(y = y), theta = theta)
L = likelihoodof(K, record(y = 0.5))
posterior = bayesupdate(L, lawof(record(theta = theta)))
`, 1);
    assert.deepEqual(proc.diagnostics.filter((d: any) => d.severity === 'error'), []);
    const deriv = Object.values(ctx.derivations).find((d: any) => d.kind === 'bayesupdate');
    const { likOf } = await buildLogPi(ctx, deriv);
    for (const theta of [0.5, 2.0]) {
      const got = likOf({ theta });
      assert.ok(Math.abs(got - exact) < 1e-8, `${got} versus ${exact}`);
    }
  }
});

test('normalization cancels large positive and negative logweight offsets', async () => {
  const exact = -0.5 * Math.log(2 * Math.PI) - 0.5 * 0.5 ** 2;
  for (const offset of [709, 710, -740]) {
    const { ctx } = ctxFor(`flatppl_compat = "0.1"
theta ~ Uniform(interval(0.5, 2.0))
m = normalize(logweighted(fn(${offset}.0 + _), Normal(0.0, 1.0)))
lp = logdensityof(m, 0.5)
y ~ m
K = kernelof(record(y = y), theta = theta)
L = likelihoodof(K, record(y = 0.5))
posterior = bayesupdate(L, lawof(record(theta = theta)))
`, 1);
    const got = (await ctx.getMeasure('lp')).samples[0];
    assert.ok(Math.abs(got - exact) < 1e-8, `${got} versus ${exact} at offset=${offset}`);
    const deriv = Object.values(ctx.derivations).find((d: any) => d.kind === 'bayesupdate');
    const { likOf } = await buildLogPi(ctx, deriv);
    assert.ok(Math.abs(likOf({ theta: 1 }) - exact) < 1e-8);
  }
});

test('conditional mixtures cancel a common extreme logweight in scoring and sampling', async () => {
  // Cancelling exp(theta) leaves an equal mixture at every finite theta.
  const exact = -0.5 * Math.log(2 * Math.PI) - 0.125
    + Math.log1p(Math.exp(-45)) - Math.LN2;
  for (const offset of [710, -750]) {
    const { ctx } = ctxFor(`
theta ~ Uniform(interval(${offset - 1}, ${offset + 1}))
M = normalize(superpose(logweighted(theta, Normal(0,1)),
                        logweighted(theta, Normal(10,1))))
y ~ M
K = kernelof(record(y=y), theta=theta)
L = likelihoodof(K, record(y=0.5))
posterior = bayesupdate(L, lawof(record(theta = theta)))
`, 8);
    const { likOf } = await buildLogPi(ctx, ctx.derivations.posterior);
    assert.ok(Math.abs(likOf({ theta: offset }) - exact) < 1e-12);
    const m = await ctx.getMeasure('M');
    assert.ok(Array.from(m.samples).every(Number.isFinite));
    for (const weight of m.logWeights || []) {
      assert.ok(Math.abs(weight + Math.log(8)) < 1e-12);
    }
  }
});

test('logweight scaling permits a zero weight at the median', async () => {
  // E[X²]=1 for standard Normal, so x²*phi(x) already has mass one.
  const exact = -0.5 * Math.log(2 * Math.PI) - 0.5 * 0.5 ** 2 + Math.log(0.25);
  const { ctx } = ctxFor(`flatppl_compat = "0.1"
m = normalize(logweighted(x -> -740.0 + log(x*x), Normal(0.0, 1.0)))
lp = logdensityof(m, 0.5)
`, 1);
  const got = (await ctx.getMeasure('lp')).samples[0];
  assert.ok(Math.abs(got - exact) < 1e-8, `${got} versus ${exact}`);
});

test('a zero logweighted measure cannot produce a normalized density', async () => {
  const { proc, ctx } = ctxFor(`flatppl_compat = "0.1"
m = normalize(logweighted(fn(log(0.0 * _)), Normal(0.0, 1.0)))
lp = logdensityof(m, 0.5)
`, 1);
  const errors = proc.diagnostics.filter((d: any) => d.severity === 'error');
  if (errors.length) {
    assert.match(errors.map((d: any) => d.message).join('\n'), /zero|normaliz|finite scale/i);
    return;
  }
  // An engine limit, not an invalid model: assert the code and the tagged
  // construct/route, not just the text.
  await assert.rejects(ctx.getMeasure('lp'), (e: any) => {
    assert.equal(e.code, ENGINE_LIMITATION, e.message);
    assert.deepEqual(e.limitation,
      { construct: 'logweight quadrature', route: 'density' });
    assert.match(e.message, /cannot find a finite scale/);
    return true;
  });
});

test('an extreme logweight tilt gives its exact density or an explicit range refusal', async () => {
  const { ctx } = ctxFor(`flatppl_compat = "0.1"
m = normalize(logweighted(fn(1000.0 * _), Normal(0.0, 1.0)))
lp = logdensityof(m, 0.5)
`, 1);
  let got: number;
  try {
    got = (await ctx.getMeasure('lp')).samples[0];
  } catch (error: any) {
    assert.equal(error.code, ENGINE_LIMITATION, error.message);
    assert.deepEqual(error.limitation,
      { construct: 'logweight quadrature', route: 'density' });
    assert.match(String(error), /exceeded its numeric range/);
    return;
  }
  // Exponential tilting yields Normal(1000,1). Better integration may score it.
  const exact = -0.5 * Math.log(2 * Math.PI) - 0.5 * (0.5 - 1000) ** 2;
  assert.ok(Math.abs(got - exact) < 1e-7, `${got} versus ${exact}`);
});
