'use strict';

// §06. A Uniform base contributes 1/2 to both the numerator and Z on [0,2].
const { test } = require('node:test');
const assert = require('node:assert/strict');
const { ctxFor } = require('./_ctx-factory.ts');
const { buildLogPi } = require('../mcmc-density.ts');

function model(body: string, base: string, op = 'weighted') {
  return `k ~ Gamma(2.0,1.0)
prior = lawof(record(k=k))
y ~ normalize(${op}((x,p)->${body},${base}(interval(0.0,2.0)),k))
L = likelihoodof(kernelof(y,k=k),0.7)
post = bayesupdate(L,prior)
lp = logdensityof(post,record(k=1.2))`;
}

// Integration by parts for ∫₀² xⁿ exp(-kx) dx.
function likelihood(k: number, c: number) {
  const tail = Math.exp(-2*k);
  const m0 = -Math.expm1(-2*k)/k;
  const m1 = (m0 - 2*tail)/k;
  const m2 = (2*m1 - 4*tail)/k;
  return -0.7*k + Math.log1p(c*0.7**2) - Math.log(m0 + c*m2);
}

function near(got: number, want: number) {
  assert.ok(Math.abs(got - want) < 2e-12, `${got} vs ${want}`);
}

for (const base of ['Uniform', 'Lebesgue']) {
  test(`parameter weights on ${base} must be non-negative away from the datum`, async () => {
    for (const [body, bounds, y, k] of [
      ['1.0+p*x', '-1.0,1.0', 0.3, 1.5], ['1.0+p*x', '-1.0,1.0', 0.3, -3],
      ['1.0+p*x^2', '-1.0,1.0', 0.3, -2], ['1.0+p*x', '0.0,1.0', 0.3, -1.5],
      ['1.0-p*x', '0.0,2.0', 0.7, 0.8], ['x-p', '0.0,2.0', 0.7, 0.5],
      ['(x-p)^2-0.000001', '0.0,1.0', 0.7, 0.31],
    ] as const) {
      const { ctx } = ctxFor(`k ~ Normal(0.0,3.0)
y ~ normalize(weighted((x,p)->${body}, ${base}(interval(${bounds})), k))
L = likelihoodof(kernelof(y,k=k),${y})
post = bayesupdate(L,lawof(record(k=k)))
lp = logdensityof(post,record(k=${k}))`, 2);
      await assert.rejects(ctx.getMeasure('lp'), /non-negative weight throughout/);
    }
  });
}

test('a narrow negative interval invalidates the draw and posterior weights', async () => {
  for (const [weight, bounds] of [['1.0-p*x', '0.50001,0.50002'], ['1.0-p*x^2', '0.25001,0.25002']]) {
    const src = model(weight, 'Uniform').replace('Gamma(2.0,1.0)', `Uniform(interval(${bounds}))`);
    for (const name of ['y', 'post']) {
      const { ctx } = ctxFor(src, 2);
      await assert.rejects(ctx.getMeasure(name), /non-negative weight throughout/);
    }
  }
});

test('iid linear weights retain distinct data and check each new parameter point', async () => {
  const data = Array.from({ length: 20 }, (_, i) => (i + 0.5)/20);
  const { ctx } = ctxFor(`a ~ Uniform(unitinterval)
y ~ iid(normalize(weighted((x,p)->1.0+p*x, Lebesgue(interval(0.0,1.0)), a)),20)
L = likelihoodof(kernelof(y,a=a),[${data.join(',')}])
post = bayesupdate(L,lawof(record(a=a)))`, 2);
  const { likOf } = await buildLogPi(ctx, ctx.derivations.post);
  for (const a of [0, 0.1, 0.8, 1, -1, 0.1]) {
    near(likOf({ a }), data.reduce((s,x) => s + Math.log1p(a*x), 0) - 20*Math.log1p(a/2));
  }
  assert.throws(() => likOf({ a: -1.001 }), /non-negative weight throughout/);
});

for (const base of ['Uniform', 'Lebesgue']) {
  for (const [op, body, c] of [
    ['logweighted', '-p*x', 0],
    ['weighted', 'exp(-p*x)', 0],
    ['weighted', 'exp(-p*x)*(1.0+0.3*x^2)', 0.3],
  ] as const) {
    test(`${op}(${body}, ${base}) uses Z(k) for posterior density, importance weights and MH`, async () => {
      const { ctx } = ctxFor(model(body, base, op), 12);
      near((await ctx.getMeasure('lp')).samples[0], Math.log(1.2) - 1.2 + likelihood(1.2, c));
      const { logWeights } = await ctx.getMeasure('post');
      const { samples } = await ctx.getMeasure('k');
      const { likOf } = await buildLogPi(ctx, ctx.derivations.post);
      for (let i = 0; i < samples.length; i++) {
        const k = samples[i], want = likelihood(k, c);
        near(logWeights[i] - logWeights[0], want - likelihood(samples[0], c));
        near(likOf({ k }), want);
      }
    });
  }
}

test('a polynomial times a rising exponential retains the endpoint zero and the flat limit', async () => {
  const { ctx } = ctxFor(model('(2.0-x)^2*exp(p*x)', 'Uniform'), 1);
  const { likOf } = await buildLogPi(ctx, ctx.derivations.post);
  for (const k of [0, -1e-14, 1e-14]) near(likOf({ k }), 2*Math.log(1.3) - Math.log(8/3));
  // With u=2-x, ∫₀² u² exp(-1000u) du equals 2/1000³ up to a negligible tail.
  near(likOf({ k: 1000 }), 2*Math.log(1.3) - 1300 - Math.log(2e-9));
});

test('a positive integral cannot hide a negative polynomial factor', async () => {
  const { ctx } = ctxFor(model('exp(-p*x)*((x-1.0)^2-0.01)', 'Lebesgue'), 2);
  await assert.rejects(() => ctx.getMeasure('lp'), /non-negative weight/);
});

test('a variate-independent exponential leaves a parameterized polynomial', async () => {
  const { ctx } = ctxFor(model('exp(-p)*(1.0+p*x)', 'Lebesgue'), 2);
  near((await ctx.getMeasure('lp')).samples[0], Math.log(1.2) - 1.2 + Math.log(1.84/4.4));
});
