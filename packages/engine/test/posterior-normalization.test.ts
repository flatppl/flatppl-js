'use strict';

// §06. Naming the observation leaves the evidence unchanged. Normalizing a
// posterior changes its mass but leaves the target of an MCMC run unchanged.
const { test } = require('node:test');
const assert = require('node:assert/strict');
const { makeMatCtx } = require('./_materialise-helpers.ts');
const { materialiseMeasure } = require('../materialiser.ts');

test('record and bare observations have the same predictive density', async () => {
  for (const [prior, law, data, expected] of [
    // B(4,5)/B(2,3) for the ordered outcomes, and the Gamma-Poisson PMF.
    ['Beta(2.0,3.0)', 'iid(Bernoulli(p),4)', '[true,false,true,false]', 3/70],
    ['Gamma(2.0,1.0)', 'Poisson(p)', '3', 1/8],
    ['Gamma(2.0,1.0)', 'Poisson.(p)', '3', 1/8],
    // The integral of s^-3 exp(-3/s²) has primitive exp(-3/s²)/6.
    ['Uniform(interval(0.5,2.0))', 'iid(Normal(0.0,p),3)', '[1.0,2.0,1.0]',
      (Math.exp(-0.75) - Math.exp(-12)) / (9 * (2*Math.PI)**1.5)],
    ['Normal(0.0,1.0)', 'Normal(p,1.0)', '0.7', Math.exp(-0.49/4) / Math.sqrt(4*Math.PI)],
  ] as const) {
    const { ctx } = makeMatCtx(`p ~ ${prior}
      y ~ ${law}
      P = lawof(record(p=p))
      obs = record(out=${data})
      L = likelihoodof(kernelof(record(out=y),p=p),obs)
      bare = likelihoodof(kernelof(y,p=p),${data})
      a = totalmass(bayesupdate(L,P))
      b = totalmass(bayesupdate(bare,P))`, { sampleCount: 2 });
    for (const name of ['a','b']) {
      const actual = (await ctx.getMeasure(name)).samples[0];
      assert.ok(Math.abs(actual - expected) < 1e-12, `${law}: ${actual} vs ${expected}`);
    }
  }
});

test('a normalized posterior keeps the requested sampler through aliases and cached IS draws', async () => {
  const { ctx } = makeMatCtx(`p ~ Beta(2.0,3.0)
    y ~ iid(Bernoulli(p),4)
    L = likelihoodof(kernelof(record(y=y),p=p),record(y=[true,false,true,false]))
    post = bayesupdate(L,lawof(record(p=p)))
    alias = post
    P = normalize(alias)
    score = logdensityof(P,record(p=0.5))`, { sampleCount: 11 });
  // The normalized posterior is Beta(4,5).
  assert.ok(Math.abs((await ctx.getMeasure('score')).samples[0] - Math.log(35/16)) < 1e-12);
  const cached = await ctx.getMeasure('P');
  assert.equal(cached.logWeights.length, 11);
  const opts = { backend: 'mh', chains: 2, draws: 32, warmup: 16, retainDraws: true, seed: 7 };
  const raw = await materialiseMeasure('post', ctx, opts);
  const normalized = await materialiseMeasure('P', ctx, opts);
  assert.equal(normalized.diagnostics.nSamples, 64);
  assert.equal(normalized.logTotalmass, 0);
  assert.equal(normalized.logWeights.length, 64);
  assert.ok(normalized.logWeights.every((w: number) => Math.abs(w + Math.log(64)) < 1e-12));
  assert.deepEqual(normalized.fields.p.samples, raw.fields.p.samples);
  assert.equal(await ctx.getMeasure('P'), cached);
});

test('a missing posterior integral only blocks queries that need the evidence', async () => {
  const { ctx } = makeMatCtx(`mu ~ Normal(0.0,1.0)
    nu ~ Normal(0.0,1.0)
    y ~ Normal(mu^2+nu^2,1.0)
    L = likelihoodof(kernelof(record(y=y),mu=mu,nu=nu),record(y=0.7))
    post = bayesupdate(L,lawof(record(mu=mu,nu=nu)))
    P = normalize(post)
    score = logdensityof(P,record(mu=0.0,nu=0.0))`, { sampleCount: 8 });
  await assert.rejects(ctx.getMeasure('score'), (e: any) =>
    e.code === 'ENGINE_LIMITATION' && /posterior evidence/.test(e.message));
  const samples = await materialiseMeasure('P', ctx,
    { backend: 'mh', chains: 2, draws: 32, warmup: 16, seed: 7 });
  assert.equal(samples.diagnostics.nSamples, 64);
  assert.equal(samples.fields.mu.samples.length, 8);
});
