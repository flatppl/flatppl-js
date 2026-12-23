'use strict';

// §06 normalize(truncate(...)) divides by a positive mass even when that
// mass rounds to zero. Independent quadrature after factoring out φ(a)
// integrates exp(-a*t - t²/2) for the displacement t from the near edge.
const { test } = require('node:test');
const assert = require('node:assert/strict');
const { ctxFor } = require('./_ctx-factory.ts');
const { truncatedQuantile } = require('../forward-cdf.ts');

test('Gamma and Exponential tail cuts retain their log masses, quantiles and scores', async () => {
  for (const [law,lo] of [['Gamma(3.0,1.0)',800], ['Exponential(2.0)',900]] as const) {
    const { ctx } = ctxFor(`M = truncate(${law},interval(${lo}.0,inf))
x ~ normalize(M)
lp = logdensityof(normalize(M),${lo+1}.0)`, 64);
    const exp = law.startsWith('Exponential');
    // Q(3,x) = exp(-x) (1 + x + x²/2).
    const logSurvival = (x: number) => exp ? -2*x : -x + Math.log1p(x+x*x/2);
    const logPdf = exp ? Math.log(2)-2*(lo+1) : 2*Math.log(lo+1)-lo-1-Math.log(2);
    assert.ok(Math.abs((await ctx.getMeasure('lp')).samples[0] - (logPdf-logSurvival(lo))) < 1e-10);
    assert.ok(Math.abs((await ctx.getMeasure('M')).logTotalmass - logSurvival(lo)) < 1e-10);
    const { samples } = await ctx.getMeasure('x');
    assert.ok(samples.every((x: number) => Number.isFinite(x) && x >= lo));
    const q = exp ? truncatedQuantile('Exponential', 0.5, { rate: 2 }, lo, Infinity)
      : truncatedQuantile('Gamma', 0.5, { shape: 3, rate: 1 }, lo, Infinity);
    assert.ok(Math.abs(logSurvival(q)-logSurvival(lo)+Math.LN2) < 1e-10);
  }
});

test('a LogNormal tail uses the Normal cut in log coordinates for scores and draws', async () => {
  const { ctx } = ctxFor(`
M = truncate(LogNormal(0.0,1.0),interval(exp(40.0),inf))
x ~ normalize(M)
lp = logdensityof(normalize(M),exp(40.1))
`, 64);
  const { samples } = await ctx.getMeasure('x');
  assert.ok(samples.every((x: number) => Number.isFinite(x) && x >= Math.exp(40)));
  assert.ok(Math.abs((await ctx.getMeasure('lp')).samples[0] + 40.1 + 0.3154965194509) < 1e-10);
  assert.ok(Math.abs((await ctx.getMeasure('M')).logTotalmass + 804.6084420137539) < 1e-10);
});

test('the tail median is independent of scale and an effectively infinite far edge', () => {
  for (const sigma of [1e-100, 1, 1e100]) {
    const q = { mu: 0, sigma };
    const median = truncatedQuantile('Normal', 0.5, q, -1e90 * sigma, -40 * sigma);
    assert.ok(Math.abs(median / sigma + 40.01731412676465) < 1e-10);
  }
});

test('Normal cuts retain log mass, normalized scores and draws beyond probability underflow', async () => {
  const { ctx } = ctxFor(`
M = truncate(Normal(0.0,1.0),interval(40.0,inf))
x ~ normalize(M)
lp = logdensityof(normalize(M),40.1)
pair = logdensityof(normalize(iid(M,2)),[40.1,40.1])
left = logdensityof(normalize(truncate(Normal(0.0,1.0),interval(-40.01,-40.0))),-40.005)
narrow = logdensityof(normalize(truncate(Normal(0.0,1.0),interval(40.0,40.0000000001))),40.0)
`, 256);
  const score = async (name: string) => (await ctx.getMeasure(name)).samples[0];
  assert.ok(Math.abs((await ctx.getMeasure('M')).logTotalmass + 804.6084420137539) < 1e-10);
  assert.ok(Math.abs(await score('lp') + 0.3154965194509) < 1e-10);
  assert.ok(Math.abs(await score('pair') + 2 * 0.3154965194509) < 1e-10);
  assert.ok(Math.abs(await score('left') - 4.5985149121636) < 1e-10);
  assert.ok(Math.abs(await score('narrow') - 23.025833085791) < 1e-10);
  const samples = (await ctx.getMeasure('x')).samples;
  assert.ok(samples.every((x: number) => Number.isFinite(x) && x >= 40));
  // The conditional median solves ∫₀ᵐ exp(-40t-t²/2)dt = ∫₀^∞ exp(-40t-t²/2)dt / 2.
  const below = samples.filter((x: number) => x < 40.01731412676465).length;
  assert.ok(Math.abs(below / samples.length - 0.5) < 0.1);
});

const model = `
mu ~ Normal(0.0,100.0)
prior = lawof(record(mu=mu))
y ~ normalize(truncate(Normal(mu,1.0),interval(0.0,inf)))
L = likelihoodof(kernelof(y,mu=mu),3.0)
post = bayesupdate(L,prior)
lp = logdensityof(post,record(mu=-50.0))
`;

test('a truncated Normal likelihood scores the far tail of a vague prior during inference', async () => {
  const { ctx } = ctxFor(model, 512);
  assert.ok(Math.abs((await ctx.getMeasure('lp')).samples[0] + 156.2366861129775) < 1e-10);
  const post = await ctx.getMeasure('post');
  assert.ok(post.fields.mu.samples.some((x: number) => x < -40));
  assert.ok(post.logWeights.every(Number.isFinite));
  const mh = ctxFor(model, 512).ctx;
  mh.inferenceOpts = { backend: 'mh', warmup: 256, draws: 512 };
  const samples = (await mh.getMeasure('post')).fields.mu.samples;
  const mean = samples.reduce((s: number, x: number) => s + x, 0) / samples.length;
  // Numerical integration of φ(mu/100) φ(3-mu) / Φ(mu) gives E[mu] ≈ 2.958.
  assert.ok(Math.abs(mean - 2.958) < 0.5);
});
