'use strict';

// §06 applies the non-negative weight requirement to each sample, including
// the samples used to estimate a normalizer for a density query.

const { test } = require('node:test');
const assert = require('node:assert/strict');

const { makeMatCtx } = require('./_materialise-helpers.ts');

function makeCtx(source: string, sampleCount = 8192) {
  return makeMatCtx(source, { sampleCount, rootSeed: 0xBEEF01 }).ctx;
}

test('checking a weight leaves indexed selections inside their aggregate', async () => {
  const ctx = makeCtx(`
v = [1.0, 2.0]
m = weighted(x -> x + aggregate(sum, [], v[.i]), Uniform(unitinterval))
`, 16);
  const { samples, logWeights } = await ctx.getMeasure('m');
  assert.equal(samples.length, 16);
  for (let i = 0; i < samples.length; ++i) {
    assert.ok(Math.abs(Math.exp(logWeights[i]) * samples.length - (samples[i] + 3)) < 1e-14);
  }
});

// =====================================================================
// Scalar base (site: matWeighted's plain, non-record/tuple/box branch)
// =====================================================================

test('§06: a valid function-of-variate weight over a scalar Lebesgue base is '
  + 'unaffected — regression floor for the split', async () => {
  // f(x) = x + 1 is strictly positive on [0, 2], so nothing here ever
  // touches the negative branch; this pins that the split moved no legal
  // number for the ordinary case. Z = ∫₀²(x+1)dx = 2 + 2 = 4.
  const ctx = makeCtx(`
f = x -> x + 1.0
M = weighted(f, Lebesgue(support = interval(0.0, 2.0)))
`);
  const m: any = await ctx.getMeasure('M');
  const got = Math.exp(m.logTotalmass);
  assert.ok(Math.abs(got - 4) / 4 < 0.02,
    `totalmass ${got} should be ≈ 4 (rel err ${Math.abs(got - 4) / 4})`);
});

test('§06: a variate-independent negative weight sample refuses, tagged '
  + 'modelRefusal, instead of silently zeroing mass', async () => {
  // min(0.2, -0.3) is evaluable but not a `functionof` weight and not
  // statically foldable to a literal, so it reaches matWeighted's
  // weightIR branch same as a function weight would — but it does not vary
  // with the base's variate, so §06 gives it no legitimate negative reading.
  const ctx = makeCtx(`
M = weighted(min(0.2, -0.3), Normal(0.0, 1.0))
`);
  await assert.rejects(() => ctx.getMeasure('M'), (e: any) => {
    assert.match(e.message, /non-negative/);
    assert.match(e.message, /§06/);
    assert.match(e.message, /-0\.3/);
    assert.equal(e.modelRefusal, true,
      'must be tagged modelRefusal so MCMC re-raises rather than treats it as a rejected proposal');
    return true;
  });
});

test('§06: a negative variate weight over a scalar base refuses', async () => {
  const ctx = makeCtx(`
f = x -> x - 1.0
M = weighted(f, Lebesgue(support = interval(0.0, 2.0)))
`);
  await assert.rejects(ctx.getMeasure('M'), /non-negative weight/);
});

// =====================================================================
// Record/tuple base (site: matWeighted's isRecord/isTuple branch)
// =====================================================================

test('§06: a negative variate weight over a record base refuses', async () => {
  const ctx = makeCtx(`
m = joint(a = Normal(0.0, 1.0), b = Normal(2.0, 1.0))
g = r -> r.a
W = weighted(g, m)
`);
  await assert.rejects(ctx.getMeasure('W'), /non-negative weight/);
});

test('§06: a variate-independent negative weight over a record base refuses', async () => {
  const ctx = makeCtx(`
m = joint(a = Normal(0.0, 1.0), b = Normal(2.0, 1.0))
W = weighted(min(0.2, -0.3), m)
`);
  await assert.rejects(() => ctx.getMeasure('W'), (e: any) => {
    assert.match(e.message, /non-negative/);
    assert.equal(e.modelRefusal, true);
    return true;
  });
});

// =====================================================================
// N-D box base (site: _matWeightedOverBox)
// =====================================================================

test('§06: a negative whole-vector weight over a box refuses', async () => {
  const ctx = makeCtx(`
L = Lebesgue(support = cartprod(interval(0.0, 2.0), interval(0.0, 1.0)))
f(v) = v[1] - 1.0
M = weighted(f, L)
`);
  await assert.rejects(ctx.getMeasure('M'), /non-negative weight/);
});

test('§06: a variate-independent negative weight over a box base refuses', async () => {
  const { ctx } = makeMatCtx(`
L = Lebesgue(support = cartprod(interval(0.0, 2.0), interval(0.0, 1.0)))
M = weighted(min(0.2, -0.3), L)
`, { sampleCount: 64 });
  await assert.rejects(() => ctx.getMeasure('M'), (e: any) => {
    assert.match(e.message, /non-negative/);
    assert.equal(e.modelRefusal, true);
    return true;
  });
});

function samplingModel(weight: string, latent = false, prior = 'lawof(record(a=a))') {
  return `a ~ Uniform(interval(0.1,2.0))
y ~ normalize(weighted((x,p)->${weight},Exponential(1.0),a))
${latent ? 'z ~ Normal(y,1.0)' : ''}
L = likelihoodof(kernelof(${latent ? 'z,y=y' : 'y'},a=a),0.3)
post = bayesupdate(L,${latent ? 'lawof(record(a=a,y=y))' : prior})`;
}

test('§06: check the whole parameter support before drawing a pool', async () => {
  const { materialiseMeasure } = require('../materialiser.ts');
  for (const weight of [
    // The sign for all x > 0 is the sign of 1.999999999 - p.
    'exp(-p*x)-exp(-1.999999999*x)',
    // Both endpoints of each interval are positive. The minimum at
    // (0.33,0.51) is strictly negative, even after the exponential tilt.
    '((x-0.33)^2+(p-0.51)^2-1e-16)*exp(-x)',
    'ifelse(p>0.61,ifelse(p<0.6100000001,-1.0,1.0),1.0)*x',
  ]) {
    for (const target of ['y','is','mh']) {
      const ctx = makeCtx(samplingModel(weight), 2);
      const send = ctx.sendWorker;
      ctx.sendWorker = (m: any) => {
        assert.notEqual(m.type, 'sampleN');
        return send(m);
      };
      await assert.rejects(target === 'y' ? ctx.getMeasure('y') :
        materialiseMeasure('post', ctx, { backend: target, chains: 1, draws: 2, warmup: 1 }),
      /§06 requires a non-negative weight throughout/);
    }
  }
});

test('a latent weighted draw also checks the parameter interval', async () => {
  const { materialiseMeasure } = require('../materialiser.ts');
  for (const backend of ['is','mh']) {
    const ctx = makeCtx(samplingModel('1.0+(1.999999999-p)*x', true), 2);
    await assert.rejects(materialiseMeasure('post', ctx, { backend, chains: 1, draws: 2, warmup: 1 }),
      /§06 requires a non-negative weight throughout/);
  }
});

test('the sampling prior supplies the kernel input support and a score uses its own point', async () => {
  const { buildLogPi } = require('../mcmc-density.ts');
  const { materialiseMeasure } = require('../materialiser.ts');
  const w = 'exp(-p*x)-exp(-1.9*x)';
  const ctx = makeCtx(samplingModel(w), 2);
  const { likOf } = await buildLogPi(ctx, ctx.derivations.post);
  const expected = -0.3 + Math.log(Math.exp(-0.3) - Math.exp(-1.9*0.3)) - Math.log(1/2 - 1/2.9);
  assert.ok(Math.abs(likOf({ a: 1 }) - expected) < 1e-12);
  for (const backend of ['is','mh']) {
    const bound = makeCtx(samplingModel(w, false, 'joint(a=Uniform(interval(0.1,1.8)))'), 4);
    const m = await materialiseMeasure('post', bound, { backend, chains: 1, draws: 4, warmup: 2, seed: 1 });
    assert.ok(m.fields.a.samples.every((a: number) => a >= 0.1 && a <= 1.8));
  }
  for (const weight of ['exp(-p*x)-exp(-2.0*x)', '(p-0.51)^2+x']) {
    const m = await makeCtx(samplingModel(weight), 4).getMeasure('y');
    assert.equal(m.samples.length, 4);
  }
});

test('a live coefficient can multiply an aggregate of a fixed array', async () => {
  const ctx = makeCtx(`
v = [1.0, 2.0]
a ~ Uniform(unitinterval)
m = weighted((x,p) -> p*(x + aggregate(sum, [], v[.i])), Uniform(unitinterval), a)
`, 16);
  const { samples, logWeights } = await ctx.getMeasure('m');
  const a = (await ctx.getMeasure('a')).samples;
  for (let i = 0; i < samples.length; ++i) {
    assert.ok(Math.abs(Math.exp(logWeights[i]) * samples.length - a[i]*(samples[i] + 3)) < 1e-14);
  }
});

test('computed endpoints retain their defining arithmetic in parameter support checks', async () => {
  const { materialiseMeasure } = require('../materialiser.ts');
  for (const [upper, w] of [
    ['3.0*0.1', '0.3-p'],
    ['0.1+0.2', 'ifelse(p>0.3,-1.0,1.0)*x'],
    ['sqrt(2.0)', '2.0-p^2'],
    ['sqrt(5.0)', '(5.0-p^2)*x'],
  ]) {
    const src = samplingModel(w).replace('0.1,2.0', '0.0,c');
    const ctx = makeCtx(`c = ${upper}\n${src}`, 4);
    assert.equal((await ctx.getMeasure('y')).samples.length, 4);
    for (const backend of ['is','mh']) {
      const m = await materialiseMeasure('post', ctx, { backend, chains: 1, draws: 4, warmup: 2, seed: 1 });
      assert.equal(m.fields.a.samples.length, 4);
    }
  }

  // The literal and the computed decimal have the same float but
  // different signs at the upper bound. Even sub-ulp deficits count.
  for (const [upper,w] of [
    ['0.30000000000000004', '0.3-p'],
    ['0.1+0.2', '0.3-p-1e-18'],
    ['sqrt(2.0)', '2.0-p^2-1e-18'],
    ['sqrt(2.0)+1e-18', '2.0-p^2'],
  ]) {
    const src = samplingModel(w).replace('0.1,2.0', '0.0,' + upper);
    await assert.rejects(makeCtx(src, 2).getMeasure('y'), /non-negative weight throughout/);
  }
});

test('powers of the parameter cancel products of roots before rounding', async () => {
  const { materialiseMeasure } = require('../materialiser.ts');
  for (const [upper, w] of [
    ['0.1^0.5', '0.1-p^2'],
    ['2.0^(1.0/3.0)', '2.0-p^3'],
    ['2.0^0.75', '8.0-p^4'],
    ['sqrt(2.0)*sqrt(3.0)', '6.0-p^2'],
    ['2.0^(1.0/3.0)*4.0^(1.0/3.0)', '2.0-p'],
    ['sqrt(2.0)/sqrt(3.0)', '2.0/3.0-p^2'],
  ]) {
    const source = (body: string) => `a ~ Uniform(interval(0.0,${upper}))
y ~ normalize(weighted((x,p)->${body},Uniform(unitinterval),a))
L = likelihoodof(kernelof(y,a=a),0.3)
post = bayesupdate(L,lawof(record(a=a)))`;
    const ctx = makeCtx(source(`(${w})*x`), 4);
    assert.equal((await ctx.getMeasure('y')).samples.length, 4);
    for (const backend of ['is','mh']) {
      const m = await materialiseMeasure('post', ctx, { backend, chains: 1, draws: 4, warmup: 2, seed: 1 });
      assert.equal(m.fields.a.samples.length, 4);
    }
    await assert.rejects(makeCtx(source(w + '-1e-18'), 2).getMeasure('y'), /non-negative weight throughout/);
  }
});

test('MH stays inside a prior whose endpoint makes the weight unnormalizable', async () => {
  const { materialiseMeasure } = require('../materialiser.ts');
  const { buildLogPi } = require('../mcmc-density.ts');
  const { ctx } = makeMatCtx(`
a ~ Uniform(interval(0.0, sqrt(2.0)))
y ~ normalize(weighted((x,p) -> (2.0-p^2)*exp(p*x), Uniform(unitinterval), a))
post = bayesupdate(likelihoodof(kernelof(y, a=a), 0.3), lawof(record(a=a)))`, { sampleCount: 60 });
  const m = await materialiseMeasure('post', ctx, { backend: 'mh', chains: 1, draws: 60, warmup: 30, seed: 3 });
  assert.equal(m.fields.a.samples.length, 60);
  for (const a of m.fields.a.samples) assert.ok(a > 0 && a < Math.SQRT2);

  // The factor cancels in the interior. Explicit scores still use the
  // supplied point, even when its rounded square exceeds two.
  const { likOf } = await buildLogPi(ctx, ctx.derivations.post);
  const a = Math.SQRT2 - Number.EPSILON;
  assert.ok(Math.abs(likOf({ a }) - (0.3 * a + Math.log(a / Math.expm1(a)))) < 1e-13);
  assert.throws(() => likOf({ a: Math.SQRT2 }), /non-negative weight throughout/);
});

test('fixed polynomial coefficients can cancel roots in the parameter bound', async () => {
  const { materialiseMeasure } = require('../materialiser.ts');
  for (const coefficient of ['c', '5.0+2.0*sqrt(6.0)', '5.0+2.0*6.0^0.5']) {
    const model = (delta: string) => makeCtx(`c = 5.0+2.0*sqrt(6.0)
a ~ Uniform(interval(0.0,sqrt(2.0)+sqrt(3.0)))
y ~ normalize(weighted((x,p)->(${coefficient}-p^2${delta})*x,Uniform(unitinterval),a))
L = likelihoodof(kernelof(y,a=a),0.3)
post = bayesupdate(L,lawof(record(a=a)))`, 2);
    // (sqrt(2) + sqrt(3))^2 = 5 + 2 sqrt(6).
    assert.equal((await model('').getMeasure('y')).samples.length, 2);
    await assert.rejects(model('-1e-18').getMeasure('y'), /non-negative weight throughout/);
    for (const backend of ['is','mh']) {
      const options = { backend, chains: 1, draws: 2, warmup: 2, seed: 1 };
      await assert.rejects(materialiseMeasure('post', model('-1e-18'), options), /non-negative weight throughout/);
    }
  }
});

test('fixed arithmetic still supplies numeric cuts and polynomial degrees', async () => {
  for (const weight of ['ifelse(p>c,ifelse(p<0.6100000001,-1.0,1.0),1.0)*x', '4.0-p^k-1e-18']) {
    const src = 'c = 0.6+0.01\nk = 1+1\n' + samplingModel(weight);
    await assert.rejects(makeCtx(src, 2).getMeasure('y'), /non-negative weight throughout/);
  }
});

test('a rounded integer exponent product retains the sign of its residual', async () => {
  // Both decimal exponents multiply by three to 1 in floating point.
  const draws = (e: string) => makeCtx(`a ~ Uniform(interval(0.0,2.0^${e}))
y ~ normalize(weighted((x,p)->2.0-p^3,Uniform(unitinterval),a))`, 2).getMeasure('y');
  assert.equal((await draws('0.3333333333333333')).samples.length, 2);
  await assert.rejects(draws('0.33333333333333337'), /non-negative weight throughout/);
});
