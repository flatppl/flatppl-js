'use strict';

// §06 applies the non-negative weight requirement to each sample, including
// the samples used to estimate a normalizer for a density query.

const { test } = require('node:test');
const assert = require('node:assert/strict');

const { makeMatCtx } = require('./_materialise-helpers.ts');

function makeCtx(source: string, sampleCount = 8192) {
  return makeMatCtx(source, { sampleCount, rootSeed: 0xBEEF01 }).ctx;
}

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
