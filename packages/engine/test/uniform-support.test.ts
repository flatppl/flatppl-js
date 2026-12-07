'use strict';

const { test } = require('node:test');
const assert = require('node:assert/strict');
const { makeMatCtx } = require('./_materialise-helpers.ts');

test('Uniform scores simplices and boxes using their coordinate volume', async () => {
  const { ctx } = makeMatCtx(`
    S = stdsimplex(3)
    simplex = logdensityof(Uniform(S), [0.25, 0.25, 0.5])
    outside = logdensityof(Uniform(S), [0.25, 0.25, 0.25])
    box = logdensityof(Uniform(cartpow(interval(0, 2), 2)), [1, 0.5])
    product = logdensityof(Uniform(support = cartprod(interval(-2, 1), interval(2, 4))), [0, 3])
    primitive = builtin_logdensityof(Uniform, record(support = S), [0.25, 0.25, 0.5])
  `);
  for (const [name, expected] of [
    ['simplex', Math.LN2], ['box', -Math.log(4)], ['product', -Math.log(6)], ['primitive', Math.LN2],
  ] as const) {
    assert.ok(Math.abs((await ctx.getMeasure(name)).value.data[0] - expected) < 1e-14);
  }
  assert.equal((await ctx.getMeasure('outside')).value.data[0], -Infinity);
});

test('Uniform draws simplex points and independent coordinates of a box', async () => {
  const { ctx } = makeMatCtx(`
    s, state = rand(Uniform(stdsimplex(3)), rnginit(47710))
    r, _ = rand(Uniform(cartprod(interval(0, 2), interval(3, 5))), state)
    b ~ Uniform(cartpow(interval(0, 2), 2))
    c ~ Uniform(stdsimplex(3))
  `, { sampleCount: 4096, rootSeed: 47710 });
  const s = (await ctx.getMeasure('s')).value;
  assert.deepEqual(s.shape, [3]);
  assert.ok(s.data.every((x: number) => x >= 0 && x <= 1));
  assert.ok(Math.abs(s.data.reduce((x: number, y: number) => x + y, 0) - 1) < 1e-14);
  const r = (await ctx.getMeasure('r')).value;
  assert.deepEqual(r.shape, [2]);
  assert.ok(r.data[0] >= 0 && r.data[0] <= 2 && r.data[1] >= 3 && r.data[1] <= 5);
  const b = (await ctx.getMeasure('b')).value;
  assert.deepEqual(b.shape, [4096, 2]);
  assert.ok(b.data.every((x: number) => x >= 0 && x <= 2));
  let cross = 0;
  for (let i = 0; i < 4096; i++) cross += (b.data[2 * i] - 1) * (b.data[2 * i + 1] - 1);
  // The covariance estimator around the known means has standard error 1/(3 sqrt(N)).
  assert.ok(Math.abs(cross / 4096) < 5 / (3 * Math.sqrt(4096)));
  // The Beta(1,2) coordinate has E[X²] = 1/6 and Var(X²) = 7/180.
  const c = (await ctx.getMeasure('c')).value;
  let secondMoment = 0;
  for (let i = 0; i < 4096; i++) secondMoment += c.data[3 * i] ** 2;
  assert.ok(Math.abs(secondMoment / 4096 - 1 / 6) < 5 * Math.sqrt(7 / 180 / 4096));
});

test('Uniform uses the live bounds of each box draw', async () => {
  const { ctx } = makeMatCtx(`
    a ~ Normal(0, 1)
    x ~ Uniform(cartpow(interval(a, a + 2), 2))
    p = logdensityof(Uniform(cartpow(interval(a, a + 2), 2)), [0.5, 0.5])
  `, { sampleCount: 20, rootSeed: 47710 });
  const a = (await ctx.getMeasure('a')).samples;
  const x = (await ctx.getMeasure('x')).value;
  const p = (await ctx.getMeasure('p')).samples;
  for (let i = 0; i < a.length; i++) {
    for (const coord of x.data.subarray(2 * i, 2 * i + 2)) assert.ok(coord >= a[i] && coord <= a[i] + 2);
    if (0.5 < a[i] || 0.5 > a[i] + 2) assert.equal(p[i], -Infinity);
    else assert.ok(Math.abs(p[i] + Math.log(4)) < 1e-14);
  }
});
