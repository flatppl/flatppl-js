'use strict';

const { test } = require('node:test');
const assert = require('node:assert/strict');
const { makeMatCtx } = require('./_materialise-helpers.ts');

const model = `K(i) = Normal(i, 1.0)
H(i) = Normal(i, 2.0)
J = joint(K, H)
L = likelihoodof(K, 1.0)
points = table(i = [1.0, 2.0])
`;

for (const [query, reason] of [
  ['logdensityof(likelihoodof(J, [1.0, 2.0]), record(i = 1.0))', /likelihood built from a joint of kernels/],
  ['densityof(likelihoodof(joint(a = K, b = H), record(a = 1.0, b = 2.0)), record(i = 1.0))',
    /likelihood built from a joint of kernels/],
  ['broadcast(logdensityof, L, points)', /broadcast of a likelihood score over parameter points/],
  ['broadcast(densityof, L, points)', /broadcast of a likelihood score over parameter points/],
  ['broadcast(fn(logdensityof(L, _)), points)', /broadcast of a likelihood score over parameter points/],
] as const) {
  test(`report the unsupported score at its query: ${query}`, async () => {
    const { ctx, built } = makeMatCtx(model + 'y = ' + query, { sampleCount: 1 });
    const errors = built.diagnostics.filter((d: any) => d.severity === 'error');
    assert.equal(errors.length, 1);
    assert.equal(errors[0].loc.start.line, 5);
    assert.match(errors[0].message, reason);
    assert.doesNotMatch(errors[0].message, /model is not invalid/);
    await assert.rejects(ctx.getMeasure('y'), { code: 'ENGINE_LIMITATION', message: reason });
  });
}

test('a joint application checks the component bodies at the supplied input type', () => {
  assert.throws(() => makeMatCtx(`v = [1.0, 2.0]
K(i) = Normal(sum(v[i] + [1.0, 2.0]), 1.0)
H(i) = Normal(i, 2.0)
J = joint(K, H)
y = logdensityof(J(i = 1), [1.0, 2.0])
`), /add: operand types real and array/);
});

test('an applied joint kernel and a single likelihood point retain their Gaussian scores', async () => {
  const { ctx, built } = makeMatCtx(model + `
a = logdensityof(J(i = 1.0), [1.0, 2.0])
b = logdensityof(L, record(i = 1.0))
`, { sampleCount: 1 });
  assert.deepEqual(built.diagnostics, []);
  assert.ok(Math.abs((await ctx.getMeasure('a')).samples[0] + Math.log(4 * Math.PI) + 0.125) < 1e-14);
  assert.ok(Math.abs((await ctx.getMeasure('b')).samples[0] + 0.5 * Math.log(2 * Math.PI)) < 1e-14);
});

const kernels = `K(a) = Normal(2.0*a, 1.0)
L0 = likelihoodof(K, 2.0)
H(a) = Normal(a, 1.0)
J = joint(p = K, q = H)
L = likelihoodof(J, record(p = 2.0, q = 1.0))
`;

for (const query of [
  'y = broadcast(a -> logdensityof(L0, record(a = a)), [1.0, 1.0])',
  'y = sum(broadcast(a -> 2.0*densityof(L0, record(a = a)), [1.0, 1.0]))',
  'score(f, l, a) = f(l, record(a = a))\ny = broadcast(score, logdensityof, L0, [1.0, 1.0])',
  'score(l, a) = logdensityof(l, record(a = a))\ny = broadcast(score, a = [1.0, 1.0], l = L0)',
  'score(a) = logdensityof(L0, record(a = a))\napply(f, a) = f(a)\ny = broadcast(apply, score, [1.0])',
]) {
  test(`follow the broadcast callback in ${query}`, async () => {
    const { ctx, built } = makeMatCtx(kernels + query, { sampleCount: 1 });
    const message = /broadcast of a likelihood score over parameter points/;
    assert.equal(built.diagnostics.length, 1);
    assert.match(built.diagnostics[0].message, message);
    await assert.rejects(ctx.getMeasure('y'), { code: 'ENGINE_LIMITATION', message });
  });
}

for (const query of [
  'y = 2.0*logdensityof(L, record(a = 1.0))',
  'x = logdensityof(L, record(a = 1.0))\ny = 2.0*x',
  'y = logdensityof(joint_likelihood(L0, L), record(a = 1.0))',
  'G = joint_likelihood(L, L0)\ny = densityof(G, record(a = 1.0))',
]) {
  test(`follow the missing joint kernel score in ${query}`, async () => {
    const { ctx, built } = makeMatCtx(kernels + query, { sampleCount: 1 });
    const message = /likelihood built from a joint of kernels/;
    assert.equal(built.diagnostics.length, 1);
    assert.match(built.diagnostics[0].message, message);
    await assert.rejects(ctx.getMeasure('y'), { code: 'ENGINE_LIMITATION', message });
  });
}

test('a named callback reaching fixed evaluation identifies the unsupported broadcast', async () => {
  const { ctx } = makeMatCtx(kernels + `score(a) = logdensityof(L0, record(a = a))
y = broadcast(score, [1.0, 1.0])
`, { sampleCount: 1 });
  await assert.rejects(ctx.getMeasure('y'), /broadcast of a likelihood score over parameter points/);
});

test('unsupported scores leave independent scalar, joint and broadcast queries usable', async () => {
  const { ctx, built } = makeMatCtx(kernels + `score(a) = logdensityof(L0, record(a = a))
bad = broadcast(a -> logdensityof(L0, record(a = a)), [1.0, 1.0])
scalar = score(1.0)
combined = logdensityof(joint_likelihood(L0, L0), record(a = 1.0))
grid = broadcast(a -> logdensityof(K(a), 2.0), [1.0, 1.0])
`, { sampleCount: 1 });
  assert.equal(built.diagnostics.length, 1);
  await assert.rejects(ctx.getMeasure('bad'), /broadcast of a likelihood score/);
  const expected = -0.5 * Math.log(2 * Math.PI);
  assert.ok(Math.abs((await ctx.getMeasure('scalar')).samples[0] - expected) < 1e-14);
  assert.ok(Math.abs((await ctx.getMeasure('combined')).samples[0] - 2 * expected) < 1e-14);
  assert.deepEqual([...(await ctx.getMeasure('grid')).samples], [expected, expected]);
});

test('a named callback with a nested likelihood identifies the failed evaluation', async () => {
  const { ctx } = makeMatCtx(kernels + `score(a) = 2.0*logdensityof(L0, record(a = a))
y = broadcast(score, [1.0, 1.0])
`, { sampleCount: 1 });
  await assert.rejects(ctx.getMeasure('y'), /likelihood score inside an expression/);
});

test('a likelihood alias and an empty broadcast need no score', async () => {
  const { ctx, built } = makeMatCtx(kernels + `other = L0
score(a) = logdensityof(other, record(a = a))
empty = broadcast(score, ones(0))
`, { sampleCount: 1 });
  assert.deepEqual([...(await ctx.getMeasure('empty')).samples], []);
  assert.deepEqual(built.diagnostics, []);
});
