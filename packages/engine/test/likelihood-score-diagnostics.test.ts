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
