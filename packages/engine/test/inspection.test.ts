'use strict';
const { test } = require('node:test');
const assert = require('node:assert/strict');
const { reweight, axisPath, axesFor, createInspector, projection } = require('../inspection.ts');

test('inspect retains the weighted joint draw and changes only the chosen field', async () => {
  const domain = { set: 'record', fields: ['theta', 'eta'].map((name) => ({ name, set: { set: 'reals' } })) };
  const source = `theta ~ Normal(0.0,2.0)
eta ~ Normal(0.0,1.0)
P=lawof((theta=theta,eta=eta))
y ~ iid(Normal(theta+eta,1.0),2)
K=kernelof(y,theta,eta)
post=bayesupdate(likelihoodof(K,[1.0,3.0]),P)`;
  const compiled = `point = elementof(cartprod(theta=reals,eta=reals))
inputs = point
prior = -0.125 * point.theta^2 - 0.5 * point.eta^2
residual = [1.0,3.0] .- (point.theta + point.eta)
obs = -0.5 .* residual .* residual
outputs = (total=prior+sum(obs),prior=prior,likelihood=sum(obs),term0=prior,term1=obs)`;
  const load = async () => ({
    prepare_inference_target: () =>
      JSON.stringify({
        domain,
        source: compiled,
        terms: [
          ['prior', 'P'],
          ['likelihood', 'obs'],
        ],
      }),
  });
  const field = (...v: number[]) => ({ samples: Float64Array.from(v) });
  const measure = {
    fields: { theta: field(0, 1, 2), eta: field(0.5, 2, -1) },
    logWeights: Float64Array.of(0, -10, -10),
  };
  const run = await createInspector({ source, name: 'post', opts: {}, measure }, load);
  const s = await run({ quantity: 'theta', lo: 0, hi: 2 });
  assert.deepEqual(s.anchor, { theta: 0, eta: 0.5 });
  for (const [j, x] of s.x.entries()) {
    assert.ok(Math.abs(s.total[j] - (3 * x - 1.125 * x * x)) < 1e-10);
    assert.ok(Math.abs(s.blocks[1].values[1][j] - (2.5 * x - 0.5 * x * x)) < 1e-10);
  }
  assert.equal((await run({ quantity: 'theta', index: 2 })).anchor.eta, -1);
  assert.equal(s.profile, undefined);
  const unchanged = await run({ quantity: 'theta', alternative: { source, opts: {} } });
  assert.deepEqual(unchanged.original, unchanged.estimate);
  assert.ok(Math.abs(unchanged.ess - unchanged.before) < 1e-8);
  const post = await run({ quantity: 'theta', lo: 0, hi: 2, profile: 'total' });
  const mle = await run({ quantity: 'theta', lo: 0, hi: 2, profile: 'likelihood' });
  for (const [j, x] of post.x.entries()) {
    const z = (4 - 2 * x) / 3; // conditional optimum of eta
    const gain = 1.5 * (z - 0.5) ** 2;
    assert.ok(Math.abs(post.profile.delta[j] - s.total[j] - gain) < 1e-8);
    assert.ok(Math.abs(mle.profile.delta[j] - 2.25) < 1e-8);
  }
});

test('simplex paths preserve the sum, either in ratio or by a selected adjustment', () => {
  const [a] = axesFor({ set: 'stdsimplex', n: 3 }, 'p');
  const p = [0.2, 0.3, 0.5];
  const q = axisPath(a, p).at(0.6);
  assert.ok(Math.abs(q[1] - 0.15) < 1e-12);
  assert.ok(Math.abs(q[2] - 0.25) < 1e-12);
  const path = axisPath(a, p, 'p[2]');
  assert.equal(path.hi, 0.5);
  assert.equal(path.at(0.4)[2], 0.5);
  assert.deepEqual(p, [0.2, 0.3, 0.5]);
});

test('a reciprocal changes the density in the new units and a fold keeps the original coordinate', () => {
  const path = axisPath(axesFor({ set: 'reals' }, 'rate')[0], 2);
  const mapped = projection(path, [1, 2, 4], (x: number) => 1 / x, true);
  assert.deepEqual(mapped.x, [1, 0.5, 0.25]);
  assert.ok(Math.abs(mapped.jac[2] - 2 * Math.log(2)) < 1e-8);
  assert.equal(projection(path, [-1, 0, 1], (x: number) => x * x, true).projected, false);
});

test('importance estimates retain unequal weights and use stable score ratios', () => {
  const result = reweight(Float64Array.of(1001, 1000, 1000 + Math.log(3), -Infinity), [0, 0.25, 0.5, 0.25]);
  assert.ok(Math.abs(result.weights[1] - 1 / 7) < 1e-12);
  assert.ok(Math.abs(result.ess - 49 / 37) < 1e-12);
  assert.equal(result.weak, true);
  assert.throws(() => reweight(Float64Array.of(-Infinity, -Infinity)), /overlap/);
});
