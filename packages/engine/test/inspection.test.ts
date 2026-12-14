'use strict';
const { test } = require('node:test');
const assert = require('node:assert/strict');
const { reweight, axisPath, axesFor, createInspector, projection } = require('../inspection.ts');

test('inspect retains the weighted joint draw and changes only the chosen field', async () => {
  const domain = { set: 'record', fields: ['theta', 'eta'].map((name) => ({ name, set: { set: 'reals' } })) };
  const source = `theta ~ Normal(0.0,2.0)
eta ~ Normal(0.0,1.0)
x=[2.0,4.0]
reference=(theta=x[1],eta=x[2]/2)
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
  assert.deepEqual(s.presets, [{ name: 'reference', values: { theta: 2, eta: 2 } }]);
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

test('fixed summaries use the full weighted posterior and stay fixed during a profile', async () => {
  const domain = { set: 'record', fields: ['alpha', 'beta', 'gamma'].map((name) => ({ name, set: { set: 'reals' } })) };
  const source = `alpha ~ Normal(0,1)
beta ~ Normal(0,1)
gamma ~ Normal(0,1)
P=lawof((alpha=alpha,beta=beta,gamma=gamma))
y ~ Normal(alpha+beta+gamma,1)
K=kernelof(y,alpha,beta,gamma)
post=bayesupdate(likelihoodof(K,2.0),P)`;
  const compiled = `point=elementof(cartprod(alpha=reals,beta=reals,gamma=reals))
inputs=point
prior=-0.5*(point.alpha^2+point.beta^2+point.gamma^2)
obs=-0.5*(2.0-point.alpha-point.beta-point.gamma)^2
outputs=(total=prior+obs,prior=prior,likelihood=obs,term0=prior,term1=obs)`;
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
    fields: { alpha: field(0, 1, 2), beta: field(1, 3, 7), gamma: field(-1, 0, 1) },
    logWeights: Float64Array.of(0.6, 0.25, 0.15).map(Math.log),
  };
  const run = await createInspector({ source, name: 'post', opts: {}, measure }, load);
  const mean = await run({ index: 2, fixed: { beta: 'mean' }, resolution: 9 });
  assert.equal(mean.medianIndex, 0);
  assert.ok(Math.abs(mean.anchor.beta - 2.4) < 1e-12);
  assert.deepEqual(mean.reference, { alpha: 2, beta: 7, gamma: 1 });
  assert.equal(mean.resolution, 9);
  for (const [q, beta] of [
    [0.5, 1],
    [0.75, 3],
    [0.99, 7],
    [0.81, 3],
  ]) {
    const scan = await run({ index: 0, fixed: { beta: { q } } });
    assert.deepEqual(scan.anchor, { alpha: 0, beta, gamma: -1 });
    assert.deepEqual(scan.anchorValues, [0, beta, -1]);
  }
  const scan = await run({ index: 1, fixed: { beta: { q: 0.75 } }, lo: 0, hi: 2, resolution: 7, profile: 'total' });
  assert.deepEqual(scan.profile.free, ['gamma']);
  assert.equal(scan.x.length, 7);
  for (const [i, x] of scan.x.entries()) {
    // At fixed beta=3, gamma maximizes the joint at -(1 + alpha)/2.
    const gain = ((1 + x) / 2) ** 2;
    assert.ok(Math.abs(scan.profile.delta[i] - scan.total[i] - gain) < 1e-8);
  }
  const point = await run({ point: { alpha: 5, beta: 2, gamma: -2 }, fixed: { beta: { q: 0.75 } } });
  assert.equal(point.anchor.beta, 3);
  assert.equal(point.anchorX, 5);
  assert.deepEqual(point.samples, [0, 1, 2]);
  assert.deepEqual((await run({ index: 2 })).anchor, { alpha: 2, beta: 7, gamma: 1 });
  await assert.rejects(run({ fixed: { beta: { q: 1.2 } } }), /quantile/);
  await assert.rejects(run({ fixed: { beta: NaN } }), /beta/);
  await assert.rejects(run({ resolution: 2 }), /three grid points/);
  const prior = await createInspector({ source, name: 'post', opts: {}, measure, label: 'Prior' }, load);
  await assert.rejects(prior({ fixed: { beta: 'mean' } }), /posterior draws/);
});

test('a pinned simplex coordinate stays constant when the scan redistributes the rest', () => {
  const [a] = axesFor({ set: 'stdsimplex', n: 3 }, 'p');
  const fixed = new Set(['p[2]']);
  const path = axisPath(a, [0.25, 0.25, 0.5], undefined, fixed);
  assert.equal(path.hi, 0.75);
  assert.deepEqual(path.at(0.5), [0.5, 0.25, 0.25]);
  assert.throws(() => axisPath(a, [0.25, 0.25, 0.5], undefined, new Set(['p[2]', 'p[3]'])), /preserve the sum/);
});
