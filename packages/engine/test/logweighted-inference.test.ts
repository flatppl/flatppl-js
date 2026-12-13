'use strict';

const { test } = require('node:test');
const assert = require('node:assert/strict');
const { createWorkerHandler } = require('../worker.ts');

const model = `
theta ~ Normal(0, 1)
prior = lawof((theta = theta))
observed = joint(y = Normal(theta, 1))
K = functionof(observed, theta = theta)
post = bayesupdate(likelihoodof(K, (y = 3.0)), prior)
score(x) = logdensityof(Normal(x, 1), 3.0)
weight(p) = score(p.theta)
weighted_post = logweighted(weight, prior)
`;

async function run(source: string, name: string, backend: string) {
  const worker = createWorkerHandler();
  worker.handle({ type: 'init', seed: 12 });
  const reply = await worker.handle({ type: 'mcmcRun', source, name, seed: 12, sampleCount: 2000,
    inferenceOpts: { backend, chains: 4, warmup: 500, draws: 500, amisIters: 8, amisSamples: 250, seed: 12 } });
  if (reply.type === 'error') throw new Error(reply.message);
  assert.equal(reply.type, 'mcmcResult');
  return reply.measure;
}

for (const backend of ['ram', 'amis']) {
  test(backend + ' samples equivalent bayesupdate and logweighted Normal targets', async () => {
    for (const name of ['post', 'weighted_post']) {
      const m = await run(model, name, backend);
      assert.equal(m.diagnostics.method, backend);
      assert.equal(m.diagnostics.nSamples, 2000);
      assert.equal(m.logWeights, null);
      const samples = m.fields.theta.samples;
      const mean = samples.reduce((a: number, x: number) => a + x, 0) / samples.length;
      const variance = samples.reduce((a: number, x: number) => a + (x - mean) ** 2, 0) / samples.length;
      // Normal(0,1) times Normal(3 | theta,1) normalizes to Normal(1.5, sqrt(0.5)).
      assert.ok(Math.abs(mean - 1.5) < 0.1, name + ' mean ' + mean);
      assert.ok(Math.abs(variance - 0.5) < 0.09, name + ' variance ' + variance);
      if (backend === 'amis') {
        // Marginal evidence is Normal(3 | 0, sqrt(2)).
        assert.ok(Math.abs(m.diagnostics.logZ + 0.5 * Math.log(4 * Math.PI) + 2.25) < 0.1);
      }
    }
  });
}

test('retained runs keep every chain draw or weighted proposal in sampler order', async () => {
  for (const backend of ['ram', 'amis', 'smc', 'nested']) {
    const reply = await createWorkerHandler().handle({
      type: 'mcmcRun', source: model, name: backend === 'amis' ? 'weighted_post' : 'post', seed: 12, sampleCount: 17,
      inferenceOpts: { backend, chains: 2, warmup: 100, draws: 80, amisIters: 4, amisSamples: 100,
        smcParticles: 240, smcSteps: 12, nLive: 50, seed: 12, retainDraws: true },
    });
    assert.equal(reply.type, 'mcmcResult', reply.message);
    const m = reply.measure;
    const values = m.fields.theta.samples;
    assert.equal(values.length, m.diagnostics.nSamples);
    assert.ok(values.length > 17);
    if (backend === 'ram') {
      assert.equal(m.diagnostics.chainCount, 2);
      assert.deepEqual(values, Float64Array.from(m.diagnostics.rawChains.theta.flatMap((chain: Float64Array) => [...chain])));
    }
    if (backend === 'amis' || backend === 'nested') {
      assert.equal(m.logWeights.length, values.length);
      const weights = m.logWeights.map(Math.exp);
      const mass = weights.reduce((s: number,w: number) => s+w, 0);
      const mean = values.reduce((s: number,x: number,i: number) => s + x*weights[i], 0) / mass;
      assert.ok(Math.abs(mean - 1.5) < 0.3, backend + ' mean ' + mean);
    } else assert.equal(m.logWeights, null);
  }
});

test('explicit IS keeps the prior atoms and their log weights', async () => {
  const m = await run('x ~ Normal(0, 1)\nw(p) = -0.5 * (p.x - 3)^2\npost = logweighted(w, lawof((x=x)))', 'post', 'is');
  assert.ok(m.logWeights && m.logWeights.length === 2000);
  assert.ok(new Set(m.logWeights).size > 1);
  assert.equal(m.diagnostics, undefined);
});

test('logweights receive the scalar variate and the public labels of record variates', async () => {
  const m = await run('w(x) = -0.5 * (x - 3)^2\npost = logweighted(w, Normal(0, 1))', 'post', 'amis');
  const renamed = await run(`
x ~ Normal(0, 1)
a = 2*x
prior = lawof((observed = a, coordinate = x))
w(p) = -0.5 * (p.observed - 3)^2
post = logweighted(w, prior)
`, 'post', 'amis');
  const mean = (v: Float64Array) => v.reduce((a, x) => a + x, 0) / v.length;
  assert.ok(Math.abs(mean(m.samples) - 1.5) < 0.1);
  // x | 3 ~ Normal(6/5, sqrt(1/5)) for observation noise 1 and slope 2.
  assert.ok(Math.abs(mean(renamed.fields.coordinate.samples) - 1.2) < 0.1);
  assert.deepEqual(renamed.fields.observed.samples, renamed.fields.coordinate.samples.map((x: number) => 2 * x));
});

test('matrix logweights score and return the original axes', async () => {
  const post = await run('w(m) = -0.5 * (m[1,2]-3)^2\npost = logweighted(w, iid(Normal(0,1),[2,2]))', 'post', 'amis');
  assert.deepEqual(post.dims, [2, 2]);
  const means = [0, 0, 0, 0];
  post.samples.forEach((value: number, i: number) => { means[i % 4] += value / 2000; });
  for (const [i, expected] of [0, 1.5, 0, 0].entries()) {
    assert.ok(Math.abs(means[i] - expected) < 0.1, 'coordinate ' + i + ': ' + means[i]);
  }
});

test('an unretained stochastic input to a logweight requests marginalization', async () => {
  const src = 'x ~ Normal(0,1)\nz ~ Normal(0,1)\nw(r) = -0.5*(r.x-z)^2\npost = logweighted(w, lawof((x=x)))';
  await assert.rejects(run(src, 'post', 'ram'), /marginalises the stochastic ancestor\(s\) z/);
});

test('QR data preparation stays outside the proposal score', async (t: any) => {
  const density = require('../density.ts');
  const { walkIR } = require('../ir-walk.ts');
  const prepare = density._prepareFixedDensityN;
  let checked = false;
  t.mock.method(density, '_prepareFixedDensityN', (body: any, obs: any, env: any) => {
    if (body.op === 'logweighted') {
      walkIR(body, (n: any) => assert.notEqual(n.op, 'qr'));
      checked = true;
    }
    return prepare(body, obs, env);
  });
  const result = await run(`
X = rowstack([[3.0], [4.0]])
decomposition = qr(X)
y = [3.0, 4.0]
projected = transpose(decomposition.Q) * y
offset = sum((y - decomposition.Q * projected) .^ 2)
w(x) = -0.5 * (offset + sum((projected - decomposition.R * [x]) .^ 2))
post = logweighted(w, Normal(0, 1))
`, 'post', 'ram');
  assert.ok(checked);
  // y = X: with unit noise and a standard Normal prior, the mean is 25/26.
  const draws = result.samples;
  const mean = draws.reduce((s: number, x: number) => s + x, 0) / draws.length;
  assert.ok(Math.abs(mean - 25 / 26) < 0.05, 'posterior mean ' + mean);
});
