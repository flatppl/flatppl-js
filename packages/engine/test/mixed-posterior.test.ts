'use strict';

// §06 Posterior construction, with counting and Lebesgue factors.
// Independent oracle: integrating theta adds its unit variance to the noise.
// Given k, theta | y,k is Normal((y-k)/2, 1/sqrt(2)).
const { test } = require('node:test');
const assert = require('node:assert/strict');
const { materialiser } = require('..');
const { ctxFor } = require('./_ctx-factory.ts');
const { buildModelViewFromCtx } = require('../model-view.ts');

const model = `
theta ~ Normal(0, 1)
k ~ Bernoulli(0.3)
y ~ Normal(theta + k, 1)
K = kernelof(record(y = y), theta = theta, k = k)
L = likelihoodof(K, record(y = 1.5))
prior = lawof(record(theta = theta, k = k))
posterior = bayesupdate(L, prior)
`;

async function view(source: string) {
  const { ctx } = ctxFor(source, 128);
  return buildModelViewFromCtx(ctx, ctx.derivations.posterior);
}

function sample(source: string, backend: string, opts = {}) {
  const { ctx } = ctxFor(source, 2048);
  return materialiser.materialiseMeasure('posterior', ctx, {
    backend, seed: 3, chains: 4, walkers: null, warmup: 400, draws: 800, retainDraws: true,
    smcParticles: 3000, smcSteps: 5, amisSamples: 500, amisIters: 6, ...opts,
  });
}
function close(actual: number, expected: number, eps = 1e-12) {
  assert.ok(Math.abs(actual - expected) < eps, `${actual} ≠ ${expected} within ${eps}`);
}
const phi = (x: number) => Math.exp(-x*x/2) / Math.sqrt(2 * Math.PI);

test('the free score sums joint masses and the SMC split uses the marginal prior', async () => {
  const mv = await view(model);
  assert.equal(mv.dim, 1);
  const points = [-1.25, 0, 0.125, 3].map(x => Float64Array.of(x));
  const batch = mv.logPosteriorBatch(points);
  const { prior, lik } = mv.logPriorLikBatch(points);
  points.forEach((point, i) => {
    const x = point[0], L = 0.7 * phi(1.5 - x) + 0.3 * phi(0.5 - x);
    close(prior[i], Math.log(phi(x)));
    close(lik[i], Math.log(L));
    close(mv.logPosterior(point), Math.log(phi(x) * L));
    close(batch[i], prior[i] + lik[i]);
  });
});

for (const backend of ['mh', 'ram', 'slice', 'emcee', 'demcz', 'elliptical-slice-sampler', 'amis', 'smc', 'nested']) {
  test(backend + ' recovers the switch and both conditional means', async () => {
    const out = await sample(model, backend);
    const { theta, k } = out.fields;
    const weight = out.logWeights;
    const mass = [0, 0], sum = [0, 0];
    for (let i = 0; i < k.samples.length; i++) {
      const z = k.samples[i], w = weight ? Math.exp(weight[i]) : 1;
      assert.ok(z === 0 || z === 1);
      mass[z] += w;
      sum[z] += w * theta.samples[i];
    }
    const p0 = 0.7 * phi(1.5 / Math.SQRT2), p1 = 0.3 * phi(0.5 / Math.SQRT2);
    close(mass[1] / (mass[0] + mass[1]), p1 / (p0 + p1), 0.06);
    close(sum[0] / mass[0], 0.75, 0.13);
    close(sum[1] / mass[1], 0.25, 0.13);
    if (backend === 'amis' || backend === 'smc' || backend === 'nested') {
      close(out.diagnostics.logZ, Math.log((p0 + p1) / Math.SQRT2), 0.11);
    }
  });
}

test('nested sampling refuses to drop the parent of a conditional continuous prior', async () => {
  const src = model.replace('theta ~ Normal(0, 1)', 'theta ~ Normal(k, 1)');
  await assert.rejects(sample(src, 'nested'), /depends on discrete/);
});

test('the switch can depend on the continuous parameter and carry a zero mass', async () => {
  const src = model.replace('Normal(0, 1)', 'Beta(2, 3)').replace('Bernoulli(0.3)', 'Bernoulli(theta)');
  const mv = await view(src);
  const x = 0.2, q = Float64Array.of(Math.log(x / (1 - x)));
  const { prior, lik } = mv.logPriorLikBatch([q]);
  close(prior[0], Math.log(12 * x ** 2 * (1 - x) ** 3)); // includes logit Jacobian
  close(lik[0], Math.log((1 - x) * phi(1.5 - x) + x * phi(0.5 - x)));
  const fixed = await sample(model.replace('Bernoulli(0.3)', 'Bernoulli(1.0)'), 'mh', { draws: 50 });
  assert.ok(fixed.fields.k.samples.every((x: number) => x === 1));
});

test('categorical origins, binomial endpoints and iid blocks give the correct joint sums', async () => {
  for (const [law, offset, weights] of [
    ['Categorical([0.3, 0.7])', 1, [0.3, 0.7]],
    ['Categorical0(p = [0.3, 0.7])', 0, [0.3, 0.7]],
    ['Binomial(n = 2, p = 0.5)', 0, [0.25, 0.5, 0.25]],
    ['normalize(superpose(Bernoulli(0.5), Bernoulli(0.7)))', 0, [0.4, 0.6]],
    ['normalize(truncate(Poisson(2.0), interval(1, 3)))', 1, [0.375, 0.375, 0.25]],
    ['iid(Bernoulli(0.5), 2)', 0, [0.25, 0.5, 0.25]],
    ['iid(Bernoulli(0.5), [2, 2])', 0, [1/16, 4/16, 6/16, 4/16, 1/16]],
    ['Bernoulli.([0.3, 0.6])', 0, [0.28, 0.54, 0.18]],
  ] as const) {
    const vector = law.startsWith('iid') || law.startsWith('Bernoulli.');
    const src = model.replace('Bernoulli(0.3)', law).replace('theta + k', vector ? 'theta + sum(k)' : 'theta + k');
    const mv = await view(src);
    assert.equal(mv.dim, 1);
    const L = weights.reduce((s: number, w: number, k: number) => s + w * phi(1.5 - offset - k), 0);
    close(mv.logPosterior(Float64Array.of(0)), Math.log(phi(0) * L));
  }
});

test('a renamed switch uses its record label in the prior, likelihood and output', async () => {
  const src = model.replace('k ~', 'flag ~').replace('theta + k', 'ifelse(flag, theta + 1.0, theta)')
    .replace(/k = k/g, 'k = flag');
  const mv = await view(src);
  assert.deepEqual(mv.names, ['theta', 'flag']);
  close(mv.logPosterior(Float64Array.of(0)), Math.log(phi(0) * (0.7 * phi(1.5) + 0.3 * phi(0.5))));
  const out = await sample(src, 'mh');
  assert.ok(out.fields.k.samples.includes(1) && out.fields.k.samples.includes(0));
  assert.ok(out.diagnostics.perParam.k.essBulk > 0);
  assert.equal(out.diagnostics.rawChains.k.length, 4);
});

test('finite support uses the value of each atom in both scoring and sampling', async () => {
  for (const [law, a, b] of [
    ['ksuperpose(Dirac, [0.7,0.3], value=[1,3])', 1, 3],
    ['ksuperpose(Dirac, [0.7,0.3], value=[0.5,2.5])', 0.5, 2.5],
    ['pushfwd(fn(0.5*_), Bernoulli(0.3))', 0, 0.5],
    ['locscale(Bernoulli(0.3),1.0,2.0)', 1, 3],
    ['Dirac(1.5)', 1.5, 1.5],
  ] as const) {
    const src = model.replace('Bernoulli(0.3)', law);
    const mv = await view(src);
    assert.ok(mv.hasDiscrete);
    close(mv.logPosterior(Float64Array.of(0)), Math.log(phi(0) * (0.7 * phi(1.5-a) + 0.3 * phi(1.5-b))));
    const out = await sample(src, 'smc');
    assert.ok(out.fields.k.samples.every((x: number) => x === a || x === b));
  }
  const src = model.replace('Bernoulli(0.3)', 'iid(pushfwd(fn(-_), Bernoulli(0.3)), 3)').replace('theta + k','theta + k[1]');
  close((await view(src)).logPosterior(Float64Array.of(0)), Math.log(phi(0) * (0.7 * phi(1.5) + 0.3 * phi(2.5))));
});

test('an integer image can include negative values without acquiring a continuous density', async () => {
  const mv = await view(model.replace('Bernoulli(0.3)', 'pushfwd(fn(_ - 1), Bernoulli(0.3))'));
  assert.ok(mv.hasDiscrete);
  close(mv.logPosterior(Float64Array.of(0)), Math.log(phi(0) * (0.7 * phi(2.5) + 0.3 * phi(1.5))));
});

test('a finite discrete posterior with no continuous coordinates draws from its exact table', async () => {
  const src = model.replace('theta ~ Normal(0, 1)', '').replace('theta + k', 'k').replace(/theta = theta, /g, '');
  const m = await sample(src, 'mh');
  assert.equal(m.diagnostics.method, 'enumeration');
  assert.equal(m.diagnostics.acceptRate, undefined);
  const p1 = 0.3 * phi(0.5), p0 = 0.7 * phi(1.5);
  const k = m.fields.k.samples;
  close(k.reduce((a: number, b: number) => a + b, 0) / k.length, p1 / (p0 + p1), 0.04);
});

test('a product above the enumeration budget updates its integer sites and replays its seed', async () => {
  const src = model.replace('Bernoulli(0.3)', 'iid(Bernoulli(0.5), 9)').replace('theta + k', 'theta + sum(k)').replace('1.5', '4.5');
  const first = await sample(src, 'mh');
  const k = first.fields.k.value.data;
  assert.deepEqual(k, (await sample(src, 'mh')).fields.k.value.data);
  assert.ok(k.every((x: number) => x === 0 || x === 1));
  // Complementing all nine switches and negating theta preserves the density.
  close(k.reduce((a: number, b: number) => a + b, 0) / k.length, 0.5, 0.04);
  for (let j = 0; j < 9; j++) {
    assert.ok(k.some((v: number, i: number) => i < 9 * 800 && i % 9 === j && v !== k[j]));
  }
});

test('Poisson counts stay on the unbounded lattice under MH, tempered SMC and AMIS', async () => {
  const src = model.replace('Bernoulli(0.3)', 'Poisson(3.0)');
  let sum = 0, mass = 0, p = 1;
  for (let k = 0; k < 40; k++) {
    const w = p * phi((1.5 - k) / Math.SQRT2);
    mass += w; sum += k * w; p *= 3 / (k + 1);
  }
  for (const backend of ['mh', 'smc', 'amis']) {
    const out = await sample(src, backend);
    const k = out.fields.k.samples;
    assert.ok(k.every((v: number) => Number.isInteger(v) && v >= 0));
    let total = 0, weighted = 0;
    for (let i = 0; i < k.length; i++) {
      const w = out.logWeights ? Math.exp(out.logWeights[i]) : 1;
      total += w;
      weighted += w * k[i];
    }
    close(weighted / total, sum / mass, 0.15);
    if (backend === 'amis') close(out.diagnostics.logZ, Math.log(mass / Math.SQRT2) - 3, 0.11);
  }
});
