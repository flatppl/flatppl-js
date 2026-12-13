'use strict';

const { test } = require('node:test');
const assert = require('node:assert/strict');
const { ballStep, linkedStep, sampleBallsChain } = require('../balls.ts');
const { whitening } = require('../sampler-whitening.ts');
const { REGISTRY } = require('../sampler-registry.ts');
const { gaussian, moments, random, uniformStart } = require('./_gradient-targets.ts');
const { makeBulkUniformPrngAdapter } = require('../sampler.ts');
const { stateFromKey } = require('../rng.ts');
const { essBulk, splitRHat } = require('../diagnostics.ts');

type Vector = Float64Array;

test('BaLLS samples the exact conditional on a Gaussian sphere with one gradient', async () => {
  const { valueGrad } = gaussian(3, 0, 0, 1);
  const candidates = 4096;
  const points: Vector[] = [], centres: Vector[] = [];
  const chain = await sampleBallsChain((c: Vector) => {
    centres.push(c);
    return valueGrad(c);
  }, (x: Vector) => {
    points.push(x);
    return valueGrad(x).value;
  }, new Float64Array(3), random(53), { warmup: 0, draws: 1, radius: 1, candidates });
  assert.equal(centres.length, 1);
  assert.equal(points.length, candidates + 1);
  assert.ok(Math.abs(chain.diagnostics.candidateEss - (candidates + 1)) < 1e-8);

  // From x=0, ||c||=r and κ=r². In 3D the cosine has density proportional
  // to exp(κ w) on [-1,1], with mean coth(κ) − 1/κ. These proposals are
  // independent conditional on c. Exclude the old point from this check.
  const c = centres[0], kappa = c.reduce((s, v) => s + v * v, 0);
  const cosines = points.slice(1).map(x => {
    const delta = x.map((v, i) => v - c[i]);
    assert.ok(Math.abs(Math.hypot(...delta) - Math.sqrt(kappa)) < 1e-12);
    return -delta.reduce((s, v, i) => s + v * c[i], 0) / kappa;
  });
  const { mean, se } = moments(cosines);
  assert.ok(Math.abs(mean - (1 / Math.tanh(kappa) - 1 / kappa)) < 5 * se);
});

test('BaLLS cancels the quadratic for matching covariance and Fisher factors', async () => {
  // Covariance [[1,1],[1,4]], precision [[4,-1],[-1,1]]/3.
  const { valueGrad } = gaussian(2, 0.5);
  for (const settings of [
    { metric: 'fixed', inverseMetric: [[1, 1], [1, 4]] },
    { metric: 'fisher', fisherFactor: Float64Array.of(2 / Math.sqrt(3), 0, -0.5 / Math.sqrt(3), 0.5) },
  ]) {
    const { diagnostics } = await sampleBallsChain(valueGrad, (x: Vector) => valueGrad(x).value,
      Float64Array.of(0, 0), random(123), { ...settings, warmup: 0, draws: 100 });
    assert.ok(Math.abs(diagnostics.candidateEss - (diagnostics.candidates + 1)) < 1e-10);
    assert.equal(diagnostics.moveRate, 1);
  }
});

test('one BaLLS transition preserves a curved target under a moving BFGS metric', () => {
  // Independent stationary starts avoid burn-in and autocorrelation.
  // X and Z are independent standard Normals, Y = (X²−1)/2 + 0.4 Z.
  const rng = random(70);
  const normal = REGISTRY.Normal.randFn.factory(0, 1, { prng: rng });
  const residual = ([x, y]: Vector) => y - (x * x - 1) / 2;
  const score = (q: Vector) => -0.5 * (q[0] ** 2 + residual(q) ** 2 / 0.16);
  const valueGrad = (q: Vector) => {
    const g = residual(q) / 0.16;
    return { value: score(q), grad: [q[0] * (g - 1), -g] };
  };
  const map = whitening(new Float64Array(2), Float64Array.of(1, 0.25, 0.25, 0.5), true);
  const position = Float64Array.of(0.5, -0.2);
  const anchor = { position, grad: Float64Array.from(valueGrad(position).grad) };
  const n = 16384;
  for (const candidates of [1, 2]) {
    const step = ballStep(valueGrad, score, 2, candidates, rng);
    let xx = 0, zz = 0, sumZ = 0;
    for (let i = 0; i < n; i++) {
      const x = normal(), start = Float64Array.of(x, (x * x - 1) / 2 + 0.4 * normal());
      const { position: q } = step(start, score(start), 1.5, map, anchor);
      const z = residual(q) / 0.4;
      xx += q[0] ** 2;
      zz += z * z;
      sumZ += z;
    }
    // Both sums of squares have a chi-squared law with n degrees of freedom.
    for (const sum of [xx, zz]) assert.ok(Math.abs(sum - n) < 5 * Math.sqrt(2 * n));
    assert.ok(Math.abs(sumZ) < 5 * Math.sqrt(n));
  }
});

test('BaLLS explores a short interval even when the centre lies outside it', async () => {
  const score = ([x]: Vector) => x > 0 && x < 1 ? 0 : -Infinity;
  const { draws, diagnostics } = await sampleBallsChain((x: Vector) => ({ value: score(x), grad: [0] }),
    score, Float64Array.of(0.5), random(3), { warmup: 0, radius: 1, draws: 2000 });
  const values = draws.map(([x]: Vector) => x);
  assert.ok(values.every((x: number) => x > 0 && x < 1));
  assert.ok(Math.min(...values) < 0.05 && Math.max(...values) > 0.95);
  assert.equal(diagnostics.uniformCentres, draws.length);
  assert.ok(diagnostics.scoreEvaluations <= 1 + draws.length);
});

test('BaLLS rejects an unusable radius or a mismatched fixed geometry', async () => {
  const { valueGrad } = gaussian(2, 0);
  const run = (options: object) => sampleBallsChain(valueGrad, (x: Vector) => valueGrad(x).value,
    new Float64Array(2), random(8), { draws: 1, warmup: 0, ...options });
  await assert.rejects(run({ radius: 1e-200 }), /centre variance/);
  await assert.rejects(run({ metric: 'unit', inverseMetric: [1, 2] }), /does not match/);
  await assert.rejects(run({ metric: 'fixed', inverseMetric: [[1, 2], [2, 1]] }), /positive definite/);
});

test('BaLLS warmup resolves scales a thousandfold apart', async () => {
  const score = ([x, y]: Vector) => -0.5 * (x * x + 1e6 * y * y);
  const valueGrad = (q: Vector) => ({ value: score(q), grad: [-q[0], -1e6 * q[1]] });
  const { draws } = await sampleBallsChain(valueGrad, score, Float64Array.of(0.5, 0.5), random(3), { metric: 'dense' });
  for (const [i, scale] of [1, 0.001].entries()) {
    const { variance } = moments(draws.map((q: Vector) => q[i] / scale));
    assert.ok(Math.abs(variance - 1) < 0.25, String(variance));
  }
});

test('one linked BaLLS step preserves a correlated Gaussian', () => {
  const d = 16, rho = 0.85, n = 2048;
  const rng = makeBulkUniformPrngAdapter(stateFromKey(423, 29), 1024);
  const normal = REGISTRY.Normal.randFn.factory(0, 1, { prng: rng });
  const { valueGrad } = gaussian(d, rho, 0, 1);
  const score = (q: Vector) => valueGrad(q).value;
  const step = linkedStep(valueGrad, score, d, 2, rng);
  const map = { ...whitening(new Float64Array(d), new Float64Array(d).fill(1), false), travel: 1.5 };
  let total = 0, moved = 0;
  for (let i = 0; i < n; i++) {
    // Independent stationary starts isolate the path weights from warmup.
    const x = new Float64Array(d);
    x[0] = normal();
    for (let j = 1; j < d; j++) x[j] = rho * x[j - 1] + Math.sqrt(1 - rho * rho) * normal();
    const next = step(x, score(x), 0.75, map);
    total -= 2 * score(next.position);
    if (next.position !== x) moved++;
  }
  // The sum of squared Mahalanobis distances has a chi-squared law.
  assert.ok(moved > n / 4);
  assert.ok(Math.abs(total - n * d) < 5 * Math.sqrt(2 * n * d), String(total));
});

test('linked BaLLS compares refined starts and keeps the best finite point', async () => {
  // The left mode scores -2. The right trial starts at -4.5 but climbs
  // to the higher mode at 20. A later invalid trial cannot displace it.
  const d = 40;
  const at = (x: number) => {
    const q = new Float64Array(d);
    q[0] = x;
    return q;
  };
  const { valueGrad } = gaussian(d, 0, 0, 1);
  const target = (q: Vector) => {
    const z = q.slice();
    z[0] -= q[0] < 0 ? -20 : 20;
    const { value, grad } = valueGrad(z);
    return { value: value - (q[0] < 0 ? 2 : 0), grad };
  };
  const run = (x: number, rng: () => number, drawStart?: () => Vector) =>
    sampleBallsChain(target, (q: Vector) => target(q).value, at(x), rng, { warmup: 250, draws: 4 }, drawStart);
  const rng = random(42), reference = random(42);
  const starts = [23, NaN];
  const ranked = await run(-20, rng, () => {
    // Proposals must use the same stream as if drawn before warmup.
    assert.equal(rng(), reference());
    return at(starts.shift() ?? -20);
  });
  const expected = await run(20, reference);
  assert.deepEqual(ranked.draws, expected.draws);
  assert.ok(ranked.diagnostics.gradientEvaluations > expected.diagnostics.gradientEvaluations);
});

test('BaLLS explores the long axis of a large correlated Gaussian', async () => {
  const d = 80, rho = 0.9;
  const { valueGrad, sd } = gaussian(d, rho, 0, 10);
  const chains: Vector[] = [];
  for (let seed = 1; seed <= 4; seed++) {
    const rng = makeBulkUniformPrngAdapter(stateFromKey(seed, 29), 1024);
    const [start] = uniformStart(1, d, rng);
    const { draws } = await sampleBallsChain(valueGrad, (q: Vector) => valueGrad(q).value,
      start, rng, { warmup: 500, draws: 1000 });
    chains.push(Float64Array.from(draws, (q: Vector) => q.reduce((s, x, i) => s + x / sd[i], 0)));
  }
  // The sum of standardised coordinates has d unit variances and d−k
  // pairs at each lag k. Marginal variances alone miss a stuck long axis.
  let expected = d;
  for (let k = 1; k < d; k++) expected += 2 * (d - k) * rho ** k;
  const { variance } = moments(chains.flatMap(q => [...q]));
  assert.ok(Math.abs(variance / expected - 1) < 0.25, String(variance));
  assert.ok(splitRHat(chains) < 1.05);
  assert.ok(essBulk(chains) > 100);
});
