'use strict';

const { test } = require('node:test');
const assert = require('node:assert/strict');
const { sampleSvgd, bandwidth, kernelSteinDiscrepancy, squaredDistances } = require('../svgd.ts');
const { gaussian, random, moments, whitenedSvgd, uniformStart } = require('./_gradient-targets.ts');

// Two-sided z-test at |z| <= 5, p = 5.7e-7 per check. At most 252 checks per
// test keep the family-wise false-alarm rate below 1.5e-4.
const Z = 5;

test('a fixed bandwidth controls the SVGD kernel and final discrepancy', async () => {
  const { valueGrad } = gaussian(2, 0);
  const start = [Float64Array.of(-1, 0), Float64Array.of(1, 0)];
  const run = await sampleSvgd(valueGrad, start, random(33), { iterations: 3, bandwidth: 4 });
  assert.equal(run.diagnostics.bandwidth, 4);
  await assert.rejects(sampleSvgd(valueGrad, start, random(33), { bandwidth: 0 }), /bandwidth/);
});

/** N(1, diag(sd^2)) with sd log-spaced from 0.01 to 100. */
function anisotropic(d: number) {
  const sd = Array.from({ length: d }, (_, i) => 10 ** (-2 + 4 * i / (d - 1)));
  return { sd, mean: sd.map(() => 1), cov: (i: number, j: number) => i === j ? sd[i] ** 2 : 0,
    valueGrad: (q: Float64Array) => ({ value: -0.5 * q.reduce((s, x, i) => s + ((x - 1) / sd[i]) ** 2, 0),
      grad: Array.from(q, (x, i) => -(x - 1) / sd[i] ** 2) }) };
}

for (const [label, d, make] of [
  ['2-dimensional Gaussian, rho 0', 2, () => gaussian(2, 0)],
  ['2-dimensional Gaussian, rho 0.99, sd 1 to 3', 2, () => gaussian(2, 0.99, 1, 3)],
  ['5-dimensional Gaussian, rho 0.5', 5, () => gaussian(5, 0.5)],
  ['20-dimensional Gaussian, rho 0.5', 20, () => gaussian(20, 0.5)],
  ['5-dimensional Gaussian with scales 0.01 to 100', 5, () => anisotropic(5)],
] as [string, number, () => any][]) {
  test(`noisy SVGD from a Pathfinder start recovers the mean, covariance and a tail probability of a ${label}`, async () => {
    // The noise form keeps the product of targets invariant in continuous
    // time, so stationary particles are independent draws and the iid
    // standard error applies. Four clouds give 400 draws. Default step tau0.
    const { valueGrad, mean, cov, sd } = make();
    const draws: Float64Array[] = [];
    for (let c = 0; c < 4; c++) {
      const rng = random(20 + c);
      const r = await whitenedSvgd(valueGrad, d, rng, 100, { iterations: 500, noise: true });
      assert.equal(r.diagnostics.nonFiniteMoves, 0);
      draws.push(...r.draws);
    }
    const check = (label: string, f: (x: Float64Array) => number, truth: number) => {
      const m = moments(draws.map(f));
      assert.ok(Math.abs(m.mean - truth) <= Z * m.se, `${label}: ${m.mean} vs ${truth}, se ${m.se}`);
    };
    for (let i = 0; i < d; i++) {
      check(`mean ${i}`, x => x[i], mean[i]);
      for (let j = 0; j <= i; j++) check(`cov ${i},${j}`, x => (x[i] - mean[i]) * (x[j] - mean[j]), cov(i, j));
    }
    check('tail', x => +(x[0] - mean[0] > 1.6448536269514722 * sd[0]), 0.05);
  });
}

test('plain SVGD under-disperses N(0, I) in 20 dimensions, and the noise form is closer', async () => {
  const d = 20;
  const { valueGrad } = gaussian(d, 0, 0, 1);
  const variance = async (noise: boolean) => {
    const rng = random(5);
    const { draws } = await sampleSvgd(valueGrad, uniformStart(100, d, rng), rng, { iterations: 600, noise, stepSize: noise ? 1 : 0.05 });
    let total = 0;
    for (let i = 0; i < d; i++) total += moments(draws.map((x: Float64Array) => x[i])).variance / d;
    return total;
  };
  const plain = await variance(false), noisy = await variance(true);
  assert.ok(Math.abs(noisy - 1) < Math.abs(plain - 1), `plain ${plain}, noisy ${noisy}`);
  assert.ok(plain < 1, `plain ${plain}`);
});

test('the kernel Stein discrepancy of one particle has its closed form', () => {
  // n = 1: KSD^2 = |s|^2 + 2d/h, since the distance terms vanish.
  const x = [Float64Array.of(0.7, -1.2)], s = [Float64Array.of(-0.7, 1.2)];
  assert.ok(Math.abs(kernelSteinDiscrepancy(x, s, 3) - Math.sqrt(0.49 + 1.44 + 4 / 3)) < 1e-15);
});

test('the kernel Stein discrepancy is larger for a shifted cloud', () => {
  const rng = random(8);
  const normal = () => Math.sqrt(-2 * Math.log(1 - rng())) * Math.cos(2 * Math.PI * rng());
  const draws = Array.from({ length: 200 }, () => Float64Array.of(normal(), normal()));
  const shifted = draws.map(x => x.map(v => v + 1));
  const score = (xs: Float64Array[]) => xs.map(x => x.map(v => -v));
  const h = bandwidth(squaredDistances(draws), draws.length);
  assert.ok(kernelSteinDiscrepancy(shifted, score(shifted), h) > kernelSteinDiscrepancy(draws, score(draws), h));
});

test('SVGD bandwidth counts both directions and the diagonal in the median', () => {
  const bandwidthOf = (points: number[]) => bandwidth(squaredDistances(points.map(x => Float64Array.of(x))), points.length);
  assert.equal(bandwidthOf([0, 2]), 2 / Math.log(3));
  assert.equal(bandwidthOf([-1, 0, 2]), 1 / Math.log(4));
  assert.equal(bandwidthOf([-2, 0, 1, 4]), 6.5 / Math.log(5));
  // The repeated point makes the median zero. Four of the six off-diagonal entries are 4.
  assert.equal(bandwidthOf([0, 0, 2]), (16 / 6) / Math.log(4));
});

test('SVGD refuses one particle and guards coincident particles', async () => {
  const { valueGrad } = gaussian(2, 0, 0);
  await assert.rejects(sampleSvgd(valueGrad, [Float64Array.of(0, 0)], random(1)), /at least two particles/);
  assert.equal(bandwidth(new Float64Array(4), 2), 1);
  const same = Array.from({ length: 3 }, () => Float64Array.of(0.5, 0.5));
  for (const noise of [false, true]) {
    const r = await sampleSvgd(valueGrad, same, random(1), { iterations: 5, noise });
    assert.ok(r.draws.every((x: Float64Array) => x.every(Number.isFinite)));
  }
});

test('a non-finite score keeps that particle in place and is counted; all failing stops the run', async () => {
  const bounded = (q: Float64Array) => q[0] > 1.5 ? { value: NaN, grad: [NaN, NaN] }
    : { value: -0.5 * (q[0] ** 2 + q[1] ** 2), grad: [-q[0], -q[1]] };
  const rng = random(3);
  const r = await sampleSvgd(bounded, uniformStart(30, 2, rng).map((x: Float64Array) => x.map(v => v / 2)), rng, { iterations: 100, noise: true, stepSize: 0.5 });
  assert.ok(r.diagnostics.nonFiniteMoves > 0);
  assert.ok(r.draws.every((x: Float64Array) => x[0] <= 1.5));

  const nowhere = (q: Float64Array) => q[0] > 0 ? { value: NaN, grad: [NaN, NaN] } : { value: 0, grad: [5, 0] };
  // Coincident particles feel no repulsion, so both step across the edge.
  const start = [Float64Array.of(-0.01, 0), Float64Array.of(-0.01, 0)];
  await assert.rejects(sampleSvgd(nowhere, start, random(3), { iterations: 3, noise: false, stepSize: 1 }),
    /SVGD moved every particle to a point with a non-finite log density or gradient at iteration 1, for example \[.*\], step size 1/);
});

test('the same seed gives the same SVGD particles', async () => {
  const { valueGrad } = gaussian(3, 0.5);
  for (const noise of [false, true]) {
    const run = () => { const rng = random(4); return sampleSvgd(valueGrad, uniformStart(10, 3, rng), rng, { iterations: 20, noise }); };
    const a = await run(), b = await run();
    assert.deepEqual(a, b);
  }
});
