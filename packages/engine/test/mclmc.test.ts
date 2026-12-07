'use strict';

const { test } = require('node:test');
const assert = require('node:assert/strict');
const { sampleMclmcChain } = require('../mclmc.ts');
const { essBulk } = require('../diagnostics.ts');
const { gaussian: shifted, random } = require('./_gradient-targets.ts');

const gaussian = (d: number, rho: number) => shifted(d, rho, 0);

async function chains(valueGrad: any, d: number, options: any, count = 4) {
  const out: Float64Array[][] = [];
  const diagnostics = [];
  for (let c = 0; c < count; c++) {
    const r = await sampleMclmcChain(valueGrad, new Float64Array(d).fill(0.5), random(10 + c), options);
    out.push(r.draws);
    diagnostics.push(r.diagnostics);
  }
  return { draws: out, diagnostics };
}

/** Pooled mean of f, and its Monte Carlo standard error from the multi-chain bulk ESS. */
function estimate(draws: Float64Array[][], f: (x: Float64Array) => number) {
  const series = draws.map(chain => Float64Array.from(chain, f));
  let n = 0, sum = 0, sq = 0;
  for (const s of series) for (const x of s) { n++; sum += x; sq += x * x; }
  const mean = sum / n;
  const variance = (sq - n * mean * mean) / (n - 1);
  return { mean, se: Math.sqrt(variance / essBulk(series)) };
}

// Each check is a two-sided z-test at |z| <= 5 (p = 5.7e-7). The largest
// test below makes 252 checks, so the family-wise false-alarm rate stays
// below 1.5e-4. At energyErrorTarget 1e-5 the step-size bias of the second
// moments is under 2% (probed on these targets), below 5 standard errors.
const Z = 5;

for (const [d, rho] of [[2, 0], [5, 0], [20, 0], [2, 0.8], [5, 0.5], [20, 0.5]] as [number, number][]) {
  test(`MCLMC recovers the mean, covariance and a tail probability of a ${d}-dimensional Gaussian, rho ${rho}`, async () => {
    const { valueGrad, sd, cov } = gaussian(d, rho);
    const { draws } = await chains(valueGrad, d, { draws: 4000, warmup: 1500, energyErrorTarget: 1e-5 });
    for (let i = 0; i < d; i++) {
      const m = estimate(draws, x => x[i]);
      assert.ok(Math.abs(m.mean) <= Z * m.se, `mean ${i}: ${m.mean} vs se ${m.se}`);
      for (let j = 0; j <= i; j++) {
        const s = estimate(draws, x => x[i] * x[j]);
        assert.ok(Math.abs(s.mean - cov(i, j)) <= Z * s.se, `cov ${i},${j}: ${s.mean} vs ${cov(i, j)} se ${s.se}`);
      }
    }
    // P(x_1 > 1.6449 sd_1) = 0.05 for every Gaussian marginal.
    const tail = estimate(draws, x => +(x[0] > 1.6448536269514722 * sd[0]));
    assert.ok(Math.abs(tail.mean - 0.05) <= Z * tail.se, `tail ${tail.mean} se ${tail.se}`);
  });
}

test('warmup brings the energy error variance per dimension to its target', async () => {
  // The step size freezes at a running average with (1+g)/(1-g) = 150
  // effective samples of xi. For near-Gaussian energy errors xi has relative
  // spread sqrt(2) per sample, so the frozen eps^6, and with it the variance,
  // has relative spread sqrt(2/150) = 0.115. Allow four of those in log scale.
  for (const [d, alpha] of [[20, 5e-4], [100, 5e-4], [100, 5e-3]]) {
    const { valueGrad } = gaussian(d, 0);
    const { diagnostics } = await chains(valueGrad, d, { draws: 2000, warmup: 1500, energyErrorTarget: alpha }, 1);
    const ratio = diagnostics[0].energyErrorVariance / alpha;
    assert.ok(Math.abs(Math.log(ratio)) <= 4 * Math.sqrt(2 / 150), `d ${d} alpha ${alpha}: ratio ${ratio}`);
    assert.equal(diagnostics[0].energyErrorTarget, alpha);
  }
});

test('the variance bias falls with the energy error target', async () => {
  const d = 20;
  const { valueGrad } = shifted(d, 0, 0, 1);
  const bias = async (alpha: number) => {
    const { draws } = await chains(valueGrad, d, { draws: 4000, warmup: 1500, energyErrorTarget: alpha });
    let total = 0, se2 = 0;
    for (let i = 0; i < d; i++) {
      const s = estimate(draws, x => x[i] * x[i]);
      total += (s.mean - 1) / d;
      se2 += (s.se / d) ** 2;
    }
    return { total, se: Math.sqrt(se2) };
  };
  const coarse = await bias(5e-3), fine = await bias(1e-5);
  // The coordinates are independent, so their standard errors add in quadrature.
  // The minimal-norm integrator under-disperses and leapfrog over-disperses, so compare sizes.
  assert.ok(Math.abs(coarse.total) - Math.abs(fine.total) > Z * Math.hypot(coarse.se, fine.se),
    `coarse ${coarse.total} ± ${coarse.se}, fine ${fine.total} ± ${fine.se}`);
});

test('the leapfrog integrator without a metric recovers a correlated Gaussian', async () => {
  const d = 20;
  const { valueGrad, cov } = gaussian(d, 0.5);
  const { draws } = await chains(valueGrad, d, { draws: 4000, warmup: 1500, energyErrorTarget: 1e-5, integrator: 'leapfrog', metric: 'unit' });
  for (let i = 0; i < d; i++) {
    for (let j = 0; j <= i; j++) {
      const s = estimate(draws, x => x[i] * x[j]);
      assert.ok(Math.abs(s.mean - cov(i, j)) <= Z * s.se, `cov ${i},${j}: ${s.mean} vs ${cov(i, j)} se ${s.se}`);
    }
  }
});

test('the diagonal metric handles coordinate scales from 0.1 to 10', async () => {
  // One warmup estimate of the metric, as the reference code makes it. Wider
  // spreads leave the widest coordinate under-explored in that window.
  const sd = [0.1, Math.sqrt(0.1), 1, Math.sqrt(10), 10];
  const valueGrad = (q: Float64Array) => ({
    value: -0.5 * q.reduce((s, x, i) => s + (x / sd[i]) ** 2, 0), grad: Array.from(q, (x, i) => -x / sd[i] ** 2),
  });
  const r = await chains(valueGrad, 5, { draws: 4000, warmup: 1500, energyErrorTarget: 1e-5 });
  for (let i = 0; i < 5; i++) {
    const s = estimate(r.draws, x => x[i] * x[i]);
    assert.ok(Math.abs(s.mean - sd[i] ** 2) <= Z * s.se, `var ${i}: ${s.mean} vs ${sd[i] ** 2} se ${s.se}`);
  }
});

test('MCLMC refuses a one-dimensional target', async () => {
  await assert.rejects(sampleMclmcChain((q: Float64Array) => ({ value: -0.5 * q[0] ** 2, grad: [-q[0]] }),
    [0], random(1)), /at least two free coordinates/);
});

test('a non-finite step after warmup stays, draws a fresh direction and is counted', async () => {
  const bounded = (q: Float64Array) => q[0] > 1 ? { value: NaN, grad: [NaN, NaN] }
    : { value: -0.5 * (q[0] ** 2 + q[1] ** 2), grad: [-q[0], -q[1]] };
  const r = await sampleMclmcChain(bounded, [0.9, 0], random(2), { warmup: 0, draws: 50, stepSize: 5 });
  assert.ok(r.diagnostics.nonFiniteSteps > 0);
  assert.equal(r.draws.length, 50);
  assert.ok(r.draws.every((x: Float64Array) => x[0] <= 1 && x.every(Number.isFinite)));
  // A stay repeats the previous draw.
  assert.ok(r.draws.some((x: Float64Array, t: number) => t > 0 && x[0] === r.draws[t - 1][0]));
});

test('a non-finite step during warmup shrinks the step size and the chain continues', async () => {
  const bounded = (q: Float64Array) => Math.abs(q[0]) > 1 ? { value: -Infinity, grad: [NaN, NaN] }
    : { value: -0.5 * (q[0] ** 2 + q[1] ** 2), grad: [-q[0], -q[1]] };
  const r = await sampleMclmcChain(bounded, [0.5, 0], random(3), { warmup: 300, draws: 100 });
  assert.ok(r.diagnostics.warmup.failedSteps > 0);
  assert.equal(r.draws.length, 100);
  assert.ok(r.draws.every((x: Float64Array) => x.every(Number.isFinite)));
});

test('a zero gradient leaves the direction unchanged', async () => {
  // A flat target never rotates u, so positions move on a straight line between refreshes.
  const flat = () => ({ value: 0, grad: [0, 0, 0] });
  const r = await sampleMclmcChain(flat, [0, 0, 0], random(4), { warmup: 0, draws: 3, stepSize: 0.5, momentumDecay: 1e12, integrator: 'leapfrog' });
  const step = (a: Float64Array, b: Float64Array) => Math.hypot(...a.map((x, i) => x - b[i]));
  assert.ok(Math.abs(step(r.draws[1], r.draws[0]) - 0.5) < 1e-12);
  assert.equal(r.diagnostics.energyErrorVariance, 0);
});

test('the same seed gives the same draws', async () => {
  const { valueGrad } = gaussian(5, 0.5);
  const a = await sampleMclmcChain(valueGrad, new Float64Array(5), random(7), { warmup: 200, draws: 100 });
  const b = await sampleMclmcChain(valueGrad, new Float64Array(5), random(7), { warmup: 200, draws: 100 });
  assert.deepEqual(a.draws, b.draws);
  assert.deepEqual(a.diagnostics, b.diagnostics);
});
