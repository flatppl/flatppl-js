'use strict';

const { test } = require('node:test');
const assert = require('node:assert/strict');
const { sampleMgvi } = require('../mgvi.ts');
const { fisherFactor, fisherWeights, metricSampler } = require('../fisher.ts');
const { stateFromKey } = require('../rng.ts');
const { makePhiloxPrngAdapter } = require('../sampler.ts');

function seeded() { return makePhiloxPrngAdapter(stateFromKey(73, 121)); }

test('NB2 dispersion information matches the expected squared score', () => {
  // The geometric case has a dilogarithm at 1/2. For the heavy tail,
  // sum the probability-weighted squared shape scores directly.
  const weights = fisherWeights(Float64Array.of(3, 1, 100, 1, 0.1), 2);
  assert.equal(weights.length, 3);
  assert.equal(weights[0], 3);
  assert.ok(Math.abs(weights[1] ** 2 - (Math.PI ** 2 / 12 - Math.LN2 ** 2 / 2 - 0.5)) < 1e-12);
  let score = Math.log(0.1 / 100.1) + 1 - 0.1 / 100.1;
  let mass = (0.1 / 100.1) ** 0.1, expected = 0;
  for (let k = 0; k < 50000; k++) {
    expected += mass * score ** 2;
    score += 1 / (k + 0.1) - 1 / 100.1;
    mass *= (k + 0.1) * 100 / ((k + 1) * 100.1);
  }
  assert.ok(Math.abs(weights[2] ** 2 - expected) < 1e-10);
});

// Unit-variance regression with rows [1,2], [-2,1], [1/2,1] and observations [3,-1,1/2].
const design = {
  dimension: 2, observations: 3,
  forward: ([x, y]: Float64Array) => Float64Array.of(x + 2 * y, -2 * x + y, x / 2 + y),
  transpose: ([x, y, z]: Float64Array) => Float64Array.of(x - 2 * y + z / 2, 2 * x + y + z),
};
function posterior([x, y]: Float64Array) {
  // Precision I + AᵀA = [[6.25, 0.5], [0.5, 7]], Aᵀb = [5.25, 5.5].
  return {
    value: 5.25 * x + 5.5 * y - (6.25 * x * x + x * y + 7 * y * y) / 2,
    grad: Float64Array.of(5.25 - 6.25 * x - 0.5 * y, 5.5 - 0.5 * x - 7 * y),
  };
}
for (const solver of ['dense', 'cg']) {
  test('MGVI recovers both moments of a correlated posterior with ' + solver, async () => {
    const n = 12000;
    const { draws, diagnostics } = await sampleMgvi(posterior, () => design, Float64Array.of(-2, 3),
      seeded(), { draws: n, solver });
    assert.equal(diagnostics.solver, solver);
    assert.ok(diagnostics.meanShift < 1e-8);
    assert.equal(diagnostics.optimizerSteps, 1);
    const mean = [68 / 87, 127 / 174];
    const cov = [[7, -0.5], [-0.5, 6.25]];
    for (let i = 0; i < 2; i++) {
      let m = 0;
      for (const x of draws) m += x[i] / n;
      assert.ok(Math.abs(m - mean[i]) < 0.015);
      for (let j = 0; j < 2; j++) {
        let c = 0;
        for (const x of draws) c += (x[i] - mean[i]) * (x[j] - mean[j]) / n;
        assert.ok(Math.abs(c - cov[i][j] / 43.5) < 0.009);
      }
    }
  });
}

test('the CG stop rule preserves weak directions with very precise data', () => {
  const a = {
    dimension: 2, observations: 1,
    forward: ([x]: Float64Array) => Float64Array.of(x * 1e7),
    transpose: ([v]: Float64Array) => Float64Array.of(v * 1e7, 0),
  };
  const b = Float64Array.of(1e7, 1);
  assert.throws(() => metricSampler(a, 'cg', 1e-6, 1).solve(b), /did not converge/);
  const x = metricSampler(a, 'cg', 1e-6, 10).solve(b);
  assert.ok(Math.abs(x[1] - 1) < 1e-6);
  assert.ok(Math.abs(x[0] - 1e7 / (1 + 1e14)) < 1e-12);
  assert.deepEqual(fisherFactor(a), Float64Array.of(Math.sqrt(1 + 1e14), 0, 0, 1));
});

test('MGVI refreshes the final covariance at the fitted center and honours cancellation', async () => {
  const starts: number[] = [];
  const response = (x: Float64Array) => { starts.push(x[0]); return design; };
  await sampleMgvi(posterior, response, new Float64Array(2), seeded(), { draws: 10, mgviSteps: 1 });
  assert.equal(starts.length, 2);
  assert.ok(Math.abs(starts[1] - 68 / 87) < 1e-8);
  await assert.rejects(sampleMgvi(posterior, response, new Float64Array(2), seeded(),
    { draws: 10, isCancelled: () => true }), /cancelled/);
});
