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

test('the approximate metric learns both scales from a start at the mode', async () => {
  const variance = [0.25, 4], n = 12000;
  const target = (q: Float64Array) => ({
    value: -0.5 * q.reduce((sum, x, i) => sum + x * x / variance[i], 0),
    grad: q.map((x, i) => -x / variance[i]),
  });
  const { draws, diagnostics } = await sampleMgvi(target, null, new Float64Array(2), seeded(), { draws: n });
  assert.equal(diagnostics.solver, 'lbfgs');
  for (const [i, v] of variance.entries()) {
    let m = 0, second = 0;
    for (const x of draws) {
      m += x[i] / n;
      second += x[i] ** 2 / n;
    }
    assert.ok(Math.abs(m) < 5 * Math.sqrt(v / n));
    assert.ok(Math.abs(second - v) < 5 * v * Math.sqrt(2 / n));
  }
});

test('an unusable first batch can move the start without replacing the Fisher metric', async () => {
  const response = () => ({
    dimension: 1, observations: 1,
    forward: (x: Float64Array) => x.slice(), transpose: (x: Float64Array) => x.slice(),
  });
  // The starting point is just inside a numerical boundary. The posterior
  // around zero has unit prior and unit likelihood precision.
  const target = ([x]: Float64Array) => ({
    value: x > 20 ? -Infinity : -x * x,
    grad: Float64Array.of(-2 * x),
  });
  const { draws, diagnostics } = await sampleMgvi(target, response, Float64Array.of(20), seeded(), { draws: 2000 });
  assert.equal(diagnostics.recentered, true);
  assert.equal(diagnostics.solver, 'dense');
  const second = draws.reduce((sum: number, x: Float64Array) => sum + x[0] ** 2, 0) / draws.length;
  assert.ok(Math.abs(second - 0.5) < 0.08);
});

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

test('two small shifts on fresh batches stop a fit, a cap alone does not', async () => {
  const fit = (mgviSteps: number) => sampleMgvi(posterior, () => design, new Float64Array(2), seeded(),
    { draws: 10, mgviSteps });
  assert.equal((await fit(2)).diagnostics.stopReason, 'limit');
  const { diagnostics } = await fit(8);
  assert.equal(diagnostics.iterations, 3);
  assert.equal(diagnostics.stopReason, 'stable');
});

test('geoVI inverts both signs of a nonlinear excitation and detects a missing root', () => {
  const { geometricInverse } = require('../geovi.ts');
  // Normal(exp(t), 1) at zero has F(r) = r + exp(r) - 1.
  function inverse(m: number, x: (t: number) => number, dx: (t: number) => number, hybrid = false) {
    const product = (v: Float64Array) => Float64Array.of(dx(m) * v[0]);
    const a = { dimension: 1, observations: 1, forward: product, transpose: product, geometry: {
      at: ([t]: Float64Array) => Float64Array.of(x(t)),
      forward: ([t]: Float64Array, [v]: Float64Array) => Float64Array.of(dx(t) * v),
    } };
    const solve = (v: Float64Array) => v.map(y => y / (1 + dx(m) ** 2));
    const invert = geometricInverse(Float64Array.of(m), a, solve, () => {}, hybrid);
    return (z: number) => invert(Float64Array.of(z), solve(Float64Array.of(z))).delta[0];
  }
  const r = inverse(0, Math.exp, Math.exp);
  const z = 1 + Math.LN2;
  assert.ok(Math.abs(r(z) - Math.LN2) < 1e-4);
  const other = r(-z);
  assert.ok(Math.abs(other + Math.expm1(other) + z) < 2e-4);
  // Three roots. Follow the increasing branch through the expansion point.
  const cubic = inverse(1.25, t => t ** 3 - 3 * t, t => 3 * t * t - 3);
  assert.ok(cubic(2) > 0);
  const sine = inverse(1, t => Math.sin(2 * t), t => 2 * Math.cos(2 * t));
  // The linear guess lies beyond the first turning point. Pick the near root.
  assert.ok(sine(3) < 1.5);
  // For x(t)=t² at m=1, F(r)=5r+2r² has minimum -25/8.
  assert.throws(() => inverse(1, x => x * x, x => 2 * x)(-4), /inverse/);
  const hybrid = inverse(1, x => x * x, x => 2 * x, true);
  assert.equal(hybrid(-4), -4 / 5); // Same noise, linear solve.
  assert.ok(Math.abs(hybrid(7) - 1) < 1e-4); // A root exists. Keep it.
});

test('geoVI follows a coupled response with a nonsymmetric inverse Jacobian', () => {
  const { geometricInverse } = require('../geovi.ts');
  // At zero, A = [[1,1],[0,2]] and M = [[2,1],[1,6]].
  const forward = ([x, y]: Float64Array, [u, v]: Float64Array) =>
    Float64Array.of(Math.exp(x + y) * (u + v), y * u + (2 + x) * v);
  const center = new Float64Array(2);
  const response = {
    forward: (v: Float64Array) => forward(center, v),
    transpose: ([x, y]: Float64Array) => Float64Array.of(x, x + 2 * y),
    geometry: {
      at: ([x, y]: Float64Array) => Float64Array.of(Math.exp(x + y), (2 + x) * y),
      forward,
    },
  };
  const solve = ([x, y]: Float64Array) => Float64Array.of((6 * x - y) / 11, (2 * y - x) / 11);
  // Evaluate the forward map at (0.4, -0.2) and recover that point.
  const change = Math.expm1(0.2);
  const noise = Float64Array.of(0.4 + change, -0.2 + change - 0.96);
  const invert = geometricInverse(center, response, solve, () => {});
  const { delta } = invert(noise, solve(noise));
  assert.ok(Math.hypot(delta[0] - 0.4, delta[1] + 0.2) < 1e-4);
});

test('hybrid geoVI reports linear steps separately during fitting and sampling', async () => {
  // Keep the center fixed at zero. F(r) = 2r + 4r² cannot reach z < -1/4.
  const identity = (v: Float64Array) => v.slice();
  const response = () => ({ dimension: 1, observations: 1, forward: identity, transpose: identity,
    geometry: {
      at: ([t]: Float64Array) => Float64Array.of(t + 4 * t * t),
      forward: ([t]: Float64Array, [v]: Float64Array) => Float64Array.of((1 + 8 * t) * v),
    } });
  const fit = (importance: boolean) => sampleMgvi(() => ({ value: 0, grad: Float64Array.of(0) }),
    response, Float64Array.of(0), seeded(), { backend: 'geovi', linearFallback: true,
      mgviSteps: 1, draws: 40, importance });
  const { diagnostics: d } = await fit(false);
  assert.equal(d.fitInversions, 8);
  assert.ok(d.linearFit > 0 && d.linearFit <= 4);
  assert.ok(d.linearDraws > 0 && d.linearDraws < 40);
  assert.ok(d.maxResidual <= 1e-4);
  const corrected = await fit(true);
  assert.equal(corrected.diagnostics.linearFit, d.linearFit);
  assert.equal(corrected.diagnostics.linearDraws, 0); // Fresh Gaussian proposal.
});

test('linear geoVI reproduces MGVI for both solvers', async () => {
  const response = () => ({ ...design, geometry: { at: design.forward,
    forward: (_q: Float64Array, v: Float64Array) => design.forward(v), local: false } });
  for (const solver of ['dense', 'cg']) {
    const fit = (backend: string) => sampleMgvi(posterior, response, new Float64Array(2), seeded(),
      { draws: 40, mgviSteps: 3, solver, backend });
    const mg = await fit('mgvi'), geo = await fit('geovi');
    assert.deepEqual(geo.draws, mg.draws);
    assert.ok(geo.diagnostics.maxResidual < 1e-12);
  }
});

test('importance resampling corrects the variance and reports the original weight ESS', async () => {
  // A unit Gaussian proposal for N(0, 1/2) has ESS/N = sqrt(3)/2.
  const response = () => ({ dimension: 1, observations: 1,
    forward: () => Float64Array.of(0), transpose: () => Float64Array.of(0) });
  const result = await sampleMgvi(([x]: Float64Array) => ({ value: -x * x, grad: Float64Array.of(-2 * x) }),
    response, Float64Array.of(0), seeded(), { draws: 16000, importance: true });
  const variance = result.draws.reduce((s: number, q: Float64Array) => s + q[0] ** 2, 0) / result.draws.length;
  assert.ok(Math.abs(variance - 0.5) < 0.025);
  assert.ok(Math.abs(result.diagnostics.importanceEss / result.draws.length - Math.sqrt(3) / 2) < 0.01);
  assert.ok(result.diagnostics.maxWeight < 2 / result.draws.length);
  const raw = await sampleMgvi(([x]: Float64Array) => ({ value: -x * x, grad: Float64Array.of(-2 * x) }),
    response, Float64Array.of(0), seeded(), { draws: 16000, importance: true, retainDraws: true });
  assert.equal(raw.diagnostics.importanceEss, result.diagnostics.importanceEss);
  assert.equal(raw.logWeights.length, raw.draws.length);
  const w = raw.logWeights.map(Math.exp);
  const weighted = raw.draws.reduce((s: number, q: Float64Array, i: number) => s + w[i] * q[0] ** 2, 0);
  assert.ok(Math.abs(weighted / w.reduce((a: number,b: number) => a+b, 0) - 0.5) < 0.025);
  assert.equal(new Set(raw.draws.map((q: Float64Array) => q[0])).size, raw.draws.length);
});

test('importance draws use accurate solves even with loose fitting tolerance', async () => {
  // Standard Normal prior on x,y with a single Normal(x,1) observation at 0.
  const response = () => ({
    dimension: 2, observations: 1,
    forward: ([x]: Float64Array) => Float64Array.of(x),
    transpose: ([x]: Float64Array) => Float64Array.of(x, 0),
  });
  const result = await sampleMgvi(([x, y]: Float64Array) => ({
    value: -x * x - y * y / 2, grad: Float64Array.of(-2 * x, -y),
  }), response, new Float64Array(2), seeded(),
  { draws: 6000, mgviSteps: 1, solver: 'cg', cgTolerance: 0.5, importance: true });
  const second = result.draws.reduce((sum: number, q: Float64Array) => sum + q[1] ** 2, 0) / result.draws.length;
  assert.ok(Math.abs(second - 1) < 0.08, String(second));
});
