'use strict';

const { test } = require('node:test');
const assert = require('node:assert/strict');
const { sampleGradientChain, poissonFisherFactor, solveFisherTranspose } = require('../gradient-mcmc.ts');
const philox = require('../rng.ts');

function random(seed: number) {
  let state = philox.stateFromKey(seed, 29);
  return () => {
    const [value, next] = philox.nextUniform(state);
    state = next;
    return value;
  };
}

function sequence(...values: number[]) {
  let index = 0;
  return () => {
    assert.ok(index < values.length, 'unexpected random draw');
    return values[index++];
  };
}

const normalTarget = (q: Float64Array) => ({ value: -0.5 * q[0] * q[0], grad: [-q[0]] });
const normalOneQuantile = 0.8413447460685429;

test('zero requested transitions do not consume the logical chain RNG', async () => {
  const result = await sampleGradientChain('nuts', normalTarget, [0], () => assert.fail('unexpected random draw'), {
    warmup: 0, draws: 0,
  });
  assert.equal(result.draws.length, 0);
  assert.equal(result.diagnostics.gradientEvaluations, 1);
});

test('the public one-step MALA proposal is reversible with a nonunit metric and nonlinear force', async () => {
  const { REGISTRY } = require('../sampler-registry.ts');
  const cdf = (z: number) => new REGISTRY.Normal.Ctor(0, 1).cdf(z);
  const target = (q: Float64Array) => ({ value: -0.25 * q[0] ** 4 - 0.5 * q[0] ** 2,
    grad: [-(q[0] ** 3) - q[0]] });
  const q = 0.4, inverse = 1.7, step = 0.3, p = 0.35 / Math.sqrt(inverse);
  const options = { warmup: 0, draws: 1, stepSize: step, inverseMetric: [inverse] };
  const forward = await sampleGradientChain('mala', target, [q], sequence(cdf(0.35), 0), options);
  const next = forward.draws[0][0];
  const nextMomentum = p + 0.5 * step * (target(new Float64Array([q])).grad[0] + target(new Float64Array([next])).grad[0]);
  const reverse = await sampleGradientChain('mala', target, [next], sequence(cdf(-nextMomentum * Math.sqrt(inverse)), 0), options);
  assert.ok(Math.abs(reverse.draws[0][0] - q) < 1e-12);
});

test('MALA uses the asymmetric Gaussian proposal correction and one gradient per proposal', async () => {
  let calls = 0;
  const q0 = 0.7, step = 0.8, inverse = 2.5;
  const result = await sampleGradientChain('mala', (q: Float64Array) => {
    calls++;
    return normalTarget(q);
  }, [q0], sequence(normalOneQuantile, 0.99), {
    warmup: 0, draws: 1, stepSize: step, inverseMetric: [inverse],
  });
  // The induced proposal is N(q + epsilon² M^-1 grad/2, epsilon² M^-1).
  const drift = (q: number) => q - 0.5 * step * step * inverse * q;
  const variance = step * step * inverse;
  const proposed = drift(q0) + step * Math.sqrt(inverse);
  const logRatio = -0.5 * (proposed * proposed - q0 * q0)
    - 0.5 * ((q0 - drift(proposed)) ** 2 - (proposed - drift(q0)) ** 2) / variance;
  assert.ok(Math.abs(result.diagnostics.retained[0].acceptance - Math.exp(logRatio)) < 1e-12);
  assert.deepEqual([...result.draws[0]], [q0]);
  assert.equal(result.diagnostics.retained[0].accepted, false);
  assert.equal(calls, 2);
  assert.equal(result.diagnostics.gradientEvaluations, calls);
});

test('a finite MALA energy warning does not replace the Metropolis decision', async () => {
  const result = await sampleGradientChain('mala', normalTarget, [0], sequence(normalOneQuantile, 0), {
    warmup: 0, draws: 1, stepSize: 1, metric: 'unit', maxEnergyError: 0.01,
  });
  assert.ok(Math.abs(result.draws[0][0] - 1) < 1e-12);
  assert.equal(result.diagnostics.retained[0].accepted, true);
  assert.equal(result.diagnostics.retained[0].divergent, true);
});

test('NUTS samples within a balanced subtree before testing the merged trajectory U-turn', async () => {
  for (const sign of [-1, 1]) {
    const direction = sign > 0 ? 0.9 : 0.1;
    const result = await sampleGradientChain('nuts', normalTarget, [sign * 0.3],
      sequence(normalOneQuantile, direction, 0, direction, 0.8, 0), {
        warmup: 0, draws: 1, stepSize: 1, metric: 'unit', maxTreeDepth: 2,
      });
    // Exact harmonic-oscillator leapfrogs visit 1.15, .85, -.3. The second
    // subtree has weights exp(-.0790625), 1; uniform .8 selects .85, not -.3.
    assert.ok(Math.abs(result.draws[0][0] - sign * 0.85) < 1e-12);
    const d = result.diagnostics.retained[0];
    assert.equal(d.leapfrogCount, 3);
    assert.equal(d.treeDepth, 2);
    assert.equal(d.depthLimitHit, true);
    assert.ok(Math.abs(d.acceptance - (Math.exp(-0.1540625) + Math.exp(-0.0790625) + 1) / 3) < 1e-12);
  }
});

test('a divergent balanced subtree is discarded while the previous valid proposal survives', async () => {
  const result = await sampleGradientChain('nuts', normalTarget, [0.3],
    sequence(normalOneQuantile, 0.9, 0, 0.9), {
      warmup: 0, draws: 1, stepSize: 0.5, metric: 'unit', maxTreeDepth: 4, maxEnergyError: 0.031,
    });
  // The first step has delta-H .01536; the next two .03062 and .03148.
  // The second subtree cannot contribute either of its partially built leaves.
  assert.ok(Math.abs(result.draws[0][0] - 0.7625) < 1e-12);
  assert.equal(result.diagnostics.retained[0].divergent, true);
  assert.equal(result.diagnostics.retained[0].leapfrogCount, 3);
  assert.equal(result.diagnostics.retained[0].treeDepth, 1);
});

// Nonoverlapping batch means estimate Monte Carlo uncertainty while allowing
// serial dependence. Analytic moments, not another sampler, are the oracle.
function checkMoment(draws: Float64Array[], observable: (q: Float64Array) => number, expected: number) {
  const width = 100, batches: number[] = [];
  for (let begin = 0; begin + width <= draws.length; begin += width) {
    let total = 0;
    for (let i = begin; i < begin + width; i++) total += observable(draws[i]);
    batches.push(total / width);
  }
  const mean = batches.reduce((a, b) => a + b, 0) / batches.length;
  const variance = batches.reduce((total, x) => total + (x - mean) ** 2, 0) / (batches.length - 1);
  const se = Math.sqrt(variance / batches.length);
  assert.ok(Math.abs(mean - expected) < 6 * se + 1e-3 * Math.max(1, Math.abs(expected)),
    `moment ${mean}, expected ${expected}, batch-mean SE ${se}`);
  return { mean, se };
}

for (const method of ['mala', 'nuts'] as const) {
  test(`${method} samples a correlated Gaussian and freezes adapted settings after warmup`, async () => {
    // Covariance [[.25,.3],[.3,4]], determinant .91; inverse below is analytic.
    const target = (q: Float64Array) => {
      const x = q[0] - 1, y = q[1] + 2;
      return { value: -0.5 * (4 * x * x - 0.6 * x * y + 0.25 * y * y) / 0.91,
        grad: [-(4 * x - 0.3 * y) / 0.91, -(-0.3 * x + 0.25 * y) / 0.91] };
    };
    const result = await sampleGradientChain(method, target, [0, 0], random(117), { warmup: 1000, draws: 12000 });
    const meanX = checkMoment(result.draws, q => q[0], 1);
    const meanY = checkMoment(result.draws, q => q[1], -2);
    const varianceX = checkMoment(result.draws, q => (q[0] - 1) ** 2, 0.25);
    const varianceY = checkMoment(result.draws, q => (q[1] + 2) ** 2, 4);
    const covariance = checkMoment(result.draws, q => (q[0] - 1) * (q[1] + 2), 0.3);
    console.log(method, { meanX, meanY, varianceX, varianceY, covariance });
    assert.equal(result.diagnostics.warmup.iterations, 1000);
    assert.equal(result.diagnostics.retained.length, 12000);
    assert.ok(result.diagnostics.retained.every((d: any) => d.stepSize === result.diagnostics.stepSize));
    assert.ok(result.diagnostics.inverseMetric[0] > 0.07 && result.diagnostics.inverseMetric[0] < 0.8);
    assert.ok(result.diagnostics.inverseMetric[1] > 1 && result.diagnostics.inverseMetric[1] < 12);
    assert.equal(result.diagnostics.retained.filter((d: any) => d.divergent).length, 0);
  });

  test(`${method} preserves non-Gaussian curved moments`, async () => {
    // q=(u,v+(u²-1)/2), independent standard-Normal u,v, unit Jacobian.
    const target = (q: Float64Array) => {
      const x = q[0], z = q[1] - 0.5 * (x * x - 1);
      return { value: -0.5 * (x * x + z * z), grad: [-x + x * z, -z] };
    };
    const result = await sampleGradientChain(method, target, [0, 0], random(821), { warmup: 1000, draws: 12000 });
    const meanX = checkMoment(result.draws, q => q[0], 0);
    const meanY = checkMoment(result.draws, q => q[1], 0);
    const varianceX = checkMoment(result.draws, q => q[0] ** 2, 1);
    const varianceY = checkMoment(result.draws, q => q[1] ** 2, 1.5);
    const curvedMoment = checkMoment(result.draws, q => q[0] ** 2 * q[1], 1);
    console.log(method, { meanX, meanY, varianceX, varianceY, curvedMoment });
  });
}

test('logical-chain draws are unchanged by progress scheduling and cancellation retains only completed draws', async () => {
  const options = { warmup: 80, draws: 100, progressInterval: 1 };
  const first = await sampleGradientChain('nuts', normalTarget, [0], random(51), options);
  const second = await sampleGradientChain('nuts', normalTarget, [0], random(51), {
    ...options, onProgress: async () => { await Promise.resolve(); },
  });
  assert.deepEqual(second.draws, first.draws);
  assert.deepEqual(second.diagnostics, first.diagnostics);
  let stop = false;
  const cancelled = await sampleGradientChain('mala', normalTarget, [0], random(51), {
    warmup: 2, draws: 10, stepSize: 0.5, progressInterval: 1,
    onProgress: (progress: any) => { stop = progress.iteration === 3; }, isCancelled: () => stop,
  });
  assert.equal(cancelled.cancelled, true);
  assert.equal(cancelled.draws.length, 1);
  assert.equal(cancelled.diagnostics.retained.length, 1);
  assert.equal(cancelled.diagnostics.warmup.iterations, 2);
});

test('cached NUTS endpoints support target evaluators that reuse a gradient buffer', async () => {
  const scratch = new Float64Array(1);
  const reused = (q: Float64Array) => {
    scratch[0] = -q[0];
    return { value: -0.5 * q[0] * q[0], grad: scratch };
  };
  const options = { warmup: 0, draws: 100, stepSize: 0.7, metric: 'unit' };
  const reference = await sampleGradientChain('nuts', normalTarget, [0], random(31), options);
  const result = await sampleGradientChain('nuts', reused, [0], random(31), options);
  assert.deepEqual(result.draws, reference.draws);
  assert.deepEqual(result.diagnostics, reference.diagnostics);
});

test('wide NUTS trajectories retain independent draws when the target reuses gradients', async () => {
  const initial = new Float64Array(17), scratch = initial.slice();
  const gaussian = (q: Float64Array, grad: Float64Array) => {
    let value = 0;
    for (let i = 0; i < q.length; i++) {
      grad[i] = -q[i];
      value -= q[i] ** 2 / 2;
    }
    return { value, grad };
  };
  const options = { warmup: 80, draws: 50, metric: 'dense' };
  const reference = await sampleGradientChain('nuts', (q: Float64Array) => gaussian(q, initial.slice()), initial, random(31), options);
  const result = await sampleGradientChain('nuts', (q: Float64Array) => gaussian(q, scratch), initial, random(31), options);
  assert.deepEqual(result, reference);
  assert.equal(new Set(result.draws.map((draw: Float64Array) => draw.buffer)).size, options.draws);
});

test('Poisson Fisher information adds scaled rate outer products to the dense prior precision', () => {
  // J / sqrt(rate) has rows (1,1), (0,1), (1,0), giving P = [[4,2],[2,5]].
  const factor = poissonFisherFactor(new Float64Array([4, 9, 16]),
    new Float64Array([2, 2, 0, 3, 4, 0]), new Float64Array([2, 1, 1, 3]));
  assert.deepEqual([...factor], [2, 0, 1, 2]);
  assert.deepEqual([...solveFisherTranspose(factor, new Float64Array([1, 6]))], [-1, 3]);
});

const correlatedTarget = ([x, y]: Float64Array) => ({
  value: -0.5 * (4 * x * x + 4 * x * y + 5 * y * y),
  grad: [-4 * x - 2 * y, -2 * x - 5 * y],
});

test('Fisher NUTS transforms the force, evaluates the shifted target and returns free coordinates', async () => {
  const visited: Float64Array[] = [];
  const result = await sampleGradientChain('nuts', (q: Float64Array) => {
    visited.push(q);
    return correlatedTarget(q);
  }, [0, 0.5], sequence(normalOneQuantile, normalOneQuantile, 0.9, 0), {
    metric: 'fisher', fisherFactor: new Float64Array([2, 0, 1, 2]),
    warmup: 0, draws: 1, stepSize: 1, maxTreeDepth: 1,
  });
  // At z = 0 the force is (-.5,-1). From p = (1,1), one leapfrog gives
  // z = (.75,.5), q = (.25,.75), p = (.125,-.25).
  assert.deepEqual([...visited[0]], [0, 0.5]);
  assert.equal(visited.length, 2);
  assert.ok(Math.abs(visited[1][0] - 0.25) < 1e-12 && Math.abs(visited[1][1] - 0.75) < 1e-12);
  assert.deepEqual(result.draws[0], visited[1]);
  const diagnostic = result.diagnostics.retained[0];
  assert.ok(Math.abs(diagnostic.energy - 1.9453125) < 1e-12);
  assert.ok(Math.abs(diagnostic.acceptance - Math.exp(1.625 - 1.9453125)) < 1e-12);
});

test('Fisher NUTS keeps the factor fixed through warmup and recovers the free covariance', async () => {
  const factor = new Float64Array([2, 0, 1, 2]);
  const result = await sampleGradientChain('nuts', correlatedTarget, [1, -1], random(229), {
    metric: 'fisher', fisherFactor: factor, warmup: 200, draws: 3000,
    onProgress: () => { factor.fill(0); },
  });
  assert.deepEqual([...result.diagnostics.inverseMetric], [1, 1]);
  assert.ok(result.diagnostics.retained.every((d: any) => d.stepSize === result.diagnostics.stepSize));
  checkMoment(result.draws, q => q[0] ** 2, 5 / 16);
  checkMoment(result.draws, q => q[0] * q[1], -2 / 16);
  checkMoment(result.draws, q => q[1] ** 2, 4 / 16);
});

test('gradient adaptation balances correlated Gaussian position and score scales, then freezes', async () => {
  // Covariance [[4,5.4,0],[5.4,9,0],[0,0,.25]]. Scores have covariance
  // equal to its inverse, so the first two scales shrink by sqrt(1-.9²).
  // The independent third coordinate prevents this being a global rescaling.
  const visited = new WeakSet<Float64Array>();
  let evaluations = 0;
  const target = (q: Float64Array) => {
    assert.ok(!visited.has(q), 'adaptation must reuse cached endpoint gradients');
    visited.add(q);
    evaluations++;
    const [x, y, z] = q;
    return { value: -0.5 * ((x * x / 4 - 0.3 * x * y + y * y / 9) / 0.19 + 4 * z * z),
      grad: [-(x / 4 - 0.15 * y) / 0.19, -(y / 9 - 0.15 * x) / 0.19, -4 * z] };
  };
  const options = { metric: 'gradient', warmup: 2000, draws: 2000 };
  const result = await sampleGradientChain('nuts', target, [0, 0, 0], random(437), options);
  const expected = [4 * Math.sqrt(0.19), 9 * Math.sqrt(0.19), 0.25];
  for (let i = 0; i < 2; i++) assert.ok(Math.abs(result.diagnostics.inverseMetric[i] / expected[i] - 1) < 0.2);
  assert.ok(Math.abs(result.diagnostics.inverseMetric[2] - expected[2]) < 1e-14);
  assert.equal(result.diagnostics.gradientEvaluations, evaluations);
  checkMoment(result.draws, q => q[0], 0);
  checkMoment(result.draws, q => q[0] * q[1], 5.4);
  assert.ok(result.diagnostics.retained.every((d: any) => d.stepSize === result.diagnostics.stepSize));
  const warmupOnly = await sampleGradientChain('nuts', target, [0, 0, 0], random(437), { ...options, draws: 0 });
  assert.deepEqual(result.diagnostics.inverseMetric, warmupOnly.diagnostics.inverseMetric);
  assert.equal(result.diagnostics.stepSize, warmupOnly.diagnostics.stepSize);
});

test('a constant score keeps its previous coordinate metric without blocking identifiable coordinates', async () => {
  const target = (q: Float64Array) => ({ value: Math.abs(q[0]) < 2 ? -(q[1] ** 2) / 18 : -Infinity,
    grad: [0, -q[1] / 9] });
  const result = await sampleGradientChain('nuts', target, [0, 0], random(9), {
    metric: 'gradient', inverseMetric: [2, 1], stepSize: 0.5, warmup: 60, draws: 10,
  });
  assert.equal(result.diagnostics.inverseMetric[0], 2);
  assert.ok(Math.abs(result.diagnostics.inverseMetric[1] - 9) < 1e-13);
  assert.ok(result.draws.every((q: Float64Array) => Math.abs(q[0]) < 2));
});

for (const method of ['nuts', 'mala']) {
  test(method + ' learns and freezes a full inverse mass in the original coordinates', async () => {
    const { valueGrad, cov } = require('./_gradient-targets.ts').gaussian(2, 0.96);
    const options = { warmup: 1000, draws: 5000, metric: 'dense', inverseMetric: [[1, 0.5], [0.5, 2]] };
    const run = await sampleGradientChain(method, valueGrad, [0, 0], random(45), options);
    const warm = await sampleGradientChain(method, valueGrad, [0, 0], random(45), { ...options, draws: 0 });
    const matrix = run.diagnostics.inverseMetric;
    assert.deepEqual(matrix, warm.diagnostics.inverseMetric);
    assert.equal(matrix[0][1], matrix[1][0]);
    assert.ok(matrix[0][1] / Math.sqrt(matrix[0][0] * matrix[1][1]) > 0.85);
    checkMoment(run.draws, q => q[0], 1);
    checkMoment(run.draws, q => (q[0] - 1) * (q[1] - 1), cov(0, 1));
    checkMoment(run.draws, q => (2 * q[0] - q[1] - 1) ** 2, 8 - 4 * cov(0, 1));
  });
}

test('a fixed inverse mass maps a sheared Gaussian to the unit trajectory', async () => {
  // q = [2z1, z1 + 3z2]. The same uniforms give the same steps in z.
  const unit = require('./_gradient-targets.ts').gaussian(2, 0, 0, 1).valueGrad;
  const shear = (q: Float64Array) => {
    const x = q[0] / 2, y = (q[1] - x) / 3;
    return { value: -(x * x + y * y) / 2, grad: [-x / 2 + y / 6, -y / 3] };
  };
  const settings = { warmup: 0, draws: 40, stepSize: 0.75 };
  const ref = await sampleGradientChain('nuts', unit, [0, 0], random(4), settings);
  const inverseMetric = [[4, 2], [2, 10]];
  const run = await sampleGradientChain('nuts', shear, [0, 0], random(4), { ...settings, metric: 'fixed', inverseMetric });
  assert.deepEqual(run.diagnostics.inverseMetric, inverseMetric);
  run.draws.forEach(([a, b]: number[], i: number) => {
    const [x, y] = ref.draws[i];
    assert.ok(Math.abs(a - 2 * x) < 1e-12 && Math.abs(b - x - 3 * y) < 1e-12);
  });
  for (const bad of [[[1]], [[1, 1], [0, 1]], [[1, 2], [2, 1]]]) {
    await assert.rejects(sampleGradientChain('nuts', unit, [0, 0], random(4),
      { ...settings, metric: 'fixed', inverseMetric: bad }), /inverse mass matrix/);
  }
});

test('NUTS integrators reuse endpoint gradients and recover the same Normal law', async () => {
  for (const [integrator, stages] of Object.entries({ leapfrog: 1, 'minimal-norm': 2, yoshida: 3, omelyan: 5 })) {
    const { draws, diagnostics } = await sampleGradientChain('nuts', normalTarget, [0.1], random(75),
      { integrator, warmup: 0, draws: 3000, stepSize: 0.9 });
    const steps = diagnostics.retained.reduce((n: number, x: any) => n + x.leapfrogCount, 0);
    assert.equal(diagnostics.gradientEvaluations, 1 + stages * steps);
    checkMoment(draws, q => q[0], 0);
    checkMoment(draws, q => q[0] ** 2, 1);
  }
});
