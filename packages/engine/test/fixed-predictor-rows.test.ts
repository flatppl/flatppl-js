'use strict';

const { test } = require('node:test');
const assert = require('node:assert/strict');
const { ctxFor } = require('./_ctx-factory.ts');
const { inBothModes } = require('./_perf-helpers.ts');
const { buildLogPi } = require('../mcmc-density.ts');
const densityPrims = require('../density-prims.ts');
const perfConfig = require('../perf-config.ts');
const { createWorkerHandler } = require('../worker.ts');
const regression = require('../regression.ts');

const setting = 'density.fixedLikelihood';
const invlogit = (x: number) => 1 / (1 + Math.exp(-x));
const logFactorial = (n: number) => {
  let s = 0;
  for (let i = 2; i <= n; i++) s += Math.log(i);
  return s;
};
const repeat = <T>(rows: T[]) => [...rows, ...rows, ...rows];
const near = (x: number, y: number) => Number.isFinite(y)
  ? assert.ok(Math.abs(x - y) < 1e-11 + 64 * Number.EPSILON * Math.abs(y), `${x} != ${y}`)
  : assert.equal(x, y);

async function scorer(source: string) {
  const { ctx } = ctxFor(source, 1);
  return buildLogPi(ctx, ctx.derivations.posterior);
}

const rows = repeat([[1, 0, true], [2, -1, false], [1, 0, false], [1, 1, true]] as const);
const bernoulliSource = `
alpha ~ Normal(0, 1)
beta ~ iid(Normal(0, 1), 2)
x = ${JSON.stringify(rows.map(r => r[0]))}
z = ${JSON.stringify(rows.map(r => r[1]))}
X = colstack([x, z])
observed = ${JSON.stringify(rows.map(r => r[2]))}
y ~ Bernoulli.(invlogit.(alpha .+ X * beta))
P = lawof(record(alpha = alpha, beta = beta))
K = kernelof(record(y = y), alpha = alpha, beta = beta)
posterior = bayesupdate(likelihoodof(K, record(y = observed)), P)
`;

test('prepared Bernoulli matrix predictors score each distinct row and outcome once per atom', async (t: import('node:test').TestContext) => {
  const logpdf = densityPrims.builtinLogdensityofPositional;
  let calls = 0;
  t.mock.method(densityPrims, 'builtinLogdensityofPositional', (kernel: string, params: number[], x: number) => {
    if (kernel === 'Bernoulli') calls++;
    return logpdf(kernel, params, x);
  });
  const score = await scorer(bernoulliSource);
  const points = [{ alpha: -1.6, beta: [.7, .3] }, { alpha: .9, beta: [.4, -1.2] },
    { alpha: 50, beta: [0, 0] }, { alpha: .5, beta: [.1, -.4] }];
  const expected = points.map(({ alpha, beta }) => rows.reduce((total, [x, z, y]) => {
    const p = invlogit(alpha + (x * beta[0] + z * beta[1]));
    return total + (y ? Math.log(p) : Math.log1p(-p));
  }, 0));
  for (const [i, pt] of points.entries()) near(score.likOf(pt), expected[i]);
  assert.equal(calls, 4 * points.length);
  calls = 0;
  score.priorLikBatch(points).lik.forEach((value: number, i: number) => near(value, expected[i]));
  assert.equal(calls, 4 * points.length);
});

test('prepared BernoulliLogitGLM groups fixed rows and keeps the native logit score', async (t: import('node:test').TestContext) => {
  const source = bernoulliSource.replace('y ~ Bernoulli.(invlogit.(alpha .+ X * beta))',
    'reg = standard_module("regression", "0.1")\ny ~ reg.BernoulliLogitGLM(X, alpha, beta)');
  const prepare = regression.prepare;
  const sizes: number[] = [];
  t.mock.method(regression, 'prepare', (name: string, kwargs: any) => {
    sizes.push(kwargs.x.shape[0]);
    return prepare(name, kwargs);
  });
  const score = await scorer(source);
  const points = [{ alpha: -1.6, beta: [.7, .3] }, { alpha: 50, beta: [0, 0] }];
  const expected = points.map(({ alpha, beta }) => rows.reduce((total, [x, z, y]) => {
    const eta = alpha + x * beta[0] + z * beta[1];
    const signed = y ? eta : -eta;
    return total + Math.min(0, signed) - Math.log1p(Math.exp(-Math.abs(signed)));
  }, 0));
  points.forEach((point, i) => near(score.likOf(point), expected[i]));
  score.priorLikBatch(points).lik.forEach((value: number, i: number) => near(value, expected[i]));
  assert.deepEqual(sizes, [4, 4, 4, 4]);
});

inBothModes('prepared GLMs compute indexed coefficients for each proposal',
  'density.glmAggregateParameters', async () => {
    const grid = [[1, 3, 5], [2, 4, 6]];
    const weights = [.5, .25, .75];
    const design = [[1, 2], [3, 1], [1, -2]];
    const observed = [.2, 1.5, -.8];
    const score = await scorer(`
reg = standard_module("regression", "0.1")
alpha ~ Normal(0.0, 1.0)
gamma ~ Normal(0.0, 1.0)
grid = rowstack(${JSON.stringify(grid)})
weights = ${JSON.stringify(weights)}
beta[.i] := weights[.j] / sqrt(1.0 + gamma * gamma * grid[.i,.j])
X = rowstack(${JSON.stringify(design)})
y ~ reg.NormalGLM(X, alpha, beta, 1.25)
P = lawof(record(alpha = alpha, gamma = gamma))
K = kernelof(y, alpha, gamma)
posterior = bayesupdate(likelihoodof(K, ${JSON.stringify(observed)}), P)
`);
    const points = [{ alpha: .3, gamma: -.25 }, { alpha: -2, gamma: .1 }, { alpha: 0, gamma: 1.9 }];
    const expected = points.map(({ alpha, gamma }) => {
      const beta = grid.map(row => row.reduce((sum, cell, j) =>
        sum + weights[j] / Math.sqrt(1 + gamma * gamma * cell), 0));
      return design.reduce((sum, [x, z], i) => {
        const residual = (observed[i] - (alpha + x * beta[0] + z * beta[1])) / 1.25;
        return sum - .5 * Math.log(2 * Math.PI) - Math.log(1.25) - .5 * residual * residual;
      }, 0);
    });
    points.forEach((point, i) => near(score.likOf(point), expected[i]));
    near(score.likOf(points[0]), expected[0]);
    score.priorLikBatch(points).lik.forEach((value: number, i: number) => near(value, expected[i]));
  });

test('the worker samples the same repeated-row Bernoulli posterior with grouping enabled', async () => {
  async function run(enabled: boolean) {
    const previous = perfConfig.setOptimization(setting, enabled);
    try {
      const worker = createWorkerHandler();
      worker.handle({ type: 'init', seed: 12 });
      const result = await worker.handle({ type: 'mcmcRun', source: bernoulliSource,
        name: 'posterior', sampleCount: 140, seed: 12,
        inferenceOpts: { backend: 'ram', chains: 2, warmup: 60, draws: 70, seed: 12 } });
      assert.equal(result.type, 'mcmcResult', result.message);
      return result.measure;
    } finally { perfConfig.setOptimization(setting, previous); }
  }
  const grouped = await run(true);
  const ordinary = await run(false);
  assert.equal(grouped.diagnostics.acceptRate, ordinary.diagnostics.acceptRate);
  for (const key of ['alpha', 'beta']) grouped.fields[key].samples.forEach((x: number, i: number) => near(x, ordinary.fields[key].samples[i]));
});

inBothModes('fixed gathers retain each Binomial trial count, coefficient, and boundary', setting, async () => {
  const rows = repeat([[1, 2, 0], [1, 4, 0], [2, 4, 4], [2, 4, 2]]);
  const score = await scorer(`
a ~ iid(Normal(0, 1), 2)
index = ${JSON.stringify(rows.map(r => r[0]))}
trials = ${JSON.stringify(rows.map(r => r[1]))}
observed = ${JSON.stringify(rows.map(r => r[2]))}
y ~ Binomial.(n = trials, p = invlogit.(a[index]))
P = lawof(record(a = a))
K = kernelof(y, a = a)
posterior = bayesupdate(likelihoodof(K, observed), P)
`);
  const points = [{ a: [-.5, 1.2] }, { a: [-1000, 1] }, { a: [-1000, 1000] }, { a: [1000, .7] }];
  const expected = points.map(pt => rows.reduce((total, [index, n, k]) => {
    const p = invlogit(pt.a[index - 1]);
    if (p === 0) return total + (k === 0 ? 0 : -Infinity);
    if (p === 1) return total + (k === n ? 0 : -Infinity);
    return total + logFactorial(n) - logFactorial(k) - logFactorial(n - k)
      + k * Math.log(p) + (n - k) * Math.log1p(-p);
  }, 0));
  for (const [i, pt] of points.entries()) near(score.likOf(pt), expected[i]);
  score.priorLikBatch(points).lik.forEach((value: number, i: number) => near(value, expected[i]));
});

inBothModes('repeated Poisson cells retain rare-event log rates and large count densities', setting, async () => {
  const rows = repeat([[0, 0], [1, 0], [0, 3], [1, 100]]);
  const score = await scorer(`
a ~ Normal(0, 1)
x = ${JSON.stringify(rows.map(r => r[0]))}
observed = ${JSON.stringify(rows.map(r => r[1]))}
y ~ Poisson.(exp.(a .+ x))
P = lawof(record(a = a))
K = kernelof(y, a = a)
posterior = bayesupdate(likelihoodof(K, observed), P)
`);
  const points = [{ a: -800 }, { a: -745 }, { a: Math.log(100) }, { a: -1 }];
  const expected = points.map(({ a }) => rows.reduce((total, [x, y]) => {
    const eta = a + x;
    return total + y * eta - Math.exp(eta) - logFactorial(y);
  }, 0));
  for (const [i, pt] of points.entries()) near(score.likOf(pt), expected[i]);
  score.priorLikBatch(points).lik.forEach((value: number, i: number) => near(value, expected[i]));
});

inBothModes('fixed predictors distinguish signed zero before division', setting, async () => {
  const score = await scorer(`
a ~ Normal(0, 1)
x = [0.0, -0.0, 0.0, -0.0, 0.0, -0.0]
y ~ Bernoulli.(invlogit.(a ./ x))
P = lawof(record(a = a))
K = kernelof(y, a = a)
posterior = bayesupdate(likelihoodof(K, [true, true, true, true, true, true]), P)
`);
  assert.equal(score.likOf({ a: 1 }), -Infinity);
  assert.equal(score.likOf({ a: -1 }), -Infinity);
  assert.deepEqual(Array.from(score.priorLikBatch([{ a: 1 }, { a: -1 }]).lik), [-Infinity, -Infinity]);
});

inBothModes('proposal-dependent observation columns cannot be shortened by fixed rows', setting, async () => {
  const score = await scorer(`
a ~ iid(Normal(0, 1), 4)
x = [1, 2, 1, 2]
y ~ Bernoulli.(invlogit.(a .+ x))
P = lawof(record(a = a))
K = kernelof(y, a = a)
posterior = bayesupdate(likelihoodof(K, [true, false, true, false]), P)
`);
  const points = [{ a: [.35, -1.2, 1.1, 5] }, { a: [.35, 1.1, -1.2, 5] }];
  const expected = points.map(pt => [1, 2, 1, 2].reduce((total, x, i) => {
    const p = invlogit(pt.a[i] + x);
    return total + (i % 2 ? Math.log1p(-p) : Math.log(p));
  }, 0));
  for (const [i, pt] of points.entries()) near(score.likOf(pt), expected[i]);
  score.priorLikBatch(points).lik.forEach((value: number, i: number) => near(value, expected[i]));
});
