'use strict';

const assert = require('node:assert/strict');
const { test } = require('node:test');
const { ctxFor } = require('./_ctx-factory.ts');
const { inBothModes } = require('./_perf-helpers.ts');
const { buildLogPi, evaluateDerivedBindings } = require('../mcmc-density.ts');
const { buildPriorTransform } = require('../prior-transform.ts');

const normal = (x: number, mu: number, sigma: number) =>
  -Math.log(sigma * Math.sqrt(2 * Math.PI)) - .5 * ((x - mu) / sigma) ** 2;

inBothModes('scalar scoring reuses fixed values and retains required derived priors', 'mcmc.scalarEnv', async () => {
  for (const derivedPrior of [false, true]) {
    const { ctx } = ctxFor(`
data = [1, 2]
a ~ Normal(0, 1)
scale = exp(a)
b ~ Normal(0, ${derivedPrior ? 'scale' : '2'})
mean = a + b
y ~ iid(Normal(mean, 1), 2)
P = lawof(record(a=a, b=b))
K = kernelof(y, a=a, b=b)
L = likelihoodof(K, data)
post = bayesupdate(L, P)
`, 1);
    const scorer = await buildLogPi(ctx, ctx.derivations.post);
    const points = [{ a: .2, b: -.3 }, { a: -.6, b: 1.2 }];
    const batch = scorer.logPiBatch(points);
    for (const [i, p] of points.entries()) {
      const prior = normal(p.a, 0, 1) + normal(p.b, 0, derivedPrior ? Math.exp(p.a) : 2);
      const lik = normal(1, p.a + p.b, 1) + normal(2, p.a + p.b, 1);
      for (const [actual, expected] of [[scorer.priorOf(p), prior], [scorer.likOf(p), lik],
        [scorer.logPi(p), prior + lik], [batch[i], prior + lik]]) {
        assert.ok(Math.abs(actual - expected) < 1e-11, `${actual} != ${expected}`);
      }
    }
  }
});

test('a conditional prior skips unrelated bindings during setup and scoring', async (t: any) => {
  const { ctx } = ctxFor(`
a ~ Normal(0, 1)
scale = exp(a)
b ~ Normal(0, scale)
unused = sin(a)
y ~ Normal(a + b, 1)
P = lawof((a = a, b = b))
post = bayesupdate(likelihoodof(kernelof(y, a, b), 2), P)
`, 1);
  const evaluate = t.mock.method(require('../sampler.ts'), 'evaluateExpr');
  const get = t.mock.method(ctx.bindings, 'get');
  const scorer = await buildLogPi(ctx, ctx.derivations.post);
  assert.ok(!get.mock.calls.some((c: any) => c.arguments[0] === 'unused'));
  const point = { a: 0, b: 1 };
  const expected = normal(0, 0, 1) + normal(1, 0, 1) + normal(2, 1, 1);
  assert.ok(Math.abs(scorer.logPi(point) - expected) < 1e-12);
  assert.ok(Math.abs(scorer.logPiBatch([point])[0] - expected) < 1e-12);
  assert.ok(!evaluate.mock.calls.some((c: any) => c.arguments[0]?.op === 'sin'));
});

for (const call of ['square(a + b)', 'projected(a + b)']) test(`a conditional prior evaluates ${call} at each point`, async () => {
  const { ctx } = ctxFor(`
a = elementof(reals)
b = elementof(reals)
x = elementof(reals)
square(t) = t * t
pair = (square, 1)
projected = pair[1]
center = ${call}
x_draw ~ Normal(center, 1)
P = jointchain(joint(a = Normal(0, 1), b = Normal(0, 1)), kernelof((x = x_draw), a, b))
y ~ Normal(x, 1)
post = bayesupdate(likelihoodof(kernelof(y, a, b, x), 1), P)
`, 4);
  const scorer = await buildLogPi(ctx, ctx.derivations.post);
  const cube = buildPriorTransform(ctx, ctx.derivations.post);
  // Normal quantiles at 0.5 and Phi(1) give a = 0, b = 1, and median x = 1.
  const draw = cube.transform(Float64Array.of(0.5, 0.8413447460685429, 0.5));
  assert.ok(Math.abs(draw.x - 1) < 1e-12);
  const points = [{ a: 2, b: -1, x: 3 }, { a: 1, b: 2, x: 5 }];
  const batch = scorer.logPiBatch(points);
  for (const [i, p] of points.entries()) {
    const prior = normal(p.a, 0, 1) + normal(p.b, 0, 1) + normal(p.x, (p.a + p.b) ** 2, 1);
    assert.equal(evaluateDerivedBindings(ctx, p).center, (p.a + p.b) ** 2);
    scorer.probePrior(p);
    assert.ok(Math.abs(scorer.priorOf(p) - prior) < 1e-12);
    assert.ok(Math.abs(batch[i] - prior - normal(1, p.x, 1)) < 1e-12);
  }
});
