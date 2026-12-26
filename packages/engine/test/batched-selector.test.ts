'use strict';

const assert = require('node:assert/strict');
const { test } = require('node:test');
const { ctxFor } = require('./_ctx-factory.ts');
const { buildLogPi } = require('../mcmc-density.ts');

const model = `
z ~ Bernoulli(0.3)
A ~ Normal(0, 1)
y ~ ifelse(z, Normal(A, 1), Normal(A, 5))
`;

const normal = (x: number, sigma: number) =>
  -Math.log(sigma * Math.sqrt(2 * Math.PI)) - .5 * (x / sigma) ** 2;

function close(actual: number, expected: number) {
  assert.ok(Math.abs(actual - expected) < 1e-12, `${actual} != ${expected}`);
}

test('a selector derived from a kernel input is known at each point', async () => {
  for (const flag of ['A > 0.5', 'twice > 1.0']) {
    const { ctx } = ctxFor(`
A ~ Normal(0.0, 1.0)
twice = 2.0 * A
flag = ${flag}
y ~ ifelse(flag, Normal(A, 1), Normal(A, 5))
post = bayesupdate(likelihoodof(kernelof(y, A), 2.0), lawof(record(A=A)))
`, 2);
    const score = await buildLogPi(ctx, ctx.derivations.post);
    const points = [{A: 0}, {A: 1.3}, {A: .5}, {A: 0}];
    const { lik } = score.priorLikBatch(points);
    for (const [i, point] of points.entries()) {
      const expected = normal(2 - point.A, point.A > .5 ? 1 : 5);
      close(score.likOf(point), expected);
      close(lik[i], expected);
    }
  }
});

for (const joint of [false, true]) {
  test(`each kernel conditions only on its own selector inputs (joint = ${joint})`, async () => {
    const { ctx } = ctxFor(model + `
given = likelihoodof(kernelof(y, A, z), 2.0)
hidden = likelihoodof(kernelof(y, A), 2.0)
post = bayesupdate(${joint ? 'joint_likelihood(given, hidden)' : 'given'}, lawof(record(A=A, z=z)))
`, 2);
    const scorer = await buildLogPi(ctx, ctx.derivations.post);
    const points = [{ A: 0, z: 1 }, { A: 0, z: 0 }, { A: 1, z: 0 }];
    for (const batch of [points.slice(0, 1), points, points.slice().reverse()]) {
      const { prior, lik } = scorer.priorLikBatch(batch);
      const total = scorer.logPiBatch(batch);
      for (const [i, point] of batch.entries()) {
        const { A, z } = point;
        const pr = normal(A, 1) + Math.log(z ? .3 : .7);
        const a = normal(2 - A, 1), b = normal(2 - A, 5);
        const ll = (z ? a : b) + (joint ? Math.log(.3 * Math.exp(a) + .7 * Math.exp(b)) : 0);
        close(prior[i], pr);
        close(lik[i], ll);
        close(total[i], pr + ll);
        close(scorer.logPi(point), pr + ll);
      }
    }
  });
}

test('a selector binds through the public input label to the prior draw', async () => {
  const { ctx } = ctxFor(model + `
q ~ Bernoulli(0.6)
L = likelihoodof(kernelof(y, A=A, flag=z), 2.0)
post = bayesupdate(L, lawof(record(A=A, flag=q)))
`, 16);
  const scorer = await buildLogPi(ctx, ctx.derivations.post);
  const points = [{ A: 0, q: 0 }, { A: 0, q: 1 }];
  const { lik } = scorer.priorLikBatch(points);
  for (const [i, point] of points.entries()) {
    const expected = normal(2, point.q ? 1 : 5);
    close(scorer.likOf(point), expected);
    close(lik[i], expected);
  }

  const post = await ctx.getMeasure('post');
  const a = post.fields.A.samples, flag = post.fields.flag.samples;
  const weight = (i: number) => normal(2 - a[i], flag[i] ? 1 : 5);
  assert.equal(new Set(flag).size, 2);
  for (let i = 1; i < flag.length; i++) {
    close(post.logWeights[i] - post.logWeights[0], weight(i) - weight(0));
  }
});

test('a two-way categorical selector uses its one-based index', async () => {
  const { ctx } = ctxFor(`
z ~ Categorical([0.3, 0.7])
A ~ Normal(0, 1)
a ~ Normal(A, 1)
b ~ Normal(A, 5)
xs = [a, b]
y = xs[z]
post = bayesupdate(likelihoodof(kernelof(y, A, z), 2.0), lawof(record(A=A, z=z)))
`, 2);
  const scorer = await buildLogPi(ctx, ctx.derivations.post);
  const { lik } = scorer.priorLikBatch([{ A: 0, z: 2 }, { A: 0, z: 1 }]);
  close(lik[0], normal(2, 5));
  close(lik[1], normal(2, 1));
});

test('an infinite density on an unselected branch contributes nothing', async () => {
  const { ctx } = ctxFor(`
z ~ Bernoulli(0.3)
A ~ Normal(0, 1)
y ~ ifelse(z, Normal(A, 1), Gamma(0.5, 1))
post = bayesupdate(likelihoodof(kernelof(y, A, z), 0.0), lawof(record(A=A, z=z)))
`, 2);
  const scorer = await buildLogPi(ctx, ctx.derivations.post);
  const point = { A: 0, z: 1 };
  close(scorer.likOf(point), normal(0, 1));
  close(scorer.priorLikBatch([point]).lik[0], normal(0, 1));
});
