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

for (const law of ['Normal(0, 1)', 'Bernoulli(0.3)']) {
  test(`a private ${law} in a comparison is integrated conditional on the kernel inputs`, async () => {
    const erf = require('@stdlib/math-base-special-erf');
    for (const mode of ['hidden', 'prior', 'given']) {
      const { ctx } = ctxFor(`
A ~ Normal(0, 1)
h ~ ${law}
flag = A + h > 0.5
y ~ ifelse(flag, Normal(A, 1), Normal(A, 5))
k = kernelof(y, a=A${mode === 'given' ? ', h=h' : ''})
post = bayesupdate(likelihoodof(k, 2.0), lawof(record(a=A${mode === 'hidden' ? '' : ', h=h'})))
`, 64);
      const expected = (a: number, h: number) => {
        const p = mode === 'given' ? +(a + h > .5)
          : law.startsWith('Normal') ? .5 * (1 + erf((a - .5) / Math.SQRT2))
          : a > .5 ? 1 : a > -.5 ? .3 : 0;
        return Math.log(p * Math.exp(normal(2 - a, 1)) + (1 - p) * Math.exp(normal(2 - a, 5)));
      };
      const score = await buildLogPi(ctx, ctx.derivations.post);
      const points = [{ A: 0, h: 1 }, { A: 0, h: 0 }, { A: -.5, h: 1 }, { A: .5, h: 0 }, { A: 1, h: 0 }];
      const { lik } = score.priorLikBatch(points);
      for (const [i, point] of points.entries()) {
        close(score.likOf(point), expected(point.A, point.h));
        close(lik[i], expected(point.A, point.h));
      }
      const post = await ctx.getMeasure('post');
      const weight = (i: number) => expected(post.fields.a.samples[i], post.fields.h?.samples[i]);
      for (let i = 1; i < post.logWeights.length; i++) {
        close(post.logWeights[i] - post.logWeights[0], weight(i) - weight(0));
      }
    }
  });
}

test('an observation of the parent supplies the comparison and pays its mass once', async () => {
  const { ctx } = ctxFor(`
A ~ Normal(0, 1)
h ~ Bernoulli(0.3)
flag = A + h > 0.5
y ~ ifelse(flag, Normal(A, 1), Normal(A, 5))
k = kernelof(record(h=h, y=y), A)
post = bayesupdate(likelihoodof(k, record(h=1, y=2.0)), lawof(record(A=A)))
`, 2);
  const score = await buildLogPi(ctx, ctx.derivations.post);
  const { lik } = score.priorLikBatch([{ A: 0 }, { A: -.5 }]);
  close(lik[0], Math.log(.3) + normal(2, 1));
  close(lik[1], Math.log(.3) + normal(2.5, 5));
});

test('a zero marginal probability removes a singular branch', async () => {
  const { ctx } = ctxFor(`
A ~ Normal(0, 1)
h ~ Bernoulli(0.3)
flag = A + h > 0.5
y ~ ifelse(flag, Normal(A, 1), Gamma(0.5, 1))
k = kernelof(y, A)
lp = logdensityof(k(1.0), 0.0)
`, 2);
  close((await ctx.getMeasure('lp')).samples[0], normal(1, 1));
});

test('a changing sign and a zero coefficient preserve the comparison at equality', async () => {
  const { ctx } = ctxFor(`
A ~ Normal(0, 1)
h ~ Normal(mu=2, sigma=1)
flag = A * h <= A
y ~ ifelse(flag, Normal(A, 1), Normal(A, 5))
post = bayesupdate(likelihoodof(kernelof(y, A), 2.0), lawof(record(A=A)))
`, 3);
  const score = await buildLogPi(ctx, ctx.derivations.post);
  const { lik } = score.priorLikBatch([{ A: -1 }, { A: 0 }, { A: 1 }]);
  const p = 0.15865525393145705; // P(h ≤ 1)
  close(lik[0], Math.log((1 - p) * Math.exp(normal(3, 1)) + p * Math.exp(normal(3, 5))));
  close(lik[1], normal(2, 1));
  close(lik[2], Math.log(p * Math.exp(normal(1, 1)) + (1 - p) * Math.exp(normal(1, 5))));
});

test('selector log tails survive probability underflow and large finite residuals', async () => {
  const cases: [string, string, number][] = [
    ['Normal(A, 1)', 'h > 40.0', -804.6084420137538], // log P(Z > 40)
    ['Normal(-1e308, 1e308)', 'h > 1e308', -3.783184333682032], // log P(Z > 2)
    ['Poisson(800)', 'h <= 0', -800],
  ];
  for (const [law, flag, logMass] of cases) {
    const { ctx } = ctxFor(`
A ~ Normal(0, 1)
h ~ ${law}
flag = ${flag}
y ~ ifelse(flag, Normal(A, 1), Normal(100, 1))
post = bayesupdate(likelihoodof(kernelof(y, A), 0.0), lawof(record(A=A)))
`, 2);
    const score = await buildLogPi(ctx, ctx.derivations.post);
    // The other branch contributes less than exp(-4000) of the total.
    close(score.likOf({ A: 0 }), logMass + normal(0, 1));
  }
});

test('equivalent affine comparisons integrate the same lower tail', async () => {
  // At A = -0.5 each condition includes exactly h ≤ 1.
  const cases: [string, number][] = [
    ['Uniform(interval(-1.0, 2.0))', 2/3],
    ['Exponential(2)', 1 - Math.exp(-2)],
    ['Laplace(0, 1)', 1 - Math.exp(-1)/2],
    ['StudentT(2)', (1 + 1/Math.sqrt(3))/2],
    ['Normal(0, 1)', 0.8413447460685429],
    ['Poisson(2)', 3 * Math.exp(-2)],
  ];
  for (const [law, p] of cases) {
    for (const flag of ['A + h <= 0.5', '!(A + h > 0.5)', '0.5 >= h + A']) {
      const { ctx } = ctxFor(`
A ~ Normal(0, 1)
h ~ ${law}
flag = ${flag}
y ~ ifelse(flag, Normal(A, 1), Normal(A, 5))
post = bayesupdate(likelihoodof(kernelof(y, A), 2.0), lawof(record(A=A)))
`, 2);
      const score = await buildLogPi(ctx, ctx.derivations.post);
      close(score.likOf({ A: -.5 }), Math.log(p * Math.exp(normal(2.5, 1)) + (1 - p) * Math.exp(normal(2.5, 5))));
    }
  }
});

test('Poisson comparisons include the boundary atom only on the closed side', async () => {
  for (const strict of [true, false]) {
    const { ctx } = ctxFor(`
A ~ Normal(0, 1)
h ~ Poisson(2)
flag = A * h ${strict ? '<' : '<='} A
y ~ ifelse(flag, Normal(A, 1), Normal(A, 5))
post = bayesupdate(likelihoodof(kernelof(y, A), 2.0), lawof(record(A=A)))
`, 32);
    const expected = (a: number) => {
      const p0 = Math.exp(-2), p1 = 2 * p0;
      const p = a === 0 ? +!strict : a > 0 ? p0 + (strict ? 0 : p1) : 1 - p0 - (strict ? p1 : 0);
      return Math.log(p * Math.exp(normal(2 - a, 1)) + (1 - p) * Math.exp(normal(2 - a, 5)));
    };
    const score = await buildLogPi(ctx, ctx.derivations.post);
    const points = [{ A: -1 }, { A: 0 }, { A: 1 }];
    const { lik } = score.priorLikBatch(points);
    for (const [i, point] of points.entries()) close(lik[i], expected(point.A));
    const post = await ctx.getMeasure('post');
    const a = post.fields.A.samples;
    for (let i = 1; i < a.length; i++) {
      close(post.logWeights[i] - post.logWeights[0], expected(a[i]) - expected(a[0]));
    }
  }
});

test('a rounded quotient cannot decide which Poisson atoms satisfy a comparison', async () => {
  // For each predicate count the lower tail through k, then complement
  // if needed. The predicate uses the same arithmetic as the observed joint.
  const cases: [string, number, boolean][] = [
    ['4.1*h < 28.7', 7, false],
    ['2.1 > 0.3*h', 6, false],
    ['-4.1*h > -28.7', 7, false],
    ['!(4.1*h < 28.7)', 7, true],
    ['1.3*h > 7.8', 5, true],
    ['1e16+h <= 1e16', 1, false],
  ];
  for (const [flag, k, complement] of cases) {
    const { ctx } = ctxFor(`
A ~ Normal(0, 1)
h ~ Poisson(8)
flag = ${flag}
y ~ ifelse(flag, Normal(A, 1), Normal(A, 5))
post = bayesupdate(likelihoodof(kernelof(y, A), 2.0), lawof(record(A=A)))
`, 16);
    let atom = Math.exp(-8), mass = atom;
    for (let i = 1; i <= k; i++) {
      atom *= 8 / i;
      mass += atom;
    }
    const p = complement ? 1 - mass : mass;
    const expected = (a: number) =>
      Math.log(p * Math.exp(normal(2 - a, 1)) + (1 - p) * Math.exp(normal(2 - a, 5)));
    const score = await buildLogPi(ctx, ctx.derivations.post);
    close(score.likOf({ A: 0 }), expected(0));
    const post = await ctx.getMeasure('post');
    const a = post.fields.A.samples;
    for (let i = 1; i < a.length; i++) {
      close(post.logWeights[i] - post.logWeights[0], expected(a[i]) - expected(a[0]));
    }
  }
});
