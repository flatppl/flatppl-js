'use strict';

const assert = require('node:assert/strict');
const { test } = require('node:test');
const { ctxFor } = require('./_ctx-factory.ts');
const { buildLogPi } = require('../mcmc-density.ts');

const body = `
a = exp(x)
m = a^2 + a
h = functionof(m, a)
`;
const polynomial = (t: number) => t*t + t;
const logNormal = (r: number) => -.5 * (Math.log(2 * Math.PI) + r*r);

function close(actual: number, expected: number) {
  assert.ok(Math.abs(actual - expected) < 1e-12, `${actual} != ${expected}`);
}

test('a nested function cuts its input even when the caller uses its defining expression', () => {
  for (const arg of ['a', 't = a']) {
    const { ctx } = ctxFor(`x = elementof(reals)
${body.replace('m, a', 'm, ' + arg)}
q = functionof(sum(h.([x, 2*x])), x)
r = functionof(m + sum(h.([x, 2*x])), x)
u = q(0.5)
v = r(0.5)`, 2);
    const sum = polynomial(.5) + polynomial(1);
    close(ctx.fixedValues.get('u'), sum);
    close(ctx.fixedValues.get('v'), sum + polynomial(Math.exp(.5)));
  }
});

test('a distribution parameter respects the scalar and broadcast function boundaries', async () => {
  for (const mu of ['[h(x), h(2*x)]', 'h.([x, 2*x])']) {
    const { ctx } = ctxFor(`x = elementof(reals)
${body}
K = functionof(Normal.(${mu}, 1), x)
lp = logdensityof(K(0.5), [1.0, 2.0])
post = bayesupdate(likelihoodof(K, [1.0, 2.0]), joint(x=Normal(0,1)))`, 2);
    const score = await buildLogPi(ctx, ctx.derivations.post);
    const expected = (x: number) => logNormal(1 - polynomial(x)) + logNormal(2 - polynomial(2*x));
    close((await ctx.getMeasure('lp')).samples[0], expected(.5));
    for (const x of [.5, 0, -.2, .5]) close(score.likOf({x}), expected(x));
  }
});

test('a prior draw reaches a broadcast through the arguments of the inner function', async () => {
  for (const fixed of [false, true]) {
    const { ctx } = ctxFor(`x ~ Normal(0.0,1.0)
${body}
mu = sum(h.(${fixed ? '[0.5, 1.0]' : '[x, 2*x]'}))
y ~ Normal(mu, 1.0)
post = bayesupdate(likelihoodof(kernelof(y, x=x), 2.0), lawof(record(x=x)))`, 2);
    const score = await buildLogPi(ctx, ctx.derivations.post);
    const points = [{x: .5}, {x: 0}, {x: -.25}, {x: .5}];
    const { lik } = score.priorLikBatch(points);
    for (const [i, point] of points.entries()) {
      const x = fixed ? .5 : point.x;
      const expected = logNormal(2 - polynomial(x) - polynomial(2*x));
      close(score.likOf(point), expected);
      close(lik[i], expected);
    }
  }
});
