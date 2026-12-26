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

test('a cut function uses the innermost callback argument for each application', async () => {
  for (const [expr, expected] of [
    ['sum((t -> h(t)).([1.0, 2.0]))', () => 8],
    ['helper(x) + helper(2*x)', (x: number) => polynomial(x) + polynomial(2*x)],
    ['sum(helper.([x, 2*x]))', (x: number) => polynomial(x) + polynomial(2*x)],
    ['sum((t -> nested(t+1)).([x, 2*x]))',
      (x: number) => polynomial(x+1) + polynomial(2*x+1) + 3*x + 2 + 16],
    ['sum(fn(h(_)).([x, 2*x]))', (x: number) => polynomial(x) + polynomial(2*x)],
    ['sum((t -> functionof(m, a)(t+1)).([x, 2*x]))',
      (x: number) => polynomial(x+1) + polynomial(2*x+1)],
    ['sum((t -> h(t) + sum((t -> h(t)).([1.0, 2.0]))).([x, 2*x]))',
      (x: number) => polynomial(x) + polynomial(2*x) + 16],
  ] as const) {
    const { ctx, proc } = ctxFor(`x ~ Normal(0, 1)
${body}
helper(t) = h(t)
nested(t) = t + h(t) + sum((t -> h(t)).([1.0, 2.0]))
mu = ${expr}
b ~ Normal(mu, 1)
y ~ Normal(mu + b, 1)
post = bayesupdate(likelihoodof(kernelof(y, x, b), 0.0), lawof((x=x, b=b)))`, 3);
    assert.deepEqual(proc.diagnostics, []);
    const draws = (await ctx.getMeasure('x')).samples;
    const values = (await ctx.getMeasure('mu')).samples;
    for (const [i, x] of draws.entries()) close(values[i], expected(x));
    const score = await buildLogPi(ctx, ctx.derivations.post);
    const points = [{x: .5, b: -.25}, {x: -.2, b: .125}];
    const { prior, lik } = score.priorLikBatch(points);
    for (const [i, point] of points.entries()) {
      const { x, b } = point;
      const p = logNormal(x) + logNormal(b - expected(x));
      const l = logNormal(b + expected(x));
      close(score.priorOf(point), p);
      close(prior[i], p);
      close(score.likOf(point), l);
      close(lik[i], l);
    }
  }
});

test('a named callback keeps its own cut when a second argument uses the original ancestor', () => {
  const { ctx, proc } = ctxFor(`x = elementof(reals)
${body}
k(t, s) = h(t) + h(s)
f = functionof(sum(k.([x, 2*x], [a, a])), x)
r = f(0.5)`, 2);
  assert.deepEqual(proc.diagnostics, []);
  close(ctx.fixedValues.get('r'), polynomial(.5) + polynomial(1) + 2*polynomial(Math.exp(.5)));
});

test('an outer boundary cannot bind a free input of a separately reified lambda', () => {
  for (const [source, message] of [
    ['x = elementof(reals)', /elementof input unbound/],
    ['x ~ Normal(0, 1)', /cannot capture a draw/],
  ] as const) {
    const { proc } = ctxFor(`${source}
${body}
k = t -> h(t) + h(a)
f = functionof(sum(k.([x, 2*x])), x)
r = f(0.5)`, 2);
    const errors = proc.diagnostics.filter((d: any) => d.severity === 'error');
    assert.equal(errors.length, 1);
    assert.match(errors[0].message, message);
  }
});
