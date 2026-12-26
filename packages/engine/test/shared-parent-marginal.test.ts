'use strict';

// §04 reification integrates a shared parent once over all observations.
const { test } = require('node:test');
const assert = require('node:assert/strict');
const { makeMatCtx } = require('./_materialise-helpers.ts');

async function check(source: string, expected: number) {
  const { ctx } = makeMatCtx(source, { sampleCount: 1 });
  const result = await ctx.getMeasure('ld');
  const actual = result.value?.data[0] ?? result.samples[0];
  assert.ok(actual === expected || Math.abs(actual - expected) < 1e-12,
    `${source}: got ${actual}, expected ${expected}`);
}

test('broadcast locations and scales preserve a shared Normal mean', async () => {
  // Covariance [[2,1],[1,2]] has determinant 3 and quadratic form 1/8.
  const expected = -Math.log(2 * Math.PI) - Math.log(3) / 2 - 1 / 16;
  for (const law of ['Normal.([z,z], [1.0,1.0])', 'Normal.(z .* [1.0,1.0], 1.0)', 'MvNormal([z,z], eye(2))']) {
    await check(`z ~ Normal(0.0,1.0)
x ~ ${law}
ld = logdensityof(lawof(x), [0.5,0.25])`, expected);
  }
  // Scaling only the second coordinate by two divides the density by two.
  await check(`z ~ Normal(0.0,1.0)
s = [1.0,2.0]
x ~ Normal.(mu = z .* s, sigma = s)
ld = logdensityof(lawof(x), [0.5,0.5])`, expected - Math.log(2));
});

test('a broadcast and its sibling share covariance across record fields', async () => {
  // The three-dimensional identity plus the all-ones matrix has determinant 4.
  await check(`z ~ Normal(0.0,1.0)
x ~ Normal.([z,z], [1.0])
y ~ Normal(z,1.0)
ld = logdensityof(lawof(record(x=x, y=y)), record(x=[0.0,0.0], y=0.0))`,
  -1.5 * Math.log(2 * Math.PI) - Math.log(2));
});

test('broadcast observations integrate one Gamma rate', async () => {
  // The joint integrands are t^4 exp(-3t)/2 and 2t^3 exp(-2t), respectively.
  const source = `t ~ Gamma(2.0,1.0)
x ~ Poisson.([t,t])
y ~ Exponential.([t, 2.0*t])
`;
  await check(source + 'ld = logdensityof(lawof(x), [2,1])', Math.log(4 / 81));
  await check(source + 'ld = logdensityof(lawof(y), [0.5,0.25])', Math.log(3 / 4));
  await check(source + 'ld = logdensityof(lawof(x), [-1,1])', -Infinity);
  await check(source + 'ld = logdensityof(lawof(y), [0.5,-0.25])', -Infinity);
});

test('broadcast observations integrate one Exponential standard deviation', async () => {
  // Midpoint integration over t = log(s), integrand
  // exp(-exp(t) - 5 exp(-2t)/32 - t) / (2π).
  await check(`s ~ Exponential(1.0)
x ~ Normal.([0.0,0.0], s)
ld = logdensityof(lawof(x), [0.5,0.25])`, -1.94940533893549);
});

test('a finite conditional mass is evaluated at each parent atom', async () => {
  // Given b and c, y has variance two. The observation pins c.
  const density = (mean: number) => Math.exp(-((mean - 0.5) ** 2) / 4) / Math.sqrt(4 * Math.PI);
  await check(`b ~ Bernoulli(0.3)
c ~ Bernoulli(ifelse(b, 0.9, 0.2))
g ~ Normal(0.0,1.0)
y ~ Normal(g + 1.0*b + 2.0*c,1.0)
ld = logdensityof(lawof(record(c=c, y=y)), record(c=true, y=0.5))`,
  Math.log(0.7 * 0.2 * density(2) + 0.3 * 0.9 * density(3)));
  await check(`b ~ Bernoulli(0.3)
c ~ Binomial(2, ifelse(b, 1.0, 0.0))
g ~ Normal(0.0,1.0)
y ~ Normal(g + c,1.0)
ld = logdensityof(lawof(y), 0.5)`, Math.log(0.7 * density(0) + 0.3 * density(2)));
});

test('broadcast cells retain dependencies on caller-supplied scales', () => {
  const { ctx } = makeMatCtx(`z ~ Normal(0.0,1.0)
s = [1.0,2.0]
x ~ Normal.([z,z],s)
L = lawof(x)`);
  const { lowerMeasure } = require('../clm.ts');
  const { reduce } = lowerMeasure('L', ctx, { freeInputs: ['s'] });
  assert.equal(reduce.method, 'refuse');
  assert.match(reduce.reason, /depends on 's'/);
});

test('a record field taking iid copies of a reified law has independent parents', async () => {
  // The field makes independent N(0,2) draws, independent of the sibling v.
  await check(`v ~ Normal(0.0,1.0)
z ~ Normal(v,1.0)
x ~ iid(lawof(z),2)
ld = logdensityof(lawof(record(v=v, x=x)), record(v=1.0, x=[0.5,0.25]))`,
  -Math.log(2 * Math.PI) / 2 - 0.5 - Math.log(4 * Math.PI) - (0.5**2 + 0.25**2) / 4);
});
