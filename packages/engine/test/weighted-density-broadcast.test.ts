'use strict';

const { test } = require('node:test');
const assert = require('node:assert/strict');
const { density, orchestrator } = require('..');
const { makeMatCtx } = require('./_materialise-helpers.ts');

test('density log weights bind both the nested measure and its score point', async () => {
  const { ctx } = makeMatCtx(`
shifted = logweighted(q -> logdensityof(Normal(0, 1), q + 1), Normal(0, 1))
dependent = logweighted(q -> logdensityof(Normal(q, 1), 0), Normal(0, 1))
composite = logweighted(q -> logdensityof(weighted(q, Dirac(0)), 0), Uniform(interval(0, 1)))
a = logdensityof(shifted, 2)
b = logdensityof(dependent, 2)
c = logdensityof(composite, 0.3)
`, { sampleCount: 1 });
  const a = (await ctx.getMeasure('a')).samples[0];
  const b = (await ctx.getMeasure('b')).samples[0];
  const c = (await ctx.getMeasure('c')).samples[0];
  assert.ok(Math.abs(a - (-Math.log(2 * Math.PI) - 6.5)) < 1e-12);
  assert.ok(Math.abs(b - (-Math.log(2 * Math.PI) - 4)) < 1e-12);
  assert.ok(Math.abs(c - Math.log(0.3)) < 1e-12);
});

test('a density log weight evaluates its score point for each input atom', () => {
  const { ctx } = makeMatCtx(`
t = elementof(reals)
M = logweighted((q, p) -> logdensityof(Normal(0, 1), q + p), Normal(0, 1), t)
`, { sampleCount: 4 });
  const t = Float64Array.from([-0.5, 0, 0.5, 2]);
  const score = density.logDensityN(orchestrator.expandMeasure('M', ctx), 2, { t }, t.length, {
    resolveMeasureRef: (name: string) => orchestrator.expandMeasure(name, ctx),
  });
  assert.equal(score.length, t.length);
  for (let i = 0; i < t.length; i++) {
    const expected = -Math.log(2 * Math.PI) - 2 - 0.5 * (2 + t[i]) ** 2;
    assert.ok(Math.abs(score[i] - expected) < 1e-12, `${score[i]} != ${expected}`);
  }
});

test('an inline weight binds inputs hidden in a reified measure expression', async () => {
  const { ctx } = makeMatCtx(`
p ~ Uniform(interval(0, 1))
row(value, p) = logdensityof(weighted(p, Dirac(0)), value)
l = row.([0, 0], p)
f = functionof(l, p = p)
M = logweighted(q -> sum(f(p = q)), Uniform(interval(0, 1)))
a = logdensityof(M, 0.3)
b = logdensityof(M, 0.7)
`, { sampleCount: 1 });
  for (const [name, point] of [['a', 0.3], ['b', 0.7]] as const) {
    const score = (await ctx.getMeasure(name)).samples[0];
    assert.ok(Math.abs(score - 2 * Math.log(point)) < 1e-12, `${score} != 2 log(${point})`);
  }
});

test('an inline weight binds derived reification inputs at the scored point', async () => {
  const { ctx } = makeMatCtx(`
a ~ Normal(0, 1)
d = 2 * a
f = functionof(d, a = a)
M = logweighted(p -> f(a = p), Normal(0, 1))
score = logdensityof(M, 2)
`, { sampleCount: 1 });
  const score = (await ctx.getMeasure('score')).samples[0];
  const expected = -0.5 * Math.log(2 * Math.PI) - 2 + 4;
  assert.ok(Math.abs(score - expected) < 1e-12, `${score} != ${expected}`);
});

test('a unary log weight receives the whole record variate', async () => {
  const { ctx } = makeMatCtx(`
M = logweighted(p -> p.a, joint(a = Normal(0, 1)))
score = logdensityof(M, record(a = 2))
`, { sampleCount: 1 });
  const score = (await ctx.getMeasure('score')).samples[0];
  const expected = -0.5 * Math.log(2 * Math.PI) - 2 + 2;
  assert.ok(Math.abs(score - expected) < 1e-12, `${score} != ${expected}`);
});

test('a Normal density broadcast weights ordered Lebesgue at the scored vector', async () => {
  const { ctx } = makeMatCtx(`
M = logweighted(fn(sum(logdensityof.(Normal(0, 5), _))), Lebesgue(ordered(8)))
score = logdensityof(M, [-4, -3, -2, -1, 0, 1, 2, 3])
`, { sampleCount: 4 });
  const score = (await ctx.getMeasure('score')).samples[0];
  const expected = -8 * Math.log(5 * Math.sqrt(2 * Math.PI)) - 44 / 50;
  assert.ok(Math.abs(score - expected) < 1e-12, `${score} != ${expected}`);
});

test('a held Normal in a zero-sum weight resolves the supplied scale', async () => {
  const { ctx } = makeMatCtx(`
s = elementof(posreals)
N = Normal(0, s)
M = logweighted((x, p) -> sum(logdensityof.(p, x)), Lebesgue(zerosum(3)), N)
score = logdensityof(M, [-1, 0, 1])
f = functionof(score, scale = s)
a = f(2)
b = f(3)
`, { sampleCount: 4 });
  const a = (await ctx.getMeasure('a')).samples[0];
  const b = (await ctx.getMeasure('b')).samples[0];
  const expected = (s: number) => -3 * Math.log(s * Math.sqrt(2 * Math.PI)) - 1 / s ** 2;
  assert.ok(Math.abs(a - expected(2)) < 1e-12, `${a} != ${expected(2)}`);
  assert.ok(Math.abs(b - expected(3)) < 1e-12, `${b} != ${expected(3)}`);
});

test('a density weight holds its named measure even when it is also the base', async () => {
  const { ctx } = makeMatCtx(`
B = Normal(0.0, 1.0)
w(x) = densityof(B, x)
M = weighted(w, B)
z = totalmass(M)
p = densityof(normalize(M), 0.5)`, { sampleCount: 8 });
  // φ² integrates to 1/(2√π), leaving a Normal with variance 1/2.
  assert.ok(Math.abs((await ctx.getMeasure('z')).samples[0] - 1 / (2 * Math.sqrt(Math.PI))) < 1e-14);
  assert.ok(Math.abs((await ctx.getMeasure('p')).samples[0] - Math.exp(-0.25) / Math.sqrt(Math.PI)) < 1e-14);
  const m = await ctx.getMeasure('M');
  m.samples.forEach((x: number, i: number) => {
    const expected = -Math.log(8) - Math.log(2 * Math.PI) / 2 - x*x / 2;
    assert.ok(Math.abs(m.logWeights[i] - expected) < 1e-14);
  });
});

test('a density callback integrates hidden draws after kernel substitution', async () => {
  const { ctx } = makeMatCtx(`
m ~ Normal(0.0, 1.0)
x ~ Normal(m, 1.0)
B = lawof(x)
w(t) = densityof(B, t)
M = weighted(w, Normal(0.0, 1.0))
K = functionof(M, m = m)
z = totalmass(M)
p = densityof(K(1.0), 0.5)`, { sampleCount: 2 });
  // B has variance 2. At the kernel boundary its mean is 1 and variance 1.
  assert.ok(Math.abs((await ctx.getMeasure('z')).samples[0] - 1 / Math.sqrt(6 * Math.PI)) < 1e-14);
  assert.ok(Math.abs((await ctx.getMeasure('p')).samples[0] - Math.exp(-0.25) / (2 * Math.PI)) < 1e-14);
});

for (const log of ['', 'log']) {
  test(`${log}densityof weights resolve narrow densities and support cuts`, async () => {
    const { ctx } = makeMatCtx(`
A = ${log}weighted(fn(${log}densityof(Normal(0.7, 1e-7), _)), Normal(0.0, 1.0))
B = ${log}weighted(fn(${log}densityof(Uniform(interval(0.21, 0.21001)), _)), Uniform(unitinterval))
z = totalmass(A)
p = densityof(normalize(A), 0.7)
q = totalmass(B)`, { sampleCount: 2 });
    const variance = 1 + 1e-14;
    const z = Math.exp(-(0.7**2) / (2 * variance)) / Math.sqrt(2 * Math.PI * variance);
    const p = Math.exp(-0.245) / (2 * Math.PI * 1e-7 * z);
    assert.ok(Math.abs((await ctx.getMeasure('z')).samples[0] - z) < 1e-14);
    assert.ok(Math.abs((await ctx.getMeasure('p')).samples[0] / p - 1) < 1e-14);
    assert.ok(Math.abs((await ctx.getMeasure('q')).samples[0] - 1) < 1e-14);
  });
}

test('a density weight keeps a stochastic kernel input live', async () => {
  const { ctx } = makeMatCtx(`
m ~ Normal(0.0, 1.0)
x ~ Normal(m, 1.0)
v ~ Normal(0.0, 1.0)
B = lawof(x)
w(t) = densityof(B, t)
M = weighted(w, Normal(0.0, 1.0))
K = functionof(M, m = m)
a ~ normalize(K(v))
s = densityof(lawof(record(v = v, a = a)), record(v = 1.5, a = 0.5))`, { sampleCount: 2 });
  // Given v, a has mean v/2 and variance 1/2. If the moving normalizer
  // is unavailable, refuse instead of scoring with the marginal of x.
  try {
    const score = (await ctx.getMeasure('s')).samples[0];
    const expected = Math.exp(-(1.5 ** 2) / 2 - 0.25 ** 2) / (Math.SQRT2 * Math.PI);
    assert.ok(Math.abs(score - expected) < 1e-14);
  } catch (e) {
    if (!require('../limitations.ts').isEngineLimitation(e)) throw e;
  }
});

test('a density weight can move its location with the variate', async () => {
  for (const [log, scale, slope] of [['', 1, 1], ['log', 0.0001, 1], ['', 0.001, -2]] as const) {
    const { ctx } = makeMatCtx(`
M = ${log}weighted(x -> ${log}densityof(Normal(${slope}.0*x, ${scale}), 0.7), Normal(0.0, 1.0))
z = totalmass(M)`, { sampleCount: 2 });
    // The observation is slope*X + E for independent centered Normals.
    const variance = slope ** 2 + scale ** 2;
    const expected = Math.exp(-0.245 / variance) / Math.sqrt(2 * Math.PI * variance);
    assert.ok(Math.abs((await ctx.getMeasure('z')).samples[0] / expected - 1) < 1e-11);
  }
});

test('density weights retain each summand and the normalization of the whole sum', async () => {
  const { ctx } = makeMatCtx(`
P = normalize(superpose(weighted(2.0, Normal(0.0, 1.0)), Normal(2.0, 1.0)))
M = weighted(fn(densityof(P, _)), Normal(0.0, 1.0))
z = totalmass(M)
p = densityof(normalize(M), 0.0)`, { sampleCount: 2 });
  // Each overlap is the density at zero of the difference of two Normals.
  const mass = (2 + Math.exp(-1)) / (6 * Math.sqrt(Math.PI));
  const numerator = (2 + Math.exp(-2)) / (6 * Math.PI);
  assert.ok(Math.abs((await ctx.getMeasure('z')).samples[0] - mass) < 1e-12);
  assert.ok(Math.abs((await ctx.getMeasure('p')).samples[0] - numerator / mass) < 1e-12);
});
