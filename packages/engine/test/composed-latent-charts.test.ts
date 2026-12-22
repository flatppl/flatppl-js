'use strict';

const { test } = require('node:test');
const assert = require('node:assert/strict');
const { ctxFor } = require('./_ctx-factory.ts');
const { enumerateLatents } = require('../model-spec.ts');
const { buildModelViewFromCtx } = require('../model-view.ts');

function close(actual: number, expected: number) {
  assert.ok(Math.abs(actual - expected) <= 64 * Number.EPSILON * Math.abs(expected),
    `${actual} vs ${expected}`);
}

const a = 'Dirichlet([1.0,1.0,1.0])';
const b = 'Dirichlet([2.0,2.0,2.0])';
const c = 'Dirichlet([2.0,2.0])';
const mix = 'ksuperpose(Dirichlet, [0.5,0.5], [[1.0,1.0,1.0],[2.0,2.0,2.0]])';

// Centered stick breaks with odds 1 and 3 give (1/2, 3/8, 1/8).
// The coordinate Jacobian is the product of the simplex entries.
// A positive scalar also contributes its constrained value to the product.
const p = [1/2, 3/8, 1/8];
const pdf = 120 * p[0] * p[1] * p[2];
for (const [law, odds, point, density] of [
  [`normalize(superpose(${a}, ${b}))`, [2,3], p, (2 + pdf)/2],
  [`superpose(weighted(0.5, ${a}), weighted(0.5, ${b}))`, [2,3], p, (2 + pdf)/2],
  [mix, [2,3], p, (2 + pdf)/2],
  [`joint(${a}, ${b})`, [2,3,6,1/3], [...p, 3/4, 1/16, 3/16], 2 * 120 * 3/4 * 1/16 * 3/16],
  [`joint(${a}, ${c})`, [2,3,1/3], [...p, 1/4, 3/4], 2 * 6 * 1/4 * 3/4],
  [`joint(${mix}, ${c})`, [2,3,1/3], [...p, 1/4, 3/4], (2 + pdf)/2 * 6 * 1/4 * 3/4],
  [`joint(${a}, Exponential.([1.0,2.0]))`, [2,3,2,4], [...p, 2, 4], 4 * Math.exp(-10)],
] as const) {
  test(`simplex coordinates and volume for ${law}`, async () => {
    const { ctx } = ctxFor(`
x ~ ${law}
y ~ Normal(x[1], 1.0)
P = lawof((x = x))
L = likelihoodof(kernelof(y, x = x), 0.0)
posterior = bayesupdate(L, P)`, 16);
    const d = ctx.derivations.posterior;
    const [latent] = enumerateLatents(d, ctx);
    assert.deepEqual(latent.shape.dims, [point.length]);
    assert.equal(latent.support.kind, point.length === 3 ? 'simplex' : 'product');
    const mv = await buildModelViewFromCtx(ctx, d);
    assert.equal(mv.dim, odds.length);
    assert.deepEqual(mv.names, point.map((_, i) => `x[${i}]`));
    const u = Float64Array.from(odds, Math.log);
    const flat = mv.constrainAll(u);
    point.forEach((v, i) => close(flat[`x[${i}]`], v));
    const theta = { x: Float64Array.from(point) };
    mv.unconstrainAll(theta).forEach((v: number, i: number) => close(v, u[i]));
    const score = Math.log(density) - 0.5 * (Math.log(2 * Math.PI) + p[0] ** 2);
    const volume = Math.log(Array.from(point).reduce<number>((v, x) => v * x, 1));
    close(mv.logPosteriorConstrained(theta), score);
    close(mv.logPosterior(u), score + volume);
    const zero = new Float64Array(mv.dim);
    const batch = mv.logPosteriorBatch([zero, u]);
    assert.ok(Number.isFinite(mv.logPosterior(zero)));
    close(batch[0], mv.logPosterior(zero));
    close(batch[1], score + volume);
  });
}

for (const law of [
  'Exponential.([1.0, 2.0])', 'Exponential.(v)', 'broadcast(Exponential, v)',
  'broadcast(Exponential, rate = v)', 'broadcast(r -> Exponential(r), v)',
  'broadcast(fn(Exponential(_)), v)', 'Alias.(v)', 'K.(v)',
  'broadcasted(Exponential)(v)', 'broadcasted(r -> Exponential(r))(v)', 'B(v)',
  'Gamma.(v, rate = 2.0)',
]) {
  test(`positive scale coordinates for ${law}`, async () => {
    const { ctx } = ctxFor(`
v = [1.0, 2.0]
Alias = Exponential
K(r) = Exponential(r)
B = broadcasted(Exponential)
s ~ ${law}
y ~ Normal.(0.0, s)
prior = lawof((s = s))
L = likelihoodof(kernelof((y = y), s = s), (y = [0.1, -0.5]))
posterior = bayesupdate(L, prior)`, 16);
    const d = ctx.derivations.posterior;
    const [latent] = enumerateLatents(d, ctx);
    assert.equal(latent.support.kind, 'positive');
    assert.equal(latent.shape.kind, 'vector');
    assert.deepEqual(latent.shape.dims, [2]);
    const mv = await buildModelViewFromCtx(ctx, d);
    assert.equal(mv.dim, 2);
    for (const [s, t] of [[1, 1], [2, 4]]) {
      const u = Float64Array.of(Math.log(s), Math.log(t));
      assert.deepEqual(mv.constrainAll(u), { 's[0]': s, 's[1]': t });
      const prior = law.startsWith('Gamma')
        ? Math.log(8 * t) - 2 * (s + t) : Math.log(2) - s - 2 * t;
      // The exponential chart cancels both Normal scale terms.
      close(mv.logPosterior(u), prior - Math.log(2 * Math.PI)
        - 0.5 * ((0.1 / s) ** 2 + (0.5 / t) ** 2));
    }
  });
}

for (const [law, index, shape, prior] of [
  ['Exponential.(2.0)', '', [], Math.log(2) - 2],
  ['Exponential.([2.0])', '[1]', [1], Math.log(2) - 2],
  ['iid(Exponential.([1.0,2.0]), 3)', '[1][1]', [3,2], 3 * (Math.log(2) - 3)],
  ['Exponential.(m)', '[1,1]', [2,2], Math.log(4) - 6],
  ['broadcast(Exponential, m)', '[1,1]', [2,2], Math.log(4) - 6],
  ['broadcast(r -> Exponential(r), m)', '[1,1]', [2,2], Math.log(4) - 6],
] as const) {
  test(`broadcast axes for ${law}`, async () => {
    const { ctx } = ctxFor(`
m = rowstack([[1.0,2.0],[1.0,2.0]])
x ~ ${law}
y ~ Normal(x${index}, 1.0)
P = lawof((x = x))
L = likelihoodof(kernelof(y, x = x), 0.0)
posterior = bayesupdate(L, P)`, 16);
    const d = ctx.derivations.posterior;
    const [latent] = enumerateLatents(d, ctx);
    assert.equal(latent.support.kind, 'positive');
    assert.deepEqual(latent.shape.atomShape ?? latent.shape.dims ?? [], shape);
    const mv = await buildModelViewFromCtx(ctx, d);
    assert.equal(mv.latentShapes[0].kind, shape.length ? 'vector' : 'scalar');
    assert.equal(mv.dim, Array.from(shape).reduce<number>((n, k) => n * k, 1));
    const u = new Float64Array(mv.dim);
    assert.deepEqual(Object.values(mv.constrainAll(u)), Array(mv.dim).fill(1));
    close(mv.logPosterior(u), prior - 0.5 * (Math.log(2 * Math.PI) + 1));
  });
}

function vectorPrior(law: string) {
  const { ctx, proc } = ctxFor(`
A = MvNormal([0.0,0.0], eye(2))
x ~ ${law}
y ~ Normal(x[1], 1.0)
P = lawof((x = x))
L = likelihoodof(kernelof(y, x = x), 0.3)
posterior = bayesupdate(L, P)`, 16);
  assert.deepEqual(proc.diagnostics, []);
  return ctx;
}

const pair = 'iid(Normal(0.0,1.0),2)';
const single = 'iid(Normal(0.0,1.0),1)';
const logNormal = (x: number) => -(Math.log(2 * Math.PI) + x * x) / 2;

// The prior is a product of standard normals except for the first two
// entries, which may instead have a common location and scale or a box law.
for (const [law, width, shift, scale] of [
  ['joint(A)', 2, 0, 1],
  ['joint(A, A)', 4, 0, 1],
  ['joint(A, MvNormal([0.0,0.0,0.0], eye(3)))', 5, 0, 1],
  [`joint(${pair}, A)`, 4, 0, 1],
  [`joint(joint(MvNormal([0.0,0.0], eye(2)), ${single}), ${single})`, 4, 0, 1],
  [`joint(normalize(superpose(A, A)), ${pair})`, 4, 0, 1],
  [`joint(pushfwd(fn(2.0 .* _), ${pair}), ${pair})`, 4, 0, 2],
  [`joint(locscale(${pair}, [1.0,1.0], 2.0), ${pair})`, 4, 1, 2],
  [`joint(Uniform(cartpow(unitinterval, 2)), ${pair})`, 4, 0, null],
] as const) {
  test(`positional joint keeps vector width for ${law}`, async () => {
    const ctx = vectorPrior(law);
    const d = ctx.derivations.posterior;
    assert.deepEqual(enumerateLatents(d, ctx)[0].shape.dims, [width]);
    const mv = await buildModelViewFromCtx(ctx, d);
    assert.equal(mv.dim, width);
    const points = [new Float64Array(width), Float64Array.from([0.25, 0.5, -1, 2, 1].slice(0, width))];
    const batch = mv.logPosteriorBatch(points);
    points.forEach((x, i) => {
      const expected = x.reduce((sum, v, j) => sum + (j >= 2 ? logNormal(v)
        : scale == null ? 0 : logNormal((v - shift) / scale) - Math.log(scale)), logNormal(0.3 - x[0]));
      close(mv.logPosteriorConstrained({ x }), expected);
      close(mv.logPosterior(x), expected);
      close(batch[i], expected);
    });
  });
}

test('a Gaussian vector before a simplex keeps its two scalar coordinates', async () => {
  const ctx = vectorPrior('joint(A, Dirichlet([1.0,1.0]))');
  const mv = await buildModelViewFromCtx(ctx, ctx.derivations.posterior);
  assert.equal(mv.dim, 3);
  const u = Float64Array.of(1, -2, Math.log(3));
  const flat = mv.constrainAll(u);
  [1, -2, 0.75, 0.25].forEach((v, i) => close(flat[`x[${i}]`], v));
  close(mv.logPosterior(u), logNormal(1) + logNormal(-2) + logNormal(0.3 - 1) + Math.log(3/16));
});

test('Uniform and Dirichlet on the same simplex share intrinsic coordinates', async () => {
  const uniform = 'Uniform(stdsimplex(3))';
  const ctx = vectorPrior(uniform);
  const mv = await buildModelViewFromCtx(ctx, ctx.derivations.posterior);
  assert.equal(mv.dim, 2);
  close(mv.logPosterior(Float64Array.of(Math.log(2), Math.log(3))),
    Math.log(2 * p[0] * p[1] * p[2]) + logNormal(0.3 - p[0]));
  const mixture = vectorPrior(`normalize(superpose(${uniform}, ${b}))`);
  assert.deepEqual(enumerateLatents(mixture.derivations.posterior, mixture)[0].support,
    { kind: 'simplex', n: 3 });
});

for (const law of [
  `superpose(weighted(0.5, ${b}), weighted(0.5, Dirac([0.2,0.3,0.5])))`,
  `normalize(superpose(joint(${c}, ${single}), joint(${single}, ${c})))`,
]) {
  test(`continuous sampling refuses incompatible charts for ${law}`, async () => {
    const ctx = vectorPrior(law);
    await assert.rejects(buildModelViewFromCtx(ctx, ctx.derivations.posterior), /incompatible coordinate charts/);
  });
}
