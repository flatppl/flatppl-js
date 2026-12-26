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

const spike = 'Dirac([2.0,2.0])';
for (const law of [
  `superpose(weighted(0.5, ${b}), weighted(0.5, Dirac([0.2,0.3,0.5])))`,
  `normalize(superpose(joint(${c}, ${single}), joint(${single}, ${c})))`,
  `superpose(weighted(0.5, A), weighted(0.5, ${spike}))`,
  `normalize(superpose(${pair}, ${spike}))`,
  `joint(A, normalize(superpose(iid(Exponential(1.0),2), ${spike})))`,
  'iid(normalize(superpose(Normal(0.0,1.0), Dirac(2.0))), 2)',
]) {
  test(`continuous sampling refuses incompatible charts for ${law}`, async () => {
    const ctx = vectorPrior(law);
    await assert.rejects(buildModelViewFromCtx(ctx, ctx.derivations.posterior), /incompatible coordinate charts/);
  });
}

function scalarPrior(draw: string, count = 32) {
  const { ctx, proc } = ctxFor(`
${draw}
y ~ Normal(w, 1.0)
P = lawof(record(w = w))
L = likelihoodof(kernelof(y, w = w), 2.0)
posterior = bayesupdate(L, P)`, count);
  assert.deepEqual(proc.diagnostics, []);
  return ctx;
}

test('a point mixed with a Normal requires a sampler that visits the point', async () => {
  const draw = 'w ~ normalize(superpose(Normal(0.0,1.0), Dirac(2.0)))';
  for (const backend of ['mh', 'emcee']) {
    const ctx = scalarPrior(draw);
    ctx.inferenceOpts = { backend };
    await assert.rejects(ctx.getMeasure('posterior'), /incompatible coordinate charts/);
  }
  const ctx = scalarPrior(draw, 8192);
  ctx.inferenceOpts = { backend: 'is' };
  const { fields, logWeights } = await ctx.getMeasure('posterior');
  let mass = 0, total = 0;
  for (const [i, x] of fields.w.samples.entries()) {
    const weight = Math.exp(logWeights[i]);
    total += weight;
    if (x === 2) mass += weight;
  }
  // The predictive densities at 2 are N(2,1) and N(0,2), in variance notation.
  assert.ok(Math.abs(mass / total - 1 / (1 + Math.exp(-1) / Math.SQRT2)) < 0.03);
});

test('a selector keeps only the active branch of a fixed choice', async () => {
  const prior = (condition: boolean) => scalarPrior(`
M = normalize(superpose(Normal(0.0,1.0), Dirac(2.0)))
w ~ ifelse(${condition}, M, Normal(0.0,1.0))`);
  const mixed = prior(true);
  await assert.rejects(buildModelViewFromCtx(mixed, mixed.derivations.posterior), /incompatible coordinate charts/);
  const normal = prior(false);
  const mv = await buildModelViewFromCtx(normal, normal.derivations.posterior);
  close(mv.logPosterior(Float64Array.of(1)), 2 * logNormal(1));
});

test('a zero-weight point leaves the continuous chart unchanged', async () => {
  for (const point of ['weighted(0.5, weighted(0.0, Dirac(2.0)))', 'logweighted(-inf, Dirac(2.0))']) {
    const ctx = scalarPrior(`w ~ normalize(superpose(Normal(0.0,1.0), ${point}))`);
    const mv = await buildModelViewFromCtx(ctx, ctx.derivations.posterior);
    close(mv.logPosterior(Float64Array.of(1)), 2 * logNormal(1));
  }
});

test('truncation removes a point only when it lies outside the retained set', async () => {
  const prior = (law: string) => scalarPrior(`w ~ normalize(truncate(${law}, interval(0.0,1.0)))`, 256);
  const outside = prior('superpose(Normal(0.0,1.0), Dirac(2.0))');
  const mv = await buildModelViewFromCtx(outside, outside.derivations.posterior);
  assert.ok(Number.isFinite(mv.logPosterior(Float64Array.of(0))));
  for (const law of [
    'superpose(Normal(0.0,1.0), Dirac(1.0))',
    'pushfwd(fn(-_), superpose(Normal(0.0,1.0), Dirac(-0.5)))',
  ]) {
    const ctx = prior(law);
    await assert.rejects(buildModelViewFromCtx(ctx, ctx.derivations.posterior), /incompatible coordinate charts/);
  }
});

test('a hidden Bernoulli contributes both states without a continuous coordinate', async () => {
  const ctx = scalarPrior(`
m ~ Bernoulli(0.3)
z ~ Normal(3.0*m, exp(m))
w ~ lawof(z)`);
  const mv = await buildModelViewFromCtx(ctx, ctx.derivations.posterior);
  assert.equal(mv.dim, 1);
  for (const w of [-1, 0, 1.5, 3]) {
    const prior = 0.7*Math.exp(logNormal(w)) + 0.3*Math.exp(logNormal((w-3)/Math.E) - 1);
    close(mv.logPosterior(Float64Array.of(w)), Math.log(prior) + logNormal(2-w));
  }
});

test('nested fresh draws include each private parent in the joint posterior', async () => {
  for (const named of [false, true]) {
    const ctx = scalarPrior(`
m ~ Normal(0.0,1.0)
z ~ Normal(0.0,exp(m))
${named ? 'A = lawof(z)\nx ~ A' : 'x ~ lawof(z)'}
u ~ Normal(0.0,exp(x))
${named ? 'B = lawof(u)\nw ~ B' : 'w ~ lawof(u)'}`);
    const mv = await buildModelViewFromCtx(ctx, ctx.derivations.posterior);
    assert.equal(mv.dim, 3);
    const points = [Float64Array.of(0.5, -1, 0.25), Float64Array.of(-1, 0.5, 2)];
    const batch = mv.logPosteriorBatch(points);
    points.forEach((point, i) => {
      const [m, x, w] = point;
      const expected = logNormal(m) + logNormal(x / Math.exp(m)) - m
        + logNormal(w / Math.exp(x)) - x + logNormal(2 - w);
      close(mv.logPosterior(point), expected);
      close(batch[i], expected);
    });
  }
});

test('two nested law copies cannot share a hidden coordinate', async () => {
  const ctx = scalarPrior(`
m ~ Normal(0.0,1.0)
z ~ Normal(0.0,exp(m))
x ~ lawof(z)
u ~ Normal(0.0,exp(x))
a ~ lawof(u)
b ~ lawof(u)
w ~ Normal(a+b,1.0)`);
  await assert.rejects(buildModelViewFromCtx(ctx, ctx.derivations.posterior), /independent hidden draws/);
});

test('a finite mixture marginal needs only its continuous coordinate', async () => {
  const ctx = scalarPrior(`
m ~ Bernoulli(0.3)
z ~ Normal(3.0*m, 1.0)
w ~ lawof(z)`);
  const mv = await buildModelViewFromCtx(ctx, ctx.derivations.posterior);
  assert.deepEqual(mv.names, ['w']);
  const points = [0, 1, 3].map(x => Float64Array.of(x));
  const batch = mv.logPosteriorBatch(points);
  points.forEach(([x], i) => {
    const expected = Math.log(0.7 * Math.exp(logNormal(x)) + 0.3 * Math.exp(logNormal(x - 3))) + logNormal(2 - x);
    close(mv.logPosterior(points[i]), expected);
    close(batch[i], expected);
  });
});

test('a nonlinear fresh law has a private parent independent of a sibling', async () => {
  const { ctx } = ctxFor(`
m ~ Normal(0.0,1.0)
z ~ Normal(0.0,exp(0.5*m))
x ~ lawof(z)
q ~ Normal(m,1.0)
y ~ Normal(q+x,1.0)
P = lawof(record(q=q,x=x))
L = likelihoodof(kernelof(y,q=q,x=x),2.0)
posterior = bayesupdate(L,P)`, 32);
  const mv = await buildModelViewFromCtx(ctx, ctx.derivations.posterior);
  assert.equal(mv.dim, 4);
  const [m, q, h, x] = [1, 0.5, -1, 2];
  close(mv.logPosterior(Float64Array.of(m, q, h, x)),
    logNormal(m) + logNormal(q-m) + logNormal(h) + logNormal(x / Math.exp(h/2)) - h/2 + logNormal(2-q-x));
});

test('a joint of two reified vectors has only its own coordinates', async () => {
  const { ctx } = ctxFor(`
q ~ MvNormal([0.0,0.0], eye(2))
r ~ Dirichlet([1.0,1.0,1.0])
x ~ joint(lawof(q), lawof(r))
y ~ Normal(x[1],1.0)
P = lawof(record(x=x))
L = likelihoodof(kernelof(y,x=x),2.0)
posterior = bayesupdate(L,P)`, 32);
  const mv = await buildModelViewFromCtx(ctx, ctx.derivations.posterior);
  assert.equal(mv.dim, 4);
  close(mv.logPosterior(Float64Array.of(1, -2, 0, 0)),
    logNormal(1) + logNormal(-2) + Math.log(2/27) + logNormal(1));
});

test('kernel application keeps the caller and drops the original draws', async () => {
  const { ctx } = ctxFor(`
m ~ Normal(0.0,1.0)
z ~ Normal(m,1.0)
K = kernelof(z,m=m)
v ~ Normal(0.0,1.0)
w ~ K(v)
y ~ Normal(v+w,1.0)
P = lawof(record(v=v,w=w))
L = likelihoodof(kernelof(y,v=v,w=w),2.0)
posterior = bayesupdate(L,P)`, 32);
  const mv = await buildModelViewFromCtx(ctx, ctx.derivations.posterior);
  assert.deepEqual(mv.names, ['v', 'w']);
  close(mv.logPosterior(Float64Array.of(1, 0.5)), logNormal(1) + logNormal(-0.5) + logNormal(0.5));
});

for (const [output, first, coordinates] of [
  ['[z,z2]', 'w[1]', ['w[0]', 'w[1]']],
  ['record(p=z,q=z2)', 'w.p', ['w.p', 'w.q']],
] as const) {
  test(`the joint posterior scores ${output} conditionally on the kernel argument`, async () => {
    for (const hidden of [false, true]) {
      const { ctx, proc } = ctxFor(`
m ~ Normal(0.0,1.0)
${hidden ? 'h ~ Normal(0.0,1.0)' : 'h = 0.0'}
z ~ Normal(m+h,1.0)
z2 ~ Normal(2.0*m+h,1.0)
K = kernelof(${output}, m=m)
v ~ Normal(0.0,1.0)
w ~ K(v)
y ~ Normal(${first},1.0)
P = lawof(record(v=v,w=w))
L = likelihoodof(kernelof(y,v=v,w=w),2.0)
posterior = bayesupdate(L,P)`, 64);
      assert.deepEqual(proc.diagnostics, []);
      const mv = await buildModelViewFromCtx(ctx, ctx.derivations.posterior);
      assert.equal(mv.dim, hidden ? 4 : 3);
      assert.equal(mv.names[0], 'v');
      assert.deepEqual(mv.names.slice(-2), coordinates);
      const points = [new Float64Array(mv.dim), Float64Array.from(hidden ? [1,-1,0.5,0.25] : [1,0.5,0.25])];
      const batch = mv.logPosteriorBatch(points);
      points.forEach((point, i) => {
        const v = point[0], h = hidden ? point[1] : 0;
        const [p, q] = point.slice(-2);
        const score = logNormal(v) + (hidden ? logNormal(h) : 0)
          + logNormal(p-v-h) + logNormal(q-2*v-h) + logNormal(2-p);
        close(mv.logPosterior(point), score);
        close(batch[i], score);
      });
    }
  });
}

test('samplers restore the record with its vector field after moving each coordinate', async () => {
  const { ctx } = ctxFor(`
m ~ Normal(0.0,1.0)
a ~ Normal(m,1.0)
b ~ iid(Normal(2.0*m,1.0),2)
K = kernelof(record(a=a,b=b),m=m)
v ~ Normal(0.0,1.0)
w ~ K(v)
y ~ Normal(w.a,1.0)
P = lawof(record(w=w))
L = likelihoodof(kernelof(y,w=w),2.0)
posterior = bayesupdate(L,P)`, 32);
  const mv = await buildModelViewFromCtx(ctx, ctx.derivations.posterior);
  assert.deepEqual(mv.names, ['v', 'w.a', 'w.b[0]', 'w.b[1]']);
  const point = { v: 1, w: { a: 2, b: Float64Array.of(3, -1) } };
  assert.deepEqual(mv.unconstrainAll(point), Float64Array.of(1, 2, 3, -1));
  close(mv.logPosteriorConstrained(point), 3 * logNormal(1) + logNormal(-3) + logNormal(0));
  ctx.inferenceOpts = { backend: 'mh', warmup: 32, draws: 32 };
  const { fields } = await ctx.getMeasure('posterior');
  assert.deepEqual(Object.keys(fields), ['w']);
  assert.equal(fields.w.fields.a.samples.length, 32);
  assert.deepEqual(fields.w.fields.b.value.shape, [32, 2]);
  assert.ok(fields.w.fields.b.samples.every(Number.isFinite));
});
