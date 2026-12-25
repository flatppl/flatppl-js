'use strict';

const { test } = require('node:test');
const assert = require('node:assert/strict');
const { ctxFor } = require('./_ctx-factory.ts');
const { buildLogPi } = require('../mcmc-density.ts');
const { collectLatents, enumerateLatents } = require('../model-spec.ts');

test('long named and inline law chains keep the independent marginal', async () => {
  for (const named of [false, true]) {
    const steps = ['m ~ Normal(0.0,1.0)', 'x0 ~ Normal(m,1.0)'];
    for (let i = 1; i <= 1000; i++) {
      const law = `lawof(x${i - 1})`;
      if (named) steps.push(`M${i} = ${law}`);
      steps.push(`x${i} ~ ${named ? 'M' + i : law}`);
    }
    steps.push('s = logdensityof(lawof((m=m,x=x1000)), (m=1.0,x=0.0))');
    const { ctx } = ctxFor(steps.join('\n'), 2);
    check((await ctx.getMeasure('s')).samples[0], -Math.log(2 * Math.PI) - (1 + Math.log(2)) / 2);
  }
});

test('a chain of kernels retains the same conditional law at every level', async () => {
  const steps = ['m ~ Normal(0.0,1.0)', 'x0 ~ Normal(m,1.0)'];
  for (let i = 1; i <= 28; i++) {
    steps.push(`K${i} = kernelof(x${i-1}, m = m)`, `x${i} ~ K${i}(m)`);
  }
  steps.push('s = logdensityof(lawof(record(x = x28)), record(x = 1.0))');
  const { ctx } = ctxFor(steps.join('\n'), 2);
  check((await ctx.getMeasure('s')).samples[0], -0.5 * Math.log(4 * Math.PI) - 0.25);
});

const model = `
m ~ Normal(0.0, 1.0)
z ~ Normal(m, 1.0)
x ~ lawof(z)
P = lawof((m = m, x = x))
y ~ Normal(x, 1.0)
L = likelihoodof(kernelof(y, m = m, x = x), 2.0)
posterior = bayesupdate(L, P)
lp = logdensityof(P, (m = 1.0, x = 0.0))
post = logdensityof(posterior, (m = 1.0, x = 0.0))
`;

function check(actual: number, expected: number) {
  assert.ok(Math.abs(actual - expected) <= 8 * Number.EPSILON * Math.abs(expected),
    `${actual} vs ${expected}`);
}

for (const [label, source] of [
  ['fresh draw', model],
  ['law alias', model.replace('x ~ lawof(z)', 'M = lawof(z)\nA = M\nx ~ A')],
  ['reified draw', model.replace('x ~ lawof(z)', 'M = lawof(z)\nB = lawof(draw(M))\nx ~ B')],
  ['product', model.replace('lawof((m = m, x = x))', 'joint(m = lawof(m), x = lawof(z))')],
  ['dependent draw', model.replace('x ~ lawof(z)', 'x ~ Normal(m, 1.0)')],
]) {
  test(`${label}: record and posterior use the same law at each point`, async () => {
    const { ctx, proc } = ctxFor(source, 8);
    assert.deepEqual(proc.diagnostics, []);
    const d = ctx.derivations.posterior;
    assert.deepEqual(enumerateLatents(d, ctx).map((l: any) => l.name), ['m', 'x']);
    if (label !== 'product') {
      assert.deepEqual(collectLatents('P', ctx).map((l: any) => l.name), ['m', 'x']);
    }
    const scorer = await buildLogPi(ctx, d);
    const points = [{ m: 1, x: 0 }, { m: 0, x: 0 }, { m: -1, x: 2 }];
    const batch = scorer.priorLikBatch(points);
    for (const [i, point] of points.entries()) {
      // §04: the reified z sums two independent unit normals. In the
      // original hierarchy its conditional residual alone has unit variance.
      const { m, x } = point;
      const prior = -Math.log(2 * Math.PI) - m*m/2 - (label === 'dependent draw'
        ? (x-m)**2/2 : Math.LN2/2 + x*x/4);
      const like = -Math.log(2 * Math.PI)/2 - (2-x)**2/2;
      if (i === 0) {
        check((await ctx.getMeasure('lp')).samples[0], prior);
        check((await ctx.getMeasure('post')).samples[0], prior + like);
      }
      check(scorer.logPi(point), prior + like);
      check(batch.prior[i], prior);
      check(batch.lik[i], like);
    }
  });
}

test('reusing a law keeps the original hierarchy and two fresh draws independent', async () => {
  const { ctx, proc } = ctxFor(`
m ~ Normal(1.0, 2.0)
z ~ Normal(3.0*m, 4.0)
M = lawof(z)
x ~ M
w ~ M
P = lawof((w = w, m = m, x = x, z = z))
lp = logdensityof(P, (w = 3.0, m = 2.0, x = 5.0, z = 6.0))
`, 8);
  assert.deepEqual(proc.diagnostics, []);
  // Each marginal has variance 3²·2² + 4² = 52. z is at its conditional mean.
  check((await ctx.getMeasure('lp')).samples[0],
    -2 * Math.log(2 * Math.PI) - Math.log(2 * 4 * 52) - 1/8 - 2/52);
});

test('a nonlinear marginal cannot fall back to conditioning on a sibling', async () => {
  const { ctx, proc } = ctxFor(model.replace('Normal(m,', 'Normal(exp(m),'), 8);
  assert.deepEqual(proc.diagnostics, []);
  await assert.rejects(ctx.getMeasure('lp'), /not an affine function/);
  // The joint sampler can retain a private parent at 0 while m is 1.
  const view = await require('../model-view.ts').buildModelViewFromCtx(ctx, ctx.derivations.posterior);
  assert.equal(view.dim, 3);
  check(view.logPosterior(Float64Array.of(1, 0, 1)), -2 * Math.log(2 * Math.PI) - 1);
});

for (const [label, draw] of [
  ['inline', 'x ~ lawof(z)'],
  ['named', 'M = lawof(z)\nx ~ M'],
  ['alias', 'M = lawof(z)\nA = M\nx ~ A'],
]) {
  test(`${label} law sees the enclosing kernel input before marginalization`, async () => {
    const { ctx, proc } = ctxFor(`
m ~ Normal(0.0, 1.0)
z ~ Normal(m, 1.0)
${draw}
K = kernelof(x, t = m)
F = functionof(lawof(x), m = m)
a = logdensityof(K(1.0), 0.0)
b = logdensityof(F(1.0), 0.0)
q ~ K(5.0)
L = likelihoodof(kernelof(x, m), 2.0)
c = logdensityof(L, record(m = 1.0))
post = bayesupdate(L, lawof(record(m = m)))
d = logdensityof(post, record(m = 1.0))
y ~ Normal(x, 1.0)
e = logdensityof(likelihoodof(kernelof(y, m), 0.0), record(m = 1.0))
`, 8192);
    assert.deepEqual(proc.diagnostics, []);
    const score = async (name: string) => (await ctx.getMeasure(name)).samples[0];
    const conditional = -(Math.log(2 * Math.PI) + 1) / 2;
    for (const name of ['a', 'b', 'c']) check(await score(name), conditional);
    check(await score('d'), 2 * conditional);
    check(await score('e'), -Math.log(4 * Math.PI) / 2 - 1 / 4);
    const q = (await ctx.getMeasure('q')).samples;
    const mean = q.reduce((s: number, x: number) => s + x, 0) / q.length;
    const variance = q.reduce((s: number, x: number) => s + (x - mean) ** 2, 0) / (q.length - 1);
    assert.ok(Math.abs(mean - 5) < 6 / Math.sqrt(q.length));
    assert.ok(Math.abs(variance - 1) < 6 * Math.sqrt(2 / (q.length - 1)));
  });
}

test('product laws and nonlinear rates retain explicit kernel boundaries', async () => {
  const { ctx } = ctxFor(`
m ~ Normal(0.0, 1.0)
z ~ Normal(m, 1.0)
I = functionof(iid(lawof(z), 2), m = m)
J = functionof(joint(lawof(z), lawof(z)), m = m)
a = logdensityof(I(1.0), [0.0, 0.0])
b = logdensityof(J(1.0), [0.0, 0.0])
q ~ Exponential(exp(m))
x ~ lawof(q)
K = kernelof(x, m = m)
c = logdensityof(K(0.0), 1.0)
`, 4);
  for (const name of ['a', 'b']) check((await ctx.getMeasure(name)).samples[0], -Math.log(2 * Math.PI) - 1);
  check((await ctx.getMeasure('c')).samples[0], -1);
});

test('each inline reification adds a bounded number of bindings', async () => {
  for (const walk of [false, true]) {
    let source = 'm ~ Normal(0.0, 1.0)\nx0 ~ Normal(m, 1.0)\n';
    for (let i = 1; i <= 12; i++) {
      source += walk ? `a${i} ~ lawof(x${i-1})\nx${i} ~ Normal(a${i}, 1.0)\n`
        : `x${i} ~ lawof(x${i-1})\n`;
      if (i !== 6 && i !== 12) continue;
      const { ctx } = ctxFor(source + `
P = lawof(record(m = m, x = x${i}))
s = logdensityof(P, record(m = 1.0, x = 0.0))
`, 2);
      assert.ok(ctx.bindings.size <= 10 * (i + 1));
      const variance = walk ? i + 2 : 2;
      check((await ctx.getMeasure('s')).samples[0], -Math.log(2 * Math.PI) - (1 + Math.log(variance)) / 2);
    }
  }
});

test('a fresh nonlinear prior samples its own hidden parent with the correct joint density', async () => {
  const { buildModelViewFromCtx } = require('../model-view.ts');
  for (const draw of ['x ~ lawof(z)', 'M = lawof(z)\nx ~ M']) {
    const { ctx } = ctxFor(`
m ~ Normal(0.0, 1.0)
z ~ Normal(0.0, exp(m))
${draw}
y ~ Normal(x, 1.0)
P = lawof(record(x = x))
L = likelihoodof(kernelof(y, x = x), 2.0)
post = bayesupdate(L, P)
`, 32);
    const view = await buildModelViewFromCtx(ctx, ctx.derivations.post);
    assert.equal(view.dim, 2);
    assert.equal(view.names[1], 'x');
    for (const [h, x] of [[0, 1], [1, 0.5], [-1, 2]]) {
      const expected = -1.5 * Math.log(2 * Math.PI) - h - (h*h + (x / Math.exp(h))**2 + (2-x)**2) / 2;
      check(view.logPosterior(Float64Array.of(h, x)), expected);
    }
  }
});

test('the hidden parent of a nested law is independent of its exposed source', async () => {
  const { ctx } = ctxFor(`
m ~ Normal(0.0, 1.0)
z ~ Normal(m, 1.0)
x ~ lawof(z)
v ~ Normal(x, 1.0)
w ~ lawof(v)
P = lawof(record(m = m, x = x, w = w))
s = logdensityof(P, record(m = 1.0, x = 1.0, w = 1.0))
`, 2);
  // m, x and w are independent centered Normals with variances 1, 2 and 3.
  check((await ctx.getMeasure('s')).samples[0],
    -(3 * Math.log(2 * Math.PI) + Math.log(6) + 1 + 1/2 + 1/3) / 2);
});

for (const draw of ['', 'x = z', 'x ~ lawof(z)', 'M = lawof(z)\nx ~ M']) {
  const target = draw ? 'x' : 'z';
  for (const kernel of [`kernelof(${target}, m = m)`, `functionof(lawof(${target}), m = m)`]) {
    test(`${kernel} preserves live arguments through ${draw || 'the direct draw'}`, async () => {
      for (const [arg, slope, offset] of [['v', 1, 0], ['t', 2, 0], ['2.0*v + 1.0', 2, 1]] as const) {
        const { ctx, proc } = ctxFor(`
m ~ Normal(0.0, 1.0)
z ~ Normal(m, 1.0)
${draw}
K = ${kernel}
v ~ Normal(0.0, 1.0)
t = 2.0*v
w ~ K(${arg})
P = lawof(record(v = v, w = w))
s = logdensityof(P, record(v = 1.0, w = 0.0))
`, 4096);
        assert.deepEqual(proc.diagnostics, []);
        check((await ctx.getMeasure('s')).samples[0],
          -Math.log(2 * Math.PI) - (1 + (slope + offset) ** 2) / 2);
        // Only the residual should be independent of the caller's draw.
        const { v, w } = (await ctx.getMeasure('P')).fields;
        const cross = v.samples.reduce((sum: number, x: number, i: number) =>
          sum + x * (w.samples[i] - slope * x - offset), 0) / v.samples.length;
        assert.ok(Math.abs(cross) < 6 / Math.sqrt(v.samples.length));
      }
    });
  }
}

test('a kernel keeps its argument shared and integrates its other parent independently', async () => {
  const { ctx } = ctxFor(`
m ~ Normal(0.0, 1.0)
h ~ Normal(0.0, 1.0)
z ~ Normal(m+h, 1.0)
x ~ lawof(z)
K = kernelof(x, m = m)
v ~ Normal(0.0, 1.0)
w ~ K(v)
r ~ lawof(w)
P = lawof(record(v = v, w = w))
Q = lawof(record(v = v, w = r))
s = logdensityof(P, record(v = 1.0, w = 0.0))
t = logdensityof(Q, record(v = 1.0, w = 0.0))
`, 4096);
  // w | v has mean v and variance two. Reifying w absorbs v as well.
  check((await ctx.getMeasure('s')).samples[0], -Math.log(2 * Math.PI) - Math.LN2 / 2 - 3/4);
  check((await ctx.getMeasure('t')).samples[0], -Math.log(2 * Math.PI) - Math.log(3) / 2 - 1/2);
  const { v, w } = (await ctx.getMeasure('P')).fields;
  const cross = v.samples.reduce((sum: number, x: number, i: number) =>
    sum + x * (w.samples[i] - x), 0) / v.samples.length;
  assert.ok(Math.abs(cross) < 6 * Math.sqrt(2 / v.samples.length));
});

for (const [measure, slope, offset, variance] of [
  ['pushfwd(fn(2.0*_ + 1.0), K(v))', 2, 1, 4],
  ['normalize(truncate(Q, interval(-50.0, inf)))', 1, 0, 1],
  ['normalize(superpose(Q, K(v)))', 1, 0, 1],
  ['lawof(draw(pushfwd(fn(2.0*_ + 1.0), Q)))', 0, 1, 8],
] as const) {
  test(`${measure} respects the scope of the kernel argument`, async () => {
    const { ctx, proc } = ctxFor(`
m ~ Normal(0.0, 1.0)
z ~ Normal(m, 1.0)
K = kernelof(z, m = m)
v ~ Normal(0.0, 1.0)
Q = K(v)
w ~ ${measure}
P = lawof(record(v = v, w = w))
s = logdensityof(P, record(v = 1.0, w = 0.5))
`, 4096);
    assert.deepEqual(proc.diagnostics, []);
    // K(v) has unit residual variance. Only the outer lawof integrates v,
    // doubling the affine variance. The far tail cut is negligible here.
    const residual = 0.5 - slope - offset;
    check((await ctx.getMeasure('s')).samples[0],
      -Math.log(2 * Math.PI) - (1 + Math.log(variance) + residual ** 2 / variance) / 2);
    const { v, w } = (await ctx.getMeasure('P')).fields;
    const cross = v.samples.reduce((sum: number, x: number, i: number) =>
      sum + x * (w.samples[i] - slope * x - offset), 0) / v.samples.length;
    assert.ok(Math.abs(cross) < 6 * Math.sqrt(variance / v.samples.length));
  });
}

for (const vector of [false, true]) {
  const output = vector ? '[z, z2]' : 'record(p = z, q = z2)';
  const point = vector ? '[0.5, 0.25]' : 'record(p = 0.5, q = 0.25)';
  test(`kernelof(${output}) shares its input across the output and the caller`, async () => {
    const { ctx, proc } = ctxFor(`
m ~ Normal(0.0, 1.0)
z ~ Normal(m, 1.0)
z2 ~ Normal(2.0*m, 1.0)
K = kernelof(${output}, m = m)
v ~ Normal(0.0, 1.0)
w ~ ${vector ? 'K(v)' : 'normalize(superpose(K(v), K(m = v)))'}
s = logdensityof(lawof(record(v = v, w = w)), record(v = 1.0, w = ${point}))
`, 4096);
    assert.deepEqual(proc.diagnostics, []);
    // The two residuals given v are independent standard Normals.
    check((await ctx.getMeasure('s')).samples[0],
      -(3 * Math.log(2 * Math.PI) + 1 + 0.5 ** 2 + 1.75 ** 2) / 2);
    const v = (await ctx.getMeasure('v')).samples;
    const w = await ctx.getMeasure('w');
    const [p, q] = vector ? w.elems : [w.fields.p, w.fields.q];
    for (const [slope, field] of [[1, p], [2, q]]) {
      const cross = v.reduce((sum: number, x: number, i: number) =>
        sum + x * (field.samples[i] - slope * x), 0) / v.length;
      assert.ok(Math.abs(cross) < 6 / Math.sqrt(v.length));
    }
  });
}

for (const source of ['x = z', 'x ~ lawof(z)', 'M = lawof(z)\nx ~ M']) {
  test(`reifying ${source} at z preserves a moving point mass`, async () => {
    const { ctx, proc } = ctxFor(`
m ~ Normal(0.0, 1.0)
z ~ Normal(m, 1.0)
${source}
K = kernelof(x, z = z)
v ~ Normal(0.0, 1.0)
w ~ K(v)
P = K(1.0)
u ~ P
a = logdensityof(P, 1.0)
b = logdensityof(K(1.0), 0.0)
c = logdensityof(K(v), 0.0)
marginal = logdensityof(lawof(w), 0.5)
`, 64);
    assert.deepEqual(proc.diagnostics, []);
    assert.deepEqual((await ctx.getMeasure('w')).samples, (await ctx.getMeasure('v')).samples);
    assert.deepEqual((await ctx.getMeasure('u')).samples, new Float64Array(64).fill(1));
    check((await ctx.getMeasure('marginal')).samples[0], -Math.log(2 * Math.PI) / 2 - 1/8);
    // §06: the reference includes every possible location, even after application.
    for (const name of ['a', 'b', 'c']) {
      await assert.rejects(ctx.getMeasure(name), /no density exists.*uncountably many point locations/);
    }
  });
}

test('a point independent of the kernel input retains its density', async () => {
  for (const measure of ['Dirac(1.0)', 'lawof(x)', 'kernelof(x, z = z)(2.0)']) {
    const { ctx, proc } = ctxFor(`
z ~ Normal(0.0, 1.0)
x = 1.0
P = ${measure}
w ~ P
a = logdensityof(P, 1.0)
b = logdensityof(lawof(w), 0.0)
`, 2);
    assert.deepEqual(proc.diagnostics, []);
    assert.equal((await ctx.getMeasure('a')).samples[0], 0);
    assert.equal((await ctx.getMeasure('b')).samples[0], -Infinity);
  }
});

for (const vector of [false, true]) {
  const output = vector ? '[z, z2]' : 'record(p = z, q = z2)';
  const point = vector ? '[0.5, 0.25]' : 'record(p = 0.5, q = 0.25)';
  test(`a second kernel over ${output} keeps its input and integrates the hidden parent`, async () => {
    const { ctx, proc } = ctxFor(`
m ~ Normal(0.0, 1.0)
g ~ Normal(0.0, 1.0)
z ~ Normal(m + g, 1.0)
z2 ~ Normal(2.0*m - g, 1.0)
K = kernelof(${output}, m = m)
v ~ Normal(0.0, 1.0)
w0 ~ K(v)
K2 = kernelof(w0, v = v)
u ~ Normal(0.0, 1.0)
w ~ K2(u)
s = logdensityof(lawof(record(u = u, w = w)), record(u = 1.0, w = ${point}))
y ~ Normal(${vector ? 'w[1]' : 'w.p'}, 1.0)
t = logdensityof(lawof(record(u = u, y = y)), record(u = 1.0, y = 0.5))
`, 4096);
    assert.deepEqual(proc.diagnostics, []);
    // Given u the two residuals have variances 2 and covariance −1.
    const a = 0.5 - 1, b = 0.25 - 2;
    const base = Math.log(2 * Math.PI);
    check((await ctx.getMeasure('s')).samples[0],
      -(3 * base + 1 + Math.log(3)) / 2 - (a*a + a*b + b*b) / 3);
    check((await ctx.getMeasure('t')).samples[0], -base - (1 + Math.log(3) + a*a/3) / 2);
    const u = (await ctx.getMeasure('u')).samples;
    const w = await ctx.getMeasure('w');
    const [p, q] = vector ? w.elems : [w.fields.p, w.fields.q];
    for (const [slope, field] of [[1, p], [2, q]]) {
      const cross = u.reduce((sum: number, x: number, i: number) =>
        sum + x * (field.samples[i] - slope * x), 0) / u.length;
      assert.ok(Math.abs(cross) < 6 * Math.sqrt(2 / u.length));
    }
  });
}

test('countable point fields and the law of a point draw retain their masses', async () => {
  const { ctx, proc } = ctxFor(`
z ~ Poisson(2.0)
q ~ Normal(0.0, 1.0)
K = kernelof(record(a = z, b = q), z = z)
a = logdensityof(K(1), record(a = 1, b = 0.0))
b = logdensityof(K(1), record(a = 0, b = 0.0))
x ~ Dirac(z)
F = kernelof(x, z = z)
v ~ Poisson(1.0)
r ~ K(v)
P = lawof(record(v = v, r = r))
c = logdensityof(P, record(v = 1, r = record(a = 1, b = 0.0)))
d = logdensityof(P, record(v = 1, r = record(a = 2, b = 0.0)))
w ~ F(v)
u ~ F(w)
s = logdensityof(lawof(w), 2)
t = logdensityof(lawof(u), 2)
`, 2);
  assert.deepEqual(proc.diagnostics, []);
  check((await ctx.getMeasure('a')).samples[0], -Math.log(2 * Math.PI) / 2);
  assert.equal((await ctx.getMeasure('b')).samples[0], -Infinity);
  check((await ctx.getMeasure('c')).samples[0], -1 - Math.log(2 * Math.PI) / 2);
  assert.equal((await ctx.getMeasure('d')).samples[0], -Infinity);
  check((await ctx.getMeasure('s')).samples[0], -1 - Math.LN2);
  check((await ctx.getMeasure('t')).samples[0], -1 - Math.LN2);
});

test('rounding a real input contributes every integer to the reference', async () => {
  const { ctx, proc } = ctxFor(`
z ~ Normal(0.0, 1.0)
x ~ Dirac(round(z))
K = kernelof(x, z = z)
M = superpose(K(1.2), Normal(0.0, 1.0))
a = logdensityof(M, 1.0)
b = logdensityof(M, 3.0)
c = logdensityof(M, 0.5)
`, 2);
  assert.deepEqual(proc.diagnostics, []);
  assert.equal((await ctx.getMeasure('a')).samples[0], 0);
  assert.equal((await ctx.getMeasure('b')).samples[0], -Infinity);
  check((await ctx.getMeasure('c')).samples[0], -Math.log(2 * Math.PI) / 2 - 1/8);
});

const pairedKernel = `
m ~ Normal(0.0, 1.0)
p ~ Normal(m, 1.0)
q ~ Normal(2.0*m, 1.0)
K = kernelof(record(p = p, q = q), m = m)
v ~ Normal(0.0, 1.0)
`;

const standard = (x: number) => -(Math.log(2 * Math.PI) + x*x) / 2;

test('nested joint factors retain the supplied draw in scores, draws and posterior coordinates', async () => {
  const { ctx, proc } = ctxFor(pairedKernel + `
w ~ joint(a = K(v), b = Normal(v, 1.0))
P = lawof(record(v = v, w = w))
s = logdensityof(P, record(v = 1.0, w = record(a = record(p = 0.5, q = 0.25), b = 0.0)))
y ~ Normal(w.a.p, 1.0)
L = likelihoodof(kernelof(y, v = v, w = w), 2.0)
post = bayesupdate(L, P)
`, 8192);
  assert.deepEqual(proc.diagnostics, []);
  const prior = standard(1) + standard(-0.5) + standard(-1.75) + standard(-1);
  check((await ctx.getMeasure('s')).samples[0], prior);
  const mv = await require('../model-view.ts').buildModelViewFromCtx(ctx, ctx.derivations.post);
  assert.deepEqual(mv.names, ['v', 'w.a.p', 'w.a.q', 'w.b']);
  const point = Float64Array.of(1, 0.5, 0.25, 0);
  check(mv.logPosterior(point), prior + standard(1.5));
  check(mv.logPosteriorBatch([point])[0], prior + standard(1.5));
  const v = (await ctx.getMeasure('v')).samples;
  const a = (await ctx.getMeasure('w')).fields.a.fields;
  for (const [field, slope] of [[a.p, 1], [a.q, 2]]) {
    const cross = v.reduce((s: number, x: number, i: number) => s + x*(field.samples[i] - slope*x), 0);
    assert.ok(Math.abs(cross) < 6*Math.sqrt(v.length));
  }
});

test('record labels never bind a free draw in a sibling factor', async () => {
  const { ctx, proc } = ctxFor(pairedKernel.replace('p = p', 'v = p') + `
w ~ K(v)
P = lawof(record(v = v, w = w))
s = logdensityof(lawof(w), record(v = 0.5, q = 0.25))
y ~ Normal(w.q, 1.0)
L = likelihoodof(kernelof(y, v = v, w = w), 2.0)
post = bayesupdate(L, P)
`, 4);
  assert.deepEqual(proc.diagnostics, []);
  // Marginal covariance [[2,2],[2,5]] has determinant 6.
  check((await ctx.getMeasure('s')).samples[0], -Math.log(2*Math.PI)
    - Math.log(6)/2 - (5*0.5**2 - 4*0.5*0.25 + 2*0.25**2)/12);
  const mv = await require('../model-view.ts').buildModelViewFromCtx(ctx, ctx.derivations.post);
  const point = Float64Array.of(1, 0.5, 0.25);
  const expected = standard(1) + standard(-0.5) + standard(-1.75) + standard(1.75);
  check(mv.logPosterior(point), expected);
  check(mv.logPosteriorBatch([point])[0], expected);
});

test('chained applications share the intermediate draw within each outer law', async () => {
  const { ctx, proc } = ctxFor(pairedKernel + `
a ~ K(v)
b ~ K(a.p)
o ~ lawof(record(v = v, a = a, b = b))
s = logdensityof(lawof(record(v = v, x = a.p)), record(v = 1.0, x = 0.5))
S = kernelof(p, m = m)
x ~ S(v)
y ~ S(x)
T = kernelof(record(x = x, y = y), v = v)
u ~ Normal(0.0, 1.0)
w ~ T(u)
t = logdensityof(lawof(record(u = u, w = w)), record(u = 1.0, w = record(x = 0.5, y = 0.25)))
`, 8192);
  assert.deepEqual(proc.diagnostics, []);
  check((await ctx.getMeasure('s')).samples[0], standard(1) + standard(-0.5));
  check((await ctx.getMeasure('t')).samples[0], standard(1) + standard(-0.5) + standard(-0.25));
  const fields = (await ctx.getMeasure('o')).fields;
  const x = fields.a.fields.p.samples;
  const outer = (await ctx.getMeasure('v')).samples;
  const y = fields.b.fields.q.samples;
  const inner = fields.v.samples;
  const cross = (a: Float64Array, b: Float64Array, slope: number) =>
    a.reduce((s, v, i) => s + v*(b[i] - slope*v), 0) / a.length;
  assert.ok(Math.abs(cross(outer, x, 0)) < 6*Math.sqrt(2/x.length));
  assert.ok(Math.abs(cross(inner, x, 1)) < 6/Math.sqrt(x.length));
  assert.ok(Math.abs(cross(x, y, 2)) < 6*Math.sqrt(2/x.length));
});

test('the marginal of a point coordinate observes the input exactly once', async () => {
  const { ctx, proc } = ctxFor(`
z ~ Poisson(2.0)
q ~ Normal(z, 1.0)
K = kernelof(record(a = z, b = q), z = z)
v ~ Poisson(1.0)
w ~ K(v)
s = logdensityof(lawof(w), record(a = 1, b = 0.5))
r ~ Dirac(v)
y ~ Normal(r + v, 1.0)
d = logdensityof(lawof(record(y = y, r = r)), record(y = 0.5, r = 1))
x ~ Normal(0.0, 1.0)
C = m -> lawof(record(p = draw(Normal(m, 1.0)), i = m))
u ~ C(x)
t = logdensityof(lawof(u), record(p = 0.5, i = 1.0))
bad = logdensityof(C(1.0), record(p = 0.5, i = 1.0))
`, 64);
  assert.deepEqual(proc.diagnostics, []);
  check((await ctx.getMeasure('s')).samples[0], -1 + standard(-0.5));
  check((await ctx.getMeasure('d')).samples[0], -1 + standard(-1.5));
  check((await ctx.getMeasure('t')).samples[0], standard(1) + standard(-0.5));
  assert.deepEqual((await ctx.getMeasure('u')).fields.i.samples, (await ctx.getMeasure('x')).samples);
  await assert.rejects(ctx.getMeasure('bad'), /uncountably many point locations/);
});

test('point marginals use the image law of the supplied expression', async () => {
  const { ctx, proc } = ctxFor(`
v ~ Normal(0.0, 1.0)
x ~ Dirac(v)
K = kernelof(x, v = v)
u ~ Normal(0.0, 1.0)
w ~ K(u)
a ~ K(exp(u))
b ~ K(u + v)
c ~ Dirac(2.0*u + 1.0)
n ~ Poisson(3.0)
d ~ Dirac(n + 1)
y ~ Normal(u, 1.0)
s = logdensityof(lawof(a), 0.5)
t = logdensityof(lawof(b), 0.5)
r = logdensityof(lawof(c), 0.5)
p = logdensityof(lawof(d), 3)
q = logdensityof(lawof(record(y = y, w = w)), record(y = 1.0, w = 0.5))
`, 4);
  assert.deepEqual(proc.diagnostics, []);
  check((await ctx.getMeasure('s')).samples[0], standard(-Math.LN2) + Math.LN2);
  check((await ctx.getMeasure('t')).samples[0], standard(0.5/Math.SQRT2) - Math.LN2/2);
  check((await ctx.getMeasure('r')).samples[0], standard(-0.25) - Math.LN2);
  check((await ctx.getMeasure('p')).samples[0], 2*Math.log(3) - Math.LN2 - 3);
  check((await ctx.getMeasure('q')).samples[0], 2*standard(0.5));
});

test('kernel record fields include transformed and nested point locations', async () => {
  const { ctx, proc } = ctxFor(`
z ~ Normal(0.0, 1.0)
q ~ Normal(0.0, 1.0)
n ~ Poisson(2.0)
K = kernelof(record(a = round(z), b = q), z = z)
F = kernelof(record(a = record(c = 2*n), b = q), n = n)
a = logdensityof(K(1.2), record(a = 1, b = 0.5))
b = logdensityof(F(1), record(a = record(c = 2), b = 0.5))
c = logdensityof(F(1), record(a = record(c = 3), b = 0.5))
`, 4);
  assert.deepEqual(proc.diagnostics, []);
  for (const key of ['a','b']) check((await ctx.getMeasure(key)).samples[0], standard(0.5));
  assert.equal((await ctx.getMeasure('c')).samples[0], -Infinity);
});

test('an iid of a vector kernel repeats the vector conditional on its one caller', async () => {
  const { ctx, proc } = ctxFor(pairedKernel.replace('record(p = p, q = q)', '[p, q]') + `
w ~ iid(K(v), 2)
s = logdensityof(lawof(record(v = v, w = w)), record(v = 1.0, w = [[0.5, 0.25], [0.0, 1.0]]))
`, 8192);
  assert.deepEqual(proc.diagnostics, []);
  check((await ctx.getMeasure('s')).samples[0], 3*standard(1) + standard(0.5) + standard(1.75));
  const v = (await ctx.getMeasure('v')).samples;
  const w = (await ctx.getMeasure('w')).value;
  assert.deepEqual(w.shape, [v.length, 2, 2]);
  const cross = v.reduce((s: number, x: number, i: number) =>
    s + (w.data[4*i] - x)*(w.data[4*i+2] - x), 0);
  assert.ok(Math.abs(cross) < 6*Math.sqrt(v.length));
});

test('affine rounding retains the exact lattice inside a continuous sum', async () => {
  const { ctx, proc } = ctxFor(`
z = elementof(interval(0.0, 3.0))
K = functionof(Dirac(0.5*round(z) + 1.0), z = z)
M = normalize(superpose(K(1.2), Normal(0.0, 1.0)))
a = logdensityof(M, 1.5)
b = logdensityof(M, 2.5)
c = logdensityof(M, 3.0)
d = logdensityof(M, 1.75)
`, 4);
  assert.deepEqual(proc.diagnostics, []);
  check((await ctx.getMeasure('a')).samples[0], -Math.LN2);
  assert.equal((await ctx.getMeasure('b')).samples[0], -Infinity);
  check((await ctx.getMeasure('c')).samples[0], standard(3) - Math.LN2);
  check((await ctx.getMeasure('d')).samples[0], standard(1.75) - Math.LN2);
});

test('sums of rounded inputs are countable unless a continuous term survives', async () => {
  const { ctx, proc } = ctxFor(`
z ~ Normal(0.0, 1.0)
u ~ Normal(0.0, 1.0)
x ~ Dirac(round(z) + round(2.0*z))
y ~ Dirac(round(z+u))
K = kernelof(x, z = z)
F = kernelof(y, z = z, u = u)
R = functionof(Dirac(round(z) + z), z = z)
a = logdensityof(K(1.2), 3)
b = logdensityof(K(1.2), 2)
c = logdensityof(F(z = 1.2, u = 0.1), 1)
d = logdensityof(R(1.2), 2.2)
`, 4);
  assert.deepEqual(proc.diagnostics, []);
  for (const key of ['a','c']) assert.equal((await ctx.getMeasure(key)).samples[0], 0);
  assert.equal((await ctx.getMeasure('b')).samples[0], -Infinity);
  await assert.rejects(ctx.getMeasure('d'), /uncountably many point locations/);
});

test('observed discrete coordinates pin only their own copy of an enumerable draw', async () => {
  const { ctx, proc } = ctxFor(`
m ~ Bernoulli(0.5)
z ~ Normal(m, 1.0)
K = kernelof(z, m = m)
v ~ Bernoulli(0.3)
w ~ lawof(draw(K(v)))
P = lawof(record(v = v, w = w))
a = logdensityof(P, record(v = true, w = 0.2))
b = logdensityof(P, record(v = false, w = 0.2))
`, 4);
  assert.deepEqual(proc.diagnostics, []);
  const marginal = 0.7*Math.exp(standard(0.2)) + 0.3*Math.exp(standard(-0.8));
  check((await ctx.getMeasure('a')).samples[0], Math.log(0.3*marginal));
  check((await ctx.getMeasure('b')).samples[0], Math.log(0.7*marginal));
});

test('constant point locations use decimal cancellation in scalar and vector kernels', async () => {
  const { ctx, proc } = ctxFor(`
z = elementof(interval(0.0, 1.0))
H = functionof(Dirac(0.1*z + 0.2*z - 0.3*z), z)
d = densityof(H(0.4), 0.0)
m = elementof(reals)
K = functionof(Dirac(0.1*m + 0.2*m - 0.3*m + 0.25), m)
J = functionof(Dirac([exp(m) - exp(m) + 0.25, 0.5]), m)
V = functionof(Dirac(0.1*m + 0.2*m - 0.30000000000000004*m + 0.25), m)
x ~ K(1.0)
a = densityof(K(0.4), 0.25)
b = densityof(J(0.4), [0.25, 0.5])
c = densityof(V(0.4), 0.25)
`, 4);
  assert.deepEqual(proc.diagnostics, []);
  assert.deepEqual((await ctx.getMeasure('x')).samples, new Float64Array(4).fill(0.25));
  for (const key of ['a','b','d']) assert.equal((await ctx.getMeasure(key)).samples[0], 1);
  await assert.rejects(ctx.getMeasure('c'), /uncountably many point locations/);
});

test('an enclosing law absorbs the caller of a composite kernel draw', async () => {
  for (const [vector, draw] of [
    [false, 'w ~ lawof(draw(K(v)))'],
    [true, 'a ~ K(v)\nw ~ lawof(a)'],
    [false, 'a ~ K(v)\nT = kernelof(a, v = v)\nw ~ lawof(draw(T(v)))'],
  ] as const) {
    const kernel = vector ? pairedKernel.replace('record(p = p, q = q)', '[p, q]') : pairedKernel;
    const point = vector ? '[0.5, 0.25]' : 'record(p = 0.5, q = 0.25)';
    const { ctx, proc } = ctxFor(kernel + draw + `
s = logdensityof(lawof(record(v = v, w = w)), record(v = 1.0, w = ${point}))
`, 8192);
    assert.deepEqual(proc.diagnostics, []);
    // p and q share their private caller. Thus p and q-p are independent
    // Normals of variances 2 and 3, and both are independent of v.
    const expected = standard(1) + standard(0.5/Math.SQRT2)
      + standard(-0.25/Math.sqrt(3)) - Math.log(6)/2;
    check((await ctx.getMeasure('s')).samples[0], expected);
    const v = (await ctx.getMeasure('v')).samples;
    const w = await ctx.getMeasure('w');
    const [p, q] = (vector ? w.elems : [w.fields.p, w.fields.q]).map((f: any) => f.samples);
    const cross = v.reduce((sum: number, x: number, i: number) => sum + x*p[i], 0);
    const residual = p.reduce((sum: number, x: number, i: number) => sum + x*(q[i]-x), 0);
    assert.ok(Math.abs(cross) < 6*Math.sqrt(2*v.length));
    assert.ok(Math.abs(residual) < 6*Math.sqrt(6*v.length));
  }
});

const scalarKernel = `
m ~ Normal(0.0, 1.0)
z ~ Normal(m, 1.0)
K = kernelof(z, m = m)
h ~ Normal(0.0, 1.0)
v ~ Normal(0.0, 1.0)
`;

test('nested expression arguments retain the caller and the intermediate draw', async () => {
  const { ctx } = ctxFor(scalarKernel + `
a ~ K(2.0*h)
b ~ K(h+a)
F = kernelof(record(p = a, q = b), h = h)
w ~ F(-v)
s = logdensityof(lawof(record(v = v, w = w)), record(v = 1.0, w = record(p = 0.5, q = 0.25)))
`, 8192);
  check((await ctx.getMeasure('s')).samples[0], standard(1) + standard(2.5) + standard(0.75));
  const v = (await ctx.getMeasure('v')).samples;
  const { p, q } = (await ctx.getMeasure('w')).fields;
  for (const [field, slope, variance] of [[p, -2, 1], [q, -3, 2]]) {
    const cross = v.reduce((s: number, x: number, i: number) => s + x*(field.samples[i] - slope*x), 0);
    assert.ok(Math.abs(cross) < 6*Math.sqrt(variance*v.length));
  }
});

test('projected vectors keep a chained draw through repeated reification', async () => {
  const { ctx } = ctxFor(scalarKernel + `
a ~ K(h)
b ~ K(a)
F = kernelof(record(x = a, y = b), h = h)
g ~ Normal(0.0, 1.0)
c ~ F(g)
G = kernelof([c.y, c.x], g = g)
w ~ G(v)
s = logdensityof(lawof(record(v = v, w = w)), record(v = 1.0, w = [0.25, 0.5]))
`, 8192);
  check((await ctx.getMeasure('s')).samples[0], standard(1) + standard(-0.5) + standard(-0.25));
  const [y, x] = (await ctx.getMeasure('w')).elems;
  // y - x is independent of x, which has variance two.
  const cross = x.samples.reduce((s: number, a: number, i: number) => s + a*(y.samples[i]-a), 0);
  assert.ok(Math.abs(cross) < 6*Math.sqrt(2*x.samples.length));
});

test('a point at a hidden draw follows the law of that draw given the boundary', async () => {
  const { ctx } = ctxFor(`
z ~ Normal(0.0, 1.0)
x ~ Dirac(z)
D = kernelof(x, z = z)
g ~ Normal(0.0, 1.0)
v ~ Normal(g, 1.0)
w ~ D(v)
u ~ D(w)
t ~ D(2.0*v + 1.0)
y = 2.0*v + 1.0
Y = kernelof(y, g = g)
d = logdensityof(Y(1.0), 0.5)
Q = kernelof(u, g = g)
R = kernelof(t, g = g)
a = logdensityof(Q(1.0), 0.5)
b = logdensityof(R(1.0), 0.5)
r ~ Normal(0.0, 1.0)
c = logdensityof(R(r), 0.5)
`, 4);
  check((await ctx.getMeasure('a')).samples[0], standard(-0.5));
  for (const key of ['b', 'd']) check((await ctx.getMeasure(key)).samples[0], standard(-1.25) - Math.LN2);
  const r = (await ctx.getMeasure('r')).samples;
  const c = (await ctx.getMeasure('c')).samples;
  for (let i = 0; i < r.length; i++) check(c[i], standard(-0.25 - r[i]) - Math.LN2);
});

test('hidden and observed locations use the same expression argument', async () => {
  const { ctx } = ctxFor(`
m ~ Normal(0.0, 1.0)
a ~ Normal(m, 1.0)
b ~ Normal(m+a, 1.0)
K = kernelof(b, m = m)
v ~ Normal(0.0, 1.0)
q = v + 1.0
x ~ K(2.0*v)
y ~ K(q)
s = logdensityof(lawof(x), 0.5)
t = logdensityof(lawof(y), 0.5)
`, 4);
  // Given the argument r the output is 2r plus two independent unit normals.
  check((await ctx.getMeasure('s')).samples[0], standard(0.5/Math.sqrt(18)) - Math.log(18)/2);
  check((await ctx.getMeasure('t')).samples[0], standard(-1.5/Math.sqrt(6)) - Math.log(6)/2);
});

test('projected product factors distinguish positions from repeated reads', async () => {
  const { ctx } = ctxFor(`
x ~ iid(Normal(0.0, 1.0), 2)
y ~ joint(a = Normal(0.0, 1.0), b = Normal(3.0, 1.0))
a = x[1]
b = x[2]
v = logdensityof(lawof([a,b]), [0.5, 0.25])
s = logdensityof(lawof(record(p = x[1], q = x[2])), record(p = 0.5, q = 0.25))
t = logdensityof(lawof(record(p = y.b, q = y.a)), record(p = 0.5, q = 0.25))
u = logdensityof(lawof(record(p = x[1], q = x[1])), record(p = 0.5, q = 0.25))
`, 4);
  check((await ctx.getMeasure('s')).samples[0], standard(0.5) + standard(0.25));
  check((await ctx.getMeasure('v')).samples[0], standard(0.5) + standard(0.25));
  check((await ctx.getMeasure('t')).samples[0], standard(-2.5) + standard(0.25));
  await assert.rejects(ctx.getMeasure('u'), /same draw/);
});

test('posterior output fields can project from a sampled record', async () => {
  const { ctx } = ctxFor(pairedKernel + `
w ~ K(v)
x = w.q
P = lawof(record(x = x))
y ~ Normal(x, 1.0)
L = likelihoodof(kernelof(y, x = x), 2.0)
post = bayesupdate(L, P)
`, 4);
  const mv = await require('../model-view.ts').buildModelViewFromCtx(ctx, ctx.derivations.post);
  const pt = mv.restoreRecords({ v: 1, 'w.p': 0.5, 'w.q': 0.25 });
  const output = require('../mcmc-density.ts').derivedEvaluator(ctx, ['x']);
  assert.equal(output(pt).x, 0.25);
  check(mv.logPosterior(Float64Array.of(1, 0.5, 0.25)),
    standard(1) + standard(-0.5) + 2*standard(-1.75));
});

test('a hidden projected draw shares its outer argument with an observed sibling', async () => {
  const { ctx } = ctxFor(pairedKernel.replace('record(p = p, q = q)', '[p, q]') + `
h ~ Normal(0.0, 1.0)
a ~ K(h)
F = kernelof(a[1], h = h)
g ~ Normal(0.0, 1.0)
b ~ F(g)
c ~ Normal(2.0*b, 1.0)
G = kernelof(c, g = g)
w ~ G(0.5*v)
s = logdensityof(lawof(record(v = v, w = w)), record(v = 1.0, w = 0.5))
`, 4);
  // w given v adds twice the projected noise and one fresh unit noise.
  check((await ctx.getMeasure('s')).samples[0],
    standard(1) + standard(-0.5/Math.sqrt(5)) - Math.log(5)/2);
});

test('predicates, rounded branches and zero scales have countable point images', async () => {
  const { ctx } = ctxFor(`
z ~ Normal(0.0, 1.0)
x ~ Dirac(z > 0.0)
y ~ Dirac(ifelse(z > 0.0, round(z), 2))
t ~ Dirac(ifelse(z > 0.0, 1.0, 2.0) + round(z))
u ~ Dirac(exp(z)*0.0 + 1.0)
F = kernelof(x, z = z)
G = kernelof(y, z = z)
H = kernelof(t, z = z)
J = kernelof(u, z = z)
a = densityof(F(1.2), true)
b = densityof(G(-1.2), 2)
c = densityof(H(1.2), 2.0)
d = densityof(J(1.2), 1.0)
e = densityof(F(-1.2), true)
f = densityof(G(1.2), 2)
`, 4);
  for (const k of ['a','b','c','d']) assert.equal((await ctx.getMeasure(k)).samples[0], 1);
  for (const k of ['e','f']) assert.equal((await ctx.getMeasure(k)).samples[0], 0);
});

test('finite ancestors are summed for non-Gaussian children', async () => {
  const { ctx } = ctxFor(`
m ~ Bernoulli(0.3)
x ~ Exponential(1.0 + m)
n ~ Binomial(2, 0.5)
y ~ Poisson(1.0 + n)
s = logdensityof(lawof(x), 0.5)
t = logdensityof(lawof(y), 1)
`, 4);
  check((await ctx.getMeasure('s')).samples[0], Math.log(0.7*Math.exp(-0.5) + 0.3*2*Math.exp(-1)));
  check((await ctx.getMeasure('t')).samples[0],
    Math.log(0.25*Math.exp(-1) + 0.5*2*Math.exp(-2) + 0.25*3*Math.exp(-3)));
});

test('independent record fields retain their marginal densities and constant weights', async () => {
  const { ctx } = ctxFor(`
m ~ Normal(0.0, 1.0)
x ~ Normal(m, 1.0)
y ~ Exponential(1.0)
z ~ Poisson(1.0)
t ~ normalize(weighted(2.0, Normal(m, 1.0)))
a = logdensityof(lawof(record(x = x, y = y)), record(x = 0.5, y = 0.25))
b = logdensityof(lawof(record(x = x, z = z)), record(x = 0.5, z = 1))
c = logdensityof(lawof(t), 0.5)
`, 4);
  const marginal = standard(0.5/Math.SQRT2) - Math.LN2/2;
  check((await ctx.getMeasure('a')).samples[0], marginal - 0.25);
  check((await ctx.getMeasure('b')).samples[0], marginal - 1);
  check((await ctx.getMeasure('c')).samples[0], marginal);
});

test('a nested projection observes its source even with another hidden ancestor', async () => {
  const { ctx } = ctxFor(pairedKernel + `
a ~ K(v)
b ~ K(a.p)
w ~ lawof(record(a = a, b = b))
s = logdensityof(lawof(w), record(a = record(p = 0.5, q = 0.25), b = record(p = 0.0, q = 1.0)))
o ~ lawof(record(v = v, a = a))
y ~ Normal(o.v - o.a.p, 1.0)
t = logdensityof(lawof(y), 0.5)
r ~ joint(a = K(v), b = Normal(v, 1.0))
u ~ Normal(r.a.p, 1.0)
d = logdensityof(lawof(record(v = v, u = u)), record(v = 1.0, u = 0.5))
`, 4);
  // a.p and a.q-a.p are independent with variances 2 and 3. Both b
  // locations are then known from the observed a.p.
  const first = standard(0.5/Math.SQRT2) + standard(-0.25/Math.sqrt(3)) - Math.log(6)/2;
  check((await ctx.getMeasure('s')).samples[0], first + standard(-0.5) + standard(0));
  const two = standard(0.5/Math.SQRT2) - Math.LN2/2;
  check((await ctx.getMeasure('t')).samples[0], two);
  check((await ctx.getMeasure('d')).samples[0], standard(1) + two);
});

test('both fixed and random vector coordinates can feed a downstream kernel', async () => {
  const { ctx } = ctxFor(`
z ~ Normal(0.0, 1.0)
E = kernelof([z, 3.0], z = z)
g ~ Normal(0.0, 1.0)
v ~ Normal(g, 1.0)
w ~ E(v)
a ~ Normal(w[1], 1.0)
b ~ Normal(w[2], 1.0)
A = kernelof(a, g = g)
B = kernelof(b, g = g)
P = A(1.0)
s = logdensityof(P, 0.5)
t = logdensityof(B(1.0), 0.5)
`, 8192);
  check((await ctx.getMeasure('s')).samples[0], standard(-0.5/Math.SQRT2) - Math.LN2/2);
  check((await ctx.getMeasure('t')).samples[0], standard(-2.5));
  const samples = (await ctx.getMeasure('P')).samples;
  const sum = samples.reduce((s: number, x: number) => s + x - 1, 0);
  const squares = samples.reduce((s: number, x: number) => s + (x-1)**2, 0);
  assert.ok(Math.abs(sum) < 6*Math.sqrt(2*samples.length));
  assert.ok(Math.abs(squares - 2*samples.length) < 6*Math.sqrt(8*samples.length));
});

test('dependent Gaussian point coordinates have no joint density', async () => {
  for (const [a, b] of [[0.7, 0.1], [1.01, 2.4], [1e-10, 1e5]]) {
    const { ctx } = ctxFor(`v ~ Normal(0.0,1.0)
a ~ Dirac(${a} * v)
b ~ Dirac(${b} * v)
s = logdensityof(lawof(record(a=a,b=b)), record(a=0.7,b=0.1))`, 2);
    await assert.rejects(ctx.getMeasure('s'), /full-rank covariance/);
  }
});

test('a shared location induces covariance across product observations', async () => {
  for (const [source, scale] of [
    ['x ~ Normal.([z,z],1.0)', 1],
    ['x ~ Normal.([z,2.0*z],1.0)', 2],
    ['x ~ iid(Normal(z,1.0),2)', 1],
  ] as const) {
    const { ctx } = ctxFor(`z ~ Normal(0.0,1.0)
${source}
s = logdensityof(lawof(x), [0.5,0.25])`, 2);
    // Covariance I + [1,s] [1,s]ᵀ.
    const det = 2 + scale ** 2;
    const quad = 0.5 ** 2 + 0.25 ** 2 - (0.5 + 0.25 * scale) ** 2 / det;
    check((await ctx.getMeasure('s')).samples[0], -Math.log(2 * Math.PI) - (Math.log(det) + quad) / 2);
  }
});

test('a broadcast over independent parents integrates each cell separately', async () => {
  const { ctx } = ctxFor(`z ~ iid(Normal(0.0,1.0),2)
x ~ Normal.(z,1.0)
s = logdensityof(lawof(x), [0.5,0.25])`, 2);
  check((await ctx.getMeasure('s')).samples[0], -Math.log(4 * Math.PI) - (0.5 ** 2 + 0.25 ** 2) / 4);
});

test('a product likelihood integrates its shared rate once', async () => {
  const { ctx } = ctxFor(`l ~ Gamma(2.0,1.0)
x ~ Poisson.([l,l])
s = logdensityof(lawof(x), [2,1])`, 2);
  // ∫ λ⁴ exp(−3λ)/2 dλ = 4!/(2·3⁵).
  check((await ctx.getMeasure('s')).samples[0], Math.log(4 / 81));
});

test('a predictive kernel consumes the posterior record and carries its weights once', async () => {
  const { ctx } = ctxFor(`a ~ Beta(1,1)
b ~ Beta(1,1)
y ~ Bernoulli(a*b)
prior = lawof(record(a=a,b=b))
L = likelihoodof(kernelof(y,a,b),true)
post = bayesupdate(L,prior)
z ~ Bernoulli(a*b)
pred = kchain(post,kernelof(record(z=z),a,b))`, 16384);
  const pred = await ctx.getMeasure('pred');
  const post = await ctx.getMeasure('post');
  assert.deepEqual(pred.logWeights, post.logWeights);
  let mass = 0, hits = 0;
  for (const [i, logw] of pred.logWeights.entries()) {
    mass += Math.exp(logw);
    hits += Math.exp(logw) * pred.fields.z.samples[i];
  }
  // One success leaves two independent Beta(2,1) variables.
  assert.ok(Math.abs(hits / mass - 4 / 9) < 0.03);
});

test('a derived broadcast resolves a named function at each posterior point', () => {
  const { ctx } = ctxFor(`p ~ Beta(1,1)
mass = [(1-p)^2,2*p*(1-p),p^2]
cost(n,m) = sum(max.(n .- [0,1,2],0) .* m)
loss = cost.([1,2],[mass])`, 2);
  const evaluate = require('../mcmc-density.ts').derivedEvaluator(ctx, ['loss']);
  for (const p of [0.25, 0.5]) {
    assert.deepEqual([...evaluate({ p }).loss.data], [(1-p)**2, 2*(1-p)]);
  }
});
