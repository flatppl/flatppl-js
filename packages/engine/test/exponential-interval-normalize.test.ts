'use strict';

// §06. A Uniform base contributes 1/2 to both the numerator and Z on [0,2].
const { test } = require('node:test');
const assert = require('node:assert/strict');
const { ctxFor } = require('./_ctx-factory.ts');
const { buildLogPi } = require('../mcmc-density.ts');

function model(body: string, base: string, op = 'weighted') {
  return `k ~ Gamma(2.0,1.0)
prior = lawof(record(k=k))
y ~ normalize(${op}((x,p)->${body},${base}(interval(0.0,2.0)),k))
L = likelihoodof(kernelof(y,k=k),0.7)
post = bayesupdate(L,prior)
lp = logdensityof(post,record(k=1.2))`;
}

// Integration by parts for ∫₀² xⁿ exp(-kx) dx.
function likelihood(k: number, c: number) {
  const tail = Math.exp(-2*k);
  const m0 = -Math.expm1(-2*k)/k;
  const m1 = (m0 - 2*tail)/k;
  const m2 = (2*m1 - 4*tail)/k;
  return -0.7*k + Math.log1p(c*0.7**2) - Math.log(m0 + c*m2);
}

function near(got: number, want: number) {
  assert.ok(Math.abs(got - want) < 2e-12, `${got} vs ${want}`);
}

for (const base of ['Uniform', 'Lebesgue']) {
  test(`parameter weights on ${base} must be non-negative away from the datum`, async () => {
    for (const [body, bounds, y, k] of [
      ['1.0+p*x', '-1.0,1.0', 0.3, 1.5], ['1.0+p*x', '-1.0,1.0', 0.3, -3],
      ['1.0+p*x^2', '-1.0,1.0', 0.3, -2], ['1.0+p*x', '0.0,1.0', 0.3, -1.5],
      ['1.0-p*x', '0.0,2.0', 0.7, 0.8], ['x-p', '0.0,2.0', 0.7, 0.5],
      ['(x-p)^2-0.000001', '0.0,1.0', 0.7, 0.31],
    ] as const) {
      const { ctx } = ctxFor(`k ~ Normal(0.0,3.0)
y ~ normalize(weighted((x,p)->${body}, ${base}(interval(${bounds})), k))
L = likelihoodof(kernelof(y,k=k),${y})
post = bayesupdate(L,lawof(record(k=k)))
lp = logdensityof(post,record(k=${k}))`, 2);
      await assert.rejects(ctx.getMeasure('lp'), /non-negative weight throughout/);
    }
  });
}

test('a narrow negative interval invalidates the draw and posterior weights', async () => {
  for (const [weight, bounds] of [['1.0-p*x', '0.50001,0.50002'], ['1.0-p*x^2', '0.25001,0.25002']]) {
    const src = model(weight, 'Uniform').replace('Gamma(2.0,1.0)', `Uniform(interval(${bounds}))`);
    for (const name of ['y', 'post']) {
      const { ctx } = ctxFor(src, 2);
      await assert.rejects(ctx.getMeasure(name), /non-negative weight throughout/);
    }
  }
});

test('iid variates share the fields of their own record draw', async () => {
  for (const base of ['Uniform', 'Lebesgue']) {
    for (const [arg, field, d] of [
      ['record(u=a,v=0.5)', 'p.v', 2],
      ['r', 'p.v', 2],
      ['record(u=a,v=record(c=b))', 'p.v.c', 3],
    ] as const) {
      const { ctx } = ctxFor(`a ~ Uniform(interval(0.4,0.6))
b ~ Uniform(unitinterval)
r = record(u=a,v=b)
y ~ iid(normalize(weighted((x,p)->1.0+p.u*x+${field}*x^${d},${base}(${arg === 'r' ? 'unitinterval' : 'interval(0.0,1.0)'}),${arg})),3)`, 16);
      const { logWeights, samples, value } = await ctx.getMeasure('y');
      const a = (await ctx.getMeasure('a')).samples, b = (await ctx.getMeasure('b')).samples;
      assert.deepEqual(value.shape, [16,3]);
      const weight = (i: number) => {
        const v = arg.includes('0.5') ? 0.5 : b[i];
        let w = -3 * Math.log1p(a[i]/2 + v/(d+1));
        for (const x of samples.slice(3*i, 3*i+3)) w += Math.log1p(a[i]*x + v*x**d);
        return w;
      };
      for (let i = 1; i < 16; i++) near(logWeights[i] - logWeights[0], weight(i) - weight(0));
    }
  }
});

test('live polynomials check endpoints and interior minima between data', async () => {
  for (const [body, valid, invalid] of [
    ['1.0+p*x^3', -1, -1.001],
    ['(x^2-0.25)^2+p', 0, -0.000001],
  ] as const) {
    const { ctx } = ctxFor(`k ~ Normal(0.0,1.0)
y ~ normalize(weighted((x,p)->${body},Lebesgue(unitinterval),k))
L = likelihoodof(kernelof(y,k=k),0.25)
post = bayesupdate(L,lawof(record(k=k)))`, 2);
    const { likOf } = await buildLogPi(ctx, ctx.derivations.post);
    const want = valid === 0 ? (0.25**2-0.25)**2 / (1/5-1/6+1/16) : (1-0.25**3)/(1-1/4);
    near(likOf({ k: valid }), Math.log(want));
    assert.throws(() => likOf({ k: invalid }), /non-negative weight/);
    near(likOf({ k: valid }), Math.log(want));
  }
});

test('iid linear weights retain distinct data and check each new parameter point', async () => {
  const data = Array.from({ length: 20 }, (_, i) => (i + 0.5)/20);
  const { ctx } = ctxFor(`a ~ Uniform(unitinterval)
y ~ iid(normalize(weighted((x,p)->1.0+p*x, Lebesgue(interval(0.0,1.0)), a)),20)
L = likelihoodof(kernelof(y,a=a),[${data.join(',')}])
post = bayesupdate(L,lawof(record(a=a)))`, 2);
  const { likOf } = await buildLogPi(ctx, ctx.derivations.post);
  for (const a of [0, 0.1, 0.8, 1, -1, 0.1]) {
    near(likOf({ a }), data.reduce((s,x) => s + Math.log1p(a*x), 0) - 20*Math.log1p(a/2));
  }
  assert.throws(() => likOf({ a: -1.001 }), /non-negative weight throughout/);
});

for (const base of ['Uniform', 'Lebesgue']) {
  for (const [op, body, c] of [
    ['logweighted', '-p*x', 0],
    ['weighted', 'exp(-p*x)', 0],
    ['weighted', 'exp(-p*x)*(1.0+0.3*x^2)', 0.3],
  ] as const) {
    test(`${op}(${body}, ${base}) uses Z(k) for posterior density, importance weights and MH`, async () => {
      const { ctx } = ctxFor(model(body, base, op), 12);
      near((await ctx.getMeasure('lp')).samples[0], Math.log(1.2) - 1.2 + likelihood(1.2, c));
      const { logWeights } = await ctx.getMeasure('post');
      const { samples } = await ctx.getMeasure('k');
      const { likOf } = await buildLogPi(ctx, ctx.derivations.post);
      for (let i = 0; i < samples.length; i++) {
        const k = samples[i], want = likelihood(k, c);
        near(logWeights[i] - logWeights[0], want - likelihood(samples[0], c));
        near(likOf({ k }), want);
      }
    });
  }
}

test('a polynomial times a rising exponential retains the endpoint zero and the flat limit', async () => {
  const { ctx } = ctxFor(model('(2.0-x)^2*exp(p*x)', 'Uniform'), 1);
  const { likOf } = await buildLogPi(ctx, ctx.derivations.post);
  for (const k of [0, -1e-14, 1e-14]) near(likOf({ k }), 2*Math.log(1.3) - Math.log(8/3));
  // With u=2-x, ∫₀² u² exp(-1000u) du equals 2/1000³ up to a negligible tail.
  near(likOf({ k: 1000 }), 2*Math.log(1.3) - 1300 - Math.log(2e-9));
});

test('a positive integral cannot hide a negative polynomial factor', async () => {
  const { ctx } = ctxFor(model('exp(-p*x)*((x-1.0)^2-0.01)', 'Lebesgue'), 2);
  await assert.rejects(() => ctx.getMeasure('lp'), /non-negative weight/);
});

test('a variate-independent exponential leaves a parameterized polynomial', async () => {
  const { ctx } = ctxFor(model('exp(-p)*(1.0+p*x)', 'Lebesgue'), 2);
  near((await ctx.getMeasure('lp')).samples[0], Math.log(1.2) - 1.2 + Math.log(1.84/4.4));
});

for (const base of ['Uniform', 'Lebesgue']) {
  test(`quadratic weights on ${base} check field and index coefficients at every point`, async () => {
    for (const vector of [false, true]) {
      const prior = vector ? 't ~ iid(Normal(0.0,3.0),2)' : 'a ~ Normal(0.0,3.0)\nb ~ Normal(0.0,3.0)';
      const params = vector ? 't=t' : 'a=a,b=b';
      const weight = vector ? '1.0+p[1]*x+p[2]*x^2' : '1.0+p.a*x+p.b*x^2';
      const point = (a: number, b: number) => vector ? { t: [a,b] } : { a,b };
      const { ctx } = ctxFor(`${prior}
y ~ iid(normalize(weighted((x,p)->${weight},${base}(interval(-1.0,1.0)),${vector ? 't' : 'record(a=a,b=b)'})),2)
L = likelihoodof(kernelof(y,${params}),[0.3,0.2])
post = bayesupdate(L,lawof(record(${params})))
lp = logdensityof(post,record(${vector ? 't=[1.2,0.1]' : 'a=1.2,b=0.1'}))`, 2);
      await assert.rejects(ctx.getMeasure('lp'), /non-negative weight throughout/);
      const { likOf } = await buildLogPi(ctx, ctx.derivations.post);
      for (const [a,b] of [[1.2,0.1], [1.01,0], [0,-1.01], [-2.001,1], [-4.01,4]]) {
        assert.throws(() => likOf(point(a,b)), /non-negative weight throughout/);
      }
      // A zero at an endpoint or at an interior minimum is legal.
      for (const [a,b] of [[1.1,0.1], [-4,4], [0.2,0.1]]) {
        near(likOf(point(a,b)), [0.3,0.2].reduce((s,x) => s + Math.log((1+a*x+b*x*x)/(2+2*b/3)), 0));
      }
    }
  });
}

test('quadratic draws check the whole interval at fixed and sampled parameters', async () => {
  for (const n of [2,501]) {
    for (const [w,p] of [['1.0+p[1]*x+p[2]*x^2','[1.2,0.1]'], ['1.0+p.a*x+p.b*x^2','record(a=a,b=b)']]) {
      const { ctx } = ctxFor(`a ~ Uniform(interval(1.2,1.3))
b ~ Uniform(interval(0.0,0.1))
y ~ normalize(weighted((x,p)->${w},Uniform(interval(-1.0,1.0)),${p}))`, n);
      await assert.rejects(ctx.getMeasure('y'), /non-negative weight throughout/);
    }
  }
});

test('zeros of a fixed factor do not hide a change of sign in the other factor', async () => {
  for (const [factor, m0, m2] of [
    ['x', 1/2, 1/4], ['1.0-x', 1/2, 1/12],
    ['(x-0.3)^2', 1/3-0.3+0.09, 1/5-0.6/4+0.09/3],
  ] as const) {
    const { ctx } = ctxFor(`a ~ Normal(0.0,1.0)
y ~ normalize(weighted((x,p)->(${factor})*(1.0+p*x^2), Lebesgue(unitinterval), a))
L = likelihoodof(kernelof(y,a=a), 0.5)
post = bayesupdate(L,lawof(record(a=a)))`, 2);
    const { likOf } = await buildLogPi(ctx, ctx.derivations.post);
    const atHalf = factor.includes('^') ? 0.04 : 0.5;
    for (const a of [-1, 0, 0.5]) near(likOf({ a }), Math.log(atHalf*(1+a/4)/(m0+a*m2)));
    assert.throws(() => likOf({ a: -1.00001 }), /non-negative weight/);
  }
});

test('expanded coefficients with a shared zero keep the sign test for negative inputs', async () => {
  for (const [w, integral] of [
    ['x+p*x^3', 1/4], ['1.0-x+p*x^2-p*x^3', 1/12],
  ] as const) {
    const { ctx } = ctxFor(`a ~ Normal(0.0,1.0)
y ~ normalize(weighted((x,p)->${w},Lebesgue(unitinterval),a))
L = likelihoodof(kernelof(y,a=a), 0.5)
post = bayesupdate(L,lawof(record(a=a)))`, 2);
    const { likOf } = await buildLogPi(ctx, ctx.derivations.post);
    for (const a of [1.5, -1, 0.25]) near(likOf({ a }), Math.log((0.5+a/8)/(0.5+a*integral)));
    assert.throws(() => likOf({ a: -1.01 }), /non-negative weight/);
  }
});

test('the normalizer respects sharing in a fixed coefficient', async () => {
  const terms = Array.from({ length: 60 }, (_, i) => `a${i+1} = a${i} + a${i}`);
  const { ctx } = ctxFor(['a0 = 0.5', ...terms,
    's = densityof(normalize(weighted(fn(a60*_),Uniform(interval(0.0,2.0)))),1.0)'].join('\n'), 2);
  near((await ctx.getMeasure('s')).samples[0], 0.5);
});

test('a rounded double root is legal and a short negative interval is not', async () => {
  for (const [weight,a,b] of [['(p.a*x+p.b)^2',3.4,0.15], ['p.b*x^2+p.a*x+0.01',0.2,1],
    ['1.0+p.a*x+p.b*x^4',1.1,0.05]] as const) {
    const { ctx } = ctxFor(`a ~ Normal(0.0,3.0)
b ~ Normal(0.0,3.0)
y ~ normalize(weighted((x,p)->${weight},Uniform(interval(-1.0,1.0)),record(a=a,b=b)))
L = likelihoodof(kernelof(y,a=a,b=b),0.2)
post = bayesupdate(L,lawof(record(a=a,b=b)))`, 2);
    const { likOf } = await buildLogPi(ctx, ctx.derivations.post);
    if (weight.includes('^4')) {
      assert.throws(() => likOf({ a,b }), /non-negative weight throughout/);
    } else {
      const [u,v] = weight.startsWith('(') ? [a,b] : [1,0.1];
      near(likOf({ a,b }), Math.log((u*0.2+v)**2 / (2*(u*u/3+v*v))));
    }
  }
});

test('polynomial and semicircle weights vanish at computed support endpoints', async () => {
  for (const base of ['Uniform','Lebesgue']) {
    const score = (w: string, q = 5) => ctxFor(`c = sqrt(${q}.0)
d = normalize(weighted(x -> ${w},${base}(interval(-c,c))))
lp = logdensityof(d,0.4)`, 2).ctx.getMeasure('lp');
    const epanechnikov = Math.log((1 - 0.4**2/5)/(4*Math.sqrt(5)/3));
    for (const w of ['1.0-x^2/5.0', '5.0-x*x']) {
      near((await score(w)).samples[0], epanechnikov);
    }
    for (const q of [2,5]) {
      const expected = Math.log(2*Math.sqrt(q - 0.4**2)/(q*Math.PI));
      near((await score(`sqrt(${q}.0-x^2)`, q)).samples[0], expected);
    }
    await assert.rejects(score('5.0-x^2-1e-18'), /non-negative weight throughout/);
  }
});
