'use strict';

const { test } = require('node:test');
const assert = require('node:assert/strict');
const { makeMatCtx } = require('./_materialise-helpers.ts');

const normal = 'Normal(0.0,1.0)';
const exponential = 'Exponential(1.0)';
const poisson = 'Poisson(2.0)';
const unit = 'interval(0.0,1.0)';

function close(actual: number, expected: number) {
  assert.ok(Math.abs(actual - expected) < 1e-12 * Math.abs(expected), `${actual} vs ${expected}`);
}

test('a point restriction tests the supplied kernel input, including a closed endpoint', async () => {
  const { ctx } = makeMatCtx(`
    t = elementof(integers)
    K = functionof(truncate(Dirac(t),interval(0.0,3.0)),t=t)
    M = superpose(${normal},K(2))
    z = totalmass(superpose(K(0),K(2),K(5)))
    p = densityof(normalize(M),2.0)
    q = densityof(normalize(M),0.5)
    R = x -> truncate(Dirac(x),${unit})
    r = totalmass(superpose(R(0.5),R(2.0)))
    w ~ normalize(M)`, { sampleCount: 4096 });
  close((await ctx.getMeasure('z')).samples[0], 2);
  close((await ctx.getMeasure('p')).samples[0], 0.5);
  close((await ctx.getMeasure('q')).samples[0], Math.exp(-0.125) / (2 * Math.sqrt(2 * Math.PI)));
  close((await ctx.getMeasure('r')).samples[0], 1);
  const hits = (await ctx.getMeasure('w')).samples.filter((x: number) => x === 2);
  assert.ok(Math.abs(hits.length / 4096 - 0.5) < 0.04);
});

test('named points and nested restrictions retain only occupied atoms', async () => {
  for (const [law, mass] of [
    [`truncate(Dirac(c[2]),${unit})`, 1],
    [`truncate(truncate(Dirac(0.7),${unit}),interval(0.0,0.5))`, 1],
    ['truncate(Dirac(2),integers)', 2],
    ['truncate(Dirac(0),posintegers)', 1],
  ] as const) {
    const { ctx } = makeMatCtx(`c = [0.5,2.0]\nz = totalmass(superpose(${normal},${law}))`, { sampleCount: 2 });
    close((await ctx.getMeasure('z')).samples[0], mass);
  }
  const { ctx } = makeMatCtx(`
    c = [0.5,2.0]
    D = truncate(Dirac(c),cartpow(${unit},2))
    z = totalmass(superpose(D,iid(${normal},2)))`, { sampleCount: 2 });
  close((await ctx.getMeasure('z')).samples[0], 1);
});

test('box restrictions factor before summing or drawing products', async () => {
  const box = 'cartpow(interval(5.0,inf),2)';
  const iid = `iid(${exponential},2)`;
  const pair = `joint(${exponential},${exponential})`;
  for (const [law, scale] of [
    [`superpose(truncate(${iid},${box}),truncate(${pair},${box}))`, 2],
    [`truncate(weighted(3.0,${iid}),${box})`, 3],
    [`truncate(joint(weighted(2.0,${exponential}),${exponential}),${box})`, 2],
    [`truncate(Exponential.([1.0,1.0]),${box})`, 1],
  ] as const) {
    const { ctx } = makeMatCtx(`M = ${law}\nz = totalmass(M)\nx ~ normalize(M)`, { sampleCount: 2 });
    close((await ctx.getMeasure('z')).samples[0], scale * Math.exp(-10));
    const x = await ctx.getMeasure('x');
    const values = x.samples ?? x.elems.flatMap((m: any) => Array.from(m.samples));
    assert.equal(values.length, 4);
    assert.ok(values.every((v: number) => v >= 5 && Number.isFinite(v)));
  }
  const { ctx } = makeMatCtx(`
    z = totalmass(truncate(iid(${poisson},2),cartpow(interval(1.0,3.0),2)))
    x ~ normalize(truncate(iid(${poisson},2),cartpow(interval(10.0,13.0),2)))`, { sampleCount: 2 });
  close((await ctx.getMeasure('z')).samples[0], ((2 + 2 + 4/3) * Math.exp(-2)) ** 2);
  assert.ok((await ctx.getMeasure('x')).samples.every((k: number) => k >= 10 && k <= 13));
});

test('totalmass composes as a scalar with arithmetic and other measure queries', async () => {
  const { ctx } = makeMatCtx(`
    y = totalmass(${normal}) + 4.0
    z = 2.0 * totalmass(truncate(iid(${normal},3),ordered(3))) + totalmass(weighted(2.0,${normal}))
  `, { sampleCount: 3 });
  assert.equal((await ctx.getMeasure('y')).samples[0], 5);
  close((await ctx.getMeasure('z')).samples[0], 2 + 2/6);
});

test('callback masses use each supplied point and the captured measure', async () => {
  const { ctx } = makeMatCtx(`
    p = [1.5,0.4,1.7]
    f = w -> totalmass(truncate(iid(Normal(0.0,w),2),ordered(2)))
    y = sum(f.(p))
    s = 2.0
    M = Normal(0.0,s)
    g(w) = totalmass(superpose(weighted(w,M),M))
    z = sum(g.(p)) + totalmass(M)
    a = elementof(reals)
    h = functionof(totalmass(truncate(iid(Normal(0.0,a),3),ordered(3))),a=a)
    r = sum(h.(p))
  `, { sampleCount: 3 });
  close((await ctx.getMeasure('y')).samples[0], 3/2);
  close((await ctx.getMeasure('z')).samples[0], 1.5 + 0.4 + 1.7 + 4);
  close((await ctx.getMeasure('r')).samples[0], 3/6);
});

test('ordered mass validates the Normal before using exchangeability', async () => {
  for (const p of ['inf', 'exp(800.0)']) {
    const { ctx } = makeMatCtx(`
      p = ${p}
      y = totalmass(truncate(iid(Normal(0.0,p),3),ordered(3)))
      f = w -> totalmass(truncate(iid(Normal(mu=0.0,sigma=w),2),ordered(2)))
      z = sum(f.([1.5,p,1.7]))
    `, { sampleCount: 3 });
    for (const name of ['y','z']) await assert.rejects(ctx.getMeasure(name), /finite sigma/);
  }
});

test('a zero callback weight has zero mass and a negative one refuses', async () => {
  const { ctx } = makeMatCtx(`
    f = w -> totalmass(weighted(w,${normal}))
    y = sum(f.([0.0,2.0]))
    z = sum(f.([1.0,-0.5]))
  `, { sampleCount: 3 });
  close((await ctx.getMeasure('y')).samples[0], 2);
  await assert.rejects(ctx.getMeasure('z'), /non-negative weight/);
});

test('strict order partitions continuous products and excludes count ties', async () => {
  // For a count pair the two strict orders share 1 − sum p(k)^2.
  let ties = 0, pk = Math.exp(-2);
  for (let k = 0; k < 60; k++) { ties += pk * pk; pk *= 2 / (k + 1); }
  for (const [base, n, mass] of [
    ['iid(Categorical([0.2,0.3,0.5]),2)', 2, 0.31],
    ['iid(Categorical([0.2,0.3,0.5]),3)', 3, 0.2 * 0.3 * 0.5],
    [`iid(${poisson},2)`, 2, (1 - ties) / 2],
    // k p(k) = 2 p(k−1). Translation preserves strict order.
    [`iid(weighted(fn(_),${poisson}),2)`, 2, 2 * (1 - ties)],
    [`iid(pushfwd(fn(-2.0*_),${exponential}),3)`, 3, 1/6],
    [`iid(truncate(${normal},interval(0.0,inf)),3)`, 3, 1/48],
    [`iid(weighted(2.0,${exponential}),3)`, 3, 8/6],
    ['Exponential.([1.0,1.0])', 2, 1/2],
    ['Exponential.([1.0,2.0])', 2, 1/3],
  ] as const) {
    const { ctx } = makeMatCtx(`M = truncate(${base},ordered(${n}))\nz = totalmass(M)\nx ~ normalize(M)`,
      { sampleCount: 32 });
    close((await ctx.getMeasure('z')).samples[0], mass);
    const draws = (await ctx.getMeasure('x')).samples;
    assert.equal(draws.length, 32 * n);
    for (let i = 0; i < draws.length; i++) if (i % n) assert.ok(draws[i-1] < draws[i], base);
  }
});

test('strict order uses each point of a mixed law at most once', async () => {
  // For one point of mass p and continuous mass c there are two terms:
  // c^3/3! and p*c^2/2!, including when branches share a point.
  for (const [law, p] of [
    [`normalize(superpose(${exponential},Dirac(0.0)))`, 1/2],
    [`normalize(superpose(Dirac(0.0),${exponential},Dirac(0.0)))`, 2/3],
    [`pushfwd(fn(max(_,0.0)),${normal})`, 1/2],
    [`normalize(superpose(${normal},${exponential}))`, 0],
  ] as const) {
    const { ctx } = makeMatCtx(`M = truncate(iid(${law},3),ordered(3))
      z = totalmass(M)
      x ~ normalize(M)`, { sampleCount: 4096 });
    const c = 1-p, mass = c**3/6 + p*c*c/2;
    close((await ctx.getMeasure('z')).samples[0], mass);
    const draws = (await ctx.getMeasure('x')).samples;
    let hits = 0;
    for (let i = 0; i < draws.length; i += 3) {
      assert.ok(draws[i] < draws[i+1] && draws[i+1] < draws[i+2]);
      if (draws[i] === 0) hits++;
    }
    assert.ok(Math.abs(hits/4096 - p*c*c/(2*mass)) < 0.035);
  }
});

test('strict order commutes with a common cut and accounts for reflected lattice ties', async () => {
  const { ctx } = makeMatCtx(`M = truncate(truncate(iid(${exponential},2),ordered(2)),cartpow(interval(10.0,inf),2))
    B = truncate(iid(pushfwd(fn(-2.0*_),Binomial(2,0.5)),2),ordered(2))
    z = totalmass(M)
    p = totalmass(B)
    x ~ normalize(M)
    y ~ normalize(B)`, { sampleCount: 32 });
  close((await ctx.getMeasure('z')).samples[0], Math.exp(-20)/2);
  close((await ctx.getMeasure('p')).samples[0], 5/16);
  const x = (await ctx.getMeasure('x')).samples;
  const y = (await ctx.getMeasure('y')).samples;
  for (let i = 0; i < x.length; i += 2) {
    assert.ok(10 <= x[i] && x[i] < x[i+1]);
    assert.ok(y[i] < y[i+1] && [-4,-2,0].includes(y[i]) && [-4,-2,0].includes(y[i+1]));
  }
});

test('ordered independent pairs integrate the actual two laws', async () => {
  // Pr(N < E) = 1/2 + exp(1/2) Φ(−1). For independent unit
  // normals with means 0,1 the difference gives Φ(1/√2).
  for (const [pair, mass] of [
    [`joint(${normal},${exponential})`, 0.7615782918651235],
    [`joint(${exponential},${exponential})`, 0.5],
    ['Normal.([0.0,1.0],1.0)', 0.7602499389065233],
  ] as const) {
    const { ctx } = makeMatCtx(`M = truncate(${pair},ordered(2))
      z = totalmass(M)
      p = densityof(normalize(M),[0.5,1.0])
      raw = densityof(M,[0.5,1.0])`, { sampleCount: 2 });
    close((await ctx.getMeasure('z')).samples[0], mass);
    close((await ctx.getMeasure('p')).samples[0], (await ctx.getMeasure('raw')).samples[0] / mass);
  }
});

test('Boolean atoms have their numeric locations in closed scalar sets', async () => {
  const { ctx } = makeMatCtx(`
    t = elementof(booleans)
    K = functionof(truncate(Dirac(t),interval(1,1)),t=t)
    a = totalmass(K(true))
    b = totalmass(K(false))
    c = totalmass(superpose(K(true),truncate(Dirac(false),integers),truncate(Dirac(true),booleans)))`,
  { sampleCount: 2 });
  close((await ctx.getMeasure('a')).samples[0], 1);
  assert.equal((await ctx.getMeasure('b')).samples[0], 0);
  close((await ctx.getMeasure('c')).samples[0], 3);
});

test('nested product cuts draw from each intersection', async () => {
  const { ctx } = makeMatCtx(`
    A = interval(0.0,2.0)
    B = cartpow(interval(1.0,3.0),2)
    x ~ normalize(truncate(truncate(iid(${normal},2),cartpow(A,2)),B))
    y ~ normalize(truncate(joint(truncate(${normal},A),${exponential}),B))`, { sampleCount: 4096 });
  const x = (await ctx.getMeasure('x')).samples, y = (await ctx.getMeasure('y')).elems;
  // For a truncated Normal use (φ(1)-φ(2))/(Φ(2)-Φ(1)).
  for (const [xs, hi, mean] of [[x,2,1.3831690466], [y[0].samples,2,1.3831690466],
    [y[1].samples,3,2 - 2/Math.expm1(2)]]) {
    assert.ok(xs.every((v: number) => v >= 1 && v <= hi));
    assert.ok(Math.abs(xs.reduce((a: number,b: number) => a+b, 0)/xs.length - mean) < 0.04);
  }
});

test('fixed order and box probabilities use the coordinate laws at every sample count', async () => {
  // For Gamma shapes 1,2,3 integrate (1-exp(-x))x exp(-2x)(1+x+x²/2).
  // For the correlated pair use P(X>0,Y>0) = 1/4 + asin(ρ)/(2π).
  const pair = 'MvNormal([0.0,0.0],rowstack([[1.0,0.5],[0.5,1.0]]))';
  for (const [law, expected] of [
    ['truncate(joint(Exponential(1.0),Exponential(2.0),Exponential(3.0)),ordered(3))', 1/15],
    ['truncate(Gamma.([1.0,2.0,3.0],1.0),ordered(3))', 67/144],
    ['truncate(joint(Uniform(unitinterval),Uniform(interval(0.5,2.0))),ordered(2))', 11/12],
    ['truncate(joint(Bernoulli(0.4),Bernoulli(0.7)),ordered(2))', 0.6*0.7],
    [`truncate(joint(Bernoulli(0.4),${exponential}),ordered(2))`, 0.6 + 0.4/Math.E],
    [`truncate(${pair},ordered(2))`, 0.5],
    [`truncate(${pair},cartpow(interval(0.0,inf),2))`, 1/3],
    [`weighted(fn(sum(_)^2),iid(${normal},5))`, 5],
    [`weighted(fn(_[1]^2),${pair})`, 1],
    [`logweighted(fn(sum(_)),iid(${normal},2))`, Math.E],
  ] as const) {
    for (const sampleCount of [2,37]) {
      const { ctx } = makeMatCtx(`z = totalmass(${law})`, { sampleCount });
      close((await ctx.getMeasure('z')).samples[0], expected);
    }
  }
});

test('image cuts and strict ordering account for both branches and coalescing atoms', async () => {
  // |K-2| for Poisson(2) has expectation 2E[(2-K)+].
  const pmf = [Math.exp(-2)];
  for (let k = 1; k < 40; k++) pmf.push(pmf[k-1]*2/k);
  const tie = (pmf[0]+pmf[1])**2 + pmf.slice(2).reduce((s,x) => s+x*x, 0);
  for (const [law, expected] of [
    [`truncate(iid(pushfwd(fn(max(_,1.0)),${poisson}),2),ordered(2))`, (1-tie)/2],
    [`weighted(fn(_),pushfwd(fn(abs(_-2.0)),${poisson}))`, 2*(2*pmf[0]+pmf[1])],
    [`truncate(pushfwd(fn(_^2),${poisson}),interval(0.5,4.5))`, pmf[1]+pmf[2]],
    [`truncate(pushfwd(fn(abs(_-2.0)),${poisson}),interval(0.0,1.0))`, pmf[1]+pmf[2]+pmf[3]],
    [`weighted(fn(_),truncate(pushfwd(fn(abs(_)),${normal}),interval(1.0,inf)))`, Math.sqrt(2/Math.PI)*Math.exp(-0.5)],
    [`truncate(pushfwd(fn(floor(_)),${exponential}),interval(0.0,1.0))`, -Math.expm1(-2)],
  ] as const) {
    const { ctx } = makeMatCtx(`z = totalmass(${law})`, { sampleCount: 2 });
    close((await ctx.getMeasure('z')).samples[0], expected);
  }
});

test('box restrictions preserve positional, named and simplex coordinates', async () => {
  const { ctx } = makeMatCtx(`
    a = totalmass(truncate(joint(${exponential},${normal}),cartprod(interval(1.0,inf),interval(0.0,inf))))
    b = totalmass(truncate(joint(x=${exponential},y=${normal}),cartprod(x=interval(1.0,inf),y=interval(0.0,inf))))
    c = totalmass(truncate(Dirichlet([1.0,1.0,1.0]),cartpow(interval(0.2,1.0),3)))`, { sampleCount: 2 });
  for (const name of ['a','b']) close((await ctx.getMeasure(name)).samples[0], 0.5/Math.E);
  // The interior triangle has side length 1 − 3·0.2 relative to the simplex.
  close((await ctx.getMeasure('c')).samples[0], 0.4**2);
});

test('inline transition callbacks keep their own bound variables in mass queries', async () => {
  const { ctx } = makeMatCtx(`
    a = totalmass(weighted(fn(_[2]^2),jointchain(${normal},x -> Normal(x,1.0))))
    b = totalmass(weighted(fn(_^2),kchain(${normal},x -> Normal(x,1.0))))
    c = totalmass(truncate(kchain(${normal},x -> Normal(x,1.0)),interval(0.0,inf)))`, { sampleCount: 2 });
  for (const name of ['a','b']) close((await ctx.getMeasure(name)).samples[0], 2);
  close((await ctx.getMeasure('c')).samples[0], 0.5);
});

test('a floor partitions the support into bins and preserves ties', async () => {
  const { ctx } = makeMatCtx(`
    a = totalmass(truncate(iid(pushfwd(fn(floor(4.0*_)),Uniform(${unit})),2),ordered(2)))
    b = totalmass(weighted(fn(_),pushfwd(fn(floor(_)),${exponential})))
    c = totalmass(truncate(pushfwd(fn(sin(_)),Uniform(interval(0.0,3.0))),interval(0.5,1.0)))`, { sampleCount: 2 });
  close((await ctx.getMeasure('a')).samples[0], (1-1/4)/2);
  close((await ctx.getMeasure('b')).samples[0], 1/Math.expm1(1));
  close((await ctx.getMeasure('c')).samples[0], 2*Math.PI/9);
});

test('strict comparisons retain count tails even when all central atoms tie', async () => {
  const { ctx } = makeMatCtx(`
    a = totalmass(truncate(iid(pushfwd(fn(max(_,20.0)),Poisson(1.0)),2),ordered(2)))
    b = totalmass(truncate(joint(Poisson(100.0),Poisson(1.0)),ordered(2)))`, { sampleCount: 2 });
  // Sum Pr(X < k)Pr(Y = k) forwards, separately from the mode-based
  // support walk. For the clamp the first possible larger site is 21.
  let p = Math.exp(-1), q = Math.exp(-100), u = 0, v = 0, a = 0, b = 0;
  for (let k = 0; k < 100; k++) {
    if (k > 20) a += u*p;
    b += v*p;
    u += p;
    v += q;
    p /= k+1;
    q *= 100/(k+1);
  }
  close((await ctx.getMeasure('a')).samples[0], a);
  close((await ctx.getMeasure('b')).samples[0], b);
});

test('repeating a draw preserves its identity while repeating a measure draws independently', async () => {
  const { ctx } = makeMatCtx(`
    M = ${normal}
    x ~ M
    y = x
    a = totalmass(truncate(lawof([x,y]),ordered(2)))
    b = totalmass(truncate(joint(M,M),ordered(2)))
    c = totalmass(weighted(fn(sum(_)^2),lawof([x,y])))
    d = totalmass(weighted(v -> v.x*v.y,lawof(record(x=x,y=y))))
    e = totalmass(truncate(lawof(record(x=x,y=y)),cartprod(x=interval(0.0,inf),y=interval(0.0,inf))))`,
  { sampleCount: 2 });
  assert.equal((await ctx.getMeasure('a')).samples[0], 0);
  close((await ctx.getMeasure('b')).samples[0], 0.5);
  close((await ctx.getMeasure('c')).samples[0], 4);
  close((await ctx.getMeasure('d')).samples[0], 1);
  close((await ctx.getMeasure('e')).samples[0], 0.5);
});

test('named bounds and rates remain fixed when a box is lifted into iid', async () => {
  for (const sampleCount of [2,37]) {
    const { ctx } = makeMatCtx(`
      lo = 5.0
      rate = 2.0
      raw = truncate(iid(Exponential(1.0),2),cartpow(interval(lo,inf),2))
      z = totalmass(raw)
      w = totalmass(truncate(iid(Exponential(rate),2),cartpow(interval(lo,inf),2)))`, { sampleCount });
    close((await ctx.getMeasure('z')).samples[0], Math.exp(-10));
    close((await ctx.getMeasure('w')).samples[0], Math.exp(-20));
  }
});

test('a null axis annihilates an unbounded product in either order', async () => {
  for (const [region, cut] of [
    ['reals,unitinterval', 'reals,interval(2.0,3.0)'],
    ['interval(0.0,inf),unitinterval', 'posreals,interval(2.0,3.0)'],
    ['unitinterval,posreals', 'interval(2.0,3.0),reals'],
  ]) {
    const { ctx } = makeMatCtx(`z = totalmass(truncate(Lebesgue(cartprod(${region})),cartprod(${cut})))`, { sampleCount: 2 });
    assert.equal((await ctx.getMeasure('z')).samples[0], 0);
  }
});
