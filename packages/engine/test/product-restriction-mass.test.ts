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
