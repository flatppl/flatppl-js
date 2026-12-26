'use strict';

// =====================================================================
// nonneg-weights.test.ts — spec §06 requires non-negative weights
// =====================================================================
//
// §06 `weighted`: "produces the measure ν(A) = ∫_A f(x) dM(x), with
// dν = f · dM, where f is a NON-NEGATIVE weight (a constant or a function
// of the variate x of M) and M the base measure."
//
// §06 ksuperpose broadcasts non-negative weights with kernel parameters.
// Zero weights give zero component mass and never select a component.
//
// So zero is legal and negative is not, PER WEIGHT — a non-negative total
// is no defence. `superpose(weighted(-0.3, M₁), weighted(1.2, M₂))` is a
// signed set function, not a measure: it takes negative values on sets
// where M₁ dominates, so it has no density with respect to anything and
// `normalize` divides by a mass that never was one.
//
// WHAT THIS FIXED. `[-0.3, 1.2]` used to score
// -4.543469795850773 — byte-identical to the `[0.0, 1.2]` control below,
// because the density walker mapped every weight that was not strictly
// positive to log 0 = −∞. The negative component was silently DELETED and
// the engine answered with the density of a different measure. Normalized,
// the same model returned that number shifted by −log(0.9), a division by
// a signed total. Both ran green on mh and emcee too.
//
// ORACLE — closed form Σᵢ wᵢ·f(x; μᵢ, σᵢ), summed in the NON-log domain
// (so it shares no logsumexp step with the engine's §06 lowering) and
// computed in Julia before any engine output was read:
//
//   lpdf(x,m,s) = -log(s) - 0.5*log(2pi) - 0.5*((x-m)/s)^2
//   w = [0.3, 1.2]; mus = [-1.0, 2.0]; sig = [1.0, 0.5]
//   f(x) = log(sum(w[i]*exp(lpdf(x,mus[i],sig[i])) for i in 1:2))
//   f(x) - log(sum(w))    # normalized
//
//   | x    | normalized        | unnormalized       |
//   |------|-------------------|--------------------|
//   |  0.5 |  -3.411415107516122 | -3.0059499994079575 |
//   | -1.0 |  -2.528376323798943 | -2.1229112156907783 |
//   |  2.0 |  -0.447547242639128 | -0.0420821345309640 |
//
// These pin the VALID mixture across this change: enforcing the sign must
// not move a single legal number.

const { test } = require('node:test');
const assert = require('node:assert/strict');
const { ctxFor } = require('./_ctx-factory.ts');

const TOL = 1e-9;

async function score(src: string): Promise<number> {
  const { ctx } = ctxFor(src, 1);
  const m = await ctx.getMeasure('__score__');
  const s: Float64Array | null = m.samples ?? (m.value && m.value.data) ?? null;
  if (!s || s.length === 0) throw new Error('score: __score__ produced no data');
  return s[0];
}

function diagnosticsOf(src: string): any[] {
  return require('..').processSource(src).diagnostics
    .filter((d: any) => d.severity === 'error');
}

const FAMILY = 'means = [-1.0, 2.0]\nsigmas = [1.0, 0.5]\n';

// =====================================================================
// The valid mixture is unchanged — the regression floor for this change
// =====================================================================

test('§06: a valid two-component mixture scores the closed form at three '
  + 'points, normalized and not', async () => {
  const oracle: [number, number, number][] = [
    [0.5, -3.411415107516122, -3.0059499994079575],
    [-1.0, -2.528376323798943, -2.1229112156907783],
    [2.0, -0.447547242639128, -0.0420821345309640],
  ];
  for (const [x, norm, unnorm] of oracle) {
    const gotN = await score('w = [0.3, 1.2]\n' + FAMILY
      + 'mix = normalize(ksuperpose(Normal, w, mu = means, sigma = sigmas))\n'
      + `__score__ = logdensityof(mix, ${x})\n`);
    assert.ok(Math.abs(gotN - norm) <= TOL,
      `normalized x = ${x}: got ${gotN}, oracle ${norm}`);
    const gotU = await score('w = [0.3, 1.2]\n' + FAMILY
      + 'mix = ksuperpose(Normal, w, mu = means, sigma = sigmas)\n'
      + `__score__ = logdensityof(mix, ${x})\n`);
    assert.ok(Math.abs(gotU - unnorm) <= TOL,
      `unnormalized x = ${x}: got ${gotU}, oracle ${unnorm}`);
  }
});

test('§06: a ZERO weight stays legal — it drops the component out, it is not '
  + 'a sign violation', async () => {
  const got = await score('w = [0.0, 1.2]\n' + FAMILY
    + 'mix = ksuperpose(Normal, w, mu = means, sigma = sigmas)\n'
    + '__score__ = logdensityof(mix, 0.5)\n');
  // log(1.2) + lpdf(0.5; 2.0, 0.5), by hand — no mixture involved.
  assert.ok(Math.abs(got - (-4.543469795850773)) <= TOL,
    `got ${got}, closed form -4.543469795850773`);
  assert.deepEqual(diagnosticsOf('w = [0.0, 1.2]\n' + FAMILY
    + 'mix = ksuperpose(Normal, w, mu = means, sigma = sigmas)\n'), []);
});

test('§06: ALL-zero weights stay legal — the zero measure, log-density −∞',
  async () => {
    const got = await score('w = [0.0, 0.0]\n' + FAMILY
      + 'mix = ksuperpose(Normal, w, mu = means, sigma = sigmas)\n'
      + '__score__ = logdensityof(mix, 0.5)\n');
    assert.equal(got, -Infinity);
  });

// =====================================================================
// Static per-weight refusal — ksuperpose
// =====================================================================

test('§06: ONE negative weight in a ksuperpose vector is refused, even with a '
  + 'positive total', () => {
  const ds = diagnosticsOf('w = [-0.3, 1.2]\n' + FAMILY
    + 'mix = ksuperpose(Normal, w, mu = means, sigma = sigmas)\n');
  const hit = ds.find((d: any) => /non-negative/.test(d.message));
  assert.ok(hit, `want a sign refusal, got ${JSON.stringify(ds.map((d: any) => d.message))}`);
  // It must name WHICH weight, or the reader has to guess in a long vector.
  assert.match(hit.message, /weight #1/);
  assert.match(hit.message, /-0\.3/);
  assert.match(hit.message, /§06/);
  assert.ok(hit.loc, 'the refusal is located');
});

test('the offending index is the real one, not always the first', () => {
  const ds = diagnosticsOf('w = [0.3, 1.2, -0.5]\n'
    + 'means3 = [-1.0, 2.0, 4.0]\n'
    + 'mix = ksuperpose(Normal, w, mu = means3, sigma = 1.0)\n');
  const hit = ds.find((d: any) => /non-negative/.test(d.message));
  assert.ok(hit, `want a sign refusal, got ${JSON.stringify(ds.map((d: any) => d.message))}`);
  assert.match(hit.message, /weight #3/);
});

test('an INLINE weight-vector literal is checked too', () => {
  const ds = diagnosticsOf(FAMILY
    + 'mix = ksuperpose(Normal, [-0.3, 1.2], mu = means, sigma = sigmas)\n');
  assert.ok(ds.some((d: any) => /weight #1/.test(d.message) && /non-negative/.test(d.message)),
    `got ${JSON.stringify(ds.map((d: any) => d.message))}`);
});

test('a NEGATIVE TOTAL is refused at the offending weight, not deferred to the '
  + 'normalizer — the diagnosis is the weight, not the mass', () => {
  const ds = diagnosticsOf('w = [-1.3, 0.2]\n' + FAMILY
    + 'mix = normalize(ksuperpose(Normal, w, mu = means, sigma = sigmas))\n');
  assert.ok(ds.some((d: any) => /weight #1/.test(d.message) && /non-negative/.test(d.message)),
    `got ${JSON.stringify(ds.map((d: any) => d.message))}`);
});

// =====================================================================
// Static refusal — the hand-written superpose(weighted(…)) spelling
// =====================================================================

test('§06: a negative constant weight on `weighted` is refused with a located '
  + 'message, not left as an undiagnosed "no derivation"', () => {
  const ds = diagnosticsOf(FAMILY
    + 'mix = superpose(weighted(-0.3, Normal(means[1], sigmas[1])), '
    + 'weighted(1.2, Normal(means[2], sigmas[2])))\n'
    + '__score__ = logdensityof(mix, 0.5)\n');
  const hit = ds.find((d: any) => /non-negative/.test(d.message));
  assert.ok(hit, `want a sign refusal, got ${JSON.stringify(ds.map((d: any) => d.message))}`);
  assert.match(hit.message, /weighted/);
  assert.match(hit.message, /-0\.3/);
  assert.ok(hit.loc, 'the refusal is located');
});

test('a bare `weighted` with a negative weight is refused', () => {
  const ds = diagnosticsOf('mix = weighted(-0.3, Normal(0.0, 1.0))\n');
  assert.ok(ds.some((d: any) => /non-negative/.test(d.message)),
    `got ${JSON.stringify(ds.map((d: any) => d.message))}`);
});

test('`logweighted` is NOT sign-checked — its weight is exp(logweight), so a '
  + 'negative log-weight is an ordinary weight below one', async () => {
  assert.deepEqual(diagnosticsOf('mix = logweighted(-0.3, Normal(0.0, 1.0))\n'), []);
  const got = await score('mix = logweighted(-0.3, Normal(0.0, 1.0))\n'
    + '__score__ = logdensityof(mix, 0.5)\n');
  const want = -0.3 + (-0.5 * Math.log(2 * Math.PI) - 0.125);
  assert.ok(Math.abs(got - want) <= TOL, `got ${got}, closed form ${want}`);
});

test('a positive constant weight raises nothing — the check does not fire on '
  + 'the legal spelling', () => {
  assert.deepEqual(diagnosticsOf('mix = weighted(0.3, Normal(0.0, 1.0))\n'), []);
  assert.deepEqual(diagnosticsOf('mix = weighted(0.0, Normal(0.0, 1.0))\n'), []);
});

// =====================================================================
// Runtime refusal — a weight no static pass can read
// =====================================================================

test('§06: a negative weight that only appears at RUNTIME is refused while '
  + 'scoring, not silently zeroed', async () => {
  // `-0.3` reaches the walker through arithmetic, so no static pass folds
  // it. This is the case that produced the wrong NUMBER rather than a bad
  // message: the walker used to answer -4.543469795850773, the density of
  // the mixture with that component deleted.
  const src = 'a = 0.3\nw = [0.0 - a, 1.2]\n' + FAMILY
    + 'mix = ksuperpose(Normal, w, mu = means, sigma = sigmas)\n'
    + '__score__ = logdensityof(mix, 0.5)\n';
  await assert.rejects(() => score(src), (e: any) => {
    assert.match(e.message, /non-negative/);
    assert.match(e.message, /-0\.3/);
    assert.match(e.message, /§06/);
    return true;
  });
});

test('a MINUS over a non-literal does not fold, so the static pass defers and '
  + 'the walker refuses', async () => {
  // `[-a, 1.2]` is a unary minus whose operand is a name: the static pass
  // cannot know the value, so it must NOT refuse (a negated name could hold a
  // negative number and be a perfectly legal positive weight). The refusal
  // therefore has to come from the walker, at the value.
  const src = 'a = 0.3\nw = [-a, 1.2]\n' + FAMILY
    + 'mix = ksuperpose(Normal, w, mu = means, sigma = sigmas)\n'
    + '__score__ = logdensityof(mix, 0.5)\n';
  assert.deepEqual(diagnosticsOf(src), [],
    'the static pass must not fold a minus over a name');
  await assert.rejects(() => score(src), /non-negative/);

  // The control: negating a name that holds a NEGATIVE number is a POSITIVE
  // weight, and must score. This is why the static pass cannot just refuse
  // any leading minus. -(-0.3) = 0.3, so this is the valid oracle row.
  const ok = await score('a = 0.0 - 0.3\nw = [-a, 1.2]\n' + FAMILY
    + 'mix = normalize(ksuperpose(Normal, w, mu = means, sigma = sigmas))\n'
    + '__score__ = logdensityof(mix, 0.5)\n');
  assert.ok(Math.abs(ok - (-3.411415107516122)) <= TOL,
    `got ${ok}, oracle -3.411415107516122`);
});

test('§06: density checks each variate weight, including in a sum', async () => {
  const normal = 'Normal(0.0,1.0)';
  const law = 'weighted(fn(_ * inf),' + normal + ')';
  for (const op of ['densityof', 'logdensityof']) {
    const at = (m: string, x: number) => score(`__score__ = ${op}(${m}, ${x}.0)`);
    await assert.rejects(at(law, 0), /weight evaluated to NaN/);
    await assert.rejects(at(`superpose(${law},${normal})`, 0), /weight evaluated to NaN/);
    await assert.rejects(at(law, -1), /weight evaluated to -Infinity/);
    await assert.rejects(at(`weighted(fn(_ - 1.0),${normal})`, 0), /weight evaluated to -1/);
    assert.equal(await at(`weighted(fn((_ ^ 2 + 1.0) * inf),${normal})`, 1), Infinity);
    assert.equal(await at(`weighted(fn(_ ^ 2),${normal})`, 0), op === 'densityof' ? 0 : -Infinity);
  }
});

test('§06: a narrow negative interval invalidates a continuous weight', async () => {
  const normal = 'Normal(0.0,1.0)', unit = 'Uniform(unitinterval)';
  for (const [w, base] of [
    ['cos(x)+0.9999999', normal], ['sin(x)+0.9999999', normal], ['1.0+cos(x)-1e-20', normal],
    ['cos(6.0*x)+0.99999', unit], ['x^4-2.0*x^2+0.99999999', normal],
    ['0.9999999-sin(3.0*x+0.2)', unit], ['0.9999999+sin(-3.0*x-0.2)', unit],
    ['x^4-x^2+0.2499999', unit], ['x^6-3.0*x^2+1.999999', normal],
  ]) {
    const m = `weighted(x -> ${w},${base})`;
    for (const query of [`totalmass(${m})`, `densityof(normalize(${m}),0.0)`]) {
      await assert.rejects(score(`__score__ = ${query}`), /non-negative weight/);
    }
  }
  // An isolated zero is allowed, and a negative region beyond the
  // support cannot invalidate a positive weight.
  for (const [w, base, expected] of [
    ['cos(x)+1.0', normal, 1 + Math.exp(-0.5)],
    ['cos(3.0*x)+0.9999', unit, 0.9999 + Math.sin(3)/3],
    ['1.0+1.01*sin(3.0*x+0.2)', unit, 1 + 1.01*(Math.cos(0.2)-Math.cos(3.2))/3],
    ['1.0-1.01*sin(-3.0*x-0.2)', unit, 1 + 1.01*(Math.cos(0.2)-Math.cos(3.2))/3],
    ['x^4-2.0*x^2+1.0', normal, 3 - 2 + 1],
  ] as const) {
    const z = await score(`__score__ = totalmass(weighted(x -> ${w},${base}))`);
    assert.ok(Math.abs(z - expected) < 1e-10);
  }
});

test('wave zeros at exact support boundaries do not invalidate a positive half-period', async () => {
  for (const [weight, bounds, at] of [
    ['sin(_)', '2.0*pi,3.0*pi', Math.sin(7)],
    ['cos(_)', '1.5*pi,2.5*pi', Math.cos(7)],
  ] as const) {
    const m = `weighted(fn(${weight}),Uniform(interval(${bounds})))`;
    assert.ok(Math.abs(await score(`__score__ = densityof(${m},7.0)`) - at/Math.PI) < 1e-14);
    assert.ok(Math.abs(await score(`__score__ = totalmass(${m})`) - 2/Math.PI) < 1e-14);
  }
  // Moving either endpoint out by one representable value includes
  // a negative interval, even though no quadrature node reaches it.
  for (const bounds of ['2.0*pi-1e-15,3.0*pi', '2.0*pi,3.0*pi+2e-15']) {
    const m = `weighted(fn(sin(_)),Uniform(interval(${bounds})))`;
    await assert.rejects(score(`__score__ = densityof(${m},7.0)`), /non-negative weight/);
  }
});

test('§06: a negative affine weight on part of the support invalidates the measure', async () => {
  for (const [weight, base, point] of [
    ['_ - 1.0', 'Normal(0.0,1.0)', '2.0'],
    ['_ / 2.0 - 1.0', 'Normal(0.0,1.0)', '2.0'],
    ['_ - 0.5', 'Uniform(interval(0.0,2.0))', '2.0'],
    ['3.0 - 2.0 * _', 'pushfwd(fn(2.0 * _),Uniform(unitinterval))', '1.0'],
  ]) {
    const law = `weighted(fn(${weight}),${base})`;
    await assert.rejects(score(`__score__ = densityof(${law},${point})`),
      /non-negative weight/);
    await assert.rejects(score(`__score__ = totalmass(${law})`), /non-negative weight/);
  }
  const cut = 'truncate(Normal(0.0,1.0),interval(1.0,3.0))';
  assert.ok(await score(`__score__ = densityof(weighted(fn(_ - 1.0),${cut}),2.0)`) > 0);
  assert.ok(await score('__score__ = densityof(weighted(fn(0.3 - 0.1 * _),Uniform(interval(0.0,3.0))),2.0)') > 0);
  const mass = await score('__score__ = totalmass(weighted(fn(0.3 - 0.1 * _),Uniform(interval(0.0,3.0))))');
  assert.ok(Math.abs(mass - 0.15) <= TOL);
  assert.equal(await score('__score__ = totalmass(weighted(fn(0.0 * _),Uniform(unitinterval)))'), 0);
});

test('§06: a valid observation does not excuse a signed weight elsewhere on the support', async () => {
  const box = 'Uniform(interval(0.0,2.0))';
  const normal = 'Normal(0.0,1.0)';
  for (const [law, point] of [
    [`weighted(fn(_ - 0.5),weighted(2.0,${box}))`, '1.0'],
    [`weighted(fn(_ - 0.5),normalize(${box}))`, '1.0'],
    [`weighted(fn(_ - 0.5),superpose(Uniform(unitinterval),${box}))`, '1.5'],
    [`weighted(fn(_ - 2.0),pushfwd(fn(exp(_)),${normal}))`, '3.0'],
    [`weighted(fn(sin(_)),${normal})`, '1.0'],
    ['weighted(fn(cos(_)),Uniform(interval(0.0,2.0)))', '0.5'],
    [`logweighted(fn(log(_ - 1.0)),${normal})`, '2.0'],
    ['weighted(fn(_ - 0.5),Poisson(2.0))', '1'],
    ['weighted(fn(_ - 0.5),Bernoulli(0.5))', '1'],
    ['weighted(fn(_ - 1.0),Categorical0([0.2,0.3,0.5]))', '2'],
    [`weighted(fn(_ - 0.5),weighted(fn(_),${box}))`, '1.0'],
  ]) {
    for (const query of [`densityof(${law},${point})`, `totalmass(${law})`]) {
      await assert.rejects(score(`__score__ = ${query}`), /non-negative weight|log weight is NaN/);
    }
  }
  for (const [law, point] of [
    ['weighted(fn(_ - 0.5),Bernoulli(1.0))', '1'],
    ['weighted(fn(_ - 1.0),Categorical0([0.0,0.3,0.7]))', '2'],
    [`weighted(fn(_ - 0.5),weighted(fn(max(0.0,_ - 0.5)),${box}))`, '1.0'],
    ['weighted(fn(_ - 0.5),truncate(Poisson(2.0),posreals))', '1'],
    ['weighted(fn(sin(_)),Uniform(unitinterval))', '0.5'],
    [`logweighted(fn(log(_ - 1.0)),truncate(${normal},interval(1.0,2.0)))`, '1.5'],
    [`weighted(fn(_ - 1.0),superpose(weighted(0.0,${box}),Uniform(interval(1.0,2.0))))`, '1.5'],
  ]) {
    assert.ok(await score(`__score__ = densityof(${law},${point})`) > 0);
  }
});

test('decimal cancellation keeps zero weights at occupied count endpoints', async () => {
  for (const [body, n, slope] of [
    ['0.3-0.1*_', 3, 0.1], ['0.6-0.2*_', 3, 0.2], ['0.6-0.1*_', 6, 0.1],
    ['2.0*(0.3-0.1*_)', 3, 0.2], ['(0.3-0.1*_)*2.0', 3, 0.2],
    ['(0.3-0.1*_)/2.0', 3, 0.05], ['-(0.1*_-0.3)', 3, 0.1],
    ['exp(1.0)*(0.3-0.1*_)', 3, 0.1*Math.E], ['exp(1.0)*0.3-exp(1.0)*0.1*_', 3, 0.1*Math.E],
    ['0.3-a*_', 3, 0.1], ['0.9-0.3*_', 3, 0.3], ['0.3-0.1*_^1', 3, 0.1],
    ['0.7-0.1*_', 7, 0.1], ['1.4-0.2*_', 7, 0.2], ['0.3-_/10.0', 3, 0.1],
  ] as const) {
    for (const op of [`weighted(fn(${body})`, `logweighted(fn(log(${body}))`]) {
      const { ctx } = ctxFor(`a = 0.1
        m = ${op}, Binomial(${n},0.5))
        p = densityof(m,1)
        endp = densityof(m,${n})
        z = totalmass(m)
        q = densityof(normalize(m),1)`, 64);
      // E[n-X] = n/2 and P(X=1) = n/2ⁿ.
      const p = slope * (n - 1) * n / 2**n;
      const z = slope * n / 2;
      assert.ok(Math.abs((await ctx.getMeasure('p')).samples[0] / p - 1) < 1e-12);
      assert.equal((await ctx.getMeasure('endp')).samples[0], 0);
      assert.ok(Math.abs((await ctx.getMeasure('z')).samples[0] / z - 1) < 1e-12);
      assert.ok(Math.abs((await ctx.getMeasure('q')).samples[0] * z / p - 1) < 1e-12);
      await ctx.getMeasure('m');
    }
  }
  for (const base of ['truncate(Poisson(2.0),interval(0.0,3.0))',
    'superpose(Binomial(3,0.5),Binomial(2,0.5))']) {
    assert.ok(await score(`__score__ = densityof(weighted(fn(0.3-0.1*_),${base}),1)`) > 0);
    await assert.rejects(score(`__score__ = densityof(weighted(fn(0.29999999999999993-0.1*_),${base}),1)`),
      /non-negative weight/);
  }
});

test('§06: nonlinear weights and draws retain exact zeros at count atoms', async () => {
  const { ctx } = ctxFor(`m = weighted(fn(sqrt(0.3-0.1*_)), Binomial(3,0.5))
    p = densityof(m,3)
    z = totalmass(m)
    x ~ normalize(weighted(fn(2.0*(0.3-0.1*_)),Binomial(3,0.5)))`, 256);
  assert.equal((await ctx.getMeasure('p')).samples[0], 0);
  const z = (Math.sqrt(0.3) + 3*Math.sqrt(0.2) + 3*Math.sqrt(0.1)) / 8;
  assert.ok(Math.abs((await ctx.getMeasure('z')).samples[0] - z) < 1e-12);
  const draws = await ctx.getMeasure('x');
  assert.ok(draws.samples.every((x: number, i: number) => x < 3 || draws.logWeights[i] === -Infinity));
});

test('§06: count maps and weights compose before rounding, with no sign tolerance', async () => {
  const base = 'Binomial(3,0.5)';
  for (const [law, weight, end] of [
    [base, '0.3-0.1*_', 3],
    [`pushfwd(fn(0.1*_),${base})`, '0.3-_', 0.1*3],
  ] as const) {
    const { ctx } = ctxFor(`m = weighted(fn(${weight}),${law})
      z = totalmass(m)
      p = densityof(weighted(fn(2.0*(${weight}+1e-20)),${law}),${end})`, 128);
    assert.ok(Math.abs((await ctx.getMeasure('z')).samples[0] - 0.15) < 1e-12);
    assert.ok(Math.abs((await ctx.getMeasure('p')).samples[0] / (2e-20 / 8) - 1) < 1e-12);
    const m = await ctx.getMeasure('m');
    assert.ok(m.samples.includes(end));
    assert.ok(m.samples.every((x: number, i: number) => x !== end || m.logWeights[i] === -Infinity));
    await assert.rejects(score(`__score__ = densityof(weighted(fn(2.0*(${weight}-1e-20)),${law}),0)`),
      /non-negative weight/);
  }
  await assert.rejects(score('a = 0.1\n__score__ = totalmass(weighted(fn(0.3-a*_),Poisson(1.0)))'),
    /non-negative weight/);
  await assert.rejects(score('__score__ = densityof(weighted(fn(2.0*(0.3-0.1*_)),Binomial(4,0.5)),1)'),
    /non-negative weight/);
});

test('§06: an invalid weight in the normalizer refuses even at a valid observation', async () => {
  const interval = 'interval(0.0,1.0)';
  for (const [weight, base, point] of [
    ['_ + 0.5', 'Normal(0.0,1.0)', '0.75'],
    ['sqrt(_)', 'Normal(0.0,1.0)', '0.75'],
    ['_ - 0.25', `Lebesgue(${interval})`, '0.75'],
    ['_[1] - 0.25', `Lebesgue(cartprod(${interval},${interval}))`, '[0.75,0.5]'],
  ]) {
    await assert.rejects(score(`__score__ = densityof(normalize(weighted(fn(${weight}),${base})),${point})`),
      /non-negative weight/);
  }
  const { ctx } = ctxFor('s = densityof(normalize(weighted(fn(_ - 0.25), Uniform(unitinterval))), 0.75)', 64);
  await assert.rejects(ctx.getMeasure('s'), /non-negative weight/);
});

test('§06: a NaN weight gets its own message and is NOT reported as negative '
  + 'total mass', async () => {
  // The old path let NaN through the weight, so `-log Z` came out NaN and
  // the normalize guard announced "NEGATIVE total mass" — a cause it could
  // not know, sending the reader to look for a minus sign that is not there.
  const src = 'w = [0.0 / 0.0, 1.2]\n' + FAMILY
    + 'mix = normalize(ksuperpose(Normal, w, mu = means, sigma = sigmas))\n'
    + '__score__ = logdensityof(mix, 0.5)\n';
  await assert.rejects(() => score(src), (e: any) => {
    assert.match(e.message, /not a number|NaN/);
    assert.doesNotMatch(e.message, /NEGATIVE/);
    return true;
  });
});

// =====================================================================
// The `normalize` shift guard names only what it can know
// =====================================================================

test('§06: a positive integral cannot hide a negative weight at a quadrature node', async () => {
  const { buildLogPi } = require('../mcmc-density.ts');
  // At t=1, every weight is positive at the observation and has a positive
  // integral (1, 1/4, 5/8 and 7/30), yet is negative on a set of positive mass.
  const box = 'Lebesgue(interval(0.0,1.0))';
  for (const [weight, base] of [
    ['t+x', 'Normal(0,1)'], ['ifelse(x < 0.0,-0.5,t)', 'Normal(0,1)'],
    ['ifelse(x < 0.25,-0.5,t)', box], ['x*x+t-1.10', box],
  ]) {
    const { ctx } = ctxFor(`
theta ~ Uniform(interval(0.9,1.1))
m = normalize(weighted((x,t) -> ${weight}, ${base}, theta))
y ~ m
K = kernelof(record(y=y))
L = likelihoodof(K,record(y=0.5))
posterior = bayesupdate(L,lawof(theta))`, 8);
    const { likOf } = await buildLogPi(ctx, ctx.derivations.posterior);
    assert.throws(() => likOf({ theta: 1 }), /negative or NaN weights/);
    await assert.rejects(ctx.getMeasure('posterior'), /negative or NaN weights/);
  }
});

// `fromNormalize` is what marks a `logweighted` node as carrying `-log Z`
// (density.ts walkLogWeighted), so these three nodes are exactly what a
// resolved `normalize` hands the walker for Z = NaN, Z = 0 and Z = ∞.
test('§06 normalize: the shift guard reports NOT A NUMBER, ZERO and INFINITE '
  + 'as three distinct causes', () => {
  const density = require('../density.ts');
  const N01 = {
    kind: 'call', op: 'Normal',
    kwargs: { mu: { kind: 'lit', value: 0.0 }, sigma: { kind: 'lit', value: 1.0 } },
  };
  const shifted = (v: number) => ({
    kind: 'call', op: 'logweighted', fromNormalize: true,
    args: [{ kind: 'lit', value: v }, N01],
  });
  const cases: [number, RegExp][] = [
    [NaN, /NOT A NUMBER/],
    [Infinity, /ZERO total mass/],      // -log Z = +∞ ⇔ Z = 0
    [-Infinity, /INFINITE total mass/], // -log Z = -∞ ⇔ Z = ∞
  ];
  for (const [v, want] of cases) {
    assert.throws(() => density.logDensityN(shifted(v), 0.5, {}, 1, {}),
      (e: any) => {
        assert.match(e.message, want);
        assert.match(e.message, /spec §06/);
        // The MCMC scorer keys off this to refuse instead of rejecting a
        // proposal; an untagged throw would be swallowed to −∞.
        assert.equal(e.undefinedNormalize, true);
        return true;
      }, `shift ${v} should report ${want}`);
  }
  // The NaN arm must not name a cause it cannot know: the mass came out NaN
  // OR negative, and the guard sees only the NaN shift either way.
  assert.throws(() => density.logDensityN(shifted(NaN), 0.5, {}, 1, {}),
    (e: any) => {
      assert.doesNotMatch(e.message, /NEGATIVE/);
      return true;
    });
  // Vacuity guard: a FINITE shift is an ordinary weight and must pass through,
  // or the three throws above would prove nothing about the guard.
  const finite = density.logDensityN(shifted(-Math.log(2)), 0.5, {}, 1, {})[0];
  const want = -Math.log(2) + (-0.5 * Math.log(2 * Math.PI) - 0.125);
  assert.ok(Math.abs(finite - want) <= TOL, `got ${finite}, closed form ${want}`);
});

// =====================================================================
// The MCMC backends refuse too, rather than running a signed chain
// =====================================================================

test('a runtime negative weight in the LIKELIHOOD reaches the MCMC ModelView as '
  + 'a refusal, not as a rejected proposal', async () => {
  // mh/emcee swallow every density throw to −∞ (a proposal outside support),
  // which would turn this model into a constant chain with no diagnostic.
  // The refusal is tagged so the tractability probe re-raises it, exactly as
  // the §06-undefined-normalize refusal already is.
  const MV = require('../model-view.ts');
  const src = 'a = 0.3\nw = [0.0 - a, 1.2]\n'
    + 'mu ~ Normal(mu = 0.0, sigma = 1.0)\n'
    + 'mix = ksuperpose(Normal, w, mu = [mu, 2.0], sigma = [1.0, 0.5])\n'
    + 'y ~ mix\n'
    + 'prior = lawof(record(mu = mu))\n'
    + 'fk = kernelof(record(y = y), mu = mu)\n'
    + 'L = likelihoodof(fk, record(y = 0.5))\n'
    + 'posterior = bayesupdate(L, prior)\n';
  const { ctx } = ctxFor(src, 64);
  const dv = ctx.lookupDerivation
    ? ctx.lookupDerivation('posterior') : ctx.derivations.posterior;
  await assert.rejects(() => MV.buildModelViewFromCtx(ctx, dv), /non-negative/);
});

test('fixed scalar weights validate the whole support before normalizing, scoring or drawing', async () => {
  const N = 'Normal(0.0,1.0)', U = 'Uniform(unitinterval)', E = 'Exponential(1.0)';
  // Each negative value persists on an open interval. Some witnesses
  // lie far outside the region visited by a typical draw.
  for (const [weight, base, witness] of [
    ['x^14-x^7+0.2499999', U, 0.5**(1/7)],
    ['x^20-x^10+0.2499999', N, 0.5**(1/10)],
    ['cos(x)+1.3-0.001*x', E, 97*Math.PI],
    ['sin(x^2)', E, Math.sqrt(1.5*Math.PI)],
    ['exp(x)-2.7182819*x', N, 1],
    ['x*exp(x)+0.3678794', N, -1],
    ['x*log(x)+0.36787944', U, 1/Math.E],
    ['x^2*log(x)+0.1839397', E, Math.exp(-0.5)],
    ['tanh(x)^2-tanh(x)+0.2499999', N, Math.atanh(0.5)],
    ['atan(x)^2-atan(x)+0.2499999', N, Math.tan(0.5)],
    ['sqrt(x)-2.0*x^0.25+0.9999999', E, 1],
    ['x^2.5-1.25*x^2+0.2499999', E, 1],
    ['1.0-1.5*exp(-((x-0.3)/0.001)^2)', N, 0.3],
    ['1.0+cos(x)*x/1000.0', 'Uniform(interval(0.0,1010.0))', 319*Math.PI],
    ['20.0-abs(x)', N, 21],
    ['cosh(x-0.3)-1.0000001', N, 0.3],
    ['abs(x-0.3)-0.0000001', N, 0.3],
    ['log(x)^2-0.0000001', U, 0.9999],
    ['invlogit(x)^2-invlogit(x)+0.2499999', N, 0],
  ] as const) {
    const { ctx } = ctxFor(`w(x) = ${weight}
      M = weighted(w,${base})
      z = totalmass(M)
      q = densityof(normalize(M),0.4)
      y ~ normalize(M)`, 2);
    for (const name of ['z','q','y']) {
      await assert.rejects(ctx.getMeasure(name), /non-negative weight/, `${name}: ${weight} at ${witness}`);
    }
  }
});

test('a tangent zero stays nonnegative across equivalent forms and near its root', async () => {
  // For X ~ Normal(0,1), E exp(tX) = exp(t^2/2).
  const a = Math.expm1(0.5), b = Math.exp(2)-2*Math.exp(0.5)+1;
  for (const [weight, mass] of [
    ['exp(x)-1.0-x', a], ['exp(-x)+x-1.0', a], ['2.0*exp(x)-2.0*x-2.0', 2*a],
    ['exp(2.0*x)-2.0*exp(x)+1.0', b], ['(exp(x)-1.0)^2', b],
    ['exp(x)+exp(-x)-2.0', 2*a], ['x*exp(x)-exp(x)+1.0', 1],
  ] as const) {
    const { ctx } = ctxFor(`M = weighted(x -> ${weight},Normal(0.0,1.0))
      z = totalmass(M)
      q = densityof(normalize(M),0.0)`, 2);
    assert.ok(Math.abs((await ctx.getMeasure('z')).samples[0]-mass) < 1e-12);
    assert.equal((await ctx.getMeasure('q')).samples[0], 0);
  }
  const { ctx } = ctxFor(`A = weighted(x -> exp(x)-1.0-x,Normal(0.0,1.0))
    q = densityof(A,1e-9)
    z = totalmass(weighted(x -> x+1.0/x-2.0,Pareto(3.0,1.0)))
    b = totalmass(weighted(x -> sin(exp(x))+1.0,Normal(1.3,0.7)))`, 2);
  // exp(x)-1-x = x²/2 + O(x³), E[X]+E[1/X]-2 = 3/2+3/4-2.
  assert.ok(Math.abs((await ctx.getMeasure('q')).samples[0]*Math.sqrt(2*Math.PI)/5e-19 - 1) < 1e-6);
  assert.ok(Math.abs((await ctx.getMeasure('z')).samples[0]-0.25) < 1e-12);
  // Integrate in log coordinates, splitting at the zeros log(k*pi).
  assert.ok(Math.abs((await ctx.getMeasure('b')).samples[0]-1.1207631519290859) < 1e-10);
});

test('a positive weight with infinite mean cannot be normalized from a finite draw', async () => {
  // The Pareto shape is one, so its first moment diverges.
  const { ctx } = ctxFor(`M = weighted(x -> x+1.0/x-2.0,Pareto(1.0,3.0))
    z = totalmass(M)
    y ~ normalize(M)`, 2);
  for (const name of ['z','y']) await assert.rejects(ctx.getMeasure(name), /unresolved|infinite/);
});
