'use strict';

// `normalize(weighted(w, Lebesgue(S)))` with a θ-independent weight resolves Z by
// deterministic quadrature. A fixed 8192-node midpoint rule could not see a
// narrow feature: the spike `100 · [x ∈ (0.5, 0.5001)]` over [0, 1] scored
// -0.012133 against -0.009950 (testsuite corpora/stablehlo/
// integration_narrow_interval), and on the truncate spelling the seeded cubature
// grid missed it entirely (log-density 0). The integral is now split at the
// weight's discontinuities and each piece integrated adaptively.
//
// Oracle: scipy.integrate.quad with points=[lo, hi], epsabs = epsrel = 1e-14,
// and the closed form -log(1 + 100 (hi - lo)) (over [0, 2]: -log(2 + 100 (hi - lo))).
const { test } = require('node:test');
const assert = require('node:assert/strict');
const { ctxFor } = require('./_ctx-factory.ts');

const CASES: Array<[number, number, number, number]> = [
  // lo, hi, log-density at a point of weight 1 over [0, 1], and over [0, 2]
  [0.26, 0.27, -0.6931471805599457, -1.09861228866811],
  [0.5, 0.5001, -0.009950330853166992, -0.6981347220709838],
  [0.1, 0.1001, -0.009950330853166992, -0.6981347220709838],
];

async function score(src: string, name: string): Promise<number> {
  const { ctx } = ctxFor(src, 1);
  const m = await ctx.getMeasure(name);
  return m.value ? m.value.data[0] : m.samples[0];
}

test('scaling a displacement keeps a single cut at its zero', async () => {
  const width = 1e-5;
  for (const center of [3.5, -7, 0.123456]) {
    const height = 0.1 * Math.exp(center ** 2 / 2) / width;
    const variance = 1 + width ** 2;
    const expected = 1 + height * width * Math.exp(-(center ** 2) / (2 * variance)) / Math.sqrt(variance);
    const got = await score(`w(x) = 1.0+${height}*exp(-0.5*((x-(${center}))/${width})^2)
      z = totalmass(weighted(w,Normal(0.0,1.0)))`, 'z');
    assert.ok(Math.abs(got - expected) < 1e-11, `${center}: ${got} vs ${expected}`);
  }
});

test('inverse powers keep the density factor near a vanishing endpoint', async () => {
  // For a unit-rate Gamma the negative second moment is Γ(a-2)/Γ(a).
  const got = await score('z = totalmass(weighted(fn(1.0/_^2),Gamma(2.5,1.0)))', 'z');
  assert.ok(Math.abs(got - 4 / 3) < 1e-11, String(got));
});

test('§06: nearby roots, double roots and corners split a smooth background', async () => {
  // For a pair of roots substitute x = center + halfGap*t and integrate
  // over [-2,2]. For the semicircle use t = sin(u). A double root gives
  // a Gaussian bump whose product with the base integrates in closed form.
  for (const [weight, expected] of [
    ['1.0+2000.0*exp(-0.5*((x^2-1.4*x+0.489999)/1e-7)^2)', 1.157141302316626],
    ['1.0+5000.0*exp(-0.5*((x^2+3.4*x+2.8899)/4e-7)^2)', 1.047153953690667],
    ['1.0+1000.0*sqrt(max(0.0,-(x^2-1.4*x+0.48999999)))/0.0001', 1.049048733124708],
    ['1.0+10000.0*exp(-5e9*(x^2-1.4*x+0.49))', 1.078270453822191],
    ['1.0+1000.0*exp(-5e7*(x*x+2.6*x+1.69))', 1.042955735969271],
    ['1.0+4571447.1326890895*max(0.0,1.0-abs(x-3.5)/1e-5)', 1.039894228043882],
    ['1.0+1e7*exp(-0.5*((x-0.7)/1e-8)^2)', 1 + 0.1*Math.exp(-(0.7**2)/2)],
    // Two tangent roots of (x²-0.49)². Integrate around ±0.7 separately.
    ['1.0+1e4*exp(-5e9*(x^4-0.98*x^2+0.2401))', 1.111814934059118],
    // Fold the Gaussian density over one period of the squared sine.
    ['1.0+50.0*exp(-0.5*(sin(20.0*x)/1e-3)^2)', 1.039894247987300],
  ] as const) {
    const z = await score(`w(x) = ${weight}\nz = totalmass(weighted(w,Normal(0.0,1.0)))`, 'z');
    assert.ok(Math.abs(z - expected) < 1e-10, `${weight}: ${z} vs ${expected}`);
  }
});

test('§06: a polynomial can have several nearby peaks or a repeated root', async () => {
  const normal = 'Normal(0.0,1.0)', unit = 'Uniform(unitinterval)';
  // Integrate the factored quartics ((x-a)²-h²)((x-b)²-h²), h = 0.001,
  // in coordinates (x-a)/h and (x-b)/h around each pair. The last two
  // are powers of x-0.7, scaled by the corresponding root of 1e-10.
  for (const [q, width, scale, base, expected] of [
    ['x^4-2.0*x^3+1.494998*x^2-0.494998*x+0.061255745001', '1e-9', 20, normal, 1.003541613946194],
    ['x^4-2.0*x^3+1.499798*x^2-0.499798*x+0.062449509801', '4e-11', 20, unit, 1.010165891615179],
    ['x^3-2.1*x^2+1.47*x-0.343', '1e-10', 50, unit, 1.048334245094576],
    ['x^3-2.1*x^2+1.47*x-0.343', '1e-10', 50, normal, 1.0150925578144447],
    ['x^4-2.8*x^3+2.94*x^2-1.372*x+0.2401', '1e-10', 20, unit, 1.129903545068522],
  ] as const) {
    const w = `1.0+${scale}.0*exp(-0.5*((${q})/${width})^2)`;
    const src = `m = weighted(x -> ${w},${base})\nz = totalmass(m)\np = densityof(normalize(m),0.0)`;
    assert.ok(Math.abs(await score(src, 'z') - expected) < 1e-10, q);
    const density = base === normal ? 1/Math.sqrt(2*Math.PI) : 1;
    assert.ok(Math.abs(await score(src, 'p') - density/expected) < 1e-10, q);
  }
});

test('factored and expanded polynomial peaks retain the same mass', async () => {
  const normal = 'Normal(0,1)', unit = 'Uniform(unitinterval)';
  // For exp(-k P(x)) integrate in u = sqrt(k) (x-0.31) at 50 digits.
  // The rational weight uses the same split, retaining both tails.
  for (const p of ['(x-0.31)^2*(1.0+x^2)', '(x^4-0.62*x^3+1.0961*x^2-0.62*x+0.0961)']) {
    for (const [w, base, expected] of [
      [`1.0+1e5*exp(0.0-1e10*${p})`, normal, 1.6437126790709893],
      [`1.0+1e5*exp(0.0-1e10*${p})`, 'truncate(Normal(0.3,2.0),interval(-1.0,2.0))', 0.8821862360641864],
      [`1.0+1e6*exp(0.0-1e12*${p})`, unit, 2.6929722809979326],
      [`exp(0.0-1e12*${p})`, unit, 1.6929722809979326e-6],
      [`exp(0.0-1e6*${p})`, 'Exponential(1.0)', 0.001241705694923432],
      [`1.0/(1.0+1e10*${p})`, normal, 1.140939359455871e-5],
    ] as const) {
      const z = await score(`z = totalmass(weighted(x -> ${w},${base}))`, 'z');
      assert.ok(Math.abs(z/expected-1) < 1e-9, `${w}: ${z}`);
    }
    const bounded = `z = totalmass(logweighted(x -> 0.0-1e8*${p},Uniform(interval(-5.0,5.0))))`;
    assert.ok(Math.abs(await score(bounded, 'z')/1.692972275063e-5-1) < 1e-9);
    const src = `m = logweighted(x -> 0.0-1e6*${p},${normal})
      z = totalmass(m)
      d = densityof(normalize(m),0.31)`;
    assert.ok(Math.abs(await score(src, 'z')/0.0006437123979380336-1) < 1e-9);
    assert.ok(Math.abs(await score(src, 'd')/590.6773832060433-1) < 1e-9);
  }
});

test('each stationary peak gets its own local polynomial', async () => {
  // For (x-49)²(x-50.31)², split at the midpoint and integrate around
  // both zeros in units of 1e-6. Neither peak is negligible.
  for (const p of ['(x-49.0)^2*(x-50.31)^2',
    '(x^4-198.62*x^3+14792.8561*x^2-489636.0378*x+6077161.7361)']) {
    const z = await score(`z = totalmass(weighted(x -> exp(0.0-1e12*${p}),Normal(50.31,1.0)))`, 'z');
    assert.ok(Math.abs(z/7.686348159665094e-7-1) < 1e-9, `${p}: ${z}`);
  }
});

test('a remote factor leaves the local root and its multiplicity intact', async () => {
  // Integrate at 40 digits with panels at each root and successive
  // doublings of the local width (S |a-b|^c)^(-1/k) for a k-fold root.
  const unit = 'Uniform(unitinterval)', normal = 'Normal(0,1)';
  const weight = '1.0/(1.0+1e10*(x-0.31)^4*(x+30.0)^2)';
  for (const [w, base, expected] of [
    [weight, unit, 0.0012759742393724132],
    ['1.0+' + weight, normal, 1.0004851589644514],
    ['1.0/(1.0+1e12*(x-0.31)^4*(x+3.0)^2)', normal, 0.00046426320404579705],
    ['1.0/(1.0+1e10*(x-0.31)^2*(x+3.0)^6)', normal, 0.00013458351809904432],
    ['(1.0+1e10*(x-0.31)^2*(x-0.9)^4)^(-2.0)', unit, 0.0069044809917224665],
    ['1.0/cosh(1e10*(x-0.31)^2*(x+30.0)^2)', unit, 7.808989076294548e-7],
    ['exp(0.0-100.0*(x-50.31)^2*(x-49.0)^2)', 'Normal(50.0,10.0)', 0.01088341771215872],
  ] as const) {
    const z = await score(`z = totalmass(weighted(x -> ${w},${base}))`, 'z');
    assert.ok(Math.abs(z/expected-1) < 1e-9, `${w}: ${z}`);
  }
  const d = await score(`d = densityof(normalize(weighted(x -> ${weight},${unit})),0.31)`, 'd');
  assert.ok(Math.abs(d*0.0012759742393724132-1) < 1e-9);
});

test('expanded polynomial retains ten narrow peaks', async () => {
  // Integrate the product over 0.1, 0.101, 0.3, 0.4, 0.5, 0.501,
  // 0.6, 0.8, 0.801 and 0.9, splitting at each root and at multiples
  // of 1e-11 divided by the derivative magnitude there.
  const p = '0.000105057391392-0.003677696682264*x+0.05226343825086*x^2-0.3990323018403*x^3'
    + '+1.843879506258*x^4-5.46782282732*x^5+10.6543990036*x^6-13.580582201*x^7'
    + '+10.903603*x^8-5.003*x^9+x^10';
  const w = `1.0+20.0*exp(-0.5*((${p})/1e-11)^2)`;
  const z = await score(`z = totalmass(weighted(x -> ${w},Uniform(unitinterval)))`, 'z');
  assert.ok(Math.abs(z-1.0517984333632644) < 1e-9);
});

test('§06: bounded peaks can have negligible mass on one side of a cut', async () => {
  // With t = k(x-a), integrate the logistic derivative or sech²(t).
  // For cosine, sum the shifted normal densities over one period and
  // use cos(t)-1 = -2 sin²(t/2). Integration by parts gives the sine
  // moment recurrence I(n) = k² n(n-1) I(n-2) / (1 + k² n²).
  let moment = 1;
  for (let n = 2; n <= 200; n += 2) moment *= 900*n*(n-1)/(1 + 900*n*n);
  for (const [weight, base, expected] of [
    ['invlogit(3000.0*(x-0.45))*(1.0-invlogit(3000.0*(x-0.45)))', 'Uniform(unitinterval)', 1/3000],
    ['1.0-tanh(30.0*(x-0.45))^2', 'Uniform(unitinterval)', (Math.tanh(16.5)+Math.tanh(13.5))/30],
    ['1.0/cosh(1000.0*(x-1.5))^2', 'Normal(0,1)', 0.000259035324486558],
    ['sin(30.0*x)^200.0', 'Exponential(1.0)', moment],
    ['exp(1e8*(cos(x-0.45)-1.0))', 'Normal(0,1)', 0.000090370711640597],
    // Gamma(s+1) exp(s c) / (1+s/a)^(s+1), evaluated at the printed c.
    ['exp(1e8*(log(x)-x/0.45+1.7985076962177715))', 'Exponential(1.0)', 0.00007192335292332219],
  ] as const) {
    const z = await score(`z = totalmass(weighted(x -> ${weight},${base}))`, 'z');
    assert.ok(Math.abs(z/expected - 1) < 1e-9, weight);
  }
  const law = 'logweighted(fn(100000.0*(cos(_-1.0)-1.0)),Normal(0,1))';
  assert.ok(Math.abs(await score(`z = totalmass(${law})`, 'z') / 0.00191802350103 - 1) < 1e-9);
});

test('§06: an odd oscillation integrates to zero against a symmetric law', async () => {
  for (const k of [1000, 3000]) {
    const z = await score(`z = totalmass(weighted(fn(1.0+sin(${k}.0*_)),Normal(0.0,1.0)))`, 'z');
    assert.ok(Math.abs(z - 1) < 1e-10);
  }
});

for (const [lo, hi, unit, wide] of CASES) {
  const w = `fn(1.0 + 100.0 * ifelse(_ in interval(${lo}, ${hi}), 1.0, 0.0))`;
  const spellings: Array<[string, string, number]> = [
    ['weighted Lebesgue', `M = normalize(weighted(${w}, Lebesgue(interval(0.0, 1.0))))\nlp = logdensityof(M, 0.8)\n`, unit],
    ['a record-parameter weight', `weight(x, p) = 1.0 + 100.0 * ifelse(in(x, interval(p.lo, p.hi)), 1.0, 0.0)\n`
      + `M = normalize(weighted(weight, Lebesgue(interval(0.0, 1.0)), record(lo = ${lo}, hi = ${hi})))\n`
      + `lp = logdensityof(M, 0.8)\n`, unit],
    ['comparisons', `M = normalize(weighted(x -> 1.0 + 100.0 * ifelse(lt(x, ${hi}), 1.0, 0.0) * ifelse(gt(x, ${lo}), 1.0, 0.0), `
      + `Lebesgue(interval(0.0, 1.0))))\nlp = logdensityof(M, 0.8)\n`, unit],
    ['weighted Uniform', `M = normalize(weighted(${w}, Uniform(interval(0.0, 1.0))))\nlp = logdensityof(M, 0.8)\n`, unit],
    ['truncate', `M = normalize(truncate(weighted(${w}, Lebesgue(reals)), interval(0.0, 1.0)))\nlp = logdensityof(M, 0.8)\n`, unit],
    ['a wider support', `M = normalize(weighted(${w}, Lebesgue(interval(0.0, 2.0))))\nlp = logdensityof(M, 1.8)\n`, wide],
  ];
  for (const [label, src, want] of spellings) {
    test(`a spike on [${lo}, ${hi}], ${label}: the normalizer matches the scipy oracle`, async () => {
      const got = await score(src, 'lp');
      assert.ok(Math.abs(got - want) < 1e-12, `${got} vs ${want}`);
    });
  }
}

test('a weight that is zero off an interval integrates over that interval only', async () => {
  // Z = 2 * (0.7 - 0.2) = 1, so the log-density inside is log 2.
  const got = await score('M = normalize(weighted(x -> ifelse(x in interval(0.2, 0.7), 2.0, 0.0), '
    + 'Lebesgue(interval(0.0, 1.0))))\nlp = logdensityof(M, 0.5)\n', 'lp');
  assert.ok(Math.abs(got - Math.LN2) < 1e-12, `${got}`);
});

test('a weight the adaptive rule cannot resolve refuses instead of scoring', async () => {
  const { ctx } = ctxFor('M = normalize(weighted(x -> 1.0 + sin(1.0e7 * x), Lebesgue(interval(0.0, 1.0))))\n'
    + 'lp = logdensityof(M, 0.5)\n', 1);
  await assert.rejects(ctx.getMeasure('lp'), /adaptive quadrature did not converge/);
});

// A feature narrower than the cubature's seed grid, or a jump the breakpoint
// walk could not see, scored as absent (log-density 0). Each row's oracle is
// scipy.integrate.quad split at the jumps (epsrel 1e-13), or for the Gaussian
// bumps the closed form -log(1 + 100·sd·√(2π)·(Φ((1-0.3)/sd) - Φ(-0.3/sd))),
// which scipy misses for sd = 1e-4 without a split at the peak.
const IND = (c: string) => `ifelse(${c}, 1.0, 0.0)`;
const ROWS: Array<[string, string, number, number]> = [
  ['a smooth bump of sd 1e-3', '1.0 + 100.0 * exp(-0.5 * ((x - 0.3) / 0.001)^2)', 0.8, -0.22367367274549067],
  ['a smooth bump of sd 1e-4', '1.0 + 100.0 * exp(-0.5 * ((x - 0.3) / 0.0001)^2)', 0.8, -0.02475727659357076],
  ['abs(x - 0.5) < 0.005', '1.0 + 100.0 * ' + IND('abs(x - 0.5) < 0.005'), 0.8, -0.6931471805599457],
  ['abs(x - 0.5) < 5e-5', '1.0 + 100.0 * ' + IND('abs(x - 0.5) < 5.0e-5'), 0.8, -0.00995033085316697],
  ['abs(x - 0.4) < 5e-7', '1.0 + 100.0 * ' + IND('abs(x - 0.4) < 5.0e-7'), 0.8, -9.999500033621182e-05],
  ['(2x) in interval(0.5, 0.5002)', '1.0 + 100.0 * ' + IND('(2.0 * x) in interval(0.5, 0.5002)'), 0.8, -0.00995033085316697],
  ['1 - x > 0.9999', '1.0 + 100.0 * ' + IND('1.0 - x > 0.9999'), 0.8, -0.009950330853168092],
  ['1 + floor(10x)', '1.0 + floor(10.0 * x)', 0.05, -1.7047480922384253],
  ['floor(1000x) == 500', '1.0 + 100.0 * ' + IND('floor(1000.0 * x) == 500.0'), 0.8, -0.0953101798043249],
  ['round(x / 0.001) == 250', '1.0 + 100.0 * ' + IND('round(x / 0.001) == 250.0'), 0.8, -0.0953101798043249],
  ['1 + ceil(x / 0.25)', '1.0 + ceil(x / 0.25)', 0.1, -0.5596157879354228],
  // A window of width 1e-4, Z = 1.01, spelled through each affine form.
  ['-x > -1e-4', '1.0 + 100.0 * ' + IND('-x > -1.0e-4'), 0.8, -Math.log1p(0.01)],
  ['x * 2 < 2e-4', '1.0 + 100.0 * ' + IND('x * 2.0 < 2.0e-4'), 0.8, -Math.log1p(0.01)],
  ['x + x < 2e-4', '1.0 + 100.0 * ' + IND('x + x < 2.0e-4'), 0.8, -Math.log1p(0.01)],
  ['1e-4 > x', '1.0 + 100.0 * ' + IND('1.0e-4 > x'), 0.8, -Math.log1p(0.01)],
  ['x / 2 in interval(0.25, 0.25005)', '1.0 + 100.0 * ' + IND('x / 2.0 in interval(0.25, 0.25005)'), 0.8, -Math.log1p(0.01)],
  ['5e-5 > abs(x - 0.5)', '1.0 + 100.0 * ' + IND('5.0e-5 > abs(x - 0.5)'), 0.8, -Math.log1p(0.01)],
  // A broadcast of a continuous function: w = 2 + x and w = 1 + 2x.
  ['a broadcast operator', '1.0 + sum([x] .+ 1.0)', 0.05, Math.log(2.05 / 2.5)],
  ['a broadcast fn', '1.0 + sum(broadcast(fn(_ * 2.0), [x]))', 0.05, Math.log(1.1 / 2)],
];
for (const [label, w, pt, want] of ROWS) {
  test(`${label}: the normalizer matches the oracle`, async () => {
    const got = await score(`M = normalize(weighted(x -> ${w}, Lebesgue(interval(0.0, 1.0))))\nlp = logdensityof(M, ${pt})\n`, 'lp');
    assert.ok(Math.abs(got - want) < 1e-11, `${got} vs ${want}`);
  });
}

for (const [label, w, msg] of [
  ['x * x < 1e-8', '1.0 + 100.0 * ' + IND('x * x < 1.0e-8'), /`lt` test on an expression that is not affine in the variate at line 1, column 50/],
  ['mod(x, 0.1)', '1.0 + mod(x, 0.1)', /`mod` of the variate, which may jump/],
  ['x in a set that is not an interval', '1.0 + ' + IND('x in integers'), /`in` test/],
  ['abs of a non-affine expression', '1.0 + 100.0 * ' + IND('abs(x * x - 0.25) < 1.0e-4'), /`lt` test on an expression that is not affine/],
  ['floor of a non-affine expression', '1.0 + floor(x * x)', /`floor` of an expression that is not affine/],
  ['a broadcast comparison', '1.0 + 100.0 * sum(ifelse.([x] .< 1.0e-4, 1.0, 0.0))', /`broadcast` of the variate through a function that may jump/],
  ['a broadcast floor', '1.0 + sum(floor.([10.0 * x]))', /`broadcast` of the variate through a function that may jump/],
  ['floor with more steps than it splits at', '1.0 + floor(1.0e5 * x)', /`floor` of the variate with 100001 steps over the support \(more than 4096\)/],
] as Array<[string, string, RegExp]>) {
  test(`a jump the normalizer cannot split at refuses: ${label}`, async () => {
    const { ctx } = ctxFor(`M = normalize(weighted(x -> ${w}, Lebesgue(interval(0.0, 1.0))))\nlp = logdensityof(M, 0.8)\n`, 1);
    await assert.rejects(ctx.getMeasure('lp'), msg);
  });
}

test('a window scaled by a named constant: the normalizer matches the oracle', async () => {
  const got = await score('k = 2.0\nM = normalize(weighted(x -> 1.0 + 100.0 * ifelse(x * k < 2.0e-4, 1.0, 0.0), '
    + 'Lebesgue(interval(0.0, 1.0))))\nlp = logdensityof(M, 0.8)\n', 'lp');
  assert.ok(Math.abs(got - -Math.log1p(0.01)) < 1e-11, `${got}`);
});

test('a broadcast of a named function: the normalizer matches the closed form', async () => {
  // w = 1 + 2x, Z = 2.
  const got = await score('g(t) = 2.0 * t\nM = normalize(weighted(x -> 1.0 + sum(broadcast(g, [x])), '
    + 'Lebesgue(interval(0.0, 1.0))))\nlp = logdensityof(M, 0.8)\n', 'lp');
  assert.ok(Math.abs(got - Math.log(2.6 / 2)) < 1e-11, `${got}`);
});

// §03 named intervals supply finite cuts just like interval(...). Direct
// integration: Z = 3 + length(S ∩ [-1,2]); endpoint inclusion affects density
// at zero, but changes no Lebesgue mass.
for (const [set, mass, atZero] of [
  ['posreals', 5, 1], ['nonnegreals', 5, 2], ['unitinterval', 4, 2],
] as Array<[string, number, number]>) {
  test(`membership in ${set} splits the integral and retains its endpoint`, async () => {
    const source = `M = normalize(weighted(x -> 1.0 + ifelse(x in ${set}, 1.0, 0.0), Lebesgue(interval(-1.0, 2.0))))\n`;
    const outside = await score(source + 'lp = logdensityof(M, -0.5)\n', 'lp');
    const zero = await score(source + 'lp = logdensityof(M, 0.0)\n', 'lp');
    assert.ok(Math.abs(outside + Math.log(mass)) < 1e-12);
    assert.ok(Math.abs(zero - Math.log(atZero / mass)) < 1e-12);
  });
}

test('an affine narrow window through a named set splits at both endpoints', async () => {
  // (x-0.3)/1e-4 ∈ [0,1] has width 1e-4; Z = 1 + 100*1e-4.
  const got = await score('M = normalize(weighted(x -> 1.0 + 100.0 * ifelse((x - 0.3) / 1.0e-4 in unitinterval, 1.0, 0.0), '
    + 'Lebesgue(interval(0.0, 1.0))))\nlp = logdensityof(M, 0.8)\n', 'lp');
  assert.ok(Math.abs(got + Math.log1p(0.01)) < 1e-11);
});

test('four floats below one retain the variation of both density and weight', async () => {
  // 50-digit integrals in u=(x-a)/w on [0,1], w=2^-51, a=1-w.
  // For Beta use (1-w*(1-u))^(alpha-1)*(1-u)^(beta-1) after cancelling
  // constants. The second gate changes its logit by one over the interval.
  const interval = 'interval(0.9999999999999996,1.0)';
  for (const [base, mild, steep] of [
    ['Beta(5.0,20.0)', 25.176442051472243, 25.469603709427066],
    ['Beta(2.0,3.0)', 35.062824136105434, 35.21486739129698],
    ['Normal(1.0,1e-15)', 35.35829408748521, 35.35499150535038],
    ['LogNormal(0.0,1e-14)', 35.35058833835549, 35.35179892690651],
    ['Laplace(1.0,1e-15)', 35.34230237014887, 35.32316121243762],
    ['Cauchy(1.0,1e-15)', 35.363096436514596, 35.35594483580596],
    ['Logistic(1.0,1e-15)', 35.354453612392774, 35.353434966311546],
  ] as const) {
    for (const [slope, expected] of [['3.0', mild], ['2251799813685248.0', steep]] as const) {
      const weight = `x -> invlogit(${slope}*(x-0.9999999999999996))^1.5`;
      for (const m of [`truncate(weighted(${weight},${base}),${interval})`,
        `weighted(${weight},truncate(${base},${interval}))`]) {
        const got = await score(`l = logdensityof(normalize(${m}),0.9999999999999998)`, 'l');
        assert.ok(Math.abs(got - expected) < 1e-11, `${m}: ${got} vs ${expected}`);
      }
    }
  }
});

test('a pole beyond a finite cut contributes only on its own side of the cut', async () => {
  // Integrate in x=1-(1-lo)*t^k at 40 digits. Taking k=2 for beta=0.5
  // and k=5 for beta=0.8 removes the pole at one.
  for (const [a, b, lo, gap, logistic, probit] of [
    [2, 0.5, 0.5, 5, -0.11508395153176004, -0.22155516999986108],
    [0.5, 0.5, 0.5, 5, 0.43288925443450765, 0.34303680938697423],
    [3, 0.8, 0, 16384, 0.3374502106562348, 0.2547453428757752],
  ]) {
    const c = 1 - gap * 2**-53;
    for (const [gate, expected] of [[`invlogit(3.0*(x-${c}))`, logistic], [`invprobit(2.0*(x-${c}))`, probit]] as const) {
      const got = await score(`W = weighted(x -> ${gate}^1.5,Beta(${a},${b}))
m = normalize(truncate(W,interval(${lo},1.0)))
l = logdensityof(m,0.6)+logdensityof(m,0.9)`, 'l');
      assert.ok(Math.abs(got - expected) < 1e-10, `${a}, ${b}, ${gate}: ${got} vs ${expected}`);
    }
  }
});

test('steep Weibull scores retain displacements from the scale and the cut', async () => {
  // At 50 digits integrate in d=x-scale with log density, up to a constant,
  // (k-1)*log1p(d/scale)-exp(k*log1p(d/scale)). The mild weight changes
  // by less than 1e-14 over each interval.
  for (const [scale, offset, width, mild, steep] of [
    [1, 0, 4, 34.697104530998416, 34.750190343672806],
    [1, 0, 8, 34.0036694037395, 34.22406599061774],
    [1.3, 1, 4, 34.68061926205154, 34.72509100087311],
  ]) {
    const lo = scale + offset * Number.EPSILON;
    const hi = lo + width * Number.EPSILON;
    const base = `Weibull(1e15,${scale})`;
    const cut = (m: string) => `truncate(${m},interval(${lo},${hi}))`;
    const check = async (m: string, expected: number) => {
      const got = await score(`l = logdensityof(normalize(${m}),${(lo + hi)/2})`, 'l');
      assert.ok(Math.abs(got - expected) < 1e-11, `${m}: ${got} vs ${expected}`);
    };
    await check(cut(base), mild);
    for (const [slope, expected] of [['3.0', mild], ['2251799813685248.0', steep]] as const) {
      const weighted = (m: string) => `weighted(x -> invlogit(${slope}*(x-${scale}))^1.5,${m})`;
      await check(cut(weighted(base)), expected);
      await check(weighted(cut(base)), expected);
    }
  }
});
