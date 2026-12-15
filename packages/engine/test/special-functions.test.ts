'use strict';

// Spec §09 `special-functions` 0.1: erf and erfc.
// Oracle: scipy.special 1.18 for the core, mpmath (40 digits) for the erfc
// tail, where scipy flushes erfc(27) to 0. scipy.stats.norm for the density.

const { test } = require('node:test');
const assert = require('node:assert/strict');
const { processSource } = require('..');
const sm = require('../standard-modules.ts');
const { ctxFor } = require('./_ctx-factory.ts');
const { makeMatCtx } = require('./_materialise-helpers.ts');

const SF = 'sf = standard_module("special-functions", "0.1")\n';

function impl(name: string) {
  const b = sm.lookupStandardModule('special-functions', '0.1')?.bindings.get(name);
  assert.ok(b && typeof b.impl === 'function', `${name} has an impl`);
  return b.impl;
}

function close(got: number, want: number, rtol: number, what: string) {
  const err = want === 0 ? Math.abs(got) : Math.abs(got - want) / Math.abs(want);
  assert.ok(err <= rtol, `${what}: got ${got}, want ${want}`);
}

async function value(src: string, name: string): Promise<number[]> {
  const { ctx } = ctxFor(src, 1);
  const m = await ctx.getMeasure(name);
  const v = m.samples ?? m.value?.data ?? m.value;
  return typeof v === 'number' ? [v] : Array.from(v as ArrayLike<number>);
}

test('erf and erfc match the oracle at negative, zero and positive x', () => {
  const cases: Array<[number, number, number]> = [
    [-1.3, -0.9340079449406524, 1.9340079449406524],
    [0.0, 0.0, 1.0],
    [0.7, 0.6778011938374184, 0.32219880616258156],
  ];
  for (const [x, erf, erfc] of cases) {
    close(impl('erf')(x), erf, 1e-15, `erf(${x})`);
    close(impl('erfc')(x), erfc, 1e-15, `erfc(${x})`);
  }
  // Odd symmetry near zero, where 1 - erfc(x) would lose all relative digits.
  close(impl('erf')(1e-10), 1.1283791670955126e-10, 1e-15, 'erf(1e-10)');
});

test('erfc keeps the upper tail that 1 - erf(x) loses', () => {
  assert.equal(1 - impl('erf')(10), 0);
  close(impl('erfc')(10), 2.088487583762545e-45, 1e-15, 'erfc(10)');
  close(impl('erfc')(26), 5.663192408856143e-296, 1e-15, 'erfc(26)');
  // A subnormal: only about 5 significant digits survive.
  close(impl('erfc')(27), 5.237048923789256e-319, 1e-4, 'erfc(27)');
});

test('module calls evaluate, with a named argument and under broadcast', async () => {
  const src = SF + 'a = sf.erf(0.7)\nb = sf.erfc(x = 10.0)\nc = sf.erfc.([-1.3, 0.0, 26.0])\n';
  assert.deepEqual(processSource(src).diagnostics, []);
  close((await value(src, 'a'))[0], 0.6778011938374184, 1e-15, 'a');
  close((await value(src, 'b'))[0], 2.088487583762545e-45, 1e-15, 'b');
  const c = await value(src, 'c');
  [1.9340079449406524, 1.0, 5.663192408856143e-296].forEach((want, i) =>
    close(c[i], want, 1e-15, `c[${i}]`));
});

// Oracle: scipy.stats.norm.logpdf(0.5, loc=erf(0.3), scale=1).
const PROBIT_LD = -0.9336229269914126;

test('erf feeds a density parameter', async () => {
  const src = SF + 'mu ~ Normal(0, 1)\nx ~ Normal(mu = sf.erf(mu), sigma = 1.0)\n'
    + 'fk = kernelof(record(x = x), mu = mu)\nL = likelihoodof(fk, record(x = 0.5))\n'
    + 'ld = logdensityof(L, record(mu = 0.3))\n';
  close((await value(src, 'ld'))[0], PROBIT_LD, 1e-14, 'ld');
});

// The FlatPDL shape `flatppl determinize` emits: the module call stays a call.
test('determinised output scores the kept module call', async () => {
  const src = SF + 'mu = 0.3\n'
    + 'lp = builtin_logdensityof(Normal, record(mu = sf.erf(mu), sigma = 1.0), 0.5)\n';
  assert.deepEqual(processSource(src).diagnostics, []);
  close((await value(src, 'lp'))[0], PROBIT_LD, 1e-14, 'lp');
});

// Oracle: mpmath at 60 digits, exp(x²)·erfc(x).
test('erfcx stays finite where erfc underflows', async () => {
  const cases: Array<[number, number]> = [
    [-1.3, 10.481318741176324], [0.0, 1.0], [0.7, 0.525930337349441],
    [10, 0.05614099274382259], [27, 0.02088160799042094], [1e4, 5.641895807268084e-05],
  ];
  for (const [x, want] of cases) close(impl('erfcx')(x), want, 1e-15, `erfcx(${x})`);
  const src = SF + 'a = sf.erfcx(x = 27.0)\n';
  assert.deepEqual(processSource(src).diagnostics, []);
  close((await value(src, 'a'))[0], 0.02088160799042094, 1e-15, 'a');
});

// Oracle: mpmath at 50 digits.
test('digamma and polygamma match the oracle', async () => {
  const digamma: Array<[number, number]> = [
    [-2.5, 1.103156640645243], [0.3, -3.502524222200133], [1.0, -0.5772156649015329],
    [1.7, 0.2085478748734939], [100, 4.600161852738087], [1e4, 9.210290371142849],
  ];
  for (const [x, want] of digamma) close(impl('digamma')(x), want, 1e-14, `digamma(${x})`);
  // digamma(-0.5) = 0.036 cancels in the reflection, so it gets an absolute bound.
  assert.ok(Math.abs(impl('digamma')(-0.5) - 0.03648997397857652) < 1e-15);
  const polygamma: Array<[number, number, number]> = [
    [0, 1.7, 0.2085478748734939], [1, -0.5, 8.934802200544679], [1, 0.3, 12.245364546107732],
    [2, 1.7, -0.6040890841034591], [3, 1.7, 0.8895620066243164], [1, 100, 0.010050166663333571],
    [4, 0.7, -144.70825364302465],
  ];
  for (const [n, x, want] of polygamma) close(impl('polygamma')(n, x), want, 1e-14, `polygamma(${n}, ${x})`);
  const src = SF + 'a = sf.polygamma(n = 2, x = 1.7)\nb = sf.digamma.([1.0, 1.7])\n';
  assert.deepEqual(processSource(src).diagnostics, []);
  close((await value(src, 'a'))[0], -0.6040890841034591, 1e-14, 'a');
  const b = await value(src, 'b');
  close(b[0], -0.5772156649015329, 1e-14, 'b[0]');
  close(b[1], 0.2085478748734939, 1e-14, 'b[1]');
});

test('all §09 special functions execute against independent SciPy values', async () => {
  const fixtures = require('./fixtures/special-functions.json').cases;
  const expressions = fixtures.map((c: any) => {
    const call = `sf.${c.name}(${c.args.join(',')})`;
    return c.name === 'bessel_j' || c.name === 'bessel_i' ? `real(${call})` : call;
  });
  const values = await value(SF + `a = [${expressions.join(',\n')}]`, 'a');
  fixtures.forEach((c: any, i: number) => {
    const tolerance = 3e-12 * Math.max(Math.abs(c.expected), 1e-300);
    assert.ok(Math.abs(values[i] - c.expected) <= tolerance,
      `${c.name}(${c.args}): ${values[i]} != ${c.expected}`);
  });
});

test('Bessel principal branches retain complex coordinates and integer parity', async () => {
  const src = SF + `
J = sf.bessel_j.(0.5, [-2.0, 2.0])
I = sf.bessel_i(v = 0.5, z = -2.0)
projections = [real(J[1]), imag(J[1]), real(J[2]), imag(J[2]),
  real(I), imag(I), abs(J[1]), abs2(J[1]), real(sf.bessel_j(1, -2))]
`;
  const actual = await value(src, 'projections');
  const j = Math.sqrt(1 / Math.PI) * Math.sin(2), i = Math.sqrt(1 / Math.PI) * Math.sinh(2);
  const expected = [0, j, j, 0, 0, i, j, j * j, -0.5767248077568736];
  expected.forEach((want, k) => close(actual[k], want, 2e-14, `projection ${k}`));
});

// mpmath (50 digits), diff in the order and airyai(x, 1).
test('Bessel order derivatives retain the principal phase at integer and fractional orders', async () => {
  const src = SF + `
j = sf.bessel_j_grad_v.([-2.0, 0.5, 0.0], [-1.3, -2.0, 1.3])
i = sf.bessel_i_grad_v(z = -1.3, v = -2)
a = [real(j[1]), imag(j[1]), real(j[2]), imag(j[2]), real(j[3]), imag(j[3]), real(i), imag(i)]
`;
  const actual = await value(src, 'a');
  const expected = [-3.3125890668134863, 0.5749953322626582, -1.6116877257956562,
    0.3404750870407696, 0.4500886865325413, 0, -1.363527448421627, 0.7622047692878573];
  expected.forEach((want, k) => close(actual[k], want, 2e-14, `component ${k}`));
});

test('Bessel order derivatives cover signed orders, recurrence and asymptotic regions', () => {
  for (const [v, x, j, y, i, k] of [
    [-3.7, 1e-6, 2.9628565689759635e24, 3.214476874421745e24, 2.96285656897543e24, -6.733098158223042e24],
    [0, 40, 0.19782046132482643, -0.011571884669619844, -8.392861100099567e-19, 0],
    [50, 30, -2.292627851628866e-8, -418714.24092022564, -0.00018838289832938676, 75.01866534717898],
    [0.5, 100, -0.1077326549913698, 0.06325980127988879, -5.389100207187728e39, 2.319670693091453e-47],
    [64, 100, 0.0718761982476937, -0.034601711299149334, -1.4213104598937795e33, 1.0767674283890386e-36],
  ]) {
    close(impl('bessel_j_grad_v')(v, x).re, j, 3e-12, `J(${v},${x})`);
    close(impl('bessel_y_grad_v')(v, x), y, 3e-12, `Y(${v},${x})`);
    close(impl('bessel_i_grad_v')(v, x).re, i, 3e-12, `I(${v},${x})`);
    close(impl('bessel_k_grad_v')(v, x), k, 3e-12, `K(${v},${x})`);
  }
  close(impl('bessel_i_grad_v')(1, 715).re, -6.919608806500186e305, 3e-12, 'finite slope after I overflow');
  close(impl('bessel_k_grad_v')(1e-12, 0.5), 1.1306189500883656e-12, 3e-12, 'K near zero order');
  assert.equal(impl('bessel_i_grad_v')(-50.9, 1e-8).re, -Infinity);
  for (const name of ['bessel_j_grad_v', 'bessel_i_grad_v']) {
    assert.equal(impl(name)(0.5, 0).re, 0);
    assert.ok(Number.isNaN(impl(name)(0, 0).re));
  }
});

test('Airy derivative spans both tails and the origin', async () => {
  const actual = await value(SF + 'a = sf.airy_grad_x.([-100, -1, 0, 2, 100])', 'a');
  const expected = [-0.2422970316605838, -0.010160567116645209, -0.2588194037928068,
    -0.05309038443365363, -2.63514036160441e-290];
  expected.forEach((want, k) => close(actual[k], want, 3e-12, `Ai′ ${k}`));
});

test('Bessel live arguments retain their real and imaginary parts at every atom', async () => {
  const { ctx } = makeMatCtx(SF + `
x ~ Normal(0, 1)
j = sf.bessel_j(0.5, x)
r = real(j)
i = imag(j)
`, { sampleCount: 32, rootSeed: 117 });
  const x = (await ctx.getMeasure('x')).samples;
  const r = (await ctx.getMeasure('r')).samples, im = (await ctx.getMeasure('i')).samples;
  for (let k = 0; k < x.length; k++) {
    const a = Math.abs(x[k]), half = Math.sqrt(2 / Math.PI / a) * Math.sin(a);
    close(r[k], x[k] < 0 ? 0 : half, 2e-14, `real ${k}`);
    close(im[k], x[k] < 0 ? half : 0, 2e-14, `imag ${k}`);
  }
  const zero = await value(SF + `a = [real(sf.bessel_j(0,0)), real(sf.bessel_j(1,0)),
    sf.bessel_y(-0.5,0), real(sf.bessel_i(0,0)), real(sf.bessel_i(1,0))]`, 'a');
  assert.deepEqual(Array.from(zero), [1, 0, 0, 1, 0]);
});

test('Bessel zero-argument limits and floating-point tails preserve their mathematical sign', async () => {
  const values = await value(SF + `a = [real(sf.bessel_j(-0.5,0)), real(sf.bessel_j(-1.5,0)),
    real(sf.bessel_i(-0.5,0)), real(sf.bessel_i(-1.5,0)), sf.bessel_y(0,0), sf.bessel_k(0,0),
    real(sf.bessel_i(0,1000)), sf.bessel_k(0,1000), real(sf.bessel_j(50,1e-10))]`, 'a');
  assert.deepEqual(values, [Infinity, -Infinity, Infinity, -Infinity, -Infinity, Infinity, Infinity, 0, 0]);
});

test('regularized functions and Gamma transports retain their support endpoint limits', async () => {
  const actual = await value(SF + `a = [sf.gammainc(2,0), sf.betainc(2,3,0), sf.betainc(2,3,1),
    sf.bessel_k(50,1e-10), real(sf.bessel_i(-3,0)),
    builtin_fromuniform(Gamma,record(shape=2.0,rate=1.0),0.0),
    builtin_fromuniform(Gamma,record(shape=2.0,rate=1.0),1.0),
    builtin_fromuniform(InverseGamma,record(shape=2.0,scale=1.0),0.0),
    builtin_fromuniform(InverseGamma,record(shape=2.0,scale=1.0),1.0),
    builtin_fromuniform(Gamma,record(shape=0.001,rate=1.0),0.1)]`, 'a');
  // K50(1e-10) exceeds the finite binary64 range. The tiny-shape lower
  // Gamma quantile is below its subnormal range; these are proper limits.
  assert.deepEqual(actual, [0, 0, 1, Infinity, 0, 0, Infinity, 0, Infinity, 0]);
});

test('Bessel backward recurrence retains absolute precision at oscillatory zeros', async () => {
  // SciPy jv at the exact binary64 arguments below. Relative error is
  // ill-conditioned at these zeros; the oscillatory amplitude is O(.1).
  const actual = await value(SF + `a = [real(sf.bessel_j(10,14.475500686554541)),
    real(sf.bessel_j(20,25.41714081407252)), real(sf.bessel_j(50,57.116899160119175)),
    real(sf.bessel_j(100,108.83616589840977))]`, 'a');
  const expected = [-5.4158894522974994e-17, 2.345359210039478e-16,
    -3.528998603162656e-16, -7.881769861961769e-16];
  expected.forEach((want, i) => assert.ok(Math.abs(actual[i] - want) < 1e-15, `zero ${i}: ${actual[i]}`));
});

test('incomplete gamma and beta preserve small upper tails through truncated probability laws', async () => {
  const { ctx } = makeMatCtx(`
a0 = totalmass(truncate(Gamma(0.000001,1.0),interval(0.1,inf)))
a1 = totalmass(truncate(Gamma(0.2,1.0),interval(0.3,inf)))
a2 = totalmass(truncate(Gamma(10000.0,1.0),interval(10300.0,inf)))
a3 = totalmass(truncate(Beta(20.0,30.0),interval(0.9,1)))
a4 = totalmass(truncate(Beta(2.0,3.0),interval(0.9999,1)))`, { sampleCount: 1 });
  const expected = [1.8229230253500977e-6, 0.18347320566634728,
    0.0014704948963856815, 2.7314997305471282e-18, 3.999699999998678e-12];
  for (let i = 0; i < expected.length; i++) {
    close((await ctx.getMeasure(`a${i}`)).samples[0], expected[i], 2e-12, `upper tail ${i}`);
  }
});

test('uniform Gamma expansion retains a representable far upper tail', async () => {
  // Independent scipy.special.gammaincc(1e7,1.01e7). This is far enough
  // from the mean to use the outer Temme coefficients, with Q still finite.
  const { ctx } = makeMatCtx(`q = totalmass(truncate(Gamma(10000000.0,1.0),interval(10100000.0,inf)))`,
    { sampleCount: 1 });
  close((await ctx.getMeasure('q')).samples[0], 2.455322949189099e-218, 2e-12, 'far upper tail');
});
