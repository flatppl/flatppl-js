'use strict';

// Independent mpmath 70-digit values, exact exponential/polynomial tails,
// and half-integer Bessel identities. Existing ordinary functions and their
// SciPy grid remain covered by special-functions.test.ts.
const { test } = require('node:test');
const assert = require('node:assert/strict');
const { ctxFor } = require('./_ctx-factory.ts');
const { makeMatCtx } = require('./_materialise-helpers.ts');
const sm = require('../standard-modules.ts');
const SF = 'sf=standard_module("special-functions","0.1")\n';

function close(actual: number, expected: number, rtol = 3e-12): void {
  assert.ok(Math.abs(actual - expected) <= rtol * Math.abs(expected) + 8 * Number.MIN_VALUE,
    `${actual} != ${expected}`);
}

async function values(expression: string): Promise<number[]> {
  const { ctx } = ctxFor(SF + `result=${expression}`, 1);
  const m = await ctx.getMeasure('result');
  return Array.from(m.samples ?? m.value?.data ?? m.value);
}

test('direct complements and log tails survive rounding and probability underflow', async () => {
  const got = await values(`[
    sf.gammaincc(a=1,x=40), sf.log_gammainc(2,1e-300), sf.log_gammaincc(2,1000),
    sf.gammaincc(0.00000001,1), sf.log_gammaincc(0.00000001,1),
    sf.betaincc(a=2,b=3,x=0.9999), sf.log_betainc(1000,2,0.001), sf.log_betaincc(2,1000,0.999),
    sf.log_gammainc(10000000,9800000), sf.log_gammaincc(10000000,10200000)]`);
  const expected = [Math.exp(-40), -1382.2442029769873, -993.0912452206848,
    2.1938393664027067e-9, -19.937612692722347, 3.999699999998678e-12,
    -6900.847523703155, -6900.847523703154, -2032.1393834049694, -1978.7932564033725];
  // The last two references integrate the normalized Gamma density at 70
  // digits around the tail endpoint; they do not use Temme's approximation.
  got.forEach((x, i) => close(x, expected[i]));
});

test('beta and its logarithm avoid products and differences of overflowing gamma values', async () => {
  const got = await values('[sf.beta(2,3),sf.logbeta(a=1000,b=2000),sf.logbeta(1e-12,2e-12)]');
  close(got[0], 1 / 12);
  close(got[1], -1911.8746142144516);
  close(got[2], Math.log(1.5e12));
});

test('tiny-shape log tails retain the correction to a probability of one', async () => {
  // B(a,2) gives P=x^a*(1+a*(1-x)) exactly. Gamma's leading lower
  // series is x^a/Gamma(a+1); later terms here are below binary64 precision.
  const got = await values(`[
    sf.betaincc(1e-20,2,0.01),sf.log_betainc(1e-20,2,0.01),sf.log_betaincc(1e-20,2,0.01),
    sf.log_gammainc(0.2,1e-300),sf.log_gammaincc(0.2,1e-300)]`);
  const coefficient = Math.log(0.01)+0.99;
  close(got[0],-1e-20*coefficient);
  close(got[1],1e-20*coefficient);
  close(got[2],Math.log(-1e-20*coefficient));
  close(got[3],-138.06973148963942);
  close(got[4],-1.0891244210583364e-60);
  for (const a of [0.009999,0.010001]) {
    const logP=a*Math.log(.2)+Math.log1p(a*.8);
    const joined=await values(`[sf.log_betainc(${a},2,.2),sf.betaincc(${a},2,.2)]`);
    close(joined[0],logP);
    close(joined[1],-Math.expm1(logP));
  }
});

test('scaled and log Bessel functions remain finite across the power-series and asymptotic joins', async () => {
  const got = await values(`[
    real(sf.bessel_i_scaled(0,1000)),sf.bessel_k_scaled(0,1000),
    sf.log_bessel_i(0,1000),sf.log_bessel_k(0,1000),
    real(sf.bessel_i_scaled(1000,1000000)),sf.log_bessel_i(1000,1000000),
    sf.bessel_k_scaled(1000,1000000),
    real(sf.bessel_i_scaled(63.999999,100)),real(sf.bessel_i_scaled(64,100)),
    real(sf.bessel_i_scaled(64.000001,100)),
    sf.bessel_k_scaled(0.5,1e-10),sf.log_bessel_k(50,1e-300),sf.log_bessel_i(0,1e-10)]`);
  const expected = [0.012617240455891257,0.03962832160075422,995.6273088898695,-1003.2282112244113,
    0.00024197070435489396,999991.6733061045,0.0020663648160767,
    8.737968619135429e-11,8.73796333175097e-11,8.737958044369636e-11,
    Math.sqrt(Math.PI / 2e-10),34717.306350704464,2.5e-21];
  got.forEach((x, i) => close(x, expected[i]));
});

test('scaled I preserves the complex principal branch and negative-order reflection', async () => {
  const got = await values(`[
    real(sf.bessel_i_scaled(0.5,-2)),imag(sf.bessel_i_scaled(v=0.5,z=-2)),
    real(sf.bessel_i_scaled(-0.5,2)),real(sf.bessel_i_scaled(1,-2))]`);
  assert.equal(got[0],0);
  close(got[1],(1-Math.exp(-4))/Math.sqrt(4*Math.PI));
  close(got[2],(1+Math.exp(-4))/Math.sqrt(4*Math.PI));
  close(got[3],-0.21526928924893765);
});

test('normal log CDF retains both the far lower tail and tiny upper correction', async () => {
  const got = await values('sf.log_ndtr.([-10000,-40,0,10,37])');
  const expected = [-50000010.12927891,-804.6084420137538,-Math.LN2,
    -7.619853024160525e-24,-5.725571222524577e-300];
  got.forEach((x, i) => close(x, expected[i]));
});

test('extended-real endpoint limits are retained by each companion family', async () => {
  const got = await values(`[
    sf.gammaincc(2,0),sf.log_gammainc(2,0),sf.log_gammaincc(2,0),
    sf.gammaincc(2,inf),sf.log_gammainc(2,inf),sf.log_gammaincc(2,inf),
    sf.betaincc(2,3,0),sf.log_betainc(2,3,0),sf.log_betaincc(2,3,0),
    sf.betaincc(2,3,1),sf.log_betainc(2,3,1),sf.log_betaincc(2,3,1),
    real(sf.bessel_i_scaled(0,0)),real(sf.bessel_i_scaled(1,0)),
    sf.log_bessel_i(0,0),sf.log_bessel_i(1,0),sf.bessel_k_scaled(0,0),sf.log_bessel_k(0,0),
    sf.log_ndtr(-inf),sf.log_ndtr(inf)]`);
  assert.deepEqual(got.map(x => x === 0 ? 0 : x), [1,-Infinity,0,0,0,-Infinity,
    1,-Infinity,0,0,0,-Infinity,1,0,0,-Infinity,Infinity,Infinity,-Infinity,0]);
});

test('all new callables evaluate at live inputs through aliases and named arguments', async () => {
  const { ctx } = makeMatCtx(SF + `
t ~ Normal(0,1)
x=exp(t)
p=invlogit(t)
f=sf.gammaincc
a=f(x=x,a=1)
b=sf.log_gammainc(1,x)
c=sf.log_gammaincc(1,x)
d=sf.betaincc(1,1,p)
e=sf.log_betainc(1,1,p)
f0=sf.log_betaincc(1,1,p)
g=sf.beta(1,x)
h=sf.logbeta(1,x)
i=real(sf.bessel_i_scaled(0.5,x))
j=sf.bessel_k_scaled(0.5,x)
k=sf.log_bessel_i(0.5,x)
l=sf.log_bessel_k(0.5,x)
n=sf.log_ndtr(t)
`, { sampleCount: 16, rootSeed: 117 });
  const t = (await ctx.getMeasure('t')).samples;
  const columns = await Promise.all(['a','b','c','d','e','f0','g','h','i','j','k','l','n']
    .map(async name => (await ctx.getMeasure(name)).samples));
  for (let r = 0; r < t.length; r++) {
    const x = Math.exp(t[r]), p = 1/(1+Math.exp(-t[r]));
    const logI = x - Math.log(2*Math.PI*x)/2 + Math.log1p(-Math.exp(-2*x));
    const expected = [Math.exp(-x),Math.log(-Math.expm1(-x)),-x,1-p,Math.log(p),Math.log1p(-p),
      1/x,-Math.log(x),-Math.expm1(-2*x)/Math.sqrt(2*Math.PI*x),Math.sqrt(Math.PI/(2*x)),
      logI,-x+Math.log(Math.PI/(2*x))/2];
    expected.forEach((v, c) => close(columns[c][r],v));
    // An independent Normal CDF identity, evaluated here away from its tail.
    close(Math.exp(columns[12][r]),0.5*sm.lookupStandardModule('special-functions','0.1')
      .bindings.get('erfc').impl(-t[r]/Math.SQRT2));
  }
});

test('loaded-module reexports retain named calls and scalar broadcasting', async () => {
  const { ctx } = makeMatCtx('m=load_module("functions.flatppl")\nresult=m.tail.(x=[1,2],a=1)', {
    sampleCount: 1, bundle: { sources: { 'functions.flatppl': SF+'tail=sf.log_gammaincc' } },
  });
  Array.from((await ctx.getMeasure('result')).samples as ArrayLike<number>)
    .forEach((x,i) => close(x,-(i+1)));
});

test('source finite differences match analytic derivatives of log tails and scaled Bessel functions', async () => {
  const source = (x: number) => `[
    sf.log_gammaincc(1,${x}),sf.log_betaincc(2,3,${x}/4),sf.logbeta(2,${x}),
    sf.log_bessel_i(0.5,${x}),sf.log_bessel_k(0.5,${x}),
    real(sf.bessel_i_scaled(0.5,${x})),sf.bessel_k_scaled(0.5,${x}),sf.log_ndtr(${x})]`;
  const x=2, step=1e-5, lo=await values(source(x-step)), hi=await values(source(x+step));
  const scaledI = -Math.expm1(-2*x)/Math.sqrt(2*Math.PI*x);
  const expected = [-1,-1.2,-1/x-1/(x+1),1/Math.tanh(x)-1/(2*x),-1-1/(2*x),
    scaledI*(2/Math.expm1(2*x)-1/(2*x)),-Math.sqrt(Math.PI/(2*x))/(2*x),
    0.05524786267898996];
  expected.forEach((v,i) => assert.ok(Math.abs((hi[i]-lo[i])/(2*step)-v)<2e-8));
});

test('invalid public domains fail without substituting a probability or scale', async () => {
  for (const expression of ['sf.gammaincc(-1,2)','sf.log_gammainc(1,-1)',
    'sf.log_gammaincc(inf,2)','sf.betaincc(1,2,2)','sf.log_betainc(0,1,0.5)',
    'sf.log_betaincc(1,-1,0.5)','sf.beta(-1,2)','sf.logbeta(1,inf)',
    'sf.log_bessel_i(-1,2)','sf.bessel_k_scaled(1,-1)','sf.log_bessel_k(1,-1)',
    'real(sf.bessel_i_scaled(1,inf))', 'sf.gammainc_grad_a(inf,0)',
    'sf.betainc_grad_a(0,1,1)', 'sf.betainc_grad_b(1,2,-0.5)']) await assert.rejects(values(expression));
});

test('gammainc_grad_a is dP/da: mpmath values on both sides of the series/fraction split', async () => {
  // mpmath.diff of the regularized lower incomplete gamma in a, at 70 digits.
  const points: Array<[number, number, number]> = [
    [0.5, 0.3, -0.7705703513753519], [2.5, 1.0, -0.1800996069540415],
    [2.5, 30.0, -3.320467967686098e-11], [10.0, 8.0, -0.11260572310818615],
    [30.0, 25.0, -0.049954877425834855], [0.1, 5.0, -0.0017539473155578874],
    [100.0, 90.0, -0.02461191684397991], [100.0, 130.0, -0.00081013002856229],
    [0.001, 0.5, -0.5603594001080031], [0.5, 1.01, -0.385782064451132],
    [15, 1e-17, -3.2030114632656225e-266],
    [100000, 99900, -0.0012006003180334229], [100000, 101000, -8.742674516500274e-6],
    // Integrate the gamma density times log(t)-psi(a), with t=a+sqrt(a)*u.
    [10000000, 10000000, -0.00012615662715231323],
  ];
  const got = await values(`[${points.map(([a, x]) => `sf.gammainc_grad_a(${a},${x})`).join(',')}]`);
  points.forEach(([, , expected], i) => close(got[i], expected, 1e-13));
  // P is constant in a at both endpoints.
  const ends = await values('[sf.gammainc_grad_a(2.5,0),sf.gammainc_grad_a(a=2.5,x=inf)]');
  assert.deepEqual(ends, [0, 0]);
});

test('erfcx_grad_x is d erfcx/dx: mpmath values on both sides of the switch at 4', async () => {
  // 2x exp(x^2) erfc(x) - 2/sqrt(pi) by mpmath at 60 digits.
  const points: Array<[number, number]> = [
    [0.4, -0.5917489388597034], [-1.0, -11.14633932862008], [-3.0, -97237.06150316462],
    [3.0, -0.05437226000717287], [4.0, -0.032383506095021455],
    [9.13739, -0.006639505282319455], [9.30199, -0.006410491581612071],
    [15.9, -0.00221856225942489], [16.0, -0.002191076697725772], [16.1, -0.002164097812989418],
    [50.0, -0.00022554056313532387], [10000.0, -5.641895750849127e-09],
  ];
  const got = await values(`[${points.map(([x]) => `sf.erfcx_grad_x(${x})`).join(',')}]`);
  points.forEach(([, expected], i) => close(got[i], expected, 2e-15 * (i < 3 ? 8 : 4)));
});

test('betainc_grad_a and betainc_grad_b are the shape slopes of I_x(a, b): mpmath values', async () => {
  // mpmath.diff of the regularized incomplete beta in each shape, at 60 digits.
  const points: Array<[number, number, number, number, number]> = [
    [2.0, 3.0, 0.4, -0.24086937608755657, 0.15634433641359877],
    [0.5, 0.5, 0.2, -0.6419756782692088, 0.3875637692754405],
    [10.0, 4.0, 0.7, -0.06883610855951901, 0.17050732273941857],
    [30.0, 20.0, 0.6, -0.04638767884524421, 0.06977511922457008],
    [0.3, 5.0, 0.9, -5.6211743537912525e-06, 2.746755452053408e-06],
    [5.0, 0.3, 0.1, -2.7467554520534112e-06, 5.62117435379126e-06],
    [100.0, 50.0, 0.65, -0.02131087059706776, 0.04113858141823063],
    [750, 0.2, 0.998, -7.027329511121969e-5, 0.15372803062198056],
    [1e-20, 2, 0.1, -1.4025850929940456, 5.474918116567916e-21],
    [1e-8, 5, 0.1, -0.5905600974124793, 1.374301884798733e-9],
  ];
  const calls = points.flatMap(([a, b, x]) =>
    [`sf.betainc_grad_a(${a},${b},${x})`, `sf.betainc_grad_b(a=${a},b=${b},x=${x})`]);
  const got = await values(`[${calls.join(',')}]`);
  points.forEach(([, , , da, db], i) => {
    close(got[2 * i], da, 1e-12);
    close(got[2 * i + 1], db, 1e-12);
  });
  // I_x(a,1) = x^a. Keep log(x) even when the digamma terms are large.
  const [slope] = await values('sf.betainc_grad_a(1000000,1,0.999998)');
  close(slope, 0.999998 ** 1000000 * Math.log(0.999998), 1e-12);
  // I is constant in both shapes at x = 0 and x = 1.
  assert.deepEqual(await values('[sf.betainc_grad_a(2,3,0),sf.betainc_grad_b(2,3,1)]'), [0, 0]);
});
