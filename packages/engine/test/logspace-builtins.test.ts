'use strict';
// §07 log1mexp, softplus and logaddexp at the edges of their domains, against
// mpmath values at 60 digits rounded to f64.
const { test } = require('node:test');
const assert = require('node:assert/strict');
const { ctxFor } = require('./_ctx-factory.ts');

// [function, FlatPPL argument literals, exact value rounded to f64]
const ORACLE: [string, string[], number][] = [
  ['log1mexp', ['0.0'], -Infinity],
  ['log1mexp', ['-inf'], 0.0],
  ['log1mexp', ['-0.6931471805599453'], -0.6931471805599453],
  ['log1mexp', ['-0.6931471805599454'], -0.6931471805599452],
  ['log1mexp', ['-0.6931471805599452'], -0.6931471805599454],
  ['log1mexp', ['-1e-300'], -690.7755278982137],
  ['log1mexp', ['-1e-20'], -46.051701859880914],
  ['log1mexp', ['-1e-08'], -18.420680748952364],
  ['log1mexp', ['-1.0'], -0.4586751453870819],
  ['log1mexp', ['-40.0'], -4.248354255291589e-18],
  ['log1mexp', ['-800.0'], 0.0],
  ['log1mexp', ['0.0 / 0.0'], NaN],
  ['log1mexp', ['0.5'], NaN],
  ['softplus', ['inf'], Infinity],
  ['softplus', ['-inf'], 0.0],
  ['softplus', ['800.0'], 800.0],
  ['softplus', ['-800.0'], 0.0],
  ['softplus', ['40.0'], 40.0],
  ['softplus', ['-40.0'], 4.248354255291589e-18],
  ['softplus', ['1e-300'], 0.6931471805599453],
  ['softplus', ['-1e-300'], 0.6931471805599453],
  ['softplus', ['0.0'], 0.6931471805599453],
  ['softplus', ['1.0'], 1.3132616875182228],
  ['softplus', ['0.0 / 0.0'], NaN],
  ['logaddexp', ['0.0', '0.0'], 0.6931471805599453],
  ['logaddexp', ['1.0', '1.0'], 1.6931471805599454],
  ['logaddexp', ['inf', 'inf'], Infinity],
  ['logaddexp', ['-inf', '-inf'], -Infinity],
  ['logaddexp', ['inf', '-inf'], Infinity],
  ['logaddexp', ['-inf', 'inf'], Infinity],
  ['logaddexp', ['inf', '1.0'], Infinity],
  ['logaddexp', ['-inf', '2.0'], 2.0],
  ['logaddexp', ['2.0', '-inf'], 2.0],
  ['logaddexp', ['800.0', '800.0'], 800.6931471805599],
  ['logaddexp', ['-800.0', '-800.0'], -799.3068528194401],
  ['logaddexp', ['800.0', '-800.0'], 800.0],
  ['logaddexp', ['1.0', '50.0'], 50.0],
  ['logaddexp', ['-745.0', '-745.0'], -744.3068528194401],
  ['logaddexp', ['3.0', '3.000000000000001'], 3.693147180559946],
  ['logaddexp', ['0.0 / 0.0', '1.0'], NaN],
  ['logaddexp', ['1.0', '0.0 / 0.0'], NaN],
];

function close(got: number, exact: number): boolean {
  if (Number.isNaN(exact)) return Number.isNaN(got);
  if (!Number.isFinite(exact)) return got === exact;
  return Math.abs(got - exact) <= 4 * Number.EPSILON * Math.max(1, Math.abs(exact));
}

test('log-space builtins match the oracle at every edge', async () => {
  const lines = ORACLE.map(([f, args], i) => `v${i} = ${f}(${args.join(', ')})`);
  const { ctx } = ctxFor(lines.join('\n') + '\n', 1);
  for (let i = 0; i < ORACLE.length; i++) {
    const [f, args, exact] = ORACLE[i];
    const got = (await ctx.getMeasure(`v${i}`)).samples[0];
    assert.ok(close(got, exact), `${f}(${args.join(', ')}) = ${got}, oracle ${exact}`);
  }
});

test('log-space builtins broadcast elementwise', async () => {
  const { ctx } = ctxFor(`
x = [-800.0, -1.0, -1.0e-20]
u = log1mexp.(x)
s = softplus.([-40.0, 0.0, 800.0])
l = logaddexp.([0.0, -inf, 800.0], [0.0, 2.0, -800.0])
`, 1);
  const u = (await ctx.getMeasure('u')).samples;
  const s = (await ctx.getMeasure('s')).samples;
  const l = (await ctx.getMeasure('l')).samples;
  const want = (rows: number[], got: ArrayLike<number>) =>
    rows.forEach((exact, i) => assert.ok(close(got[i], exact), `${got[i]} vs ${exact}`));
  want([0, -0.4586751453870819, -46.051701859880914], u);
  want([4.248354255291589e-18, 0.6931471805599453, 800.0], s);
  want([0.6931471805599453, 2.0, 800.0], l);
});
