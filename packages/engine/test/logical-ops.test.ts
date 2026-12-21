'use strict';

// Logical operators (spec §05):
//   FlatPPL/FlatPPJ — `&&`, `||`, `!`        lower to land/lor/lnot
//   FlatPPY         — `and`, `or`, `not`     lower to land/lor/lnot
// Precedence:
//   FlatPPL/FlatPPJ — `!` is Unary  → binds tighter than Comparison
//   FlatPPY         — `not` is above Comparison (Python rule)

const { test } = require('node:test');
const assert = require('node:assert/strict');

const { processSource } = require('../index.ts');
const { makeMatCtx } = require('./_materialise-helpers.ts');

test('scalar comparisons read the numeric result of a matrix reduction on either side', async () => {
  for (const [condition, expected] of [
    ['det(eye(2)) > 0.0', 1], ['0.0 < det(eye(2))', 1],
    ['det(eye(2)) >= 1.0', 1], ['1.0 <= det(eye(2))', 1],
    ['det(eye(2)) > det(2.0 .* eye(2))', 0], ['det(eye(2)) < det(2.0 .* eye(2))', 1],
  ] as const) {
    const { ctx } = makeMatCtx(`s = ifelse(${condition},1.0,0.0)`, { sampleCount: 1 });
    assert.equal((await ctx.getMeasure('s')).value.data[0], expected, condition);
  }
});

test('fixed matrix reductions supply numbers to scalar functions', async () => {
  for (const reduction of ['det', 'trace']) {
    // Both the determinant and the trace of 2I in dimension two are four.
    const defs = `x = ${reduction}(2.0 .* eye(2))\nz = ${reduction}(0.0 .* eye(2))\n`;
    for (const [expr, expected] of [
      ['pow(x,2.0)', 16], ['atan2(x,x)', Math.PI / 4], ['min(5.0,x)', 4],
      ['gamma(x)', 6], ['loggamma(x)', Math.log(6)],
      ['logaddexp(x,x)', 4 + Math.LN2], ['invlogit(x)', 1 / (1 + Math.exp(-4))],
      ['isfinite(x)', 1], ['isinf(x)', 0], ['iszero(z)', 1], ['integer(x)', 4],
      ['iszero(logabsdet(eye(2)))', 1],
    ] as const) {
      const { ctx } = makeMatCtx(defs + 's = ' + expr, { sampleCount: 1 });
      const actual = (await ctx.getMeasure('s')).value.data[0];
      assert.ok(Math.abs(actual - expected) <= 4 * Number.EPSILON * expected,
        `${reduction}: ${expr} gave ${actual}, expected ${expected}`);
    }
  }
});

test('scalar calls retain both parts of a complex matrix reduction', async () => {
  const defs = 'C = rowstack([[complex(1.0,1.0),0.0],[0.0,1.0]])\n';
  // det(C) = trace(C) - 1 = 1+i. Use the real and imaginary parts
  // of tanh(1+i), tan(1+i) and the principal acosh(1+i).
  const d = Math.cosh(2) + Math.cos(2);
  const x = Math.sinh(2) / d, y = Math.sin(2) / d;
  for (const [expr, re, im] of [
    ['isinf(det(C))', 0], ['isfinite(det(C))', 1], ['isfinite(trace(C))', 1],
    ['tanh(det(C))', x, y], ['tan(det(C))', y, x],
    ['acosh(det(C))', Math.acosh((Math.sqrt(5)+1)/2), Math.acos((Math.sqrt(5)-1)/2)],
  ] as const) {
    const { ctx } = makeMatCtx(defs + 's = ' + expr, { sampleCount: 1 });
    const v = (await ctx.getMeasure('s')).value;
    assert.ok(Math.abs(v.data[0] - re) <= 4 * Number.EPSILON * re, expr);
    if (im !== undefined) assert.ok(Math.abs(v.im[0] - im) <= 4 * Number.EPSILON * im, expr);
  }
});

function parseRHS(src: any, opts: any) {
  const r = processSource(src, opts);
  // These snippets reference bare identifiers (a, b, c) just to keep
  // them short — filter the resulting "Undefined variable" diagnostics
  // regardless of severity, since these tests check parsing, not name
  // resolution.
  const errors = r.diagnostics.filter((d: any) => !/Undefined variable/.test(d.message));
  assert.deepEqual(errors, [], 'expected no parse errors, got: '
    + JSON.stringify(errors));
  return r.bindings.get('x').node.value;
}

// ---------------------------------------------------------------------
// FlatPPL: && / || / !
// ---------------------------------------------------------------------

test('logical: FlatPPL `a && b` → land(a, b)', () => {
  const v = parseRHS('x = a && b', { variant: 'flatppl' });
  assert.equal(v.type, 'CallExpr');
  assert.equal(v.callee.name, 'land');
  assert.equal(v.args.length, 2);
  assert.equal(v.args[0].name, 'a');
  assert.equal(v.args[1].name, 'b');
});

test('logical: FlatPPL `a || b` → lor(a, b)', () => {
  const v = parseRHS('x = a || b', { variant: 'flatppl' });
  assert.equal(v.callee.name, 'lor');
});

test('logical: FlatPPL `!a` → lnot(a)', () => {
  const v = parseRHS('x = !a', { variant: 'flatppl' });
  assert.equal(v.callee.name, 'lnot');
  assert.equal(v.args.length, 1);
  assert.equal(v.args[0].name, 'a');
});

test('logical: FlatPPL `!!a` → lnot(lnot(a))', () => {
  const v = parseRHS('x = !!a', { variant: 'flatppl' });
  assert.equal(v.callee.name, 'lnot');
  assert.equal(v.args[0].callee.name, 'lnot');
  assert.equal(v.args[0].args[0].name, 'a');
});

test('logical: FlatPPL `!a < b` parses as `(!a) < b`', () => {
  // ! is Unary → binds tighter than Comparison.
  const v = parseRHS('x = !a < b', { variant: 'flatppl' });
  assert.equal(v.type, 'BinaryExpr');
  assert.equal(v.op, '<');
  assert.equal(v.left.type, 'CallExpr');
  assert.equal(v.left.callee.name, 'lnot');
});

test('logical: FlatPPL `a || b && c` — && binds tighter than ||', () => {
  // a || (b && c) — Or → And → Comparison
  const v = parseRHS('x = a || b && c', { variant: 'flatppl' });
  assert.equal(v.callee.name, 'lor');
  assert.equal(v.args[0].name, 'a');
  assert.equal(v.args[1].type, 'CallExpr');
  assert.equal(v.args[1].callee.name, 'land');
});

test('logical: FlatPPL `a && b && c` is left-associative', () => {
  // (a && b) && c
  const v = parseRHS('x = a && b && c', { variant: 'flatppl' });
  assert.equal(v.callee.name, 'land');
  assert.equal(v.args[0].type, 'CallExpr');
  assert.equal(v.args[0].callee.name, 'land');
  assert.equal(v.args[0].args[0].name, 'a');
  assert.equal(v.args[0].args[1].name, 'b');
  assert.equal(v.args[1].name, 'c');
});
