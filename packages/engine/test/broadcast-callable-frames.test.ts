'use strict';

const { test } = require('node:test');
const assert = require('node:assert/strict');
const { makeMatCtx } = require('./_materialise-helpers.ts');

// Each loop rebinds its inputs. Repeated pure expressions may share work
// within one iteration, but must never reuse the previous iteration's value.
const cases = [
  {
    name: 'reduce',
    source: `
f = (a, b) -> max(a + b, a + b)
g = x -> reduce(f, [x, 2.0, 3.0])
`,
    operand: '[1.0, 2.0]',
    expected: [6, 7],
  },
  {
    name: 'scan',
    // scan(f, x, [1, 2, 3]) with f(a, b) = 2(a + b) gives [2x+2, 4x+8, 8x+22], so sum = 14x + 32.
    source: `
f = (a, b) -> (a + b) + (a + b)
g = x -> sum(scan(f, x, [1.0, 2.0, 3.0]))
`,
    operand: '[0.0, 1.0]',
    expected: [32, 46],
  },
  {
    name: 'filter',
    source: `
f = x -> (x + 1.0) > (x + 1.0) / 2.0
g = y -> lengthof(filter(f, [-2.0, y, 2.0]))
`,
    operand: '[0.0, 1.0]',
    expected: [2, 2],
  },
];

// A named operand has a static type, which lets a reducing head fuse into an aggregate.
for (const { name, source, operand, expected } of cases) {
  for (const [form, tail] of [['an inline', `result = broadcast(g, ${operand})`],
    ['a named', `v = ${operand}\nresult = broadcast(g, v)`]]) {
    test(`broadcast keeps ${name} iterations in distinct frames with ${form} operand`, async () => {
      const { ctx } = makeMatCtx(source + tail + '\n');
      const result = await ctx.getMeasure('result');
      assert.deepEqual(Array.from(result.value.data), expected);
    });
  }
}

