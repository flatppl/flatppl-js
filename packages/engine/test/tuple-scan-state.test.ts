const test = require('node:test');
const assert = require('node:assert/strict');
const { makeMatCtx } = require('./_materialise-helpers.ts');

// §04 "Folds and scans" gives the accumulator the type of `init`, and §03 keeps a
// tuple out of an array. A tuple accumulator therefore yields a tuple of sequences,
// one per item, as `broadcast` returns a tuple-returning callable's results
// componentwise (§04).
function handLoop(xs: number[], a: number): [number[], number[]] {
  let u = 0, v = 1;
  const us: number[] = [], vs: number[] = [];
  for (const x of xs) {
    u = u + x * a;
    v = v * 2;
    us.push(u);
    vs.push(v);
  }
  return [us, vs];
}

test('a tuple accumulator scans to a tuple of sequences', async () => {
  const xs = [0.5, -1.25, 2.0];
  const a = 0.75;
  const { ctx } = makeMatCtx(`
    a = ${a}
    s = scan((acc, item, ctx) -> (get(acc, 1) + item * get(ctx, 1), get(acc, 2) * get(ctx, 2)), (0.0, 1.0), [${xs.join(', ')}], (a, 2.0))
    u2 = get(get(s, 1), 2)
    v3 = get(get(s, 2), 3)
    total = sum(get(s, 1)) + sum(get(s, 2))
  `, { sampleCount: 1 });
  const [us, vs] = handLoop(xs, a);
  const close = (name: string, actual: number, expected: number) =>
    assert.ok(Math.abs(actual - expected) < 1e-12, `${name}: ${actual} vs ${expected}`);
  close('u2', (await ctx.getMeasure('u2')).samples[0], us[1]);
  close('v3', (await ctx.getMeasure('v3')).samples[0], vs[2]);
  const total = us.reduce((s, x) => s + x, 0) + vs.reduce((s, x) => s + x, 0);
  close('total', (await ctx.getMeasure('total')).samples[0], total);
});

test('nested tuple and record items collect item by item', async () => {
  const xs = [1.5, -0.5, 2.0];
  const { ctx } = makeMatCtx(`
    s = scan((acc, item) -> ((get(get(acc, 1), 1) + item, record(m = get(get(acc, 1), 2).m * item)), get(acc, 2) - item), ((0.0, record(m = 1.0)), 3.0), [${xs.join(', ')}])
    first = get(get(get(s, 1), 1), 3)
    product = get(get(s, 1), 2).m[2]
    last = get(get(s, 2), 3)
  `, { sampleCount: 1 });
  let total = 0, product = 1, rest = 3;
  const totals: number[] = [], products: number[] = [], rests: number[] = [];
  for (const x of xs) {
    total += x; product *= x; rest -= x;
    totals.push(total); products.push(product); rests.push(rest);
  }
  const close = (name: string, actual: number, expected: number) =>
    assert.ok(Math.abs(actual - expected) < 1e-12, `${name}: ${actual} vs ${expected}`);
  close('first', (await ctx.getMeasure('first')).samples[0], totals[2]);
  close('product', (await ctx.getMeasure('product')).samples[0], products[1]);
  close('last', (await ctx.getMeasure('last')).samples[0], rests[2]);
});
