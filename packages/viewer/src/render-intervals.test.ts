// @ts-nocheck
import { createRequire, registerHooks } from 'node:module';
import { test } from 'node:test';
import assert from 'node:assert/strict';

registerHooks({ resolve(specifier, context, next) {
  return next(specifier.endsWith('.js') && context.parentURL?.includes('/viewer/src/')
    ? specifier.slice(0, -3) + '.ts' : specifier, context);
} });
const { defaultVectorDisplay, renderVectorIntervals, valueScales, vectorFields, vectorPlotData, vectorSummaries } = await import('./render-intervals.ts');
globalThis.FlatPPLEngine = { histogram: createRequire(import.meta.url)('../../engine/histogram.ts') };

test('intervals retain the vector index and the joint posterior weights', async () => {
  const vector = { dims: [2], samples: Float64Array.of(-5, 10, 0, 20, 5, 30) };
  const summaries = vectorSummaries(vector);
  const plot = (settings) => vectorPlotData(summaries, { ...defaultVectorDisplay, ...settings }, 'blue', 'black');
  assert.deepEqual(plot({}).lines.map(l => [l.name, l.values]), [['Median', [0, 20]]]);
  assert.deepEqual(plot({}).bands[0].values, [[-4.5, 4.5], [11, 29]]);
  assert.deepEqual(plot({ percent: 50 }).bands[0].values, [[-2.5, 2.5], [15, 25]]);
  assert.deepEqual(plot({ percent: 100 }).bands[0].values, [[-5, 5], [10, 30]]);
  const moments = plot({ median: false, mean: true, interval: false, deviation: true, multiplier: 2 });
  assert.deepEqual(moments.lines.map(l => [l.name, l.values]), [['Mean', [0, 20]]]);
  assert.deepEqual(moments.bands[0].values[0], [-2 * Math.sqrt(50 / 3), 2 * Math.sqrt(50 / 3)]);
  const record = { fields: { sub: { fields: { curve: vector } }, matrix: { ...vector, dims: [2, 1] } },
    logWeights: Float64Array.of(-Infinity, 0, -Infinity) };
  const fields = vectorFields(record, 'posterior');
  assert.deepEqual([...fields.keys()], ['sub.curve']);
  const weighted = vectorSummaries(await fields.get('sub.curve')());
  assert.deepEqual(weighted.map(s => [s.median, s.mean, s.sd]), [[0, 0, 0], [20, 20, 0]]);
  const unequal = vectorSummaries({ dims: [1], samples: Float64Array.of(0, 4), logWeights: Float64Array.of(0, Math.log(3)) })[0];
  assert.ok(Math.abs(unequal.mean - 3) < 1e-14);
  assert.ok(Math.abs(unequal.sd - Math.sqrt(3)) < 1e-14);
  assert.deepEqual([...vectorFields(vector, 'effects').keys()], ['effects']);
});

test('an undefined entry leaves a gap only at that index', () => {
  const samples = Float64Array.of(1, NaN, 1, 2);
  const summaries = vectorSummaries({ dims: [2], samples });
  assert.equal(summaries[0].median, 1);
  assert.equal(summaries[1], null);
});

test('sampled curves have separate bands and fixed curves share their index axis', () => {
  let chart;
  globalThis.document = { body: {} };
  globalThis.getComputedStyle = () => ({ color: 'black' });
  globalThis.echarts = { init: () => ({ setOption: option => { chart = option; } }) };
  const ctx = { TYPE_STYLE: { draw: { color: 'blue' } } };
  const summaries = vectorSummaries({ dims: [2], samples: Float64Array.of(1, 2, 3, 4) });
  const host = { replaceChildren() {} };
  renderVectorIntervals(ctx, host, [
    { name: 'first', summaries },
    { name: 'second', summaries },
    { name: 'one_point', summaries: summaries.slice(0, 1) },
    { name: 'reference', values: [2, 3, 4] },
  ], { ...defaultVectorDisplay, percent: 50 });
  assert.deepEqual(chart.xAxis.data, [1, 2, 3]);
  const stacked = chart.series.filter(series => series.stack);
  assert.deepEqual(stacked.map(series => series.stack), [
    'first · 50% pointwise interval', 'first · 50% pointwise interval',
    'second · 50% pointwise interval', 'second · 50% pointwise interval',
  ]);
  assert.deepEqual(chart.series.find(series => series.name === 'one_point · 50% pointwise interval').data,
    [[0, 1.5], [0, 2.5]]);
  const reference = chart.series.filter(series => series.name === 'reference');
  assert.equal(reference.length, 1);
  assert.equal(reference[0].lineStyle.type, 'dashed');
  assert.deepEqual(reference[0].data, [2, 3, 4]);
  assert.equal(chart.tooltip.formatter([{ axisValue: '3' }]), 'Index 3<br>reference  4');
});

test('axis scales round trip in the units of the model', () => {
  for (const [key, values] of Object.entries({ identity: [-3, 0, 4], log: [0.01, 10, 1000],
    sqrt: [0, 0.1, 16], symlog: [-10, 0, 100], logit: [0.01, 0.5, 0.9] })) {
    const scale = valueScales[key];
    for (const x of values) assert.ok(Math.abs(scale.inverse(scale.forward(x)) - x) <= 1e-12);
  }
  assert.equal(Number.isFinite(valueScales.log.forward(0)), false);
  assert.equal(Number.isFinite(valueScales.sqrt.forward(-1)), false);
  assert.equal(Number.isFinite(valueScales.logit.forward(1)), false);
});
