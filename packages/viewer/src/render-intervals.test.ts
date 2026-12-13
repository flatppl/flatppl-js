// @ts-nocheck
import { createRequire, registerHooks } from 'node:module';
import { test } from 'node:test';
import assert from 'node:assert/strict';

registerHooks({ resolve(specifier, context, next) {
  return next(specifier.endsWith('.js') && context.parentURL?.includes('/viewer/src/')
    ? specifier.slice(0, -3) + '.ts' : specifier, context);
} });
const { valueScales, axisRange } = await import('./plot-axes.ts');
const { defaultVectorDisplay, renderVectorIntervals, vectorFields, vectorPlotData, vectorSummaries } = await import('./render-intervals.ts');
const { predictiveField } = await import('./render-ppc.ts');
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
  const [lo, hi] = moments.bands[0].values[0];
  assert.ok(Math.abs(hi - 2 * Math.sqrt(50 / 3)) < 1e-14);
  assert.equal(lo, -hi);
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
  ], { ...defaultVectorDisplay, style: 'band', percent: 50 });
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

test('axis bounds use model units on both sides of zero and ignore invalid log padding', () => {
  const x = axisRange({ scale: 'log', max: 100 }, -1, 200, [Float64Array.of(-1, 0, 0.11, 12)]);
  assert.ok(Math.abs(x.min + 1) < 1e-12);
  assert.equal(x.max, 2);
  assert.equal(x.inverse(x.max), 100);
  assert.ok(x.edge(0) < x.min);
  assert.throws(() => axisRange({ scale: 'log' }, -5, 0, [[-3, 0]]), /No positive values/);
  const y = axisRange({ scale: 'symlog', min: -3, max: 3 }, -10, 5, []);
  assert.equal(y.min, -y.max);
  assert.equal(y.inverse(y.min), -3);
  assert.equal(y.forward(0), 0);
});

test('custom quantiles form nested, possibly asymmetric bands and a centre line', () => {
  const summaries = vectorSummaries({ dims: [1], samples: Float64Array.of(20, 0, 10) });
  const result = vectorPlotData(summaries, { ...defaultVectorDisplay, median: false,
    quantiles: [0, 0.1, 0.3, 0.8, 1] }, 'blue', 'black');
  assert.deepEqual(result.bands.map(b => b.values[0]), [[0, 20], [2, 16]]);
  assert.deepEqual(result.lines.map(l => l.values[0]), [6]);
});

test('predictive checks keep one weight per replicate and compare matching observed statistics', () => {
  const values = { observed: [2, 4], yRep: { samples: Float64Array.of(0, 4, 10, 12, 4, 4) } };
  const weights = Float64Array.of(0, Math.log(3), -Infinity);
  const field = predictiveField(values, 3, weights);
  assert.deepEqual(field.byIndex().map(s => s.mean), [7.5, 10]);
  assert.deepEqual(field.byIndex().map(s => s.median), [10, 12], 'counts stay on the support');
  assert.deepEqual(field.statistic('mean'), { logWeights: weights, samples: Float64Array.of(2, 11, 4), observed: 3 });
  assert.deepEqual(field.statistic('sd'), { logWeights: weights, samples: Float64Array.of(2, 1, 0), observed: 1 });
  assert.throws(() => predictiveField(values, 2), /different lengths/);
});

test('short vectors show independent intervals and retain observed values outside the selected band', () => {
  let chart;
  globalThis.document = { body: {} };
  globalThis.getComputedStyle = () => ({ color: 'black' });
  globalThis.echarts = { init: () => ({ setOption: option => { chart = option; } }) };
  const summaries = vectorSummaries({ dims: [2], samples: Float64Array.of(0, -4, 4, 0, 8, 4) });
  renderVectorIntervals({}, { replaceChildren() {} }, [{ name: 'y', summaries }],
    { ...defaultVectorDisplay, quantiles: [0.25, 0.5, 0.75] }, [-50, 0]);
  assert.deepEqual(chart.series.find(s => s.name === 'Q0.25–Q0.75').data, [[0, 2], [0, 6], null, [1, -2], [1, 2], null]);
  assert.deepEqual(chart.series.find(s => s.name === 'Observed').data, [[0, -50], [1, 0]]);
  assert.match(chart.tooltip.formatter([{ axisValue: '1' }]), /y\[1\].*Observed  -50/);
  assert.equal(chart.series.find(s => s.name === 'Median').lineStyle.width, 0);
  renderVectorIntervals({}, { replaceChildren() {} }, [{ name: 'y', summaries }],
    { ...defaultVectorDisplay, xAxis: { scale: 'log', min: 1, max: 10 },
      yAxis: { scale: 'symlog', min: -50, max: 50 } }, [-50, 0]);
  assert.deepEqual([chart.xAxis.min, chart.xAxis.max], [0, 1]);
  assert.deepEqual(chart.xAxis.axisTick.customValues, [0, Math.log10(2)]);
  assert.equal(chart.yAxis.min, -Math.log1p(50));
  assert.deepEqual(chart.series.find(s => s.name === 'Observed').data, [[0, -Math.log1p(50)], [Math.log10(2), 0]]);
  assert.match(chart.tooltip.formatter([{ axisValue: Math.log10(2) }]), /y\[2\].*Observed  0/);
});
