// @ts-nocheck — fake documents stand in for the web host and the VS Code webview.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import * as echarts from 'echarts';
import { DARK_CHROME, LIGHT_CHROME, graphChrome, sequentialRampOf,
  DARK_PALETTE, LIGHT_PALETTE, applyPalette, divergingRamp, paletteFor, plotColor, themedColor, themedRamp } from './palette.ts';
import { updateChartTheme } from './chart-theme.ts';

function host(theme, classes = []) {
  const props = {};
  return {
    props,
    documentElement: { dataset: theme ? { theme } : {}, style: { setProperty: (k, v) => { props[k] = v; } } },
    body: { classList: { contains: (name) => classes.includes(name) } },
  };
}

test('the dark palette keeps its values', () => {
  assert.deepEqual(DARK_PALETTE, {
    phaseStochastic: '#B39DDB', phaseParametric: '#4DD0E1', phaseFixed: '#90A4AE',
    measure: '#42A5F5', kernel: '#26A69A', fn: '#66BB6A',
    likelihood: '#EF9A9A', bayesupdate: '#FFAB91', module: '#80CBC4',
    table: '#A1887F', unknown: '#BDBDBD', drawEdge: '#7E57C2',
    fixedInk: '#90A4AE',
  });
});

test('the two palettes have the same keys and share no colour', () => {
  assert.deepEqual(Object.keys(LIGHT_PALETTE), Object.keys(DARK_PALETTE));
  // Dark plots a fixed value in its node colour, so that one pair is equal.
  assert.equal(DARK_PALETTE.fixedInk, DARK_PALETTE.phaseFixed);
  const { fixedInk, ...dark } = DARK_PALETTE;
  const all = [...Object.values(dark), ...Object.values(LIGHT_PALETTE)].map((c) => c.toLowerCase());
  assert.equal(new Set(all).size, all.length);
});

test('a plot of a fixed value has visible ink in both themes, and the ramp for signed values follows the theme', () => {
  const doc = host('light');
  const ctx = {};
  applyPalette(ctx, doc);
  assert.equal(ctx.PALETTE.phaseFixed, '#F4F1F6');
  assert.equal(plotColor(ctx, '#90A4AE'), '#8D87A0');
  assert.equal(plotColor(ctx, ctx.PALETTE.phaseFixed), '#8D87A0');
  assert.equal(plotColor(ctx, '#B39DDB'), '#F5A9B8');
  assert.deepEqual(divergingRamp(ctx), ['#1783C4', '#5BCEFA', '#faf8f9', '#F5A9B8', '#D6457E']);
  assert.deepEqual(themedRamp(ctx, ['#3b6ad6', '#f4f4f4', '#d6543b']), ['#1783C4', '#5BCEFA', '#faf8f9', '#F5A9B8', '#D6457E']);
  assert.deepEqual(themedRamp(ctx, ['#c6dbef', '#08306b']), ['#c6dbef', '#08306b']);

  doc.documentElement.dataset.theme = 'dark';
  applyPalette(ctx, doc);
  assert.equal(plotColor(ctx, '#8D87A0'), '#90A4AE');
  assert.equal(plotColor(ctx, '#F4F1F6'), '#90A4AE');
  assert.deepEqual(divergingRamp(ctx), ['#3b6ad6', '#f4f4f4', '#d6543b']);
  assert.deepEqual(themedRamp(ctx, ['#1783C4', '#5BCEFA', '#faf8f9', '#F5A9B8', '#D6457E']), ['#3b6ad6', '#f4f4f4', '#d6543b']);
});

test('only a host that names a light theme gets the light palette', () => {
  assert.equal(paletteFor(host('light')), LIGHT_PALETTE);
  assert.equal(paletteFor(host(null, ['vscode-light'])), LIGHT_PALETTE);
  assert.equal(paletteFor(host(null, ['vscode-high-contrast', 'vscode-high-contrast-light'])), LIGHT_PALETTE);
  assert.equal(paletteFor(host('dark')), DARK_PALETTE);
  assert.equal(paletteFor(host(null, ['vscode-dark'])), DARK_PALETTE);
  assert.equal(paletteFor(host(null, ['vscode-high-contrast'])), DARK_PALETTE);
  assert.equal(paletteFor(host(null)), DARK_PALETTE);
});

test('a theme change swaps the palette, the type colours and the phase properties, both ways', () => {
  const doc = host('dark');
  const ctx = {};
  assert.equal(applyPalette(ctx, doc), true);
  ctx.TYPE_STYLE = { draw: { color: ctx.PALETTE.phaseStochastic }, lawof: { color: ctx.PALETTE.measure } };
  assert.equal(applyPalette(ctx, doc), false);
  assert.equal(doc.props['--phase-stochastic'], '#B39DDB');

  doc.documentElement.dataset.theme = 'light';
  assert.equal(applyPalette(ctx, doc), true);
  assert.equal(ctx.PALETTE, LIGHT_PALETTE);
  assert.deepEqual(ctx.PHASE_COLORS, { stochastic: '#F5A9B8', parametric: '#5BCEFA', fixed: '#F4F1F6' });
  assert.equal(ctx.DRAW_EDGE_COLOR, '#B0245F');
  assert.deepEqual(ctx.TYPE_STYLE, { draw: { color: '#F5A9B8' }, lawof: { color: '#4FA3DD' } });
  assert.equal(doc.props['--phase-parametric'], '#5BCEFA');
  // A colour built under the old theme maps to the new one. Other colours stay.
  assert.equal(themedColor(ctx, '#b39ddb'), '#F5A9B8');
  assert.equal(themedColor(ctx, '#F5A9B8'), '#F5A9B8');
  assert.equal(themedColor(ctx, '#123456'), '#123456');

  doc.documentElement.dataset.theme = 'dark';
  assert.equal(applyPalette(ctx, doc), true);
  assert.deepEqual(ctx.TYPE_STYLE, { draw: { color: '#B39DDB' }, lawof: { color: '#42A5F5' } });
  assert.equal(themedColor(ctx, '#F5A9B8'), '#B39DDB');
});

test('a mounted chart follows the palette without losing data, and draws custom items again', (t) => {
  const chart = echarts.init(null, null, { renderer: 'svg', ssr: true, width: 400, height: 300 });
  t.after(() => chart.dispose());
  const ctx = {};
  const doc = host('dark');
  applyPalette(ctx, doc);
  const built = ctx.PALETTE.phaseStochastic;
  const fills = [];
  chart.setOption({
    animation: false, xAxis: {}, yAxis: {},
    series: [
      { id: 'curve', type: 'line', data: [[0, 1], [1, 3]], lineStyle: { color: built }, itemStyle: { color: built }, areaStyle: { color: built } },
      { id: 'other', type: 'line', data: [[0, 2], [1, 1]], lineStyle: { color: '#123456' } },
      { id: 'bars', type: 'custom', data: [[0, 1]], renderItem: (_p, api) => {
        fills.push(themedColor(ctx, built));
        const at = api.coord([0, 1]);
        return { type: 'rect', shape: { x: at[0], y: at[1], width: 5, height: 5 }, style: { fill: themedColor(ctx, built) } };
      } },
    ],
  });
  doc.documentElement.dataset.theme = 'light';
  applyPalette(ctx, doc);
  fills.length = 0;
  updateChartTheme(chart, '#333', '#fff', (color) => themedColor(ctx, color));
  const series = chart.getOption().series;
  assert.equal(series[0].lineStyle.color, '#F5A9B8');
  assert.equal(series[0].itemStyle.color, '#F5A9B8');
  assert.equal(series[0].areaStyle.color, '#F5A9B8');
  assert.deepEqual(series[0].data, [[0, 1], [1, 3]]);
  assert.equal(series[1].lineStyle.color, '#123456');
  assert.deepEqual(fills.slice(-1), ['#F5A9B8']);
});

test('graph state colours and the ramp for unsigned values follow the theme, and dark keeps its values', () => {
  assert.deepEqual(DARK_CHROME, {
    boundary: '#FFD600', unsupported: '#FF8A65', error: '#E57373', target: '#1565C0', selected: '#2196F3',
    edge: '#999', callEdge: '#bbb', nodeInk: '#1a1a1a', nodeBorder: '#888', observed: '',
  });
  const doc = host('dark');
  const ctx = {};
  applyPalette(ctx, doc);
  assert.equal(graphChrome(ctx), DARK_CHROME);
  assert.deepEqual(sequentialRampOf(ctx.PALETTE), ['#1a1d2e', '#4b6aa8', '#a8c4e8']);
  doc.documentElement.dataset.theme = 'light';
  applyPalette(ctx, doc);
  assert.equal(graphChrome(ctx), LIGHT_CHROME);
  assert.deepEqual(themedRamp(ctx, ['#1a1d2e', '#4b6aa8', '#a8c4e8']), ['#f4f1f6', '#8FD3F4', '#1783C4']);
});

test('the light label ink has contrast 4.5 or more on every light fill', () => {
  const lum = (hex) => {
    const c = [1, 3, 5].map((i) => parseInt(hex.slice(i, i + 2), 16) / 255)
      .map((v) => (v <= 0.03928 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4));
    return 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2];
  };
  const ink = lum(LIGHT_CHROME.nodeInk);
  for (const [key, fill] of Object.entries(LIGHT_PALETTE)) {
    if (key === 'drawEdge' || key === 'fixedInk') continue;
    assert.ok((lum(fill) + 0.05) / (ink + 0.05) >= 4.5, key);
  }
});
