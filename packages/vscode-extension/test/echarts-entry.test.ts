// Guards echarts-entry.mts against drift: every echarts series `type: '...'`
// the viewer uses must have a matching chart registered in the entry's use([])
// list. A mismatch would make that chart silently no-op in the webview.
const test: typeof import('node:test') = require('node:test');
const assert: typeof import('node:assert/strict') = require('node:assert/strict');
const fs: typeof import('node:fs') = require('node:fs');
const path: typeof import('node:path') = require('node:path');

const VIEWER_SRC = path.join(__dirname, '..', '..', 'viewer', 'src');
const ENTRY = path.join(__dirname, '..', 'echarts-entry.mts');

// echarts series type -> the chart class that must be registered.
const SERIES_TO_CHART: Record<string, string> = {
  line: 'LineChart', lines: 'LinesChart', bar: 'BarChart', scatter: 'ScatterChart',
  heatmap: 'HeatmapChart', custom: 'CustomChart',
};

function walk(dir: string): string[] {
  return fs.readdirSync(dir, { withFileTypes: true }).flatMap((e) => {
    const p = path.join(dir, e.name);
    return e.isDirectory() ? walk(p) : [p];
  });
}

test('echarts-entry registers every series type the viewer uses', () => {
  const entry = fs.readFileSync(ENTRY, 'utf8');
  const used = new Set<string>();
  for (const f of walk(VIEWER_SRC).filter((f) => /\.([cm]?ts|[cm]?js)$/.test(f))) {
    const src = fs.readFileSync(f, 'utf8');
    for (const m of src.matchAll(/type:\s*['"](\w+)['"]/g)) {
      if (m[1] in SERIES_TO_CHART) used.add(m[1]);
    }
  }
  assert.ok(used.size > 0, 'expected to find echarts series types in viewer src');
  for (const series of used) {
    const chart = SERIES_TO_CHART[series];
    assert.ok(
      entry.includes(chart),
      `viewer uses series '${series}' but echarts-entry.mts does not register ${chart}`,
    );
  }
});
