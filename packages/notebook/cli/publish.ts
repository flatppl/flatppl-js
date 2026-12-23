import init, { TypstCompilerBuilder } from '@myriaddreamin/typst-ts-web-compiler';
import compiler from 'typst-wasm';
import mono from 'fonts/DejaVuSansMono.ttf';
import regular from 'fonts/LibertinusSerif-Regular.otf';
import bold from 'fonts/LibertinusSerif-Bold.otf';
import italic from 'fonts/LibertinusSerif-Italic.otf';
import math from 'fonts/NewCMMath-Regular.otf';
import layout from '../../web/src/notebook/notebook-paper.typ';
import { paper } from '../../web/src/notebook/notebook-paper.ts';
import { histograms } from '../../web/src/notebook/histograms.ts';
import { listScalarAxes } from '../../viewer/src/util.ts';
import { sampleSeries } from '../../viewer/src/comparison-stats.ts';
import { plotWeights } from '../../viewer/src/render-overview.ts';
import { liveText, statistic, type Notebook } from '../src/document.ts';
import { api, engine } from './runtime.ts';

declare const LOGO: string;
export function describe(measure: any, target: string) {
  const axes = listScalarAxes(measure);
  const weights = plotWeights(measure.logWeights);
  const stats = axes.map((a) => {
    const title = a.label || target;
    return {
      title,
      count: a.samples.length,
      series: sampleSeries(a.samples, weights, title, 'linear'),
      histogram: '',
      discrete: false,
    };
  });
  histograms(axes, stats);
  return stats;
}
type Stats = ReturnType<typeof describe>;
const decimal = (n: number) => String(+n.toPrecision(6));
function view(stats: Stats, plot: boolean, levels: number[]) {
  const header = ['Quantity', ...(plot ? ['Distribution'] : ['Mean', 'SD', ...levels.map((q) => 'Q' + q)])];
  return {
    kind: 'table',
    rows: [
      header.map((text) => ({ text })),
      ...stats.map((s) => [
        { text: s.title },
        ...(plot
          ? [
              {
                svg: s.histogram
                  .replace('<svg ', '<svg xmlns="http://www.w3.org/2000/svg" ')
                  .replaceAll('<rect ', '<rect fill="#16806c" ')
                  .replaceAll('<path ', '<path stroke="#162b2a" ')
                  .replaceAll('<text ', '<text text-anchor="middle" font-size="10" '),
              },
            ]
          : [s.series.mean, s.series.sd, ...levels.map((q) => s.series.q(q))].map((n) => ({
              text: decimal(n),
            }))),
      ]),
    ],
  };
}
export function documentRows(doc: Notebook, model: any, runs: Map<string, Stats>, warnings: string[]) {
  const { source, opts, compiled, owners } = model;
  const { bindings, doc: introduction } = JSON.parse(
    api.render_math(
      JSON.stringify({
        source,
        path: opts.path,
        bundle: opts.bundle.sources,
        resolutions: opts.bundle.resolutions,
        formats: ['typst'],
        document: true,
      })
    )
  );
  const values = engine.orchestrator.buildDerivations(compiled.linkedBindings, {
    moduleRegistry: compiled.linkedModuleRegistry,
  });
  const rows: any[] = [];
  function equation(binding: any) {
    if (!binding) return;
    rows.push({ kind: 'cell', label: '', math: binding.typst, raw: binding.name, output: [] });
    for (const [id, run] of Object.entries(doc.runs)) {
      if (run.target !== binding.name || !runs.has(id) || (run.variant ?? 'baseline') !== model.variant)
        continue;
      const stats = runs.get(id)!;
      rows.push({ kind: 'view', output: [view(stats, false, run.quantiles)] });
    }
  }
  const lines = source.split('\n');
  const replaced = doc.variants?.[model.variant]?.overrides ?? {};
  for (const id of doc.layout) {
    const cell = doc.cells[id];
    if (cell.kind === 'binding') {
      if (!Object.hasOwn(replaced, cell.binding)) equation(bindings.find((b: any) => b.name === cell.binding));
    } else if (cell.kind === 'source') {
      const line = lines[cell.line - 1]?.trim();
      if (cell.line === 1 && introduction?.title) rows.push({ kind: 'title', text: introduction.title });
      if (line?.startsWith('#') || line?.startsWith('%')) {
        const text = line.replace(/^[#%]+\s*/, '');
        if (text) rows.push({ kind: 'prose', text });
      }
    } else if (cell.kind === 'code') {
      for (const binding of bindings) {
        const line = compiled.bindings.get(binding.name)?.node?.loc.start.line;
        if (owners.get(line) === id) equation(binding);
      }
    } else if ('lines' in cell) {
      const { text, missing } = liveText(cell.lines, (key) => {
        const [run, ...parts] = key.split('.');
        if (!parts.length) return values.fixedValues.get(key);
        const stat = parts.pop()!;
        const series = runs.get(run)?.find((s) => s.title === parts.join('.'))?.series;
        return series && statistic(stat, series);
      });
      if (missing.length) warnings.push('Missing ' + missing.join(', '));
      rows.push({ kind: cell.kind === 'typst' ? 'typst' : 'prose', text });
    } else {
      const stats = runs
        .get(cell.run)
        ?.filter((s) => !cell.quantities.length || cell.quantities.includes(s.title));
      if (!stats?.length) {
        warnings.push('Missing data for ' + id);
        rows.push({ kind: 'note', text: '[missing result]' });
      } else
        rows.push({
          kind: 'view',
          output: [view(stats, cell.kind === 'plot', cell.quantiles ?? [0.05, 0.5, 0.95])],
        });
    }
  }
  return rows;
}

export async function publish(file: string, rows: any[], warnings: string[], format: string) {
  const notes = warnings.map((warning) => ({ warning }));
  const source = paper(
    { file, rows: [...rows, ...notes] },
    '#let mark = ' + JSON.stringify(LOGO) + '\n' + layout
  );
  if (format === 'typst') return source;
  await init({ module_or_path: compiler });
  const builder = new TypstCompilerBuilder();
  builder.set_dummy_access_model();
  for (const font of [regular, bold, italic, math, mono]) await builder.add_raw_font(font);
  const compilerApi = await builder.build();
  compilerApi.add_source('/notebook.typ', source);
  const { result, diagnostics } = compilerApi.compile('/notebook.typ', undefined, 'pdf', 1);
  if (!result)
    throw Error(diagnostics?.find((d: any) => d.severity === 'error')?.message ?? 'Cannot typeset notebook.');
  return result;
}
