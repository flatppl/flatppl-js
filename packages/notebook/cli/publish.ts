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
import type { Ctx } from '../../viewer/src/types';
import { sampleSeries } from '../../viewer/src/comparison-stats.ts';
import { isDiscrete, plotWeights } from '../../viewer/src/render-overview.ts';
import { liveText, liveValue, type Notebook } from '../src/document.ts';
import { sourceNotes } from '../src/prose.ts';
import { api } from './runtime.ts';

declare const LOGO: string;
export function describe(measure: any, target: string, model: any) {
  const axes = listScalarAxes(measure);
  const weights = plotWeights(measure.logWeights);
  const context = { currentPlotBindingName: target, derivationsState: model.state } as Ctx;
  const stats = axes.map((a) => {
    const title = !a.label ? target : a.label.startsWith('[') ? target + a.label : a.label;
    const discrete = isDiscrete(context, a);
    return {
      title,
      count: a.samples.length,
      series: sampleSeries(a.samples, weights, title, discrete ? 'discrete' : 'linear'),
      histogram: '',
      discrete,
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
// Check and export must resolve the same visible cells, even when only some
// of the requested columns are still present in a run.
export function validateReferences(
  doc: Notebook, fixedValues: Map<string, any>, runs: Map<string, Stats>, warnings: string[]
) {
  const before = warnings.length;
  const prose = new Map<string, string>();
  const views = new Map<string, Stats>();
  for (const id of doc.layout) {
    const cell = doc.cells[id];
    if (cell.kind === 'typst' || cell.kind === 'markdown') {
      const { text, missing } = liveText(cell.lines, key => liveValue(key, fixedValues, name => runs.get(name)));
      if (missing.length) warnings.push('Missing ' + missing.join(', ') + ' in ' + id);
      prose.set(id, text);
    } else if (cell.kind === 'plot' || cell.kind === 'table') {
      const stats = runs.get(cell.run);
      if (!stats?.length) {
        warnings.push('Missing data for ' + id);
        continue;
      }
      const missing = cell.quantities.filter(name => !stats.some(s => s.title === name));
      if (missing.length) warnings.push('Missing ' + missing.join(', ') + ' in ' + id);
      views.set(id, cell.quantities.length ? stats.filter(s => cell.quantities.includes(s.title)) : stats);
    }
  }
  return { complete: warnings.length === before, prose, views };
}

export function documentRows(
  doc: Notebook, model: any, runs: Map<string, Stats>, refs: ReturnType<typeof validateReferences>
) {
  const { displaySource: source, opts, compiled, owners } = model;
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
  const notes = sourceNotes(source);
  function note(line: number) {
    let text = notes.get(line);
    if (!text) return;
    if (introduction?.title && text.split('\n')[0].trim() === '# ' + introduction.title) {
      rows.push({ kind: 'title', text: introduction.title });
      text = text.split('\n').slice(1).join('\n').trim();
    }
    if (text) rows.push({ kind: 'prose', text });
  }
  const definitions = new Map<number, any[]>();
  for (const binding of bindings) {
    const line = compiled.bindings.get(binding.name)?.node?.loc.start.line;
    if (!owners.has(line)) continue;
    if (!definitions.has(line)) definitions.set(line, []);
    definitions.get(line)!.push(binding);
  }
  const replaced = doc.variants?.[model.variant]?.overrides ?? {};
  for (const id of doc.layout) {
    const cell = doc.cells[id];
    if (cell.kind === 'binding') {
      if (!Object.hasOwn(replaced, cell.binding)) equation(bindings.find((b: any) => b.name === cell.binding));
    } else if (cell.kind === 'source') {
      note(cell.line - 1);
    } else if (cell.kind === 'code') {
      for (const [line, owner] of owners) {
        if (owner !== id) continue;
        note(line);
        for (const binding of definitions.get(line) ?? []) equation(binding);
      }
    } else if ('lines' in cell) {
      rows.push({ kind: cell.kind === 'typst' ? 'typst' : 'prose', text: refs.prose.get(id) });
    } else {
      const stats = refs.views.get(id);
      if (!stats?.length) {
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
