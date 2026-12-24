import { parseInput } from './inputs.ts';

// The source and its reading order are independent. Changing a notebook's
// layout must never reorder definitions or alter comments in the model.
export type Cell = { kind: 'binding'; binding: string } | { kind: 'source'; line: number };
export type Code = { kind: 'code'; lines: string[]; variant?: string; base?: boolean };
export type TextCell = { kind: 'typst' | 'markdown'; lines: string[] };
export type View = { kind: 'plot' | 'table'; run: string; quantities: string[]; beside?: boolean; quantiles?: number[] };
export type Extra = Code | TextCell | View;
export interface Variant {
  overrides: Record<string, string>;
}
export interface Recipe {
  variant?: string;
  target: string;
  sampler: string;
  settings: Record<string, unknown>;
  view: 'summary' | 'table' | 'diagnostics';
  summary: string[];
  table: string[];
  quantiles: number[];
  generated: string[];
}

export interface Notebook {
  format: 'flatnb';
  version: 1;
  language: 'flatppl';
  /** Omit for a same-stem model. Standalone notebooks carry their own code. */
  source?: string | null;
  cells: Record<string, Cell | Extra>;
  variants?: Record<string, Variant>;
  activeVariant?: string;
  inputPresets?: Record<string, Record<string, unknown>>;
  inputPreset?: string;
  layout: string[];
  runs: Record<string, Recipe>;
}

export function createNotebook(): Notebook {
  return { format: 'flatnb', version: 1, language: 'flatppl', cells: {}, layout: [], runs: {} };
}

export function linkedSource(doc: Notebook, filename: string) {
  return doc.source === undefined ? filename.replace(/\.flatnb$/i, '.flatppl') : doc.source;
}

export function modelText(doc: Notebook, linked?: string): string {
  if (doc.source !== null && linked === undefined) throw Error('Select the linked FlatPPL source alongside the notebook.');
  const parts = linked === undefined ? [] : [linked];
  for (const cell of Object.values(doc.cells)) if (cell.kind === 'code' && !cell.variant) parts.push(cell.lines.join('\n'));
  return parts.join('\n');
}

export function baseSource(doc: Notebook, linked?: string) {
  if (doc.source !== null && linked === undefined) throw Error('Select the linked FlatPPL source alongside the notebook.');
  return linked ?? Object.values(doc.cells).filter((c): c is Code => c.kind === 'code' && !!c.base)
    .map(c => c.lines.join('\n')).join('\n');
}

function strings(value: unknown): value is string[] {
  return Array.isArray(value) && value.every(v => typeof v === 'string');
}
function record(value: unknown) {
  return value !== null && typeof value === 'object' && !Array.isArray(value) && !(JSON as any).isRawJSON?.(value);
}

function levels(values: unknown): values is number[] {
  return Array.isArray(values) && values.length > 0 && values.every(v => Number.isFinite(v) && v >= 0 && v <= 1);
}
export function readNotebook(text: string): Notebook {
  const doc: Notebook = JSON.parse(text);
  if (doc?.format !== 'flatnb' || doc.version !== 1 || doc.language !== 'flatppl')
    throw Error('Unsupported FlatPPL notebook format or version.');
  if (doc.source != null && (typeof doc.source !== 'string' || !/\.flatppl$/i.test(doc.source)
      || /^(?:\/|\w+:)|\\/.test(doc.source))) throw Error('Expected a relative FlatPPL source path.');
  if (!record(doc.cells) || !strings(doc.layout) || new Set(doc.layout).size !== doc.layout.length)
    throw Error('Invalid notebook layout.');
  if (doc.variants !== undefined && !record(doc.variants)) throw Error('Invalid notebook variants.');
  const known = (name?: string) => name === undefined || name === 'baseline' ||
    (typeof name === 'string' && Object.hasOwn(doc.variants ?? {}, name));
  if (!known(doc.activeVariant)) throw Error('Unknown active variant.');
  if (doc.inputPresets !== undefined) doc.inputPresets = parseInput(text).inputPresets;
  if (doc.inputPresets !== undefined && (!record(doc.inputPresets) || !Object.values(doc.inputPresets).every(record)))
    throw Error('Invalid notebook input presets.');
  if (doc.inputPreset !== undefined && !Object.hasOwn(doc.inputPresets ?? {}, doc.inputPreset))
    throw Error('Missing input preset.');
  for (const [name, variant] of Object.entries(doc.variants ?? {})) {
    if (!name || name === 'baseline' || !record(variant) || !record(variant.overrides)) throw Error('Invalid variant ' + name + '.');
    for (const [binding, id] of Object.entries(variant.overrides)) {
      const cell = doc.cells[id];
      if (!binding || typeof id !== 'string' || cell?.kind !== 'code' || cell.variant !== name)
        throw Error('Invalid override for ' + binding + ' in ' + name + '.');
    }
  }
  let base = false;
  for (const [id, cell] of Object.entries(doc.cells)) {
    if (cell?.kind === 'code' && cell.base) {
      if (base || cell.base !== true || doc.source !== null || cell.variant) throw Error('Invalid notebook base source.');
      base = true;
    }
    if (!id || !cell || !(cell.kind === 'code' && strings(cell.lines) && known(cell.variant) ||
      (cell.kind === 'typst' || cell.kind === 'markdown') && strings(cell.lines) ||
      (cell.kind === 'plot' || cell.kind === 'table') && typeof cell.run === 'string' && cell.run &&
        strings(cell.quantities) && (cell.quantiles === undefined || levels(cell.quantiles)) &&
        (cell.beside === undefined || typeof cell.beside === 'boolean') ||
      cell.kind === 'binding' && typeof cell.binding === 'string' && cell.binding ||
      cell.kind === 'source' && Number.isSafeInteger(cell.line) && cell.line > 0))
      throw Error('Invalid notebook cell ' + id + '.');
  }
  for (const id of doc.layout) {
    if (!Object.hasOwn(doc.cells, id)) throw Error('Unknown notebook cell ' + id + '.');
  }
  if (doc.runs === undefined) doc.runs = {};
  if (!record(doc.runs)) throw Error('Invalid notebook runs.');
  const targets = new Set<string>();
  for (const [id, run] of Object.entries(doc.runs)) {
    if (!id || !run || !known(run.variant)) throw Error('Invalid notebook run.');
    const key = JSON.stringify([run.variant ?? 'baseline', run.target]);
    run.view ??= 'summary';
    run.summary ??= ['mean', 'sd', 'quantiles'];
    run.table ??= ['mean', 'sd', 'quantiles'];
    run.generated ??= [];
    run.quantiles ??= [0.05, 0.5, 0.95];
    if (typeof run.target !== 'string' || !run.target || targets.has(key) ||
        typeof run.sampler !== 'string' || !record(run.settings) ||
        !['summary', 'table', 'diagnostics'].includes(run.view) ||
        !strings(run.summary) || !strings(run.table) || !strings(run.generated) ||
        !levels(run.quantiles))
      throw Error('Invalid notebook run.');
    targets.add(key);
  }
  return doc;
}

export function writeNotebook(doc: Notebook) {
  return JSON.stringify(doc, null, 2) + '\n';
}

export { liveText, liveValue, statistic } from './prose.ts';
export { compose, runName } from './compose.ts';
export { graphIdentity, stable } from './identity.ts';
export { parseInput };
export { bindInputs } from './inputs.ts';
