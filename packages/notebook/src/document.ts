// The source and its reading order are independent. Changing a notebook's
// layout must never reorder definitions or alter comments in the model.
export type Cell = { kind: 'binding'; binding: string } | { kind: 'source'; line: number };
export interface Recipe {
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
  cells: Record<string, Cell | { kind: 'code'; lines: string[] }>;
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
  for (const cell of Object.values(doc.cells)) if (cell.kind === 'code') parts.push(cell.lines.join('\n'));
  return parts.join('\n');
}

function strings(value: unknown): value is string[] {
  return Array.isArray(value) && value.every(v => typeof v === 'string');
}
function record(value: unknown) {
  return value !== null && typeof value === 'object' && !Array.isArray(value);
}

export function readNotebook(text: string): Notebook {
  const doc: Notebook = JSON.parse(text);
  if (doc?.format !== 'flatnb' || doc.version !== 1 || doc.language !== 'flatppl')
    throw Error('Unsupported FlatPPL notebook format or version.');
  if (doc.source != null && (typeof doc.source !== 'string' || !/\.flatppl$/i.test(doc.source)
      || /^(?:\/|\w+:)|\\/.test(doc.source))) throw Error('Expected a relative FlatPPL source path.');
  if (!record(doc.cells) || !strings(doc.layout) || new Set(doc.layout).size !== doc.layout.length)
    throw Error('Invalid notebook layout.');
  for (const [id, cell] of Object.entries(doc.cells)) {
    if (!id || !cell || !(cell.kind === 'code' && strings(cell.lines) ||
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
  for (const run of Object.values(doc.runs)) {
    if (!run || typeof run.target !== 'string' || !run.target || targets.has(run.target) ||
        typeof run.sampler !== 'string' || !record(run.settings) ||
        !['summary', 'table', 'diagnostics'].includes(run.view) ||
        !strings(run.summary) || !strings(run.table) || !strings(run.generated) ||
        !Array.isArray(run.quantiles) || !run.quantiles.length ||
        !run.quantiles.every(q => Number.isFinite(q) && q >= 0 && q <= 1))
      throw Error('Invalid notebook run.');
    targets.add(run.target);
  }
  return doc;
}

export function writeNotebook(doc: Notebook) {
  return JSON.stringify(doc, null, 2) + '\n';
}
