// The notebook owns presentation. The model keeps its own namespace, and
// Arrow stores the original rows only on an explicit export with results.
import { linkedSource, baseSource, readNotebook, writeNotebook, type Notebook } from '@flatppl/notebook';
import { drawColumns } from '../../../viewer/src/run-folder.js';
import type { NotebookModel } from './notation.js';

type Analysis = typeof import('../analysis.js');
type Members = Record<string, Uint8Array>;
export type SavedResult = { measure: any; method: string; origin: any; stamps?: string[] };
export type OpenNotebook = { doc: Notebook; results: Map<string, SavedResult>; model: Uint8Array };
const encode = new TextEncoder();
const decode = new TextDecoder('utf-8', { fatal: true });

export function portableModel(model: NotebookModel): Members {
  const { path, bundleSources, bundleFiles, bundleResolutions } = model.context;
  return window.FlatPPLEngine.bundleFiles({
    sources: { ...bundleSources, [path]: model.source },
    files: bundleFiles || {},
    resolutions: bundleResolutions || {},
  }, { [path]: 'main.flatppl' });
}

export async function packNotebook(doc: Notebook, files: Members, results: Map<string, SavedResult>, api: Analysis) {
  files['notebook.flatnb'] = encode.encode(writeNotebook({ ...doc, source: 'main.flatppl' }));
  const runs = [];
  for (const [id, { measure, method, origin, stamps }] of results) {
    const { target } = doc.runs[id];
    const file: string = 'runs/' + (runs.length + 1) + '.arrow';
    const { columns, rows, metadata, layout, diagnostics } = drawColumns(measure, target, file, true);
    files[file] = api.tableToIPC(api.tableFromArrays(columns), 'stream');
    const { settings, seed, commit, provenance } = origin;
    runs.push({ file, id, target, method, settings, seed, commit, stamps, producer: 'flatppl-js',
      provenance: provenance ?? api.localProvenance(settings.backend),
      result: { rows, metadata, layout, diagnostics, logTotalmass: measure.logTotalmass } });
  }
  // These digests check archive integrity only. Opening a snapshot never
  // makes it an automatic cache hit for a different source or execution.
  const sha256: Record<string, string> = {};
  for (const [name, data] of Object.entries(files)) sha256[name] = await api.digest(data);
  files['runs.json'] = encode.encode(JSON.stringify({ runs, sha256 }, (_, v) =>
    ArrayBuffer.isView(v) ? Array.from(v as any) : v, 2));
  return window.FlatPPLEngine.writeArchive(files, { compression: 'deflate' });
}

export async function unpackNotebook(file: File, api: Analysis): Promise<OpenNotebook> {
  const engine = window.FlatPPLEngine;
  const archive = await engine.readArchive(new Uint8Array(await file.arrayBuffer()), { id: file.name });
  try {
    const { runs, sha256 } = JSON.parse(decode.decode(await archive.read('runs.json')));
    const members: Members = Object.create(null);
    for (const [name, entry] of Object.entries(archive.entries) as [string, any][]) {
      if (entry.symlink) throw Error('A notebook cannot contain symbolic links.');
      if (entry.directory || name === 'runs.json') continue;
      const bytes = await archive.read(name);
      if (await api.digest(bytes) !== sha256[name]) throw Error('Changed notebook file ' + name + '.');
      members[name] = bytes;
    }
    if (Object.keys(members).length !== Object.keys(sha256).length) throw Error('Missing notebook member.');
    const doc = readNotebook(decode.decode(members['notebook.flatnb']));
    if (doc.source !== 'main.flatppl') throw Error('Expected main.flatppl in the notebook bundle.');
    delete members['notebook.flatnb'];
    const results = new Map<string, SavedResult>();
    for (const run of runs) {
      const id = run.id ?? run.target;
      if (!Object.hasOwn(doc.runs, id) || doc.runs[id].target !== run.target || results.has(id) || typeof run.method !== 'string' ||
          !/^runs\/[1-9]\d*\.arrow$/.test(run.file) || !members[run.file])
        throw Error('Invalid notebook result.');
      const measure = api.readMeasure(members[run.file], run);
      results.set(id, { measure, method: run.method, origin: measure.origin, stamps: run.stamps });
      delete members[run.file];
    }
    // Mount a fresh model only. Notebook metadata and posterior samples
    // must not become model inputs or travel with a subsequent model share.
    return { doc, results, model: await engine.writeArchive(members, { compression: 'deflate' }) };
  } finally { await archive.close(); }
}

export function isNotebook(name: string) {
  return /\.flatnb(?: \(\d+\))?(?:\.zip)?$/i.test(name);
}

export async function openNotebook(files: File[], load: () => Promise<Analysis>): Promise<OpenNotebook> {
  const [book, other] = files.filter(f => isNotebook(f.name));
  if (!book || other) throw Error('Select one notebook.');
  const engine = window.FlatPPLEngine;
  if (files.reduce((sum, f) => sum + f.size, 0) > engine.DEFAULT_LIMITS.maxArchiveBytes)
    throw Error('Notebook exceeds the archive size limit.');
  if (/\.zip$/i.test(book.name)) {
    if (files.length > 1) throw Error('Open the notebook bundle on its own.');
    return unpackNotebook(book, await load());
  }
  const doc = readNotebook(decode.decode(await book.arrayBuffer()));
  if (doc.source === null && doc.cells.model?.kind === 'code' && !doc.layout.includes('model'))
    doc.cells.model.base = true;
  const link = linkedSource(doc, book.name);
  const source = link && files.find(f => f.name === link.split('/').pop());
  if (link && !source) throw Error('Select ' + book.name + ' and ' + link + ' together.');
  if (files.length !== (source ? 2 : 1)) throw Error('Select only the notebook and its linked source.');
  const text = baseSource(doc, source ? decode.decode(await source.arrayBuffer()) : undefined);
  if (engine.sourceDependencies(text).length)
    throw Error('The model uses other files. Open a notebook ZIP that includes those dependencies.');
  const model = await engine.writeArchive({ 'main.flatppl': encode.encode(text) }, { compression: 'deflate' });
  return { doc, results: new Map(), model };
}
