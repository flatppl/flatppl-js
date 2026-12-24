// The notebook owns presentation. The model keeps its own namespace, and
// The notebook stores the original draws only on an explicit export with results.
import { linkedSource, baseSource, compose, graphIdentity, readNotebook, writeNotebook, type Notebook } from '@flatppl/notebook';
import { drawColumns, unpackRun } from '../../../viewer/src/run-folder.js';
import type { NotebookModel } from './notation.js';
import type { BundleContext } from '../../../viewer/src/bundle-context.js';

type Analysis = typeof import('../analysis.js');
type Members = Record<string, Uint8Array>;
export type SavedResult = { measure: any; method: string; origin: any; stamps: string[]; differentBuild?: boolean; attached?: boolean };
export type OpenNotebook = { doc: Notebook; results: Map<string, SavedResult>; model: Uint8Array };
const encode = new TextEncoder();
const decode = new TextDecoder('utf-8', { fatal: true });

function differentBuild(local: ReturnType<Analysis['localProvenance']>, producer: any) {
  return !local.numerics || local.numerics !== producer?.numerics || !local.runtime ||
    local.runtime.name !== producer?.runtime?.name || local.runtime.version !== producer?.runtime?.version;
}

// Resolve only the inputs in the archive. A label, cache key or sampler
// setting alone cannot establish that these draws fit the open model.
export async function readAttachment(bytes: Uint8Array, name: string, exchange: Analysis, api: any) {
  const run = await exchange.decodeAnalysis(bytes, name);
  const [item, other] = run.snapshot.models;
  // Python can leave the role as auto. Both callers require a matching
  // posterior in the active model before they accept the rows.
  if (other || !item.measure || item.role === 'prior' || item.measure.priorRun)
    throw Error('Choose a single posterior run with saved draws.');
  const { models: [saved] } = await unpackRun(run);
  const identity = graphIdentity(api, window.FlatPPLEngine, saved.source, saved.opts, [item.name]);
  const { measure, method } = item;
  const { origin } = measure;
  return {
    name: item.name, stamp: JSON.stringify(identity), measure, method, origin,
    differentBuild: differentBuild(exchange.localProvenance(method), origin.provenance),
  };
}

// Keep only the posterior fields. The notebook computes its own projections
// from these draws, even if the file carries a column with the same name.
export function attachDraws(run: Awaited<ReturnType<typeof readAttachment>>, stamp: string, domain: any): SavedResult {
  if (stamp !== run.stamp) throw Error('The saved posterior or its input data differ from this notebook.');
  function check(m: any, t: any): boolean {
    if (!m) return false;
    if (m.imag || m.im) throw Error('Complex draws cannot be summarised in the notebook.');
    if (t?.kind === 'record') return m.fields && Object.keys(t.fields).every(k =>
      Object.hasOwn(m.fields, k) && check(m.fields[k], t.fields[k]));
    if (t?.kind === 'tuple') return m.elems?.length === t.elems.length &&
      t.elems.every((type: any, i: number) => check(m.elems[i], type));
    if (t?.kind === 'array') return m.shape === 'array' && (t.rank == null || m.dims.length === t.rank) &&
      (!t.shape || t.shape.every((n: unknown, i: number) => !Number.isInteger(n) || n === m.dims[i]));
    if (t?.kind === 'scalar') return m.shape === 'scalar';
    return true;
  }
  if (!check(run.measure, domain)) throw Error('Saved draw fields or shapes differ from the posterior.');
  const measure = domain?.fields ? {
    ...run.measure, fields: Object.fromEntries(Object.keys(domain.fields).map(k => [k, run.measure.fields[k]])),
  } : run.measure;
  return { measure, method: run.method, origin: run.origin, stamps: [stamp], differentBuild: run.differentBuild, attached: true };
}

// The editor follows loads in the model file only. Resolve notebook cells
// against the same mounted path, including variants that are not on screen.
export async function cellDependencies(path: string, doc: Notebook, drafts: Record<string, string>,
    resolve?: (source: string) => Promise<any>): Promise<BundleContext> {
  const resolver = window.FlatPPLWebResolver;
  let context: BundleContext = {};
  if (!resolve && !Object.values(doc.cells).some(c => c.kind === 'code' && !c.base)) return context;
  const base = drafts[path] ?? decode.decode(await resolver.readBytes(path, drafts));
  for (const variant of ['baseline', ...Object.keys(doc.variants ?? {})]) {
    const { source } = compose(doc, base, variant, window.FlatPPLEngine);
    const edges = context.bundleResolutions?.[context.path ?? ''];
    const loads: { kind: 'data' | 'modules'; source: string | null }[] = window.FlatPPLEngine.sourceDependencies(source);
    if (!loads.some(dep => dep.source && !edges?.[dep.kind][dep.source])) continue;
    const graph = resolve ? await resolve(source) : await resolver.resolveBundle(path, source, { drafts });
    context = withCells({
      path: graph.primaryPath, bundleSources: graph.sources,
      bundleFiles: graph.files, bundleResolutions: graph.resolutions,
    }, context);
  }
  return context;
}

export function withCells(base: BundleContext, extra?: BundleContext): BundleContext {
  if (!extra || !base.path) return base;
  const edges = extra.bundleResolutions?.[base.path];
  if (!edges) return base;
  const primary = base.bundleResolutions?.[base.path];
  return {
    ...base,
    bundleFiles: { ...extra.bundleFiles, ...base.bundleFiles },
    bundleSources: { ...extra.bundleSources, ...base.bundleSources },
    bundleResolutions: { ...extra.bundleResolutions, ...base.bundleResolutions, [base.path]: {
      modules: { ...edges.modules, ...primary?.modules }, data: { ...edges.data, ...primary?.data },
    } },
  };
}

function portableModel(model: NotebookModel, doc: Notebook): Members {
  const engine = window.FlatPPLEngine;
  const { path, bundleSources, bundleFiles, bundleResolutions } = model.context;
  const sources = { ...bundleSources };
  const resolutions = { ...bundleResolutions };
  const members: Record<string, string> = Object.create(null);
  const shared = new Map<string, { spec: string; resolved: string }>();
  // A shared load can read different filenames via an overridden alias.
  // Keep those paths verbatim so the engine leaves the alias in the call.
  function retain(spec: string, resolved: string, kind: string) {
    if (/^(?:runs(?:\/|$)|runs\.json$|notebook\.flatnb$)/.test(spec) ||
        spec.split('/').some(part => !part || part === '.' || part === '..') ||
        (kind === 'modules' && /\.zip$/i.test(spec)) || (members[resolved] && members[resolved] !== spec))
      throw Error('Cannot preserve the variant-dependent path "' + spec + '" in a notebook ZIP.');
    members[resolved] = spec;
  }
  // Pack all variants together so shared loads get the same destination.
  // Parse each in its own scope, including path aliases in other cells.
  const entries = ['baseline', ...Object.keys(doc.variants ?? {})].map((variant, i) => {
    const { source, owners } = compose(doc, model.source, variant, engine);
    const key = i ? '\0' + i : path;
    const name = i ? i + '.flatppl' : 'main.flatppl';
    members[key] = name;
    sources[key] = source;
    resolutions[key] = { modules: Object.create(null), data: Object.create(null) };
    const starts = new Map<string, number>();
    for (const [line, id] of owners) if (!starts.has(id)) starts.set(id, line);
    for (const { kind, source: spec, loc } of engine.sourceDependencies(source, true)) {
      const resolved = engine.moduleResolve.resolveBundlePath(path, spec, bundleResolutions, kind);
      resolutions[key][kind][spec] = resolved;
      const { line, col } = loc.start;
      const id = owners.get(line);
      const site = JSON.stringify([id, id ? line - starts.get(id)! : line, col]);
      if (!i) shared.set(site, { spec, resolved });
      const baseline = shared.get(site);
      if (baseline && baseline.spec !== spec) {
        retain(baseline.spec, baseline.resolved, kind);
        retain(spec, resolved, kind);
      }
    }
    return { variant, name, owners };
  });
  const files: Members = engine.bundleFiles({ sources, files: bundleFiles || {}, resolutions }, members);
  const cells = { ...doc.cells };
  for (const { variant, name, owners } of entries) {
    const lines = decode.decode(files[name]).split('\n');
    if (variant === 'baseline') files[name] = encode.encode(lines.slice(0, model.source.split('\n').length).join('\n'));
    else delete files[name];
    for (const [line, id] of owners) {
      const cell = doc.cells[id];
      if (cell.kind === 'code' && (cell.variant ?? 'baseline') === variant && cells[id] === cell)
        cells[id] = { ...cell, lines: lines.slice(line, line + cell.lines.length) };
    }
  }
  files['notebook.flatnb'] = encode.encode(writeNotebook({ ...doc, cells, source: 'main.flatppl' }));
  return files;
}

export async function packNotebook(doc: Notebook, model: NotebookModel, results: Map<string, SavedResult>, api: Analysis) {
  const files = portableModel(model, doc);
  const runs = [];
  for (const [id, { measure, method, origin, stamps, attached }] of results) {
    const { target } = doc.runs[id];
    const file: string = 'runs/' + (runs.length + 1);
    const { columns, rows, metadata, layout, diagnostics } = drawColumns(measure, target, file, true);
    const result = { rows, metadata, layout, diagnostics, logTotalmass: measure.logTotalmass };
    await api.writeDraws(files, file, result, columns);
    const { settings, seed, commit, provenance } = origin;
    runs.push({ file, id, target, method, settings, seed, commit, stamps, attached, producer: origin.producer ?? 'flatppl-js',
      provenance: provenance ?? api.localProvenance(method),
      result });
  }
  // These digests check archive integrity only. Opening a snapshot never
  // makes it an automatic cache hit for a different source or execution.
  const sha256: Record<string, string> = {};
  for (const [name, data] of Object.entries(files)) sha256[name] = await api.digest(data);
  files['runs.json'] = encode.encode(JSON.stringify({ runs, sha256 }, (_, v) =>
    ArrayBuffer.isView(v) ? Array.from(v as any) : v, 2));
  return window.FlatPPLEngine.writeArchive(files, api.archiveOptions(files, window.FlatPPLEngine.DEFAULT_LIMITS));
}

export async function unpackNotebook(file: File, api: Analysis): Promise<OpenNotebook> {
  const engine = window.FlatPPLEngine;
  const archive = await engine.readArchive(new Uint8Array(await file.arrayBuffer()), { id: file.name });
  try {
    const { runs, sha256 } = JSON.parse(decode.decode(await archive.read('runs.json')));
    const budget = { left: engine.DEFAULT_LIMITS.maxTotalBytes - archive.entries['runs.json'].size };
    const members: Members = Object.create(null);
    for (const [name, entry] of Object.entries(archive.entries) as [string, any][]) {
      if (entry.symlink) throw Error('A notebook cannot contain symbolic links.');
      if (entry.directory || name === 'runs.json') continue;
      const bytes = await archive.read(name);
      if (!/^runs\/\d+\/\d+\.safetensors\.zst$/.test(name)) budget.left -= bytes.length;
      if (await api.digest(bytes) !== sha256[name]) throw Error('Changed notebook file ' + name + '.');
      members[name] = bytes;
    }
    if (Object.keys(members).length !== Object.keys(sha256).length) throw Error('Missing notebook member.');
    const doc = readNotebook(decode.decode(members['notebook.flatnb']));
    if (doc.source !== 'main.flatppl') throw Error('Expected main.flatppl in the notebook bundle.');
    delete members['notebook.flatnb'];
    const results = new Map<string, SavedResult>();
    for (const run of runs) {
      const id = run.id;
      if (typeof id !== 'string' || !Object.hasOwn(doc.runs, id) || doc.runs[id].target !== run.target ||
          results.has(id) || typeof run.method !== 'string' || !Array.isArray(run.stamps) ||
          run.stamps.length !== 1 + doc.runs[id].generated.length || !run.stamps.every((s: unknown) => typeof s === 'string') ||
          typeof run.file !== 'string')
        throw Error('Invalid notebook result.');
      let data;
      if (/^runs\/[1-9]\d*\.arrow$/.test(run.file) && members[run.file]) {
        data = members[run.file];
        delete members[run.file];
      } else if (/^runs\/[1-9]\d*$/.test(run.file)) {
        data = await api.openDraws(members, run.file, run.result, budget);
      } else throw Error('Missing notebook draws.');
      const measure = api.readMeasure(data, run);
      results.set(id, { measure, method: run.method, origin: measure.origin, stamps: run.stamps,
        attached: run.attached === true, differentBuild: differentBuild(api.localProvenance(run.method), measure.origin.provenance) });
    }
    if (Object.keys(members).some(name => /^runs\/\d+(?:\.arrow|\/\d+\.safetensors\.zst)$/.test(name)))
      throw Error('Unexpected notebook draws.');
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
