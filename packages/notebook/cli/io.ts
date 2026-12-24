import { mkdir, readFile, readdir, rename, stat, unlink, writeFile } from 'node:fs/promises';
import { homedir } from 'node:os';
import { basename, dirname, join, resolve } from 'node:path';
import { createHash, randomUUID } from 'node:crypto';
import { baseSource, bindInputs, compose, linkedSource, readNotebook } from '../src/document.ts';
import { engine, api, build } from './runtime.ts';
import * as exchange from '../../web/src/analysis.ts';
import { attachDraws, readAttachment, unpackNotebook } from '../../web/src/notebook/files.ts';
import { packRun } from '../../viewer/src/run-folder.ts';
import zstdWasm from 'zstd-wasm';

exchange.setDrawWasm(zstdWasm);

export const hash = (value: string | Uint8Array) => createHash('sha256').update(value).digest('hex');
export async function json(path: string, parse = JSON.parse) {
  const value = parse(await readFile(path, 'utf8'));
  if (!value || Array.isArray(value) || typeof value !== 'object' || (JSON as any).isRawJSON(value))
    throw Error('Expected a JSON object in ' + path);
  return value;
}

export async function open(path: string) {
  const bytes = await readFile(path);
  if (path.endsWith('.flatnb.zip')) {
    const { doc, results, model } = await unpackNotebook(new File([bytes], basename(path)), exchange);
    const bundle = await engine.resolveBundleBytes('model.zip', model, () => null);
    const archive = await engine.readArchive(model, { id: 'model.zip' });
    const files = new Map<string, Uint8Array>();
    try {
      for (const [file, entry] of Object.entries(archive.entries) as [string, any][])
        if (!entry.directory) files.set(file, await archive.read(file));
    } finally {
      await archive.close();
    }
    return {
      doc,
      results,
      source: bundle.primarySource,
      name: 'main.flatppl',
      read: async (file: string) => files.get(file),
    };
  }
  const doc = readNotebook(bytes.toString('utf8'));
  const link = linkedSource(doc, basename(path));
  const file = link ? resolve(dirname(path), link) : path;
  const source = baseSource(doc, link ? await readFile(file, 'utf8') : undefined);
  const name = link ? basename(file) : 'main.flatppl';
  const read = async (id: string) => {
    if (engine.parseArchiveMemberId(id)) return null;
    return readFile(resolve(dirname(file), id));
  };
  return { doc, results: new Map(), source, name, read };
}

export async function prepare(
  book: Awaited<ReturnType<typeof open>>,
  variant: string,
  inputs: Record<string, any>
) {
  const composed = compose(book.doc, book.source, variant, engine);
  if (composed.issues.size) throw Error([...composed.issues.values()].join('\n'));
  // Resolve imports first. A synthetic input must never replace a file
  // referenced by a different module, even through a relative path.
  const original = await engine.resolveBundleBytes(book.name, Buffer.from(composed.source), book.read);
  const { source, files, names } = bindInputs(engine, composed.source, inputs, original.files);
  const bundle = source === composed.source
    ? original
    : await engine.resolveBundleBytes(book.name, Buffer.from(source), (id: string) => original.files[id] ?? files[id]);
  const opts = { path: book.name, bundle };
  const model = await compileModel(source, opts);
  return { ...model, displaySource: composed.source, variant, names, owners: composed.owners };
}

export async function compileModel(source: string, opts: any) {
  const compiled = await engine.prepareSource(source, opts, () => Promise.resolve(api));
  for (const part of [compiled, ...(compiled.modules?.values() ?? [])]) {
    const errors = part.diagnostics.filter((d: any) => d.severity === 'error');
    if (errors.length) throw Error(errors.map((d: any) => d.message).join('\n'));
  }
  const state = engine.orchestrator.buildDerivations(compiled.linkedBindings, {
    moduleRegistry: compiled.linkedModuleRegistry,
  });
  return { compiled, source, opts, state };
}

export async function portable(
  model: any,
  recipe: any,
  settings: any,
  measure: any,
  revision: string,
  key?: string
) {
  const item = {
    id: 1,
    slot: 0,
    source: model.source,
    path: model.opts.path,
    opts: model.opts,
    name: recipe.target,
    revision,
    measure,
    role: 'posterior',
    method: settings.backend,
    fitted: settings,
    menu: { rootSeed: settings.rootSeed },
  };
  const run = packRun({ kind: 'plot', models: [item], quantiles: recipe.quantiles }, 'results');
  // An explicitly opened snapshot keeps its producer's provenance.
  if (key) {
    run.summary.models[0].provenance = {
      ...exchange.localProvenance(settings.backend),
      ...build,
      notebookKey: key,
    };
  }
  return exchange.encodeAnalysis(run);
}

export function cachePath(folder: string | undefined, file: string, id: string) {
  const dir = folder ?? join(process.env.XDG_CACHE_HOME || join(homedir(), '.cache'), 'flatpplnb');
  return join(dir, 'flatpplnb-v1', hash(JSON.stringify([resolve(file), id])) + '.flatpplrun');
}

// Structural graph identity can survive a rename. Only display rows
// whose labels still match the requested record and generated columns.
export function matchesFields(measure: any, fields: any, generated: string[] = []) {
  const expected = [...Object.keys(fields ?? {}), ...generated];
  return (
    (!fields || expected.length === Object.keys(measure.fields ?? {}).length) &&
    expected.every((name) => Object.hasOwn(measure.fields ?? {}, name))
  );
}

export async function cached(path: string) {
  try {
    const data = await readFile(path);
    const item = (await exchange.decodeAnalysis(data, path)).snapshot.models[0];
    return { data, measure: item.measure, key: item.measure.origin.provenance?.notebookKey };
  } catch (error: any) {
    if (error.code !== 'ENOENT') throw error;
  }
}

export async function attachment(path: string, stamp: string, domain: any) {
  const file = await readAttachment(await readFile(path), basename(path), exchange, api);
  return attachDraws(file, stamp, domain);
}

// Replace just the latest disposable result for this document and run.
export async function saveCache(path: string, data: Uint8Array) {
  const dir = dirname(path);
  await mkdir(dir, { recursive: true });
  const tmp = path + '.' + randomUUID();
  await writeFile(tmp, data, { flag: 'wx', mode: 0o600 });
  await rename(tmp, path);
  const entries = (await readdir(dir)).filter((n) => /^[a-f0-9]{64}\.flatpplrun$/.test(n));
  const files = await Promise.all(entries.map(async (name) => ({ name, info: await stat(join(dir, name)) })));
  let size = 0;
  for (const { name, info } of files.sort((a, b) => b.info.mtimeMs - a.info.mtimeMs)) {
    size += info.size;
    if (size > 1024 ** 3) await unlink(join(dir, name));
  }
}
