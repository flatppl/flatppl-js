import { parseArgs } from 'node:util';
import { readFile, mkdir, writeFile } from 'node:fs/promises';
import { basename, extname, join, resolve } from 'node:path';
import { graphIdentity, parseInput, stable } from '../src/document.ts';
import { api, build, checkTarget, engine, initialise, sample, settingsFor } from './runtime.ts';
import { attachment, cached, cachePath, hash, json, open, portable, prepare, saveCache } from './io.ts';
import { describe, documentRows, publish, validateReferences } from './publish.ts';

declare const REVISION: string;

const { values: flags, positionals } = parseArgs({
  allowPositionals: true,
  options: {
    help: { type: 'boolean', short: 'h' },
    json: { type: 'boolean' },
    strict: { type: 'boolean' },
    'require-results': { type: 'boolean' },
    'dry-run': { type: 'boolean' },
    sample: { type: 'boolean' },
    resample: { type: 'boolean' },
    'save-run': { type: 'string' },
    variant: { type: 'string' },
    run: { type: 'string' },
    attach: { type: 'string', multiple: true },
    'cache-dir': { type: 'string' },
    settings: { type: 'string' },
    set: { type: 'string', multiple: true },
    inputs: { type: 'string' },
    input: { type: 'string', multiple: true },
    format: { type: 'string' },
    output: { type: 'string', short: 'o' },
  },
});
const usage = `flatpplnb check FILE [--strict] [--require-results] [--json]
flatpplnb run FILE [--run NAME] [--variant NAME] [--dry-run] [--sample [--resample]]
                   [--settings PRESET.json] [--set key=value] [--cache-dir DIR]
                   [--save-run NAME] [--output FILE.flatpplrun]
flatpplnb export FILE [--format typst|pdf] [--output FILE]
All commands accept --inputs FILE.json and repeated --input name=value or name=@file.
Use --attach [NAME=]FILE.flatpplrun to read existing draws without sampling.`;

async function assignments(values: string[] = [], files = false) {
  const out: Record<string, unknown> = Object.create(null);
  for (const pair of values) {
    const pos = pair.indexOf('=');
    if (pos < 1) throw Error('Expected name=value.');
    const key = pair.slice(0, pos),
      text = pair.slice(pos + 1);
    if (files && text.startsWith('@')) {
      const file = text.slice(1);
      const extension = extname(file);
      if (!/^\.(json|csv|wsv|arrow|arrows|safetensors)$/i.test(extension))
        throw Error('Unsupported input format.');
      out[key] = { bytes: await readFile(file), extension };
    } else {
      try {
        out[key] = files ? parseInput(text) : JSON.parse(text);
      } catch {
        out[key] = text;
      }
    }
  }
  return out;
}

async function main() {
  if (flags.help) {
    console.log(usage);
    return;
  }
  const [action, file] = positionals;
  if (!file || positionals.length !== 2 || !['check', 'run', 'export'].includes(action)) throw Error(usage);
  if (flags.resample && !flags.sample) throw Error('--resample requires --sample.');
  if (flags.attach && (flags.sample || flags.settings || flags.set || flags['save-run'] || (action === 'run' && flags.output)))
    throw Error('Use --attach without sampling, sampler overrides or run output options.');
  if (action !== 'run' && (flags.sample || flags['save-run']))
    throw Error('Only run accepts sampling and saving options.');
  if (action === 'check' && flags.output) throw Error('Check never writes output.');
  if (flags['save-run'] && !/^[\w-]+$/.test(flags['save-run']))
    throw Error('Use a name without path separators.');
  if (flags.format && !['pdf', 'typst'].includes(flags.format)) throw Error('Choose pdf or typst.');
  await initialise();
  const book = await open(file);
  const { doc } = book;
  const supplied = {
    ...(flags.inputs ? await json(flags.inputs, parseInput) : {}),
    ...(await assignments(flags.input, true)),
  };
  // Notebook presets can span variants. A selected variant may have replaced
  // one of the baseline external inputs with its own fixed definition.
  const inputs = { ...(doc.inputPreset ? doc.inputPresets?.[doc.inputPreset] : {}), ...supplied };
  const preset = flags.settings ? await json(flags.settings) : undefined;
  const overrides = await assignments(flags.set);
  const selected = Object.entries(doc.runs).filter(
    ([id, r]) =>
      (!flags.run || flags.run === id) && (!flags.variant || flags.variant === (r.variant ?? 'baseline'))
  );
  if (flags.run && !selected.length) throw Error('Missing selected run ' + flags.run + '.');
  const attachments = new Map<string, string>();
  for (const arg of flags.attach ?? []) {
    const named = selected.find(([id]) => arg.startsWith(id + '='));
    const id = named?.[0] ?? (selected.length === 1 ? selected[0][0] : undefined);
    if (!id) throw Error('Specify a selected run with --attach NAME=FILE.flatpplrun.');
    if (attachments.has(id)) throw Error('Duplicate attachment for ' + id + '.');
    attachments.set(id, named ? arg.slice(id.length + 1) : arg);
  }
  if (action === 'run' && (flags.output || flags['save-run']) && selected.length !== 1)
    throw Error('Select one run for the output file.');
  const variant =
    flags.variant ?? (flags.run ? (selected[0][1].variant ?? 'baseline') : (doc.activeVariant ?? 'baseline'));
  const variants = new Set([variant, ...selected.map(([, r]) => r.variant ?? 'baseline')]);
  if (!flags.variant && !flags.run && action === 'check')
    for (const v of ['baseline', ...Object.keys(doc.variants ?? {})]) variants.add(v);
  const models = new Map<string, Awaited<ReturnType<typeof prepare>>>();
  const graphs: Record<string, string> = Object.create(null);
  const warnings: string[] = [];
  const unmatched = new Set(Object.keys(supplied));
  for (const name of variants) {
    const model = await prepare(book, name, inputs);
    for (const key of model.names) {
      unmatched.delete(key);
      if (!Object.hasOwn(inputs, key)) warnings.push(name + ': missing external input ' + key + '.');
    }
    models.set(name, model);
    try {
      graphs[name] = graphIdentity(api, engine, model.source, model.opts).hash;
    } catch (error: any) {
      warnings.push(name + ': cannot identify model. ' + error.message);
    }
  }
  if (unmatched.size) throw Error('Unknown external input ' + [...unmatched].join(', '));
  const model = models.get(variant)!;
  for (const [id, cell] of Object.entries(doc.cells)) {
    if (cell.kind === 'binding' && !model.compiled.bindings.has(cell.binding))
      throw Error('Missing binding ' + cell.binding);
    if ('run' in cell && !Object.hasOwn(doc.runs, cell.run))
      throw Error('Missing run ' + cell.run + ' for ' + id);
  }
  const results = new Map<string, ReturnType<typeof describe>>();
  const jobs = [];
  let incomplete = false;
  const outputs: string[] = [];
  const save = async (path: string, data: string | Uint8Array) => {
    await writeFile(path, data, { flag: 'wx', mode: 0o600 });
    outputs.push(path);
  };
  for (const [id, recipe] of selected) {
    const current = models.get(recipe.variant ?? 'baseline')!;
    const { compiled, source, opts } = current;
    if (!compiled.bindings.has(recipe.target)) throw Error('Missing target ' + recipe.target);
    const fileToAttach = attachments.get(id);
    const snapshot = book.results.get(id);
    // An explicit choice takes precedence over this machine's cache. Never
    // turn a foreign execution into a cache hit for a new sampling request.
    const explicit = fileToAttach !== undefined;
    const allowSnapshot = snapshot?.attached && !flags.sample && !flags.settings && !flags.set;
    const backend = explicit ? '' : preset?.sampler ?? recipe.sampler;
    checkTarget(current.state, recipe.target, allowSnapshot ? '' : backend);
    if (!explicit && !allowSnapshot && !backend) {
      if (flags.sample) throw Error('Choose a sampler for ' + id);
      warnings.push(id + ' has no sampler.');
      incomplete = true;
      continue;
    }
    const identity = graphIdentity(api, engine, source, opts, [recipe.target]);
    const domain = compiled.bindings.get(recipe.target)?.inferredType?.domain;
    const saved = fileToAttach !== undefined
      ? await attachment(fileToAttach, JSON.stringify(identity), domain)
      : snapshot;
    // A resample replaces the snapshot for this recipe. Probe the cache
    // with local settings before considering the embedded producer's settings.
    let settings = backend ? settingsFor(recipe, preset, overrides) : {};
    const key = hash(stable({ identity, settings, build }));
    const path = cachePath(flags['cache-dir'], file, id);
    const hit = backend ? await cached(path) : undefined;
    const fields = domain?.fields;
    // Structural graph identity can survive a rename. Only display rows
    // whose labels still match the requested record and generated columns.
    function matches(measure: any, generated: string[]) {
      const expected = [...Object.keys(fields ?? {}), ...generated];
      return (
        (!fields || expected.length === Object.keys(measure.fields ?? {}).length) &&
        expected.every((name) => Object.hasOwn(measure.fields ?? {}, name))
      );
    }
    const same = hit?.key === key && matches(hit.measure, []);
    const currentSaved = explicit || (
      !same &&
      saved &&
      (saved.attached ? allowSnapshot : stable(settings) === stable(saved.origin.settings)) &&
      matches(saved.measure, recipe.generated) &&
      stable(saved.stamps) === stable([
        JSON.stringify(identity),
        ...recipe.generated.map((name) =>
          JSON.stringify(graphIdentity(api, engine, source, opts, [recipe.target, name]))
        ),
      ]));
    if (currentSaved && saved.attached) settings = saved.origin.settings ?? {};
    let measure = same ? hit.measure : currentSaved ? saved.measure : undefined;
    let status = hit || saved ? 'stale' : 'missing';
    if (same) status = 'cached';
    if (currentSaved) status = saved.attached ? 'attached' : 'saved';
    if (flags.sample && !flags['dry-run'] && (flags.resample || ['stale', 'missing'].includes(status))) {
      measure = await sample(current, { ...recipe, generated: [] }, settings);
      const data = await portable(current, recipe, settings, measure, REVISION, key);
      await saveCache(path, data);
      status = 'sampled';
    }
    const imported = status === 'saved' || status === 'attached';
    if (imported) {
      const origin = measure.origin.provenance;
      if (origin?.numerics !== build.numerics || stable(origin.runtime) !== stable(build.runtime))
        warnings.push(id + ' uses saved draws from a different or unknown numerical build or runtime.');
    }
    if (status === 'stale' || status === 'missing') {
      incomplete = true;
      warnings.push(id + ' is ' + status + '. Use run --sample to compute it.');
    }
    // A changed definition uses the same posterior rows. The disposable
    // cache contains only those rows, never projections of a previous model.
    if (recipe.generated.length && (fileToAttach !== undefined || status === 'cached' || status === 'sampled')) {
      measure = await sample(current, recipe, settings, measure);
    }
    if (measure) results.set(id, describe(measure, recipe.target, current));
    jobs.push({
      id,
      variant: recipe.variant ?? 'baseline',
      target: recipe.target,
      status,
      targetHash: identity.hash,
      dataHash: hash(stable(identity.inputs)),
      key: imported ? measure.origin.provenance?.notebookKey : key,
      ...(imported && { provenance: measure.origin.provenance, commit: measure.origin.commit, seed: measure.origin.seed }),
      settings,
      draws: results.get(id)?.[0]?.count,
      generated: recipe.generated,
    });
    if (action === 'run' && !flags['dry-run'] && (flags.output || flags['save-run'])) {
      if (flags.strict && warnings.length) continue;
      if (incomplete || !measure) throw Error('No current result to save.');
      const revision = measure.origin ? measure.origin.commit : REVISION;
      const data = await portable(current, recipe, settings, measure, revision, imported ? undefined : key);
      if (flags['save-run']) {
        const dir = resolve(file + '.d', 'runs');
        await mkdir(dir, { recursive: true });
        await save(join(dir, flags['save-run'] + '.flatpplrun'), data);
      }
      if (flags.output) await save(flags.output, data);
    }
  }
  const values: Record<string, number | boolean | string> = Object.create(null);
  const { state } = model;
  for (const [name, value] of state.fixedValues) {
    if (['string', 'number', 'boolean'].includes(typeof value) && model.compiled.bindings.has(name))
      values[name] = value;
  }
  const refs = action === 'run' ? undefined : validateReferences(doc, state.fixedValues, results, warnings);
  if (refs && !refs.complete) incomplete = true;
  const rows = action === 'export' ? documentRows(doc, model, results, refs!) : [];
  const failed = !!((flags.strict && warnings.length) || (flags['require-results'] && incomplete));
  if (action === 'export' && !flags['dry-run'] && !failed) {
    const format = flags.format ?? 'pdf';
    const target = flags.output ?? file.replace(/\.flatnb(\.zip)?$/, '') + (format === 'pdf' ? '.pdf' : '.typ');
    await save(target, await publish(basename(file).replace(/\.flatnb(\.zip)?$/i, ''), rows, warnings, format));
  }
  if (flags.json)
    console.log(JSON.stringify({ ok: !failed, graphs, jobs, values, warnings, outputs }, null, 2));
  else {
    for (const job of jobs)
      console.log(job.id + ' · ' + job.status + (job.draws ? ' · ' + job.draws + ' draws' : ''));
    if (action === 'run' && !flags['dry-run'])
      for (const [k, v] of Object.entries(values)) console.log(k + ' = ' + v);
    for (const warning of warnings) console.error('Warning: ' + warning);
    for (const out of outputs) console.log(out);
    if (action === 'check' && !failed) console.log('Checked ' + file);
  }
  if (failed) process.exitCode = 1;
}
main().catch((error) => {
  if (flags.json) console.log(JSON.stringify({ ok: false, errors: [error.message ?? String(error)] }));
  else console.error(error.message ?? String(error));
  process.exitCode = 1;
});
