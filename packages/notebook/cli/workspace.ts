// VS Code starts this worker on the workspace host, including Remote SSH.
// Use the CLI's engine, cache and portable file format. The webview sends
// an in-memory model, including unsaved edits. Resolve no paths from it.
import { once } from 'node:events';
import { listScalarAxes } from '../../viewer/src/util.ts';
import { parentPort, workerData } from 'node:worker_threads';
import { graphIdentity, stable } from '../src/document.ts';
import { api, build, checkTarget, engine, initialise, sample, settingsFor } from './runtime.ts';
import { cached, cachePath, compileModel, hash, matchesFields, portable, saveCache } from './io.ts';
import { compileTypst } from './publish.ts';
import initRenderer, { TypstRenderer } from '@myriaddreamin/typst-ts-renderer';
import rendererWasm from 'renderer-wasm';

declare const REVISION: string;
async function execute() {
  const { file, source, opts, id, target, settings, operation } = workerData;
  if (operation === 'pdf') return compileTypst(source, 'pdf');
  if (operation === 'preview') {
    const vector = await compileTypst(source, 'vector');
    await initRenderer({ module_or_path: rendererWasm });
    const renderer = new TypstRenderer();
    const session = renderer.session_from_artifact(vector, 'vector');
    // Keep the page, glyph definitions and styles. Omit the viewer script.
    return renderer.svg_data(session, 1 | 2 | 4);
  }
  await initialise();
  const { backend, ...options } = settings;
  const recipe = { target, sampler: backend, settings: options };
  const effective = settingsFor(recipe, null, {});
  const model = await compileModel(source, opts);
  checkTarget(model.state, target, recipe.sampler);
  const identity = graphIdentity(api, engine, source, opts, [target]);
  const key = hash(stable({ identity, settings: effective, build }));
  const path = cachePath(undefined, file, id);
  if (operation === 'cache') {
    const hit = await cached(path);
    if (!hit) throw Error('No cached draws for ' + id + '.');
    const fields = model.compiled.bindings.get(target)?.inferredType?.domain?.fields;
    if (hit.key !== key || !matchesFields(hit.measure, fields))
      throw Error('Cached draws no longer match the model, inputs, settings or runtime.');
    const axes = listScalarAxes(hit.measure);
    const labels = axes.map(axis => axis.label || target);
    parentPort!.postMessage({ labels });
    const [index] = await once(parentPort!, 'message');
    if (index === -1) return hit.data;
    const axis = axes[index];
    if (!axis) throw Error('Unknown cached trace.');
    // Copy each view so no neighbouring components cross the SSH connection.
    const trace = { label: labels[index], samples: Float64Array.from(axis.samples),
      logWeights: hit.measure.logWeights && Float64Array.from(hit.measure.logWeights) };
    return { trace };
  }
  const measure = await sample(model, recipe, effective);
  const bytes = await portable(model, recipe, effective, measure, REVISION, key);
  await saveCache(path, bytes);
  return bytes;
}

execute().then(result => parentPort!.postMessage({ result }),
  error => parentPort!.postMessage({ error: error?.message || String(error) }));
