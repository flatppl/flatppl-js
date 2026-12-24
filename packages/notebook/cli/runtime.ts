// The CLI runs the same execution and sampling paths as the notebook. The
// kernel handles worker messages locally, without a DOM or a browser.
import { getMeasure } from '../../viewer/src/engine-facade.ts';
import { cancelAllSampling } from '../../viewer/src/worker.ts';
import { generatedColumns } from '../../viewer/src/generated-quantities.ts';
import { GRADIENT_BACKENDS, posteriorDerivation } from '../../viewer/src/util.ts';
import { SAMPLING_BACKENDS, samplerDefaults } from '../../viewer/src/render-controls.ts';
import { mergeSettings } from '../src/settings.ts';
import init, * as api from 'flatppl-api';
import bytes from 'flatppl-wasm';

// Engine sources expose CommonJS exports.
const engine = require('../../engine/index.ts');
const { createWorkerHandler } = require('../../engine/worker.ts');

class LocalWorker extends EventTarget {
  private handler = createWorkerHandler();
  async postMessage(request: any) {
    try {
      const result = await this.handler.handle(request);
      if (result) this.dispatchEvent(new MessageEvent('message', { data: result }));
    } catch (error: any) {
      this.dispatchEvent(
        new MessageEvent('message', { data: { id: request.id, type: 'error', message: error.message } })
      );
    }
  }
  terminate() {
    this.handler.handle({ type: 'dispose' });
  }
}

Object.assign(globalThis, { FlatPPLEngine: engine, Worker: LocalWorker });
export { engine, api };
declare const NUMERICS: string;
export const build = {
  numerics: NUMERICS,
  runtime: process.versions.bun
    ? { name: 'Bun', version: process.versions.bun }
    : { name: 'Node.js', version: process.versions.node },
};
export async function initialise() {
  await init({ module_or_path: bytes });
}

// Match the viewer's inference control before looking up any draws. getMeasure
// also handles ordinary forward sampling, which ignores posterior settings.
export function checkTarget(state: any, target: string, backend: string) {
  const derivation = posteriorDerivation({ derivationsState: state } as any, target);
  if (!derivation) throw Error('Expected a posterior target for ' + target + '.');
  if (backend && derivation.kind === 'weighted' && !GRADIENT_BACKENDS.includes(backend) &&
      !['is', 'ram', 'amis'].includes(backend))
    throw Error('Unsupported sampler ' + backend + ' for logweighted target ' + target + '.');
}

export function settingsFor(recipe: any, preset: any, overrides: Record<string, unknown>) {
  const backend = preset?.sampler ?? recipe.sampler;
  if (!backend || (backend !== 'is' && !SAMPLING_BACKENDS.includes(backend)))
    throw Error('Choose a supported sampler for ' + recipe.target + '.');
  const defaults: any =
    backend === 'is'
      ? { draws: 50000, seed: 1 }
      : { ...samplerDefaults(backend), rootSeed: 1, sampleCount: 50000 };
  const applied: any = mergeSettings(backend, defaults, backend === recipe.sampler ? recipe.settings : {}, {
    ...preset?.settings,
    ...overrides,
  });
  for (const key of ['draws', 'sampleCount', 'chains', 'warmup', 'seed', 'rootSeed', 'maxTreeDepth']) {
    const n = applied[key];
    if (!Object.hasOwn(defaults, key) || (n === null && defaults[key] === null)) continue;
    if (!Number.isSafeInteger(n) || n < (['seed', 'rootSeed', 'warmup'].includes(key) ? 0 : 1))
      throw Error('Invalid setting ' + key);
  }
  if (applied.targetAcceptance != null && !(applied.targetAcceptance > 0 && applied.targetAcceptance < 1))
    throw Error('Invalid target acceptance.');
  return applied;
}

export async function sample(model: any, recipe: any, settings: any, existing?: any) {
  const { compiled, source, opts, state: values } = model;
  const ctx: any = {
    CONFIG: { wasmApiUrl: 'flatppl:bundled', workerModuleImports: false, retainDraws: true },
    wasmApiLoading: Promise.resolve(api),
    currentPlotBindingName: recipe.target,
    currentSource: source,
    currentPath: opts.path,
    currentExecution: compiled.execution,
    currentBundleSources: opts.bundle.sources,
    currentBundleFiles: opts.bundle.files,
    currentBundleResolutions: opts.bundle.resolutions,
    currentBindings: values.bindings,
    derivationsState: values,
    inferenceOpts: settings,
    rootSeed: settings.backend === 'is' ? settings.seed : settings.rootSeed,
    SAMPLE_COUNT: settings.backend === 'is' ? settings.draws : settings.sampleCount,
    REJECTION_BUDGET: 1000,
    samplerReqId: 0,
    measureCache: new Map(),
    seriesCache: new Map(),
    pendingRequests: new Map(),
    mcmcPool: [],
    samplingGeneration: 0,
    bundleVersion: 1,
  };
  try {
    const measure = existing ?? (await getMeasure(ctx, recipe.target));
    if (!recipe.generated?.length) return measure;
    const columns = generatedColumns(ctx, measure, posteriorDerivation(ctx, recipe.target), () => true);
    const fields = { ...measure.fields };
    for (const name of recipe.generated) {
      const evaluate = columns.get(name);
      if (!evaluate) throw Error('Unknown generated quantity ' + name);
      fields[name] = await evaluate();
    }
    return { ...measure, fields };
  } finally {
    cancelAllSampling(ctx);
  }
}
