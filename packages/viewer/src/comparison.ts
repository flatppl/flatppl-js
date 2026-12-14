// Each branch samples an applied source snapshot. Drafts stay local to the branch.
// Only the web editor supplies this host. The gallery keeps it for the tab's lifetime.
import type { Ctx } from './types';
import { openComparison, saveComparison } from './comparison-library.js';
import { prepareDerivations } from './derivations.js';
import { loadWasmApi } from './render-math.js';
import { renderSampleStats } from './render-record.js';
import { buildInferenceControl } from './render-controls.js';
import { getMeasure, fittedOptions } from './engine-facade.js';
import { buildPlotPlan } from './plot-plan.js';
import { snapshotPanel } from './panel-breakout.js';
import { inputDiff, samplerDiff } from './comparison-inputs.js';
import { packRun, unpackRun, type RunMode } from './run-folder.js';
import { formatDiagnosticMessage, sourceErrorsFor } from './diagnostics.js';
import { posteriorDerivation, isGradientPosterior, escAttr, listScalarAxes } from './util.js';
import { generatedColumns, priorBindings } from './generated-quantities.js';
import { cancelAllSampling } from './worker.js';
import { engineBundle } from './bundle-context.js';
import { mappedField, mappingScope, mappingSource, readMappings, type Mapping } from './comparison-mappings.js';
import { inventory, modelDiff, outputs, sampleShape, signature, sourceOf, typedShape, unique } from './comparison-fields.js';
import { condition, cutText, dragThreshold, mark, moveCut, pct, placeCutLabels } from './probability.js';
import { curves, fmt, inlinePlots as distributionRows, parseQuantiles, plotBounds, quantileSets, quickPlots } from './distribution-plots.js';
import { summarize, sampleSeries, kde, prob, autoBandwidth, densityBins, resolveCuts, setManual, useAuto, isAuto } from './comparison-stats.js';
import type { Series, ComparisonCuts } from './comparison-stats';

interface ComparisonHost {
  current(): string;
  file(): string | null;
  canEdit(scope?: 'branch'): boolean;
  openCopy?(model: Pick<Model, 'path' | 'source' | 'opts' | 'name' | 'letter'>): Promise<void>;
  promptName?(label: string, value: string): Promise<string | null>;
  updateWelcome?(): void;
  savedFiles?(path: string): Record<string, Uint8Array> | undefined;
  savedSetup?(path: string, name: string, source: string): Model['setup'];
  displayPath?(path: string): string;
  enable(): void;
  reveal(line: number): void;
  replace(from: number, to: number, text: string): void;
  mountEditor(element: HTMLElement, options: any): { destroy(): void; setSource(text: string): void };
}

interface Declaration {
  name: string;
  line: number;
  from: number;
  to: number;
  text: string;
  draw: boolean;
}
interface SavedSource {
  revision?: string;
  project?: string;
  runName?: string;
  id: number;
  slot: number;
  letter: string;
  label?: string;
  targets: string[];
  path: string;
  source: string;
  opts: { path: string; variant: string | null; bundle: ReturnType<typeof engineBundle> };
  env: Ctx;
  execution: NonNullable<Ctx['currentExecution']>;
  workerEnvReset: Ctx['workerEnvReset'];
  declarations: Declaration[];
}
export interface Model extends SavedSource {
  name: string;
  sourceEdit?: { text: string; checking?: boolean; error?: string };
  posterior: any;
  menu: Ctx;
  control: HTMLElement;
  methodSelect: HTMLSelectElement;
  apply: HTMLButtonElement;
  worker?: Ctx | null;
  projectionWorker?: Ctx | null;
  projecting?: string;
  method: string;
  setup?: {id?:number; method:string; producer:string; label?:string; settings:Record<string,unknown>; seed?:number|string; commit?:string; provenance?:Record<string,unknown>};
  fitted?: Ctx['inferenceOpts'] & {sampleCount?:number};
  status?: string;
  progress?: number;
  error: string;
  schema?: Map<string, string>;
  generated?: ReturnType<typeof generatedColumns>;
  derived: Map<string, { cols: Map<string, Series>; shape: string }>;
  failures: Map<string, string>;
  measure?: any;
  fit?: ReturnType<typeof summarize>;
  stats?: HTMLElement;
}

interface Settings extends ComparisonCuts {
  plot?: 'off' | 'density' | 'kde' | 'ecdf' | 'qq';
  bins?: number;
  bandwidth?: number;
  bandSteps?: number;
  qqX?: number;
  qqY?: number;
}
type Field = ReturnType<typeof inventory>['items'][number] & { mapping?: Mapping };
type Change = ReturnType<typeof modelDiff>[number];
interface Quantity {
  field: Field;
  key: string;
  label: string;
  cfg: Settings;
  data: (Series | null | undefined)[];
  live: Series[];
  onCutChange(host: HTMLElement): void;
}
const $ = <T extends HTMLElement = HTMLInputElement>(s: string) => document.querySelector<T>(s)!;
const $$ = (s: string) => Array.from(document.querySelectorAll<HTMLInputElement>(s));
const errorText = (e: unknown) => (e instanceof Error ? e.message : String(e));
const icons = {
  down: 'M5 9l7 7 7-7',
  swap: 'M3 8h18l-4-4M21 16H3l4 4',
  add: 'M12 5v14 M5 12h14',
  branch: 'M6 4v16 M6 13Q18 13 18 5 M15 5l3-3 3 3 M3 17l3 3 3-3',
  run: 'M6 4l13 8-13 8Z',
  stop: 'M5 5h14v14H5Z',
  close: 'M6 6l12 12M6 18L18 6',
  code: 'M7 6l-6 6 6 6 M17 6l6 6-6 6 M14 3l-4 18',

  adjust: 'M3 7h3m4 0h11 M3 17h11m4 0h3 M6 5h4v4H6Z M14 15h4v4h-4Z',

  check: 'M4 13l5 5L20 6',
};
const icon = (name: keyof typeof icons, size = 15) =>
  `<svg width="${size}" height="${size}" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="${icons[name]}"/></svg>`;
const btn = (
  action: string,
  r: Model | null,
  ico: keyof typeof icons | null,
  txt = '',
  tip = '',
  cl = '',
  disabled = false,
) =>
  `<button type="button" class="${cl} ${!txt ? 'cp-icon' : ''}" data-do="${action}" ${r ? 'data-r="' + r.id + '"' : ''} ${tip ? 'title="' + esc(tip) + '" aria-label="' + esc(tip) + '"' : ''} ${disabled ? 'disabled' : ''}>${ico ? icon(ico) : ''}${txt}</button>`;
const modelLabel = (r: Model) => r.label ? r.letter + ' · ' + r.label : r.letter;
const badge = (r: Model) => `<span class="cp-key" style="--ink:${color(r)}">${r.letter}</span>`;
const named = (r: Model) => `${badge(r)}<span class="cp-label" data-label="${r.id}">${r.label ? ' · ' + esc(r.label) : ''}</span>`;

const esc = (value: unknown) => escAttr(value ?? '');
const color = (r: Model) => 'var(--cmp-' + r.slot + ')';
export function createComparison(host: ComparisonHost) {
  let ctx: Ctx;
  const input = () => host.current();
  const displayPath = (path: string) => host.displayPath?.(path) ?? path;
  let group: Model[] = [],
    seq = 0,
    pane: HTMLElement,
    mounted = false,
    open = false,
    chosenTarget = '',
    targetPath: string | null | undefined = '',
    edit = false,
    inspect: Model | null = null,
    notice = '',
    changesOpen = false,
    picker = true;
  let quantiles = [0.025, 0.25, 0.5, 0.75, 0.975],
    qEdit: string | null = null,
    qError = '',
    draft: { item: Declaration; userSource: string; path?: string | null; text: string } | null = null;
  const wanted = new Set<string>(),
    settings = new Map<string, Settings>();
  let mappings: Mapping[] = [];
  let mappingEdit: (Mapping & { error?: string; checking?: boolean }) | null = null;
  let search = '';
  let showDifferences = false;
  let pair: [number | null, number | null] | null = null;
  const byID = (id?: string) => group.find((r) => r.id === Number(id))!;
  function choices(c = ctx) {
    if (!c.currentBindings) return [];
    return [...c.currentBindings.keys()].filter((k) => isGradientPosterior(c, k));
  }
  function syncTarget() {
    const c = ctx;
    const names = choices();
    if (targetPath !== c.currentPath || !names.includes(chosenTarget)) {
      chosenTarget =
        c.currentPlotBindingName && names.includes(c.currentPlotBindingName)
          ? c.currentPlotBindingName
          : names.length === 1
            ? names[0]
            : '';
      targetPath = c.currentPath;
    }
  }
  const synced = () =>
    !!ctx.currentSource &&
    !ctx.pendingSourceUpdate &&
    !!ctx.currentPath &&
    ctx.currentPath === host.file() &&
    ctx.currentSource === ctx.analyzedSource &&
    ctx.currentSource === input() &&
    !ctx.sourceErrors?.length;
  function bindings(c = ctx, source = input()) {
    if (c === ctx && !synced()) return [];
    const lines = [0];
    for (let i = 0; i < source.length; i++) if (source[i] === '\n') lines.push(i + 1);
    const result: Declaration[] = [],
      seen = new Set<string>();
    for (const [name, b] of c.currentBindings!) {
      const loc = b.node?.loc;
      if (!loc || seen.has(loc.start.line + ':' + loc.start.col)) continue;
      seen.add(loc.start.line + ':' + loc.start.col);
      const from = lines[loc.start.line] + loc.start.col,
        to = lines[loc.end.line] + loc.end.col;
      if (!(to > from && to <= source.length)) continue;
      result.push({ name, line: b.line, from, to, text: source.slice(from, to), draw: b.type === 'draw' });
    }
    return result;
  }
  function jobFor(r: Pick<Model, 'env' | 'menu' | 'source' | 'path' | 'execution' | 'workerEnvReset'>) {
    // Use the viewer's worker protocol with a separate cache and cancellation scope per run.
    const { rootSeed, SAMPLE_COUNT, inferenceOpts } = r.menu;
    return {
      ...r.env,
      rootSeed,
      SAMPLE_COUNT,
      inferenceOpts: structuredClone(inferenceOpts),
      CONFIG: ctx.CONFIG,
      SAMPLER_WORKER_URL: ctx.SAMPLER_WORKER_URL,
      REJECTION_BUDGET: ctx.REJECTION_BUDGET,
      currentSource: r.source,
      currentPath: r.path,
      currentExecution: r.execution,
      workerEnvReset: r.workerEnvReset,
      measureCache: new Map(),
      samplerReqId: 0,
      samplingGeneration: 0,
      pendingRequests: new Map(),
      inferenceTargets: new Map(),
    };
  }
  function catalog(r: Model, measure: any, job = r.env) {
    return generatedColumns(job, measure, r.posterior, () => group.includes(r));
  }
  function accept(r: Model, measure: any) {
    r.fit = summarize(measure, r.name);

    r.measure = measure;
    r.stats = renderSampleStats(r.env, measure);
    r.generated = catalog(r, measure);
    r.error = '';
    r.schema = sampleShape(measure, r.name);
  }
  function derivedColumn(key: string, value: any, measure: any, n: number) {
    const { cols, n: length } = summarize({ fields: { [key]: value }, logWeights: measure.logWeights }, key);
    if (length !== n) throw Error('Generated values and draws differ in length');
    return { cols, shape: sampleShape(value, key).values().next().value! };
  }

  async function mappedColumn(r: Model, m: Mapping, job: Ctx) {
    const { name, source, inputs, boundary } = mappingSource(r, m.expressions[r.id]);
    const measure = r.measure, fit = r.fit;
    const opts = sourceOptions(r, source);
    const prepared = await prepareRun({ source, opts });
    const binding = prepared.env.currentBindings!.get(name);
    const error = binding?.diagnostics?.find((d: any) => d.severity === 'error');
    if (error) throw Error(formatDiagnosticMessage(error.message));
    if (!group.includes(r) || measure !== r.measure) throw Error('The model changed. Apply again.');
    Object.assign(job, prepared.env, { currentSource:source, currentExecution:prepared.execution, workerEnvReset:prepared.workerEnvReset });
    const evaluate = generatedColumns(job, inputs, boundary,
      () => group.includes(r) && measure === r.measure).get(name);
    if (!evaluate) throw Error('Use a numeric expression determined by the posterior draws.');
    if (fit) return derivedColumn(m.key, await evaluate(), measure, fit.n);
    // An unsampled branch can check the expression and known dimensions now.
    const shape = typedShape(binding?.inferredType).get('');
    return { shape:shape === 'unknown' ? undefined : shape, cols:undefined };
  }

  async function project(r: Model, field: Field) {
    const { key, mapping } = field;
    if (!r.measure || r.projecting || r.derived.has(key) || r.failures.has(key)) return;
    r.projecting = key;
    const measure = r.measure;
    const job = (r.projectionWorker = jobFor(r));
    const current = () => measure === r.measure && (!mapping || mappings.includes(mapping));
    try {
      const derived = mapping ? await mappedColumn(r, mapping, job)
        : derivedColumn(key, await catalog(r, measure, job).get(key)!(), measure, r.fit!.n);
      if (current() && derived.cols) r.derived.set(key, derived);
    } catch (e) {
      if (mounted && current()) r.failures.set(key, field.label + ' · ' + errorText(e));
    } finally {
      cancelAllSampling(job);
      r.projectionWorker = null;
      r.projecting = '';
      if (group.includes(r)) render();
    }
  }
  // A single fit can use the whole worker pool. Start a batch one branch at a time.
  const queued = new Set<Model>();
  function startNext() {
    if (!mounted || group.some(r => r.worker)) return;
    const [next] = queued;
    if (next) {
      queued.delete(next);
      next.apply.click();
    }
  }
  function stop(r: Model) {
    queued.delete(r);
    if (r.worker) cancelAllSampling(r.worker);
    r.worker = null;
    if (queued.size) queueMicrotask(startNext);
  }
  async function compute(r: Model) {
    if (r.worker || r.sourceEdit || r.apply.disabled) return;
    const job = (r.worker = jobFor(r));
    const method = r.methodSelect.selectedOptions[0].text;
    const progress = ctx.host?.startRun?.();
    job.onSamplingProgress = (f: number, phase: string) => {
      progress?.(f);
      r.progress = Math.round(100 * f);
      r.status = phase || 'Sampling';
      $$('[data-prog="' + r.id + '"]').forEach((el) => (el.value = String(r.progress)));
      $$('[data-live="' + r.id + '"]').forEach((el) => (el.textContent = r.status + ' · ' + r.progress + '%'));
    };
    r.error = '';
    r.status = 'Preparing ' + method;
    r.progress = 0;
    render();
    try {
      const result = await getMeasure(job, r.name);
      if (job !== r.worker) return;
      accept(r, result);
      r.method = method;
      r.fitted = { ...job.inferenceOpts, seed: job.inferenceOpts.seed ?? job.rootSeed, sampleCount: job.SAMPLE_COUNT };
      r.derived.clear();
      r.failures.clear();
    } catch (e) {
      if (job === r.worker)
        r.error =
          method +
          ' · ' +
          errorText(e) +
          (r.fit ? ' The table still shows the previous ' + r.method + ' draws.' : '');
    } finally {
      progress?.(null);
      if (job === r.worker) {
        stop(r);
        render();
      }
    }
  }

  function samplerMenu(r: Model, c: Pick<Ctx, 'inferenceOpts' | 'inferenceByBackend' | 'rootSeed' | 'SAMPLE_COUNT'>) {
    const opts = structuredClone(c.inferenceOpts);
    r.menu = {
      ...r.env,
      currentPlotBindingName: r.name,
      inferenceOpts: opts,
      inferenceByBackend: structuredClone(c.inferenceByBackend || new Map()),
      rootSeed: c.rootSeed,
      SAMPLE_COUNT: c.SAMPLE_COUNT,
    };
    r.control = buildInferenceControl(r.menu, () => compute(r), true, 'inline');
    r.methodSelect = r.control.querySelector<HTMLSelectElement>('select[name=sampler]')!;
    r.apply = r.control.querySelector<HTMLButtonElement>('[data-sample]')!;
    r.methodSelect.setAttribute('aria-label', 'Sampler ' + r.letter);

    r.control.querySelector('button[aria-controls]')!.setAttribute('aria-label', 'Sampler settings ' + r.letter);
    r.control.addEventListener('change', () => {
      updatePending();
      if (changesOpen && host.promptName) {
        const panel = $('.cp-changes');
        if (panel) panel.outerHTML = diffPanel(group, modelDiff(group));
      }
      requestAnimationFrame(wires);
      const current = $('[data-fit="' + r.id + '"]');
      if (current) current.textContent = fitLabel(r);
      if (!r.fit)
        $$('[data-method="' + r.id + '"]').forEach(
          (el) => (el.textContent = r.methodSelect.selectedOptions[0]?.textContent || ''),
        );
    });
    r.control.addEventListener('click', () => requestAnimationFrame(wires));
  }
  const pendingModels = () => group.filter((r) => !r.worker && !queued.has(r) && !r.sourceEdit && !r.fit);
  const busy = () => !!draft || !!mappingEdit || queued.size > 0 || group.some(r => r.worker || r.sourceEdit);
  function updatePending() {
    const button = pane?.querySelector<HTMLButtonElement>('[data-do=all]');
    if (button) button.disabled = pendingModels().some((r) => r.apply.disabled);
  }
  // Only the source and sampler settings survive a change of posterior.
  // Keep the new target separate from pending projections and old draws.
  function modelFor(snapshot: SavedSource, name: string, menu: Parameters<typeof samplerMenu>[1]) {
    const { id, slot, letter, label, path, source, opts, env, execution, workerEnvReset, declarations, targets, revision, project, runName } = snapshot;
    const r = {
      id, slot, letter, label, path, source, opts, env, execution, workerEnvReset, declarations, targets, revision, project, runName,
      name, posterior: posteriorDerivation(env, name),
      derived: new Map(), failures: new Map(), method: 'Viewer draws', error: '',
    } as Model;
    samplerMenu(r, menu);
    const domain = env.derivationsState!.bindings.get(name)?.inferredType?.domain;
    const typed = typedShape(domain);
    if (typed.size) r.schema = typed;
    if (domain?.kind === 'record') r.generated = catalog(r, { fields: domain.fields });
    return r;
  }

  function branchID() {
    const slot = [0, 1, 2, 3, 4, 5].find(i => !group.some(r => r.slot === i)) ?? seq % 6;
    return { id: ++seq, slot, letter: 'M' + seq };
  }
  function pin() {
    const c = ctx;
    syncTarget();
    if (!synced()) {
      notice = 'Wait for the source to parse. Fix any errors before adding the model.';
      render();
      return;
    }
    const targets = choices();
    if (!chosenTarget || !targets.includes(chosenTarget)) {
      notice = 'Select a posterior.';
      render();
      return;
    }
    if (draft) return;
    const name = chosenTarget,
      path = c.currentPath!,
      source = c.currentSource!;
    const opts = workingOpts(c, path);
    const execution = c.currentExecution ?? { source, opts };
    const cache = c.measureCache.get(name);
    const r = modelFor({
      ...branchID(), path, source, targets, opts, execution,
      env: { currentBindings: c.currentBindings, derivationsState: c.derivationsState } as Ctx,
      workerEnvReset: c.workerEnvReset,
      declarations: bindings(), project:displayPath(path).split('/')[0],
    }, name, c);
    if (!cache) {
      r.setup = host.savedSetup?.(path, name, source);
      r.label = r.setup?.label;
    }
    if (cache)
      try {
        accept(r, structuredClone(cache));
        r.fitted = fittedOptions.get(cache);
        if (cache.origin) {
          r.method = cache.origin.method;
          r.label = cache.origin.label;
          r.revision = cache.origin.commit;
        } else if (r.fitted) r.method = r.fitted.backend.toUpperCase();
      } catch (e) {
        r.error = errorText(e);
      }
    group.push(r);
    notice = '';
    edit = false;
    inspect = null;
    draft = null;
    changesOpen = false;
    render();
    return r;
  }
  let savedName = '';
  function capture() {
    const models = group.map(r => {
      const { id, slot, letter, label, path, source, targets, declarations, opts, name, method, fitted, measure } = r;
      const { rootSeed, SAMPLE_COUNT, inferenceOpts, inferenceByBackend } = r.menu;
      return { id, slot, letter, label, path, source, targets, declarations, opts, name, method, fitted, measure,
        setup:r.setup, revision:r.revision, project:r.project, runName:r.runName, quantities:inventory([r]).items.map(q => q.key),
        menu: { rootSeed, SAMPLE_COUNT, inferenceOpts, inferenceByBackend } };
    });
    return { models, seq, wanted, mappings, settings, quantiles, quickPlot, picker, showDifferences, pair };
  }

  function workingOpts(c: Ctx, path: string) {
    const bundle = engineBundle({
      bundleSources:c.currentBundleSources, bundleFiles:c.currentBundleFiles, bundleResolutions:c.currentBundleResolutions,
    });
    const files = host.savedFiles?.(path);
    if (files && bundle) bundle.files = {...files, ...bundle.files};
    return {path, variant:c.currentVariantId, bundle};
  }

  function runSnapshot(mode: RunMode = 'desktop') {
    if (open) {
      if (busy()) throw new Error('Finish the current edit or sample before saving a run.');
      if (!group.length) throw Error('Add a model to Compare first.');
      if (mode === 'desktop' && group.some(r => !r.measure)) throw new Error('Sample each model or download the setup without draws.');
      return packRun({kind:'comparison', ...capture()}, mode);
    }
    const name = ctx.currentPlotBindingName || (mode === 'setup' && chosenTarget);
    if (!synced() || !name) throw new Error('Select a binding in Plots first.');
    const measure = ctx.measureCache.get(name + '|prior') || ctx.measureCache.get(name);
    if (mode !== 'setup' && !measure) throw new Error('Sample this binding or download the setup without draws.');
    const path = ctx.currentPath!;
    const plot = snapshotPanel(ctx, 'plot').plot!;
    const role = isGradientPosterior(ctx, name) ? 'posterior' : 'prior';
    const fitted = mode === 'setup' ? undefined : fittedOptions.get(measure);
    if (fitted) {
      plot.inferenceOpts = fitted;
      plot.sampleCount = fitted.sampleCount ?? ctx.SAMPLE_COUNT;
    }
    const menu = {rootSeed:ctx.rootSeed, SAMPLE_COUNT:fitted?.sampleCount ?? ctx.SAMPLE_COUNT,
      inferenceOpts:fitted || ctx.inferenceOpts, inferenceByBackend:ctx.inferenceByBackend};
    const quantities = measure ? [...sampleShape(measure, name).keys()] : [];
    if (measure && isGradientPosterior(ctx, name)) {
      quantities.push(...generatedColumns(ctx, measure, posteriorDerivation(ctx, name), () => true).keys());
    }
    const setup = host.savedSetup?.(path,name,input());
    const id = (measure as any)?.origin?.id ?? setup?.id;
    return packRun({kind:'plot', plot, models:[{id, name, path, source:input(), opts:workingOpts(ctx,path),
      project:displayPath(path).split('/')[0], role, method:role === 'prior' ? 'Prior' : menu.inferenceOpts.backend,
      fitted, menu, measure, quantities, setup}]}, mode);
  }

  // Supply local defaults only for the next fit. Imported sampler names and
  // settings describe the saved draws even if the sampler is external.
  async function openSnapshot(run: any) {
    const data = await unpackRun(run);
    if (!run.snapshot) return data;
    for (const item of data.models) {
      const options = item.fitted || {backend:''};
      item.menu = {
        rootSeed:options.seed ?? ctx.rootSeed, SAMPLE_COUNT:options.sampleCount ?? ctx.SAMPLE_COUNT,
        inferenceOpts:{...ctx.inferenceOpts, ...options}, inferenceByBackend:new Map(),
      };
    }
    if (data.kind === 'plot') {
      const item = data.models[0];
      await prepareRun(item);
      const {inferenceOpts, SAMPLE_COUNT, rootSeed} = item.menu;
      data.plot = {sampleCount:SAMPLE_COUNT, rootSeed, inferenceOpts, marginalizationCount:ctx.MARGINALIZATION_COUNT,
        rejectionBudget:ctx.REJECTION_BUDGET, recordSelection:null, ...data.plot};
    }
    return data;
  }

  async function prepareRun(item: any, checkEdit = false) {
    const prepared = await prepareDerivations(
      await FlatPPLEngine.prepareSource(item.source, item.opts, () => loadWasmApi(ctx)));
    const { bindings: currentBindings, derivationsState, linkedModuleRegistry, execution } = prepared;
    const error = sourceErrorsFor(prepared)[0] || (checkEdit && prepared.diagnostics.find((d: any) => d.severity === 'error'));
    if (error) {
      const line = error.loc?.start.line;
      throw new Error((line == null ? '' : 'Line ' + (line + 1) + ' · ') + formatDiagnosticMessage(error.message));
    }
    if (!derivationsState) throw new Error('Cannot prepare this revision.');
    if (item.name && !currentBindings.has(item.name)) throw Error('Missing target ' + item.name + '.');
    const env = { currentBindings, derivationsState } as Ctx;
    if (item.role) {
      const role = isGradientPosterior(env, item.name) ? 'posterior' : 'prior';
      const binding = currentBindings.get(item.name);
      if (role === 'prior' && (buildPlotPlan(env, binding)?.mode !== 'samples' ||
          FlatPPLEngine.materialiser.isRecordIidDataset(item.name, derivationsState))) {
        throw Error('Cannot sample ' + item.name + ' as a prior.');
      }
      if ((item.role !== 'auto' && item.role !== role) || (role === 'posterior' && item.measure?.priorRun)) {
        throw Error('Saved role does not match ' + item.name + '.');
      }
      item.role = role;
      if (role === 'prior' && item.measure?.origin) {
        const {draw, seed} = item.measure.origin;
        item.measure.priorRun = {count:draw.length, seed, fresh:false, appendable:false,
          ...item.measure.priorRun, total:draw.length};
      }
    }
    if (item.measure?.origin) {
      const type = derivationsState.bindings.get(item.name)?.inferredType;
      const domain = type?.kind === 'measure' ? type.domain : type;
      if (domain?.kind === 'record' && (!item.measure.fields ||
          Object.keys(item.measure.fields).length !== Object.keys(domain.fields).length)) {
        throw Error('Draw fields do not match ' + item.name + '.');
      }
      const expected = typedShape(domain);
      const actual = sampleShape(item.measure, '');
      for (const [field, shape] of expected) {
        if (!actual.has(field) || (shape !== 'unknown' && actual.get(field) !== shape)) {
          throw Error('Draws do not match ' + item.name + ' at ' + (field || item.name) + '.');
        }
      }
    }
    const workerEnvReset = linkedModuleRegistry ? { __moduleRegistry: linkedModuleRegistry } : {};
    return {env, execution, workerEnvReset};
  }

  // The analysis view reads each scalar in draw order. Only requested
  // generated quantities need a worker. Never pool runs or fit again.
  async function analyzeRun(item: any) {
    const {measure, name, menu, source, path} = item;
    const keys = new Map(listScalarAxes(measure).map(a => [a.key || name, a.samples]));
    if (!keys.size) throw new Error('No numeric draws for ' + name);
    const n = keys.values().next().value!.length;
    const logs = measure.logWeights;
    if (logs?.length && logs.length !== n) throw new Error('Sample and weight lengths differ.');
    const weights = logs?.length && !logs.every((x: number) => x === logs[0])
      ? FlatPPLEngine.histogram.normaliseWeights(logs) : null;
    const prepared = await prepareRun(item);
    const job = jobFor({ ...prepared, menu, source, path });
    const target = measure.priorRun ? priorBindings(job, name, measure).boundary : posteriorDerivation(job, name);
    let active = true;
    const derived = generatedColumns(job, measure, target, () => active);
    const pending = new Map<string, Promise<Float64Array>>();
    async function column(key: string) {
      if (keys.has(key)) return keys.get(key)!;
      const generate = derived.get(key);
      if (!generate) throw new Error('Missing ' + key + ' in ' + name + '.');
      if (!pending.has(key)) pending.set(key, generate().then(value => {
        const samples = value.samples;
        if (samples?.length !== n) throw new Error(key + ' is not a scalar per draw.');
        return samples;
      }));
      return pending.get(key)!;
    }
    return {
      run:item.runName, name, method:item.method, revision:item.revision,
      settings:measure.origin?.settings ?? measure.priorRun ?? item.fitted ?? menu.inferenceOpts,
      diagnostics:measure.diagnostics, n, weights, column,
      keys:[...keys.keys()], generated:[...derived.keys()].filter(k => !keys.has(k)),
      close() { active = false; cancelAllSampling(job); },
    };
  }

  // Git, run folders and saved comparisons all use the same frozen execution.
  // Compile the whole selection before changing the current comparison.
  async function restoreModels(data: any, name: string, append: boolean, stillCurrent?: () => boolean) {
    if (busy()) throw new Error('Finish the current edit or sampling first.');
    const rows: Model[] = append ? [...group] : [];
    let last = append ? seq : 0;
    for (const item of data.models) {
      const {env, execution, workerEnvReset} = await prepareRun(item, !!stillCurrent);
      if (stillCurrent && !stillCurrent()) return;
      const targets = choices(env);
      const target = item.name || (targets.includes(chosenTarget) ? chosenTarget : targets[0]);
      if (!targets.includes(target) || item.measure?.priorRun) {
        throw new Error('Compare requires posterior draws. Open a prior run in Plots.');
      }
      const id = append ? ++last : item.id;
      if (!Number.isSafeInteger(id) || id < 1 || rows.some(r => r.id === id)) throw new Error('Invalid model identifier.');
      const slot = append ? ([0,1,2,3,4,5].find(i => !rows.some(r => r.slot === i)) ?? (id-1)%6) : item.slot;
      if (!Number.isInteger(slot) || slot < 0 || slot > 5) throw new Error('Invalid model slot.');
      const r = modelFor({...item, id, letter:'M' + id, slot, targets, env, workerEnvReset, execution,
        declarations:bindings(env, item.source)}, target, item.menu || ctx);
      r.method = item.method || r.method;
      r.fitted = item.fitted;
      r.setup = item.setup;
      if (item.measure) accept(r, item.measure);
      rows.push(r);
    }
    if (!append) {
      if (!(data.settings instanceof Map) || !(data.wanted instanceof Set) || !Array.isArray(data.quantiles)
          || !data.quantiles.every(Number.isFinite) || !Object.prototype.hasOwnProperty.call(quickPlots, data.quickPlot)) {
        throw new Error('Invalid comparison settings.');
      }
      mappings = readMappings(data.mappings, rows);
      for (const r of group) {
        stop(r);
        if (r.projectionWorker) cancelAllSampling(r.projectionWorker);
      }
      settings.clear();
      data.settings.forEach((v: Settings, k: string) => settings.set(k, v));
      wanted.clear();
      data.wanted.forEach((k: string) => wanted.add(k));
      quantiles = data.quantiles;
      quickPlot = data.quickPlot;
      picker = data.picker;
      showDifferences = !!data.showDifferences;
      pair = data.pair ?? null;
      savedName = name;
    } else {
      picker = true;
      if (!group.length && data.wanted) for (const key of data.wanted) wanted.add(key);
      if (stillCurrent && data.interest && inventory(rows).items.some(a => a.key === data.interest && !a.problem)) {
        wanted.add(data.interest);
      }
    }
    group = rows;
    seq = Math.max(last, ...rows.map(r => r.id));
    inspect = receipt = null;
    qEdit = null;
    qError = search = '';
    edit = changesOpen = false;
    notice = append ? 'Added ' + data.models.length + ' to Compare.' : 'Opened “' + name + '”.';
    if (!open) enterCompare();
    else render();
  }

  async function library(action: 'save' | 'open') {
    if (!host.promptName) return;
    try {
      if (action === 'save') {
        const name = (await host.promptName('Save comparison with sources, inputs and draws', savedName))?.trim();
        if (!name || !await saveComparison(name, capture())) return;
        savedName = name;
        notice = 'Saved “' + name + '” on this computer.';
      } else {
        const record = await openComparison<ReturnType<typeof capture>>(group.length > 0);
        if (!record) return;
        const { name, data } = record;
        await restoreModels(data, name, false);
      }
    } catch (error) {
      notice = errorText(error);
    }
    render();
  }

  function working() {
    const c = ctx,
      names = choices();
    const match = !!chosenTarget && names.includes(chosenTarget),
      ok = synced();
    const existing = group.filter(
      (r) => !r.revision && r.path === c.currentPath && r.source === input() && r.name === chosenTarget,
    );
    const files = host.promptName ? [
      btn('open-comparison', null, null, 'Saved comparisons…', '', 'cp-quiet', busy()),
      btn('save-comparison', null, null, 'Save comparison…', '', 'cp-quiet', busy() || !group.length),
    ].join('') : '';
    const status = !ok
      ? 'Source not ready'
      : !match && chosenTarget
        ? 'Target missing'
        : !match
          ? 'Choose a posterior'
          : draft
            ? 'Apply or discard this edit'
            : existing.length
              ? 'In compare · ' + existing.map((r) => r.letter).join(', ')
              : group.some((x) => x.path === c.currentPath && x.source === input())
                ? 'Other posterior'
                : group.some((x) => x.path === c.currentPath)
                  ? 'New edits'
                  : 'Working model';
    return `<div class="cp-toolbar cp-top">
 <span class="cp-title">${icon('code', 16)} ${esc((c.currentPath && displayPath(c.currentPath).split('/').slice(-2).join('/')) || 'Source')}</span>
 ${match && names.length === 1 ? `<span class="cp-field"><span>Posterior</span><code>${esc(chosenTarget)}</code></span>` : ''}
 <span class="cp-sub" id="cp-status">${status}</span>
 <span class="cp-spacer"></span>
 ${files}
 ${host.canEdit() ? btn('edit', null, 'adjust', edit ? 'Done' : 'Edit model', '', 'cp-quiet', !!draft) : ''}
 </div>${notice ? `<div class="cp-note" role="status">${esc(notice)}</div>` : ''}${edit && host.canEdit() ? editPanel() : ''}`;
  }
  let focusName = '';
  function editPanel() {
    const rows = bindings(),
      chosen = rows.find((x) => x.name === focusName) || rows.find((x) => x.draw) || rows[0];
    if (!chosen && !draft)
      return (
        '<div class="cp-note">Check the source for errors. ' + btn('source', null, 'code', 'Full source') + '</div>'
      );
    const d = draft?.item || chosen;
    focusName = d.name;
    const list = (parts: Declaration[]) =>
      parts
        .map(
          (x) => `<option value="${esc(x.name)}" ${x.name === focusName ? 'selected' : ''}>${esc(x.name)}</option>`,
        )
        .join('');
    return `<div class="cp-edit">
 <div class="cp-flex"><label class="cp-field">Binding <select id="cp-binding" ${draft ? 'disabled' : ''}><optgroup label="Draws">${list(rows.filter((x) => x.draw))}</optgroup><optgroup label="Other bindings">${list(rows.filter((x) => !x.draw))}</optgroup></select></label>
 ${btn('source', null, 'code', 'Full source', '', 'cp-quiet', !!draft)}<span class="cp-spacer"></span>
 ${btn('discard', null, null, 'Discard', '', 'cp-quiet', !draft)}
 ${btn('apply', null, 'check', 'Apply to source', '', 'cp-new', !draft)}</div>
 <textarea id="cp-stmt" rows="${Math.min(7, Math.max(2, d.text.split('\n').length))}" spellcheck="false" aria-label="Edit FlatPPL statement">${esc(draft ? draft.text : d.text)}</textarea>
 <small>Edits change the working source. Apply your edits, then add the model to compare.</small></div>`;
  }
  function selected(rows: Model[], items: Field[]) {
    const result: Quantity[] = [];
    for (const field of items) {
      if (!wanted.has(field.key) || field.problem) continue;
      const columns = rows.map((r) => {
        if (!r.fit) return;
        if (field.mapping || (r.generated?.has(field.key) && !r.schema!.has(field.key))) {
          if (!r.worker) project(r, field);
          return r.derived.get(field.key)?.cols;
        }
        return r.fit.cols;
      });
      // Match the actual sample columns, including one-element vectors and generated arrays.
      const keys = field.shape === 'scalar' ? [field.key] :
        [...(columns.find(c => c)?.keys() ?? [])].filter(k => k.startsWith(field.key + '['));
      if (!keys.length) keys.push(field.key); // Awaiting draws or a generated quantity.
      const old = settings.get(field.key) as (Settings & { index?: number }) | undefined;
      if (keys[0] !== field.key && old?.index != null) {
        // Older comparisons saved one selected component under the field name.
        settings.set(keys[old.index] ?? keys[0], old);
        settings.delete(field.key);
      }
      for (const key of keys) {
        let cfg = settings.get(key);
        if (!cfg) {
          cfg = { op: '>' } as Settings;
          settings.set(key, cfg);
        }
        const data = columns.map(c => c?.get(key));
        const live = data.filter((s): s is Series => !!s);
        const label = field.label + key.slice(field.key.length) + (field.mapping?.unit ? ' (' + field.mapping.unit + ')' : '');
        resolveCuts(cfg, live);
        const q: Quantity = { field, key, cfg, label, data, live, onCutChange(host) {
          setManual(q.cfg);
          const auto = host.querySelector<HTMLButtonElement>('[data-do=auto-cut]')!;
          auto.disabled = false;
          auto.textContent = 'Auto';
          const cell = host.querySelector('.cp-delta-prob');
          const diff = difference(q);
          if (cell && diff) cell.textContent = diff.probability;
        } };
        result.push(q);
      }
    }
    return result;
  }
  function editMappingButton(m: Mapping, text = 'Edit') {
    return `<button type="button" class="cp-quiet" data-do="map" data-map="${m.key}" aria-label="Edit mapping for ${esc(m.name)}" ${mappingEdit ? 'disabled' : ''}>${text}</button>`;
  }
  function mappingPanel() {
    const m = mappingEdit;
    if (!m) return '';
    const fields = group.map(r => {
      const { parameter, inputs, boundary } = mappingScope(r);
      const deterministic = generatedColumns(r.env, inputs, boundary, () => false);
      const keys = [...outputs(r)].filter(([key,v]) => !v.generated || deterministic.has(key))
        .map(([key,v]) => [v.generated ? key : parameter(key), v] as const);
      const list = (title: string, generated: boolean) => {
        const entries = keys.filter(([key,v]) => key && v.generated === generated);
        return entries.length ? `<optgroup label="${title}">${entries.map(([key]) =>
          `<option value="${esc(key)}">${esc(key)}</option>`).join('')}</optgroup>` : '';
      };
      return `<div class="cp-map-row">
        <label for="cp-expr-${r.id}">${named(r)}<span data-map-path="${r.id}" ${r.label ? 'hidden' : ''}> ${esc(modelFile(r, group))}</span></label>
        <input id="cp-expr-${r.id}" data-expr="${r.id}" aria-label="Expression for ${r.letter}" autocomplete="off" spellcheck="false" placeholder="FlatPPL expression" value="${esc(m.expressions[r.id])}">
        <select data-insert="${r.id}" aria-label="Insert field for ${r.letter}"><option value="">Insert field…</option>${list('Parameters', false)}${list('Generated', true)}</select>
      </div>`;
    });
    return `<section class="cp-note cp-mapping" aria-label="Map quantity">
      <fieldset ${m.checking ? 'disabled' : ''}>
        <div class="cp-map-head"><strong>Map quantity</strong>
          <label class="cp-field">Name<input id="cp-map-name" value="${esc(m.name)}" placeholder="Shared name" autocomplete="off"></label>
          <label class="cp-field">Unit<input id="cp-map-unit" value="${esc(m.unit)}" placeholder="Optional" autocomplete="off"></label>
        </div>
        <div>Write one FlatPPL expression per model. Include any unit conversion. Each expression uses values from the same draw.</div>
        ${fields.join('')}
      </fieldset>
      <div class="cp-flex">
        ${m.key ? btn('remove-map', null, 'close', 'Remove mapping', '', 'cp-quiet', m.checking) : ''}
        ${m.error ? `<span class="cp-err" role="alert">${esc(m.error)}</span>` : ''}
        <span class="cp-spacer"></span>${btn('cancel-map', null, null, 'Cancel', '', 'cp-quiet')}
        ${btn('apply-map', null, 'check', m.checking ? 'Checking…' : 'Apply mapping', '', 'cp-primary', m.checking)}
      </div>
    </section>`;
  }

  function clearMapping(key: string) {
    for (const k of settings.keys()) if (k === key || k.startsWith(key + '[')) settings.delete(k);
    for (const r of group) {
      r.derived.delete(key);
      r.failures.delete(key);
    }
  }

  async function applyMapping() {
    const edit = mappingEdit;
    if (!edit || edit.checking) return;
    const name = edit.name.trim(), unit = edit.unit.trim();
    const previous = mappings.find(m => m.key === edit.key);
    let id = 1;
    while (mappings.some(m => m.key === '@' + id)) id++;
    const key = previous?.key ?? '@' + id;
    const expressions = Object.fromEntries(group.map(r => [r.id, (edit.expressions[r.id] ?? '').trim()]));
    const mapping = { key, name, unit, expressions };
    edit.error = '';
    edit.checking = true;
    render();
    try {
      if (!name) throw Error('Name this quantity.');
      if (mappings.some(m => m !== previous && m.name === name)) throw Error('Choose a different mapping name.');
      const rows = group.map(r => ({ r, measure:r.measure }));
      const columns = new Map<Model, { cols: Map<string, Series>; shape: string }>();
      let shape: string | undefined;
      for (const { r } of rows) {
        if (!expressions[r.id]) throw Error('Enter an expression for ' + r.letter + '.');
        const job = jobFor(r);
        try {
          const value = await mappedColumn(r, mapping, job);
          if (edit !== mappingEdit || !mounted) return;
          if (shape && value.shape && shape !== value.shape) throw Error('Shape ' + value.shape + ' does not match ' + shape + '.');
          shape ??= value.shape;
          if (value.cols) columns.set(r, value);
        } catch (e) {
          throw Error(r.letter + ' · ' + errorText(e));
        } finally {
          cancelAllSampling(job);
        }
      }
      if (rows.length !== group.length || rows.some(({r,measure},i) => group[i] !== r || measure !== r.measure))
        throw Error('The models changed. Apply again.');
      if (previous) {
        if (previous.unit !== unit) clearMapping(key);
        mappings[mappings.indexOf(previous)] = mapping;
      } else mappings.push(mapping);
      for (const [r, value] of columns) {
        r.derived.set(key, value);
        r.failures.delete(key);
      }
      wanted.add(key);
      search = '';
      mappingEdit = null;
    } catch (e) {
      edit.error = errorText(e);
      edit.checking = false;
    }
    render();
  }

  function pickPanel(items: Field[], ready: boolean) {
    if (!picker) return '';
    const usable = items.filter((a) => !a.problem && !a.mapping),
      blocked = items.filter((a) => a.problem && !a.mapping);
    const choice = (a: Field) => {
      const detail = a.problem || (a.shape !== 'scalar' ? a.shape : '');
      const checked = wanted.has(a.key);
      return `<div class="cp-choice" data-name="${esc(a.label)}"><label>
        <input type="checkbox" value="${esc(a.key)}" ${checked ? 'checked' : ''} ${a.problem && !checked ? 'disabled' : ''}>
        <code>${esc(a.label)}</code>${a.mapping?.unit ? `<small>${esc(a.mapping.unit)}</small>` : ''}
        ${detail ? `<small>${esc(detail)}</small>` : ''}
      </label>${a.mapping ? editMappingButton(a.mapping) : ''}</div>`;
    };
    const choices = (title: string, list: Field[]) => list.length
      ? `<section><strong>${title}</strong><div class="cp-choices">${list.map(choice).join('')}</div></section>`
      : '';
    return `<div class="cp-picker-panel"><div class="cp-flex"><strong>Quantities</strong><span class="cp-spacer"></span>${items.length > 8 ? `<input type="search" id="cp-search" value="${esc(search)}" aria-label="Filter quantities" placeholder="Find a quantity">` : ''}${btn('toggle-all', null, null, 'Select all', '', 'cp-quiet')}${btn('pick', null, 'check', 'Done', '', 'cp-new')}</div>
 ${btn('map', null, 'add', 'Map quantity', '', 'cp-map-add', !!mappingEdit)}
 ${choices('Mapped', items.filter(a => a.mapping))}
 ${!ready ? '<small>Sample models without a known shape to see shared quantities.</small>' : !usable.length && !mappings.length ? '<p class="cp-warn">No automatic matches. Map a quantity above.</p>' : ''}
 ${choices(
   'Parameters',
   usable.filter((a) => !a.gen),
 )}${choices(
   'Generated',
   usable.filter((a) => a.gen && !a.mixed),
 )}${choices(
   'Parameter in one model, generated in another',
   usable.filter((a) => a.mixed),
 )}
 ${ready && blocked.length ? `<details><summary>Excluded quantities (${blocked.length})</summary>${choices('', blocked)}</details>` : ''}</div>`;
  }
  let compared: Model[] = [];
  let files: ReturnType<typeof inputDiff> | undefined;
  function revisionLabel(r: Model) {
    return r.revision?.slice(0, 9) || (!r.runName && group.some(m => m.revision && m.path === r.path) ? 'Working copy' : '');
  }
  function diffPanel(rows: Model[], changes: Change[]) {
    if (!changesOpen || rows.length < 2) {
      files = undefined;
      compared = [];
      return '';
    }
    const desktop = !!host.promptName;
    let items = changes;
    if (desktop) {
      if (!files || rows.length !== compared.length || rows.some((r, i) => r !== compared[i])) {
        files = inputDiff(rows);
        compared = rows.slice();
      }
      const draws = new Set(rows.flatMap(r => r.declarations.filter(d => d.draw).map(d => d.name)));
      items = [...samplerDiff(rows), ...changes.map(d => ({...d, key:(draws.has(d.key) ? 'Draw · ' : 'Binding · ') + d.key})), ...files.changes];
    }
    const header = (r: Model) => [r.runName || displayPath(r.path), revisionLabel(r)].filter(Boolean).join(' · ');
    return `<div class="cp-scroll cp-changes${desktop ? ' cp-inputs' : ''}">${!items.length ? '<p>Same bindings, inputs and sampler settings.</p>' : `
      <table><thead><tr><th>${desktop ? 'Change' : 'Binding'}</th>${rows.map(r => `<th>${named(r)} ${esc(header(r))}</th>`).join('')}</tr></thead>
      <tbody>${items.map(d => `<tr><th>${esc(d.key)}</th>${d.text.map(t => `<td>${t != null ? `<pre>${esc(t)}</pre>` : '—'}</td>`).join('')}</tr>`).join('')}</tbody></table>`}
      ${files?.truncated ? '<p>Only the first 50 input changes appear here.</p>' : ''}</div>`;
  }
  function replaceModel(r: Model, next: Model) {
    if (r.projectionWorker) cancelAllSampling(r.projectionWorker);
    group[group.indexOf(r)] = next;
    if (inspect === r) inspect = next;
    if (snapshot?.model === r) snapshot.model = next;
  }

  function sourceOptions(r: Model, source: string) {
    const bundle = r.opts.bundle;
    return bundle && Object.prototype.hasOwnProperty.call(bundle.sources, r.path)
      ? { ...r.opts, bundle: { ...bundle, sources: { ...bundle.sources, [r.path]: source } } }
      : r.opts;
  }

  async function applySource(r: Model) {
    const change = r.sourceEdit;
    if (!change || change.checking || r.worker) return;
    change.checking = true;
    change.error = '';
    render();
    try {
      const source = change.text;
      const opts = sourceOptions(r, source);
      const prepared = await prepareRun({ source, opts }, true);
      // The user can keep typing while an older edit compiles.
      if (change !== r.sourceEdit || !group.includes(r)) return;
      const targets = choices(prepared.env);
      if (!targets.length) throw new Error('This source has no posterior to sample.');
      const name = targets.includes(r.name) ? r.name : targets[0];
      const next = modelFor({ ...r, ...prepared, source, opts, targets, revision: undefined, runName: undefined,
        declarations: bindings(prepared.env, source) }, name, r.menu);
      replaceModel(r, next);
    } catch (error) {
      change.checking = false;
      change.error = errorText(error);
    }
    render();
  }

  function applySourceEdit() {
    if (inspect) return applySource(inspect);
  }

  function details(r: Model) {
    const f = r.fitted;
    const change = r.sourceEdit;
    const actions = host.canEdit('branch') ? btn('discard-source', r, null, 'Discard', '', 'cp-quiet', !change) +
      btn('apply-source', r, 'check', change?.checking ? 'Checking…' : 'Apply to ' + r.letter,
        '', 'cp-new', !change || change.checking || !!r.worker) : '';
    return `<div class="cp-flex">${named(r)}<strong>${esc(displayPath(r.path))}</strong><span class="cp-spacer"></span>
 ${change && r.worker ? '<span>Wait for sampling or stop it to apply.</span>' : change && r.fit ? '<span>Applying clears this fit.</span>' : ''}${actions}${btn('info', r, 'close', '', 'Close source', 'cp-quiet')}</div>
 ${change?.error ? `<div class="cp-err" role="alert">${esc(change.error)}</div>` : ''}
 ${r.fit ? `<p>${esc(r.method)} · ${r.fit.retained.toLocaleString('en-US')} draws${f ? ` · seed ${esc(f.seed)}${f.backend === 'nuts' ? ' · ' + esc(f.metric) + ' metric' : ''}` : ''}</p><div class="cp-details-stats" data-stats="${r.id}"></div>` : ''}`;
  }
  let snapshot: { model: Model; editor: ReturnType<ComparisonHost['mountEditor']> } | null = null;
  function showSnapshot() {
    // Detaching CodeMirror between deletion and insertion can drop pasted text in Firefox.
    const container = $('#cp-inspector');
    if (snapshot && snapshot.model !== inspect) {
      snapshot.editor.destroy();
      container.replaceChildren();
      snapshot = null;
    }
    if (!inspect) return;
    if (!snapshot) {
      container.innerHTML = `<section class="cp-inspect"><div id="cp-details"></div>
        <div class="cp-source" role="region" aria-label="Source for ${inspect.letter}"></div></section>`;
      snapshot = { model: inspect, editor: mountSource(inspect) };
    }
    $('#cp-details').innerHTML = details(inspect);
  }
  function mountSource(model: Model) {
    return host.mountEditor($('.cp-source'), {
      initialSource: model.sourceEdit?.text ?? model.source,
      initialReadOnly: !host.canEdit('branch'),
      lintBundle: () => model.opts.bundle && { ...model.opts.bundle, primaryPath: model.path },
      onSave: applySourceEdit,
      onChange(text: string) {
        const r = snapshot!.model;
        const previous = r.sourceEdit;
        r.sourceEdit = text === r.source ? undefined : { text };
        if (r.sourceEdit) queued.delete(r);
        if (!!previous !== !!r.sourceEdit || previous?.error || previous?.checking) queueMicrotask(render);
      },
    });
  }
  function diagnostics(r: Model) {
    const f = r.fit;
    if (!f) return '';
    const d = r.measure.diagnostics;
    if (d?.stopReason && d.iterations != null) {
      const label =
        d.stopReason === 'stable'
          ? 'shift below tolerance'
          : d.stopReason === 'stalled'
            ? 'search stalled'
            : 'update limit';
      return (
        '<small class="' +
        (d.stopReason === 'stable' ? '' : 'cp-warn') +
        '">' +
        esc(d.iterations) +
        ' updates · ' +
        label +
        '</small>'
      );
    }
    const words = [
      f.weighted ? 'weighted' : '',
      Number.isFinite(f.rhat) ? 'max R̂ ' + f.rhat.toFixed(3) : '',
      Number.isFinite(f.ess) ? 'min ESS ' + Math.round(f.ess) : '',
      f.div != null ? f.div + ' divergences' : '',
    ];
    return `<small class="${f.div || f.rhat > 1.01 || f.ess < 400 ? 'cp-warn' : ''}">${words.filter(Boolean).join(' · ')}</small>`;
  }
  function options(map: Record<string, string>, chosen: string) {
    return Object.entries(map)
      .map(([v, label]) => `<option value="${esc(v)}" ${chosen === v ? 'selected' : ''}>${esc(label)}</option>`)
      .join('');
  }
  function sampler(r: Model) {
    if (queued.has(r))
      return `<div class="cp-flex"><span class="cp-busy">Queued · ${esc(r.methodSelect.selectedOptions[0].text)}</span>${btn('stop', r, 'close', 'Cancel')}</div>`;
    if (r.worker)
      return `<div class="cp-flex"><div class="cp-busy"><span data-live="${r.id}">${esc(r.status)}</span><progress max="100" value="${r.progress}" data-prog="${r.id}"></progress></div>${btn('stop', r, 'stop', 'Stop')}</div>`;
    return `<fieldset class="cp-run" data-sampler="${r.id}" ${r.sourceEdit ? 'disabled' : ''}></fieldset>`;
  }
  function branchActions(r: Model) {
    return `<details class="cp-actions" id="cp-actions-${r.id}">
      <summary aria-label="Branch actions ${r.letter}" title="Branch actions">•••</summary>
      <div>
        ${host.openCopy ? btn('open-copy', r, null, 'Open in editor', '', 'cp-quiet', !!draft || !!r.sourceEdit) : ''}
        ${btn('inspect', r, null, 'Inspect', '', 'cp-quiet', !!r.sourceEdit)}
        ${btn('duplicate', r, null, 'Duplicate', '', 'cp-quiet', !!r.sourceEdit)}
        ${btn('remove', r, null, 'Remove', '', 'cp-quiet')}
      </div>
    </details>`;
  }
  function modelFile(r: Model, rows: Model[]) {
    const path = displayPath(r.path).split('/');
    let n = 1;
    while (n < path.length && rows.some(x =>
      x.path !== r.path && displayPath(x.path).split('/').slice(-n).join('/') === path.slice(-n).join('/')))
      n++;
    return path.slice(r.runName ? -1 : -n).join('/');
  }
  function runTitle(r: Model, rows: Model[], changes: Change[]) {
    const title = [modelFile(r, rows), revisionLabel(r), r.runName].filter(Boolean).join(' · ');
    const idx = rows.indexOf(r);
    const edits = changes.filter((d) => d.text[idx]).map((d) => d.text[idx]);
    const target = r.targets.length > 1
      ? `<select id="cp-target-${r.id}" data-posterior="${r.id}" aria-label="Posterior ${r.letter}"
          title="Choose the posterior for ${r.letter}" ${r.worker || queued.has(r) || r.sourceEdit ? 'disabled' : ''}>${
            options(Object.fromEntries(r.targets.map(k => [k, k])), r.name)
          }</select>`
      : `<code>${esc(r.name)}</code>`;
    return `<div class="cp-flex cp-name">${badge(r)}
 <input id="cp-name-${r.id}" data-rename="${r.id}" aria-label="Rename ${r.letter}" title="Rename ${r.letter} · ${esc(displayPath(r.path))}" placeholder="${esc(title)}" value="${esc(r.label)}" autocomplete="off">
 ${btn('info', r, 'code', r.sourceEdit ? 'Draft' : '', 'Source ' + r.letter, r.sourceEdit ? 'cp-new' : 'cp-quiet')}${branchActions(r)}</div>
 <div class="cp-flex cp-id"><span data-path="${r.id}" ${r.label ? '' : 'hidden'} title="${esc(displayPath(r.path))}">${esc(title)}</span>${target}${r.schema ? `<span>· ${r.schema.size} ${r.schema.size === 1 ? 'field' : 'fields'}</span>` : ''}</div>
 ${edits.length && edits.length < 5 ? `<div class="cp-edits">${edits.map((t) => `<code title="${esc(t)}">${esc(t)}</code>`).join('')}</div>` : ''}`;
  }
  function fitLabel(r: Model) {
    if (!r.worker && (!r.fitted || !samplerDiff([r, { ...r, fitted: undefined }]).length)) return r.method;
    const method = r.methodSelect.selectedOptions[0]?.textContent;
    return `Showing ${r.method} · ${method === r.method ? 'Settings' : method} pending`;
  }
  function result(r: Model, i: number, qs: Quantity[]) {
    const error = r.error ? `<div class="cp-err">${esc(r.error)}</div>` : '';
    const summary = r.fit
      ? `<div class="cp-bits"><span><span data-fit="${r.id}">${esc(fitLabel(r))}</span> · ${r.fit.retained.toLocaleString('en-US')} draws</span>${diagnostics(r)}</div>`
      : '';
    const lines = qs
      .map((q) =>
        r.failures.has(q.field.key)
          ? `<div class="cp-err">${esc(r.failures.get(q.field.key))}</div>`
          : q.data[i]
            ? `<div class="cp-pair"><code>${esc(q.label)}</code><span>mean <b>${fmt(q.data[i].mean)}</b></span></div>`
            : '',
      )
      .join('');
    return error + summary + (lines && !r.worker ? `<div class="cp-means">${lines}</div>` : '') + sampler(r);
  }

  function wires() {
    if (!mounted || !open) return;
    placeCutLabels(pane);
    const c = pane.querySelector('.cp-flow');
    if (!c) return;
    const svg = c.querySelector('.cp-wires')!,
      box = c.getBoundingClientRect(),
      left = c.querySelector('.cp-shared')!.getBoundingClientRect();
    const x = left.right - box.left,
      y = left.top - box.top + left.height / 2;
    svg.innerHTML = Array.from(c.querySelectorAll('.cp-model'))
      .map((n, i) => {
        const rect = n.getBoundingClientRect(),
          u = rect.left - box.left,
          v = rect.top - box.top + rect.height / 2;
        if (u < x) return '';
        return `<path d="M${x} ${y} C ${x + (u - x) * 0.55} ${y} ${x + (u - x) * 0.45} ${v} ${u} ${v}" fill="none" stroke="${color(group[i])}" stroke-width="1.6"/><circle cx="${u}" cy="${v}" r="3" fill="${color(group[i])}"/>`;
      })
      .join('');
  }

  function revisions(rows: Model[], qs: Quantity[], changes: Change[], choices: string) {
    const pending = pendingModels();
    const sameSource = rows.every(r => r.source === rows[0].source);
    const summary = sameSource && rows.some(r => r.name !== rows[0].name) ? 'Different posteriors' : 'Same bindings';
    const head = `<div class="cp-toolbar cp-pins-head"><strong>${group.length} ${group.length === 1 ? 'model' : 'models'}</strong>
 ${(host.promptName && rows.length > 1) || changes.length ? btn('changes', null, 'code', changesOpen ? 'Hide changes' : host.promptName ? 'Show changes' : changes.length + ' changed binding' + (changes.length > 1 ? 's' : ''), '', 'cp-quiet') : rows.length > 1 ? `<span>${summary}</span>` : ''}
 <span class="cp-spacer"></span>${queued.size ? btn('clear-queue', null, 'close', 'Clear queue (' + queued.size + ')', '', 'cp-quiet')
   : pending.length > 1 ? btn('all', null, 'run', 'Sample pending', '', 'cp-primary') : ''}</div>`;
    const main = `<div class="cp-board"><div class="cp-flow">
    <article class="cp-shared cp-card">${
      choices ||
      `<strong>Shared quantities</strong>
    ${qs.length ? unique(qs.map(q => q.field)).map((a) => `<code>${esc(a.label)}${a.shape.startsWith('[') ? ' ' + esc(a.shape) : ''}</code>`).join('') : '<span>Choose shared parameters or generated quantities.</span>'}
    ${btn('pick', null, 'adjust', 'Choose quantities', '', 'cp-new')}`
    }</article>
    <div class="cp-stack">${rows
      .map(
        (r, i) => `<div class="cp-chain" style="--ink:${color(r)}">
     <article class="cp-model cp-card">${runTitle(r, rows, changes)}</article>
     <div class="cp-connection"></div><article class="cp-card cp-result">${result(r, i, qs)}</article>
    </div>`,
      )
      .join('')}</div>
    <svg class="cp-wires" aria-hidden="true"></svg></div></div>`;
    return head + main;
  }
  function warnings(rows: Model[], items: Field[], ready: boolean, qs: Quantity[]) {
    if (!ready) return '';
    const messages = [...wanted].flatMap(key => {
      const field = items.find(a => a.key === key);
      if (field && !field.problem) return [];
      return [esc(field?.label ?? key) + ' · ' + esc(field?.problem || 'Absent from all models')
        + (field?.mapping ? ' ' + editMappingButton(field.mapping, 'Edit mapping') : '')];
    });
    const none = !items.some((a) => !a.problem);
    const diff = unique(rows.map(signature)).length > 1 && qs.some(q => !q.field.mapping);
    const changed = unique(qs.map(q => q.field)).filter((a) => a.varies);
    return `${none || messages.length || diff ? `<div class="cp-note ${none || messages.length ? 'cp-warn' : ''}">${none ? 'No shared quantities. Use Map quantity to define one.' : diff ? 'Automatic matches use the same name and shape. Check their meaning and units.' : ''}${messages.length ? ' Not compared · ' + messages.join(' / ') : ''}</div>` : ''}
 ${changed.length ? `<section class="cp-note"><span class="cp-warn">Definitions differ. Check the meaning and units before comparing.</span>${changed.map((q) => rows.map((r) => `<div class="cp-formula">${named(r)} <code>${esc(sourceOf(r, q.key) || q.label)}</code></div>`).join('')).join('')}</section>` : ''}`;
  }
  function differences() {
    if (group.length < 2 && !pair) return '';
    const button = `<button type="button" class="cp-quiet" data-do="differences" aria-pressed="${showDifferences}">Differences</button>`;
    if (!showDifferences || !pair) return button;
    const select = (i: 0 | 1) => {
      const current = pair![i];
      const choices = group.map(r => `<option value="${r.id}" data-model-label="${r.id}" ${current === r.id ? 'selected' : ''} ${pair![1 - i] === r.id ? 'disabled' : ''}>${esc(modelLabel(r))}</option>`);
      return `<select data-pair="${i}" aria-label="Difference ${i ? 'to' : 'from'}">${current ? '' : '<option value="">Choose model</option>'}${choices.join('')}</select>`;
    };
    return button + `<span class="cp-flex cp-difference-pair">From ${select(0)}
      ${btn('swap', null, 'swap', '', 'Swap difference direction', 'cp-quiet', !pair[0] || !pair[1])} to ${select(1)}</span>`;
  }
  const signed = (x: number) => (x > 0 && Number.isFinite(x) ? '+' : '') + fmt(x);
  function difference(q: Quantity) {
    if (!showDifferences || !pair) return;
    const [i, j] = pair.map(id => group.findIndex(r => r.id === id));
    const a = q.data[i], b = q.data[j];
    if (!a || !b) return;
    return { a, b, label: group[j].letter + ' − ' + group[i].letter,
      probability: signed(100 * (prob(b, q.cfg) - prob(a, q.cfg))) + ' pp' };
  }
  function differenceRow(q: Quantity) {
    const diff = difference(q);
    if (!diff) return '';
    const { a, b, label, probability } = diff;
    return `<tfoot><tr><th scope="row">${label}</th><td></td><td>${signed(b.mean - a.mean)}</td><td>${signed(b.sd - a.sd)}</td>
      ${quantiles.map(p => `<td>${signed(b.q(p) - a.q(p))}</td>`).join('')}<td class="cp-delta-prob" title="Change in percentage points">${probability}</td></tr></tfoot>`;
  }
  function qControls() {
    return `<form id="cp-qform" class="cp-toolbar">
 <label class="cp-field cp-quick"><strong>Quick plot</strong><select id="cp-plot-type">${options(quickPlots, quickPlot)}</select></label>
 <label for="cp-qs"><strong>Quantiles</strong></label>
 <input id="cp-qs" aria-label="Custom quantiles" value="${esc(qEdit ?? quantiles.join(', '))}" placeholder="Separate with commas" autocomplete="off">
 <select aria-label="Quantile presets" id="cp-preset">${options(quantileSets, '')}</select>
 <button class="cp-new" type="submit">Apply</button>${differences()}${qError ? `<span class="cp-err" role="alert">${esc(qError)}</span>` : ''}</form>`;
  }
  function setQuantiles(s: string) {
    const levels = parseQuantiles(s);
    if (!levels) {
      qError = 'Enter quantiles from 0 to 1.';
      qEdit = s;
    } else {
      quantiles = levels;
      qError = '';
      qEdit = null;
    }
    render();
  }
  // Quick and expanded plots share one distribution and threshold per quantity.
  const largePlots = { off: 'Off', density: 'Histogram', kde: 'KDE', ecdf: 'ECDF', qq: 'Q–Q' };
  let quickPlot: keyof typeof quickPlots = 'violin';

  const bounds = (series: Series[], p0?: number, p1?: number) => plotBounds(series, quantiles, p0, p1);
  function dragCut(e: PointerEvent) {
    const graph = (e.target as Element).closest<HTMLElement>('.cp-graph,.cp-forest');
    if (!graph) return;
    const host = graph.closest<HTMLElement>('.cp-output')!;
    dragThreshold(e, host, graph, chartState.find(q => q.key === host.dataset.key)!);
  }
  function ticks(lo: number, hi: number) {
    return `<div class="cp-axis">${[0, 0.25, 0.5, 0.75, 1].map((t) => `<span style="left:${100 * t}%">${fmt(lo + t * (hi - lo))}</span>`).join('')}</div>`;
  }
  function inlinePlots(q: Quantity) {
    return distributionRows(q, quickPlot, quantiles, (lo, hi) => mark(q, lo, hi)).plots;
  }
  function plotFrame(
    q: Quantity,
    lo: number,
    hi: number,
    y0: number,
    y1: number,
    paths: string,
    caption: string,
    legend: string,
    qq = false,
  ) {
    const guides = [0, 0.25, 0.5, 0.75, 1]
      .map((t) => `<div class="cp-hline" style="bottom:${100 * t}%"><span>${fmt(y0 + t * (y1 - y0))}</span></div>`)
      .join('');
    const slider = qq
      ? ''
      : mark(q, lo, hi) +
        `<input type="range" class="cp-drag" min="${lo}" max="${hi}" step="any" value="${q.cfg.cut}" data-key="${esc(q.key)}" aria-label="Probability threshold for ${esc(q.label)}">`;
    return `<figure class="cp-large ${qq ? 'cp-qq' : ''}">
   <figcaption>${caption}${legend}</figcaption>
   <div class="cp-graph"${qq ? '' : ' title="Drag the threshold. Hold Shift for finer control."'}>${guides}
   <svg ${qq ? '' : 'viewBox="0 0 400 400" preserveAspectRatio="none"'} role="img" aria-label="${largePlots[q.cfg.plot!]} · ${esc(q.label)}">${paths}</svg>
   ${ticks(lo, hi)}${slider}</div>
 </figure>`;
  }
  function qqPlot(q: Quantity, rows: Model[]) {
    const live = rows.filter((r, i) => q.data[i]);
    if (live.length < 2) return '<div class="cp-note">Q–Q needs draws from two models.</div>';
    let x = live.find((r) => r.id === q.cfg.qqX),
      y = live.find((r) => r.id === q.cfg.qqY);
    if (live.length === 2) {
      x ??= live.find((r) => r !== y);
      y = live.find((r) => r !== x);
    }
    const select = (axis: string, selected?: Model) =>
      `<label class="cp-field">${axis} model<select data-setting="qq${axis}" data-previous="${selected?.id || 0}">${selected ? '' : '<option value="">Select</option>'}${live.map((r) => `<option value="${r.id}" data-model-label="${r.id}" ${r === selected ? 'selected' : ''}>${esc(modelLabel(r))}</option>`).join('')}</select></label>`;
    const pair = `<div class="cp-qq-pair">${select('X', x)}${select('Y', y)}</div>`;
    if (!x || !y || x === y)
      return pair + '<div class="cp-note">Choose two different models to compare their quantiles.</div>';
    const a = q.data[rows.indexOf(x)]!,
      b = q.data[rows.indexOf(y)]!;
    const [lo, hi] = bounds([a, b]),
      coord = (v: number) => (100 * (v - lo)) / (hi - lo);
    const levels = unique([...Array.from({ length: 99 }, (_, i) => (i + 1) / 100), ...quantiles]).sort(
      (a, b) => a - b,
    );
    const dots = levels
      .map((p) => {
        const u = a.q(p),
          v = b.q(p),
          highlight = quantiles.includes(p);
        return `<circle cx="${coord(u)}%" cy="${100 - coord(v)}%" r="${highlight ? 4.7 : 2.3}" class="${highlight ? 'cp-highlight' : ''}"><title>Q${p} · ${x.letter} ${fmt(u)} · ${y.letter} ${fmt(v)}</title></circle>`;
      })
      .join('');
    const paths = `<line x1="0" y1="100%" x2="100%" y2="0" class="cp-equal"/>${dots}`;
    return plotFrame(q, lo, hi, lo, hi, paths, pair, '<span>Dashed line · equal quantiles</span>', true);
  }
  function bandwidthControl(q: Quantity, smooth: ReturnType<typeof curves>) {
    const hint = smooth.factor === 1 ? 'Auto' : 'Auto × ' + smooth.factor;
    const arrows = [1, -1]
      .map(
        (n) =>
          `<button type="button" data-do="step-bandwidth" data-dir="${n}" aria-label="${n > 0 ? 'Increase' : 'Decrease'} bandwidth for ${esc(q.label)}" title="${n > 0 ? 'Increase' : 'Decrease'} by 5% of the default bandwidth" ${smooth.peak ? '' : 'disabled'}>${icon('down', 12)}</button>`,
      )
      .join('');
    return `<span class="cp-field cp-bw">
  <label class="cp-field">Bandwidth<input type="number" data-setting="bandwidth" aria-label="KDE bandwidth for ${esc(q.label)}" inputmode="decimal" min="5e-324" step="any" placeholder="${hint}" value="${q.cfg.bandwidth ?? ''}" title="Arrows adjust each model by 5% of its default. Type a shared bandwidth in the units of ${esc(q.label)}."></label>
  <span class="cp-arrows">${arrows}</span></span>
  <small class="cp-err cp-bw-error">Enter a positive bandwidth.</small>
  <button type="button" class="cp-quiet cp-auto" data-do="auto-bandwidth" title="Use automatic bandwidth per model">Auto</button>`;
  }
  function stepBandwidth(field: HTMLInputElement, direction: number) {
    const host = field.closest<HTMLElement>('.cp-output')!,
      q = chartState.find((q) => q.key === host.dataset.key)!;
    const [lo, hi] = bounds(q.live);
    const defaults = q.live
      .map((a) => autoBandwidth(a, lo, hi))
      .filter((h) => h > 0)
      .sort((a, b) => a - b);
    if (!defaults.length) return;
    if (q.cfg.bandwidth == null) {
      q.cfg.bandSteps = Math.max(-19, (q.cfg.bandSteps || 0) + direction);
      field.value = '';
    } else {
      const i = Math.floor(defaults.length / 2);
      const typical = defaults.length % 2 ? defaults[i] : (defaults[i - 1] + defaults[i]) / 2;
      const h = q.cfg.bandwidth;
      const next = h + (direction * typical) / 20;
      q.cfg.bandwidth = +(next > 0 ? next : h / 2).toPrecision(10);
      field.value = String(q.cfg.bandwidth);
    }
    redrawPlot(host, q, true);
  }
  function redrawPlot(host: HTMLElement, q: Quantity, bandwidth: boolean) {
    if (bandwidth && quickPlot === 'violin') {
      const plots = inlinePlots(q).filter(Boolean);
      host.querySelectorAll('.cp-violin').forEach((el, i) => (el.outerHTML = plots[i]));
    }
    const plot = document.createElement('template');
    plot.innerHTML = largePlot(q, group);
    host.querySelector('.cp-graph')!.replaceWith(plot.content.querySelector('.cp-graph')!);
    if (bandwidth) {
      const field = host.querySelector<HTMLInputElement>('[data-setting=bandwidth]')!;
      field.placeholder = plot.content.querySelector<HTMLInputElement>('[data-setting=bandwidth]')!.placeholder;
      const values = plot.content.querySelectorAll('.cp-band-value');
      host.querySelectorAll('.cp-band-value').forEach((el, i) => (el.textContent = values[i].textContent));
    }
    placeCutLabels(host);
  }
  function largePlot(q: Quantity, rows: Model[]) {
    const type = q.cfg.plot;
    if (type === 'qq') return qqPlot(q, rows);
    const [lo, hi] = bounds(q.live),
      x = (v: number) => (400 * (v - lo)) / (hi - lo);
    const smooth = type === 'kde' ? curves(q, lo, hi) : null;
    const count = q.cfg.bins || 128;
    const hists = type === 'density' ? q.data.map((a) => a && densityBins(a, lo, hi, count)) : null;
    let peak = smooth?.peak || 0;
    if (hists) for (const h of hists) if (h) for (const height of h.values()) peak = Math.max(peak, height);
    const top = type === 'ecdf' ? 1 : (peak || 1) * 1.055,
      y = (v: number) => (400 - (400 * v) / top).toFixed(3);
    const paths = q.data
      .map((a, i) => {
        if (!a) return '';
        const ink = color(rows[i]);
        let path;
        if (hists) {
          path = 'M0 400';
          let next = 0;
          for (const [j, height] of hists[i]!) {
            if (j > next) path += 'V400H' + (j * 400) / count;
            path += 'V' + y(height) + 'H' + ((j + 1) * 400) / count;
            next = j + 1;
          }
          path += 'V400H400';
        } else if (smooth) {
          const line = smooth.lines[i];
          if (!line)
            return `<path d="M${x(a.q(0.5))} 400 V0" stroke="${ink}" stroke-dasharray="3 3" vector-effect="non-scaling-stroke"><title>Point mass at ${fmt(a.q(0.5))}</title></path>`;
          path = 'M' + line.map(([v, h]) => x(v).toFixed(3) + ',' + y(h)).join('L');
        } else {
          // Merge steps that land in the same half pixel on the plot grid.
          path = 'M0 ' + y(a.below(lo, true));
          for (let j = 0; j < a.x.length; j++) {
            if (a.x[j] <= lo || a.x[j] > hi) continue;
            const pos = Math.round(x(a.x[j]) * 2) / 2;
            while (j + 1 < a.x.length && a.x[j + 1] <= hi && Math.round(x(a.x[j + 1]) * 2) / 2 === pos) j++;
            path += 'H' + pos + 'V' + y(a.below(a.x[j], true));
          }
          path += 'H400';
        }
        return `<path d="${path}" fill="${hists ? ink : 'none'}" fill-opacity=".12" stroke="${ink}" stroke-width="1.8" vector-effect="non-scaling-stroke"/>`;
      })
      .join('');
    const bins = hists
      ? `<label class="cp-field">Bins<input type="number" data-setting="bins" aria-label="Histogram bins for ${esc(q.label)}" inputmode="numeric" min="1" max="${Number.MAX_SAFE_INTEGER}" step="1" required value="${count}"><small class="cp-err">Enter a positive whole number.</small></label>`
      : '';
    const bandwidth = smooth ? bandwidthControl(q, smooth) : '';
    const caption =
      type === 'density' ? 'Histogram' : type === 'kde' ? 'Kernel density estimate' : 'Cumulative probability';
    const legend = rows
      .map((r, i) => {
        const a = q.data[i];
        if (!a) return '';
        const detail = !smooth
          ? ''
          : !smooth.lines[i]
            ? 'Point mass at ' + fmt(a.q(0.5))
            : `<span class="cp-band-value" title="Bandwidth for ${r.letter}">${fmt(q.cfg.bandwidth ?? autoBandwidth(a, lo, hi) * smooth.factor)}</span>`;
        return `<span class="cp-legend">${named(r)}${detail}</span>`;
      })
      .join('');
    return plotFrame(
      q,
      lo,
      hi,
      0,
      top,
      paths,
      `<span>${caption} · <code>${esc(q.label)}</code></span>${bins}${bandwidth}`,
      legend,
    );
  }
  function table(q: Quantity, rows: Model[]) {
    const cfg = q.cfg;
    const label = esc(q.label);
    const head = `<div class="cp-toolbar cp-qhead"><strong><code>${label}</code></strong>${q.field.mapping ? editMappingButton(q.field.mapping, 'Edit mapping') : q.field.gen ? '<span>Generated</span>' : ''}<span class="cp-spacer"></span>${
      q.live.length
        ? `<span class="cp-prob-controls"><label class="cp-field">Probability<select data-setting="op" aria-label="Probability condition">${options({ '>': '>', '<': '<', between: 'between' }, cfg.op)}</select></label>
 <input data-setting="cut" type="number" step="any" aria-label="Threshold for ${label}" value="${cutText(cfg.cut)}" title="${esc(cfg.cut)}">${cfg.op === 'between' ? `and <input data-setting="high" type="number" step="any" aria-label="Upper threshold for ${label}" value="${cutText(cfg.high)}" title="${esc(cfg.high)}">` : ''}
 <button type="button" data-do="auto-cut" aria-label="Automatic threshold for ${label}" title="Use the median across fitted models" ${isAuto(cfg) ? 'disabled' : ''}>Auto${isAuto(cfg) && q.live.length < rows.length ? ' · ' + q.live.length + '/' + rows.length : ''}</button></span> <label class="cp-field cp-big-type">Large plot<select data-setting="plot" aria-label="Large plot for ${label}">${options(largePlots, cfg.plot || 'off')}</select></label>`
        : ''
    }</div>`;
    const title = esc(condition(cfg));
    const plots = inlinePlots(q);
    const body = rows
      .map((r, i) => {
        const a = q.data[i];
        return `<tr style="--ink:${color(r)}"><th scope="row">${named(r)} <span data-method="${r.id}">${esc(!r.fit ? r.methodSelect.selectedOptions[0]?.textContent || '' : r.method)}</span>${q.field.mapping ? `<code class="cp-definition">${esc(q.field.mapping.expressions[r.id])}</code>` : ''}</th>
    ${a ? `<td>${plots[i]}</td><td>${fmt(a.mean)}</td><td>${fmt(a.sd)}</td>${quantiles.map((p) => `<td>${fmt(a.q(p))}</td>`).join('')}<td class="cp-prob">${pct(prob(a, cfg))}</td>` : `<td colspan="${quantiles.length + 4}">${esc(r.failures.get(q.field.key) || (queued.has(r) ? 'Queued' : r.worker ? r.status : r.error ? 'Run failed' : r.projecting ? 'Computing' : 'No draws'))}</td>`}</tr>`;
      })
      .join('');
    return `<section class="cp-output" data-key="${esc(q.key)}">${head}${q.live.length ? `<div class="cp-scroll"><table class="cp-stat"><thead><tr><th>Model</th><th>${quickPlots[quickPlot]}</th><th>Mean</th><th>SD</th>${quantiles.map((p) => `<th>Q${p}</th>`).join('')}<th>P(${title})</th></tr></thead><tbody>${body}</tbody>${differenceRow(q)}</table></div>${cfg.plot && cfg.plot !== 'off' ? largePlot(q, rows) : ''}` : ''}</section>`;
  }

  let chartState: Quantity[] = [];
  const visibleChoices = () => $$('.cp-picker-panel > section .cp-choice:not([hidden]) input:enabled');
  function hideChoices() {
    const term = $('#cp-search') ? search.trim().toLowerCase() : '';
    $$('.cp-choice').forEach((el) => (el.hidden = !el.dataset.name!.toLowerCase().includes(term)));
    const toggle = $('[data-do=toggle-all]');
    if (toggle) {
      const shown = visibleChoices();
      toggle.disabled = !shown.length;
      toggle.textContent = shown.length && shown.every(el => el.checked) ? 'Clear all' : 'Select all';
    }
  }
  let receipt: Model | null = null,
    receiptTimer: ReturnType<typeof setTimeout>;
  function confirmAdded(r?: Model) {
    if (!r) return;
    receipt = r;
    clearTimeout(receiptTimer);
    receiptTimer = setTimeout(() => {
      receipt = null;
      outsideControls();
    }, 1900);
    outsideControls();
  }
  // The add action stays in the source toolbar in every layout.
  function outsideControls() {
    if (!mounted) return;
    const viewer = $('#viewer-pane');
    const add = $('#cp-pin-model'),
      target = $('#cp-add-target'),
      jump = $('#cp-jump'),
      tab = $('#cp-tab');
    const count = group.length ? ' (' + group.length + ')' : '';
    tab.textContent = jump.textContent = 'Compare' + count;
    jump.hidden = !viewer.hidden;
    const names = choices();
    const valid = synced() && names.includes(chosenTarget) && !draft;
    const prompt = !chosenTarget ? '<option value="">Select posterior</option>' : '';
    const html = prompt + names.map((k) => '<option>' + esc(k) + '</option>').join('');
    if (target.innerHTML !== html) target.innerHTML = html;
    target.value = chosenTarget;
    target.hidden = names.length < 2;
    target.disabled = !synced() || !!draft;
    if (
      receipt &&
      (!group.includes(receipt) ||
        receipt.name !== chosenTarget ||
        receipt.source !== input() ||
        receipt.path !== ctx.currentPath)
    )
      receipt = null;
    add.disabled = !valid;
    add.classList.toggle('cp-added', !!receipt);
    add.title = draft
      ? 'Apply or discard your pending edit in Compare'
      : !synced()
        ? 'Waiting for valid source'
        : !names.length
          ? 'This model has no posterior'
          : !chosenTarget
            ? 'Choose a posterior first'
            : 'Add ' + chosenTarget + ' to Compare';
    add.innerHTML = receipt
      ? icon('check', 14) + ' Added as ' + receipt.letter
      : icon('add', 14) + ' Add to compare';
  }
  function render() {
    if (!mounted) return;
    syncTarget();
    outsideControls();
    if (!open) return;
    const active = document.activeElement as HTMLInputElement | null,
      restore =
        active && pane.contains(active) && active.id
          ? { id: active.id, a: active.selectionStart, b: active.selectionEnd }
          : null;
    // Source analysis and finished fits can redraw the pane while a menu is open.
    const actions = pane.querySelector('.cp-actions[open]');
    const blocked = $<HTMLDetailsElement>('.cp-picker-panel details')?.open;
    const focusKey = active?.matches('.cp-choice input') ? active.value : null;
    const offsets = $$('.cp-choices, .cp-means').map((el) => el.scrollTop);
    const scroll = pane.scrollTop,
      rows = group,
      { ready, items } = inventory(rows);
    items.push(...mappings.map(m => mappedField(m, rows)));
    const qs = (chartState = selected(rows, items)),
      panel = pickPanel(items, ready);
    const empty = `<section class="cp-blank">${icon('branch', 23)}<strong>Compare posterior quantities</strong><span>Select Add to compare. Choose another posterior, edit the model or open another file, then add the next model.</span><span>Choose the shared quantities here and select a sampler for each model.</span>
 ${btn('files', null, 'code', 'Browse models', '', 'cp-new')}</section>`;
    const message = ctx?.sourceErrors?.[0]?.message;
    const changes = modelDiff(rows);
    $('#cp-setup').innerHTML = working() +
      (message ? `<div class="cp-note cp-err">${esc(message)}</div>` : '') +
      mappingPanel() + (rows.length ? revisions(rows, qs, changes, panel) : empty);
    showSnapshot();
    $('#cp-results').innerHTML = rows.length ? diffPanel(rows, changes) + warnings(rows, items, ready, qs) +
      (qs.length ? qControls() + qs.filter(q => q.live.length).map(q => table(q, rows)).join('') : '') : '';
    for (const mount of Array.from(pane.querySelectorAll<HTMLElement>('[data-stats]')))
      mount.append(byID(mount.dataset.stats).stats!);
    for (const mount of Array.from(pane.querySelectorAll<HTMLElement>('[data-sampler]')))
      mount.append(byID(mount.dataset.sampler).control);
    updatePending();
    if (actions) {
      const menu = $<HTMLDetailsElement>('#' + actions.id);
      if (menu) {
        menu.open = true;
        if (active && actions.contains(active)) {
          const selector = active.dataset.do ? `[data-do="${active.dataset.do}"]` : 'summary';
          menu.querySelector<HTMLElement>(selector)?.focus({ preventScroll: true });
        }
      }
    }
    if (blocked && $<HTMLDetailsElement>('.cp-picker-panel details'))
      $<HTMLDetailsElement>('.cp-picker-panel details').open = true;
    pane.scrollTop = scroll;
    if (restore) {
      const el = document.getElementById(restore.id) as HTMLInputElement | null;
      el?.focus({ preventScroll: true });
      if (el && restore.a != null) el.setSelectionRange(restore.a, restore.b);
    }
    hideChoices();
    $$('.cp-choices, .cp-means').forEach((el, i) => (el.scrollTop = offsets[i] || 0));
    if (focusKey != null)
      $$('.cp-choice input')
        .find((el) => el.value === focusKey)
        ?.focus({ preventScroll: true });
    wires();
  }

  let previousLayout: string | null | undefined;
  function enterCompare() {
    previousLayout = $('#app').dataset.mainPane;
    layout();
    showCompare(true);
    $('#cp-tab').focus({ preventScroll: true });
  }
  function leaveCompare(toViewer = false) {
    showCompare(false);
    if (previousLayout === 'split' || (previousLayout === 'source' && !toViewer)) {
      if ($('#source-pane').hidden) $('#show-source-btn').click();
      if (previousLayout === 'source' && !$('#viewer-pane').hidden) $('#show-viewer-btn').click();
    }
    previousLayout = null;
    if ($('#viewer-pane').hidden) $('#cp-jump').focus({ preventScroll: true });
  }
  function showCompare(value: boolean) {
    open = value;
    $('#surface-root').classList.toggle('cp-open', open);
    $('#cp-tab').classList.toggle('on', open);
    $('#cp-tab').setAttribute('aria-pressed', String(open));

    pane.hidden = !open;
    host.updateWelcome?.();
    render();
  }
  function layout() {
    const src = $('#show-source-btn'),
      view = $('#show-viewer-btn');
    if (view.getAttribute('aria-pressed') === 'false') view.click();
    if (src.getAttribute('aria-pressed') === 'true') src.click();
    if (innerWidth <= 900 && view.getAttribute('aria-pressed') === 'false') view.click();
  }
  function openSource() {
    const src = $('#show-source-btn');
    host.enable();
    if (src.getAttribute('aria-pressed') === 'false') src.click();
    const d = bindings().find((d) => d.name === focusName);
    if (d) host.reveal(d.line);
  }
  function click(e: Event) {
    const b = (e.target as Element).closest<HTMLButtonElement>('button[data-do]');
    if (!b || b.disabled) return;
    const r = byID(b.dataset.r);
    b.closest('.cp-actions')?.removeAttribute('open');
    notice = '';
    switch (b.dataset.do) {
      case 'map': {
        const m = mappings.find(m => m.key === b.dataset.map);
        mappingEdit = m ? structuredClone(m) : { key:'', name:'', unit:'', expressions:{} };
        render();
        $('#cp-map-name').focus({ preventScroll:true });
        $('.cp-mapping').scrollIntoView({ block:'nearest' });
        return;
      }
      case 'apply-map':
        return void applyMapping();
      case 'remove-map': {
        const key = mappingEdit!.key;
        clearMapping(key);
        wanted.delete(key);
        mappings = mappings.filter(m => m.key !== key);
        mappingEdit = null;
        break;
      }
      case 'cancel-map':
        mappingEdit = null;
        break;
      case 'open-comparison':
        return void library('open');
      case 'save-comparison':
        return void library('save');
      case 'tab':
        return open ? leaveCompare() : enterCompare();
      case 'jump':
        return enterCompare();
      case 'pin':
        return confirmAdded(pin());
      case 'edit':
        edit = !edit;
        break;
      case 'source':
        return openSource();
      case 'files':
        if ($('#toggle-files').getAttribute('aria-expanded') === 'false') $('#toggle-files').click();
        return;
      case 'discard':
        draft = null;
        break;
      case 'apply':
        if (!draft || !host.canEdit()) return;
        if (draft.userSource !== input() || draft.path !== ctx.currentPath) {
          notice = 'The source changed. Discard this edit and start again.';
          break;
        }
        const d = draft;
        draft = null;
        host.replace(d.item.from, d.item.to, d.text);
        break;
      case 'differences':
        showDifferences = !showDifferences;
        pair ??= [group[0].id, group[1].id];
        break;
      case 'swap':
        pair?.reverse();
        break;
      case 'auto-cut':
        useAuto(settings.get(b.closest<HTMLElement>('.cp-output')!.dataset.key!)!);
        break;
      case 'inspect':
        return ctx.inspect.open(r);
      case 'duplicate': {
        // modelFor keeps the frozen input graph and clones the sampler menu.
        const copy = modelFor({ ...r, ...branchID() }, r.name, r.menu);
        group.push(copy);
        for (const m of mappings) if (m.expressions[r.id]) m.expressions[copy.id] = m.expressions[r.id];
        if (mappingEdit) mappingEdit.expressions[copy.id] = mappingEdit.expressions[r.id] ?? '';
        render();
        const field = $('#cp-name-' + copy.id);
        field.focus();
        field.select();
        return;
      }
      case 'open-copy':
        if (host.openCopy && !draft) {
          b.disabled = true;
          void host.openCopy(r).then(() => {
            if (open) leaveCompare();
          }).catch(error => {
            notice = errorText(error);
            render();
          });
        }
        return;
      case 'remove':
        if (pair) {
          if (pair[0] === r.id) pair[0] = null;
          if (pair[1] === r.id) pair[1] = null;
        }
        stop(r);
        if (r.projectionWorker) cancelAllSampling(r.projectionWorker);
        group = group.filter((x) => x !== r);
        for (const m of mappings) delete m.expressions[r.id];
        if (mappingEdit) delete mappingEdit.expressions[r.id];
        if (!group.length) {
          mappings = [];
          mappingEdit = null;
          wanted.clear();
          settings.clear();
          pair = null;
          showDifferences = false;
          savedName = '';
          picker = true;
          changesOpen = false;
          search = '';
          seq = 0;
        }
        if (inspect === r) inspect = null;
        break;
      case 'apply-source':
        return void applySource(r);
      case 'discard-source':
        r.sourceEdit = undefined;
        snapshot?.editor.setSource(r.source);
        break;
      case 'info':
        inspect = inspect === r ? null : r;
        render();
        if (inspect) $('.cp-inspect')?.scrollIntoView({ block: 'nearest' });
        return;
      case 'changes':
        changesOpen = !changesOpen;
        render();
        if (changesOpen) $('.cp-changes')?.scrollIntoView({ block: 'nearest' });
        return;
      case 'toggle-all': {
        const shown = visibleChoices();
        const clear = shown.every(el => el.checked);
        for (const el of shown) {
          if (clear) wanted.delete(el.value);
          else wanted.add(el.value);
        }
        break;
      }
      case 'pick':
        picker = !picker;
        search = '';
        render();
        if (picker) $('.cp-picker-panel')?.scrollIntoView({ block: 'nearest' });
        return;

      case 'all':
        pendingModels().forEach(r => queued.add(r));
        startNext();
        break;
      case 'clear-queue':
        queued.clear();
        break;

      case 'step-bandwidth':
        return stepBandwidth(
          b.closest('figcaption')!.querySelector<HTMLInputElement>('[data-setting=bandwidth]')!,
          +b.dataset.dir!,
        );
      case 'auto-bandwidth': {
        const field = b.closest('figcaption')!.querySelector<HTMLInputElement>('[data-setting=bandwidth]')!;
        field.value = '';
        field.dispatchEvent(new Event('input', { bubbles: true }));
        field.focus();
        return;
      }
      case 'stop':
        stop(r);
        break;
      default:
        return;
    }
    render();
  }
  function change(e: Event) {
    const t = e.target as HTMLInputElement,
      v = t.value;
    if (t.dataset.insert && v) {
      const field = $('#cp-expr-' + t.dataset.insert);
      field.setRangeText(v, field.selectionStart!, field.selectionEnd!, 'end');
      field.dispatchEvent(new Event('input', { bubbles:true }));
      field.focus();
      t.value = '';
      return;
    }
    if (t.dataset.pair != null && pair) {
      pair[t.dataset.pair === '0' ? 0 : 1] = Number(v) || null;
    } else if (t.dataset.posterior) {
      const r = byID(t.dataset.posterior);
      if (!r || r.worker || queued.has(r) || r.sourceEdit || v === r.name || !r.targets.includes(v)) return;
      replaceModel(r, modelFor(r, v, r.menu));
    } else if (t.id === 'cp-binding') focusName = v;
    else if (t.id === 'cp-plot-type') quickPlot = v as keyof typeof quickPlots;
    else if (t.id === 'cp-preset') {
      if (v) setQuantiles(v);
      return;
    } else if (t.matches('.cp-choice input')) {
      if (t.checked) wanted.add(v);
      else wanted.delete(v);
    } else if (t.dataset.setting) {
      const cfg = settings.get(t.closest<HTMLElement>('[data-key]')!.dataset.key!)!,
        k = t.dataset.setting;
      if (k === 'cut' || k === 'high' || k === 'bins' || k === 'bandwidth') return;
      if (k === 'op') cfg.op = v as Settings['op'];
      else if (k === 'plot') cfg.plot = v as Settings['plot'];
      else if (k === 'qqX' || k === 'qqY') {
        const other = k === 'qqX' ? 'qqY' : 'qqX';
        const pair = t.closest('.cp-qq-pair')!;
        const old = +t.dataset.previous!;
        cfg[other] = +pair.querySelector<HTMLSelectElement>('[data-setting="' + other + '"]')!.value;
        if (cfg[other] === +v) cfg[other] = old || undefined;
        cfg[k] = +v;
      }
    } else return;
    render();
  }
  function typing(e: Event) {
    const el = e.target as HTMLInputElement;
    if (mappingEdit && el.id === 'cp-map-name') mappingEdit.name = el.value;
    else if (mappingEdit && el.id === 'cp-map-unit') mappingEdit.unit = el.value;
    else if (mappingEdit && el.dataset.expr) mappingEdit.expressions[+el.dataset.expr] = el.value;
    else if (el.dataset.rename) {
      const row = byID(el.dataset.rename);
      row.label = el.value.trim() || undefined;
      $('[data-path="' + row.id + '"]').hidden = !row.label;
      if (mappingEdit) $('[data-map-path="' + row.id + '"]').hidden = !!row.label;
      $$('[data-label="' + row.id + '"]').forEach(node => node.textContent = row.label ? ' · ' + row.label : '');
      $$('[data-model-label="' + row.id + '"]').forEach(node => node.textContent = modelLabel(row));
      wires();
    } else if (el.id === 'cp-stmt') {
      const item = draft?.item || bindings().find((x) => x.name === focusName);
      if (!item) return;
      if (!draft) draft = { item, userSource: input(), path: ctx.currentPath, text: el.value };
      draft.text = el.value;
      if (draft.text === draft.item.text) draft = null;
      $$('[data-do="apply"],[data-do="discard"]').forEach((b) => (b.disabled = !draft));
      $$('[data-do="edit"],[data-do="source"],[data-do="open-copy"],#cp-binding').forEach((b) =>
        b.disabled = !!draft || !!byID(b.dataset.r)?.sourceEdit);
      outsideControls();
      $('#cp-status').textContent = draft ? 'Apply or discard this edit' : 'Working model';
    } else if (el.dataset.setting === 'bins' || el.dataset.setting === 'bandwidth') {
      if (!el.validity.valid) return;
      const host = el.closest<HTMLElement>('.cp-output')!,
        q = chartState.find((q) => q.key === host.dataset.key)!;
      q.cfg[el.dataset.setting] = el.value === '' ? undefined : el.valueAsNumber;
      if (el.dataset.setting === 'bandwidth') q.cfg.bandSteps = 0;
      redrawPlot(host, q, el.dataset.setting === 'bandwidth');
    } else if (el.type === 'number' && el.closest('.cp-prob-controls')) {
      const host = el.closest<HTMLElement>('.cp-output')!,
        q = chartState.find((q) => q.key === host.dataset.key)!;
      // Firefox rounds valueAsNumber even when the input still holds all digits.
      const value = Number(el.value);
      if (el.value && Number.isFinite(value))
        moveCut(host, q, el.dataset.setting === 'high' ? 'high' : 'cut', value, true);
    } else if (el.id === 'cp-qs') qEdit = el.value;
    else if (el.id === 'cp-search') {
      search = el.value;
      hideChoices();
      wires();
    } else if (el.matches('.cp-drag')) {
      const host = el.closest<HTMLElement>('.cp-output')!,
        q = chartState.find((q) => q.key === el.dataset.key)!;
      moveCut(host, q, 'cut', el.valueAsNumber);
    }
  }

  function refresh() {
    if (!mounted) return;
    if (targetPath !== ctx.currentPath) {
      focusName = '';
      if (!draft) edit = false;
      notice = '';
    }
    render();
  }

  function mount(context: Ctx) {
    ctx = context;
    mounted = true;
    pane = document.createElement('section');
    pane.id = 'cp-pane';
    pane.innerHTML = '<div id="cp-setup"></div><div id="cp-inspector"></div><div id="cp-results"></div>';
    pane.setAttribute('aria-label', 'Compare models');
    $('#main').after(pane);
    $('#header-expr').insertAdjacentHTML('afterend', '<span id="cp-heading">Posterior comparison</span>');
    $('#detach-btn').insertAdjacentHTML(
      'beforebegin',
      '<button id="cp-tab" type="button" aria-controls="cp-pane" data-do="tab">Compare</button>',
    );
    $('#source-toolbar').insertAdjacentHTML(
      'afterend',
      '<span id="cp-tools"><select id="cp-add-target" aria-label="Posterior to compare" hidden></select><button type="button" id="cp-pin-model" class="fp-btn file-action-label" data-do="pin" aria-live="polite"></button></span>',
    );
    $('#source-toolbar').insertAdjacentHTML(
      'afterbegin',
      '<button type="button" id="cp-jump" data-do="jump" class="fp-btn" aria-controls="cp-pane" hidden>Compare</button>',
    );
    $('#cp-add-target').addEventListener('change', (e) => {
      chosenTarget = (e.target as HTMLSelectElement).value;
      render();
    });
    const observeLayout = new MutationObserver(outsideControls);
    observeLayout.observe($('#viewer-pane'), { attributes: true, attributeFilter: ['hidden'] });

    const resize = new ResizeObserver(wires);
    resize.observe(pane);
    for (const target of [pane, $('#cp-tab'), $('#cp-jump'), $('#cp-pin-model')])
      target.addEventListener('click', click);
    $('#view-controls').addEventListener(
      'click',
      (e) => {
        const b = (e.target as Element).closest('#graph-toggle,#plot-toggle,#math-toggle');
        if (b && open) {
          leaveCompare(true);
          if (b.classList.contains('on')) e.stopPropagation();
        }
      },
      true,
    );
    const dismissActions = (e: Event) => {
      for (const menu of pane.querySelectorAll<HTMLDetailsElement>('.cp-actions[open]')) {
        if (!menu.contains(e.target as Node)) menu.open = false;
      }
    };
    document.addEventListener('pointerdown', dismissActions);
    document.addEventListener('focusin', dismissActions);
    pane.addEventListener('change', change);
    pane.addEventListener('toggle', wires, true);
    pane.addEventListener('input', typing);
    pane.addEventListener('pointerdown', dragCut);
    pane.addEventListener('focusin', (e) => {
      const t = e.target as HTMLInputElement;
      if (t.closest('.cp-prob-controls') && t.type === 'number') {
        t.value = t.title;
        t.select();
      }
    });
    pane.addEventListener('focusout', (e) => {
      const t = e.target as HTMLInputElement;
      if (t.dataset.rename) t.defaultValue = t.value = t.value.trim();
      if (t.closest('.cp-prob-controls') && t.type === 'number') t.value = cutText(+t.title);
    });
    pane.addEventListener('keydown', (e) => {
      const el = e.target as HTMLInputElement;
      if (el.matches('.cp-mapping input') && (e.key === 'Enter' || e.key === 'Escape')) {
        e.preventDefault();
        if (e.key === 'Enter') void applyMapping();
        else { mappingEdit = null; render(); }
        return;
      }
      const menu = el.closest<HTMLDetailsElement>('.cp-actions[open]');
      if (menu && e.key === 'Escape') {
        menu.open = false;
        menu.querySelector('summary')!.focus();
        return;
      }
      if (el.dataset.rename && (e.key === 'Enter' || e.key === 'Escape')) {
        e.preventDefault();
        if (e.key === 'Escape') {
          el.value = el.defaultValue;
          el.dispatchEvent(new Event('input', { bubbles: true }));
        }
        el.blur();
        return;
      }
      if (el.dataset.setting === 'bandwidth' && ['ArrowUp', 'ArrowDown'].includes(e.key)) {
        e.preventDefault();
        return stepBandwidth(el, e.key === 'ArrowUp' ? 1 : -1);
      }
      if (!el.matches('.cp-drag') || !['ArrowLeft', 'ArrowRight', 'ArrowUp', 'ArrowDown'].includes(e.key)) return;
      e.preventDefault();
      const q = chartState.find((q) => q.key === el.dataset.key)!;
      const step = ((+el.max - +el.min) / el.clientWidth) * (e.shiftKey ? 0.05 : 1);
      const x = el.valueAsNumber + (['ArrowRight', 'ArrowUp'].includes(e.key) ? step : -step);
      moveCut(el.closest<HTMLElement>('.cp-output')!, q, 'cut', Math.min(+el.max, Math.max(+el.min, x)));
    });
    pane.addEventListener('submit', (e) => {
      e.preventDefault();
      setQuantiles($('#cp-qs').value);
    });

    showCompare(false);
    return function dispose() {
      mounted = false;
      clearTimeout(receiptTimer);
      receipt = null;
      chartState = [];
      document.removeEventListener('pointerdown', dismissActions);
      document.removeEventListener('focusin', dismissActions);
      observeLayout.disconnect();
      resize.disconnect();
      queued.clear();
      for (const r of group) {
        stop(r);
        if (r.projectionWorker) cancelAllSampling(r.projectionWorker);
      }
      snapshot?.editor.destroy();
      snapshot = null;
      $('#surface-root')?.classList.remove('cp-open');
      for (const el of [pane, $('#cp-heading'), $('#cp-tab'), $('#cp-jump'), $('#cp-tools')]) el?.remove();
    };
  }
  return {
    mount,
    refresh,
    runSnapshot, unpackRun:openSnapshot, restoreModels, analyzeRun, applySourceEdit,
    comparing: () => open,
    analysisTools: { sampleSeries, kde, parseQuantiles, prob },
    hasModels: () => group.length > 0,
    closeCompare() { if (open) leaveCompare(true); },
    async refit(original: Model | undefined, target: string, change: Pick<Model, 'source' | 'opts'>, valid: () => boolean, quantity: string) {
      if (original ? !group.includes(original) : !synced()) throw Error('Reopen Inspect on the current source.');
      const path = original?.path ?? ctx.currentPath!;
      const common = { name: target, path, menu: original?.menu ?? ctx, project: original?.project ?? displayPath(path).split('/')[0] };
      const models = [];
      if (!original) {
        const measure = ctx.measureCache.get(target);
        const fitted = measure && fittedOptions.get(measure);
        models.push({ ...common, source: input(), opts: workingOpts(ctx, path), measure: structuredClone(measure),
          fitted, method: measure?.origin?.method ?? fitted?.backend?.toUpperCase() });
      }
      models.push({ ...common, ...change, label: 'Edited' });
      await restoreModels({ models, interest: quantity }, '', true, valid);
    },
    openSaved() {
      if (!mounted || busy()) return;
      if (!open) enterCompare();
      void library('open');
    },
    sourceEdited() {
      notice = '';
      refresh();
    },
    select(name: string | null) {
      if (mounted && !open && name && choices().includes(name)) {
        chosenTarget = name;
        targetPath = ctx.currentPath;
        refresh();
      }
    },
  };
}
