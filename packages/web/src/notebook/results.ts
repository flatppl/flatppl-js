import { mountScratch } from '../scratch.js';
import type { Recipe } from '@flatppl/notebook';
import type { SavedResult } from './files.js';
import type { NotebookModel } from './notation.js';
import * as nbNotation from './notation.js';
import * as nbInputs from './inputs.js';
import { generatedColumns, priorBindings } from '../../../viewer/src/generated-quantities.js';
import { posteriorDerivation } from '../../../viewer/src/util.js';
import { histograms, summaries } from './histograms.js';
import { plotWeights } from '../../../viewer/src/render-overview.js';
import { sampleSeries } from '../../../viewer/src/comparison-stats.js';
import { quantileSets, parseQuantiles } from '../../../viewer/src/distribution-plots.js';
import { getMeasure } from '../../../viewer/src/engine-facade.js';
import { cancelAllSampling } from '../../../viewer/src/worker.js';
import { samplerDefaults, buildInferenceControl, SAMPLING_BACKENDS } from '../../../viewer/src/render-controls.js';
import * as NotebookTable from '../../../viewer/src/render-table.js';
const { esc, math, n } = nbNotation,
  FE = window.FlatPPLEngine;
const button = (action: string, text: any, label = text) =>
  '<button type="button" class="nb-action" title="' +
  label +
  '" aria-label="' +
  label +
  '" data-do="' +
  action +
  '">' +
  text +
  '</button>';
const close = button('close', '×', 'Hide result');
const indices = (count: number, limit: number, full: boolean) =>
  count <= limit || full ? Array.from({ length: count }, (_, i) => i) : [0, 1, -1, count - 2, count - 1];
function value(v: any, full: boolean) {
  if (typeof v === 'number' || typeof v === 'boolean') return math('<mn>' + n(v) + '</mn>');
  if (!v?.shape) return '<code>' + esc(typeof v === 'string' ? v : 'No numeric value') + '</code>';
  const { shape, data, im } = FE.value._logicalDense(v);
  const format = (i: number) =>
    im ? n(data[i]) + (im[i] < 0 ? ' − ' : ' + ') + n(Math.abs(im[i])) + 'i' : n(data[i]);
  if (!shape.length) return math('<mn>' + format(0) + '</mn>');
  const vector = shape.length === 1;
  const [rows, cols] = vector ? [1, shape[0]] : shape;
  if (shape.length > 2)
    return (
      '<span class="nb-dim">' +
      shape.join(' × ') +
      '</span><code>' +
      esc(Array.from(data.slice(0, 12), (_, i) => format(i)).join(', ')) +
      ' …</code>'
    );
  const big = rows > 5 || cols > (vector ? 8 : 5);
  const rr = indices(rows, 5, full),
    cc = indices(cols, vector ? 8 : 5, full);
  const grid = rr
    .map(
      (i) =>
        '<mtr>' +
        cc
          .map((j) => {
            const s = i === -1 ? (j === -1 ? '⋱' : '⋮') : j === -1 ? '⋯' : format(i * cols + j);
            return '<mtd><mn>' + s + '</mn></mtd>';
          })
          .join('') +
        '</mtr>'
    )
    .join('');
  const dims = vector ? shape[0] + ' values' : shape.join(' × ');
  return (
    '<div class="nb-matrix" tabindex="0">' +
    math('<mrow><mo>[</mo><mtable>' + grid + '</mtable><mo>]</mo></mrow>') +
    '</div>' +
    '<span class="nb-dim">' +
    dims +
    '</span>' +
    (big ? button('expand', full ? 'Collapse' : 'Expand') : '')
  );
}

function axisName(model: NotebookModel, title: string) {
  const raw = title;
  const match = /^([A-Za-z_]\w*)(?:\[([0-9]+)\])?$/.exec(raw);
  const c = match && model.byName.get(match[1]);
  if (!match || !c?.formula) return esc(title);
  const tpl = document.createElement('template');
  tpl.innerHTML = c.formula;
  const symbol = tpl.content.querySelector('.nb-lhs [data-flatppl-ref="' + match[1] + '"]');
  if (!symbol) return esc(title);
  const idx = match[2];
  let formula = symbol.outerHTML;
  if (idx) {
    const sub = symbol.localName === 'msub' && symbol.children[1];
    if (sub && sub.lastElementChild?.textContent === 'i' && sub.lastElementChild.previousElementSibling?.textContent === ',') {
      sub.lastElementChild.outerHTML = '<mn>' + idx + '</mn>';
      return '<span class="nb-axis-math" title="' + esc(raw) + '">' + math(symbol.outerHTML) + '</span>';
    }
    if (sub && sub.textContent === 'i')
      formula = symbol.firstElementChild!.outerHTML;
    formula = '<msub>' + formula + '<mn>' + idx + '</mn></msub>';
  }
  return '<span class="nb-axis-math" title="' + esc(raw) + '">' + math(formula) + '</span>';
}

// A point process stores pooled events, not one row per draw.
function checkShape(m: any) {
  if (m.shape === 'ragged') throw Error('This preview needs a fixed number of values per draw.');
  if (m.value?.im || m.im || m.imag) throw Error('Complex samples cannot be summarised here.');
  for (const child of Object.values(m.fields || m.elems || {})) checkShape(child);
}
function summarise(model: NotebookModel, id: string, measure: any, method = '') {
  checkShape(measure);
  const summary = summaries(measure, id, model.values, title => axisName(model, title));
  const d = measure.diagnostics;
  if (d?.method === 'geovi' && (d.linearFit || d.linearDraws)) method = 'geoVI hybrid';
  return { ...summary, method, measure, id };
}
function sampleContext(model: NotebookModel, id: string): any {
  return {
    CONFIG: window.__FLATPPL_CONFIG__,
    rootSeed: 42,
    currentPlotBindingName: id,
    currentSource: model.executable,
    currentPath: model.path,
    currentBundleFiles: model.context.bundleFiles,
    currentBundleSources: model.context.bundleSources,
    currentBundleResolutions: model.context.bundleResolutions,
    currentBindings: model.values.bindings,
    derivationsState: model.values,
    SAMPLER_WORKER_URL: window.__FLATPPL_CONFIG__!.samplerWorkerUrl,
    samplerReqId: 0,
    pendingRequests: new Map(),
    mcmcPool: [],
    samplingGeneration: 0,
    bundleVersion: 1,
  };
}

// Derive columns from the original fitted draws. The same catalogue, worker,
// and weights back the Plots pane. Reuse unchanged generated columns.
function generated(entry: any, model: NotebookModel, stale: boolean) {
  const sample = entry.sample;
  if (!sample?.measure.fields) return '';
  if (entry.generated?.model !== model || stale) {
    const old = entry.generated;
    if (entry.generated) {
      cancelAllSampling(entry.generated.ctx);
      entry.sample = entry.generated.base;
      entry.generated = null;
    }
    if (stale) return '';
    const ctx = sampleContext(model, sample.id);
    const base = entry.sample;
    const boundary = posteriorDerivation(ctx, base.id) ?? priorBindings(ctx, base.id, base.measure).boundary;
    const current = () => visible.get(base.id) === entry && entry.generated?.ctx === ctx && !entry.invalid;
    const columns = generatedColumns(ctx, base.measure, boundary, current);
    const cache = new Map<string, any>();
    for (const [key, values] of old?.cache ?? []) {
      if (columns.has(key) && old.model.stamp(base.id, key) === model.stamp(base.id, key)) cache.set(key, values);
    }
    const picked = new Set<string>([...(old?.picked ?? [])].filter(name => cache.has(name)));
    entry.generated = { model, ctx, base, columns, current, cache, picked, open: old?.open };
    // Refresh only the changed projections on retained draws. The recipe
    // remains selected even when a temporary edit makes a column unavailable.
    if (entry.refresh && !entry.job && entry.selected?.length) {
      const missing = entry.selected.filter((key: string) => columns.has(key) && !picked.has(key));
      if (missing.length) queueMicrotask(async () => {
        for (const key of missing) {
          if (!current() || entry.job || !entry.selected.includes(key)) break;
          if (!picked.has(key)) await toggleGenerated(entry, key, true, entry.refresh);
        }
      });
    }
    if (picked.size) {
      const fields = Object.fromEntries([...picked].map(name => [name, cache.get(name)]));
      entry.sample = summarise(model, base.id, { ...base.measure, fields: { ...base.measure.fields, ...fields } }, base.method);
    }
  }
  const g = entry.generated;
  if (!g.columns.size) return '';
  return (
    '<details class="nb-generated"' +
    (g.open ? ' open' : '') +
    '><summary>Generated quantities' +
    (g.picked.size ? ' (' + g.picked.size + ')' : '') +
    '</summary><div class="nb-checks">' +
    [...g.columns.keys()]
      .map(
        (name) =>
          '<label><input type="checkbox" data-generated="' +
          esc(name) +
          '" aria-label="' +
          esc(name) +
          '"' +
          (g.picked.has(name) ? ' checked' : '') +
          (entry.job || g.busy ? ' disabled' : '') +
          '>' +
          axisName(model, name) +
          '</label>'
      )
      .join('') +
    (g.busy ? 'Computing…' : '') +
    (g.error ? '<span role="alert">' + esc(g.error) + '</span>' : '') +
    '</div></details>'
  );
}
// A table or a note can refer to a run hidden in the reading order.
// Refresh its projections even when there is no control to attach.
export function refreshProjections(entry: any, model: NotebookModel, id: string) {
  if (!entry.sample || !entry.selected?.length || entry.generated?.model === model) return;
  const cell = model.byName.get(id);
  if (!cell || isStale(entry, cell, model)) return;
  entry.invalid = false;
  entry.model = model;
  generated(entry, model, false);
}

async function toggleGenerated(entry: any, name: string, checked: boolean, refresh: () => void, job?: any) {
  const g = entry.generated;
  if (!g?.current() || g.busy || (entry.job && entry.job !== job)) return;
  const { base } = g;
  const next = new Set<string>(g.picked);
  if (checked) next.add(name);
  else next.delete(name);
  g.busy = g.open = true;
  g.error = '';
  refresh();
  try {
    if (checked && !g.cache.has(name)) g.cache.set(name, await g.columns.get(name)());
    if (!g.current()) return;
    const fields = Object.fromEntries([...next].map((k) => [k, g.cache.get(k)]));
    entry.sample = next.size
      ? summarise(
          g.model,
          base.id,
          { ...base.measure, fields: { ...fields, ...base.measure.fields } },
          base.method
        )
      : base;
    g.picked = next;
    const selected = new Set<string>(entry.selected);
    if (checked) selected.add(name);
    else selected.delete(name);
    entry.selected = [...selected];
  } catch (e: any) {
    g.error = e.message;
  } finally {
    cancelAllSampling(g.ctx);
    g.busy = false;
    if (g.current()) refresh();
  }
}
// IS uses the forward draw count and seed. The MCMC defaults in the
// inference controls do not describe the rows in an importance sample.
function samplerSettings(ctx: any) {
  const { backend, ...options } = ctx.inferenceOpts;
  return backend === 'is' ? { backend, draws: ctx.SAMPLE_COUNT, seed: ctx.rootSeed }
    : { backend, ...options, rootSeed: ctx.rootSeed, sampleCount: ctx.SAMPLE_COUNT };
}

// Use Plots' own inference control and execution path. Only its Sample
// callback creates an inference request. Reattach the control after edits.

function enablePosterior(entry: any, c: any, model: NotebookModel, refresh: () => void, reveal: () => void, recipe?: Recipe) {
  const config = window.__FLATPPL_CONFIG__!;
  entry.refresh = refresh;
  const backend = recipe?.sampler ?? '';
  if (backend && backend !== 'is' && !SAMPLING_BACKENDS.includes(backend)) throw Error('Unknown sampler ' + backend + '.');
  const { rootSeed = 1, sampleCount = 50000, ...options } = recipe?.settings ?? {};
  const settings: any = (entry.settings = {
    CONFIG: config,
    currentPlotBindingName: c.id,
    derivationsState: model.values,
    inferenceOpts: { ...samplerDefaults(backend), ...options, backend },
    rootSeed: backend === 'is' ? options.seed ?? rootSeed : rootSeed,
    SAMPLE_COUNT: backend === 'is' ? options.draws ?? sampleCount : sampleCount,
    REJECTION_BUDGET: 1000,
  });
  entry.model = model;
  async function request(cached = false) {
    if (!settings.inferenceOpts.backend || entry.job || entry.invalid || visible.get(c.id) !== entry)
      return;
    const snapshot = entry.model;
    const job: any = (entry.job = {
      ...settings, cached,
      inferenceOpts: structuredClone(settings.inferenceOpts),
      currentSource: snapshot.executable,
      currentPath: snapshot.path,
      currentBundleFiles: snapshot.context.bundleFiles,
      currentBundleSources: snapshot.context.bundleSources,
      currentBundleResolutions: snapshot.context.bundleResolutions,
      derivationsState: snapshot.values,
      currentBindings: snapshot.values.bindings,
      SAMPLER_WORKER_URL: config.samplerWorkerUrl,
      samplerReqId: 0,
      measureCache: new Map(),
      seriesCache: new Map(),
      pendingRequests: new Map(),
      mcmcPool: [],
      samplingGeneration: 0,
      bundleVersion: 1,
      onSamplingProgress(frac: any, phase: any) {
        const status = entry.control.closest('.nb-posterior')?.querySelector('.nb-progress');
        if (status) status.textContent = (phase || 'Sampling') + ' · ' + Math.round(frac * 100) + '%';
      },
    });
    entry.error = '';
    entry.control.inert = true;
    entry.p.problem = 0;
    entry.p.chain = entry.p.flag = '';
    const method = entry.control.querySelector('select').selectedOptions[0].textContent;
    queueMicrotask(refresh);
    try {
      const measure = config.sampleNotebook
        ? await config.sampleNotebook(snapshot, c.id, samplerSettings(job), job, cached)
        : await getMeasure(job, c.id);
      if (entry.job !== job || !measure) return;
      const selected = [...(entry.selected ?? [])];
      if (entry.generated) cancelAllSampling(entry.generated.ctx);
      entry.generated = null;
      entry.sample = summarise(snapshot, c.id, measure, method);
      entry.applied = {
        settings: samplerSettings(job),
        seed: job.inferenceOpts.backend === 'is' ? job.rootSeed : job.inferenceOpts.seed ?? job.rootSeed,
        commit: config.commit,
        provenance: measure.origin?.provenance,
      };
      entry.loaded = false;
      entry.attached = false;
      entry.stamp = snapshot.stamp(c.id);
      entry.source = snapshot.source;
      // The user explicitly requested Sample. Recompute the selected
      // quantities on those new rows, including a recipe opened without draws.
      if (selected.length && snapshot === entry.model) {
        generated(entry, snapshot, false);
        entry.selected = selected.filter(name => entry.generated?.columns.has(name));
        for (const name of entry.selected) {
          if (entry.job !== job) break;
          await toggleGenerated(entry, name, true, refresh, job);
        }
      }
    } catch (err: any) {
      if (entry.job === job && entry.model === snapshot) entry.error = err.message || 'Sampling failed.';
    } finally {
      cancelAllSampling(job);
      if (entry.job === job) {
        entry.control.inert = false;
        entry.job = null;
        if (visible.get(c.id) === entry) {
          refresh();
          reveal();
        }
      }
    }
  }
  entry.control = buildInferenceControl(settings, () => request(), true, 'inline');
  if (config.sampleNotebook) {
    const load = document.createElement('button');
    load.className = 'nb-action';
    load.textContent = 'Load cached…';
    load.title = 'Load matching draws from the workspace without sampling';
    load.onclick = () => request(true);
    entry.control.querySelector('[data-sample]').after(load);
  }
  const gear = entry.control.querySelector('button[aria-expanded]');
  const revealSettings = () => {
    if (gear.getAttribute('aria-expanded') === 'true') entry.control.scrollIntoView({ block: 'nearest' });
  };
  gear.addEventListener('click', revealSettings);
  entry.control.querySelector('select[name=sampler]').addEventListener('change', revealSettings);
}
function stop(entry: any) {
  if (entry?.generated) cancelAllSampling(entry.generated.ctx);
  if (!entry?.job) return;
  const job = entry.job;
  entry.job = null;
  job.abort?.();
  cancelAllSampling(job);
  entry.control.inert = false;
}
function attach(row: any, c: any, model: NotebookModel, invalid: boolean, editor: Parameters<typeof mountScratch>[4]) {
  const entry = visible.get(c.id),
    host = row.querySelector('.nb-picker');
  if (!entry) return;
  entry.invalid = invalid;
  const header = row.querySelector('.nb-output .nb-stathead');
  if (header && !invalid && !entry.job && !entry.inputChanged && entry.stamp === model.stamp(c.id)) {
    const sample = entry.generated?.base ?? entry.sample;
    const ctx = entry.generated?.ctx ?? sampleContext(model, sample.id);
    mountScratch(ctx, sample.measure, header.querySelector('.nb-actions'), header,
      !model.errors.size ? editor : undefined);
  }
  if (!entry.control || !host) return;
  entry.model = model;
  entry.settings.derivationsState = model.values;
  entry.control.inert = !!entry.job || invalid;
  host.replaceChildren(entry.control);
}
function posterior(entry: any, stale: boolean) {
  const { sample, p } = entry;
  const status = entry.job
    ? '<div class="nb-wait"><span class="nb-progress">' + (entry.job.cached ? 'Reading cache…' : 'Sampling…') + '</span>' + button('stop', 'Stop') + '</div>'
    : '';
  const error = entry.error ? '<div class="nb-warning" role="alert">' + esc(entry.error) + '</div>' : '';
  const summary = sample
    ? '<div class="nb-stat"><div class="nb-stathead"><span>' +
      esc(sample.method) +
      ' · ' +
      sample.count.toLocaleString('en-US') +
      (sample.weighted ? ' weighted draws' : ' draws') +
      (entry.loaded ? ' · <span title="' + esc('Seed ' + entry.applied.seed +
        ' · Engine ' + (entry.applied.provenance?.engine?.version ?? 'unknown') +
        ' · Commit ' + (entry.applied.commit ?? 'unknown') +
        ' · Runtime ' + (entry.applied.provenance?.runtime?.name ?? 'unknown') + ' ' +
        (entry.applied.provenance?.runtime?.version ?? '')) + '">' +
        (entry.attached ? 'Attached run' : 'Saved run') + '</span>' : '') +
      (entry.loaded && entry.differentBuild ? ' · Different or unknown build or runtime' : '') +
      '</span>' +
      (stale ? '<span class="nb-stale">Stale</span>' : '') +
      '<div class="nb-actions"><button type="button" class="nb-action nb-show" aria-expanded="' +
      p.open +
      '" data-do="show">Show</button></div></div>' +
      entry.generatedHTML +
      sampleBody(sample, p) +
      '</div>'
    : '';
  return (
    '<div class="nb-res nb-posterior' +
    (stale ? ' is-stale' : '') +
    '" role="region" aria-label="Posterior sampling"><div class="nb-picker"></div>' +
    status +
    error +
    summary +
    close +
    '</div>'
  );
}

async function compute(model: NotebookModel, c: any, entry: any) {
  const worker = new Worker(window.__FLATPPL_CONFIG__!.samplerWorkerUrl!);
  const pending = new Map();
  let seq = 0;
  worker.onmessage = ({ data }) => {
    const wait = pending.get(data.id);
    if (!wait || data.type === 'mcmcProgress' || data.type === 'progress') return;
    pending.delete(data.id);
    if (data.type === 'error') wait.reject(Error(data.message || data.error));
    else wait.resolve(data);
  };
  worker.onerror = () => {
    for (const wait of pending.values()) wait.reject(Error('The sampler could not start.'));
  };
  const sendWorker = (m: any) =>
    new Promise((resolve, reject) => {
      const id = ++seq;
      pending.set(id, { resolve, reject });
      worker.postMessage({ ...m, id });
    });
  try {
    const seed = 42,
      { spec, p } = entry;
    await sendWorker({ type: 'init', seed });
    if (spec.kind === 'likelihood' || spec.kind === 'function')
      return await nbInputs.points(model, entry, sendWorker);
    const { source, name } =
      spec.kind === 'kernel' ? nbInputs.applied(model, entry) : { source: model.executable, name: c.id };
    const count = Number(p.count);
    const reply: any = await sendWorker({
      type: 'mcmcRun',
      source,
      name,
      processOpts: model.processOpts,
      seed,
      sampleCount: count,
      inferenceOpts: {},
    });
    return { sample: summarise(model, c.id, reply.measure) };
  } finally {
    worker.terminate();
  }
}

const visible = new Map();
const columns = { histogram: 'Histogram', mean: 'Mean', sd: 'Std. dev.', quantiles: 'Quantiles' };
const prefs = () => ({
  count: 1000,
  view: 'summary',
  draw: 1,
  detail: NotebookTable.defaultTableDisplay(),
  open: false,
  histogram: true,
  mean: true,
  sd: false,
  quantiles: true,
  levels: [0.05, 0.5, 0.95],
});
const fmt = (v: any) =>
  Math.abs(v) >= 10000 || (v !== 0 && Math.abs(v) < 0.001) ? n(v) : v.toFixed(3).replace(/^-/, '−');
function labelAxis(sample: any, i: number) {
  return sample.stats[i].title;
}
function drawTable(sample: any, p: any) {
  const i = Math.max(0, Math.min(sample.count - 1, p.draw - 1));
  const cells = sample.axes
    .map(
      (a: any, j: number) =>
        '<tr><th scope="row">' + sample.stats[j].heading + '</th><td>' + n(a.samples[i]) + '</td></tr>'
    )
    .join('');
  const weight = sample.measure.logWeights?.[i];
  return (
    '<table class="nb-draw-data"><tbody>' +
    cells +
    (weight != null ? '<tr><th>log weight</th><td>' + n(weight) + '</td></tr>' : '') +
    '</tbody></table>'
  );
}
function diagnostics(sample: any) {
  const m = sample.measure,
    d = m.diagnostics || {},
    f = [];
  if (d.meanShrinks != null) f.push('Mean shrinks ' + n(d.meanShrinks));
  if (Number.isFinite(d.acceptRate) && !['slice', 'ess-slice', 'ess'].includes(d.method))
    f.push('Mean acceptance ' + (100 * d.acceptRate).toFixed(1) + '%');
  const info: any[] = ['amis', 'is', 'nested'].includes(d.method) ? [] : Object.values(d.perParam || {});
  const rh = info.map((x) => x.rHat).filter((x) => typeof x === 'number' && !Number.isNaN(x));
  const ess = info.map((x) => x.essBulk).filter(Number.isFinite);
  if (rh.length) f.push('Max R̂ ' + Math.max(...rh).toFixed(3));
  if (ess.length) f.push('Min ESS ' + Math.round(Math.min(...ess)).toLocaleString('en-US'));
  else if (
    sample.weighted &&
    !['pathfinder', 'mgvi', 'geovi', 'svgd', 'inla', 'laplace', 'nested-laplace'].includes(d.method)
  ) {
    const w = FE.histogram.normaliseWeights(m.logWeights);
    f.push('Weight ESS ' + n(1 / w.reduce((a: any, b: any) => a + b * b, 0)));
  }
  const chains = d.chainStats || [];
  if (chains.some((c: any) => c.divergences != null))
    f.push('Divergences ' + chains.reduce((a: any, c: any) => a + (c.divergences || 0), 0));
  if (chains.some((c: any) => c.depthLimitHits > 0))
    f.push('Depth limit ' + chains.reduce((a: any, c: any) => a + (c.depthLimitHits || 0), 0));
  if (d.nonFiniteSteps || d.nonFiniteMoves)
    f.push('Non-finite steps ' + (d.nonFiniteSteps || d.nonFiniteMoves));
  if (d.parameterRejections?.count) f.push('Parameter rejections ' + d.parameterRejections.count);
  if (d.importanceEss != null) f.push('Importance ESS ' + n(d.importanceEss));
  if (d.method === 'geovi' && d.importanceEss != null) f.push('Gaussian importance weights');
  if (d.stopReason) f.push('Stop reason ' + d.stopReason);
  if (d.approximate) f.push('Approximation');
  if (d.logZ != null) f.push('log Z ' + n(d.logZ));
  if (d.iterations != null) f.push(n(d.iterations) + ' iterations');
  if (d.converged != null) f.push(d.converged ? 'Converged' : 'Did not converge');
  return f.length ? '<div class="nb-diagnostics">' + esc(f.join('   ·   ')) + '</div>' : '';
}
function sampleBody(sample: any, p: any) {
  p.draw = Math.min(sample.count, Math.max(1, p.draw));
  const tabs = Object.entries({
    summary: 'Summary',
    table: 'Table',
    ...(sample.method ? { diagnostics: 'Diagnostics' } : { draw: 'Inspect draw' }),
  })
    .map(
      ([v, label]) =>
        '<button class="nb-view" type="button" data-view="' +
        v +
        '" aria-pressed="' +
        (v === p.view) +
        '">' +
        label +
        '</button>'
    )
    .join('');
  const draw =
    p.view === 'draw'
      ? '<label class="nb-draw">Draw <input type="number" step="1" min="1" max="' +
        sample.count +
        '" data-atom value="' +
        p.draw +
        '"> of ' +
        sample.count +
        '<input type="range" min="1" max="' +
        sample.count +
        '" data-atom aria-label="Inspect draw" value="' +
        p.draw +
        '"></label>'
      : '';
  return (
    '<div class="nb-viewbar"><div class="nb-modes">' +
    tabs +
    '</div>' +
    draw +
    '</div>' +
    diagnostics(sample) +
    (['draw', 'diagnostics'].includes(p.view) ? '' : settings(p)) +
    '<div class="nb-scroll-table">' +
    table(sample, p) +
    '</div>'
  );
}
function diagnosticTable(sample: any, p: any) {
  const d = sample.measure.diagnostics || {},
    chains = d.chainStats || [];
  const rows = (headers: any, records: any) =>
    '<table><thead><tr>' +
    headers.map((t: any) => '<th>' + esc(t) + '</th>').join('') +
    '</tr></thead><tbody>' +
    records
      .map(
        (r: any) =>
          '<tr>' +
          r
            .map(
              (v: any, i: number) =>
                '<' + (i ? 'td' : 'th') + '>' + esc(v ?? '—') + '</' + (i ? 'td' : 'th') + '>'
            )
            .join('') +
          '</tr>'
      )
      .join('') +
    '</tbody></table>';
  const columns: Record<string, string> = {
    chainId: 'Chain',
    warmup: 'Warmup',
    draws: 'Draws',
    acceptRate: 'Acceptance',
    stepSize: 'Step size',
    divergences: 'Divergences',
    depthLimitHits: 'Depth hits',
    nonFiniteSteps: 'Non-finite',
  };
  const keys = Object.keys(columns).filter((k) => chains.some((c: any) => c[k] != null));
  const show = (v: any, k: any) =>
    v == null ? '—' : k === 'chainId' ? v + 1 : k === 'acceptRate' ? (100 * v).toFixed(1) + '%' : n(v);
  let html = keys.length
    ? rows(
        keys.map((k) => columns[k]),
        chains.map((c: any) => keys.map((k) => show(c[k], k)))
      )
    : '';
  const stats = d.samplingStats;
  if (!Array.isArray(stats) || stats.reduce((s, c) => s + c.length, 0) !== sample.count) {
    const params = ['amis', 'is', 'nested'].includes(d.method)
      ? []
      : sample.axes.map((a: any, i: number) => [
          labelAxis(sample, i),
          NotebookTable.tableDiagnostics(sample.measure, a.key, NaN),
        ]);
    if (params.some(([, x]: any) => Number.isFinite(x.ess) || Number.isFinite(x.rhat)))
      html += rows(
        ['Parameter', 'Bulk ESS', 'R̂'],
        params.map(([name, x]: any) => [
          name,
          Number.isFinite(x.ess) ? n(x.ess) : '—',
          !Number.isNaN(x.rhat) ? n(x.rhat) : '—',
        ])
      );
    const fields = Object.entries(d).filter(
      ([k, v]) =>
        typeof v === 'number' && !['nSamples', 'acceptRate', 'logZ', 'importanceEss', 'ess'].includes(k)
    );
    if (fields.length)
      html += rows(
        ['Sampler statistic', 'Value'],
        fields.map(([k, v]) => [k.replace(/([a-z])([A-Z])/g, '$1 $2'), n(v)])
      );
    return (
      html + '<div class="nb-label">This sampler does not report flags for individual transitions.</div>'
    );
  }
  const flagged = (sample.flagged ??= stats.flatMap((list, chain) =>
    list.map((x: any, j: number) => ({ x, j, chain })).filter(({ x }: any) => x.divergent || x.depthLimitHit)
  ));
  if (!flagged.length) return html + '<div class="nb-label">No retained transitions flagged.</div>';
  const matches = flagged.filter(
    ({ x, chain }: any) => (!p.flag || x[p.flag]) && (!p.chain || chain + 1 === +p.chain)
  );
  const pos = Math.min(p.problem || 0, Math.max(0, matches.length - 1));
  p.problem = pos;
  const select = (key: any, choices: any) =>
    '<select aria-label="' +
    (key === 'chain' ? 'Filter chain' : 'Filter warning') +
    '" data-filter="' +
    key +
    '">' +
    choices
      .map(
        ([v, t]: any) =>
          '<option value="' +
          v +
          '"' +
          (String(p[key] || '') === String(v) ? ' selected' : '') +
          '>' +
          t +
          '</option>'
      )
      .join('') +
    '</select>';
  html +=
    '<div class="nb-problems">' +
    select('flag', [
      ['', 'All warnings'],
      ['divergent', 'Divergences'],
      ['depthLimitHit', 'Tree depth limit'],
    ]) +
    select('chain', [['', 'All chains'], ...stats.map((_, i) => [i + 1, 'Chain ' + (i + 1)])]) +
    '<button class="nb-action" data-step="-1" aria-label="Previous warning"' +
    (pos ? '' : ' disabled') +
    '>‹</button><span>' +
    (matches.length ? pos + 1 : 0) +
    ' of ' +
    matches.length +
    '</span><button class="nb-action" data-step="1" aria-label="Next warning"' +
    (pos + 1 < matches.length ? '' : ' disabled') +
    '>›</button></div>';
  if (!matches.length) return html + '<div class="nb-label">No matching warnings.</div>';
  const { x, j, chain } = matches[pos],
    idx = stats.slice(0, chain).reduce((s, c) => s + c.length, j);
  const reason = [x.divergent ? 'Divergence' : '', x.depthLimitHit ? 'Tree depth limit' : '']
    .filter(Boolean)
    .join(' · ');
  return (
    html +
    '<div class="nb-flag"><b>' +
    reason +
    '</b> · Chain ' +
    (chain + 1) +
    ' · Draw ' +
    (j + 1) +
    ' · Depth ' +
    x.treeDepth +
    ' · Energy ' +
    n(x.energy) +
    ' · Acceptance ' +
    show(x.acceptance, 'acceptRate') +
    '</div>' +
    rows(
      ['Parameter', 'Previous', 'Retained value'],
      sample.axes.map((a: any, i: number) => [
        labelAxis(sample, i),
        j ? n(a.samples[idx - 1]) : '—',
        n(a.samples[idx]),
      ])
    )
  );
}
export function previewTrace(model: NotebookModel, target: string, trace: any) {
  const { label, samples, logWeights } = trace;
  const sample = summarise(model, target, { fields: { [label]: { samples } }, logWeights });
  const dialog = document.createElement('dialog');
  dialog.className = 'nb-trace';
  dialog.setAttribute('aria-label', 'Cached trace');
  dialog.innerHTML = '<div class="nb-stat"><div class="nb-stathead">Cached trace · ' +
    sample.count.toLocaleString('en-US') + (sample.weighted ? ' weighted draws' : ' draws') +
    button('close', 'Close') + '</div><div class="nb-scroll-table">' +
    table(sample, { histogram: true, mean: true, sd: true, quantiles: true, levels: [0.05, 0.5, 0.95] }) +
    '</div></div>';
  dialog.querySelector('button')!.onclick = () => dialog.close();
  dialog.onclose = () => dialog.remove();
  document.querySelector('.nb-scroll')!.append(dialog);
  dialog.showModal();
}

function table(sample: any, p: any) {
  if (p.view === 'diagnostics') return diagnosticTable(sample, p);
  if (p.view === 'table' ? p.detail.columns.histogram : p.histogram && p.view !== 'draw')
    histograms(sample.stats);
  if (p.view === 'table') {
    const box = document.createElement('div');
    box.className = 'nb-native-table';
    const axes = sample.axes.map((a: any, i: number) => ({ ...a, label: labelAxis(sample, i) }));
    p.detail.quantiles = p.levels;
    NotebookTable.renderRecordTable(box, sample.measure, sample.id, axes, p.detail);
    // Preserve numeric axes on table histograms, even for scalar measures.
    box.querySelectorAll('tbody tr').forEach((row, i) => {
      row.firstElementChild!.innerHTML = sample.stats[i].heading;
      if (p.detail.columns.histogram) row.lastElementChild!.innerHTML = sample.stats[i].histogram;
    });
    return box.outerHTML;
  }
  if (p.view === 'draw') return drawTable(sample, p);
  const cols: [string, (row: any) => string, string?][] = [];
  if (p.histogram) cols.push(['Distribution', (s: any) => s.histogram, 'nb-plot-col']);
  if (p.mean) cols.push(['Mean', (s: any) => fmt(s.series.mean)]);
  if (p.sd) cols.push(['Std. dev.', (s: any) => fmt(s.series.sd)]);
  if (p.quantiles)
    for (const q of p.levels) {
      cols.push([q === 0.5 ? 'Median' : 'Q' + q, (s: any) => fmt(s.series.q(q))]);
    }
  const head = cols
    .map(([title, , cls]) => '<th scope="col" class="' + (cls || '') + '">' + title + '</th>')
    .join('');
  const body = sample.stats
    .map(
      (row: any) =>
        '<tr><th scope="row">' +
        row.heading +
        '</th>' +
        cols.map(([, render, cls]) => '<td class="' + (cls || '') + '">' + render(row) + '</td>').join('') +
        '</tr>'
    )
    .join('');
  return (
    '<table><thead><tr><th scope="col">Quantity</th>' +
    head +
    '</tr></thead><tbody>' +
    body +
    '</tbody></table>'
  );
}
function settings(p: any) {
  const checks = Object.entries(columns)
    .map(
      ([key, title]) =>
        '<label><input type="checkbox" data-show-col="' +
        key +
        '"' +
        (p[key] ? ' checked' : '') +
        (p[key] && Object.keys(columns).filter((k) => p[k]).length === 1 ? ' disabled' : '') +
        '>' +
        title +
        '</label>'
    )
    .join('');
  const detailed = p.view === 'table';
  const extra = Object.entries({
    mean: 'Mean',
    std: 'Std. dev.',
    ess: 'ESS',
    rhat: 'R̂',
    mcse: 'MCSE',
    histogram: 'Histogram',
    quantiles: 'Quantiles',
  })
    .map(
      ([k, title]) =>
        '<label><input type="checkbox" data-native-col="' +
        k +
        '"' +
        ((k === 'quantiles' ? p.detail.showQuantiles : p.detail.columns[k]) ? ' checked' : '') +
        '>' +
        title +
        '</label>'
    )
    .join('');
  const choices = Object.entries(quantileSets)
    .map(([v, t]) => '<option value="' + v + '">' + esc(t) + '</option>')
    .join('');
  return (
    '<div class="nb-settings"' +
    (p.open ? '' : ' hidden') +
    '><div class="nb-checks">' +
    (detailed ? extra : checks) +
    '</div><div class="nb-levels"' +
    ((detailed ? p.detail.showQuantiles : p.quantiles) ? '' : ' hidden') +
    '><label>Levels <input type="text" data-levels aria-label="Quantile levels" value="' +
    p.levels.join(', ') +
    '" title="Numbers from 0 to 1, separated by commas"></label><select aria-label="Quantile presets" data-presets>' +
    choices +
    '</select></div></div>'
  );
}
function summary(entry: any, stale: boolean) {
  const { sample, p } = entry;
  const status =
    '<span title="Seed 42">' +
    sample.count.toLocaleString('en-US') +
    (sample.weighted ? ' weighted draws' : ' draws') +
    '</span>';
  return (
    '<div class="nb-stat"><div class="nb-stathead">' +
    status +
    '<span class="nb-stale nb-input-stale"' +
    (stale ? '' : ' hidden') +
    '>Stale</span>' +
    '<span class="nb-old-count"' +
    (Number(p.count) === sample.count ? ' hidden' : '') +
    '>Showing ' +
    sample.count.toLocaleString('en-US') +
    '</span>' +
    '<div class="nb-actions"><button type="button" class="nb-action nb-show" aria-expanded="' +
    p.open +
    '" data-do="show">Show</button>' +
    '<label>Draws <input type="number" step="1" min="1" max="2147483647" required aria-label="Draws" value="' +
    esc(p.count) +
    '" data-draws></label>' +
    button('run', 'Rerun') +
    '</div></div>' +
    entry.generatedHTML +
    sampleBody(sample, p) +
    '</div>'
  );
}
function toggle(row: any) {
  const entry = visible.get(row.dataset.cell);
  const p = entry.p;
  p.open = !p.open;
  row.querySelector('.nb-settings').hidden = !p.open;
  row.querySelector('.nb-show').setAttribute('aria-expanded', String(p.open));
  if (p.open) row.querySelector('.nb-stat').scrollIntoView({ block: 'nearest' });
}
function controls(article: any, evaluate: any, refresh: () => void) {
  article.addEventListener(
    'toggle',
    (e: any) => {
      if (!e.target.matches('.nb-generated')) return;
      const entry = visible.get(e.target.closest('[data-cell]')?.dataset.cell);
      if (entry?.generated) entry.generated.open = e.target.open;
    },
    true
  );
  article.addEventListener('click', (e: any) => {
    const t = e.target.closest('[data-step]');
    if (!t) return;
    const { sample, p } = visible.get(t.closest('[data-cell]').dataset.cell);
    p.problem += Number(t.dataset.step);
    t.closest('.nb-scroll-table').innerHTML = table(sample, p);
  });
  article.addEventListener('keydown', (e: any) => {
    const t = e.target;
    if (!t.closest('.nb-stat')) return;
    const row = t.closest('[data-cell]');
    if (e.key === 'Escape' && row.querySelector('.nb-settings')?.hidden === false) {
      e.preventDefault();
      toggle(row);
      row.querySelector('.nb-show').focus();
    } else if (e.key === 'Enter' && t.matches('[data-draws]')) {
      e.preventDefault();
      evaluate(row.dataset.cell);
    } else if (e.key === 'Enter' && t.matches('[data-levels]')) {
      e.preventDefault();
      t.blur();
    }
  });
  article.addEventListener('input', (e: any) => {
    const t = e.target,
      panel = t.closest('.nb-stat');
    if (!panel) return;
    if (t.matches('[data-atom]')) {
      if (!t.validity.valid || !t.value) return;
      const { p, sample } = visible.get(t.closest('[data-cell]').dataset.cell);
      p.draw = +t.value;
      for (const other of panel.querySelectorAll('[data-atom]')) if (other !== t) other.value = t.value;
      panel.querySelector('.nb-scroll-table').innerHTML = table(sample, p);
      article.dispatchEvent(new CustomEvent('nb-inspect', { detail: sample.id }));
      return;
    }
    t.setCustomValidity('');
    if (t.matches('[data-draws]')) {
      const entry = visible.get(t.closest('[data-cell]').dataset.cell);
      entry.p.count = t.value;
      panel.querySelector('.nb-old-count').hidden = Number(t.value) === entry.sample.count;
      panel.querySelector('[data-do=run]').disabled = !t.validity.valid;
    }
  });
  article.addEventListener('change', (e: any) => {
    const t = e.target,
      panel = t.closest('.nb-stat');
    if (!panel || t.matches('[data-draws],[data-atom]')) return;
    const { sample, p } = visible.get(t.closest('[data-cell]').dataset.cell);
    if (t.hasAttribute('data-generated'))
      return void toggleGenerated(
        visible.get(t.closest('[data-cell]').dataset.cell),
        t.dataset.generated,
        t.checked,
        refresh
      );
    if (t.dataset.filter) {
      p[t.dataset.filter] = t.value;
      p.problem = 0;
    } else if (t.matches('[data-native-col]')) {
      if (t.dataset.nativeCol === 'quantiles') {
        p.detail.showQuantiles = t.checked;
        panel.querySelector('.nb-levels').hidden = !t.checked;
      } else p.detail.columns[t.dataset.nativeCol] = t.checked;
    } else if (t.matches('[data-show-col]')) {
      p[t.dataset.showCol] = t.checked;
      panel.querySelector('.nb-levels').hidden = !p.quantiles;
      const active = Object.keys(columns).filter((k) => p[k]);
      for (const box of panel.querySelectorAll('[data-show-col]'))
        box.disabled = active.length === 1 && box.checked;
    } else if (t.matches('[data-presets],[data-levels]')) {
      const input = panel.querySelector('[data-levels]');
      if (t.matches('[data-presets]')) {
        if (!t.value) return;
        input.value = t.value;
        t.value = '';
      }
      const qs = parseQuantiles(input.value);
      if (!qs?.length) {
        input.setCustomValidity('Enter quantiles from 0 to 1, separated by commas.');
        input.reportValidity();
        return;
      }
      p.levels = qs;
      input.setCustomValidity('');
      input.value = qs.join(', ');
    }
    panel.querySelector('.nb-scroll-table').innerHTML = table(sample, p);
  });
}
export function isStale(entry: any, c: any, model: NotebookModel, invalid = !!c.error): boolean {
  return !!(invalid || entry.inputChanged || (entry.spec.kind !== 'fixed' && entry.stamp !== model.stamp(c.id)));
}

export function changedColumns(entry: any, model: NotebookModel) {
  const g = entry.generated;
  return (entry.selected ?? []).some((name: string) =>
    !g?.picked.has(name) || !model.byName.has(name) ||
    g.model.stamp(g.base.id, name) !== model.stamp(g.base.id, name));
}

// Keep pending controls separate from the settings that produced a saved result.
export function captureRuns(model: NotebookModel, withResults: boolean, entries = visible) {
  const runs: Record<string, Recipe> = Object.create(null);
  const results = new Map<string, SavedResult>();
  for (const [target, entry] of entries) {
    if (entry.spec.kind !== 'posterior') continue;
    const { p, settings, sample } = entry;
    const { backend, ...options } = samplerSettings(settings);
    const table = Object.keys(p.detail.columns).filter(key => p.detail.columns[key]);
    if (p.detail.showQuantiles) table.push('quantiles');
    runs[target] = {
      target, sampler: backend, settings: options,
      view: p.view, summary: Object.keys(columns).filter(key => p[key]), table, quantiles: p.levels,
      generated: [...(entry.selected ?? [])],
    };
    if (!withResults) continue;
    if (entry.job || entry.generated?.busy) throw Error('Wait for ' + target + ' to finish.');
    if (!sample) continue;
    const cell = model.byName.get(target);
    if (!cell || isStale(entry, cell, model) || changedColumns(entry, model))
      throw Error('The saved source has changed since sampling ' + target + '. Save without results or sample again.');
    const stamps = [model.stamp(target), ...runs[target].generated.map(name => model.stamp(target, name))];
    results.set(target, { measure: sample.measure, method: sample.method, origin: entry.applied, stamps,
      attached: entry.attached || undefined });
  }
  return { runs, results };
}

function loadDraws(entry: any, model: NotebookModel, target: string, result: SavedResult) {
  const sample = summarise(model, target, result.measure, result.method);
  stop(entry);
  entry.generated = null;
  entry.error = '';
  entry.p.problem = 0;
  entry.p.chain = entry.p.flag = '';
  entry.stamp = result.stamps[0];
  entry.loaded = true;
  entry.attached = result.attached;
  entry.differentBuild = result.differentBuild;
  entry.applied = result.origin;
  entry.sample = sample;
}

export function attachRun(model: NotebookModel, target: string, result: SavedResult, refresh: () => void) {
  const cell = model.byName.get(target);
  const spec = cell && nbInputs.plan(cell, model);
  if (!cell || spec?.kind !== 'posterior') throw Error('Missing posterior ' + target + '.');
  const old = visible.get(target);
  if (old?.job || old?.generated?.busy) throw Error('Wait for ' + target + ' to finish or stop it first.');
  const entry = old?.spec.kind === 'posterior' ? old : { spec, p: prefs(), source: model.source };
  if (entry !== old) enablePosterior(entry, cell, model, refresh, () => {});
  loadDraws(entry, model, target, result);
  visible.set(target, entry);
}

export function restoreRun(model: NotebookModel, recipe: Recipe, result: SavedResult | undefined, refresh: () => void, entries = visible) {
  const cell = model.byName.get(recipe.target);
  const spec = cell && nbInputs.plan(cell, model);
  if (!cell || spec?.kind !== 'posterior') throw Error('Missing posterior ' + recipe.target + '.');
  const p = prefs();
  p.view = recipe.view;
  p.levels = recipe.quantiles;
  for (const key of Object.keys(columns) as (keyof typeof columns)[]) p[key] = recipe.summary.includes(key);
  const detail = p.detail.columns;
  for (const key of Object.keys(detail) as (keyof typeof detail)[]) detail[key] = recipe.table.includes(key);
  p.detail.showQuantiles = recipe.table.includes('quantiles');
  const entry: any = { spec, p, source: model.source, stamp: model.stamp(cell.id), selected: recipe.generated };
  enablePosterior(entry, cell, model, refresh, () => {}, recipe);
  if (result) {
    const { measure, method } = result;
    loadDraws(entry, model, cell.id, result);
    if (recipe.generated.length) {
      const fields = { ...measure.fields };
      for (const key of recipe.generated) delete fields[key];
      const full = entry.sample;
      entry.sample = summarise(model, cell.id, { ...measure, fields }, method);
      if (entry.stamp !== model.stamp(cell.id) ||
          recipe.generated.some((key, index) => result.stamps[index + 1] !== model.stamp(cell.id, key))) {
        entries.set(cell.id, entry);
        return;
      }
      generated(entry, model, false);
      for (const key of recipe.generated) {
        if (!entry.generated?.columns.has(key) || !Object.hasOwn(measure.fields, key))
          throw Error('Missing generated quantity ' + key + '.');
        entry.generated.picked.add(key);
        entry.generated.cache.set(key, measure.fields[key]);
      }
      entry.sample = full;
    }
  }
  entries.set(cell.id, entry);
}
/** Sampled posteriors for the tables in the text (published.ts). */
const sampledRuns = {
  runs(model: NotebookModel) {
    const out = [];
    for (const cell of model.cells) {
      const entry = visible.get(cell.id);
      if (!entry?.sample || entry.spec.kind !== 'posterior' || nbInputs.plan(cell, model)?.kind !== 'posterior') continue;
      out.push({ cell, entry, stale: isStale(entry, cell, model) });
    }
    return out;
  },
  summary(samples: Float64Array, measure: any, name: string) {
    const { mean, sd } = sampleSeries(samples, plotWeights(measure.logWeights), name);
    return { mean, sd };
  },
  derivation: (model: NotebookModel, id: string) => posteriorDerivation({ derivationsState: model.values } as any, id),
  derived(model: NotebookModel, id: string, measure: any, current: () => boolean) {
    // A context of its own: a checkbox under Generated cancels the work of its
    // context when it finishes.
    const ctx = sampleContext(model, id);
    return { ctx, columns: generatedColumns(ctx, measure, posteriorDerivation(ctx, id), current) };
  },
  cancel: cancelAllSampling,
};
function show(c: any, model: NotebookModel, invalid: boolean) {
  const entry = visible.get(c.id);
  if (!entry || !model || c.type !== 'eq') return '';
  const spec = nbInputs.plan(c, model);
  if (
    !spec ||
    spec.kind !== entry.spec.kind ||
    JSON.stringify(spec.fields) !== JSON.stringify(entry.spec.fields)
  )
    return '';
  const stale = isStale(entry, c, model, invalid);
  entry.generatedHTML = generated(entry, model, stale);
  if (spec.kind === 'posterior') {
    if (entry.model !== model) entry.error = '';
    return posterior(entry, stale);
  }
  let controls = entry.form ? nbInputs.form(entry) : '',
    content = '';
  if (entry.pending)
    content =
      '<span role="status">' +
      (spec.kind === 'function' || spec.kind === 'likelihood' ? 'Evaluating…' : 'Sampling…') +
      '</span>';
  else if (entry.error)
    content =
      '<div class="nb-param-message"><span class="nb-warning">' +
      esc(entry.error) +
      '</span>' +
      (!entry.form ? button('run', 'Retry') : '') +
      '</div>';
  else if (entry.sample) content = summary(entry, stale);
  else if (entry.curve) content = entry.curve;
  else if (entry.point !== undefined)
    content = '<div class="nb-point">Result ' + value(entry.point, entry.full) + '</div>';
  else if (spec.kind === 'fixed')
    content =
      (invalid ? '<span class="nb-stale">Last valid</span>' : '') +
      value(model.values.fixedValues.get(c.id), entry.full);
  if (controls && !entry.sample)
    controls +=
      '<span class="nb-stale nb-input-stale"' + (stale && content ? '' : ' hidden') + '>Stale</span>';
  return (
    '<div class="nb-res' +
    (stale ? ' is-stale' : '') +
    '" role="region" aria-label="Result for ' +
    esc(c.id) +
    '">' +
    controls +
    content +
    close +
    '</div>'
  );
}
function run(c: any, model: NotebookModel, refresh: () => void, reveal: () => void) {
  const spec = nbInputs.plan(c, model);
  if (!spec) return;
  const old = visible.get(c.id);
  const reuse = old && JSON.stringify(old.spec) === JSON.stringify(spec);
  const p = reuse ? old.p : prefs();
  if (reuse && spec.kind === 'posterior') {
    refresh();
    reveal();
    return;
  }
  const entry: any = { spec, p, source: model.source, stamp: model.stamp(c.id), full: old?.full };
  if (spec.fields) entry.form = reuse ? structuredClone(old.form) : nbInputs.blank(spec, model);
  if (entry.form) entry.used = structuredClone(entry.form);
  visible.set(c.id, entry);
  if (spec.kind === 'posterior') {
    enablePosterior(entry, c, model, refresh, reveal);
    refresh();
    reveal();
    return;
  }
  if (spec.kind === 'fixed' || (spec.fields && !reuse)) {
    refresh();
    reveal();
    return;
  }
  entry.pending = true;
  refresh();
  compute(model, c, { ...entry, form: entry.used })
    .then((result) => {
      Object.assign(entry, result);
      if (entry.used?.auto && !entry.inputChanged) entry.form = structuredClone(entry.used);
    })
    .catch((err) => (entry.error = err.message || 'This preview cannot evaluate that expression.'))
    .finally(() => {
      entry.pending = false;
      if (visible.get(c.id) === entry) {
        refresh();
        reveal();
      }
    });
}
export { run, show, visible, sampledRuns, toggle, controls, attach, stop, value, table };
