// Each saved model has an independent sampler and a frozen source environment.
// Only the web editor supplies this host. The gallery keeps it for the tab's lifetime.
import type { Ctx } from './types';
import { renderSampleStats } from './render-record.js';
import { buildInferenceControl } from './render-controls.js';
import { getMeasure } from './engine-facade.js';
import { posteriorDerivation, isGradientPosterior, escAttr } from './util.js';
import { generatedColumns } from './generated-quantities.js';
import { cancelAllSampling } from './worker.js';
import { engineBundle } from './bundle-context.js';
import { inventory, modelDiff, sampleShape, signature, sourceOf, typedShape, unique } from './comparison-fields.js';
import { summarize, prob, autoBandwidth, kde, densityBins } from './comparison-stats.js';
import type { Series, Threshold } from './comparison-stats';

interface ComparisonHost {
  current(): string;
  file(): string | null;
  canEdit(): boolean;
  enable(): void;
  reveal(line: number): void;
  replace(from: number, to: number, text: string): void;
  mountEditor(element: HTMLElement, options: any): { destroy(): void };
}

interface Declaration {
  name: string;
  line: number;
  from: number;
  to: number;
  text: string;
  draw: boolean;
}
export interface Model {
  id: number;
  slot: number;
  letter: string;
  name: string;
  path: string;
  source: string;
  env: Ctx;
  posterior: any;
  execution: NonNullable<Ctx['currentExecution']>;
  workerEnvReset: Ctx['workerEnvReset'];
  menu: Ctx;
  control: HTMLElement;
  methodSelect: HTMLSelectElement;
  apply: HTMLButtonElement;
  worker?: Ctx | null;
  projectionWorker?: Ctx | null;
  projecting?: string;
  method: string;
  fitted?: Ctx['inferenceOpts'];
  status?: string;
  progress?: number;
  error: string;
  declarations: Declaration[];
  schema?: Map<string, string>;
  generated?: ReturnType<typeof generatedColumns>;
  derived: Map<string, Map<string, Series>>;
  failures: Map<string, string>;
  measure?: any;
  fit?: ReturnType<typeof summarize>;
  stats?: HTMLElement;
}

interface Settings extends Threshold {
  index: number;
  plot?: 'off' | 'density' | 'kde' | 'ecdf' | 'qq';
  bins?: number;
  bandwidth?: number;
  bandSteps?: number;
  qqX?: number;
  qqY?: number;
}
type Field = ReturnType<typeof inventory>['items'][number];
type Change = ReturnType<typeof modelDiff>[number];
interface Quantity extends Field {
  cfg: Settings;
  size: number;
  data: (Series | null | undefined)[];
  live: Series[];
}
const $ = <T extends HTMLElement = HTMLInputElement>(s: string) => document.querySelector<T>(s)!;
const $$ = (s: string) => Array.from(document.querySelectorAll<HTMLInputElement>(s));
const errorText = (e: unknown) => (e instanceof Error ? e.message : String(e));
const icons = {
  down: 'M5 9l7 7 7-7',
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
const named = (r: Model) => `<span class="cp-key" style="--ink:${color(r)}">${r.letter}</span>`;

const esc = (value: unknown) => escAttr(value ?? '');
const color = (r: Model) => 'var(--cmp-' + r.slot + ')';
const fmt = (x: number) => (!Number.isFinite(x) ? '–' : String(+x.toPrecision(4)));
const pct = (x: number) => fmt(100 * x) + '%';
export function createComparison(host: ComparisonHost) {
  let ctx: Ctx;
  const input = () => host.current();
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
  let search = '';
  const byID = (id?: string) => group.find((r) => r.id === Number(id))!;
  function choices() {
    const c = ctx;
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
  function bindings() {
    if (!synced()) return [];
    const source = input(),
      lines = [0];
    for (let i = 0; i < source.length; i++) if (source[i] === '\n') lines.push(i + 1);
    const result: Declaration[] = [],
      seen = new Set<string>();
    for (const [name, b] of ctx.currentBindings!) {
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
  function jobFor(r: Model) {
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
  async function project(r: Model, key: string) {
    if (!r.measure || r.projecting || !r.generated?.has(key) || r.derived.has(key) || r.failures.has(key)) return;
    r.projecting = key;
    const measure = r.measure;
    const job = (r.projectionWorker = jobFor(r));
    try {
      const value = await catalog(r, measure, job).get(key)!();
      const derived = summarize({ fields: { [key]: value }, logWeights: measure.logWeights }, key);
      if (derived.n !== r.fit!.n) throw Error('Generated values and draws differ in length');
      if (measure === r.measure) r.derived.set(key, derived.cols);
    } catch (e) {
      if (mounted && measure === r.measure) r.failures.set(key, key + ' · ' + errorText(e));
    } finally {
      cancelAllSampling(job);
      r.projectionWorker = null;
      r.projecting = '';
      if (group.includes(r)) render();
    }
  }
  function stop(r: Model) {
    if (r.worker) cancelAllSampling(r.worker);
    r.worker = null;
  }
  async function compute(r: Model) {
    if (r.worker || r.apply.disabled) return;
    const job = (r.worker = jobFor(r));
    const method = r.methodSelect.selectedOptions[0].text;
    job.onSamplingProgress = (f: number, phase: string) => {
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
      r.fitted = { ...job.inferenceOpts, seed: job.inferenceOpts.seed ?? job.rootSeed };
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
      if (job === r.worker) {
        stop(r);
        render();
      }
    }
  }

  function samplerMenu(r: Model) {
    const c = ctx;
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
      requestAnimationFrame(wires);
      if (!r.fit)
        $$('[data-method="' + r.id + '"]').forEach(
          (el) => (el.textContent = r.methodSelect.selectedOptions[0]?.textContent || ''),
        );
    });
    r.control.addEventListener('click', () => requestAnimationFrame(wires));
  }
  const pendingModels = () => group.filter((r) => !r.worker && !r.fit);
  function updatePending() {
    const button = pane?.querySelector<HTMLButtonElement>('[data-do=all]');
    if (button) button.disabled = pendingModels().some((r) => r.apply.disabled);
  }
  function pin() {
    const c = ctx;
    syncTarget();
    if (!synced()) {
      notice = 'Wait for the source to parse. Fix any errors before adding the model.';
      render();
      return;
    }
    if (!chosenTarget || !choices().includes(chosenTarget)) {
      notice = 'Select a posterior.';
      render();
      return;
    }
    if (draft) return;
    const name = chosenTarget,
      path = c.currentPath!,
      source = c.currentSource!;
    const slot = [0, 1, 2, 3, 4, 5].find((i) => !group.some((r) => r.slot === i)) ?? seq % 6;
    const execution = c.currentExecution ?? {
      source,
      opts: {
        path,
        bundle: engineBundle({
          bundleSources: c.currentBundleSources,
          bundleFiles: c.currentBundleFiles,
          bundleResolutions: c.currentBundleResolutions,
        }),
      },
    };
    const cache = c.measureCache.get(name);
    const r = {
      id: ++seq,
      slot,
      letter: 'M' + seq,
      name,
      path,
      source,

      env: { currentBindings: c.currentBindings, derivationsState: c.derivationsState },
      posterior: posteriorDerivation(c, name),
      execution,
      workerEnvReset: c.workerEnvReset,
      derived: new Map(),
      failures: new Map(),
      method: 'Viewer draws',
      declarations: bindings(),
      error: '',
    } as Model;
    samplerMenu(r);
    const domain = r.env.derivationsState!.bindings.get(name)?.inferredType?.domain;
    const typed = typedShape(domain);
    if (typed.size) r.schema = typed;
    if (domain?.kind === 'record') r.generated = catalog(r, { fields: domain.fields });
    if (cache)
      try {
        accept(r, structuredClone(cache));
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
  function working() {
    const c = ctx,
      names = choices();
    const match = !!chosenTarget && names.includes(chosenTarget),
      ok = synced();
    const existing = group.filter(
      (r) => r.path === c.currentPath && r.source === input() && r.name === chosenTarget,
    );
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
              : group.some((x) => x.path === c.currentPath)
                ? 'New edits'
                : 'Working model';
    return `<div class="cp-toolbar cp-top">
 <span class="cp-title">${icon('code', 16)} ${esc(c.currentPath?.split('/').slice(-2).join('/') || 'Source')}</span>
 ${match && names.length === 1 ? `<span class="cp-field"><span>Posterior</span><code>${esc(chosenTarget)}</code></span>` : ''}
 <span class="cp-sub" id="cp-status">${status}</span>
 <span class="cp-spacer"></span>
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
    for (const a of items) {
      if (!wanted.has(a.key) || a.problem) continue;
      const cols = rows.map((r) => {
        if (!r.fit) return null;
        if (r.generated?.has(a.key) && !r.schema!.has(a.key)) {
          if (!r.worker) project(r, a.key);
          return r.derived.get(a.key);
        }
        if (a.shape === 'scalar') return new Map([[a.key, r.fit.cols.get(a.key)]]);
        return new Map([...r.fit.cols].filter(([k]) => k.startsWith(a.key + '[')));
      });
      const length = a.shape.startsWith('[')
        ? a.shape
            .slice(1, -1)
            .split(' × ')
            .map(Number)
            .reduce((x, y) => x * y, 1)
        : 1;
      const size = Math.max(1, length, ...cols.map((c) => c?.size || 0));
      let cfg = settings.get(a.key);
      if (!cfg) {
        cfg = { op: '>', index: 0 } as Settings;
        settings.set(a.key, cfg);
      }
      if (cfg.index >= size) cfg.index = 0;
      const data = cols.map((c) => c && [...c.values()][cfg.index]);
      const live = data.filter((s): s is Series => !!s),
        label = a.label + (size > 1 ? '[' + (cfg.index + 1) + ']' : '');
      if (live.length && cfg.cut == null) {
        cfg.cut = live[0].q(0.5);
        cfg.high = live[0].q(0.75);
      }
      result.push({ ...a, cfg, label, size, data, live });
    }
    return result;
  }
  function pickPanel(items: Field[], ready: boolean) {
    if (!picker) return '';
    const usable = items.filter((a) => !a.problem),
      blocked = items.filter((a) => a.problem);
    const choices = (title: string, list: Field[]) =>
      list.length
        ? `<section><strong>${title}</strong><div class="cp-choices">${list.map((a) => `<label class="cp-choice" data-name="${esc(a.label)}"><input type="checkbox" value="${esc(a.key)}" ${wanted.has(a.key) ? 'checked' : ''} ${a.problem && !wanted.has(a.key) ? 'disabled' : ''}><code>${esc(a.label)}</code>${a.problem ? `<small>${esc(a.problem)}</small>` : a.shape !== 'scalar' ? `<small>${a.shape}</small>` : ''}</label>`).join('')}</div></section>`
        : '';
    return `<div class="cp-picker-panel"><div class="cp-flex"><strong>Choose quantities</strong><span class="cp-spacer"></span>${items.length > 8 ? `<input type="search" id="cp-search" value="${esc(search)}" aria-label="Filter quantities" placeholder="Find a quantity">` : ''}${btn('pick', null, 'check', 'Done', '', 'cp-new')}</div>
 ${!ready ? '<small>Sample models without a known shape to see shared quantities.</small>' : !usable.length ? '<p class="cp-warn">No shared quantities. Names and shapes must match.</p>' : ''}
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
  function diffPanel(rows: Model[], changes: Change[]) {
    if (!changesOpen || !changes.length) return '';
    return `<div class="cp-scroll cp-changes"><table><thead><tr><th>Binding</th>${rows.map((r) => `<th>${named(r)} ${esc(r.path)}</th>`).join('')}</tr></thead><tbody>${changes.map((d) => `<tr><th>${esc(d.key)}</th>${d.text.map((t) => `<td>${t ? `<pre>${esc(t)}</pre>` : '—'}</td>`).join('')}</tr>`).join('')}</tbody></table></div>`;
  }
  function details(r: Model) {
    const f = r.fitted;
    return `<section class="cp-inspect"><div class="cp-flex">${named(r)}<strong>${esc(r.path)}</strong><span class="cp-spacer"></span>${btn('info', r, 'close', '', 'Close source', 'cp-quiet')}</div>
 ${r.fit ? `<p>${esc(r.method)} · ${r.fit.retained.toLocaleString('en-US')} draws${f ? ` · seed ${f.seed}${f.backend === 'nuts' ? ' · ' + esc(f.metric) + ' metric' : ''}` : ''}</p><div class="cp-details-stats" data-stats="${r.id}"></div>` : ''}<div class="cp-source" role="region" aria-label="Source for ${r.letter}"></div></section>`;
  }
  let snapshot: { model: Model; slot: HTMLElement; editor: { destroy(): void } } | null = null;
  function showSnapshot() {
    const slot = pane.querySelector<HTMLElement>('.cp-source');
    if (snapshot && (!slot || snapshot.model !== inspect)) {
      snapshot.editor.destroy();
      snapshot = null;
    }
    if (!slot) return;
    if (snapshot) {
      slot.replaceWith(snapshot.slot);
      return;
    }
    const model = inspect!;
    const editor = host.mountEditor(slot, {
      initialSource: model.source,
      initialReadOnly: true,
      lintBundle: () => model.execution.opts?.bundle,
    });
    snapshot = { model, slot, editor };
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
        d.iterations +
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
    if (r.worker)
      return `<div class="cp-flex"><div class="cp-busy"><span data-live="${r.id}">${esc(r.status)}</span><progress max="100" value="${r.progress}" data-prog="${r.id}"></progress></div>${btn('stop', r, 'stop', 'Stop')}</div>`;
    return `<div class="cp-run" data-sampler="${r.id}"></div>`;
  }
  function runTitle(r: Model, rows: Model[], changes: Change[]) {
    let n = 1;
    while (
      n < r.path.split('/').length &&
      rows.some(
        (x) => x.path !== r.path && x.path.split('/').slice(-n).join('/') === r.path.split('/').slice(-n).join('/'),
      )
    )
      n++;
    const title = r.path.split('/').slice(-n).join('/');
    const idx = rows.indexOf(r);
    const edits = changes.filter((d) => d.text[idx]).map((d) => d.text[idx]);
    return `<div class="cp-flex cp-name">${named(r)}<strong title="${esc(r.path)}">${esc(title)}</strong>
 <span class="cp-spacer"></span>${btn('info', r, 'code', '', 'Source ' + r.letter, 'cp-quiet')}${btn('remove', r, 'close', '', 'Remove ' + r.letter, 'cp-quiet')}</div>
 <div class="cp-flex cp-id"><code>${esc(r.name)}</code>${r.schema ? `<span>· ${r.schema.size} ${r.schema.size === 1 ? 'field' : 'fields'}</span>` : ''}</div>
 ${edits.length && edits.length < 5 ? `<div class="cp-edits">${edits.map((t) => `<code title="${esc(t)}">${esc(t)}</code>`).join('')}</div>` : ''}`;
  }
  function result(r: Model, i: number, qs: Quantity[]) {
    const error = r.error ? `<div class="cp-err">${esc(r.error)}</div>` : '';
    const summary = r.fit
      ? `<div class="cp-bits"><span>${esc(r.method)} · ${r.fit.retained.toLocaleString('en-US')} draws</span>${diagnostics(r)}</div>`
      : '';
    const lines = qs
      .map((q) =>
        r.failures.has(q.key)
          ? `<div class="cp-err">${esc(r.failures.get(q.key))}</div>`
          : q.data[i]
            ? `<div class="cp-pair"><code>${esc(q.label)}</code><span>mean <b>${fmt(q.data[i].mean)}</b></span></div>`
            : '',
      )
      .join('');
    return error + summary + (!r.worker ? lines : '') + sampler(r);
  }

  function placeCutLabels(host: HTMLElement) {
    for (const graph of Array.from(host.querySelectorAll('.cp-graph:has([data-cut="high"])'))) {
      const [a, b] = Array.from(graph.querySelectorAll('.cp-rule span'), (el) => el.getBoundingClientRect());
      graph.classList.toggle('cp-stagger', a.right + 5 > b.left && b.right + 5 > a.left);
    }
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
    const head = `<div class="cp-toolbar cp-pins-head"><strong>${group.length} ${group.length === 1 ? 'model' : 'models'}</strong>
 ${changes.length ? btn('changes', null, 'code', changesOpen ? 'Hide changes' : changes.length + ' changed binding' + (changes.length > 1 ? 's' : ''), '', 'cp-quiet') : rows.length > 1 ? '<span>Same bindings</span>' : ''}
 <span class="cp-spacer"></span>${pending.length > 1 ? btn('all', null, 'run', 'Sample pending', '', 'cp-primary') : ''}</div>`;
    const main = `<div class="cp-board"><div class="cp-flow">
    <article class="cp-shared cp-card">${
      choices ||
      `<strong>Shared quantities</strong>
    ${qs.length ? qs.map((q) => `<code>${esc(q.label)}</code>`).join('') : '<span>Choose shared parameters or generated quantities.</span>'}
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
    return head + main + (inspect && group.includes(inspect) ? details(inspect) : '') + diffPanel(rows, changes);
  }
  function warnings(rows: Model[], items: Field[], ready: boolean, qs: Quantity[]) {
    if (!ready) return '';
    const lost = [...wanted].filter((key) => !items.some((a) => a.key === key && !a.problem));
    const messages = lost.map(
      (key) => esc(key) + ' · ' + esc(items.find((a) => a.key === key)?.problem || 'Absent from all models'),
    );
    const none = !items.some((a) => !a.problem);
    const diff = unique(rows.map(signature)).length > 1;
    const changed = qs.filter((q) => q.varies);
    return `${none || messages.length || diff ? `<div class="cp-note ${none || messages.length ? 'cp-warn' : ''}">${none ? 'No comparable quantities. Names and shapes must match.' : diff ? 'Only shared quantities with matching shapes appear here.' : ''}${messages.length ? ' Not compared · ' + messages.join(' / ') : ''}</div>` : ''}
 ${changed.length ? `<section class="cp-note"><span class="cp-warn">Definitions differ. Check the meaning and units before comparing.</span>${changed.map((q) => rows.map((r) => `<div class="cp-formula">${named(r)} <code>${esc(sourceOf(r, q.key) || q.label)}</code></div>`).join('')).join('')}</section>` : ''}`;
  }
  const quantileSets = {
    '': 'Presets',
    '0.25, 0.5, 0.75': 'Quartiles',
    '0.16, 0.5, 0.84': 'Central 68%',
    '0.05, 0.5, 0.95': 'Central 90%',
    '0.025, 0.5, 0.975': 'Central 95%',
    '0.005, 0.5, 0.995': 'Central 99%',
  };
  function qControls() {
    return `<form id="cp-qform" class="cp-toolbar">
 <label class="cp-field cp-quick"><strong>Quick plot</strong><select id="cp-plot-type">${options(quickPlots, quickPlot)}</select></label>
 <label for="cp-qs"><strong>Quantiles</strong></label>
 <input id="cp-qs" aria-label="Custom quantiles" value="${esc(qEdit ?? quantiles.join(', '))}" placeholder="Separate with commas" autocomplete="off">
 <select aria-label="Quantile presets" id="cp-preset">${options(quantileSets, '')}</select>
 <button class="cp-new" type="submit">Apply</button>${qError ? `<span class="cp-err" role="alert">${esc(qError)}</span>` : ''}</form>`;
  }
  function setQuantiles(s: string) {
    const a = s.trim().split(/[\s,]+/);
    if (a.some((t) => !/^(\d+\.?\d*|\.\d+)(e[+-]?\d+)?$/i.test(t) || Number(t) > 1)) {
      qError = 'Enter quantiles from 0 to 1.';
      qEdit = s;
    } else {
      quantiles = unique(a.map(Number)).sort((a, b) => a - b);
      qError = '';
      qEdit = null;
    }
    render();
  }
  // Quick and expanded plots share one distribution and threshold per quantity.
  const quickPlots = { violin: 'Violin', box: 'Box and whiskers', whiskers: 'Whiskers' };
  const largePlots = { off: 'Off', density: 'Density', kde: 'KDE', ecdf: 'ECDF', qq: 'Q–Q' };
  let quickPlot: keyof typeof quickPlots = 'violin';

  function bounds(
    series: Series[],
    p0 = Math.min(0.0025, quantiles[0]),
    p1 = Math.max(0.9975, quantiles[quantiles.length - 1]),
  ) {
    const lo = Math.min(...series.map((a) => a.q(p0))),
      hi = Math.max(...series.map((a) => a.q(p1)));
    const pad = hi > lo ? (hi - lo) * 0.055 : Math.max(0.5, Math.abs(hi) * 0.05);
    return [lo - pad, hi + pad];
  }
  const cutText = (x: number) => String(+x.toPrecision(8));
  function condition(cfg: Settings) {
    const { op, cut, high } = cfg;
    return op === 'between'
      ? `${cutText(Math.min(cut, high))} ≤ x ≤ ${cutText(Math.max(cut, high))}`
      : `x ${op} ${cutText(cut)}`;
  }
  function rulePosition(x: number, lo: number, hi: number) {
    const p = (100 * (x - lo)) / (hi - lo);
    const anchor = Math.min(50, 4 * p) + Math.max(0, 4 * p - 350);
    return 'left:' + p + '%;--label-x:' + -anchor + '%';
  }
  function mark(q: Quantity, lo: number, hi: number) {
    return (q.cfg.op === 'between' ? ['cut', 'high'] : ['cut'])
      .map((key) => {
        const x = key === 'cut' ? q.cfg.cut : q.cfg.high;
        return `<div class="cp-rule" data-cut="${key}" data-lo="${lo}" data-hi="${hi}" style="${rulePosition(x, lo, hi)}" ${x < lo || x > hi ? 'hidden' : ''}><span>${cutText(x)}</span></div>`;
      })
      .join('');
  }
  // Moving the threshold changes only the rules and probabilities, never the draws or curves.
  function moveCut(host: HTMLElement, q: Quantity, key: 'cut' | 'high', value: number, editing = false) {
    q.cfg[key] = value;
    const field = host.querySelector<HTMLInputElement>('[data-setting="' + key + '"]')!;
    if (!editing) field.value = cutText(value);
    field.title = String(value);
    const slider = host.querySelector<HTMLInputElement>('.cp-drag');
    if (slider && key === 'cut') slider.value = String(value);
    host.querySelectorAll<HTMLElement>('[data-cut="' + key + '"]').forEach((line) => {
      const lo = +line.dataset.lo!,
        hi = +line.dataset.hi!;
      line.hidden = value < lo || value > hi;
      line.style.cssText = rulePosition(value, lo, hi);
      line.firstElementChild!.textContent = cutText(value);
    });
    if (q.cfg.op === 'between') placeCutLabels(host);
    host.querySelector('.cp-stat thead th:last-child')!.textContent = 'P(' + condition(q.cfg) + ')';
    host.querySelectorAll('.cp-prob').forEach((cell, i) => (cell.textContent = pct(prob(q.live[i], q.cfg))));
  }
  function dragCut(e: PointerEvent) {
    const graph = (e.target as Element).closest<HTMLElement>('.cp-graph,.cp-forest');
    const line = graph?.querySelector<HTMLElement>('.cp-rule');
    if (!graph || !line || e.button !== 0 || !e.isPrimary) return;
    const host = graph.closest<HTMLElement>('.cp-output')!,
      q = chartState.find((q) => q.key === host.dataset.key)!;
    const rect = graph.getBoundingClientRect(),
      left = rect.left + graph.clientLeft,
      width = rect.width - graph.clientLeft;
    const lo = +line.dataset.lo!,
      hi = +line.dataset.hi!,
      scale = (hi - lo) / width;
    const clamp = (x: number) => Math.max(lo, Math.min(hi, x));
    const at = clamp(lo + (e.clientX - left) * scale);
    const key = q.cfg.op === 'between' && Math.abs(q.cfg.high - at) < Math.abs(q.cfg.cut - at) ? 'high' : 'cut';
    let last = e.clientX;
    e.preventDefault();
    graph.setPointerCapture(e.pointerId);
    if (!e.shiftKey) moveCut(host, q, key, at);
    graph.onpointermove = (ev: PointerEvent) => {
      if (ev.pointerId !== e.pointerId) return;
      const delta = (ev.clientX - last) * scale * (ev.shiftKey ? 0.05 : 1);
      last = ev.clientX;
      moveCut(host, q, key, clamp(q.cfg[key] + delta));
    };
    graph.onlostpointercapture = () => {
      graph.onpointermove = graph.onlostpointercapture = null;
    };
  }
  function ticks(lo: number, hi: number) {
    return `<div class="cp-axis">${[0, 0.25, 0.5, 0.75, 1].map((t) => `<span style="left:${100 * t}%">${fmt(lo + t * (hi - lo))}</span>`).join('')}</div>`;
  }
  function curves(q: Quantity, lo: number, hi: number) {
    const factor = (20 + (q.cfg.bandSteps || 0)) / 20;
    const lines = q.data.map((a) => a && kde(a, lo, hi, q.cfg.bandwidth, factor));
    const peak = Math.max(0, ...lines.map((line) => (line ? Math.max(...line.map((p) => p[1])) : 0)));
    return { lines, peak, factor };
  }
  function inlinePlots(q: Quantity) {
    const [lo, hi] =
      quickPlot === 'box'
        ? bounds(q.live, 0, 1)
        : quickPlot === 'whiskers'
          ? bounds(q.live, quantiles[0], quantiles[quantiles.length - 1])
          : bounds(q.live);
    const x = (v: number) => (100 * (v - lo)) / (hi - lo);
    const smooth = quickPlot === 'violin' ? curves(q, lo, hi) : null;
    return q.data.map((a, i) => {
      if (!a) return '';
      const pos = (p: number) => x(a.q(p));
      const span = (p: number, r: number) => `left:${pos(p)}%;right:${100 - pos(r)}%`;
      let shape = '',
        description = '';
      if (smooth) {
        const line = smooth.lines[i];
        if (line) {
          const side = (sign: number) =>
            line.map(([v, y]) => x(v).toFixed(3) + ',' + ((sign * 16 * y) / smooth.peak).toFixed(2));
          const d = 'M' + side(-1).join(' L') + ' L' + side(1).reverse().join(' L') + ' Z';
          shape = `<svg viewBox="0 -18 100 36" preserveAspectRatio="none" aria-hidden="true"><path d="${d}" vector-effect="non-scaling-stroke"/></svg>`;
          description = 'Estimated density on a shared scale';
        } else {
          shape = `<i class="cp-point" style="left:${pos(0.5)}%"></i>`;
          description = 'Point mass at ' + fmt(a.q(0.5));
        }
      } else if (quickPlot === 'box') {
        shape = `<b style="${span(0, 1)}"></b><span class="cp-box" style="${span(0.25, 0.75)}"></span><i class="cp-middle" style="left:${pos(0.5)}%"></i>`;
        description = `Box Q0.25–Q0.75 with median ${fmt(a.q(0.5))}. Whiskers from minimum ${fmt(a.q(0))} to maximum ${fmt(a.q(1))}`;
      } else {
        shape = `<b style="${span(quantiles[0], quantiles[quantiles.length - 1])}"></b>`;
        description = 'Selected quantiles';
      }
      const marks = quantiles
        .map(
          (p) =>
            `<i class="${p === 0.5 ? 'median' : 'tick'}" title="Q${p} · ${fmt(a.q(p))}" style="left:${pos(p)}%"></i>`,
        )
        .join('');
      return `<div class="cp-forest cp-${quickPlot}" role="img" aria-label="${description}" title="${description}. Drag the threshold. Hold Shift for finer control.">${shape}${mark(q, lo, hi)}${marks}</div>`;
    });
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
      `<label class="cp-field">${axis} model<select data-setting="qq${axis}" data-previous="${selected?.id || 0}">${selected ? '' : '<option value="">Select</option>'}${live.map((r) => `<option value="${r.id}" ${r === selected ? 'selected' : ''}>${r.letter}</option>`).join('')}</select></label>`;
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
      ? `<label class="cp-field">Bins<input type="number" data-setting="bins" aria-label="Density bins for ${esc(q.label)}" inputmode="numeric" min="1" max="${Number.MAX_SAFE_INTEGER}" step="1" required value="${count}"><small class="cp-err">Enter a positive whole number.</small></label>`
      : '';
    const bandwidth = smooth ? bandwidthControl(q, smooth) : '';
    const caption =
      type === 'density' ? 'Sample density' : type === 'kde' ? 'Kernel density estimate' : 'Cumulative probability';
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
    const component =
      q.size > 1
        ? `<label class="cp-field">Index<input data-setting="index" type="number" min="1" max="${q.size}" value="${cfg.index + 1}"> of ${q.size}</label>`
        : '';
    const label = esc(q.label);
    const head = `<div class="cp-toolbar cp-qhead"><strong><code>${label}</code></strong>${component}${q.gen ? '<span>Generated</span>' : ''}<span class="cp-spacer"></span>${
      q.live.length
        ? `<span class="cp-prob-controls"><label class="cp-field">Probability<select data-setting="op" aria-label="Probability condition">${options({ '>': '>', '<': '<', between: 'between' }, cfg.op)}</select></label>
 <input data-setting="cut" type="number" step="any" aria-label="Threshold for ${label}" value="${cutText(cfg.cut)}" title="${cfg.cut}">${cfg.op === 'between' ? `and <input data-setting="high" type="number" step="any" aria-label="Upper threshold for ${label}" value="${cutText(cfg.high)}" title="${cfg.high}">` : ''}</span> <label class="cp-field cp-big-type">Large plot<select data-setting="plot" aria-label="Large plot for ${label}">${options(largePlots, cfg.plot || 'off')}</select></label>`
        : ''
    }</div>`;
    const title = esc(condition(cfg));
    const plots = inlinePlots(q);
    const body = rows
      .map((r, i) => {
        const a = q.data[i];
        return `<tr style="--ink:${color(r)}"><th scope="row">${named(r)} <span data-method="${r.id}">${esc(!r.fit ? r.methodSelect.selectedOptions[0]?.textContent || '' : r.method)}</span></th>
    ${a ? `<td>${plots[i]}</td><td>${fmt(a.mean)}</td><td>${fmt(a.sd)}</td>${quantiles.map((p) => `<td>${fmt(a.q(p))}</td>`).join('')}<td class="cp-prob">${pct(prob(a, cfg))}</td>` : `<td colspan="${quantiles.length + 4}">${esc(r.failures.get(q.key) || (r.worker ? r.status : r.error ? 'Run failed' : r.projecting ? 'Computing' : 'No draws'))}</td>`}</tr>`;
      })
      .join('');
    return `<section class="cp-output" data-key="${esc(q.key)}">${head}${q.live.length ? `<div class="cp-scroll"><table class="cp-stat"><thead><tr><th>Model</th><th>${quickPlots[quickPlot]}</th><th>Mean</th><th>SD</th>${quantiles.map((p) => `<th>Q${p}</th>`).join('')}<th>P(${title})</th></tr></thead><tbody>${body}</tbody></table></div>${cfg.plot && cfg.plot !== 'off' ? largePlot(q, rows) : ''}` : ''}</section>`;
  }

  let chartState: Quantity[] = [];
  function hideChoices() {
    const term = $('#cp-search') ? search.trim().toLowerCase() : '';
    $$('.cp-choice').forEach((el) => (el.hidden = !el.dataset.name!.toLowerCase().includes(term)));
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
    const blocked = $<HTMLDetailsElement>('.cp-picker-panel details')?.open;
    const focusKey = active?.matches('.cp-choice input') ? active.value : null;
    const offsets = $$('.cp-choices').map((el) => el.scrollTop);
    const scroll = pane.scrollTop,
      rows = group,
      { ready, items } = inventory(rows);
    const qs = (chartState = selected(rows, items)),
      panel = pickPanel(items, ready);
    const empty = `<section class="cp-blank">${icon('branch', 23)}<strong>Compare posterior quantities</strong><span>Select Add to compare. Edit the model or open another file, then add the next model.</span><span>Choose the shared quantities here and select a sampler for each model.</span>
 ${btn('files', null, 'code', 'Browse models', '', 'cp-new')}</section>`;
    const message = ctx?.sourceErrors?.[0]?.message;
    pane.innerHTML =
      working() +
      (message ? `<div class="cp-note cp-err">${esc(message)}</div>` : '') +
      (rows.length
        ? revisions(rows, qs, modelDiff(rows), panel) +
          warnings(rows, items, ready, qs) +
          (qs.length
            ? qControls() +
              qs
                .filter((q) => q.live.length)
                .map((q) => table(q, rows))
                .join('')
            : '')
        : empty);
    showSnapshot();
    for (const mount of Array.from(pane.querySelectorAll<HTMLElement>('[data-stats]')))
      mount.append(byID(mount.dataset.stats).stats!);
    for (const mount of Array.from(pane.querySelectorAll<HTMLElement>('[data-sampler]')))
      mount.append(byID(mount.dataset.sampler).control);
    updatePending();
    if (blocked && $<HTMLDetailsElement>('.cp-picker-panel details'))
      $<HTMLDetailsElement>('.cp-picker-panel details').open = true;
    pane.scrollTop = scroll;
    if (restore) {
      const el = document.getElementById(restore.id) as HTMLInputElement | null;
      el?.focus({ preventScroll: true });
      if (el && restore.a != null) el.setSelectionRange(restore.a, restore.b);
    }
    hideChoices();
    $$('.cp-choices').forEach((el, i) => (el.scrollTop = offsets[i] || 0));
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
    notice = '';
    switch (b.dataset.do) {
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
      case 'remove':
        stop(r);
        if (r.projectionWorker) cancelAllSampling(r.projectionWorker);
        group = group.filter((x) => x !== r);
        if (!group.length) {
          wanted.clear();
          settings.clear();
          picker = true;
          changesOpen = false;
          search = '';
          seq = 0;
        }
        if (inspect === r) inspect = null;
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
      case 'pick':
        picker = !picker;
        search = '';
        render();
        if (picker) $('.cp-picker-panel')?.scrollIntoView({ block: 'nearest' });
        return;

      case 'all':
        pendingModels().forEach((r) => r.apply.click());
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
    if (t.id === 'cp-binding') focusName = v;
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
      } else if (k === 'index' && t.validity.valid && Number.isFinite(t.valueAsNumber))
        cfg.index = t.valueAsNumber - 1;
    } else return;
    render();
  }
  function typing(e: Event) {
    const el = e.target as HTMLInputElement;
    if (el.id === 'cp-stmt') {
      const item = draft?.item || bindings().find((x) => x.name === focusName);
      if (!item) return;
      if (!draft) draft = { item, userSource: input(), path: ctx.currentPath, text: el.value };
      draft.text = el.value;
      if (draft.text === draft.item.text) draft = null;
      $$('[data-do="apply"],[data-do="discard"]').forEach((b) => (b.disabled = !draft));
      $$('[data-do="edit"],[data-do="source"],#cp-binding').forEach((b) => (b.disabled = !!draft));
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
      if (Number.isFinite(el.valueAsNumber))
        moveCut(host, q, el.dataset.setting === 'high' ? 'high' : 'cut', el.valueAsNumber, true);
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
      if (t.closest('.cp-prob-controls') && t.type === 'number') t.value = cutText(+t.title);
    });
    pane.addEventListener('keydown', (e) => {
      const el = e.target as HTMLInputElement;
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
      observeLayout.disconnect();
      resize.disconnect();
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
