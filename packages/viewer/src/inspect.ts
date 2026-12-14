// Inspect a working model or one frozen comparison branch without changing its fit.
import type { Ctx } from './types';
import type { Model } from './comparison';
import { escAttr as esc, posteriorDerivation } from './util.js';
import { engineBundle } from './bundle-context.js';
import { sendWorker, cancelAllSampling } from './worker.js';
import { mathWasmUrl } from './math-view.js';
import { plotLevels } from './plot-levels.js';
import { editChange } from './inspect-change.js';
import { priorControls } from './render-controls.js';
import { selectDefaultNode } from './dag.js';
import { setPlotEnabled } from './render-frame.js';
import { canJoin, priorResult, samplePrior } from './prior-sampling.js';

const fmt = (v: number) => (Number.isFinite(v) ? String(+v.toPrecision(5)) : '—');
const choose = (key: string, label: string, keys: string[], selected: string, titles?: string[]) =>
  `<label>${label} <select id="ix-${key}">${keys
    .map((k, i) => `<option value="${esc(k)}"${k === selected ? ' selected' : ''}>${esc(titles?.[i] ?? k)}</option>`)
    .join('')}</select></label>`;
const num = (key: string, label: string, value: number, extra = 'step="any"') =>
  `<label>${label} <input id="ix-${key}" type="number" ${extra} value="${value}"></label>`;

interface Block {
  part: string;
  binding: string;
  values: Float64Array[];
}
interface Row {
  id: string;
  name: string;
  binding: string;
  y: Float64Array;
  depth: number;
  size: number;
  peak: number;
}
interface Labels {
  labels?: Record<string, string>;
  groups?: Record<string, { binding: string; rows?: number[] }[]>;
}

function sidecar(text: string): Labels {
  const x = JSON.parse(text);
  if (
    !x ||
    Array.isArray(x) ||
    typeof x !== 'object' ||
    Object.values(x.labels ?? {}).some((s) => typeof s !== 'string') ||
    Object.values(x.groups ?? {}).some(
      (g) =>
        !Array.isArray(g) ||
        g.some(
          (s) =>
            typeof s?.binding !== 'string' ||
            (s.rows !== undefined &&
              (!Array.isArray(s.rows) || s.rows.some((i: number) => !Number.isInteger(i) || i < 1)))
        )
    )
  ) {
    throw Error('Use labels and groups of bindings with optional one-based rows.');
  }
  return x;
}

// Three-point local quadratic, on the displayed (possibly nonuniform) axis.
// Do not bridge a missing evaluation, or differentiate discrete probability mass.
export function localChange(x: number[], y: Float64Array, i: number) {
  const j = Math.min(x.length - 2, Math.max(i, 1));
  const l = (y[j] - y[j - 1]) / (x[j] - x[j - 1]),
    r = (y[j + 1] - y[j]) / (x[j + 1] - x[j]);
  const second = (2 * (r - l)) / (x[j + 1] - x[j - 1]);
  return [l + second * (x[i] - (x[j - 1] + x[j]) / 2), second];
}

export function mountInspect(ctx: Ctx) {
  const root = document.getElementById('surface-root')!;
  const pane = document.createElement('section');
  pane.id = 'ix-pane';
  pane.hidden = true;
  pane.setAttribute('aria-label', 'Inspect a model');
  document.getElementById('main')!.after(pane);
  const tab = document.createElement('button');
  tab.id = 'ix-tab';
  tab.textContent = 'Inspect';
  tab.type = 'button';
  tab.setAttribute('aria-controls', pane.id);
  document.getElementById('cp-tab')!.before(tab);
  const el = (id: string) => pane.querySelector<HTMLInputElement>('#ix-' + id)!;
  let branch: Model | undefined;
  let name = '',
    version: unknown,
    worker: Ctx | undefined,
    scan: any,
    request: any,
    cursor = 0;
  let priorJob: Ctx | undefined, posterior: any, lastRequest: any, start: any, fit: any;
  let pendingPrior: Ctx | undefined;
  const points = new Map<string, any>();
  let pointScope: unknown,
    pointTarget = '',
    priorSource = false,
    busy = '';
  let running = false,
    error = '',
    sequence = 0,
    flat = false,
    sort = 'peak',
    group = '',
    pin = '',
    labels: Labels = {},
    labelError = '';
  const expanded = new Set<string>();
  let rows: Row[] = [];
  const host = ctx.host.comparison;
  const source = () => branch?.source ?? ctx.currentSource;
  const path = () => branch?.path ?? ctx.currentPath;
  const env = () => branch?.env ?? ctx;
  const targets = () =>
    branch
      ? [branch.name]
      : [...(ctx.currentBindings?.keys() ?? [])].filter(
          (k) => posteriorDerivation(ctx, k) || ctx.derivationsState?.bindings.get(k)?.inferredType?.kind === 'measure'
        );
  let disposeChange: (() => void) | undefined;
  const options = () =>
    branch?.opts ?? {
      path: path()!,
      variant: ctx.currentVariantId,
      bundle: engineBundle({
        bundleSources: ctx.currentBundleSources,
        bundleFiles: ctx.currentBundleFiles,
        bundleResolutions: ctx.currentBundleResolutions,
      }),
    };
  function newWorker() {
    return {
      CONFIG: ctx.CONFIG,
      SAMPLER_WORKER_URL: ctx.SAMPLER_WORKER_URL,
      rootSeed: ctx.rootSeed,
      pendingRequests: new Map(),
      samplerReqId: 0,
      samplingGeneration: 0,
    } as unknown as Ctx;
  }
  function prepareDraws() {
    const d = posteriorDerivation(env(), name);
    posterior = branch ? branch.measure : d ? ctx.measureCache.get(name) : undefined;
    priorSource = !posterior;
    fit = !branch && ctx.inspectFit?.name === name && ctx.inspectFit.version === version ? ctx.inspectFit : undefined;
    start = (branch ? branch.menu : ctx).inferenceOpts?.initPositions?.[0];
    const state = env().derivationsState;
    const prior = d?.kind === 'bayesupdate' ? d.from : !d ? name : null;
    if (
      !prior ||
      state?.bindings.get(prior)?.inferredType?.mass !== 'normalized' ||
      posteriorDerivation(env(), prior)
    ) {
      priorJob = undefined;
      return;
    }
    const previous = !branch && priorResult(ctx, prior);
    if (
      priorJob &&
      priorJob.derivationsState === state &&
      priorJob.currentPlotBindingName === prior &&
      priorJob.plotsPrior === previous
    )
      return;
    priorJob = {
      plotsPrior: previous,
      ...newWorker(),
      currentPlotBindingName: prior,
      currentSource: source(),
      currentPath: path(),
      workerEnvReset: branch?.workerEnvReset ?? ctx.workerEnvReset,
      currentExecution: branch?.execution ?? ctx.currentExecution,
      derivationsState: state,
      rootSeed: branch?.menu.rootSeed ?? ctx.rootSeed,
      REJECTION_BUDGET: ctx.REJECTION_BUDGET,
      measureCache: new Map(),
      priorDefaultCount: 48,
      onPriorSample: (append: boolean) => void run(false, undefined, { append }),
    } as Ctx;
    if (previous) priorJob.measureCache.set(prior + '|prior', previous);
  }
  function stop() {
    disposeChange?.();
    disposeChange = undefined;
    sequence++;
    if (pendingPrior) cancelAllSampling(pendingPrior);
    pendingPrior = undefined;
    if (worker) cancelAllSampling(worker);
    worker = undefined;
    running = false;
  }
  function close() {
    stop();
    pane.hidden = true;
    root.classList.remove('ix-open');
    tab.classList.remove('on');
    tab.setAttribute('aria-pressed', 'false');
    branch = undefined;
  }
  async function run(auto = false, profile?: string, action: { append?: boolean; fit?: string; fitFor?: string } = {}) {
    if (
      !name ||
      !source() ||
      (!branch && (ctx.pendingSourceUpdate || ctx.sourceErrors?.length || ctx.currentSource !== host.current()))
    ) {
      error = 'Select a valid model and wait for its source to finish parsing.';
      return render();
    }
    if (action.append !== undefined) stop();
    const id = ++sequence;
    busy =
      action.append !== undefined
        ? 'Sampling prior…'
        : action.fit
          ? 'Fitting ' + action.fit.toUpperCase() + '…'
          : profile
            ? 'Profiling…'
            : 'Evaluating…';
    running = true;
    error = '';
    render();
    const timer = auto
      ? window.setTimeout(() => {
          if (sequence !== id) return;
          stop();
          error = 'Automatic scan stopped after one second. Continue to run the full scan.';
          render();
        }, 1100)
      : undefined;
    try {
      // Keep the previous draws and settings until the new scan succeeds.
      let job = priorJob;
      if (action.append !== undefined && job) {
        pendingPrior = job = {
          ...job,
          measureCache: new Map(job.measureCache),
          priorSettings: structuredClone(job.priorSettings),
        };
        await samplePrior(job, job.currentPlotBindingName!, true, action.append, (done, count) => {
          if (sequence === id) {
            el('progress').value = String(done / count);
            el('done').textContent = done + ' / ' + count;
          }
        });
        if (sequence !== id) return;
        cancelAllSampling(job);
        if (!action.append)
          request = {
            quantity: request.quantity,
            component: request.component,
            vary: request.vary,
            fixed: request.fixed,
            resolution: request.resolution,
          };
        busy = 'Evaluating…';
        render();
      }
      let model;
      if (!worker) {
        worker = newWorker();
        const opts = options();
        const previous = job && priorResult(job);
        const measure = priorSource ? previous : posterior;
        const point = !measure && !request.useDraws ? (request.point ?? (!fit ? start : undefined)) : undefined;
        model = {
          source: source(),
          opts,
          name,
          measure,
          point: point === false ? undefined : point,
          fitted: fit?.measure,
          useFit: request.useFit,
          prior: job?.currentPlotBindingName,
          keepPreview: true,
          seed: previous?.priorRun?.seed ?? job?.rootSeed ?? ctx.rootSeed,
          label: measure ? (priorSource ? 'Prior' : 'Posterior') : 'Start',
        };
      }
      const reply: any = await sendWorker(worker, {
        type: 'inspect',
        model,
        wasmApiUrl: mathWasmUrl(ctx.CONFIG, document.baseURI),
        request: {
          quantiles: plotLevels(ctx).quantiles,
          ...request,
          profile,
          fit: action.fit,
          fitFor: action.fitFor,
          start: action.fit ? scan?.anchor : undefined,
        },
      });
      if (sequence !== id) return;
      scan = reply.result;
      if (pendingPrior) {
        priorJob = pendingPrior;
        pendingPrior = undefined;
      }
      if (scan.priorPreview && job) {
        const n = scan.samples.length;
        const preview = scan.priorPreview;
        job.measureCache.set(job.currentPlotBindingName + '|prior', {
          ...preview,
          priorRun: { count: n, total: n, seed: scan.seed, fresh: false, appendable: canJoin(preview, n) },
        } as any);
        delete scan.priorPreview;
      }
      for (const preset of scan.presets ?? []) {
        const label = ['MLE', 'MAP', 'Start', 'Manual', 'Draw', 'Reference'].includes(preset.name)
          ? 'Model · ' + preset.name
          : preset.name;
        points.set(label, preset.values);
      }
      if (start != null) points.set('Start', start);
      if (scan.fitted != null) points.set(fitName(), scan.fitted);
      if (scan.x) {
        cursor = nearest(scan.x, scan.anchorX);
        request = { ...request, quantity: scan.quantity, component: scan.component, index: scan.index };
        if (action.fit) {
          const pointLabel = action.fit.toUpperCase();
          points.set(pointLabel, scan.fittedPoint);
          if (action.fitFor)
            request.fixed = { ...request.fixed, [action.fitFor]: { pointLabel, point: scan.fittedPoint } };
        }
        if ((action.fit && !action.fitFor) || request.values || !scan.drawLabel) {
          request.point = scan.reference;
          request.pointLabel = scan.label;
          delete request.values;
        }
        pin = '';
      }
      lastRequest = { ...request };
    } catch (e) {
      if (sequence === id) {
        error = (e as Error).message;
        if (lastRequest) request = { ...lastRequest };
        if (scan?.drawLabel) priorSource = scan.drawLabel === 'Prior';
        stop();
      }
    } finally {
      window.clearTimeout(timer);
    }
    if (id === sequence || (!running && !pane.hidden)) {
      running = false;
      render();
    }
  }

  function changeModel() {
    const original = { source: source()!, opts: options() };
    const pinned = rows.find((r) => r.id === pin)?.binding;
    const binding = pinned || scan?.vary?.split('[')[0];
    const focus = env().currentBindings?.get(binding)?.line;
    const measure = posterior;
    let task: Ctx | undefined;
    const cancel = () => {
      if (task) cancelAllSampling(task);
      task = undefined;
    };
    const series = (scan.quantity || '') + (scan.size > 1 ? '[' + (scan.component + 1) + ']' : '');
    const scroll = pane.scrollTop;
    disposeChange = editChange(pane, {
      ctx,
      original,
      branch,
      name,
      focus,
      series,
      count: scan.drawLabel === 'Posterior' && scan.samples.length > 1 ? scan.samples.length : 0,
      async estimate(alternative) {
        const job = (task = newWorker());
        try {
          const response: any = await sendWorker(job, {
            type: 'inspect',
            wasmApiUrl: mathWasmUrl(ctx.CONFIG, document.baseURI),
            model: { ...original, measure, name, label: 'Posterior' },
            request: {
              quantity: scan.quantity,
              component: scan.component,
              vary: scan.vary,
              quantiles: plotLevels(ctx).quantiles,
              alternative,
            },
          });
          return response.result;
        } finally {
          if (job === task) cancel();
        }
      },
      cancel,
      exit(opened) {
        if (opened) return close();
        disposeChange?.();
        disposeChange = undefined;
        render();
        pane.scrollTop = scroll;
      },
    });
    pane.scrollTop = 0;
  }
  function fitName() {
    return 'Fit · ' + fit.objective.toUpperCase() + (fit.constrained ? ' (constrained)' : '');
  }
  function reset(quantity?: string) {
    stop();
    scan = undefined;
    if (pointScope !== env().derivationsState || pointTarget !== name) {
      pointScope = env().derivationsState;
      pointTarget = name;
      points.clear();
    }
    prepareDraws();
    lastRequest = undefined;
    request = { quantity, useFit: !posterior && !!fit, pointLabel: !posterior && fit ? fitName() : undefined };
    pin = '';
    group = '';
    expanded.clear();
    error = '';
    if (name) void run(true);
    else render();
  }
  function open(model?: Model, focus?: string, quantity?: string) {
    ctx.comparison.closeCompare();
    branch = model;
    version = ctx.bundleVersion;
    root.classList.add('ix-open');
    pane.hidden = false;
    tab.classList.add('on');
    tab.setAttribute('aria-pressed', 'true');
    const names = targets();
    name =
      model?.name ||
      focus ||
      (names.includes(ctx.currentPlotBindingName!)
        ? ctx.currentPlotBindingName!
        : names.find((k) => posteriorDerivation(ctx, k)) || names[0] || '');
    labels = {};
    labelError = '';
    const current = source();
    void host.analysisFile?.(path()).then((text?: string) => {
      if (pane.hidden || current !== source() || !text) return;
      try {
        labels = sidecar(text);
      } catch (e) {
        labelError = (e as Error).message;
      }
      render();
    });
    reset(quantity);
  }
  const nearest = (values: number[], v: number) =>
    values.reduce(
      (j, x, i) =>
        Number.isFinite(x) && (!Number.isFinite(values[j]) || Math.abs(x - v) < Math.abs(values[j] - v)) ? i : j,
      0
    );
  function totals() {
    return [
      ['Total', scan.total, 1],
      ...(scan.prior
        ? [
            ['Prior', scan.prior, 2],
            ['Likelihood', scan.likelihood, 0],
          ]
        : []),
      ...(scan.profile
        ? [
            [
              scan.profile.objective === 'likelihood'
                ? 'Profile likelihood'
                : scan.prior
                  ? 'Profile posterior'
                  : 'Profile joint',
              scan.profile.delta,
              4,
            ],
          ]
        : []),
    ] as [string, Float64Array, number][];
  }

  function profileKeys(s: any): string[] {
    return s.axes.filter(
      (a: string) =>
        a !== s.vary && a !== s.path.adjust && !Object.prototype.hasOwnProperty.call(request.fixed ?? {}, a)
    );
  }
  function referenceControls(s: any) {
    const d = posteriorDerivation(env(), name);
    const sampled = s?.drawLabel;
    const count = s?.samples?.length ?? 0;
    const base = request.pointLabel ?? (sampled ? 'draw:' + sampled : '');
    const choices = [
      ...(posterior ? ['draw:Posterior'] : []),
      ...(priorJob || sampled === 'Prior' ? ['draw:Prior'] : []),
      ...points.keys(),
    ];
    if (!choices.includes(base)) choices.push(base);
    const drawLabel = (k: string) => (k.startsWith('draw:') ? k.slice(5) + ' draw' : k || 'Enter values');
    const drawn = sampled && !request.pointLabel;
    const drawControls = (priorJob && priorSource) || (d && !posterior);
    return `${
      drawControls
        ? `<div class="ix-controls ix-draws">
      ${priorJob && priorSource ? '<div id="ix-prior"></div>' : ''}
      ${sampled === 'Prior' ? `<span>Prior · seed ${s.seed}${drawn ? '' : ' · ' + count + ' draws'}</span>` : ''}
      ${d && !posterior ? `<button data-action="plots" title="Choose a sampler and draw count in ${branch ? 'Compare' : 'Plots'}">Sample posterior…</button>` : ''}
      ${busy === 'Sampling prior…' && running ? '<progress id="ix-progress" max="1"></progress><span id="ix-done"></span>' : ''}
    </div>`
        : ''
    }
    ${
      s
        ? `<div class="ix-controls ix-ref">
      ${choose('base', 'Reference', choices, base, choices.map(drawLabel))}
      ${
        drawn
          ? `<span class="ix-index">${num('index', '', s.index + 1, `aria-label="Reference draw" required min="1" max="${count}" step="1"`)} of ${count}</span>
       ${count > 1 ? `<button data-action="median" title="Select the full draw nearest the median of ${esc(s.quantity)}" ${s.index === s.medianIndex ? 'disabled' : ''}>Median draw</button>` : ''}`
          : ''
      }
      ${s.x ? '<button data-action="save" title="Keep a copy of these values in the Reference list for this model in this session">Save point</button>' : ''}
      ${s.weights ? '<span title="Summaries and the draw strip use the original posterior weights">Weighted</span>' : ''}
    </div>`
        : ''
    }`;
  }
  function parameterControls(s: any) {
    const changed = request.fixed ?? {};
    const adjusted = new Set(s.path?.adjust ? [s.path.adjust] : s.path?.group === 'stdsimplex' ? s.path.peers : []);
    const held = s.axes.filter((a: string) => a !== s.vary && !adjusted.has(a));
    const drawn = !!s.drawLabel && !request.pointLabel;
    const base = drawn ? 'Draw' : 'Reference';
    const discrete = new Set(s.discreteAxes);
    const axisIndices = new Map<string, number>(s.axes.map((a: string, i: number) => [a, i]));
    const pinned = held.filter((a: string) => Object.prototype.hasOwnProperty.call(changed, a));
    const choices = [
      ['base', base],
      ['manual', 'Manual'],
    ];
    if (s.drawLabel === 'Posterior')
      choices.push(
        ['mean', 'Posterior mean'],
        ['0.5', 'Posterior median'],
        ['0.75', 'Posterior Q0.75'],
        ['0.99', 'Posterior Q0.99'],
        ['custom', 'Quantile…']
      );
    if (!discrete.size) {
      if (!points.has('MLE') && posteriorDerivation(env(), name)?.kind === 'bayesupdate')
        choices.push(['fit:mle', 'Fit MLE…']);
      if (!points.has('MAP')) choices.push(['fit:map', posteriorDerivation(env(), name) ? 'Fit MAP…' : 'Fit mode…']);
    }
    for (const label of points.keys()) choices.push(['point:' + label, label]);
    const field = (i: number) => {
      const key = s.axes[i],
        v = s.anchorValues?.[i];
      const rule = Object.prototype.hasOwnProperty.call(changed, key) ? changed[key] : undefined;
      const mode = rule?.pointLabel
        ? 'point:' + rule.pointLabel
        : typeof rule === 'number'
          ? 'manual'
          : rule === 'mean'
            ? 'mean'
            : rule
              ? [0.5, 0.75, 0.99].includes(rule.q)
                ? String(rule.q)
                : 'custom'
              : 'base';
      return `<div class="ix-field" data-axis="${i}">
        <label><span>${esc(key)}</span><input aria-label="${esc(key)} value" required type="number" step="${discrete.has(key) ? 1 : 'any'}" value="${v == null ? '' : +v.toPrecision(8)}" title="${v ?? ''}"></label>
        ${
          s.x
            ? `<select aria-label="${esc(key)} value source">${choices.map(([value, title]) => `<option value="${value}" ${mode === value ? 'selected' : ''}>${esc(title)}</option>`).join('')}</select>
        <input aria-label="${esc(key)} quantile" class="ix-q" type="number" min="0" max="1" required step="any" value="${rule?.q ?? 0.95}" ${mode === 'custom' ? '' : 'hidden'}>`
            : ''
        }
      </div>`;
    };
    const group = (title: string, keys: string[]) => {
      if (!keys.length) return '';
      const groups = new Map<string, string[]>();
      for (const key of keys) {
        const root = key.split('[')[0];
        if (!groups.has(root)) groups.set(root, []);
        groups.get(root)!.push(key);
      }
      const fields = Array.from(groups, ([root, list]) => {
        const values = list.map((k) => field(axisIndices.get(k)!)).join('');
        if (list.length < 4 || !s.x) return values;
        const id = title + ' ' + root;
        const fixedCount = list.filter((k) => Object.prototype.hasOwnProperty.call(changed, k)).length;
        const preview = list
          .slice(0, 2)
          .map((k) => fmt(s.anchorValues[axisIndices.get(k)!]))
          .join(', ');
        return `<details data-vector="${esc(id)}" ${openVectors.has(id) ? 'open' : ''}><summary>${esc(root)} · ${list.length} components · [${preview}, …]${fixedCount ? ' · ' + fixedCount + ' fixed' : ''}</summary>${values}</details>`;
      }).join('');
      return `<div class="ix-values"><span>${title}</span><div>${fields}</div></div>`;
    };
    const openVectors = new Set(
      [...pane.querySelectorAll<HTMLDetailsElement>('details[data-vector][open]')].map((d) => d.dataset.vector)
    );
    const hasFree = s.x && profileKeys(s).length;
    const hint = pinned.length
      ? hasFree
        ? 'The profile also holds ' +
          pinned.slice(0, 3).join(', ') +
          (pinned.length > 3 ? ' and ' + (pinned.length - 3) + ' more' : '') +
          ' fixed.'
        : 'All other parameters are fixed. There is nothing left to profile.'
      : drawn && s.samples.length > 1
        ? 'Each draw gives one full set of values. ' +
          (adjusted.size ? 'Linked components adjust together.' : 'Only ' + s.vary + ' varies across the scan.')
        : 'The dashed line marks zero change at the reference.';
    const generated = s.generated[s.quantity];
    return `<div id="ix-parameters">
      ${
        s.x
          ? `${group('Vary', [s.vary])}
      ${group('Adjust', [...adjusted] as string[])}
      ${group('Hold fixed', held)}`
          : group('Enter values', s.axes)
      }
      <div class="ix-help">
        ${generated ? `<span>${esc(s.quantity)}${s.size > 1 ? '[' + (s.component + 1) + ']' : ''} = ${fmt(s.selectedValue)} at the reference.</span>` : ''}
        ${s.x ? `<span>${esc(hint)}</span>` : ''}
        <button id="ix-apply" data-action="values" ${s.x ? 'hidden' : ''}>Apply values</button>
        ${Object.keys(changed).length ? '<button data-action="clear-values">Clear edits</button>' : ''}
      </div>
    </div>`;
  }

  function render() {
    if (pane.hidden) return;
    const s = scan;
    const scrolled = pane.querySelector<HTMLElement>('.ix-values:nth-last-child(2)>div')?.scrollTop;
    const quantities = s ? [...s.axes, ...Object.keys(s.generated)] : [];
    const generators: string[] | undefined = s?.generated[s.quantity];
    const free = s?.x ? profileKeys(s) : [];
    const freeNames = esc(free.slice(0, 3).join(', ')) + (free.length > 3 ? ' and ' + (free.length - 3) + ' more' : '');
    const actions = running
      ? '<button data-action="stop">Stop</button>'
      : error
        ? s
          ? '<button data-action="dismiss">Dismiss</button>'
          : '<button data-action="retry">Continue</button>'
        : '';
    pane.innerHTML = `<div class="ix-controls">
      ${branch ? `<button data-action="current">${esc(branch.letter)} · Back to editor model</button>` : ''}
      ${choose('target', 'Model', targets(), name)}
      ${
        s
          ? choose(
              'quantity',
              'Quantity',
              quantities,
              s.quantity,
              quantities.map((k) => k + (s.generated[k] ? ' · generated' : ''))
            )
          : ''
      }
      ${s?.size > 1 ? num('component', 'Component', s.component + 1, `step="1" min="1" max="${s.size}"`) : ''}
      ${generators ? choose('vary', 'Vary', generators, s.vary) : ''}
      ${
        s && !s.discreteAxes.length
          ? `${posteriorDerivation(env(), name)?.kind === 'bayesupdate' ? '<button data-action="mle" title="Maximise the likelihood over all parameters and use the result as a reference">Fit MLE</button>' : ''}
        <button data-action="map" title="Maximise the full model density over all parameters and use the result as a reference">${posteriorDerivation(env(), name) ? 'Fit MAP' : 'Fit mode'}</button>`
          : ''
      }
      ${s && path() && posteriorDerivation(env(), name) ? '<button data-action="change">Test a change</button>' : ''}
      ${actions}<span role="status">${running ? busy : esc(error || s?.reason || (!name ? 'Select a measure or posterior.' : ''))}</span>
    </div>
    ${name ? referenceControls(s) : ''}
    ${s ? parameterControls(s) : ''}
    ${
      s?.x
        ? `<div class="ix-legend"><span class="ix-zero">Δ log density</span>${totals()
            .map(([title, , color]) => `<span style="--ink:var(--cmp-${color})">${title}</span>`)
            .join('')}<span id="ix-highlight"></span></div>
    <div id="ix-chart"></div><div id="ix-readout"></div>
    <div class="ix-controls">
      ${
        s.path.group === 'stdsimplex' || s.path.group === 'zerosum'
          ? choose(
              'adjust',
              'Adjust',
              [...(s.path.group === 'stdsimplex' ? ['Proportionally'] : []), ...s.path.peers],
              s.path.adjust || 'Proportionally'
            )
          : ''
      }
      ${num('lo', generators ? esc(s.vary) + ' min' : 'Min', s.lo)}${num('hi', 'Max', s.hi)}
      ${num('resolution', 'Grid points', s.resolution, 'required min="3" step="1" title="The scan adds the reference if it falls between grid points."')}
      <button data-action="bounds">Apply</button><button data-action="range" title="Restore automatic bounds">Auto</button>
    </div>
    <div class="ix-note">Fixed scan · ${esc(s.vary)}${s.path.group ? ' · ' + esc(s.path.group) : ''} · ${s.adjusted ? 'local transformed density with Jacobian' : 'model density'}
      ${
        s.projected
          ? `<label><input id="ix-transform" type="checkbox" ${s.adjusted ? 'checked' : ''} ${s.discrete ? 'disabled' : ''}> Transform density</label>`
          : generators
            ? ' · mapping is not one-to-one on this grid'
            : ''
      }
      ${s.failures.filter(Boolean).length ? ` · ${s.failures.filter(Boolean).length} invalid points` : ''}</div>
    ${
      free.length
        ? `<div class="ix-controls">
      ${s.prior ? choose('objective', 'Profile', ['total', 'likelihood'], s.profile?.objective ?? 'total', ['Posterior', 'Likelihood']) : 'Profile joint'}
      <button data-action="profile" ${running ? 'disabled' : ''}>Run profile · ${s.x.length} fits</button>
      ${
        s.profile
          ? `<button data-action="unprofile">Clear profile</button>
      <span>${s.profile.method} · ${s.profile.failures.filter(Boolean).length} failed</span>`
          : `<span>Refit ${freeNames} at each grid point</span>`
      }
    </div>`
        : ''
    }
    ${s.profile ? `<div class="ix-note">The profile refits ${freeNames} at each grid point. Gaps mark failed fits. The table shows the fixed scan.</div>` : ''}
    <div class="ix-controls"><strong>Score terms</strong>
    ${choose('view', 'View', ['Terms', 'Observations'], flat ? 'Observations' : 'Terms')}
    ${choose('sort', 'Sort', ['peak', 'name', 'left', 'right'], sort, ['Largest |Δ|', 'Binding', 'Left Δ', 'Right Δ'])}
    ${choose('group', 'Filter', ['', ...Object.keys(labels.groups || {})], group, ['All', ...Object.keys(labels.groups || {})])}
    <span>Δ log density from the reference · groups may overlap</span></div>
    <div id="ix-source"></div><div id="ix-table"></div>`
        : ''
    }
    ${
      name
        ? `<details class="ix-manual"><summary>Point JSON and analysis labels</summary>
      <textarea aria-label="Model point" id="ix-point" rows="3" spellcheck="false">${esc(JSON.stringify(s?.anchor ?? request.point ?? {}))}</textarea>
      <div><button data-action="point">Use point</button>
      <label>Analysis file <input id="ix-labels" type="file" accept=".json"></label> ${esc(labelError)}</div>
      ${s?.reason ? `<p>Terms · ${s.terms.map((t: string[]) => esc(t.join(' · '))).join(', ')}</p>` : ''}
    </details>`
        : ''
    }`;
    if (scrolled) {
      const area = pane.querySelector<HTMLElement>('.ix-values:nth-last-child(2)>div');
      if (area) area.scrollTop = scrolled;
    }
    if (priorJob && el('prior')) el('prior').append(priorControls(priorJob));
    if (running) {
      for (const control of pane.querySelectorAll<HTMLInputElement>('input,select,textarea,button')) {
        if (!control.matches('[data-action=stop],#ix-view,#ix-sort,#ix-group')) control.disabled = true;
      }
    }
    if (s?.x) {
      drawTable();
      draw();
    }
  }

  function drawTable() {
    const s = scan;
    const blocks: Block[] = s.blocks;
    const selected = group ? labels.groups?.[group] : null;
    const aggregate = (values: Float64Array[]) =>
      values.reduce((sum, y) => sum.map((x, j) => x + y[j]), new Float64Array(s.x.length));
    const build = (id: string, name: string, binding: string, y: Float64Array, depth = 0, size = 0): Row => ({
      id,
      name,
      binding,
      y,
      depth,
      size,
      peak: y.reduce((peak, v) => (Number.isFinite(v) ? Math.max(peak, Math.abs(v)) : peak), 0),
    });
    const left = s.x[0] < s.x[s.x.length - 1] ? 0 : s.x.length - 1,
      right = s.x.length - 1 - left;
    const order = (a: Row, b: Row) =>
      sort === 'name'
        ? a.name.localeCompare(b.name, undefined, { numeric: true })
        : sort === 'peak'
          ? b.peak - a.peak
          : b.y[sort === 'left' ? left : right] - a.y[sort === 'left' ? left : right];
    const parts: Row[] = [];
    const nested = new Map<string, Row[]>();
    const observations: Row[] = [];
    for (const [j, block] of blocks.entries()) {
      const { part, binding, values } = block;
      const title = labels.labels?.[binding] || binding;
      const children: Row[] = [];
      for (let i = 0; i < values.length; i++) {
        if (selected && !selected.some((f) => f.binding === binding && (!f.rows || f.rows.includes(i + 1)))) continue;
        const row = build(
          j + '.' + i,
          title + (values.length > 1 ? ' [' + (i + 1) + ']' : ''),
          binding,
          values[i],
          flat ? 0 : 2
        );
        children.push(row);
        if (part === 'likelihood') observations.push(row);
      }
      if (!children.length) continue;
      const item = build(
        String(j),
        title,
        binding,
        aggregate(children.map((c) => c.y)),
        1,
        values.length > 1 ? children.length : 0
      );
      nested.set(item.id, children.sort(order));
      parts.push(item);
    }
    rows = [];
    if (flat) rows = observations.sort(order);
    else
      for (const [key, label] of [
        ['prior', 'Prior'],
        ['likelihood', 'Likelihood'],
        ['joint', 'Joint'],
      ]) {
        const items = parts.filter((b) => blocks[+b.id].part === key).sort(order);
        if (!items.length) continue;
        const ys = selected ? aggregate(items.map((item) => item.y)) : (s[key] ?? s.total);
        rows.push(build(key, label + (selected ? ' · filtered' : ''), '', ys, 0, items.length));
        if (!expanded.has('closed-' + key)) {
          for (const item of items) {
            rows.push(item);
            if (item.size && expanded.has(item.id)) rows.push(...nested.get(item.id)!);
          }
        }
      }
    const show = rows.slice(0, limit);
    el('table').innerHTML =
      `<table><thead><tr><th>Binding / row</th><th>Left Δ</th><th>Right Δ</th><th>Max |Δ|</th><th>At cursor</th><th>Slope</th><th>Curvature</th></tr></thead>
      <tbody>${show
        .map(
          (r) => `<tr data-row="${r.id}" class="ix-depth-${r.depth}" aria-selected="${r.id === pin}">
        <th style="padding-left:${8 + r.depth * 17}px">${
          r.size
            ? `<button data-expand="${r.id}" aria-expanded="${r.depth ? expanded.has(r.id) : !expanded.has('closed-' + r.id)}">${(r.depth ? expanded.has(r.id) : !expanded.has('closed-' + r.id)) ? '▾' : '▸'} ${esc(r.name)} · ${r.size}</button>`
            : `<button data-pin="${r.id}">${esc(r.name)}</button>`
        }</th>
        <td>${fmt(r.y[left])}</td><td>${fmt(r.y[right])}</td><td>${fmt(r.peak)}</td><td></td><td></td><td></td></tr>`
        )
        .join('')}</tbody></table>
        ${!rows.length ? '<p>No exact observation terms for this selection.</p>' : ''}
        ${rows.length > limit ? `<button data-action="more">Show more · ${rows.length - limit} left</button>` : ''}`;
    readout();
    reveal();
  }
  let limit = 100;
  function reveal() {
    const row = rows.find((r) => r.id === pin);
    const b = row && env().currentBindings?.get(row.binding);
    const line = b?.line;
    el('source').innerHTML = row
      ? `<div class="ix-note">${esc(row.name)}
      ${!row.size && row.depth < 2 ? ' · smallest exact term · joint observations stay together' : ''}
      ${path() && posteriorDerivation(env(), name) ? '<button data-action="change">Test a change</button>' : ''}
      ${line != null && !branch ? ` <button data-line="${line}">Go to line ${line + 1}</button>` : ''} <button data-action="clear">Unpin</button>
      ${
        line != null
          ? `<pre>${esc(
              source()!
                .split('\n')
                .slice(line, (b.node?.loc?.end?.line ?? line) + 1)
                .join('\n')
            )}</pre>`
          : ''
      }</div>`
      : '';
  }
  function readout() {
    const s = scan;
    const values = (y: Float64Array) =>
      [y[cursor], ...(s.discrete ? [NaN, NaN] : localChange(s.x, y, cursor))].map(fmt);
    const binding = s.projected ? s.quantity : s.vary;
    el('readout').innerHTML = `<span>At cursor</span><span>${esc(binding)} = ${fmt(s.x[cursor])}</span>
      ${s.generatedValues ? `<span>${esc(s.projected ? s.vary : s.quantity)} = ${fmt(s.projected ? s.u[cursor] : s.generatedValues[cursor])}</span>` : ''}
      ${totals()
        .map(([title, y]) => `<span>${title} ${fmt(y[cursor])}</span>`)
        .join('')}
      ${s.discrete ? '' : `<span>Slope ${values(s.total)[1]}</span><span>Curvature ${values(s.total)[2]}</span>`}
      ${esc(s.failures[cursor] || '')}
      ${s.profile ? esc(s.profile.failures[cursor] || s.profile.iterations[cursor] + ' iterations') : ''}`;
    el('table')
      .querySelectorAll<HTMLTableRowElement>('tr[data-row]')
      .forEach((tr, i) => {
        const r = rows[i];
        values(r.y).forEach((v, j) => (tr.cells[4 + j].textContent = v));
      });
  }
  const pad = 61;
  function draw(hover = '') {
    const s = scan,
      chart = el('chart');
    if (!chart || !s?.x) return;
    const width = Math.max(280, chart.clientWidth - 18),
      span = width - pad - 22,
      h = Math.round(Math.min(224, Math.max(145, pane.clientHeight * 0.27))),
      top = s.samples.length > 1 ? 44 : 10;
    const x0 = Math.min(s.x[0], s.x[s.x.length - 1]),
      x1 = Math.max(s.x[0], s.x[s.x.length - 1]);
    const px = (v: number) => pad + ((v - x0) * span) / (x1 - x0);
    const lines = totals();
    const highlighted = rows.find((r) => r.id === (hover || pin));
    if (highlighted) lines.push([highlighted.name, highlighted.y, 3]);
    el('highlight').textContent = highlighted?.name || '';
    const ys = lines.flatMap(([, a]) => Array.from(a)).filter(Number.isFinite);
    const y0 = ys.reduce((low, y) => Math.min(low, y), 0),
      y1 = ys.reduce((high, y) => Math.max(high, y), 0);
    const py = (v: number) => top + h - (h * (v - y0)) / (y1 - y0 || 1);
    const bins = new Float64Array(Math.max(32, Math.round(span / 4)));
    for (const [i, v] of s.samples.entries())
      if (v >= x0 && v <= x1)
        bins[Math.min(bins.length - 1, Math.floor((bins.length * (v - x0)) / (x1 - x0)))] += s.weights?.[i] ?? 1;
    const peak = Math.max(1e-10, ...bins);
    const ticks = (n: number, make: (t: number) => string) =>
      Array.from({ length: n + 1 }, (_, i) => make(i / n)).join('');
    const height = top + h + 40;
    chart.innerHTML = `<svg role="img" aria-label="Log density change at fixed model inputs" width="100%" viewBox="0 0 ${width} ${height}">
      ${
        s.samples.length > 1
          ? `<text x="4" y="24">${esc(s.drawLabel)}</text>
      ${Array.from(bins, (v, i) => `<rect x="${pad + (span * i) / bins.length}" y="${37 - (31 * v) / peak}" width="${span / bins.length}" height="${(31 * v) / peak}" fill="var(--cmp-0)" opacity=".68"/>`).join('')}`
          : ''
      }
      ${ticks(4, (t) => `<path d="M${pad} ${top + t * h}h${span}" stroke="var(--fp-edge)"/><text x="${pad - 6}" text-anchor="end" y="${top + t * h + 4}">${fmt(y1 - t * (y1 - y0))}</text>`)}
      ${ticks(Math.max(2, Math.floor(span / 95)), (t) => `<text x="${pad + t * span}" text-anchor="${t === 1 ? 'end' : t === 0 ? 'start' : 'middle'}" y="${height - 21}">${fmt(x0 + t * (x1 - x0))}</text>`)}
      <text x="${pad + span / 2}" text-anchor="middle" y="${height - 4}">${esc(s.projected ? s.quantity : s.vary)}</text>
      <path d="M${pad} ${py(0)}h${span}" stroke="currentColor" opacity=".4"/>
      ${s.anchorX >= x0 && s.anchorX <= x1 ? `<path d="M${px(s.anchorX)} 1V${top + h}" stroke="var(--fp-accent)" stroke-dasharray="4 3"/>` : ''}
      ${lines
        .map(([, y, c]) => {
          let next = 'M';
          return (
            `<path d="${Array.from(y, (v, i) => {
              if (!Number.isFinite(v)) {
                next = 'M';
                return '';
              }
              const d = next + px(s.x[i]) + ' ' + py(v);
              next = 'L';
              return d;
            }).join(
              ' '
            )}" fill="none" stroke="var(--cmp-${c})" ${c === 4 ? 'stroke-dasharray="6 3"' : ''} stroke-width="${c === 1 ? 2.45 : 1.75}"/>` +
            (s.discrete
              ? Array.from(y, (v, i) =>
                  Number.isFinite(v) ? `<circle cx="${px(s.x[i])}" cy="${py(v)}" r="3" fill="var(--cmp-${c})"/>` : ''
                ).join('')
              : '')
          );
        })
        .join('')}
      ${s.profile ? s.x.map((x: number, i: number) => (s.profile.failures[i] ? `<path stroke="var(--fp-accent)" d="M${px(x) - 3} ${top + h - 7}l6 6m-6 0l6-6"><title>${esc(s.profile.failures[i])}</title></path>` : '')).join('') : ''}
      <path id="ix-cursor" d="M0 ${top}v${h}" stroke="currentColor" opacity=".6" transform="translate(${px(s.x[cursor])} 0)"/>
      </svg>`;
    chart.onpointermove = (e) => {
      const v = x0 + ((e.clientX - chart.querySelector('svg')!.getBoundingClientRect().left - pad) * (x1 - x0)) / span;
      const i = nearest(s.x, v);
      if (i === cursor) return;
      cursor = i;
      el('cursor').setAttribute('transform', `translate(${px(s.x[cursor])} 0)`);
      readout();
    };
    chart.onclick = (e) => {
      if (s.samples.length < 2 || running) return;
      const rect = chart.querySelector('svg')!.getBoundingClientRect();
      if (e.clientY - rect.top > (rect.height * 40) / height) return;
      const v = x0 + ((e.clientX - rect.left - pad) * (x1 - x0)) / span;
      useDraw(nearest(s.samples, v));
    };
    chart.title =
      (s.samples.length > 1 ? 'Click the top strip to change the reference draw. ' : '') +
      'Move over the scan to see the score at each point.';
  }

  pane.addEventListener('pointerover', (e) => {
    const row = (e.target as HTMLElement).closest<HTMLElement>('[data-row]');
    if (row && !row.contains((e as PointerEvent).relatedTarget as Node)) draw(row.dataset.row);
  });
  pane.addEventListener('pointerout', (e) => {
    const row = (e.target as HTMLElement).closest<HTMLElement>('[data-row]');
    if (row && !row.contains((e as PointerEvent).relatedTarget as Node)) draw();
  });
  function useDraw(index?: number) {
    request = { ...request, index, useDraws: true, point: undefined, pointLabel: undefined, useFit: false };
    void run();
  }
  function nextQuantity(quantity: string, component?: number, vary?: string) {
    const { resolution, point, pointLabel, fixed, useDraws, useFit, index } = request;
    request = { resolution, quantity, component, vary, point, pointLabel, fixed, useDraws, useFit, index };
  }
  function setPoint(point: any, pointLabel: string) {
    request = { ...request, point, pointLabel, fixed: undefined, useDraws: false, useFit: false };
    void run();
  }
  function applyValues() {
    const fixed: Record<string, unknown> = Object.create(null),
      values: number[] = [];
    for (const field of pane.querySelectorAll<HTMLElement>('[data-axis]')) {
      const i = Number(field.dataset.axis),
        key = scan.axes[i];
      const input = field.querySelector('input')!;
      const rule = field.querySelector('select')?.value ?? 'manual';
      if (rule === 'base') continue;
      if (rule === 'manual') {
        if (!input.reportValidity()) return;
        const value = input.dataset.edited ? input.valueAsNumber : (scan.anchorValues?.[i] ?? input.valueAsNumber);
        if (!scan.x) values[i] = value;
        else fixed[key] = value;
      } else if (rule.startsWith('point:')) {
        const pointLabel = rule.slice(6);
        fixed[key] = { pointLabel, point: points.get(pointLabel) };
      } else if (rule === 'mean') fixed[key] = 'mean';
      else {
        const q = field.querySelector<HTMLInputElement>('.ix-q')!;
        if (rule === 'custom' && !q.reportValidity()) return;
        fixed[key] = { q: rule === 'custom' ? q.valueAsNumber : Number(rule) };
      }
    }
    if (!scan.x) request.values = values;
    else request.fixed = fixed;
    void run();
  }
  pane.addEventListener('input', (e) => {
    const input = e.target as HTMLInputElement;
    const field = input.closest('[data-axis]');
    if (!field || input.tagName !== 'INPUT') return;
    if (!input.matches('.ix-q')) {
      const rule = field.querySelector('select');
      if (rule) rule.value = 'manual';
      input.dataset.edited = '1';
      const q = field.querySelector<HTMLInputElement>('.ix-q');
      if (q) q.hidden = true;
    }
    el('apply').hidden = false;
  });
  pane.addEventListener('keydown', (e) => {
    if (e.key !== 'Enter' || running) return;
    const node = e.target as HTMLInputElement;
    if (node.closest('[data-axis]')) applyValues();
    else if (node.matches('#ix-resolution,#ix-lo,#ix-hi'))
      pane.querySelector<HTMLButtonElement>('[data-action=bounds]')?.click();
    else if (node === el('index')) node.blur();
  });
  pane.addEventListener('change', async (e) => {
    const node = e.target as HTMLInputElement;
    if (node === el('target')) {
      name = node.value;
      return reset();
    }
    if (node === el('labels')) {
      if (!node.files?.[0]) return;
      try {
        labels = sidecar(await node.files[0].text());
        labelError = '';
        group = '';
      } catch (e) {
        labelError = (e as Error).message;
      }
      return render();
    }
    if (!scan || running) return;
    const field = node.closest('[data-axis]');
    if (field && node.tagName === 'SELECT') {
      if (node.value.startsWith('fit:')) {
        const key = scan.axes[Number(field.getAttribute('data-axis'))];
        return void run(false, undefined, { fit: node.value.slice(4), fitFor: key });
      }
      const q = field.querySelector<HTMLInputElement>('.ix-q')!;
      q.hidden = node.value !== 'custom';
      if (node.value === 'manual' || node.value === 'custom') {
        const input = node.value === 'manual' ? field.querySelector('input')! : q;
        input.focus();
        input.select();
        el('apply').hidden = false;
        return;
      }
      return applyValues();
    }
    switch (node.id) {
      case 'ix-base':
        if (node.value.startsWith('draw:')) {
          if (node.value === 'draw:' + scan.drawLabel) return useDraw(scan.index);
          stop();
          priorSource = node.value === 'draw:Prior';
          const { quantity, component, vary, resolution } = request;
          request = { quantity, component, vary, resolution, useDraws: true };
          return void run();
        }
        return setPoint(points.get(node.value) ?? request.point, node.value);
      case 'ix-quantity':
        nextQuantity(node.value);
        break;
      case 'ix-component':
        if (!node.reportValidity()) return;
        nextQuantity(scan.quantity, node.valueAsNumber - 1);
        break;
      case 'ix-index':
        if (!node.reportValidity()) return;
        return useDraw(node.valueAsNumber - 1);
      case 'ix-adjust':
        request.adjust = node.value;
        break;
      case 'ix-transform':
        request.transform = node.checked;
        break;
      case 'ix-vary':
        nextQuantity(scan.quantity, scan.component, node.value);
        break;
      case 'ix-view':
        flat = node.value === 'Observations';
        limit = 100;
        drawTable();
        return draw();
      case 'ix-sort':
        sort = node.value;
        return drawTable();
      case 'ix-group':
        group = node.value;
        pin = '';
        drawTable();
        return draw();
      default:
        return;
    }
    void run();
  });
  pane.addEventListener('click', (e) => {
    const node = (e.target as HTMLElement).closest<HTMLElement>('button,tr[data-row]');
    if (!node) return;
    const { action, expand, line } = node.dataset;
    const id = node.dataset.pin ?? node.dataset.row;
    if (action === 'change' && !running && scan) return changeModel();
    if (action === 'current') return open();
    if (action === 'stop') {
      stop();
      if (lastRequest) request = { ...lastRequest };
      if (scan?.drawLabel) priorSource = scan.drawLabel === 'Prior';
      error = 'Stopped.';
      return render();
    }
    if (action === 'retry') return void run();
    if (action === 'dismiss') {
      error = '';
      return render();
    }
    if (action === 'plots') {
      const compared = !!branch;
      close();
      if (compared) document.getElementById('cp-tab')?.click();
      else {
        if (!ctx.plotEnabled) setPlotEnabled(ctx, true);
        if (ctx.currentPlotBindingName !== name) selectDefaultNode(ctx, name);
      }
      return;
    }
    if (action === 'values') return applyValues();
    if (action === 'clear-values') {
      delete request.fixed;
      return void run();
    }
    if (action === 'median') return useDraw(scan.medianIndex);
    if (action === 'save') {
      let i = 1;
      while (points.has('Point ' + i)) i++;
      const key = 'Point ' + i;
      points.set(key, scan.anchor);
      return setPoint(scan.anchor, key);
    }
    if (action === 'map' || action === 'mle') {
      request = { ...request, fixed: undefined, point: undefined, pointLabel: undefined };
      return void run(false, undefined, { fit: action });
    }
    if (action === 'point') {
      try {
        const input = JSON.parse(el('point').value);
        if (input == null) throw Error();
        return setPoint(input, 'Manual');
      } catch {
        error = 'Enter a complete JSON point.';
        return render();
      }
    }
    if (!scan?.x || running) return;
    if (action === 'profile') return void run(false, el('objective')?.value || 'total');
    if (action === 'unprofile') {
      delete scan.profile;
      return render();
    }
    if (action === 'more') {
      limit += 200;
      return drawTable();
    }
    if (action === 'clear') {
      pin = '';
      drawTable();
      return draw();
    }
    if (id) {
      pin = id === pin ? '' : id;
      drawTable();
      return draw();
    }
    if (line) {
      host.enable();
      host.reveal(+line);
      return;
    }
    if (expand) {
      const key = Number.isInteger(+expand) ? expand : 'closed-' + expand;
      if (expanded.has(key)) expanded.delete(key);
      else expanded.add(key);
      return drawTable();
    }
    if (action === 'bounds') {
      if (!el('resolution').reportValidity()) return;
      request.resolution = el('resolution').valueAsNumber;
      if (el('lo').valueAsNumber !== scan.lo) request.lo = el('lo').valueAsNumber;
      if (el('hi').valueAsNumber !== scan.hi) request.hi = el('hi').valueAsNumber;
    } else if (action === 'range') {
      delete request.lo;
      delete request.hi;
    } else return;
    void run();
  });
  tab.onclick = () => (pane.hidden ? open() : close());
  const exit = (e: Event) => {
    const target = (e.target as Element).closest('#graph-toggle,#plot-toggle,#math-toggle,#cp-tab,#cp-jump');
    if (!pane.hidden && target) {
      close();
      if (target.classList.contains('on')) e.stopPropagation();
    }
  };
  document.addEventListener('click', exit, true);
  const resize = new ResizeObserver(() => {
    if (!pane.hidden) draw();
  });
  resize.observe(pane);
  ctx.inspect = {
    open,
    refresh() {
      if (pane.hidden || branch || (version === ctx.bundleVersion && !ctx.pendingSourceUpdate && !!name)) return;
      stop();
      scan = undefined;
      name = '';
      error = 'The source changed.';
      if (!ctx.pendingSourceUpdate) open();
      else render();
    },
  };
  return () => {
    close();
    tab.remove();
    pane.remove();
    resize.disconnect();
    document.removeEventListener('click', exit, true);
  };
}
