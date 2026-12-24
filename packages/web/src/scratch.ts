// One expression on the draws already visible in Plots or Notebook.
import { histograms } from './notebook/histograms.js';
import type { Ctx } from '../../viewer/src/types';
import { mappingScope, mappingSource, prepareDrawSource, sourceOptions, type DrawModel } from '../../viewer/src/comparison-mappings.js';
import { priorBindings, generatedColumns } from '../../viewer/src/generated-quantities.js';
import { listScalarAxes, posteriorDerivation } from '../../viewer/src/util.js';
import { formatDiagnosticMessage } from '../../viewer/src/diagnostics.js';
import { engineBundle } from '../../viewer/src/bundle-context.js';
import { sampleSeries } from '../../viewer/src/comparison-stats.js';
import { plotWeights, axisGroup } from '../../viewer/src/render-overview.js';
import { cancelAllSampling, columnSender } from '../../viewer/src/worker.js';
import { fmt } from '../../viewer/src/distribution-plots.js';

type Editor = { editor: any; setEditMode(on: boolean): void } | { addCell(source: string, line: string): boolean };
const engine = window.FlatPPLEngine;

function indexLabel(dims: number[] | undefined, flat: number) {
  if (!dims?.length) return '';
  const indices = new Array(dims.length);
  for (let i = dims.length - 1; i >= 0; i--) {
    indices[i] = flat % dims[i] + 1;
    flat = Math.floor(flat / dims[i]);
  }
  return '[' + indices.join(', ') + ']';
}

async function calculate(model: DrawModel, expr: string, current: () => boolean) {
  const { env: ctx, measure } = model;
  const { name, inputs, boundary, source } = mappingSource(model, expr);
  const path = ctx.currentPath ?? '';
  const bundle = engineBundle({
    bundleSources: ctx.currentBundleSources, bundleFiles: ctx.currentBundleFiles,
    bundleResolutions: ctx.currentBundleResolutions,
  });
  const opts = sourceOptions({ path, opts: { path, bundle, variant: ctx.currentVariantId } }, source);
  const { env, execution, workerEnvReset } = await prepareDrawSource(ctx, source, opts);
  const binding = env.currentBindings!.get(name);
  const error = binding?.diagnostics?.find((d: any) => d.severity === 'error');
  if (error) throw Error(formatDiagnosticMessage(error.message));
  // The cut binds each input to its own retained row. An unrelated draw,
  // even one in a fitted model, cannot trigger any new sampling here.
  const job: Ctx = {
    ...env, CONFIG: ctx.CONFIG, SAMPLER_WORKER_URL: ctx.SAMPLER_WORKER_URL, currentSource: source,
    currentPath: path, currentExecution: execution, workerEnvReset,
    rootSeed: ctx.rootSeed, samplerReqId: 0, pendingRequests: new Map(), samplingGeneration: 0,
  };
  const projection = { ...env.derivationsState, rootKey: job.rootSeed, sendWorker: columnSender(job, current, 'evaluateN') };
  const evaluate = engine.generatedQuantities.posteriorVectors(
    projection, { ...inputs, logWeights: measure.logWeights }, boundary, [name], true, { includeBoolean: true }
  ).get(name);
  if (!evaluate) throw Error('Use a number or comparison that depends only on these draws and fixed values.');
  try {
    const values = await evaluate();
    const type = binding.inferredType;
    const prim = (type.elem ?? type).prim;
    const weights = plotWeights(measure.logWeights);
    const axes = listScalarAxes(values);
    const stats = axes.map(({ samples }, i) => {
      const label = indexLabel(values.dims, i);
      const s = sampleSeries(samples, weights, '@scratch', prim === 'real' ? 'linear' : 'discrete');
      return { label, group: axisGroup(axes[i]), title: expr + label, series: s, discrete: prim === 'integer', histogram: '' };
    });
    if (!stats.length) throw Error('The expression produced no values.');
    const predicate = prim === 'boolean';
    if (!predicate) histograms(stats);
    const headings = predicate ? ['Probability'] : ['Distribution', 'Mean', 'SD', '5%', 'Median', '95%'];
    const rows = stats.map(({ label, series: s, histogram }) => ({
      label, histogram, cells: predicate ? [fmt(100 * s.mean) + '%'] : [s.mean, s.sd, s.q(.05), s.q(.5), s.q(.95)].map(fmt),
    }));
    // Names supplied only for anonymous draws do not exist in the source.
    const portable = binding.deps.every((key: string) => ctx.currentBindings!.has(key));
    return { rows, headings, portable };
  } finally {
    cancelAllSampling(job);
  }
}

interface Scratch {
  source: string;
  name: string;
  open: boolean;
  text: string;
  result?: Awaited<ReturnType<typeof calculate>>;
}

// Rebuilding the table or switching plot modes keeps the work. A new
// measure always starts without results, even for an identical source.
const retained = new WeakMap<object, Scratch>();
// Offer the last expression for the same binding across panes or after a rerun.
// Each pane must explicitly evaluate it on its own draws.
let last: { path: Ctx['currentPath']; source: string; name: string; text: string } | undefined;

export function mountScratch(ctx: Ctx, measure: any, controls: HTMLElement, header: HTMLElement, host?: Editor) {
  const name = ctx.currentPlotBindingName, source = ctx.currentSource;
  const binding = name && ctx.currentBindings?.get(name);
  if (!name || !source || !binding || !ctx.derivationsState || (ctx.analyzedSource && source !== ctx.analyzedSource)) return;
  if (measure.shape === 'ragged') return;
  // Use x itself for lawof(x) and kernelof(x, ...). Following the
  // derivation further would lose x when its distribution is anonymous.
  const kernel = binding.inferredType?.kind === 'kernel';
  const ir = ctx.derivationsState.bindings.get(name)?.ir;
  const law = kernel ? ir?.body : ir;
  const arg = law?.op === 'lawof' && law.args[0];
  const ref = arg?.kind === 'ref' && arg.ns === 'self' && arg.name;
  const named = ref && ctx.currentBindings?.has(ref) && engine.isValidBindingName(ref);
  if (kernel && !named) return;
  const target = named ? ref : name;
  let state = retained.get(measure);
  if (!state || state.name !== name || state.source !== source) {
    state = { name, source, open: false, text: '' };
    retained.set(measure, state);
  }
  const scratch = state;
  const toggle = document.createElement('button');
  toggle.type = 'button';
  toggle.className = 'fp-scratch-toggle nb-ui';
  toggle.textContent = 'Scratch';
  toggle.title = 'Evaluate a FlatPPL expression on these draws';
  toggle.setAttribute('aria-expanded', String(scratch.open));
  controls.append(toggle);
  const panel = document.createElement('div');
  panel.className = 'fp-scratch nb-ui';
  header.after(panel);
  panel.hidden = !scratch.open;
  toggle.onclick = () => {
    panel.hidden = scratch.open;
    scratch.open = !panel.hidden;
    toggle.setAttribute('aria-expanded', String(scratch.open));
    if (scratch.open) open().focus();
  };
  if (scratch.open) open();

  function open() {
    const previous = panel.querySelector('input');
    if (previous) return previous;
    const posterior = posteriorDerivation(ctx, scratch.name) ??
      (measure.fields ? priorBindings(ctx, scratch.name, measure).boundary : null);
    const model = { name: target, env: ctx, source: scratch.source, measure, posterior, atomName: 'draw_value' };
    const { parameter, inputs, boundary } = mappingScope(model);
    const names = measure.fields ? Object.keys(measure.fields).map(parameter) : [parameter('')];
    const derived = generatedColumns(ctx, inputs, boundary, () => false);
    panel.innerHTML =
      '<form><input aria-label="Scratch expression" spellcheck="false" autocomplete="off" required>' +
      '<select aria-label="Insert a name"><option value="">Insert…</option></select>' +
      '<button type="submit">Evaluate</button></form>' +
      '<div class="fp-scratch-answer" role="status"></div>' +
      '<details hidden><summary>Add to ' + (host && 'addCell' in host ? 'notebook' : 'model') + '…</summary><form>' +
      '<input aria-label="New binding name" placeholder="Binding name" autocomplete="off" spellcheck="false" required>' +
      '<button type="submit">Add binding</button></form><div role="alert"></div></details>';
    const [form, save] = panel.querySelectorAll('form');
    const input = form.querySelector('input')!;
    const select = form.querySelector('select')!;
    const answer = panel.querySelector<HTMLElement>('[role=status]')!;
    const add = panel.querySelector('details')!;
    if (!scratch.text && last && last.path === ctx.currentPath && last.source === model.source && last.name === scratch.name)
      scratch.text = last.text;
    input.placeholder = 'e.g. ' + names[0] + ' > 0';
    input.value = scratch.text;
    for (const key of new Set([...names, ...derived.keys()])) select.add(new Option(key, key));
    select.onchange = () => {
      if (!select.value) return;
      input.setRangeText(select.value, input.selectionStart!, input.selectionEnd!, 'end');
      select.selectedIndex = 0;
      input.dispatchEvent(new Event('input'));
      input.focus();
    };
    function render() {
      const result = scratch.result;
      add.hidden = !host || !result?.portable;
      answer.replaceChildren();
      if (!result) return;
      if (!result.rows[0].label && !result.rows[0].histogram) {
        answer.append('Probability ');
        answer.appendChild(document.createElement('strong')).textContent = result.rows[0].cells[0];
        return;
      }
      const table = document.createElement('table');
      const heading = table.createTHead().insertRow();
      const indexed = !!result.rows[0].label;
      if (!indexed) {
        answer.insertAdjacentHTML('beforeend', result.rows[0].histogram);
      }
      for (const text of indexed ? ['Index', ...result.headings] : result.headings.slice(1)) {
        heading.appendChild(document.createElement('th')).textContent = text;
      }
      const body = table.createTBody();
      for (const { label, histogram, cells } of result.rows) {
        const row = body.insertRow();
        if (indexed) row.insertCell().textContent = label;
        if (indexed && histogram) row.insertCell().innerHTML = histogram;
        for (const text of cells) row.insertCell().textContent = text;
      }
      answer.append(table);
    }
    render();
    let revision = 0;
    const run = form.querySelector('button')!;
    input.oninput = () => {
      revision++;
      run.disabled = false;
      scratch.text = input.value;
      scratch.result = undefined;
      render();
    };
    // These controls own Enter and Escape, including inside a notebook cell.
    panel.onkeydown = e => {
      e.stopPropagation();
      if (e.key === 'Escape') {
        e.preventDefault();
        toggle.click();
        toggle.focus();
      }
    };
    panel.onchange = e => e.stopPropagation();
    panel.oninput = e => e.stopPropagation();
    form.onsubmit = async e => {
      e.preventDefault();
      const ticket = ++revision;
      const current = () => ticket === revision && panel.isConnected && ctx.currentSource === model.source;
      run.disabled = true;
      answer.textContent = 'Evaluating…';
      add.hidden = true;
      try {
        const result = await calculate(model, input.value.trim(), current);
        if (!current()) return;
        last = { path: ctx.currentPath, source: model.source, name: scratch.name, text: scratch.text };
        scratch.result = result;
        render();
      } catch (err: any) {
        if (current()) answer.textContent = err.message;
      } finally {
        if (ticket === revision) run.disabled = false;
      }
    };
    save.onsubmit = e => {
      e.preventDefault();
      if (!host || !scratch.result?.portable) return;
      const key = save.querySelector('input')!.value.trim();
      const problem = add.querySelector<HTMLElement>('[role=alert]')!;
      const line = key + ' = ' + scratch.text.trim();
      if (!engine.isValidBindingName(key)) problem.textContent = 'Enter a valid FlatPPL name.';
      else if (ctx.currentBindings!.has(key)) problem.textContent = key + ' already exists.';
      else if ('addCell' in host) {
        if (!host.addCell(model.source, line)) problem.textContent = 'The source has changed.';
      } else if (host.editor.getSource() !== model.source) problem.textContent = 'The source has changed.';
      else {
        const end = model.source.length;
        host.setEditMode(true);
        host.editor.replaceRange(end, end, (model.source.endsWith('\n') ? '' : '\n') + line + '\n');
        add.hidden = true;
      }
    };
    return input;
  }
}
