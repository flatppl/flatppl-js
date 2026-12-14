// A trial edit owns only its changed text. Unchanged imports and binary
// data keep the same identity as the inspected model.
import type { Ctx } from './types';
import type { Model } from './comparison';
import { escAttr as esc } from './util.js';

type Revision = Pick<Model, 'source' | 'opts'>;
type Trial = {
  ctx: Ctx;
  original: Revision;
  branch?: Model;
  name: string;
  focus?: number;
  series: string;
  count: number;
  estimate: (change: Revision) => Promise<any>;
  cancel: () => void;
  exit: (opened: boolean) => void;
};

const fmt = (x: number) => String(+x.toPrecision(5));

function difference(path: string, before: string, after: string) {
  const a = before.split('\n'),
    b = after.split('\n');
  let first = 0,
    tail = 0;
  while (first < a.length && a[first] === b[first]) first++;
  while (tail < Math.min(a.length, b.length) - first && a[a.length - tail - 1] === b[b.length - tail - 1]) tail++;
  function lines(rows: string[], sign: string) {
    const n = rows.length - tail - first;
    const shown = rows
      .slice(first, first + Math.min(n, 30))
      .map(
        (s, i) =>
          `<div><span>${first + i + 1} ${sign}</span><code>${esc(s.slice(0, 500))}${s.length > 500 ? '…' : ''}</code></div>`
      );
    if (n > 30) shown.push(`<div>… ${n - 30} more lines</div>`);
    return shown.join('');
  }
  return `<section><strong>${esc(path)}</strong>${lines(a, '−')}${lines(b, '+')}</section>`;
}

function report(r: any, series: string) {
  const row = (name: string, values: number[]) =>
    `<tr><th>${name}</th>${values.map((v) => `<td>${fmt(v)}</td>`).join('')}</tr>`;
  return `<strong>Importance estimate · ${esc(series)}</strong>
  <table><thead><tr><th></th><th>Mean</th>${r.levels.map((p: number) => `<th>Q${p}</th>`).join('')}</tr></thead>
  <tbody>${row('Original', r.original)}${row('Reweighted', r.estimate)}</tbody></table>
  <div>Weight ESS ${fmt(r.before)} → ${fmt(r.ess)} · largest weight ${fmt(100 * r.largest)}% · empirical overlap ${fmt(100 * r.overlap)}%</div>
  ${r.weak ? '<strong>Concentrated weights or low overlap. Prefer a fresh fit.</strong>' : ''}
  <div>Weight ESS ignores chain correlation. These checks can miss new modes and uncovered regions.</div>`;
}

export function editChange(root: HTMLElement, trial: Trial) {
  const { ctx, original, branch, name, focus, count } = trial;
  const { opts, source } = original;
  const path = opts.path;
  const files = new Map<string, string>([[path, source]]);
  for (const [id, text] of Object.entries(opts.bundle?.sources ?? {})) if (id !== path) files.set(id, text);
  const decoder = new TextDecoder('utf-8', { fatal: true });
  for (const [id, bytes] of Object.entries(opts.bundle?.files ?? {})) {
    if (files.has(id) || bytes.includes(0)) continue;
    try {
      files.set(id, decoder.decode(bytes));
    } catch {
      /* Keep the original binary input. */
    }
  }
  const edits = new Map<string, string>();
  function revision(): Revision {
    const bundle = opts.bundle;
    const text = edits.get(path) ?? source;
    if (!bundle) return { source: text, opts };
    const sources = { ...bundle.sources },
      data = { ...bundle.files };
    for (const [id, v] of edits) {
      if (Object.prototype.hasOwnProperty.call(sources, id)) sources[id] = v;
      else if (Object.prototype.hasOwnProperty.call(data, id)) data[id] = new TextEncoder().encode(v);
    }
    return { source: text, opts: { ...opts, bundle: { ...bundle, sources, files: data } } };
  }
  let file = path,
    editor: any,
    version = 0,
    active = true,
    busy = false;
  root.innerHTML = `<div class="ix-controls"><strong>Test a change · ${esc(name)}</strong>
    <button id="ix-return">Back to scan</button></div>
    <div class="ix-note">Edit a copy. Compare keeps the original and opens an unsampled branch. Choose its sampler there.</div>
    <div class="ix-controls"><label>File <select id="ix-file">${[...files.keys()].map((id) => `<option value="${esc(id)}">${esc(id)}</option>`).join('')}</select></label>
    <button id="ix-propose" hidden>Double Normal scale</button><button id="ix-undo">Restore file</button></div>
    <div class="cp-source" id="ix-editor"></div>
    <div id="ix-diff"></div>
    <div class="ix-controls"><button id="ix-refit">Refit in Compare</button>
    ${count ? `<button id="ix-estimate">Estimate · ${count.toLocaleString('en-US')} draws</button>` : '<span>Fit the original to enable an importance estimate.</span>'}
    <button id="ix-cancel" hidden>Stop</button></div>
    <div class="ix-note" role="status" id="ix-result"></div>`;
  const el = (id: string) => root.querySelector<HTMLButtonElement>('#ix-' + id)!;
  const result = el('result');
  const current = () => edits.get(file) ?? files.get(file)!;
  const suggestion = () => {
    if (file !== path || focus == null || edits.has(file)) return;
    const lines = source.split('\n'),
      line = lines[focus];
    // Only the second positional argument of a direct Normal draw.
    const m =
      /^(\s*[\w]+\s*~\s*Normal\(\s*[^,()]+,\s*(?:\w+\s*\*\s*)?)(\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)(\s*\)\s*(?:[%#].*)?)$/.exec(
        line
      );
    if (!m || !(+m[2] > 0) || !Number.isFinite(2 * +m[2])) return;
    lines[focus] = m[1] + 2 * +m[2] + m[3];
    return lines.join('\n');
  };
  function buttons() {
    el('return').textContent = edits.size ? 'Discard and return' : 'Back to scan';
    el('refit').disabled = busy || !edits.size;
    if (count) el('estimate').disabled = busy || !edits.size;
    el('cancel').hidden = !busy;
    el('undo').disabled = !edits.has(file) || busy;
    el('propose').hidden = !suggestion();
    el('propose').disabled = busy;
  }
  function stop() {
    ++version;
    if (busy) trial.cancel();
    busy = false;
    buttons();
  }
  function change(text: string) {
    if (text === files.get(file)) edits.delete(file);
    else edits.set(file, text);
    stop();
    result.textContent = '';
    el('diff').innerHTML = [...edits].map(([id, v]) => difference(id, files.get(id)!, v)).join('') || 'No changes';
  }
  function mount() {
    editor?.destroy();
    const data = file !== path && !Object.prototype.hasOwnProperty.call(opts.bundle?.sources ?? {}, file);
    editor = ctx.host.comparison.mountEditor(el('editor'), {
      initialSource: current(),
      initialReadOnly: false,
      fileType: data ? (/\.json$/i.test(file) ? 'json' : 'plaintext') : 'flatppl',
      lintBundle: () => opts.bundle && { ...revision().opts.bundle, primaryPath: file },
      onChange: change,
    });
    if (file === path && focus != null) editor.revealLine(focus, { silent: true });
    buttons();
  }
  async function apply(estimate: boolean) {
    if (busy || !edits.size) return;
    const change = revision(),
      id = ++version;
    const valid = () => active && version === id;
    busy = true;
    buttons();
    result.textContent = estimate ? 'Scoring retained draws…' : 'Checking the edited model…';
    try {
      if (estimate) {
        const outcome = await trial.estimate(change);
        if (valid()) result.innerHTML = report(outcome, trial.series);
      } else {
        await ctx.comparison.refit(branch, name, change, valid, trial.series.split('[')[0]);
        if (valid()) {
          busy = false;
          trial.exit(true);
        }
      }
    } catch (error) {
      if (valid()) result.textContent = (error as Error).message;
    } finally {
      if (valid()) {
        busy = false;
        buttons();
      }
    }
  }
  el('return').onclick = () => trial.exit(false);
  el('file').onchange = () => {
    file = el('file').value;
    mount();
  };
  el('propose').onclick = () => {
    const text = suggestion();
    if (text) {
      change(text);
      mount();
    }
  };
  el('undo').onclick = () => {
    change(files.get(file)!);
    mount();
  };
  el('refit').onclick = () => void apply(false);
  if (count) el('estimate').onclick = () => void apply(true);
  el('cancel').onclick = () => {
    stop();
    result.textContent = 'Stopped.';
  };
  change(source);
  mount();
  return () => {
    active = false;
    stop();
    editor?.destroy();
    root.replaceChildren();
  };
}
