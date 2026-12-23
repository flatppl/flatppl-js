// A posterior mean and standard deviation beside a named quantity in a Markdown
// table. Model headers use such tables for published results. The published
// text stays as the author wrote it: this module neither reads nor judges it.
import type { Ctx } from '../../../viewer/src/types.js';
import type { Cell, NotebookModel } from './notation.js';

export interface Quantity {
  name: string;
  /** One-based, as in FlatPPL source. */
  index?: number;
}

export function quantity(code: string): Quantity | null {
  const m = /^\s*([\p{L}_][\p{L}\p{N}_]*)\s*(?:\[\s*([1-9]\d*)\s*\])?\s*$/u.exec(code);
  return m && { name: m[1], ...(m[2] && { index: Number(m[2]) }) };
}

const label = (q: Quantity) => q.name + (q.index ? '[' + q.index + ']' : '');

/** The one quantity that a row names. Two of them leave the row ambiguous. */
export function rowQuantity(codes: string[], known: (q: Quantity) => boolean): Quantity | null {
  const found = new Map<string, Quantity>();
  for (const code of codes) {
    const q = quantity(code);
    if (q && known(q)) found.set(label(q), q);
  }
  return found.size === 1 ? [...found.values()][0] : null;
}

/** The draws of a scalar, or of one element of a vector. A matrix has no
 *  single-index element, so it gives null. */
export function column(measure: any, index?: number): Float64Array | null {
  const { samples, dims } = measure ?? {};
  if (!(samples instanceof Float64Array) || measure.im || measure.value?.im) return null;
  if (measure.shape !== 'array') return index || measure.fields ? null : samples;
  if (!index || dims?.length !== 1 || index > dims[0]) return null;
  return Float64Array.from({ length: samples.length / dims[0] }, (_, i) => samples[i * dims[0] + index - 1]);
}

/** Map each fitted binding to its draws. A record field can carry another name
 *  than the binding, as in `record(a = mu)`. The table names the binding. */
export function fittedBindings(measure: any, derivation: any, bindings: Map<string, any>): Map<string, any> {
  const fitted = new Map<string, any>(Object.entries(measure.fields ?? {}));
  const sources = new Map<string, any>();
  for (const term of derivation?.subs ?? [derivation ?? {}]) {
    const keys: string[] = term.paramKwargs ?? term.params ?? [];
    for (const [i, key] of keys.entries()) {
      const source = term.params?.[i] ?? key;
      const draws = measure.fields ? measure.fields[key] : keys.length === 1 ? measure : null;
      if (!draws || !bindings.has(source)) continue;
      sources.set(source, draws);
      if (source !== key && bindings.has(key)) fitted.delete(key);
    }
  }
  return new Map([...fitted, ...sources]);
}

/** Give the mean the decimals that two digits of the deviation support. */
export function meanSd(mean: number, sd: number): string {
  if (!Number.isFinite(mean) || !Number.isFinite(sd)) return '—';
  const size = Math.floor(Math.log10(Math.max(Math.abs(mean), sd) || 1));
  const power = size >= 6 || size < -4 ? size : 0;
  const [m, s] = [mean / 10 ** power, sd / 10 ** power];
  const digits = s > 0 ? Math.max(0, Math.min(8, 1 - Math.floor(Math.log10(s)))) : 4;
  const show = (x: number) => (s > 0 ? x.toFixed(digits) : String(+x.toPrecision(5))).replace(/^-/, '−');
  const text = show(m) + ' ± ' + show(s);
  return power ? '(' + text + ') × 10^' + String(power).replace('-', '−') : text;
}

export interface Run {
  cell: Cell;
  entry: any;
  stale: boolean;
}
interface Tools {
  esc(s: any): string;
  runs(model: NotebookModel): Run[];
  summary(samples: Float64Array, measure: any, name: string): { mean: number; sd: number };
  derivation(model: NotebookModel, id: string): any;
  /** Derived bindings of a run, each with a function that computes its draws. */
  derived(model: NotebookModel, id: string, measure: any, current: () => boolean): {
    columns: Map<string, () => Promise<any>>;
    ctx: Ctx;
  };
  cancel(ctx: Ctx): void;
  refresh(): void;
}

type Value = { mean: number; sd: number } | 'failed';
type State = {
  base: any;
  fitted: Map<string, any>;
  /** Draws of derived bindings, with the definition that produced them. */
  draws: Map<string, { stamp: string; measure: any }>;
  values: Map<string, Value>;
  job: { ctx: Ctx; model: NotebookModel } | null;
};

export function published(article: HTMLElement, tools: Tools) {
  const { esc } = tools;
  const states = new Map<any, State>();

  function stateOf({ cell, entry }: Run, model: NotebookModel): State {
    const base = entry.generated?.base ?? entry.sample;
    let state = states.get(entry);
    if (state?.base !== base) {
      if (state?.job) tools.cancel(state.job.ctx);
      const fitted = fittedBindings(base.measure, tools.derivation(model, cell.id), model.values.bindings);
      state = { base, fitted, draws: new Map(), values: new Map(), job: null };
      states.set(entry, state);
    }
    return state!;
  }
  /** Is the quantity a scalar, or an element of a vector, in this run? */
  function known(q: Quantity, run: Run, state: State, model: NotebookModel) {
    if (state.fitted.has(q.name)) return !!column(state.fitted.get(q.name), q.index);
    const kept = state.draws.get(q.name);
    if (run.stale) return !!column(kept?.measure, q.index);
    if (!run.entry.generated?.columns.has(q.name)) return false;
    const type = model.values.bindings.get(q.name)?.inferredType;
    if (!q.index) return type?.kind === 'scalar';
    return type?.kind === 'array' && type.shape?.length === 1 && !(q.index > type.shape[0]);
  }
  function valueOf(q: Quantity, state: State): Value | null {
    const source = state.fitted.get(q.name) ?? state.draws.get(q.name)?.measure;
    if (source === undefined) return null;
    const key = label(q);
    if (!state.values.has(key)) {
      const samples = column(source, q.index);
      let value: Value = 'failed';
      try {
        if (samples) value = tools.summary(samples, state.base.measure, key);
      } catch {
        // A derived quantity can be undefined for some draws.
      }
      state.values.set(key, value);
    }
    return state.values.get(key)!;
  }
  /** Compute the missing derived quantities of a run, one at a time. */
  async function fill(run: Run, state: State, names: string[], model: NotebookModel) {
    const { entry, cell } = run;
    const current = () => states.get(entry) === state && state.job === job && !entry.invalid;
    const { columns, ctx } = tools.derived(model, cell.id, state.base.measure, () => current());
    const job = (state.job = { ctx, model });
    try {
      for (const name of names) {
        let measure = null;
        try {
          measure = await columns.get(name)?.();
        } catch {
          // Report a failure in the cell. A change to the model starts again.
        }
        if (!current()) return;
        state.draws.set(name, { stamp: model.stamp(cell.id, name), measure });
        for (const key of state.values.keys()) if (quantity(key)!.name === name) state.values.delete(key);
      }
    } finally {
      tools.cancel(ctx);
      if (state.job === job) {
        state.job = null;
        if (states.get(entry) === state) tools.refresh();
      }
    }
  }

  function render(model: NotebookModel) {
    article.querySelectorAll('.nb-doc .nb-sampled').forEach((n) => n.remove());
    const tables = [...article.querySelectorAll<HTMLTableElement>('.nb-doc .nb-prose table')]
      .map((table) => ({
        table,
        rows: Array.from(table.tBodies[0]?.rows ?? [], (row) => ({
          row,
          codes: Array.from(row.querySelectorAll('code'), (c) => c.textContent || ''),
        })),
      }))
      .filter(({ rows }) => rows.some(({ codes }) => codes.length));
    const runs = tables.length ? tools.runs(model) : [];
    const live = new Set(runs.map((r) => r.entry));
    for (const [entry, state] of states) {
      if (live.has(entry)) continue;
      if (state.job) tools.cancel(state.job.ctx);
      states.delete(entry);
    }
    for (const run of runs) {
      const { cell, entry, stale } = run,
        state = stateOf(run, model),
        missing = new Set<string>();
      if (state.job && (stale || state.job.model !== model)) {
        const { ctx } = state.job;
        state.job = null;
        tools.cancel(ctx);
      }
      for (const { table, rows } of tables) {
        const found = rows.map(({ row, codes }) => ({ row, q: rowQuantity(codes, (q) => known(q, run, state, model)) }));
        if (!found.some(({ q }) => q)) continue;
        table.classList.add('nb-compared');
        const add = (row: HTMLTableRowElement, tag: string, html: string) => {
          const el = document.createElement(tag);
          el.className = 'nb-ui nb-sampled' + (stale ? ' is-stale' : '');
          el.innerHTML = html;
          // After the first column, so that a narrow pane shows it unscrolled.
          ([...row.querySelectorAll('.nb-sampled')].pop() ?? row.firstElementChild)?.after(el);
          return el;
        };
        for (const { row, q } of found) {
          if (!q) {
            add(row, 'td', '');
            continue;
          }
          const fresh = state.fitted.has(q.name) || state.draws.get(q.name)?.stamp === model.stamp(cell.id, q.name);
          if (!fresh && !stale) {
            missing.add(q.name);
            add(row, 'td', '…').title = 'Computing from the draws of ' + cell.id;
            continue;
          }
          const value = valueOf(q, state);
          const finite = value && value !== 'failed';
          add(row, 'td', finite ? esc(meanSd(value.mean, value.sd)).replace(/\^(−?\d+)/, '<sup>$1</sup>') : '—').title = finite
            ? label(q) + ' in ' + cell.id + ': posterior mean ± standard deviation'
            : label(q) + ' has no finite mean over these draws.';
        }
        const { method, count, weighted } = state.base;
        const head = table.tHead?.rows[0];
        if (head)
          add(
            head,
            'th',
            '<code>' + esc(cell.id) + '</code><small>mean ± std. dev.</small><small>' +
              esc(method + ' · ' + count.toLocaleString('en-US') + (weighted ? ' weighted draws' : ' draws')) +
              '</small>' + (stale ? '<span class="nb-stale">Stale</span>' : '')
          ).setAttribute('scope', 'col');
      }
      if (missing.size && !state.job && !entry.job && !entry.generated?.busy) void fill(run, state, [...missing], model);
    }
    for (const { table } of tables)
      if (!table.querySelector('.nb-sampled')) table.classList.remove('nb-compared');
  }
  function reset() {
    for (const { job } of states.values()) if (job) tools.cancel(job.ctx);
    states.clear();
  }
  return { render, reset };
}
