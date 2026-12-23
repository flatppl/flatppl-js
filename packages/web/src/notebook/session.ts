import { compose, createNotebook, runName, type Recipe } from '@flatppl/notebook';
import { arrangement, type Layout } from './arrange.js';
import type { OpenNotebook, SavedResult } from './files.js';
import type { NotebookModel } from './notation.js';
import { captureRuns, changedColumns, isStale, restoreRun, stop, visible } from './results.js';

// Each variant owns its own run controls. Only the active variant mounts them.
// A named run may feed any number of views, including views in another variant.
export class Session {
  doc = createNotebook();
  arranged = false;
  inputs: Record<string, unknown> = {};

  get defaults() {
    return this.doc.inputPreset ? this.doc.inputPresets?.[this.doc.inputPreset] ?? {} : {};
  }

  applyInputs(next: Record<string, unknown>, save: boolean) {
    this.inputs = next;
    if (!save) return;
    const name = this.doc.inputPreset ?? 'default';
    this.doc.inputPresets = { ...this.doc.inputPresets, [name]: next };
    this.doc.inputPreset = name;
  }
  owners = new Map<number, string>();
  issues = new Map<string, string>();
  private parked = new Map<string, Map<string, any>>();
  private imported = new Map<string, SavedResult>();
  private names = new Map<string, string>();
  private pending = new Set<string>();

  get variant() {
    return this.doc.activeVariant ?? 'baseline';
  }
  get order() {
    return this.arranged ? this.doc : undefined;
  }

  open(book: OpenNotebook) {
    this.doc = book.doc;
    this.inputs = this.defaults;
    this.arranged = true;
    for (const [id, cell] of Object.entries(this.doc.cells))
      if (cell.kind === 'code' && cell.base) delete this.doc.cells[id];
    this.imported = book.results;
    for (const [name, run] of Object.entries(this.doc.runs)) {
      this.names.set(runName(run.target, run.variant ?? 'baseline'), name);
      this.pending.add(name);
    }
  }

  source(base: string, variant = this.variant) {
    return compose(this.doc, base, variant, window.FlatPPLEngine);
  }

  main(model: NotebookModel) {
    return model.cells.filter((c) => !this.owners.has(c.first));
  }

  layout(model: NotebookModel) {
    const { cells, layout } = arrangement(this.main(model), this.order);
    return { cells, layout };
  }

  setLayout(next: Layout) {
    this.doc.cells = next.cells;
    this.doc.layout = next.layout;
    this.arranged = true;
  }

  switchTo(name: string) {
    if (name === this.variant) return;
    for (const entry of visible.values())
      if (entry.job || entry.generated?.busy)
        throw Error('Wait for sampling to finish or stop it before switching variants.');
    this.parked.set(this.variant, new Map(visible));
    visible.clear();
    for (const [target, entry] of this.parked.get(name) ?? []) visible.set(target, entry);
    this.parked.delete(name);
    this.doc.activeVariant = name;
  }

  close() {
    for (const entries of [visible, ...this.parked.values()]) for (const entry of entries.values()) stop(entry);
    visible.clear();
  }

  restore(modelFor: (variant: string) => NotebookModel, refresh: () => void) {
    for (const id of this.pending) {
      const recipe = this.doc.runs[id];
      const variant = recipe.variant ?? 'baseline';
      const result = this.imported.get(id);
      // Restore saved results against the source we opened, before edits.
      // Empty controls for other variants can wait until the first switch.
      if (variant !== this.variant && !result) continue;
      if (variant !== this.variant && !this.parked.has(variant)) this.parked.set(variant, new Map());
      const entries = variant === this.variant ? visible : this.parked.get(variant)!;
      restoreRun(modelFor(variant), recipe, result, refresh, entries);
      this.pending.delete(id);
      this.imported.delete(id);
    }
  }

  runId(target: string, variant = this.variant) {
    const key = runName(target, variant);
    return this.names.get(key) ?? key;
  }

  ids() {
    const out = new Set(this.pending);
    for (const [variant, entries] of [...this.parked, [this.variant, visible] as const]) {
      for (const [target, entry] of entries)
        if (entry.spec.kind === 'posterior' || entry.sample) out.add(this.runId(target, variant));
    }
    return [...out];
  }

  lookup(id: string, resolveModel: (variant: string) => NotebookModel) {
    for (const [variant, entries] of [[this.variant, visible] as const, ...this.parked]) {
      for (const [target, entry] of entries) {
        if (this.runId(target, variant) !== id || !entry.sample) continue;
        const model = resolveModel(variant);
        const cell = model.byName.get(target);
        return {
          sample: entry.sample,
          stale: !cell || isStale(entry, cell, model) || changedColumns(entry, model),
        };
      }
    }
  }

  snapshot(resolveModel: (variant: string) => NotebookModel, bundle: boolean) {
    const runs: Record<string, Recipe> = Object.create(null);
    const results = new Map<string, SavedResult>();
    for (const id of this.pending) {
      runs[id] = this.doc.runs[id];
      if (bundle && this.imported.has(id)) throw Error('Cannot save an unresolved run ' + id + '.');
    }
    for (const [variant, entries] of [[this.variant, visible] as const, ...this.parked]) {
      const state = captureRuns(resolveModel(variant), bundle, entries);
      for (const [target, recipe] of Object.entries(state.runs)) {
        const id = this.runId(target, variant);
        if (Object.hasOwn(runs, id)) throw Error('Duplicate notebook run ' + id + '.');
        runs[id] = variant === 'baseline' ? recipe : { ...recipe, variant };
        if (state.results.has(target)) results.set(id, state.results.get(target)!);
      }
    }
    return { runs, results };
  }
}
