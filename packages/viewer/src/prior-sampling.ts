import type { EmpiricalMeasure } from '../../engine/engine-types';
import type { Ctx } from './types';
import { isolatedMeasure } from './engine-facade.js';
import { drawBatches } from './worker.js';

type Settings = { count: number; seed: number; fresh: boolean };
export type PriorSettings = { draft: Settings; applied: Settings; expanded: boolean; pending?: boolean; batches?: number[] };
type Run = Settings & { total: number; appendable: boolean; batches?: number[] };

export function priorResult(ctx: Ctx, name = ctx.currentPlotBindingName) {
  return ctx.measureCache.get(name + '|prior') as (EmpiricalMeasure & { priorRun: Run }) | undefined;
}

export function priorSettings(ctx: Ctx, name = ctx.currentPlotBindingName): PriorSettings {
  const key = JSON.stringify([ctx.currentPath, name]);
  const settings = ctx.priorSettings ??= new Map<string, PriorSettings>();
  let entry = settings.get(key);
  if (!entry) {
    const run: Run | undefined = priorResult(ctx, name)?.priorRun;
    const applied = run ? { count: run.count, seed: run.seed ?? ctx.rootSeed, fresh: run.fresh }
      : { count: ctx.priorDefaultCount ?? 1000, seed: ctx.rootSeed, fresh: false };
    entry = { draft: { ...applied }, applied, expanded: false };
    settings.set(key, entry);
  }
  return entry;
}

// Imported setups wait for Sample. Keep the stream boundaries used by + Add.
export function restorePriorSetup(ctx: Ctx, name: string, setup: any) {
  const entry = priorSettings(ctx, name);
  const {count, total, seed, fresh, batches} = setup.settings ?? {};
  entry.applied = {count: total ?? count ?? entry.applied.count,
    seed: seed ?? setup.seed ?? entry.applied.seed, fresh: !!fresh};
  entry.draft = {...entry.applied};
  entry.pending = true;
  if (Array.isArray(batches) && batches.every(n => Number.isSafeInteger(n) && n > 0) &&
      batches.reduce((a,b) => a+b, 0) === entry.applied.count) entry.batches = batches;
}

// Only join independent draws with one fixed shape per atom. Weighted laws
// need a single normalization over the whole sample, even after normalize().
export function canJoin(m: any, n: number): boolean {
  if (!m || m.logWeights || m.diagnostics || m.dataset || (m.logTotalmass !== undefined && m.logTotalmass !== 0)) return false;
  if (m.fields) return Object.values(m.fields).every(f => canJoin(f, n));
  if (m.elems) return m.elems.every((f: any) => canJoin(f, n));
  return m.shape !== 'ragged' && m.samples instanceof Float64Array &&
    m.samples.length === n * (m.dims ?? []).reduce((a: number, b: number) => a * b, 1);
}

function joinPriorDraws(parts: any[], total: number): any {
  const first = parts[0];
  if (parts.length === 1) return first;
  if (first.fields) {
    const fields = Object.fromEntries(Object.keys(first.fields).map(name =>
      [name, joinPriorDraws(parts.map(p => p.fields[name]), total)]));
    return { ...FlatPPLEngine.empirical.recordMeasure(fields, null), logTotalmass: 0, n_eff: total };
  }
  if (first.elems) {
    const elems = first.elems.map((_: any, i: number) => joinPriorDraws(parts.map(p => p.elems[i]), total));
    return { ...FlatPPLEngine.empirical.tupleMeasure(elems, null), logTotalmass: 0, n_eff: total };
  }
  const dims = first.dims ?? [];
  if (parts.some(p => String(p.dims ?? []) !== String(dims) || !!p.imag !== !!first.imag)) {
    throw Error('Draws changed shape. Start a new sample.');
  }
  function concatenate(key: 'samples' | 'imag') {
    const values = new Float64Array(parts.reduce((n, p) => n + p[key].length, 0));
    let offset = 0;
    for (const p of parts) {
      values.set(p[key], offset);
      offset += p[key].length;
    }
    return values;
  }
  const value = { ...first.value, data: concatenate('samples'), shape: [total, ...dims] };
  if (first.imag) value.im = concatenate('imag');
  return FlatPPLEngine.materialiser.measureFromValue(value);
}

export async function samplePrior(ctx: Ctx, name: string, sample: boolean, append: boolean,
  progress: (done: number, count: number) => void) {
  const last = priorResult(ctx, name);
  if (!sample && last) return last;
  const settings = priorSettings(ctx);
  const applied = { ...(sample ? settings.draft : settings.applied) };
  const { count, fresh } = applied;
  const previous: Run | undefined = append ? last?.priorRun : undefined;
  if (append && !previous?.appendable) throw Error('Start a new sample before adding draws.');
  if (previous) applied.seed = previous.seed;
  else if (fresh && sample) applied.seed = crypto.getRandomValues(new Uint32Array(1))[0];
  const base = FlatPPLEngine.rng.keyFromSeed(applied.seed);
  const start = previous?.total ?? 0;
  const total = start + count;
  const plan = ctx.currentPlotPlan, cache = ctx.measureCache, generation = ctx.samplingGeneration;
  const current = () => !ctx.disposed && ctx.currentPlotPlan === plan && ctx.measureCache === cache;
  const parts = previous ? [last] : [];
  let appendable = false;
  progress(0, count);
  const batchSize = 4096;
  const batches = !previous && count === settings.applied.count && settings.batches || [count];
  const chunks: {offset:number; size:number}[] = [];
  let offset = start;
  for (const batch of batches) {
    for (let left = batch; left > 0; left -= batchSize) {
      const size = Math.min(batchSize, left);
      chunks.push({offset, size});
      offset += size;
    }
  }
  async function draw(index: number, send?: (m: any) => Promise<any>) {
    const {size, offset} = chunks[index];
    const key = offset ? FlatPPLEngine.rng.foldIn(base, offset) : base;
    const part = await isolatedMeasure(ctx, name, size, key, current, send);
    if (!current()) throw Error('model changed');
    if (ctx.samplingGeneration !== generation) throw Error('cancelled');
    return { part, size };
  }
  // Check that batches can be joined before starting more workers.
  const first = await draw(0);
  appendable = canJoin(first.part, first.size);
  if (!appendable && previous) throw Error('These draws cannot be combined. Start a new sample.');
  parts.push(first.part);
  let done = first.size;
  if (appendable && done < count) {
    progress(done, count);
    const rest = await drawBatches(ctx, chunks.length - 1, async (i, send) => {
      const { part, size } = await draw(i + 1, send);
      if (!canJoin(part, size)) appendable = false;
      done += size;
      if (done < count) progress(done, count);
      return part;
    });
    parts.push(...rest);
  }
  if (!appendable && count > first.size) {
    if (previous) throw Error('These draws cannot be combined. Start a new sample.');
    parts.length = 0;
    parts.push(await isolatedMeasure(ctx, name, count, base, current));
  }
  progress(count, count);
  if (!current()) throw Error('model changed');
  if (ctx.samplingGeneration !== generation) throw Error('cancelled');
  const history = previous ? [...(previous.batches ?? [previous.total]), count] : batches;
  const result = { ...joinPriorDraws(parts, total), priorRun: { ...applied, total, appendable, batches:history } };
  settings.pending = false;
  settings.batches = undefined;
  cache.set(name + '|prior', result);
  settings.applied = applied;
  if (sample) settings.draft = { ...applied };
  return result;
}
