import type { EmpiricalMeasure } from '../../engine/engine-types';
import type { Ctx } from './types';
import { isolatedMeasure } from './engine-facade.js';

type Settings = { count: number; seed: number; fresh: boolean };
export type PriorSettings = { draft: Settings; applied: Settings; expanded: boolean };
type Run = Settings & { total: number; appendable: boolean };

export function priorResult(ctx: Ctx, name = ctx.currentPlotBindingName) {
  return ctx.measureCache.get(name + '|prior') as (EmpiricalMeasure & { priorRun: Run }) | undefined;
}

export function priorSettings(ctx: Ctx): PriorSettings {
  const key = JSON.stringify([ctx.currentPath, ctx.currentPlotBindingName]);
  const settings = ctx.priorSettings ??= new Map<string, PriorSettings>();
  let entry = settings.get(key);
  if (!entry) {
    const run: Run | undefined = priorResult(ctx)?.priorRun;
    const applied = run ? { count: run.count, seed: run.seed, fresh: run.fresh }
      : { count: ctx.priorDefaultCount ?? 1000, seed: ctx.rootSeed, fresh: false };
    entry = { draft: { ...applied }, applied, expanded: false };
    settings.set(key, entry);
  }
  return entry;
}

// Only join independent draws with one fixed shape per atom. Weighted laws
// need a single normalization over the whole sample, even after normalize().
function canJoin(m: any, n: number): boolean {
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
  for (let done = 0; done < count; ) {
    const size = Math.min(4096, count - done);
    // Each batch uses its own Philox stream. Appending continues the run
    // from its absolute draw offset, even after a short final batch.
    const offset = start + done;
    const key = offset ? FlatPPLEngine.rng.foldIn(base, offset) : base;
    let part = await isolatedMeasure(ctx, name, size, key, current);
    if (!current()) throw Error('model changed');
    if (ctx.samplingGeneration !== generation) throw Error('cancelled');
    appendable = canJoin(part, size);
    if (!appendable && (previous || size < count)) {
      if (previous) throw Error('These draws cannot be combined. Start a new sample.');
      part = await isolatedMeasure(ctx, name, count, base, current);
      parts.length = 0;
      done = count;
    } else done += size;
    parts.push(part);
    progress(done, count);
  }
  if (!current()) throw Error('model changed');
  if (ctx.samplingGeneration !== generation) throw Error('cancelled');
  const result = { ...joinPriorDraws(parts, total), priorRun: { ...applied, total, appendable } };
  cache.set(name + '|prior', result);
  settings.applied = applied;
  if (sample) settings.draft = { ...applied };
  return result;
}
