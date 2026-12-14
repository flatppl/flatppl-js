import type { Model } from './comparison';

type Row = {key: string; text: (string | undefined)[]};
type Input = {kind: 'Data' | 'Module'; bytes: Uint8Array};
const encoder = new TextEncoder();
const decoder = new TextDecoder('utf-8', { fatal: true });
const same = (values: unknown[]) => values.every(x => Object.is(x, values[0]));
const show = (x: unknown) => typeof x === 'string' ? x : JSON.stringify(x);

// Match imports by their path from the model. The disk, commit and run
// copies live under different roots, even when they use identical inputs.
function inputs(row: Model) {
  const bundle = row.opts.bundle;
  const found = new Map<string, Input>();
  const visited = new Set<string>();
  function visit(path: string, prefix: string) {
    const edges = bundle?.resolutions[path];
    if (!bundle || !edges || visited.has(path)) return;
    visited.add(path);
    for (const [spec, id] of Object.entries(edges.data)) {
      found.set(prefix + spec, { kind:'Data', bytes:bundle.files[id] });
    }
    for (const [spec, id] of Object.entries(edges.modules)) {
      found.set(prefix + spec, { kind:'Module', bytes:encoder.encode(bundle.sources[id]) });
      visit(id, prefix + spec + ' → ');
    }
  }
  visit(row.path, '');
  return found;
}

export function samplerDiff(rows: Model[]): Row[] {
  const options = rows.map(r => {
    const origin = r.measure?.origin ?? r.setup;
    if (origin && origin.producer !== 'flatppl-js') {
      return new Map(Object.entries({
        ...origin.settings, posterior:r.name, backend:origin.method, seed:origin.seed,
      }));
    }
    const {sampleCount, ...opts} = r.fitted || { ...r.menu.inferenceOpts, sampleCount:r.menu.SAMPLE_COUNT };
    return new Map(Object.entries({
      posterior:r.name, ...opts, backend:opts.backend || 'Not selected', seed:opts.seed ?? r.menu.rootSeed,
      ...(opts.backend === 'is' && { samples:sampleCount ?? r.menu.SAMPLE_COUNT }),
    }));
  });
  const result: Row[] = [];
  for (const key of new Set(options.flatMap(m => [...m.keys()]))) {
    const text = options.map(m => show(m.get(key)));
    if (!same(text)) result.push({key: key === 'posterior' ? 'Posterior' : 'Sampler · ' + key, text});
  }
  return result;
}

export function inputDiff(rows: Model[], limit = 50) {
  const tables = rows.map(inputs);
  const changes: Row[] = [];
  const add = (key: string, text: (string | undefined)[]) => changes.push({key, text});
  const full = () => changes.length > limit;

  function fields(path: string, values: any[]) {
    if (same(values) || full()) return;
    const array = values.every(Array.isArray);
    if (array || values.every(v => v && typeof v === 'object' && !Array.isArray(v))) {
      if (array) {
        const n = Math.max(...values.map(v => v.length));
        for (let i = 0; i < n && !full(); ++i) fields(path + '[' + (i + 1) + ']', values.map(v => v[i]));
      } else {
        for (const k of new Set(values.flatMap(Object.keys))) {
          fields(path + '.' + k, values.map(v => Object.prototype.hasOwnProperty.call(v, k) ? v[k] : undefined));
          if (full()) break;
        }
      }
    } else {
      add(path, values.map(v => JSON.stringify(v)?.slice(0, 300)));
    }
  }

  for (const key of new Set(tables.flatMap(m => [...m.keys()]))) {
    if (full()) break;
    const entries = tables.map(m => m.get(key));
    const label = entries.find(Boolean)!.kind + ' · ' + key;
    if (entries.some(v => !v)) {
      add(label, entries.map(v => v && v.bytes.length + ' bytes'));
      continue;
    }
    const data = entries.map(v => v!.bytes);
    const first = data[0];
    let offset = 0;
    while (offset < first.length && data.every(b => b[offset] === first[offset])) ++offset;
    if (data.every(b => b.length === offset)) continue;
    const before = changes.length;
    // Keep comparisons of large data files bounded even when they differ.
    if (data.every(b => b.length < 4 * 1024 * 1024)) {
      try {
        const text = data.map(b => decoder.decode(b));
        if (/\.json$/i.test(key)) fields(label, text.map(s => JSON.parse(s)));
        else if (!text.some(s => s.includes('\0'))) {
          const lines = text.map(s => s.split(/\r?\n/));
          const n = Math.max(...lines.map(a => a.length));
          for (let i = 0; i < n && !full(); ++i) {
            const values = lines.map(a => a[i]);
            if (!same(values)) add(label + ' · line ' + (i + 1), values.map(v => v?.slice(0, 300)));
          }
        }
      } catch { /* Non-text inputs still have an exact byte comparison. */ }
    }
    if (before === changes.length) {
      add(label + ' · byte ' + (offset + 1), data.map(b =>
        (offset < b.length ? '0x' + b[offset].toString(16).padStart(2, '0') : 'End') + ' · ' + b.length + ' bytes'));
    }
  }
  return {changes:changes.slice(0, limit), truncated:full()};
}
