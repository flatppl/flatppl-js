// Compare the numeric fields of the posterior, including derived quantities.
// An inferred domain can fill the picker before sampling. The actual draws
// then supply the shape for any field with a dynamic size.
import type { Model } from './comparison';

export function typedShape(type: any, key = '', out = new Map<string, string>()) {
  if (type?.kind === 'record') {
    for (const [k, v] of Object.entries(type.fields)) typedShape(v, key ? key + '.' + k : k, out);
  } else if (type?.kind === 'tuple')
    type.elems?.forEach((v: any, i: number) => typedShape(v, key + '[' + (i + 1) + ']', out));
  else if (type?.kind === 'array') {
    const dims = type.shape;
    out.set(key, dims?.every(Number.isInteger) ? '[' + dims.join(' × ') + ']' : 'unknown');
  } else if (type?.kind === 'scalar' && ['real', 'integer'].includes(type.prim)) out.set(key, 'scalar');
  return out;
}
export function signature(r: Model) {
  if (!r.schema) return '';
  return JSON.stringify([r.name, [...r.schema].sort(([a], [b]) => a.localeCompare(b))]);
}
export function sampleShape(m: any, name: string, prefix = '', out = new Map<string, string>()) {
  if (m.fields)
    for (const [k, v] of Object.entries(m.fields)) sampleShape(v, name, prefix ? prefix + '.' + k : k, out);
  else if (m.elems) m.elems.forEach((v: any, i: number) => sampleShape(v, name, prefix + '[' + (i + 1) + ']', out));
  else out.set(prefix || (!m.dims ? name : ''), m.dims?.length ? '[' + m.dims.join(' × ') + ']' : 'scalar');
  return out;
}
function outputs(r: Model) {
  const names = new Map<string, { shape: string; generated: boolean }>();
  if (!r.schema) return names;
  for (let [key, shape] of r.schema) {
    if (!key && shape === 'scalar') key = r.name;
    names.set(key, { shape, generated: false });
  }
  for (const key of r.generated?.keys() || []) {
    const b = r.env.derivationsState!.bindings.get(key);
    const v = r.derived.get(key);
    const dims = b?.inferredType?.shape;
    const shape =
      b?.inferredType?.kind === 'array' || b?.ir?.op === 'array'
        ? dims?.length && dims.every(Number.isInteger)
          ? '[' + dims.join(' × ') + ']'
          : v
            ? '[' + v.size + ']'
            : 'vector'
        : 'scalar';
    if (!names.has(key)) names.set(key, { shape, generated: true });
  }
  return names;
}
export const unique = <T>(arr: T[]) => [...new Set(arr)];
export const sourceOf = (r: Model, key: string) => r.declarations.find((d) => d.name === key)?.text;
export function inventory(rows: Model[]) {
  const out = rows.map(outputs),
    all = unique(out.flatMap((m) => [...m.keys()]));
  const ready = rows.length > 0 && rows.every((r) => r.schema);
  return {
    ready,
    items: all.map((key) => {
      const specs = out.map((m) => m.get(key)),
        missing = rows.filter((r, i) => !specs[i]).map((r) => r.letter);
      const shapes = unique(
        specs
          .map((s) => s?.shape)
          .filter(Boolean)
          .filter((s) => s !== 'vector'),
      );
      const gen = specs.some((s) => s?.generated),
        mixed = gen && specs.some((s) => s && !s.generated);
      const problem = !ready
        ? 'Waiting for fields'
        : shapes.includes('unknown')
          ? 'Shape unknown until sampled'
          : missing.length
            ? 'Missing in ' + missing.join(', ')
            : shapes.length > 1
              ? 'Shape ' + shapes.join(' vs ')
              : specs.some((s) => s?.shape === 'vector') && shapes.includes('scalar')
                ? 'Vector and scalar'
                : '';
      const varies = gen && (mixed || unique(rows.map((r) => sourceOf(r, key))).length > 1);
      return { key, label: key || rows[0].name, gen, mixed, problem, shape: shapes[0] || 'vector', varies };
    }),
  };
}
export function modelDiff(rows: Model[]) {
  if (rows.length < 2) return [];
  const maps = rows.map((r) => new Map(r.declarations.map((d) => [d.name, d.text])));
  const keys = unique(maps.flatMap((m) => [...m.keys()]));
  return keys.map((k) => ({ key: k, text: maps.map((m) => m.get(k)) })).filter((d) => unique(d.text).length > 1);
}
