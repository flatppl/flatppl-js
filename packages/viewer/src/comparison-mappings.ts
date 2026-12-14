// A mapping belongs to the comparison. The expressions use model IDs so
// renames, a different display order and a removed branch cannot reassign them.
import type { Model } from './comparison';
import { unique } from './comparison-fields.js';
import { formatDiagnosticMessage } from './diagnostics.js';

export interface Mapping {
  key: string;
  name: string;
  unit: string;
  expressions: Record<number, string>;
}

export function readMappings(input: Mapping[] = [], models: Model[]) {
  const keys = new Set<string>();
  const ids = new Set(models.map(r => String(r.id)));
  if (!Array.isArray(input)) throw Error('Invalid quantity mappings.');
  for (const m of input) {
    if (!m || typeof m.key !== 'string' || !/^@[1-9]\d*$/.test(m.key) || keys.has(m.key) ||
        typeof m.name !== 'string' || !m.name.trim() || typeof m.unit !== 'string' ||
        !m.expressions || typeof m.expressions !== 'object' || Array.isArray(m.expressions) ||
        Object.entries(m.expressions).some(([id, expr]) => !ids.has(id) || typeof expr !== 'string')) {
      throw Error('Invalid quantity mapping.');
    }
    keys.add(m.key);
  }
  return input;
}

export function mappedField(m: Mapping, rows: Model[]) {
  const missing = rows.filter(r => !m.expressions[r.id]).map(r => r.letter);
  const shapes = unique(rows.flatMap(r => r.derived.get(m.key)?.shape ?? []));
  const problem = missing.length ? 'Add an expression for ' + missing.join(', ')
    : shapes.length > 1 ? 'Shape ' + shapes.join(' vs ') : '';
  return { key:m.key, label:m.name, shape:shapes[0] ?? 'scalar', problem,
    mapping:m, gen:false, mixed:false, varies:false };
}

// Kernel parameter names can differ from the saved fields. Bind both spellings
// when possible. A scalar or an array posterior has no field name of its own.
export function mappingScope(r: Model) {
  const domain = r.env.currentBindings!.get(r.name)?.inferredType?.domain;
  const fields = r.measure?.fields ?? domain?.fields;
  const bound = new Map<string, string>();
  for (const term of r.posterior.subs ?? [r.posterior]) {
    term.paramKwargs?.forEach((key: string, i: number) => bound.set(term.params?.[i] ?? key, key));
  }
  const fresh = (prefix: string) => {
    while (r.env.currentBindings!.has(prefix) || Object.prototype.hasOwnProperty.call(fields ?? {}, prefix)) prefix += '_';
    return prefix;
  };
  const atom = fresh('posterior_value');
  const extra: string[] = [];
  const qualified = new Set<string>();
  if (fields) {
    for (const key of Object.keys(fields)) {
      if (bound.get(key) === key) continue;
      if (!r.env.currentBindings!.has(key) && FlatPPLEngine.isValidBindingName(key)) {
        extra.push(`${key} = ${atom}.${key}`);
        bound.set(key, key);
      } else qualified.add(key); // A different model binding already uses this field name.
    }
  }
  if (!fields || qualified.size) bound.set(atom, atom);
  // This declaration supplies only the type. The evaluator binds the input
  // to the archived atoms before it walks the expression. It never samples.
  if (!fields || extra.length || qualified.size) extra.unshift(`${atom} ~ normalize(${r.name})`);
  const boundary = { kind:'likelihood', inputs:Array.from(bound, ([paramName,kwargName]) => ({paramName,kwargName})) };
  const inputs = { fields:bound.has(atom) ? { ...fields, [atom]:r.measure ?? domain } : fields };
  const parameter = (key: string) => {
    if (!fields) return atom + (key.startsWith('[') ? key : '');
    return qualified.has(key.split(/[.\[]/, 1)[0]) ? atom + '.' + key : key;
  };
  return { inputs, boundary, parameter, extra, name:fresh('compare_value') };
}

// Parse the isolated statement first. Only the original model may import
// files. The generated-quantity evaluator checks the fitted dependencies.
export function mappingSource(r: Model, expr: string) {
  const { name, extra, inputs, boundary } = mappingScope(r);
  const statement = `${name} = (${expr}\n)`;
  const tokens = FlatPPLEngine.tokenize(statement);
  const parsed = FlatPPLEngine.parse(tokens.tokens);
  const error = [...tokens.diagnostics, ...parsed.diagnostics].find(d => d.severity === 'error');
  if (error) throw Error(formatDiagnosticMessage(error.message));
  const [binding] = parsed.ast.body;
  if (parsed.ast.body.length !== 1 || binding?.type !== 'AssignStatement' ||
      binding.names.length !== 1 || binding.names[0].name !== name || FlatPPLEngine.sourceDependencies(statement).length) {
    throw Error('Enter one expression using values from this model.');
  }
  return { name, inputs, boundary, source:[r.source, ...extra, statement, ''].join('\n') };
}
