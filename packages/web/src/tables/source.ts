import { analyseDraft } from '../notebook/draft.js';
import { engineBundle } from '../../../viewer/src/bundle-context.js';

export type Span = { from: number; to: number };
export type Change = Span & { insert: string };
export type Cell = { raw: string; display: string; span?: Span; expression?: boolean; issue?: string };
export type Column = {
  name: string;
  type: string;
  cells: Cell[];
  rhs?: Span;
  formula?: string;
  issue?: string;
  path?: string;
  field?: number;
  matrix?: boolean;
};
export type Slice = { row: number; column: number; fixed: number[] };

const literal = (v: any) =>
  /^(Number|Bool|String|Complex)Literal$/.test(v.type) ||
  (v.type === 'UnaryExpr' && v.operand.type === 'NumberLiteral');
function nested(n: any): number[] {
  return n?.type === 'ArrayLiteral' ? [n.elements.length, ...nested(n.elements[0])] : [];
}
function item(n: any, indices: number[]) {
  for (const i of indices) n = n?.elements?.[i];
  return n;
}
export function readModel(
  engine: any,
  source: string,
  context: any,
  members: string[] = [],
  repairs: Change[] = []
) {
  const { analysis, full, errors } = analyseDraft(engine, source, {
    path: context.path,
    bundle: engineBundle(context),
  });
  const values = engine.orchestrator.buildDerivations(analysis.linkedBindings, {
    moduleRegistry: analysis.linkedModuleRegistry,
  }).fixedValues;
  const lines = source.split('\n'),
    starts = [0];
  for (const line of lines) starts.push(starts.at(-1)! + line.length + 1);
  const pos = (p: any) => starts[p.line] + p.col;
  const spans = new Map(repairs.filter((r) => source.slice(r.from, r.to) === r.insert).map((r) => [r.from, r]));
  const span = (v: any) => {
    const from = pos(v.loc.start);
    return { from, to: spans.get(from)?.to ?? pos(v.loc.end) };
  };
  const raw = (s: Span) => source.slice(s.from, s.to);
  const bindings = new Map([...full.bindings, ...analysis.bindings] as [string, any][]);
  // A syntax error can consume a comma or the next assignment. Parse a
  // layout-only copy to recover the original cell boundaries. Never pass
  // this copy to the evaluator or to the source editor.
  if (errors.size && spans.size) {
    const layout = changeSource(
      source,
      [...spans.values()].map((s) => ({ ...s, insert: '0' + s.insert.slice(1).replace(/[^\n]/g, ' ') }))
    );
    const parsed = engine.parse(engine.tokenize(layout).tokens);
    for (const node of parsed.ast.body) {
      const name = node.names?.[0]?.name;
      if (name && errors.has(node.loc.start.line))
        bindings.set(name, { ...bindings.get(name), line: node.loc.start.line, node });
    }
  }
  const arrays = new Map<string, { shape: number[]; slice: (axes: Slice) => Column[] }>();
  for (const [name, b] of [...bindings].sort((a, b) => a[1].line - b[1].line)) {
    const v = b.node.value;
    if (!v?.loc || b.node.names?.length !== 1 || b.node.type !== 'AssignStatement') continue;
    const stack = v.type === 'CallExpr' && ['rowstack', 'colstack'].includes(v.callee?.name) ? v.callee.name : '';
    const tree = stack ? v.args[0] : v;
    const shape = nested(tree);
    if (stack === 'colstack' && shape.length === 2) shape.reverse();
    let value = values.get(name);
    if (value?.shape?.length) value = engine.value._logicalDense(value);
    else value = null;
    const dims: number[] = value?.shape || [...shape];
    if (!dims.length && !members.includes(name) && b.inferredType?.kind !== 'array') continue;
    if (!dims.length) dims.push(1);
    let type = b.inferredType;
    while (type?.elem) type = type.elem;
    const issue = errors.get(b.line);
    let rhs = span(v);
    if (
      issue &&
      (!Number.isFinite(rhs.to) ||
        rhs.to > starts[issue.last] + lines[issue.last].length ||
        rhs.from > rhs.to ||
        v.name === '__error__')
    ) {
      const eq = lines[b.line].indexOf('=');
      rhs = { from: starts[b.line] + eq + 1, to: starts[issue.last] + lines[issue.last].length };
    }
    const direct = shape.length === dims.length && shape.every((d, i) => d === dims[i]);
    function slice(axes: Slice) {
      const matrix = dims.length > 1;
      const count = matrix ? dims[axes.column] : 1;
      return Array.from({ length: count }, (_, col): Column => {
        const cells = Array.from({ length: dims[axes.row] }, (_, row): Cell => {
          const idx = dims.map((d, i) =>
            i === axes.row ? row : i === axes.column ? col : Math.max(0, Math.min(d - 1, axes.fixed[i] || 0))
          );
          const k = idx.reduce((off, a, i) => off * dims[i] + a, 0);
          const leaf = direct ? item(tree, stack === 'colstack' ? [idx[1], idx[0]] : idx) : null;
          const part = leaf?.loc ? span(leaf) : undefined;
          const code = part ? raw(part) : '';
          const expr = !leaf || !literal(leaf) || (!!part && spans.has(part.from));
          let display = code;
          if (expr && value) {
            const x = value.data[k],
              y = value.im?.[k];
            display =
              type?.prim === 'boolean' ? String(!!x) : Number.isFinite(x) ? String(+x.toPrecision(10)) : String(x);
            if (y != null) display += ' ' + (y < 0 ? '−' : '+') + ' ' + Math.abs(y) + 'i';
          }
          return {
            span: part,
            raw: code,
            display,
            expression: expr,
            issue: expr && !value ? issue?.message || 'Value unavailable' : undefined,
          };
        });
        return {
          name: matrix ? name + '[' + (col + 1) + ']' : name,
          type: type?.prim || 'value',
          cells,
          rhs,
          formula: direct ? undefined : raw(rhs),
          issue: issue?.message,
          matrix,
        };
      });
    }
    arrays.set(name, { shape: dims, slice });
  }
  return { arrays, errors, bindings };
}

export function changeSource(source: string, changes: Change[]) {
  changes.sort((a, b) => a.from - b.from);
  let text = '',
    at = 0;
  for (const change of changes) {
    if (change.from < at || change.to < change.from || change.to > source.length)
      throw Error('The source changed. Select the cells again.');
    text += source.slice(at, change.from) + change.insert;
    at = change.to;
  }
  return text + source.slice(at);
}
