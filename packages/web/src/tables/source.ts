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
  const tables = new Map<string, { columns: Column[]; add?: (field: string) => Change }>();
  function array(name: string, v: any, type: any, value: any, issue: any, rows?: number) {
    const field = rows != null;
    const stack =
      !field && v.type === 'CallExpr' && ['rowstack', 'colstack'].includes(v.callee?.name) ? v.callee.name : '';
    const tree = stack ? v.args[0] : v;
    const shape = nested(tree);
    if (stack === 'colstack' && shape.length === 2) shape.reverse();
    if (value?.shape?.length) value = engine.value._logicalDense(value);
    else value = null;
    const dims: number[] = field ? [value?.shape[0] ?? shape[0] ?? rows] : value?.shape || [...shape];
    if (!dims.length && !members.includes(name) && type?.kind !== 'array') return;
    if (!dims.length) dims.push(1);
    while (type?.elem) type = type.elem;
    let rhs = span(v);
    if (
      !field &&
      issue &&
      (v.name === '__error__' ||
        !Number.isFinite(rhs.to) ||
        rhs.to > starts[issue.last] + lines[issue.last].length ||
        rhs.from > rhs.to)
    ) {
      const line = bindings.get(name).line;
      rhs = {
        from: starts[line] + lines[line].indexOf('=') + 1,
        to: starts[issue.last] + lines[issue.last].length,
      };
    }
    const direct = field
      ? tree?.type === 'ArrayLiteral'
      : shape.length === dims.length && shape.every((d, i) => d === dims[i]);
    function slice(axes: Slice) {
      const matrix = dims.length > 1;
      const count = matrix ? dims[axes.column] : 1;
      return Array.from({ length: count }, (_, col): Column => {
        const cells = Array.from({ length: dims[axes.row] }, (_, row): Cell => {
          const idx = dims.map((d, i) =>
            i === axes.row ? row : i === axes.column ? col : Math.max(0, Math.min(d - 1, axes.fixed[i] || 0))
          );
          const k = idx.reduce((off, a, i) => off * dims[i] + a, 0);
          const leaf = direct ? item(tree, !field && stack === 'colstack' ? [idx[1], idx[0]] : idx) : null;
          const part = leaf?.loc ? span(leaf) : undefined;
          const code = part ? raw(part) : '';
          const expr =
            !leaf ||
            !(literal(leaf) || (field && leaf.type === 'ArrayLiteral')) ||
            (!!part && spans.has(part.from));
          let display = code;
          if (expr && value && field && value.shape.length > 1) {
            const size = value.data.length / value.shape[0];
            display = '[' + value.data.slice(row * size, (row + 1) * size).join(', ') + ']';
          } else if (expr && value) {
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
    return { shape: dims, slice };
  }
  // Follow local names to the literal that owns the cells. Keep an expression
  // on the column itself when its values come from a calculation.
  function resolve(node: any) {
    const seen = new Set();
    while (node?.type === 'Identifier' && !seen.has(node.name)) {
      seen.add(node.name);
      const target = bindings.get(node.name)?.node;
      if (target?.type !== 'AssignStatement') break;
      node = target.value;
    }
    return node;
  }
  function fields(node: any) {
    let v = resolve(node);
    const seen = new Set();
    while (v?.type === 'CallExpr' && ['table', 'record'].includes(v.callee?.name) && !seen.has(v)) {
      seen.add(v);
      if (v.args.every((a: any) => a.type === 'KeywordArg')) return v;
      v = resolve(v.args[0]);
    }
  }
  function tableColumns(
    node: any,
    type: any,
    value: any,
    issue: any,
    prefix = '',
    ancestors = new Set<any>()
  ): Column[] {
    const call = fields(node);
    if (call && ancestors.has(call)) return [];
    const args = new Map<string, any>(call?.args.map((a: any) => [a.name, a.value]));
    const names = call ? [...args.keys()] : Object.keys(value?.columns || type?.columns || {});
    const cols: Column[] = [];
    for (const key of names) {
      const label = prefix + key;
      const arg = args.get(key);
      const target = resolve(arg);
      const data =
          value?.columns?.[key] ??
          (target?.type === 'ArrayLiteral' &&
          arg?.type === 'Identifier' &&
          !errors.has(bindings.get(arg.name)?.line)
            ? values.get(arg.name)
            : null),
        t = type?.columns?.[key];
      if (t?.kind === 'table' || data?.__table__ || target?.callee?.name === 'table') {
        cols.push(...tableColumns(arg, t, data, issue, label + '.', new Set([...ancestors, call])));
        continue;
      }
      const v = target?.type === 'ArrayLiteral' ? target : (arg ?? node);
      if (!v?.loc) continue;
      const arr = array(label, v, t, data, issue, value?.nrows ?? type?.nrows ?? 1);
      const col = arr!.slice({ row: 0, column: 1, fixed: [] })[0];
      if (!arg) col.path = 'Derived table';
      cols.push(col);
    }
    return cols;
  }
  function addField(call: any, field: string): Change {
    const end = span(call).to - 1;
    const last = call.args.at(-1);
    if (!last) return { from: end, to: end, insert: field };
    const at = span(last).to;
    const multiline = call.loc.start.line !== call.loc.end.line;
    const indent = multiline ? '\n' + ' '.repeat(last.loc.start.col) : ' ';
    // Insert at the final argument, retaining the existing trailing comma.
    return { from: at, to: at, insert: ',' + indent + field };
  }
  for (const [name, b] of [...bindings].sort((a, b) => a[1].line - b[1].line)) {
    const v = b.node.value;
    if (!v?.loc || b.node.names?.length !== 1 || b.node.type !== 'AssignStatement') continue;
    const issue = errors.get(b.line);
    const value = issue ? null : values.get(name);
    if (v.callee?.name === 'table' || b.inferredType?.kind === 'table' || value?.__table__) {
      const call = fields(v);
      tables.set(name, {
        columns: tableColumns(v, b.inferredType, value, issue),
        add: call ? (field: string) => addField(call, field) : undefined,
      });
      continue;
    }
    const arr = array(name, v, b.inferredType, value, issue);
    if (arr) arrays.set(name, arr);
  }
  return { arrays, tables, errors, bindings };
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
