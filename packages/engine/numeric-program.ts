'use strict';

/**
 * Fixed-shape real programs for the repeated inference query (§03 / §07).
 *
 * This is a compilation path, not another FlatPPL evaluator: a complete query
 * must fit the supported real, static-shape subset before it runs. Otherwise
 * its caller uses the ordinary evaluator, including under a strict browser CSP.
 * Tensor references describe strided views into input, constants or private
 * scratch storage; generated loops avoid Value wrappers between operations.
 * Scalar and density primitives keep their existing implementations. Each call
 * owns its returned gradient unless the caller explicitly borrows a view
 * of the program's scratch until the next evaluation.
 */
const sampler = require('./sampler.ts');
const V = require('./value.ts');
const math = require('./sampler-eval-compile.ts');
const { _isComplex } = require('./sampler-complex.ts');
const { builtinLogdensityof, builtinFromnormal, builtinTonormal } = require('./density-prims.ts');
const { _linsolveLUValue } = require('./sampler-linalg.ts');
const { collectSelfRefs, fnBodyResolver } = require('./ir-shared.ts');
const { letView, topOf } = require('./let-view.ts');
const { walkIR, mayCheck } = require('./ir-walk.ts');
const { newAnalysis, _idOf: structuralId } = require('./sampler-profile-compile.ts');
const canonical = require('./aggregate-shape.ts');
const { standardModuleBinding, standardModuleMember } = require('./standard-modules.ts');
const { getOptimization } = require('./perf-config.ts');
const { AGGREGATE_PATTERNS } = require('./sampler-aggregate.ts');
const { fixedBinomialScores } = require('./fixed-likelihood.ts');
const FUNCTION_BYTES = 12_000;

type ScalarRef = {
  kind: 'scalar';
  e: string;
  c?: number | boolean;
  boolean?: boolean;
};
type TensorRef = {
  kind: 'tensor';
  shape: number[];
  source: string;
  offset: string;
  strides: number[];
  levels: number[];
  c?: number[];
  transposed?: boolean;
  diagonal?: boolean;
  // A dynamic selection can reference a local register or loop index. Such a
  // view must be snapshotted before leaving its generated function segment.
  localOffset?: boolean;
};
type RecordRef = {
  kind: 'record';
  fields: Map<string, NumericRef>;
  rows?: number;
};
type FunctionRef = { kind: 'fn'; node: any };
type NumericRef =
  | ScalarRef
  | { kind: 'complex'; re: NumericRef; im: NumericRef }
  | TensorRef
  | RecordRef
  | FunctionRef
  | { kind: 'tuple'; items: NumericRef[] }
  | { kind: 'object'; e: string; c?: unknown }
  | { kind: 'fixedObjects'; e: string; length: number }
  | { kind: 'all' }
  // §07 `only` is a selector, not the index 1: its position is 0 under get and get0.
  | { kind: 'only' }
  | { kind: 'axis'; e: string; size: number }
  | { kind: 'interval'; lo: NumericRef; hi: NumericRef };
type Context = Map<string, NumericRef>;
type Code = string[];
type Memo = Map<number, NumericRef>;
type NumericProgram = (q: Float64Array, direction?: Float64Array | number, borrow?: boolean) => any;

// NUL cannot occur in the emitted JavaScript or JSON-escaped binding names.
const SCRATCH_SLOT = /\0(\d+)\0/g;

/** Reuse scratch between complete binding blocks. A slot stays live through
 * every block that references it, including branches and loop back-edges. */
function layoutScratch(blocks: string[], result: string, widths: number[]) {
  const first = Array(widths.length).fill(-1), last = first.slice();
  const uses = [...blocks, result];
  const starts: number[][] = uses.map(() => []);
  const releases: Array<Array<{ offset: number; width: number }>> = uses.map(() => []);
  for (const [i, code] of uses.entries()) {
    for (const match of code.matchAll(SCRATCH_SLOT)) {
      const id = Number(match[1]);
      if (first[id] === -1) {
        first[id] = i;
        starts[i].push(id);
      }
      last[id] = i;
    }
  }
  const offsets = Array(widths.length).fill(0);
  let free: Array<{ offset: number; width: number }> = [], cells = 0;
  for (const [i, slots] of starts.entries()) {
    free = free.concat(releases[i]).sort((a, b) => a.offset - b.offset);
    const merged: typeof free = [];
    for (const range of free) {
      const prev = merged[merged.length - 1];
      if (prev && prev.offset + prev.width === range.offset) prev.width += range.width;
      else merged.push(range);
    }
    free = merged;
    for (const id of slots.sort((a, b) => widths[b] - widths[a])) {
      const width = widths[id];
      if (!width) continue;
      const range = free.find(r => r.width >= width);
      let offset = cells;
      if (range) {
        offset = range.offset;
        range.offset += width;
        range.width -= width;
      } else cells += width;
      offsets[id] = offset;
      releases[last[id] + 1]?.push({ offset, width });
    }
  }
  const physical = (text: string) => text.replace(SCRATCH_SLOT, (_, id) => String(offsets[Number(id)]));
  return { cells, blocks: blocks.map(physical), result: physical(result) };
}

const INELIGIBLE = Symbol('ineligible numeric program');

/** §07: substitute in a lower Cholesky factor or its transpose. The right
 * side is a copy in scratch, or the identity for an inverse. Retry with
 * the ordinary solver on nonfinite data or overflow. */
function solveFactor(
  w: Float64Array, factor: number, out: number, n: number, upper: boolean, inverse: boolean,
): boolean {
  const cols = inverse ? n : 1;
  if (inverse) w.fill(0, out, out + n * n);
  for (let c = 0; c < cols; c++) {
    // The inverse has the same triangle. Skip the known zeros in each column.
    const first = inverse && !upper ? c : 0;
    const last = inverse && upper ? c : n - 1;
    for (let i = upper ? last : first; i >= first && i <= last; i += upper ? -1 : 1) {
      const pos = out + i * cols + c;
      let sum = inverse ? +(i === c) : w[pos];
      if (upper) {
        for (let j = i + 1; j <= last; j++) sum -= w[factor + j * n + i] * w[out + j * cols + c];
      } else {
        for (let j = first; j < i; j++) sum -= w[factor + i * n + j] * w[out + j * cols + c];
      }
      const d = w[factor + i * (n + 1)];
      w[pos] = sum / d;
      if (!Number.isFinite(d) || !Number.isFinite(w[pos])) return false;
    }
  }
  return true;
}

// Scalar Boolean identity matters at primitive boundaries (e.g. isfinite).
// Arrays store Boolean cells as 0/1, but a spilled scalar must recover its type.
const BOOLEAN_OPS = new Set([
  'lt', 'le', 'gt', 'ge', 'equal', 'unequal', 'isfinite', 'isinf', 'isnan',
  'iszero', 'land', 'lor', 'lxor', 'lnot', 'boolean',
]);

/** §07 get/get0 keep their ordinary index conversion and range diagnostics. */
function checkedIndex(
  value: number,
  length: number,
  zero: boolean,
  table = false,
): number {
  const index = (value | 0) - (zero ? 0 : 1);
  if (index < 0 || index >= length) {
    const container = table
      ? { __table__: true, nrows: length, columns: {} }
      : { shape: [length], data: new Float64Array(0) };
    sampler.evaluateExpr(
      {
        kind: 'call',
        op: zero ? 'get0' : 'get',
        args: [
          { kind: 'lit', value: container },
          { kind: 'lit', value },
        ],
      },
      {},
    );
  }
  return index;
}

/** §07 scatter/scatter0 keep the ordinary evaluator's index diagnostics. */
function scatterIndex(value: number, length: number, zero: boolean): number {
  const index = value - (zero ? 0 : 1);
  if (!Number.isInteger(value) || index < 0 || index >= length) {
    sampler.evaluateExpr(
      {
        kind: 'call',
        op: zero ? 'scatter0' : 'scatter',
        args: [
          { kind: 'lit', value: 0 },
          { kind: 'lit', value: length },
          { kind: 'lit', value },
        ],
      },
      {},
    );
  }
  return index;
}

/** Compile the whole query or decline it without evaluating a sample point. */
function tryCompileNumeric(
  graph: any,
  input: string,
  dimension: number,
  expression: any,
  direction?: string,
): NumericProgram | null {
  const type = graph.bindings.get(input)?.inferredType;
  if (
    !Number.isInteger(dimension) ||
    dimension < 0 ||
    type?.kind !== 'array' ||
    type.shape?.length !== 1 ||
    type.shape[0] !== dimension ||
    type.elem?.kind !== 'scalar' ||
    type.elem.prim !== 'real'
  )
    return null;
  try {
    return compileNumeric(graph, input, dimension, expression, direction);
  } catch (error) {
    if (error === INELIGIBLE || error instanceof EvalError) return null;
    throw error;
  }
}

/** Lower eligible FlatPIR (§11) to loops with statically allocated storage. */
function compileNumeric(
  graph: any,
  input: string,
  dimension: number,
  expression: any,
  direction?: string,
): NumericProgram {
  const primitives: Record<string, (...args: any[]) => any> = {
    ...math.SCALAR_OPS,
    assertChecked: sampler._internal.assertChecked,
    real: sampler._internal.ARITH_OPS.real,
    imag: sampler._internal.ARITH_OPS.imag,
    conj: sampler._internal.ARITH_OPS.conj,
    complex: sampler._internal.ARITH_OPS.complex,
    cis: sampler._internal.ARITH_OPS.cis,
  };
  const primitiveArity: Record<string, number> = {
    ...require('./ops.ts').SCALAR_PRIM_ARITY,
  };
  const resolveFn = fnBodyResolver(graph.bindings);
  const members = new Map<Function, string>();
  const complexResults = new Set(['complex', 'cis']);
  const analysis = newAnalysis();
  const key = (node: any): number => structuralId(node, analysis);
  const lines: Code = [];
  const segments: Code[] = [];
  const scratchWidths: number[] = [];
  const constants: number[] = [];
  const objects: unknown[] = [];
  const bindings = new Map<string, NumericRef>();
  // Only a whole factor and its transpose qualify, never a derived subview.
  const factors = new Set<TensorRef>();
  const activeBindings = new Set<string>();
  const activeBodies = new Set<any>();
  let uid = 0;
  const scalar = (
    e: string, c?: number | boolean, boolean = typeof c === 'boolean',
  ): ScalarRef => ({
    kind: 'scalar',
    e,
    c,
    boolean,
  });
  const prod = (shape: number[]): number => shape.reduce((a, b) => a * b, 1);
  const strides = (shape: number[]): number[] =>
    shape.map((_, i) => prod(shape.slice(i + 1)));
  const tensor = (
    shape: number[],
    source = 'W',
    offset: string | number = 0,
    levels = [shape.length],
  ): TensorRef => ({
    kind: 'tensor',
    shape,
    source,
    offset: String(offset),
    strides: strides(shape),
    levels,
  });
  const alloc = (shape: number[]): TensorRef => {
    const t = tensor(shape, 'W', `\0${scratchWidths.length}\0`);
    scratchWidths.push(prod(shape));
    return t;
  };
  const tmp = () => `i${uid++}`;
  const number = (x: number): string => (Object.is(x, -0) ? '-0' : String(x));
  /** Preserve §03 nesting levels and logical layout when packing fixed data. */
  function constant(x: any): NumericRef {
    if (typeof x === 'number' || typeof x === 'boolean')
      return scalar(typeof x === 'boolean' ? String(x) : number(x), x);
    if (typeof x === 'string' || x == null) {
      const i = objects.length;
      objects.push(x);
      return { kind: 'object', e: `K[${i}]`, c: x };
    }
    if (_isComplex(x)) return { kind: 'complex', re: constant(x.re), im: constant(x.im) };
    if (x.__table__) {
      const fields = new Map(
        Object.entries(x.columns).map(([k, v]) => [k, constant(v)]),
      );
      return { kind: 'record', fields, rows: x.nrows };
    }
    if (V.isValue(x) || Array.isArray(x) || ArrayBuffer.isView(x)) {
      if (
        Array.isArray(x) &&
        !x.every((v) => typeof v === 'number' || typeof v === 'boolean')
      ) {
        if (x.every((v) => v?.kind === 'interval')) {
          // Broadcasting Uniform's support uses an array of interval values.
          const i = objects.push(x) - 1;
          return { kind: 'fixedObjects', e: `K[${i}]`, length: x.length };
        }
        const children = x.map(constant).map(array),
          first = children[0];
        if (
          !first ||
          !children.every(
            (v) =>
              v.c &&
              String(v.shape) === String(first.shape) &&
              String(v.levels) === String(first.levels),
          )
        )
          throw INELIGIBLE;
        const start = constants.length;
        for (const child of children)
          for (const value of child.c!) constants.push(value);
        return tensor([children.length, ...first.shape], 'C', start, [
          1,
          ...first.levels,
        ]);
      }
      if (V.isValue(x) && x.shape.length === 1 && V.isTransposeView(x))
        throw INELIGIBLE;
      const v = V._logicalDense(V.asValue(x));
      if (v.im instanceof Float64Array) {
        const part = (data: Float64Array) => constant({ shape: v.shape, data, outerRank: v.outerRank, levelAxes: v.levelAxes });
        return { kind: 'complex', re: part(v.data), im: part(v.im) };
      }
      if (
        v.im ||
        v.dtype === 'complex' ||
        !(v.data instanceof Float64Array) ||
        !v.shape.every((n: number) => Number.isInteger(n) && n >= 0)
      )
        throw INELIGIBLE;
      if (!v.shape.length) return scalar(number(v.data[0]), v.data[0]);
      // §03 Value tags describe only outer levels. A numeric tensor also
      // records the rank of the innermost array passed to a broadcast.
      const levels = V.levelAxesOf(v);
      const cellRank = v.shape.length - (v.outerRank ?? 0);
      if (cellRank > 0) levels.push(cellRank);
      const offset = constants.length;
      for (const value of v.data) constants.push(value);
      return {
        ...tensor(v.shape, 'C', offset, levels),
        c: Array.from(v.data),
        transposed: V.isTransposeView(x),
        diagonal: V.isDiagStored(x),
      };
    }
    if (typeof x === 'object')
      return {
        kind: 'record',
        fields: new Map(Object.entries(x).map(([k, v]) => [k, constant(v)])),
      };
    throw INELIGIBLE;
  }
  // A complex value owns two real registers or two arrays with the same axes.
  function parts(v: Extract<NumericRef, {kind: 'complex'}>, map: (part: NumericRef) => NumericRef): NumericRef {
    return { kind: 'complex', re: map(v.re), im: map(v.im) };
  }
  function realPart(v: NumericRef) {
    return v.kind === 'complex' ? v.re : v;
  }
  function array(v: NumericRef): TensorRef {
    if (v.kind !== 'tensor') throw INELIGIBLE;
    return v;
  }
  function record(v: NumericRef): RecordRef {
    if (v.kind !== 'record') throw INELIGIBLE;
    return v;
  }
  function entry(map: Context, key: string): NumericRef {
    const value = map.get(key);
    if (!value) throw INELIGIBLE;
    return value;
  }
  function literal(v: NumericRef): any {
    return 'c' in v ? v.c : undefined;
  }
  function expr(v: NumericRef): string {
    if (v.kind !== 'scalar') throw INELIGIBLE;
    return v.boolean ? '(!!(' + v.e + '))' : '(' + v.e + ')';
  }
  /** Address logical coordinates; a view never changes the underlying layout. */
  function read(v: NumericRef, coords: (string | number)[]): string {
    if (v.kind === 'scalar') return v.e;
    if (v.kind !== 'tensor' || coords.length !== v.shape.length)
      throw INELIGIBLE;
    return `${v.source}[${v.offset}${coords.map((x, i) => `+(${x})*${v.strides[i]}`).join('')}]`;
  }
  /** Emit loops in the same outer-to-inner order as the ordinary reduction. */
  function each(
    shape: number[],
    body: (indices: string[]) => void,
    code: Code = lines,
  ): void {
    const ids = shape.map(tmp);
    shape.forEach((n, i) =>
      code.push(`for(let ${ids[i]}=0;${ids[i]}<${n};${ids[i]}++){`),
    );
    body(ids);
    shape.forEach(() => code.push('}'));
  }
  /** Use the same §03 scalar predicates for a point and for each Cartesian cell. */
  function memberCondition(x: string, setNode: any, set: NumericRef): string {
    if (set.kind === 'interval')
      return `(${x}>=${expr(set.lo)}&&${x}<=${expr(set.hi)})`;
    const name = setNode.name || (set.kind === 'record'
      ? literal(set.fields.get('name') || { kind: 'all' }) : undefined);
    switch (name) {
      case 'reals': return `!Number.isNaN(${x})`;
      case 'posreals': return `(${x}>0)`;
      case 'nonnegreals': return `(${x}>=0)`;
      case 'unitinterval': return `(${x}>=0&&${x}<=1)`;
      case 'integers': return `Number.isInteger(${x})`;
      default: throw INELIGIBLE;
    }
  }
  /** §03 Cartesian power membership checks the shape and every scalar cell. */
  function cartpowMembership(point: NumericRef, args: any[], ctx: Context, code: Code, memo: Memo): ScalarRef {
    if (args.length !== 2 || point.kind !== 'tensor' || point.levels.length !== 1 ||
        point.levels[0] !== point.shape.length)
      throw INELIGIBLE;
    const [setNode, sizeNode] = args;
    const size = compile(sizeNode, ctx, code, memo);
    const shape = size.kind === 'scalar' ? [size.c] :
      size.kind === 'tensor' && size.shape.length === 1 ? size.c : undefined;
    if (!shape?.length || shape.length !== point.shape.length ||
        shape.some((n, i) => n !== point.shape[i] || point.shape[i] < 1))
      throw INELIGIBLE;
    const set = compile(setNode, ctx, code, memo);
    const result = tmp(), value = tmp(), stop = tmp();
    const condition = memberCondition(value, setNode, set);
    code.push(`let ${result}=true;${stop}:{`);
    each(point.shape, ids => code.push(
      `const ${value}=${read(point, ids)};if(!(${condition})){${result}=false;break ${stop};}`,
    ), code);
    code.push('}');
    return scalar(result, undefined, true);
  }
  function membership(point: NumericRef, node: any, ctx: Context, code: Code, memo: Memo): ScalarRef {
    const set = topOf(node);
    if (set.kind === 'call' && !set.target) {
      if (set.op === 'cartpow')
        return cartpowMembership(point, set.args, ctx, code, memo);
      if (set.op === 'cartprod' && set.fields?.length) {
        const r = record(point);
        if (r.rows !== undefined || r.fields.size !== set.fields.length) throw INELIGIBLE;
        const tests = set.fields.map((field: any) =>
          membership(entry(r.fields, field.name), field.value, ctx, code, memo).e);
        return scalar(`(${tests.join('&&')})`, undefined, true);
      }
      if (['ordered', 'zerosum', 'stdsimplex'].includes(set.op)) {
        const vector = array(point);
        if (vector.shape.length !== 1 || set.args.length !== 1 ||
            literal(compile(set.args[0], ctx, code, memo)) !== vector.shape[0])
          throw INELIGIBLE;
        return scalar(`VECTOR_SET(${box(vector, code)}.data,"${set.op}")`, undefined, true);
      }
    }
    return scalar(memberCondition(expr(point), node, compile(node, ctx, code, memo)), undefined, true);
  }
  /** Snapshot a value before a mutable scan carry or another view can change. */
  function material(v: NumericRef, code: Code = lines): NumericRef {
    if (v.kind === 'complex') return parts(v, p => material(p, code));
    if (v.kind === 'scalar') {
      const name = `s${uid++}`;
      code.push(`let ${name}=${v.e};`);
      return scalar(name, undefined, v.boolean);
    }
    if (v.kind === 'tensor') {
      const t = alloc(v.shape);
      t.levels = v.levels;
      t.transposed = v.shape.length === 1 && v.transposed;
      each(
        v.shape,
        (ids) => code.push(`${read(t, ids)}=${read(v, ids)};`),
        code,
      );
      return t;
    }
    if (v.kind === 'record')
      return {
        kind: 'record',
        rows: v.rows,
        fields: new Map([...v.fields].map(([k, x]) => [k, material(x, code)])),
      };
    throw INELIGIBLE;
  }
  /** Assign an already allocated carry/branch result without changing shape. */
  function copy(
    dst: NumericRef,
    src: NumericRef | undefined,
    code: Code = lines,
  ): void {
    if (!src) throw INELIGIBLE;
    if (dst.kind === 'complex' && src.kind === 'complex') {
      copy(dst.re, src.re, code);
      copy(dst.im, src.im, code);
      return;
    }
    if (dst.kind === 'scalar') {
      if (src.kind !== 'scalar' || !!dst.boolean !== !!src.boolean)
        throw INELIGIBLE;
      code.push(`${dst.e}=${expr(src)};`);
      return;
    }
    if (dst.kind === 'tensor' && src.kind === 'tensor') {
      if (String(dst.shape) !== String(src.shape)) throw INELIGIBLE;
      each(
        dst.shape,
        (ids) => code.push(`${read(dst, ids)}=${read(src, ids)};`),
        code,
      );
      return;
    }
    if (dst.kind === 'record' && src.kind === 'record') {
      for (const [k, v] of dst.fields) copy(v, src.fields.get(k), code);
      return;
    }
    throw INELIGIBLE;
  }
  /** Reserve branch-result storage; either branch must assign it completely. */
  function zerosLike(v: NumericRef): NumericRef {
    if (v.kind === 'complex') return parts(v, p => zerosLike(p));
    if (v.kind === 'scalar') {
      const t = alloc([1]);
      return scalar(read(t, ['0']), undefined, v.boolean);
    }
    if (v.kind === 'tensor') {
      const t = alloc(v.shape);
      t.levels = v.levels;
      t.transposed = v.shape.length === 1 && v.transposed;
      return t;
    }
    if (v.kind === 'record')
      return {
        kind: 'record',
        fields: new Map([...v.fields].map(([k, x]) => [k, zerosLike(x)])),
      };
    throw INELIGIBLE;
  }
  /** Only primitive boundaries need ordinary objects/Values (not loop bodies). */
  function box(v: NumericRef, code: Code): string {
    if (v.kind === 'complex') {
      const re = box(v.re, code), im = box(v.im, code);
      return v.re.kind === 'scalar' ? `{re:${re},im:${im}}`
        : `{...${re},dtype:"complex",im:(${im}).data}`;
    }
    if (v.kind === 'scalar') return expr(v);
    if (v.kind === 'object' || v.kind === 'fixedObjects') return v.e;
    if (v.kind === 'record')
      return `{${[...v.fields].map(([k, x]) => `${JSON.stringify(k)}:${box(x, code)}`).join(',')}}`;
    if (v.kind === 'tensor') {
      const out = alloc(v.shape);
      copy(out, v, code);
      const orientation = v.shape.length === 1 && v.transposed ? ',t:"T"' : '';
      return `{shape:${JSON.stringify(v.shape)},data:W.subarray(${out.offset},${out.offset}+${prod(out.shape)})${orientation}}`;
    }
    throw INELIGIBLE;
  }
  /** §07 scalar lifting and same-rank singleton broadcasting. */
  function mergeShape(args: NumericRef[]): number[] {
    let shape: number[] = [];
    for (const arg of args) {
      if (
        arg.kind === 'scalar' ||
        arg.kind === 'object' ||
        (arg.kind === 'record' && arg.rows === undefined)
      )
        continue;
      const dims =
        arg.kind === 'record' && arg.rows !== undefined
          ? [arg.rows]
          : arg.kind === 'fixedObjects' ? [arg.length] : array(arg).shape;
      if (shape.length && shape.length !== dims.length) throw INELIGIBLE;
      if (!shape.length) shape = [...dims];
      else
        shape = shape.map((d, i) =>
          d === dims[i] ? d : d === 1 ? dims[i] : dims[i] === 1 ? d : NaN,
        );
    }
    if (shape.some(Number.isNaN)) throw INELIGIBLE;
    return shape;
  }
  function element(v: NumericRef, ids: string[]): NumericRef {
    if (v.kind === 'complex') return parts(v, p => element(p, ids));
    if (v.kind === 'scalar' || v.kind === 'object') return v;
    if (v.kind === 'fixedObjects')
      return { kind: 'object', e: `${v.e}[${v.length === 1 ? '0' : ids[0]}]` };
    if (v.kind === 'record')
      return {
        kind: 'record',
        fields: new Map([...v.fields].map(([k, x]) => [k, element(x, ids)])),
      };
    return scalar(
      read(
        v,
        ids.map((x, i) => (array(v).shape[i] === 1 ? '0' : x)),
      ),
    );
  }
  /** §04 broadcast traverses the outer array level, retaining nested cells. */
  function broadcastElement(v: NumericRef, ids: string[], ctx: Context, code: Code): NumericRef {
    if (v.kind === 'complex') return parts(v, p => broadcastElement(p, ids, ctx, code));
    if (v.kind === 'record') return {
      kind: 'record',
      fields: new Map([...v.fields].map(([k, x]) => [k, broadcastElement(x, ids, ctx, code)])),
    };
    if (v.kind === 'tensor' && v.levels.length > 1) {
      return slice(v, ids.map((id, i) => ({ kind: 'axis',
        e: v.shape[i] === 1 ? '0' : id, size: v.shape[i],
      })), ctx, code, true);
    }
    return element(v, ids);
  }
  /** Linear views use the same offsets in both planes of a complex tensor. */
  function view(op: string, input: NumericRef, a: NumericRef[]): NumericRef {
    if (input.kind === 'complex') return parts(input, part => view(op, part, a));
    const value = array(input);
    if (op === 'diag') {
      const k = literal(a[1]);
      if (value.shape.length !== 2 || value.levels.length !== 1 || !Number.isInteger(k)) throw INELIGIBLE;
      const [m, n] = value.shape, [row, col] = value.strides;
      const i = Math.max(0, -k), j = Math.max(0, k);
      const size = Math.max(0, Math.min(m - i, n - j));
      return { ...value, shape: [size], levels: [1], strides: [row + col], c: undefined,
        offset: `${value.offset}+${i * row + j * col}`, transposed: false, diagonal: false };
    }
    if (op === 'transpose') {
      if (![1, 2].includes(value.shape.length) || value.levels.length !== 1)
        throw INELIGIBLE;
      const result = {
        ...value,
        shape: [...value.shape].reverse(),
        strides: [...value.strides].reverse(),
        transposed: !value.transposed,
      };
      if (factors.has(value)) factors.add(result);
      return result;
    }
    const leading = literal(a[1]), trailing = literal(a[2]);
    if (!Number.isInteger(leading) || leading < 0 ||
        !Number.isInteger(trailing) || trailing < 0) throw INELIGIBLE;
    if (value.transposed) throw INELIGIBLE;
    const [rank, ...cellLevels] = value.levels;
    const shape = [
      ...Array(leading).fill(1), ...value.shape.slice(0, rank),
      ...Array(trailing).fill(1), ...value.shape.slice(rank),
    ];
    const strides = [
      ...Array(leading).fill(0), ...value.strides.slice(0, rank),
      ...Array(trailing).fill(0), ...value.strides.slice(rank),
    ];
    return { ...value, shape, strides, levels: [rank + leading + trailing, ...cellLevels] };
  }
  function kernelTensor(source: string, shape: number[], complex: boolean): NumericRef {
    const part = (suffix: string) => ({ ...tensor(shape, source + suffix, 0), localOffset: true });
    const re = part('.data');
    return complex ? { kind: 'complex', re, im: part('.im') } : re;
  }
  // Evaluate the primitive once, even when both components feed the derivative.
  function complexResult(call: string, code: Code): NumericRef {
    const z = tmp();
    code.push(`const ${z}=${call};`);
    return { kind: 'complex', re: scalar(z + '.re'), im: scalar(z + '.im') };
  }
  function complexOp(op: string, args: NumericRef[], code: Code): NumericRef {
    const [x] = args;
    if (op === 'real' && x.kind === 'complex') return x.re;
    if (op === 'imag' && x.kind === 'complex') return x.im;
    if (args.some(a => realPart(a).kind === 'tensor')) {
      if (op === 'inv' || (op === 'mul' && args.every(a => realPart(a).kind === 'tensor'))) {
        const [left, right] = args.map(a => array(realPart(a)));
        if (left.shape.length !== 2 || left.levels.length !== 1 ||
            (right && (right.shape.length !== 2 || right.levels.length !== 1))) throw INELIGIBLE;
        const z = tmp();
        code.push(`const ${z}=ARITH.${op}(${args.map(a => box(a, code)).join(',')});`);
        return kernelTensor(z, [left.shape[0], (right ?? left).shape[1]], true);
      }
      if (['sum', 'mean', 'prod'].includes(op) && x.kind === 'complex')
        return complexResult(`ARITH.${op}(${box(x, code)})`, code);
      if (!['add', 'sub', 'neg', 'mul', 'divide'].includes(op) ||
          ((op === 'mul' || op === 'divide') && args.filter(a => realPart(a).kind === 'tensor').length > 1))
        throw INELIGIBLE;
      return broadcastResult(mergeShape(args.map(realPart)), ids =>
        complexOp(op, args.map(a => element(a, ids)), code), code);
    }
    if (args.some(a => realPart(a).kind !== 'scalar')) throw INELIGIBLE;
    const inputs = args.map(a => box(a, code)).join(',');
    if (complexResults.has(op)) return complexResult(`OPS.${op}(${inputs})`, code);
    if (['abs', 'abs2', 'iszero', 'isfinite', 'isinf', 'isnan'].includes(op))
      return scalar(`ARITH.${op}(${inputs})`, undefined, BOOLEAN_OPS.has(op));
    if (!['identity', 'pos', 'neg', 'add', 'sub', 'mul', 'divide', 'pow', 'exp', 'log',
      'sqrt', 'sin', 'cos', 'tan', 'sinh', 'cosh', 'tanh', 'conj'].includes(op)) throw INELIGIBLE;
    return complexResult(`ARITH.${op}(${inputs})`, code);
  }
  /** Keep scalar domain checks and operation order in the existing primitives. */
  function pointwise(op: string, args: NumericRef[], code: Code): NumericRef {
    if (complexResults.has(op) || args.some(a => a.kind === 'complex')) return complexOp(op, args, code);
    if (args.every((a) => a.kind === 'scalar')) {
      if (args.every((a) => a.c !== undefined))
        return constant(primitives[op](...args.map((a) => a.c)));
      return scalar(math._scalarSource(op, args.map(expr), 'OPS'),
        undefined, BOOLEAN_OPS.has(op));
    }
    const shape = mergeShape(args);
    const out = alloc(shape);
    const level = args.find((a) => a.kind === 'tensor');
    if (!level) throw INELIGIBLE;
    out.levels = level.levels;
    each(
      shape,
      (ids) =>
        code.push(
          `${read(out, ids)}=${math._scalarSource(
            op,
            args.map((a) => expr(element(a, ids))),
            'OPS',
          )};`,
        ),
      code,
    );
    return out;
  }
  // The emit callback runs once to generate the loop. Each component gets a
  // separate span in scratch, just like a complex Value's data and im buffers.
  function broadcastResult(shape: number[], emit: (ids: string[]) => NumericRef, code: Code): NumericRef {
    let result!: NumericRef;
    each(shape, ids => {
      const store = (item: NumericRef): TensorRef => {
        if (item.kind === 'scalar') {
          const out = alloc(shape);
          code.push(`${read(out, ids)}=${item.e};`);
          return out;
        }
        if (item.kind !== 'tensor') throw INELIGIBLE;
        const out = alloc([...shape, ...item.shape]);
        out.levels = [shape.length, ...item.levels];
        each(item.shape, cell => code.push(
          `${read(out, [...ids, ...cell])}=${read(item, cell)};`,
        ), code);
        return out;
      };
      const item = emit(ids);
      result = item.kind === 'complex' ? parts(item, store) : store(item);
    }, code);
    return result;
  }
  /** §03 vector construction keeps nested vectors distinct from matrices. */
  function stack(args: NumericRef[], code: Code): TensorRef {
    if (
      args.length &&
      args.every((a) => a.kind === 'scalar' && a.c !== undefined)
    )
      return array(constant(args.map((a) => literal(a))));
    if (!args.length) return { ...alloc([0]), levels: [1] };
    if (args.every((a) => a.kind === 'scalar')) {
      const result = alloc([args.length]);
      args.forEach((a, i) => code.push(`${read(result, [i])}=${a.e};`));
      return result;
    }
    const tensors = args.map(array),
      first = tensors[0];
    if (!tensors.every((a) => String(a.shape) === String(first.shape)))
      throw INELIGIBLE;
    const result = alloc([args.length, ...first.shape]);
    result.levels = [1, ...first.levels];
    tensors.forEach((a, i) =>
      each(
        a.shape,
        (ids) => code.push(`${read(result, [i, ...ids])}=${read(a, ids)};`),
        code,
      ),
    );
    return result;
  }
  /** §07: prove bounds once for fixed selector arrays. Unproven indices
   * still use the corresponding conversion and diagnostic at evaluation. */
  function selectorIndex(
    selector: TensorRef, ids: string[], length: number, zero: boolean, check: 'INDEX' | 'SCATTER',
  ): string {
    const value = read(selector, ids), base = zero ? 0 : 1;
    if (selector.c?.every(x => (x | 0) === x && x >= base && x - base < length))
      return `((${value}|0)-${base})`;
    return `${check}(${value},${length},${zero})`;
  }
  /** §07 selection keeps strided views; one gather is materialized in order. */
  function slice(
    v: NumericRef,
    selectors: NumericRef[],
    ctx: Context,
    code: Code,
    zero = false,
  ): NumericRef {
    if (v.kind === 'complex') return parts(v, p => slice(p, selectors, ctx, code, zero));
    if (
      v.kind === 'tuple' &&
      selectors.length === 1 &&
      literal(selectors[0]) !== undefined
    ) {
      const item = v.items[literal(selectors[0]) - (zero ? 0 : 1)];
      if (!item) throw INELIGIBLE;
      return item;
    }
    if (
      v.kind === 'record' &&
      v.rows !== undefined &&
      selectors.length === 1 &&
      selectors[0].kind === 'scalar'
    ) {
      const index = material(
        scalar(`INDEX(${expr(selectors[0])},${v.rows},${zero},true)`),
        code,
      );
      return {
        kind: 'record',
        fields: new Map(
          [...v.fields].map(([key, column]) => [
            key,
            column.kind === 'scalar'
              ? column
              : slice(column, [index], ctx, code, true),
          ]),
        ),
      };
    }
    if (v.kind === 'record' && selectors.length === 1) {
      const key = literal(selectors[0]);
      if (v.fields.has(key)) return entry(v.fields, key);
      throw INELIGIBLE;
    }
    if (v.kind === 'tensor' && v.c && v.shape.length === 1 && selectors.length === 1) {
      // Preserve a fixed dimension selected from a shape vector, e.g. sizeof(X)[2].
      const index = literal(selectors[0]);
      const at = index - (zero ? 0 : 1);
      if (Number.isInteger(index) && at >= 0 && at < v.shape[0])
        return constant(v.c[at]);
    }
    if (v.kind !== 'tensor' || selectors.length > v.shape.length)
      throw INELIGIBLE;
    const offset = [v.offset];
    let localOffset = v.localOffset;
    const shape: number[] = [];
    const str: number[] = [];
    let gather = null;
    for (let i = 0; i < v.shape.length; i++) {
      const s = selectors[i];
      if (!s || s.kind === 'all') {
        shape.push(v.shape[i]);
        str.push(v.strides[i]);
        continue;
      }
      if (s.kind === 'only') {
        if (v.shape[i] !== 1) throw INELIGIBLE;
        continue;
      }
      if (s.kind === 'axis') {
        offset.push(`(${s.e})*${v.strides[i]}`);
        localOffset = true;
        continue;
      }
      if (s.kind === 'tensor') {
        if (gather) throw INELIGIBLE;
        gather = {
          selector: s,
          position: shape.length,
          stride: v.strides[i],
          length: v.shape[i],
        };
        shape.push(...s.shape);
        str.push(...s.shape.map(() => 0));
        continue;
      }
      const fixed = s.kind === 'scalar' && typeof s.c === 'number'
        ? (s.c | 0) - (zero ? 0 : 1) : -1;
      if (fixed >= 0 && fixed < v.shape[i]) {
        offset.push(String(fixed * v.strides[i]));
      } else {
        offset.push(`INDEX(${expr(s)},${v.shape[i]},${zero})*${v.strides[i]}`);
      }
      if (s.kind !== 'scalar' || s.c === undefined) localOffset = true;
    }
    const result = {
      ...v,
      offset: offset.join('+'),
      shape,
      strides: str,
      levels: [shape.length],
      transposed: v.shape.length === 1 && v.transposed,
      localOffset,
      c: undefined,
    };
    if (!shape.length) return scalar(read(result, []));
    if (gather) {
      const out = alloc(shape);
      each(
        shape,
        (ids) => {
          const ix = selectorIndex(
            gather.selector,
            ids.slice(gather.position, gather.position + gather.selector.shape.length),
            gather.length, zero, 'INDEX',
          );
          code.push(
            `${read(out, ids)}=${v.source}[${result.offset}+${ix}*${gather.stride}${ids.map((x, i) => `+(${x})*${str[i]}`).join('')}];`,
          );
        },
        code,
      );
      return out;
    }
    // Removing the first axis of a nested vector exposes its inner levels.
    const removed = selectors.filter(
      (s) => s && s.kind !== 'all' && s.kind !== 'tensor',
    ).length;
    if (removed && v.levels[0] === removed && v.levels.length > 1)
      result.levels = v.levels.slice(1);
    return result;
  }
  /**
   * Bindings can land in different generated functions. Spill only values
   * that depend on this function's locals; static tensor views keep their
   * descriptor and workspace. This also handles nested record/tuple fields.
   */
  function exportRegisters(v: NumericRef, code: Code): NumericRef {
    if (v.kind === 'complex') return parts(v, p => exportRegisters(p, code));
    if (v.kind === 'scalar' && v.c === undefined) {
      const t = alloc([1]);
      code.push(`${read(t, ['0'])}=${v.e};`);
      return scalar(read(t, ['0']), undefined, v.boolean);
    }
    if (v.kind === 'tensor' && v.localOffset) return material(v, code);
    if (v.kind === 'record')
      return {
        ...v,
        fields: new Map([...v.fields].map(([k, x]) =>
          [k, exportRegisters(x, code)])),
      };
    if (v.kind === 'tuple')
      return { ...v, items: v.items.map(x => exportRegisters(x, code)) };
    return v;
  }
  /** Source AD names exp.(x .- maximum(x)) for the logsumexp pullback.
   * Only a shared global input can safely cross a branch or callback. */
  function shiftedInput(ir: any): string | undefined {
    if (math.scalarBroadcastOp(ir) !== 'exp') return;
    const shifted = ir.args[1];
    if (math.scalarBroadcastOp(shifted) !== 'sub') return;
    const [, x, peak] = shifted.args;
    if (x.kind === 'ref' && x.ns === 'self' && peak.op === 'maximum' && !peak.target &&
        !peak.kwargs && peak.args.length === 1 && key(x) === key(peak.args[0]))
      return x.name;
  }

  /** Count uses in this query only. A gradient can need an intermediate that
   * the score alone can fuse away. */
  const uses = new Map<string, number>();
  const shiftedWeights = new Map<string, string>();
  const weightSums = new Map<NumericRef, NumericRef>();
  const reachable = [expression];
  for (const root of reachable) {
    walkIR(root, (n: any) => {
      if (n.kind !== 'ref' || n.ns !== 'self') return;
      const count = uses.get(n.name) ?? 0;
      uses.set(n.name, count + 1);
      if (!count) {
        const dep = graph.bindings.get(n.name);
        if (dep?.phase === 'parametric') {
          reachable.push(dep.ir);
          const x = shiftedInput(dep.ir);
          if (x !== undefined) shiftedWeights.set(x, n.name);
        }
      }
    });
  }
  function inlineBroadcast(n: any) {
    const op = math.scalarBroadcastOp(n);
    return op !== null && !BOOLEAN_OPS.has(op);
  }
  /** Stay within pointwise chains. Leave periodic binding boundaries for
   * long generated chains so compilation and JIT frames stay small. */
  function joinBroadcasts(node: any, depth = 0): any {
    const reduction = !node.target && (node.op === 'sum' || isPrefix(node.op));
    if (depth >= 16 || (!reduction && !inlineBroadcast(node))) return node;
    const args = node.args.map((arg: any) => {
      if (arg.kind === 'ref' && arg.ns === 'self' && uses.get(arg.name) === 1) {
        const dep = graph.bindings.get(arg.name);
        if (dep?.phase === 'parametric' && inlineBroadcast(dep.ir)) return joinBroadcasts(dep.ir, depth + 1);
      }
      return joinBroadcasts(arg, depth + 1);
    });
    return args.some((a: any, i: number) => a !== node.args[i]) ? { ...node, args } : node;
  }
  /** Schedule shared globals once, outside callback/branch/scan bodies. */
  function binding(name: string): NumericRef {
    if (bindings.has(name)) return entry(bindings, name);
    if (graph.fixedValues.has(name)) {
      const v = constant(graph.fixedValues.get(name));
      bindings.set(name, v);
      return v;
    }
    if (activeBindings.has(name)) throw INELIGIBLE;
    const b = graph.bindings.get(name);
    if (!b) {
      if (sampler.isKnownDistribution(name)) return constant(name);
      throw INELIGIBLE;
    }
    activeBindings.add(name);
    const ir = joinBroadcasts(b.ir);
    for (const dep of collectSelfRefs(ir))
      if (dep !== name && graph.bindings.has(dep)) binding(dep);
    const block: Code = [];
    const v = exportRegisters(compile(ir, new Map(), block, new Map()), block);
    if (block.length) segments.push(block);
    bindings.set(name, v);
    activeBindings.delete(name);
    return v;
  }
  bindings.set(input, tensor([dimension], 'q', 0));
  if (direction) {
    const type = graph.bindings.get(direction)?.inferredType;
    if (type?.kind === 'scalar' && type.prim === 'real') bindings.set(direction, scalar('direction'));
    else if (type?.kind === 'array' && type.shape.length === 1 && Number.isInteger(type.shape[0]) &&
        type.elem?.prim === 'real') bindings.set(direction, tensor(type.shape, 'direction', 0));
    else throw INELIGIBLE;
  }
  /** Resolve §09 scalar members by descriptor so user bindings still shadow. */
  function standardPrimitive(head: any, projection?: 'real' | 'imag'): string | null {
    const descriptor = standardModuleBinding(
      { kind: 'call', target: head },
      graph.bindings,
      'ir',
    );
    const signature = descriptor?.sig;
    if (
      descriptor?.kind !== 'function' ||
      typeof descriptor.impl !== 'function' ||
      signature?.result?.kind !== 'scalar' ||
      (projection ? signature.result.prim !== 'complex' : !['complex', 'real'].includes(signature.result.prim)) ||
      !signature.inputs.every(
        (p: any) =>
          p.type?.kind === 'scalar' &&
          ['real', 'integer'].includes(p.type.prim),
      )
    )
      return null;
    let name = members.get(descriptor.impl);
    if (!name) {
      name = '_standard' + members.size;
      members.set(descriptor.impl, name);
      primitives[name] = descriptor.impl;
      if (signature.result.prim === 'complex') complexResults.add(name);
      primitiveArity[name] = signature.inputs.length;
    }
    if (!projection) return name;
    const projected = name + projection;
    const part = projection === 'real' ? 're' : 'im';
    primitives[projected] ??= (...args) => descriptor.impl(...args)[part];
    return projected;
  }
  /** Fuse real and imaginary projections for complex-valued standard functions.
   * Only the projected result enters numeric storage. In particular, the
   * scaled Bessel functions in concentration derivatives need no complex array. */
  function complexProjection(op: string, args: any[]) {
    const broadcast = op === 'broadcast';
    const fn = args[0];
    const projection = broadcast ? fn?.body?.op : op;
    if (projection !== 'real' && projection !== 'imag') return null;
    if (broadcast) {
      if (args.length !== 2 || fn?.op !== 'functionof' || fn.params.length !== 1 ||
          fn.body.target || fn.body.args[0]?.ns !== '%local' ||
          fn.body.args[0].name !== fn.params[0]) return null;
    } else if (args.length !== 1) return null;
    const inner = args[broadcast ? 1 : 0];
    if (inner?.kind !== 'call' || inner.kwargs) return null;
    if (broadcast && (inner.op !== 'broadcast' || inner.target)) return null;
    const head = broadcast ? inner.args[0] : inner.target;
    if (!head || (broadcast && head.kind !== 'ref')) return null;
    const name = standardPrimitive(head, projection);
    return name && { name, inputs: broadcast ? inner.args.slice(1) : inner.args };
  }
  // Use the ordinary §09 kernels once per call. Only fixed result axes can
  // cross a numeric program segment. No trial evaluation at a made-up point.
  function standardCall(member: any, args: NumericRef[], code: Code): NumericRef {
    const { descriptor, module, name } = member;
    const { sig, impl } = descriptor;
    if (descriptor.kind !== 'function' || typeof impl !== 'function' ||
        sig?.inputs?.length !== args.length || args.some(a => a.kind === 'complex' && !sig.rhsResult) ||
        args.map(realPart).some(a => a.kind === 'tensor' && a.levels.length > 1)) throw INELIGIBLE;
    const inputs = args.map(a => box(a, code));
    const call = `K[${objects.push(impl) - 1}](${inputs.join(',')})`;
    if (sig.result.kind === 'scalar' && ['real', 'integer'].includes(sig.result.prim))
      return scalar(call);
    const result = tmp();
    code.push(`const ${result}=${call};`);
    const value = (shape: number[], field = '', complex = false): NumericRef => {
      const source = field ? result + '.' + field : result;
      return kernelTensor(source, shape, complex);
    };
    const fields = (values: Record<string, NumericRef>): RecordRef =>
      ({ kind: 'record', fields: new Map(Object.entries(values)) });
    if (module === 'splines') {
      const index = (key: string) => args[sig.inputs.findIndex((i: any) => i.name === key)];
      const size = name.startsWith('thinplate_') ? array(index('centers')).shape[0] + 2
        : array(index('knots')).shape[0] - literal(index('degree')) - 1;
      if (!Number.isInteger(size) || size < 1) throw INELIGIBLE;
      return value(sig.result.rank === 1 ? [size] : [size, size]);
    }
    if (module !== 'ext-linear-algebra') throw INELIGIBLE;
    if (sig.rhsResult) {
      const [left, rhs] = args;
      const shape = array(realPart(rhs)).shape.slice();
      if (sig.rhsResult.rowsFrom) shape[0] = array(realPart(left)).shape[sig.rhsResult.axis];
      const complex = left.kind === 'record'
        ? ['L', 'U'].some(k => left.fields.get(k)?.kind === 'complex')
        : left.kind === 'complex';
      return value(shape, '', complex || rhs.kind === 'complex');
    }
    const matrix = array(args[0]);
    if (matrix.shape.length !== 2) throw INELIGIBLE;
    const [m, n] = matrix.shape;
    switch (name) {
      case 'matexp': return value([m, n]);
      case 'pinv': return value([n, m]);
      case 'eigvalsh': return value([n]);
      case 'kron': {
        const b = array(args[1]);
        if (b.shape.length !== 2) throw INELIGIBLE;
        return value([m * b.shape[0], n * b.shape[1]]);
      }
      case 'lu': return fields({ P: value([n, n], 'P'), L: value([n, n], 'L'), U: value([n, n], 'U') });
      case 'eigh':
      case 'eigen':
        return fields({ values: value([n], 'values', name === 'eigen'),
          vectors: value([n, n], 'vectors', name === 'eigen') });
      case 'svd': {
        const k = Math.min(m, n);
        return fields({ U: value([m, k], 'U'), S: value([k], 'S'), V: value([n, k], 'V') });
      }
      default: throw INELIGIBLE;
    }
  }
  /** Inline ordinary callables; captured first-class functions stay generic. */
  function compileFn(head: any, ctx: Context): { params: string[]; body: any } {
    if (head.kind === 'call' && head.op === 'functionof')
      return { params: head.params, body: head.body };
    if (head.kind === 'ref') {
      if (head.ns === '%local') throw INELIGIBLE;
      const standard = standardPrimitive(head);
      if (standard) return compileFn({ kind: 'ref', name: standard }, ctx);
      const b = graph.bindings.get(head.name);
      if (b?.ir?.op === 'functionof')
        return { params: b.ir.params, body: b.ir.body };
      if (primitives[head.name] || head.name === 'builtin_logdensityof') {
        const params = Array.from(
          {
            length:
              head.name === 'builtin_logdensityof'
                ? 3
                : (primitiveArity[head.name] ?? primitives[head.name].length),
          },
          (_, i) => 'arg' + i,
        );
        return {
          params,
          body: {
            kind: 'call',
            op: head.name,
            args: params.map((name) => ({ kind: 'ref', name, ns: '%local' })),
          },
        };
      }
    }
    throw INELIGIBLE;
  }
  /** Each call gets a fresh local memo; recursive bodies decline compilation. */
  function apply(
    fn: { params: string[]; body: any },
    args: NumericRef[],
    ctx: Context,
    code: Code,
  ): NumericRef {
    if (fn.params.length !== args.length || activeBodies.has(fn.body))
      throw INELIGIBLE;
    activeBodies.add(fn.body);
    const local = new Map(ctx);
    fn.params.forEach((p, i) => local.set(p, args[i]));
    try {
      const body: Code = [];
      let result = compile(fn.body, local, body, new Map());
      // Keep large callbacks in their own stack frame, including inside a loop.
      if (body.reduce((n, line) => n + line.length + 1, 0) > FUNCTION_BYTES) {
        result = exportRegisters(result, body);
        code.push('(()=>{', body.join('\n'), '})();');
      } else {
        for (const line of body) code.push(line);
      }
      return result;
    } finally {
      activeBodies.delete(fn.body);
    }
  }
  function axisVector(node: any, axis: string) {
    return node?.kind === 'call' && !node.target && ['get', 'get0'].includes(node.op) &&
      node.args?.length === 2 && node.args[1]?.kind === 'axis' &&
      node.args[1].name === axis ? node.args[0] : null;
  }

  /** Count matching thresholds by binary search on a sorted axis. A
   * fitted calibration can change the order between evaluations. */
  function thresholdCount(
    body: any, outAxes: string[], reduceAxes: string[], memo: Memo, code: Code,
  ): TensorRef | null {
    if (outAxes.length !== 1 || reduceAxes.length !== 1 ||
        body?.kind !== 'call' || body.target || body.args?.length !== 2 ||
        !['lt', 'le', 'gt', 'ge'].includes(body.op)) return null;
    const reverse = !!axisVector(body.args[1], reduceAxes[0]);
    const edges = axisVector(body.args[reverse ? 1 : 0], reduceAxes[0]);
    const points = axisVector(body.args[reverse ? 0 : 1], outAxes[0]);
    if (!edges || !points) return null;
    const grid = memo.get(key(edges)), values = memo.get(key(points));
    if (grid?.kind !== 'tensor' || grid.shape.length !== 1 ||
        values?.kind !== 'tensor' || values.shape.length !== 1) return null;
    const n = grid.shape[0], fixed = grid.c?.length === n ? grid.c : undefined;
    if (fixed && !fixed.every((x, i, a) => !Number.isNaN(x) && (!i || a[i - 1] <= x))) return null;
    const sorted = tmp();
    if (!fixed) {
      code.push(`let ${sorted}=true;`,
        `for(let j=0,prev=-Infinity;j<${n};j++){const edge=${read(grid, ['j'])};`,
        `if(!(prev<=edge)){${sorted}=false;break;}prev=edge;}`);
    }
    const descending = reverse !== (body.op === 'gt' || body.op === 'ge');
    const compare = (descending ? '>' : '<') + (body.op.endsWith('e') ? '=' : '');
    const result = alloc(values.shape);
    each(values.shape, ids => {
      const mid = descending ? `${n - 1}-mid` : 'mid';
      code.push(`const x=${read(values, ids)};`);
      if (!fixed) {
        code.push(`if(!${sorted}){let count=0;`,
          `for(let j=0;j<${n};j++)if(${read(grid, ['j'])}${compare}x)count++;`,
          `${read(result, ids)}=count;continue;}`);
      }
      code.push(`let lo=0,hi=${n};`,
        'while(lo<hi){const mid=lo+((hi-lo)>>>1);',
        `if(${read(grid, [mid])}${compare}x)lo=mid+1;else hi=mid;}`,
        `${read(result, ids)}=lo;`);
    }, code);
    return result;
  }

  /**
   * §04 aggregate: sum_j ifelse(positions[i] == indices[j], updates[j], 0).
   * A fixed contiguous position vector makes this a vector scatter-add. Keep
   * updates in their original j order, and test the selector itself rather
   * than using get's integer coercion: fractional/out-of-range cells never
   * matched the original equality. Other bodies retain the ordinary loops.
   */
  function indexSum(
    body: any, outAxes: string[], reduceAxes: string[], memo: Memo, code: Code,
  ): TensorRef | null {
    if (outAxes.length !== 1 || reduceAxes.length !== 1 ||
        body?.kind !== 'call' || body.target || body.op !== 'ifelse' || body.args?.length !== 3)
      return null;
    const [mask, update, zero] = body.args;
    if (zero?.kind !== 'lit' || zero.value !== 0 || Object.is(zero.value, -0) ||
        mask?.kind !== 'call' || mask.target || mask.op !== 'equal' || mask.args?.length !== 2)
      return null;
    let positionsNode = axisVector(mask.args[0], outAxes[0]);
    let indicesNode = axisVector(mask.args[1], reduceAxes[0]);
    if (!positionsNode || !indicesNode) {
      positionsNode = axisVector(mask.args[1], outAxes[0]);
      indicesNode = axisVector(mask.args[0], reduceAxes[0]);
    }
    const updatesNode = axisVector(update, reduceAxes[0]);
    if (!positionsNode || !indicesNode || !updatesNode) return null;
    // Axis discovery has already compiled these containers outside the loops.
    // Inspect its descriptors without emitting work on a failed recognition.
    const positions = memo.get(key(positionsNode)), indices = memo.get(key(indicesNode)),
      updates = memo.get(key(updatesNode));
    if (positions?.kind !== 'tensor' || indices?.kind !== 'tensor' ||
        updates?.kind !== 'tensor' || positions.shape.length !== 1 ||
        indices.shape.length !== 1 || updates.shape.length !== 1 ||
        indices.shape[0] !== updates.shape[0] || !positions.c?.length)
      return null;
    const base = positions.c[0];
    if ((base !== 0 && base !== 1) ||
        !positions.c.every((x, i) => x === i + base)) return null;
    const result = alloc(positions.shape), j = tmp(), selector = tmp(), row = tmp();
    each(result.shape, ids => code.push(`${read(result, ids)}=0;`), code);
    code.push(
      `for(let ${j}=0;${j}<${indices.shape[0]};${j}++){`,
      `const ${selector}=${read(indices, [j])};const ${row}=${selector}-${base};`,
      `if(Number.isInteger(${selector})&&${row}>=0&&${row}<${result.shape[0]}){`,
      `${read(result, [row])}+=${read(updates, [j])};}}`,
    );
    return result;
  }

  /** Read a strided column reduction in contiguous rows. Each destination
   * retains the same §04 reduction order, including for nonfinite cells. */
  function columnSum(
    body: any, outAxes: string[], reduceAxes: string[], memo: Memo, code: Code,
  ): TensorRef | null {
    if (outAxes.length !== 1 || reduceAxes.length !== 1 ||
        body?.kind !== 'call' || body.target || !['get', 'get0'].includes(body.op) ||
        body.args?.length !== 3)
      return null;
    const [container, row, col] = body.args;
    if (row.kind !== 'axis' || row.name !== reduceAxes[0] ||
        col.kind !== 'axis' || col.name !== outAxes[0])
      return null;
    const matrix = memo.get(key(container));
    if (matrix?.kind !== 'tensor' || matrix.shape.length !== 2 ||
        matrix.strides[1] !== 1 || matrix.strides[0] <= 1)
      return null;
    const [rows, cols] = matrix.shape;
    const result = alloc([cols]);
    each(result.shape, ids => code.push(`${read(result, ids)}=0;`), code);
    each([rows, cols], ids => code.push(`${read(result, [ids[1]])}+=${read(matrix, ids)};`), code);
    return result;
  }
  function compileScan(
    args: any[], ctx: Context, code: Code, memo: Memo, selection?: { index: number; zero: boolean },
  ): NumericRef {
    const f = compileFn(args[0], ctx),
      initial = compile(args[1], ctx, code, memo),
      sequence = compile(args[2], ctx, code, memo),
      params = args.slice(3).map((a) => compile(a, ctx, code, memo));
    const rows = sequence.kind === 'record' ? sequence.rows
      : sequence.kind === 'tensor' && sequence.shape.length === 1 ? sequence.shape[0] : undefined;
    if (rows === undefined) throw INELIGIBLE;
    const N = rows, carry = material(initial, code), time = tmp();
    function history(v: NumericRef): NumericRef {
      if (v.kind === 'scalar') return alloc([N]);
      if (v.kind === 'tensor') {
        const h = alloc([N, ...v.shape]);
        h.levels = [1, ...v.levels];
        return h;
      }
      if (v.kind === 'record')
        return {
          kind: 'record',
          rows: N,
          fields: new Map([...v.fields].map(([k, x]) => [k, history(x)])),
        };
      throw INELIGIBLE;
    }
    const terminal = selection && N > 0 && selection.index === N - (selection.zero ? 1 : 0);
    const out = terminal ? carry : history(carry);
    code.push(`for(let ${time}=0;${time}<${N};${time}++){`);
    const item = sequence.kind === 'record'
      ? broadcastElement(sequence, [time], ctx, code)
      : scalar(read(sequence, [time]));
    const values = [carry, item, ...params];
    let step = f;
    if (terminal && f.body.op === 'ifelse' && !mayCheck(f.body, resolveFn)) {
      const [condition, yes, no] = f.body.args;
      const isCarry = (branch: any) => branch.kind === 'ref' &&
        branch.ns === '%local' && branch.name === f.params[0];
      if (isCarry(yes) || isCarry(no)) {
        let readsItem = false;
        walkIR(condition, (n: any) => {
          if (n.kind === 'ref' && n.name === f.params[1]) readsItem = true;
        });
        // A fixed carry keeps this guard true on every remaining iteration.
        if (!readsItem) {
          const guard = apply({ ...f, body: condition }, values, ctx, code);
          code.push(`if(${isCarry(yes) ? '' : '!'}${expr(guard)})break;`);
          step = { ...f, body: isCarry(yes) ? no : yes };
        }
      }
    }
    const next = apply(step, values, ctx, code);
    const safe = material(next, code);
    copy(carry, safe, code);
    function save(h: NumericRef, v: NumericRef): void {
      if (v.kind === 'scalar') code.push(`${read(h, [time])}=${v.e};`);
      else if (v.kind === 'tensor')
        each(
          v.shape,
          (ids) => code.push(`${read(h, [time, ...ids])}=${read(v, ids)};`),
          code,
        );
      else if (v.kind === 'record')
        for (const [k, x] of v.fields) save(entry(record(h).fields, k), x);
      else throw INELIGIBLE;
    }
    if (!terminal) save(out, carry);
    code.push('}');
    return selection && !terminal
      ? slice(out, [constant(selection.index)], ctx, code, selection.zero)
      : out;
  }
  /** The inference emitter broadcasts a scalar density over its parameter
   * fields and observations. Only direct arguments are invariant candidates. */
  function densityBroadcast(
    { params, body }: { params: string[]; body: any }, values: NumericRef[], shape: number[], code: Code,
    sum = false,
  ): TensorRef | ScalarRef | null {
    if (body.op !== 'builtin_logdensityof' || body.target || body.kwargs || body.args.length !== 3 ||
        params.length !== values.length ||
        !shape.length || prod(shape) < 2) return null;
    const arg = (node: any) => node.kind === 'ref' && node.ns === '%local'
      ? values[params.indexOf(node.name)] : node.kind === 'lit' ? constant(node.value) : undefined;
    const [kernel, record, point] = body.args;
    const distribution = kernel.kind === 'ref' && kernel.ns !== '%local' ? binding(kernel.name) : arg(kernel);
    const name = distribution && literal(distribution);
    if (typeof name !== 'string' || name === 'Uniform' || !sampler.isKnownDistribution(name)) return null;
    const dist = sampler._internal.REGISTRY[name];
    const x = arg(point);
    if (!x || (x.kind !== 'scalar' && (x.kind !== 'tensor' || x.levels.length !== 1))) return null;
    const input = arg(record);
    const fields = record.op === 'record' && !record.target
      ? new Map(record.fields.map((f: any) => [f.name, arg(f.value)]))
      : input?.kind === 'record' ? input.fields : null;
    if (!fields || fields.size !== dist.params.length) return null;
    const args = dist.params.map((key: string) => fields.get(key));
    if (sum) {
      // §08: reduce observations in row-major order. An iid scale is
      // a singleton array, so it shares the normalizer just like a scalar.
      if (name !== 'Normal' || !getOptimization('density.sharedParameters') ||
          !args.every((a: NumericRef) => a?.kind === 'scalar' || (a?.kind === 'tensor' && a.levels.length === 1)))
        return null;
      const out = scalar(tmp()), i = objects.push(dist.logpdfFn) - 1;
      const normalizer = `K[${objects.push(dist.normalLogConstant) - 1}]`;
      const scale = args[1];
      const shared = scale.kind === 'scalar' || prod(scale.shape) === 1 ? tmp() : null;
      code.push(`let ${out.e}=0;`);
      if (shared) code.push(`const ${shared}=${normalizer}(${expr(element(scale, shape.map(() => '0')))});`);
      each(shape, ids => {
        const y = expr(element(x, ids)), mu = expr(element(args[0], ids)), sigma = expr(element(args[1], ids));
        const d = tmp(), s = tmp(), z = tmp(), c = shared ?? `${normalizer}(${s})`;
        // Match normalScore's multiplication order. On overflow the
        // registry divides the operands separately before subtraction.
        code.push(`const ${d}=${y}-${mu},${s}=${sigma},${z}=${d}/${s};`,
          `${out.e}+=Number.isFinite(${d})&&${s}>0&&Number.isFinite(${s})`,
          `?${c}-(0.5*${z})*${z}:K[${i}](+${y},${mu},${s});`);
      }, code);
      return out;
    }
    if (name === 'Binomial' && shape.length === 1 && args[1]?.kind === 'scalar' &&
        (args[0]?.kind === 'scalar' || (args[0]?.kind === 'tensor' && args[0].levels.length === 1)) &&
        getOptimization('density.binomialCoefficients')) {
      const fill = fixedBinomialScores(shape[0], args[0].c, x.c, dist.logpdfFn);
      if (fill) {
        const out = alloc(shape);
        code.push(`K[${objects.push(fill) - 1}](W,${out.offset},${expr(args[1])});`);
        return out;
      }
    }
    const sharedScale = name === 'Normal' && args[0]?.kind === 'tensor' && args[0].levels.length === 1 &&
      args[1]?.kind === 'scalar';
    if (!dist.logpdfFn?.factory || !getOptimization('density.sharedParameters')) return null;
    if (!sharedScale && !args.every((p: NumericRef) => p?.kind === 'scalar')) return null;
    const out = alloc(shape), score = tmp(), i = objects.push(dist.logpdfFn) - 1;
    const parameters = sharedScale ? `0,${expr(args[1])}` : args.map(expr).join(',');
    const prepared = `(${score}??=K[${i}].factory(${parameters}))`;
    code.push(`let ${score};`);
    each(shape, ids => {
      // The registry handles infinite observations before checking parameters.
      // Delay preparation until the first observation that needs them.
      const y = tmp();
      code.push(`const ${y}=+(${expr(element(x, ids))});`);
      if (sharedScale) {
        // §08 Normal: a finite residual can share a zero-mean density.
        // On overflow, the registry scales x and mu separately.
        const mu = expr(element(args[0], ids)), delta = tmp();
        code.push(`const ${delta}=${y}-${mu};`,
          `${read(out, ids)}=Number.isFinite(${delta})?${prepared}(${delta}):K[${i}](${y},${mu},${expr(args[1])});`);
      } else code.push(`${read(out, ids)}=Math.abs(${y})===Infinity?-Infinity:${prepared}(${y});`);
    }, code);
    return out;
  }
  function broadcastShape(values: NumericRef[]) {
    return mergeShape(values.map(realPart).map(v => v.kind === 'tensor'
      ? { ...v, shape: v.shape.slice(0, v.levels[0]) } : v));
  }
  function isPrefix(op: string): op is 'cumsum' | 'cumprod' {
    return op === 'cumsum' || op === 'cumprod';
  }
  /** Keep the carry in a scalar. Read each cell once in index order,
   * whether it comes from a stored vector or a pointwise expression. */
  function prefix(op: 'cumsum' | 'cumprod', shape: number[], cell: (ids: string[]) => string, code: Code) {
    if (shape.length !== 1) throw INELIGIBLE;
    const out = alloc(shape), carry = tmp(), sum = op === 'cumsum';
    code.push(`let ${carry}=${sum ? 0 : 1};`);
    each(shape, ids => {
      code.push(`${read(out, ids)}=${carry}${sum ? '+=' : '*='}${cell(ids)};`);
    }, code);
    return out;
  }
  /** Fuse scalar broadcasts on the same grid. Nested arrays and expanding
   * axes keep their own loops. */
  function fusedBroadcast(
    node: any, ctx: Context, code: Code, memo: Memo, reduction?: 'sum' | 'cumsum' | 'cumprod',
  ): NumericRef | null {
    const sum = reduction === 'sum';
    if (!inlineBroadcast(node)) {
      if (!sum || node.op !== 'broadcast' || node.target || node.kwargs || memo.has(key(node))) return null;
      const f = compileFn(node.args[0], ctx);
      if (f.body.op !== 'builtin_logdensityof') return null;
      const values = node.args.slice(1).map((a: any) => compile(a, ctx, code, memo));
      return densityBroadcast(f, values, broadcastShape(values), code, true);
    }
    if (memo.has(key(node)) || (!reduction && !node.args.slice(1).some(inlineBroadcast)))
      return null;
    const inputs = new Map<number, NumericRef>();
    const gather = (n: any): boolean => {
      const id = key(n);
      if (!memo.has(id) && inlineBroadcast(n) && n.args.slice(1).map(gather).some(Boolean)) return true;
      // Scalar-only subexpressions belong outside the loop.
      const input = compile(n, ctx, code, memo);
      inputs.set(id, input);
      return input.kind !== 'scalar';
    };
    if (!node.args.slice(1).map(gather).some(Boolean)) return null;
    const values = [...inputs.values()];
    const grid = values.find(v => v.kind === 'tensor');
    if (!grid || !values.every(v => v.kind === 'scalar' ||
        (v.kind === 'tensor' && v.levels.length === 1 && String(v.shape) === String(grid.shape)))) return null;
    const mapped = (ids: string[]) => {
      const cells = new Map<number, NumericRef>();
      const cell = (n: any): NumericRef => {
        const id = key(n);
        if (!cells.has(id)) {
          const input = inputs.get(id);
          const value = input ? element(input, ids)
            : apply(compileFn(n.args[0], ctx), n.args.slice(1).map(cell), ctx, code);
          // A materialized Boolean array exposes numeric cells to the next
          // loop. Use the same representation for scalar alternatives.
          cells.set(id, value.kind === 'scalar' && value.boolean
            ? scalar(`+${expr(value)}`, value.c === undefined ? undefined : +value.c) : value);
        }
        return cells.get(id)!;
      };
      return expr(cell(node));
    };
    if (reduction && reduction !== 'sum') return prefix(reduction, grid.shape, mapped, code);
    // Accumulate in the same row-major order as a materialized sum.
    const out = sum ? scalar(tmp()) : alloc(grid.shape);
    if (out.kind === 'scalar') code.push(`let ${out.e}=0;`);
    each(grid.shape, ids => {
      code.push(`${read(out, ids)}${sum ? '+=' : '='}${mapped(ids)};`);
    }, code);
    return out;
  }
  /** Lower one expression in its lexical scope, preserving lazy branch work. */
  function compile(
    node: any,
    ctx: Context,
    code: Code,
    memo: Memo,
  ): NumericRef {
    const id = key(node);
    const cached = memo.get(id);
    if (cached) return cached;
    let out: NumericRef;
    if (node.kind === 'lit') out = constant(node.value);
    else if (node.kind === 'ref')
      out = node.ns === '%local' ? entry(ctx, node.name) : binding(node.name);
    else if (node.kind === 'axis') {
      out = entry(ctx, '.' + node.name);
    } else if (node.kind === 'const') {
      if (node.name === 'all') out = { kind: 'all' };
      else if (node.name === 'only') out = { kind: 'only' };
      else if (['pi', 'e', 'inf', '-inf', 'unitinterval'].includes(node.name))
        out = constant(sampler._internal.resolveConst(node.name));
      else if (['reals', 'posreals', 'nonnegreals', 'integers'].includes(node.name))
        out = { kind: 'object', e: JSON.stringify(node.name), c: node.name };
      else throw INELIGIBLE;
    } else if (node.kind === 'call') {
      const op: string = node.op;
      const args: any[] = node.args || [];
      if (
        node.kwargs &&
        Object.keys(node.kwargs).length &&
        !(op === 'broadcast' && args[0]?.name === 'record')
      )
        throw INELIGIBLE;
      const standard = node.target ? standardPrimitive(node.target) : null;
      const projection = !node.target && complexProjection(op, args);
      if (projection) {
        out = pointwise(projection.name,
          projection.inputs.map((a: any) => compile(a, ctx, code, memo)), code);
      } else if (standard) {
        out = pointwise(
          standard,
          args.map((a) => compile(a, ctx, code, memo)),
          code,
        );
      } else if (node.target) {
        const member = standardModuleMember(node, graph.bindings, 'ir');
        const inputs = args.map((a) => compile(a, ctx, code, memo));
        out = member ? standardCall(member, inputs, code)
          : apply(compileFn({ kind: 'ref', ...node.target }, ctx), inputs, ctx, code);
      } else if (op === 'let') {
        const { assigns, body } = letView(node).ir;
        const inner = new Map(ctx);
        for (const { name, value } of assigns) {
          inner.set(name, compile(value, inner, code, new Map()));
        }
        out = compile(body, inner, code, new Map());
      } else if (op === 'functionof') out = { kind: 'fn', node };
      else if (op === 'tuple')
        out = { kind: 'tuple', items: args.map(arg => compile(arg, ctx, code, memo)) };
      else if (op === 'record' || op === 'table') {
        if (
          !Array.isArray(node.fields) ||
          node.fields.some(
            (f: any) => f.name === '__proto__' || f.name === '__table__',
          )
        )
          throw INELIGIBLE;
        out = {
          kind: 'record',
          fields: new Map(
            node.fields.map((f: any) => [
              f.name,
              compile(f.value, ctx, code, memo),
            ]),
          ),
        };
        if (op === 'table') {
          // A column supplies one scalar or array per row. Preserve its row axis.
          if (args.length || !out.fields.size) throw INELIGIBLE;
          for (const column of out.fields.values()) {
            const v = array(column);
            if (v.levels[0] !== 1) throw INELIGIBLE;
            out.rows ??= v.shape[0];
            if (out.rows !== v.shape[0]) throw INELIGIBLE;
          }
        }
      } else if (op === 'get_field') {
        const r = compile(args[0], ctx, code, memo),
          k = args[1].value;
        out = entry(record(r).fields, k);
      } else if (op === 'in') {
        const point = compile(args[0], ctx, code, memo);
        out = membership(point, args[1], ctx, code, memo);
      } else if (op === 'checked') {
        // Keep the assertion as a statement, even for a constant value or
        // an operand of a short-circuiting Boolean expression.
        const condition = compile(args[1], ctx, code, memo);
        if (condition.kind !== 'scalar') throw INELIGIBLE;
        code.push(`OPS.assertChecked(${condition.e});`);
        out = compile(args[0], ctx, code, memo);
      } else if (op === 'ifelse') {
        const c = compile(args[0], ctx, code, memo);
        if (c.kind !== 'scalar') throw INELIGIBLE;
        if (c.c !== undefined) {
          const other = args[c.c ? 2 : 1];
          if (mayCheck(other, resolveFn)) compile(other, ctx, code, memo);
          out = compile(args[c.c ? 1 : 2], ctx, code, memo);
        } else {
          const yes: Code = [];
          const no: Code = [];
          const a = compile(args[1], ctx, mayCheck(args[1], resolveFn) ? code : yes, new Map(memo)),
            b = compile(args[2], ctx, mayCheck(args[2], resolveFn) ? code : no, new Map(memo));
          out = zerosLike(a);
          code.push(`if(${c.e}){`);
          for (const line of yes) code.push(line);
          copy(out, a, code);
          code.push('}else{');
          for (const line of no) code.push(line);
          copy(out, b, code);
          code.push('}');
        }
      } else if (op === 'get' || op === 'get0') {
        const [source, index] = args;
        const fixed = args.length === 2 && index.kind === 'lit' &&
          typeof index.value === 'number' && !source.target && !Object.keys(source.kwargs || {}).length;
        if (fixed && source.op === 'scan' && !memo.has(key(source))) {
          out = compileScan(source.args, ctx, code, memo, { index: index.value, zero: op === 'get0' });
        } else {
          out = slice(compile(source, ctx, code, memo),
            args.slice(1).map((a) => compile(a, ctx, code, memo)), ctx, code, op === 'get0');
        }
      } else if (op === 'vector')
        out = stack(
          args.map((a) => compile(a, ctx, code, memo)),
          code,
        );
      else if (op === 'broadcast' && args[0]?.name === 'record') {
        const fields = new Map(
          Object.entries(node.kwargs || {}).map(([k, n]) => [
            k,
            compile(n, ctx, code, memo),
          ]),
        );
        const shape = mergeShape([...fields.values()]);
        if (shape.length !== 1) throw INELIGIBLE;
        out = { kind: 'record', fields, rows: shape[0] };
      } else if (op === 'broadcast') {
        const fused = fusedBroadcast(node, ctx, code, memo);
        if (fused) {
          memo.set(id, fused);
          return fused;
        }
        const f = compileFn(args[0], ctx),
          values = args.slice(1).map((a) => compile(a, ctx, code, memo));
        const shape = broadcastShape(values);
        const density = densityBroadcast(f, values, shape, code);
        if (density) out = density;
        else if (!shape.length) out = apply(f, values, ctx, code);
        else out = broadcastResult(shape, ids =>
          apply(f, values.map(v => broadcastElement(v, ids, ctx, code)), ctx, code), code);
      } else if (op === 'scan') {
        out = compileScan(args, ctx, code, memo);
      } else if (op === 'aggregate') {
        const spec = canonical.getCanonical(node);
        if (!spec) throw INELIGIBLE;
        const axes: string[] = [...spec.outAxes, ...spec.reduceAxes];
        const outAxes: string[] = spec.outAxes;
        const reduceAxes: string[] = spec.reduceAxes;
        const sizes = new Map<string, number>(),
          local = new Map(ctx);
        function dimensions(n: any): void {
          if (!n || typeof n !== 'object') return;
          // Each aggregate or metricsum binds its own axis names (§04).
          if (n.kind === 'call' && (n.op === 'aggregate' || n.op === 'metricsum')) return;
          if (n.kind === 'call' && (n.op === 'get' || n.op === 'get0')) {
            const a = compile(n.args[0], ctx, code, memo);
            n.args.slice(1).forEach((s: any, i: number) => {
              if (s.kind === 'axis') {
                const size = array(a).shape[i];
                if (sizes.has(s.name) && sizes.get(s.name) !== size)
                  throw INELIGIBLE;
                sizes.set(s.name, size);
              }
            });
          }
          for (const a of n.args || []) dimensions(a);
        }
        dimensions(args[2]);
        if (axes.some((a) => !sizes.has(a))) throw INELIGIBLE;
        const axisSize = (name: string): number => {
          const n = sizes.get(name);
          if (n === undefined) throw INELIGIBLE;
          return n;
        };
        const reduction = args[0].name;
        const specialised = reduction === 'sum'
          ? indexSum(args[2], outAxes, reduceAxes, memo, code)
            ?? columnSum(args[2], outAxes, reduceAxes, memo, code)
            ?? thresholdCount(args[2], outAxes, reduceAxes, memo, code)
          : null;
        if (specialised) {
          memo.set(id, specialised);
          return specialised;
        }
        const shape = outAxes.map(axisSize);
        out = shape.length ? alloc(shape) : scalar(read(alloc([1]), ['0']));
        const outputIds: string[] = outAxes.map(tmp),
          reduceIds = reduceAxes.map(tmp);
        const extreme = reduction === 'maximum' || reduction === 'minimum';
        if (!extreme && !['sum', 'prod', 'mean'].includes(reduction)) throw INELIGIBLE;
        outputIds.forEach((id, i) =>
          code.push(`for(let ${id}=0;${id}<${shape[i]};${id}++){`),
        );
        const destination =
          out.kind === 'scalar' ? out.e : read(out, outputIds);
        if (reduceAxes.length) {
          const start = extreme ? (reduction === 'maximum' ? -Infinity : Infinity) : reduction === 'prod' ? 1 : 0;
          code.push(`${destination}=${start};`);
        }
        axes.forEach((a, i) =>
          local.set('.' + a, {
            kind: 'axis',
            e: [...outputIds, ...reduceIds][i],
            size: axisSize(a),
          }),
        );
        reduceIds.forEach((id, i) =>
          code.push(
            `for(let ${id}=0;${id}<${axisSize(reduceAxes[i])};${id}++){`,
          ),
        );
        const outer = new Map([...memo].filter(([id]) => !analysis.freeAxis[id]));
        const value = compile(args[2], local, code, outer);
        // The ordinary pure-axis path sums a singleton even when no axis
        // is removed. Keep its treatment of signed zero.
        const sumSingleton = !reduceAxes.length && (reduction === 'sum' || reduction === 'mean') &&
          getOptimization('aggregate') && AGGREGATE_PATTERNS.find(
            (pattern: any) => pattern.name === 'pure-axis-reduction',
          ).match(node, null);
        if (extreme && reduceAxes.length) {
          const x = expr(value), compare = reduction === 'maximum' ? '>' : '<';
          code.push(`if(${x}${compare}${destination}||Number.isNaN(${x})) ${destination}=${x};`);
        } else code.push(
          `${destination}${reduceAxes.length ? (reduction === 'prod' ? '*=' : '+=') : '='}${sumSingleton ? '0+' : ''}${expr(value)};`,
        );
        reduceIds.forEach(() => code.push('}'));
        if (reduction === 'mean' && reduceAxes.length)
          code.push(`${destination}*=1/${prod(reduceAxes.map(axisSize))};`);
        outputIds.forEach(() => code.push('}'));
      } else {
        if ((op === 'sum' || isPrefix(op)) && args.length === 1) {
          const fused = fusedBroadcast(args[0], ctx, code, memo, op);
          if (fused) {
            memo.set(id, fused);
            return fused;
          }
        }
        const a: NumericRef[] = args.map((n) => compile(n, ctx, code, memo));
        const weightSum = op === 'sum' && weightSums.get(a[0]);
        if (weightSum) out = weightSum;
        else if (op === 'transpose' || op === 'diag' || op === 'addaxes') out = view(op, a[0], a);
        else if (a.some(v => v.kind === 'complex')) out = complexOp(op, a, code);
        else if (['l1norm', 'l2norm', 'linfnorm', 'lall', 'lany'].includes(op)) {
          if (a.length !== 1 || array(a[0]).levels.length !== 1) throw INELIGIBLE;
          out = scalar(`ARITH.${op}(${box(a[0], code)})`, undefined, op === 'lall' || op === 'lany');
        } else if (op === 'trace') {
          const matrix = array(a[0]);
          if (matrix.shape.length !== 2 || matrix.levels.length !== 1) throw INELIGIBLE;
          out = scalar(`ARITH.trace(${box(matrix, code)}).data[0]`);
        } else if (op === 'diagmat' && a.length === 1) {
          const v = array(a[0]);
          if (v.shape.length !== 1 || v.transposed) throw INELIGIBLE;
          const n = v.shape[0], diagonal = alloc([n, n]);
          each(diagonal.shape, ([i,j]) =>
            code.push(`${read(diagonal, [i,j])}=${i}===${j}?${read(v,[i])}:0;`), code);
          diagonal.diagonal = true;
          out = diagonal;
        } else if (op === 'polynomial') {
          const coefficients = array(a[0]);
          if (coefficients.shape.length !== 1 || a[1].kind !== 'scalar') throw INELIGIBLE;
          const n = coefficients.shape[0];
          if (!n) out = scalar('0', 0);
          else {
            const value = tmp(), i = tmp();
            code.push(`let ${value}=${read(coefficients, [n - 1])};`);
            code.push(`for(let ${i}=${n - 2};${i}>=0;${i}--) ${value}=${value}*${expr(a[1])}+${read(coefficients, [i])};`);
            out = scalar(value);
          }
        } else if (op === 'sum' || op === 'prod' || op === 'mean') {
          if (
            a[0].kind !== 'tensor' ||
            a[0].levels.length !== 1 ||
            (op === 'mean' && prod(a[0].shape) === 0)
          )
            throw INELIGIBLE;
          out = scalar(read(alloc([1]), ['0']));
          code.push(`${expr(out)}=${op === 'prod' ? 1 : 0};`);
          each(
            array(a[0]).shape,
            (ids) =>
              code.push(
                `${expr(out)}${op === 'prod' ? '*=' : '+='}${read(a[0], ids)};`,
              ),
            code,
          );
          if (op === 'mean')
            code.push(`${expr(out)}/=${prod(array(a[0]).shape)};`);
        } else if (op === 'softmax' || op === 'logsoftmax') {
          const v = array(a[0]);
          if (v.shape.length !== 1 || v.levels.length !== 1) throw INELIGIBLE;
          out = alloc(v.shape);
          out.transposed = v.transposed;
          code.push(`SOFTMAX("${op}",${v.source},${v.offset},${v.strides[0]},${v.shape[0]},W,${out.offset});`);
        } else if (op === 'maximum' || op === 'minimum' || op === 'logsumexp') {
          const input = array(a[0]);
          if (input.levels.length !== 1 || (op === 'logsumexp' && input.shape.length !== 1))
            throw INELIGIBLE;
          // §07: empty extrema start at their identity. Match the ordinary
          // evaluator's NaN handling and keep the first value on a max tie.
          const peak = tmp(), value = tmp();
          const minimum = op === 'minimum';
          const name = op === 'logsumexp' && args[0].kind === 'ref' && args[0].ns === 'self' &&
            shiftedWeights.get(args[0].name);
          const shared = name && uses.get(name) !== 1 && !bindings.has(name) && !graph.fixedValues.has(name);
          const block = shared ? [] : code;
          block.push(`let ${peak}=${minimum ? Infinity : -Infinity};`);
          each(input.shape, ids => {
            block.push(`const ${value}=${read(input, ids)};`);
            block.push(`if(${value}${minimum ? '<' : '>'}${peak}||Number.isNaN(${value})) ${peak}=${value};`);
          }, block);
          out = scalar(peak);
          if (shared) {
            // Both named expressions are total. Their shared block must run
            // outside any branch or callback containing the logsumexp.
            const w = alloc(input.shape), mass = tmp();
            block.push(`let ${mass}=0;`);
            each(input.shape, ids =>
              block.push(`${mass}+=(${read(w, ids)}=Math.exp(${read(input, ids)}-${peak}));`), block);
            block.push(`if(Number.isFinite(${peak})) ${peak}+=Math.log(${mass});`);
            bindings.set(name, w);
            weightSums.set(w, exportRegisters(scalar(mass), block));
            out = exportRegisters(out, block);
            segments.push(block);
          } else if (op === 'logsumexp') {
            // Shift before exponentiating. Infinite peaks already give the
            // result, including when every log weight is -Infinity.
            const mass = tmp();
            code.push(`if(Number.isFinite(${peak})){let ${mass}=0;`);
            each(input.shape, ids => code.push(`${mass}+=Math.exp(${read(input, ids)}-${peak});`), code);
            code.push(`${peak}+=Math.log(${mass});}`);
          }
        } else if (
          ((op === 'mul' && a.length === 2 && a[1].kind === 'tensor' && a[1].transposed) ||
            (op === 'self_outer' && a.length === 1)) &&
          a.every((v) => v.kind === 'tensor' && v.shape.length === 1 && v.levels.length === 1) &&
          !array(a[0]).transposed
        ) {
          const right = a[1] ?? a[0];
          const outer = alloc([array(a[0]).shape[0], array(right).shape[0]]);
          each(outer.shape, ([i, j]) => {
            code.push(`${read(outer, [i, j])}=${read(a[0], [i])}*${read(right, [j])};`);
          }, code);
          out = outer;
        } else if (
          op === 'mul' &&
          a.length === 2 &&
          a.every((v) => v.kind === 'tensor')
        ) {
          if (
            a.some(
              (v) =>
                v.shape.length < 1 ||
                v.shape.length > 2 ||
                v.levels.length !== 1 ||
                v.levels[0] !== v.shape.length,
            )
          )
            throw INELIGIBLE;
          if ((a[0].shape.length === 1 && (!a[0].transposed || a[1].shape.length !== 1)) ||
              (a[1].shape.length === 1 && a[1].transposed))
            throw INELIGIBLE;
          const left = a[0],
            right = a[1],
            M = left.shape.length === 2 ? left.shape[0] : 1,
            K = left.shape[left.shape.length - 1],
            N = right.shape.length === 2 ? right.shape[1] : 1;
          if (K !== right.shape[0]) throw INELIGIBLE;
          const shape = [
            ...(left.shape.length === 2 ? [M] : []),
            ...(right.shape.length === 2 ? [N] : []),
          ];
          out = shape.length ? alloc(shape) : scalar(read(alloc([1]), ['0']));
          const i = tmp(),
            j = tmp(),
            k = tmp();
          code.push(
            `for(let ${i}=0;${i}<${M};${i}++){for(let ${j}=0;${j}<${N};${j}++){`,
          );
          const dst =
            out.kind === 'scalar'
              ? out.e
              : read(out, [
                  ...(left.shape.length === 2 ? [i] : []),
                  ...(right.shape.length === 2 ? [j] : []),
                ]);
          code.push(
            `let dotSum=0;for(let ${k}=0;${k}<${K};${k}++)dotSum+=${read(left, left.shape.length === 2 ? [i, k] : [k])}*${read(right, right.shape.length === 2 ? [k, j] : [k])};${dst}=dotSum;}}`,
          );
        } else if (op === 'indicesof' || op === 'indicesof0') {
          if (a[0].kind === 'record' && a[0].rows === undefined)
            throw INELIGIBLE;
          const shape: number[] =
            a[0].kind === 'record'
              ? [a[0].rows!]
              : array(a[0]).shape.slice(0, array(a[0]).levels[0]);
          if (shape.length === 1)
            out = constant(
              Array.from(
                { length: shape[0] },
                (_, i) => i + (op === 'indicesof' ? 1 : 0),
              ),
            );
          else
            out = {
              kind: 'tuple',
              items: shape.map((n) =>
                constant(
                  Array.from(
                    { length: n },
                    (_, i) => i + (op === 'indicesof' ? 1 : 0),
                  ),
                ),
              ),
            };
        } else if (op === 'eye') {
          const n = literal(a[0]);
          if (a.length !== 1 || !Number.isInteger(n) || n < 1) throw INELIGIBLE;
          out = constant(sampler._internal.ARITH_OPS.eye(n));
        } else if (op === 'zeros' || op === 'ones' || op === 'fill') {
          const raw = literal(a[op === 'fill' ? 1 : 0]);
          const shape: number[] = typeof raw === 'number' ? [raw] : raw;
          if (
            !Array.isArray(shape) ||
            shape.some((n) => !Number.isInteger(n) || n < 0)
          )
            throw INELIGIBLE;
          const cell = alloc([1]);
          code.push(`${read(cell, [0])}=${op === 'fill' ? expr(a[0]) : op === 'ones' ? 1 : 0};`);
          out = { ...tensor(shape, cell.source, cell.offset), strides: shape.map(() => 0) };
        } else if (op === 'sizeof') {
          const value = array(a[0]);
          out = constant(value.shape.slice(0, value.levels[0]));
        } else if (op === 'lengthof')
          out = scalar(String(array(a[0]).shape[0]), array(a[0]).shape[0]);
        else if (op === 'cat') {
          const tensors = a.map(array),
            first = tensors[0];
          if (
            !tensors.every(
              (v) => String(v.shape.slice(1)) === String(first.shape.slice(1)),
            )
          )
            throw INELIGIBLE;
          const result = alloc([
            tensors.reduce((n, v) => n + v.shape[0], 0),
            ...first.shape.slice(1),
          ]);
          result.levels = first.levels;
          let start = 0;
          for (const v of tensors) {
            each(
              v.shape,
              (ids) =>
                code.push(
                  `${read(result, [`(${ids[0]}+${start})`, ...ids.slice(1)])}=${read(v, ids)};`,
                ),
              code,
            );
            start += v.shape[0];
          }
          out = result;
        } else if (op === 'array') {
          const data = array(a[0]), shape = literal(a[1]), order = literal(a[2]);
          if (data.levels[0] !== 1 || !Array.isArray(shape) || !Array.isArray(order)
              || shape.some(n => !Number.isInteger(n) || n <= 0)
              || order.length !== shape.length || new Set(order).size !== order.length
              || order.some(axis => !Number.isInteger(axis) || axis < 1 || axis > shape.length)
              || prod(shape) !== data.shape[0]) throw INELIGIBLE;
          if (!shape.length) out = data.levels.length === 1 ? scalar(read(data, ['0']))
            : { ...data, shape: data.shape.slice(1), strides: data.strides.slice(1), levels: data.levels.slice(1) };
          else {
            // §07 dimorder lists axes slowest first. Reinterpret the flat
            // input through strides, retaining any selection offset/stride.
            const layout = new Array(shape.length);
            let stride = data.strides[0];
            for (let i = order.length - 1; i >= 0; i--) {
              const axis = order[i] - 1;
              layout[axis] = stride;
              stride *= shape[axis];
            }
            out = { ...tensor([...shape, ...data.shape.slice(1)], data.source, data.offset),
              levels: [shape.length, ...data.levels.slice(1)], strides: [...layout, ...data.strides.slice(1)],
              localOffset: data.localOffset };
          }
        } else if (op === 'rowstack' || op === 'colstack') {
          const v = array(a[0]);
          if (v.shape.length !== 2) throw INELIGIBLE;
          // §07: columns exchange the two logical axes without copying cells.
          out = op === 'rowstack' ? { ...v, levels: [2] }
            : { ...v, levels: [2], shape: [...v.shape].reverse(), strides: [...v.strides].reverse(),
                transposed: false, c: undefined };
        } else if (op === 'reverse') {
          out = alloc(array(a[0]).shape);
          out.levels = array(a[0]).levels;
          each(
            out.shape,
            (ids) =>
              code.push(
                `${read(out, ids)}=${read(a[0], [`${array(out).shape[0]}-1-${ids[0]}`, ...ids.slice(1)])};`,
              ),
            code,
          );
        } else if (isPrefix(op)) {
          out = prefix(op, array(a[0]).shape, ids => read(a[0], ids), code);
        } else if (op === 'conv' || op === 'crosscorr') {
          if (
            array(a[0]).shape.length !== 1 ||
            array(a[1]).shape.length !== 1 ||
            array(a[1]).shape[0] > array(a[0]).shape[0]
          )
            throw INELIGIBLE;
          const N = array(a[0]).shape[0],
            K = array(a[1]).shape[0];
          out = alloc([N - K + 1]);
          const i = tmp(),
            j = tmp();
          code.push(
            `for(let ${i}=0;${i}<${N - K + 1};${i}++){let dotSum=0;for(let ${j}=0;${j}<${K};${j}++)dotSum+=${read(a[0], [`${i}+${j}`])}*${read(a[1], [op === 'conv' ? `${K}-1-${j}` : j])};${read(out, [i])}=dotSum;}`,
          );
        } else if (op === 'tile') {
          const value = array(a[0]);
          const size = literal(a[1]);
          const repeats = typeof size === 'number' ? [size] : size;
          if (value.levels.length !== 1 || !Array.isArray(repeats) ||
              repeats.length !== value.shape.length ||
              repeats.some((n) => !Number.isInteger(n) || n < 1)) throw INELIGIBLE;
          const tiled = alloc(value.shape.map((n, i) => n * repeats[i]));
          each(tiled.shape, (ids) => {
            const sourceIds = ids.map((id, i) => {
              const extent = value.shape[i];
              if (extent === 1) return '0';
              return repeats[i] === 1 ? id : `${id}%${extent}`;
            });
            code.push(`${read(tiled, ids)}=${read(value, sourceIds)};`);
          }, code);
          out = tiled;
        } else if (op === 'splitblocks') {
          const value = array(a[0]);
          const size = literal(a[1]);
          const block = typeof size === 'number' ? [size] : size;
          const rank = value.shape.length;
          if (value.levels.length !== 1 || !Array.isArray(block) ||
              block.length !== rank || block.some((n, i) =>
                !Number.isInteger(n) || n < 1 || value.shape[i] % n !== 0)) throw INELIGIBLE;
          out = {
            ...value,
            shape: [...value.shape.map((n, i) => n / block[i]), ...block],
            strides: [...value.strides.map((s, i) => s * block[i]), ...value.strides],
            levels: [rank, rank],
            c: undefined,
            transposed: false,
          };
        } else if (op === 'joinblocks') {
          const value = array(a[0]);
          const [rank, blockRank, ...cellLevels] = value.levels;
          if (blockRank !== rank || cellLevels.length) throw INELIGIBLE;
          const outer = value.shape.slice(0, rank);
          const block = value.shape.slice(rank);
          if (outer.includes(0)) throw INELIGIBLE;
          const joined = alloc(outer.map((n, i) => n * block[i]));
          each(joined.shape, (ids) => {
            const outerIds = ids.map((id, i) => `Math.floor(${id}/${block[i]})`);
            const blockIds = ids.map((id, i) => `${id}%${block[i]}`);
            code.push(`${read(joined, ids)}=${read(value, [...outerIds, ...blockIds])};`);
          }, code);
          out = joined;
        } else if (op === 'lower_cholesky' || op === 'inv' || op === 'linsolve') {
          const matrix = array(a[0]);
          const [n, m] = matrix.shape;
          if (a.length !== (op === 'linsolve' ? 2 : 1) || matrix.shape.length !== 2 || !n || n !== m ||
              matrix.levels.length !== 1 || matrix.diagonal) throw INELIGIBLE;
          const rhs = op === 'linsolve' ? array(a[1]) : null;
          if (rhs && (rhs.levels.length !== 1 || rhs.shape.length !== 1 ||
              rhs.shape[0] !== n || rhs.transposed)) throw INELIGIBLE;
          out = alloc(rhs ? rhs.shape : matrix.shape);
          const substitute = op !== 'lower_cholesky' && factors.has(matrix);
          if (substitute) {
            if (rhs) copy(out, rhs, code);
            code.push(`if(!SOLVE_FACTOR(W,${matrix.offset},${out.offset},${n},${!!matrix.transposed},${!rhs})){`);
          }
          const value = rhs ? `LINSOLVE(${box(matrix, code)},${box(rhs, code)})`
            : `ARITH.${op}(${box(matrix, code)})`;
          code.push(`W.set(${value}.data,${out.offset});`);
          if (substitute) code.push('}');
          if (op === 'lower_cholesky') factors.add(out);
        } else if (op === 'builtin_fromnormal' || op === 'builtin_tonormal') {
          const [kernel, params, x] = a;
          const name = literal(kernel);
          if (typeof name !== 'string' || params.kind !== 'record' || x.kind !== 'scalar' ||
              ![...params.fields.values()].every(v => v.kind === 'scalar')) throw INELIGIBLE;
          const index = objects.push(op === 'builtin_fromnormal' ? builtinFromnormal : builtinTonormal) - 1;
          out = scalar(`K[${index}](${JSON.stringify(name)},${box(params, code)},${expr(x)})`);
        } else if (op === 'builtin_logdensityof') {
          const [kernel, params, observation] = a;
          const name = literal(kernel);
          // Bind named scalar parameters once. The registry still checks domains.
          const dist = typeof name === 'string' && name !== 'Uniform' && sampler.isKnownDistribution(name)
            ? sampler._internal.REGISTRY[name] : null;
          if (dist && params.kind === 'record' && observation.kind === 'scalar' &&
              dist.params.every((k: string) => params.fields.get(k)?.kind === 'scalar')) {
            const index = objects.push(dist.numericLogpdf ?? dist.logpdfFn) - 1;
            const x = name === 'Dirac' ? expr(observation) : `+(${expr(observation)})`;
            const values = dist.params.map((k: string) => expr(params.fields.get(k)!));
            out = scalar(`K[${index}](${[x, ...values].join(',')})`);
          } else {
            out = scalar(`DENSITY(${box(kernel, code)},${box(params, code)},${box(observation, code)})`);
          }
        } else if (op === 'interval')
          out = { kind: 'interval', lo: a[0], hi: a[1] };
        else if (op === 'scatter' || op === 'scatter0') {
          // §07 scatter: zero the result, then add each value at its position,
          // so a position selected more than once holds the sum.
          const size = literal(a[1]), zero = op === 'scatter0';
          const shape: number[] = typeof size === 'number' ? [size] : size;
          const values = a[0], sels = a.slice(2);
          if (!Array.isArray(shape) || !shape.length || sels.length !== shape.length ||
              shape.some((n) => !Number.isInteger(n) || n < 1) ||
              (values.kind === 'scalar' && values.boolean) ||
              (values.kind === 'tensor' && values.levels.length !== 1))
            throw INELIGIBLE;
          const kept: number[] = [];
          sels.forEach((s, k) => {
            if (s.kind === 'all') kept.push(shape[k]);
            else if (s.kind === 'tensor' && s.shape.length === 1) kept.push(s.shape[0]);
            else if (s.kind === 'only' ? shape[k] !== 1 : s.kind !== 'scalar') throw INELIGIBLE;
          });
          const valueShape = values.kind === 'scalar' ? [] : array(values).shape;
          if (String(valueShape) !== String(kept)) throw INELIGIBLE;
          const result = alloc(shape);
          each(shape, (ids) => code.push(`${read(result, ids)}=0;`), code);
          each(kept, (ids) => {
            let j = 0;
            const at = sels.map((s, k) => {
              if (s.kind === 'all') return ids[j++];
              if (s.kind === 'tensor') return selectorIndex(s, [ids[j++]], shape[k], zero, 'SCATTER');
              if (s.kind === 'only') return '0';
              if (s.kind !== 'scalar') throw INELIGIBLE;
              const fixed = typeof s.c === 'number' ? s.c - (zero ? 0 : 1) : -1;
              return Number.isInteger(fixed) && fixed >= 0 && fixed < shape[k]
                ? String(fixed) : `SCATTER(${expr(s)},${shape[k]},${zero})`;
            });
            code.push(`${read(result, at)}+=${values.kind === 'scalar' ? expr(values) : read(values, ids)};`);
          }, code);
          out = result;
        } else if (op === 'real') {
          const value = a[0];
          if (a.length !== 1 || value.kind !== 'scalar') throw INELIGIBLE;
          // §07 real is an identity on the noncomplex numeric cells admitted
          // here. Boolean cells need to lose their Boolean type on output.
          out = value.boolean ? pointwise(op, a, code) : value;
        } else if (primitives[op]) out = pointwise(op, a, code);
        else throw INELIGIBLE;
      }
    } else throw INELIGIBLE;
    // Evaluate every scalar once, before a mutable scan carry can change.
    if (out.kind === 'scalar' && out.c === undefined) out = material(out, code);
    memo.set(id, out);
    return out;
  }
  // The output expression has the same dependency rule as a named binding.
  // A constant selector cannot discard an assertion in a referenced binding.
  for (const dep of collectSelfRefs(expression)) if (graph.bindings.has(dep)) binding(dep);
  const output = exportRegisters(compile(joinBroadcasts(expression), new Map(), lines, new Map()), lines);
  /** Public outputs own their data. Leapfrog copies the gradient immediately. */
  function returned(v: NumericRef): string {
    if (v.kind === 'tuple') return '[' + v.items.map(returned).join(',') + ']';
    if (v.kind === 'complex') {
      const re = returned(v.re), im = returned(v.im);
      return v.re.kind === 'scalar' ? `{re:${re},im:${im}}`
        : `{...${re},dtype:"complex",im:(${im}).data}`;
    }
    if (v.kind === 'scalar') return expr(v);
    if (v.kind === 'record')
      return `{${[...v.fields].map(([k, x]) => `${JSON.stringify(k)}:${returned(x)}`).join(',')}}`;
    if (v.kind === 'tensor' && v.shape.length === 1) {
      const data = alloc(v.shape);
      copy(data, v);
      const orientation = v.transposed ? ',t:"T"' : '';
      const span = `${data.offset},${data.offset}+${v.shape[0]}`;
      return `{shape:${JSON.stringify(v.shape)},data:borrow===true?W.subarray(${span}):W.slice(${span})${orientation}}`;
    }
    throw INELIGIBLE;
  }
  const result = returned(output);
  segments.push(lines);
  const scratch = layoutScratch(segments.map(block => block.join('\n')), result, scratchWidths);
  // Split only at complete global-binding boundaries. Large monolithic
  // functions exceed JIT optimization budgets; no lexical local crosses one.
  const groups: string[] = [];
  let current: string[] = [],
    size = 0;
  for (const text of scratch.blocks) {
    if (size + text.length > FUNCTION_BYTES && current.length) {
      groups.push(current.join('\n'));
      current = [];
      size = 0;
    }
    current.push(text);
    size += text.length;
  }
  if (current.length) groups.push(current.join('\n'));
  const args = direction ? 'q,direction' : 'q';
  const source = `"use strict";${groups.map((text, i) => `function part${i}(${args}){${text}}`).join('\n')}return function numericJoint(q,direction,borrow){${groups.map((_, i) => `part${i}(${args});`).join('')}return ${scratch.result};};`;
  const W = new Float64Array(scratch.cells),
    C = Float64Array.from(constants);
  const fn = new Function(
    'W',
    'C',
    'K',
    'OPS',
    'DENSITY',
    'INDEX',
    'SCATTER',
    'LINSOLVE',
    'SOLVE_FACTOR',
    'VECTOR_SET',
    'ARITH',
    'SOFTMAX',
    source,
  )(
    W,
    C,
    objects,
    primitives,
    builtinLogdensityof,
    checkedIndex,
    scatterIndex,
    _linsolveLUValue,
    solveFactor,
    sampler.inVectorSet,
    sampler._internal.ARITH_OPS,
    sampler._internal._softmaxInto,
  );
  return fn;
}

module.exports = { tryCompileNumeric };
