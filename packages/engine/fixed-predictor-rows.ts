'use strict';

// §04 pointwise broadcasts and §06 product densities. Shorten a fixed
// observation plate only where every value read by an omitted row is identical
// to the representative's value, for every proposal. Keep the original kernel
// and observation for each representative, including its normalization terms.

import * as valueModule from './value.ts';

const valueLib: any = (valueModule as any).default;

type Column = { value: any; width: number };
type Predictor = { variesByRow: boolean; select: (rows: number[]) => any };
type LiveVector = { exact?: number; minimum: number };
export type PredictorRows = {
  parameters: any[];
  observations: Float64Array;
  multiplicities: number[];
  fixed: Map<string, any>;
  live: Map<string, LiveVector | null>;
};

const scalarArity = new Map([
  ['add', 2], ['sub', 2], ['mul', 2], ['divide', 2], ['pow', 2],
  ['neg', 1], ['abs', 1], ['exp', 1], ['log', 1], ['log1p', 1], ['sqrt', 1], ['invlogit', 1],
]);

/** A lowered pointwise broadcast must be a scalar builtin or its closure-free lift. */
function scalarHead(head: any, arity: number): boolean {
  const body = head?.body;
  return head?.op === 'functionof' && head.params?.length === arity
    && body?.kind === 'call' && scalarArity.get(body.op) === arity
    && !body.target && !body.kwargs && body.args?.length === arity
    && body.args.every((arg: any, i: number) => arg.kind === 'ref'
      && arg.ns === '%local' && arg.name === head.params[i]);
}

const real = (x: any): boolean => typeof x === 'number' || typeof x === 'boolean';
const owns = (env: any, name: string): boolean => env != null && Object.prototype.hasOwnProperty.call(env, name);
const selfRef = (n: any): boolean => n?.kind === 'ref' && n.ns === 'self';
const unchanged = (ir: any): Predictor => ({ variesByRow: false, select: () => ir });

/** §04: fixed scalar columns, dense design matrices, and explicit gathers.
 * Runtime references must be scalar, or have a proved role as a shared vector.
 * Unrecognised expressions use the ordinary walker without a rewrite. */
export function prepare(paramIRs: any[], observations: ArrayLike<number | boolean>,
  fixedEnv: any, evaluateFixed: (ir: any) => any): PredictorRows | null {
  const count = observations.length;
  const columns: Column[] = [];
  const fixed = new Map<string, any>();
  const live = new Map<string, LiveVector | null>();

  function fixedSyntax(n: any): boolean {
    if (selfRef(n) && owns(fixedEnv, n.name)) {
      fixed.set(n.name, fixedEnv[n.name]);
      return true;
    }
    if (n?.kind === 'lit') return true;
    if (n?.op === 'get_field' && !n.target && !n.kwargs && n.args?.length === 2
        && n.args[1].kind === 'lit') return fixedSyntax(n.args[0]);
    return n?.op === 'vector' && !n.target && !n.kwargs && n.args?.every((arg: any) => arg.kind === 'lit');
  }
  function fixedValue(n: any): any {
    if (!fixedSyntax(n)) return undefined;
    try { return evaluateFixed(n); } catch (_) { return undefined; }
  }
  function column(v: any, rank: number): Predictor | null {
    if (!valueLib.isValue(v) || v.shape.length !== rank || v.shape[0] !== count || v.im
        || valueLib.isTransposeView(v) || !valueLib.isDenseStruct(v) || (rank === 2 && v.outerRank != null)) return null;
    const width = rank === 1 ? 1 : v.shape[1];
    if (!width || v.data.length !== count * width) return null;
    columns.push({ value: v, width });
    return { variesByRow: true, select(rows) {
      const data = new Float64Array(rows.length * width);
      rows.forEach((row, i) => data.set(v.data.subarray(row * width, (row + 1) * width), i * width));
      return { kind: 'lit', value: { ...v, shape: [rows.length, ...v.shape.slice(1)], data } };
    } };
  }
  function runtimeRef(n: any, vector: LiveVector | null): boolean {
    if (!selfRef(n) || owns(fixedEnv, n.name)) return false;
    const prior = live.get(n.name);
    if (prior === undefined) { live.set(n.name, vector); return true; }
    if (!prior || !vector) return prior === vector;
    const exact = prior.exact ?? vector.exact;
    const minimum = Math.max(prior.minimum, vector.minimum);
    if (prior.exact != null && vector.exact != null && prior.exact !== vector.exact
        || exact != null && exact < minimum) return false;
    live.set(n.name, { exact, minimum });
    return true;
  }
  function visit(n: any): Predictor | null {
    if (n?.kind === 'lit' && real(n.value)) return unchanged(n);
    if (runtimeRef(n, null)) return unchanged(n);
    if (n?.kind === 'call' && !n.target && !n.kwargs && Array.isArray(n.args)) {
      const [a, b] = n.args;
      if (n.op === 'mul' && n.args.length === 2) {
        const matrix = fixedValue(a);
        if (valueLib.isValue(matrix) && matrix.shape.length === 2
            && runtimeRef(b, { exact: matrix.shape[1], minimum: 1 })) {
          const rows = column(matrix, 2);
          return rows && { variesByRow: true, select: ids => ({ ...n, args: [rows.select(ids), b] }) };
        }
      }
      if ((n.op === 'get' || n.op === 'get0') && n.args.length === 2) {
        const index = fixedValue(b);
        const origin = n.op === 'get' ? 1 : 0;
        if (Number.isSafeInteger(index) && index >= origin && runtimeRef(a, { minimum: index - origin + 1 })) {
          return unchanged(n);
        }
        if (valueLib.isValue(index) && index.shape.length === 1 && index.shape[0] === count) {
          let minimum = 0;
          for (const i of index.data) {
            if (!Number.isSafeInteger(i) || i < origin) return null;
            minimum = Math.max(minimum, i - origin + 1);
          }
          if (!runtimeRef(a, { minimum })) return null;
          const rows = column(index, 1);
          return rows && { variesByRow: true, select: ids => ({ ...n, args: [a, rows.select(ids)] }) };
        }
        return null;
      }
      if (n.op === 'broadcast' && scalarHead(a, n.args.length - 1)) {
        const children = n.args.slice(1).map(visit);
        if (!children.every(Boolean)) return null;
        return { variesByRow: children.some((child: Predictor) => child.variesByRow),
          select: ids => ({ ...n, args: [a, ...children.map((child: Predictor) => child.select(ids))] }) };
      }
      if (scalarArity.get(n.op) === n.args.length) {
        const children = n.args.map(visit);
        if (children.every((child: Predictor | null) => child && !child.variesByRow)) return unchanged(n);
        return null;
      }
    }
    const value = fixedValue(n);
    return real(value) ? unchanged(n) : column(value, 1);
  }

  const parameters = paramIRs.map(visit);
  if (!live.size || !columns.length || parameters.some(p => !p) || !parameters.some(p => p?.variesByRow)) return null;
  const rows: number[] = [];
  const compact: number[] = [];
  const multiplicities: number[] = [];
  const lookup = new Map<string, number>();
  const keyOf = (x: number) => Object.is(x, -0) ? '-0' : String(x);
  for (let row = 0; row < count; row++) {
    const x = observations[row];
    if (!real(x) || !Number.isFinite(+x)) return null;
    let key = keyOf(+x);
    for (const { value, width } of columns) for (let i = 0; i < width; i++) {
      const entry = value.data[row * width + i];
      if (!Number.isFinite(entry)) return null;
      key += ':' + keyOf(entry);
    }
    const group = lookup.get(key);
    if (group !== undefined) { multiplicities[group]++; continue; }
    // A small reduction does not repay preparing and packing the rows.
    if (rows.length >= Math.floor(count / 2)) return null;
    lookup.set(key, rows.length);
    rows.push(row);
    compact.push(+x);
    multiplicities.push(1);
  }
  return { parameters: parameters.map(p => p!.select(rows)), observations: Float64Array.from(compact), multiplicities, fixed, live };
}

/** Respect overlay > proposal ref > fixed env and keep the atom axis distinct
 * from a vector's own axes, including batches whose size equals its length. */
export function matches(plan: PredictorRows, refArrays: any, count: number, env: any, overlay: any): boolean {
  for (const [name, value] of plan.fixed) {
    if (owns(refArrays, name) || owns(overlay, name)
        || !Object.is(env[name], value)) return false;
  }
  for (const [name, vector] of plan.live) {
    const atom = owns(refArrays, name);
    if (owns(overlay, name)) return false;
    const value = atom ? refArrays[name] : env[name];
    if (!atom && !vector && real(value)) continue;
    if (value instanceof Float64Array && atom && !vector && value.length === count) continue;
    let width: number;
    if (valueLib.isValue(value) && !value.im && !valueLib.isTransposeView(value) && valueLib.isDenseStruct(value)) {
      const offset = atom ? 1 : 0;
      if (atom && !valueLib.isAtomBatched(value, count) || value.shape.length !== offset + (vector ? 1 : 0)) return false;
      if (!vector) continue;
      width = value.shape[offset];
    } else if (vector && !atom && (value instanceof Float64Array || Array.isArray(value) && value.every(real))) {
      width = value.length;
    } else return false;
    if (width < vector.minimum || vector.exact != null && width !== vector.exact) return false;
  }
  return true;
}
