// @flatppl/viewer — detect model deterministic bindings that qualify as
// generated quantities for a focused posterior record: kind 'evaluate'
// bindings whose self-refs are all variates of the record.

import type { Ctx } from './types';
import { resolveMeasureAlias } from './util.js';
import { sendWorker } from './worker.js';

declare const FlatPPLEngine: any;

/** Collect ns:'self' ref names in an IR using a local recursive walk.
 *  ir-shared.ts exports collectSelfRefs but it is an engine-internal
 *  symbol not exposed through the viewer bundle; we use a local walk
 *  that covers the same IR child positions as forEachIRChild in ir-walk.ts. */
function selfRefs(ir: any, acc: Set<string>): Set<string> {
  if (!ir || typeof ir !== 'object') return acc;
  if (ir.kind === 'ref' && ir.ns === 'self' && ir.name) acc.add(ir.name);
  if (ir.callee) selfRefs(ir.callee, acc);
  if (Array.isArray(ir.args)) ir.args.forEach((a: any) => selfRefs(a, acc));
  if (ir.kwargs) for (const k in ir.kwargs) selfRefs(ir.kwargs[k], acc);
  if (Array.isArray(ir.fields)) ir.fields.forEach((f: any) => { if (f && f.value) selfRefs(f.value, acc); });
  if (Array.isArray(ir.assigns)) ir.assigns.forEach((a: any) => { if (a && a.value) selfRefs(a.value, acc); });
  if (ir.body) selfRefs(ir.body, acc);
  if (Array.isArray(ir.branches)) ir.branches.forEach((b: any) => {
    if (!b || typeof b !== 'object') return;
    if (b.ir) selfRefs(b.ir, acc);
    else if (b.kind) selfRefs(b, acc);
  });
  if (ir.selector) selfRefs(ir.selector, acc);
  if (Array.isArray(ir.logweights)) ir.logweights.forEach((w: any) => { if (w) selfRefs(w, acc); });
  return acc;
}

/** Qualifying deterministic bindings for a focused posterior record.
 *  Returns derivations of kind 'evaluate' whose ns:'self' refs each resolve
 *  to either a field of `recordMeasure` (a posterior variate) or a fixed-phase
 *  constant (resolvable via fixedValues — evaluateExprN gets it through the
 *  baseEnv), with at least one variate ref (a binding of constants alone is not
 *  a function of the posterior). Excludes bindings that are themselves a field. */
export function detectGeneratedQuantities(ctx: any, recordMeasure: any): Array<{ name: string; ir: any }> {
  const ds = ctx.derivationsState;
  const derivs = ds && ds.derivations;
  if (!derivs || !recordMeasure || !recordMeasure.fields) return [];
  const variates = new Set(Object.keys(recordMeasure.fields));
  const fixedValues = ds && ds.fixedValues;
  // A non-variate ref qualifies only if it's a SCALAR fixed-phase constant.
  // Generated quantities are scalar-per-atom axes; a non-scalar constant
  // (vector/record) would make the binding's result non-scalar and throw a
  // shape error in evaluateExprN, so such bindings must not be offered.
  function isScalarFixedConst(r: string): boolean {
    try {
      if (!fixedValues || typeof fixedValues.has !== 'function' || !fixedValues.has(r)) return false;
      return typeof fixedValues.get(r) === 'number';
    } catch (_) { return false; }
  }
  const out: Array<{ name: string; ir: any }> = [];
  for (const name in derivs) {
    const d = derivs[name];
    if (!d || d.kind !== 'evaluate' || !d.ir) continue;  // deterministic only
    if (variates.has(name)) continue;                     // already a field
    const type = ds.bindings?.get(name)?.inferredType;
    if (type && (type.kind !== 'scalar' || !['real', 'integer'].includes(type.prim))) continue;
    const refs = selfRefs(d.ir, new Set<string>());
    if (refs.size === 0) continue;                        // not a function of anything
    let ok = true;
    let anyVariate = false;
    refs.forEach((r) => {
      if (variates.has(r)) anyVariate = true;
      else if (!isScalarFixedConst(r)) ok = false;        // non-variate, non-scalar-constant ref disqualifies
    });
    if (ok && anyVariate) out.push({ name, ir: d.ir });   // ≥1 variate + every other ref a fixed constant
  }
  return out;
}

/** Build the plain `{name: value}` baseEnv that `evaluateExprN` needs for the
 *  fixed-phase constants referenced by `specs` (the non-variate refs). The
 *  engine resolves a baseEnv ref via `name in baseEnv`, so it must be a plain
 *  object — NOT the FixedValues resolver (whose names live behind `.get`/`.has`,
 *  not as own-properties). Variate refs come from the per-atom sample columns
 *  instead and are omitted here. */
export function fixedEnvFor(ctx: any, recordMeasure: any, specs: Array<{ name: string; ir: any }>): Record<string, any> {
  const env: Record<string, any> = {};
  const ds = ctx.derivationsState;
  const fixedValues = ds && ds.fixedValues;
  if (!fixedValues || typeof fixedValues.get !== 'function' || !recordMeasure || !recordMeasure.fields) return env;
  const variates = new Set(Object.keys(recordMeasure.fields));
  for (let i = 0; i < specs.length; i++) {
    const refs = selfRefs(specs[i].ir, new Set<string>());
    refs.forEach((r) => {
      if (variates.has(r) || (r in env)) return;          // variate → per-atom column; already done
      try {
        if (!fixedValues.has(r)) return;
        const v = fixedValues.get(r);
        if (typeof v === 'number') env[r] = v;             // scalar only — matches detection's isScalarFixedConst
      } catch (_) { /* leave unresolved → eval guarded */ }
    });
  }
  return env;
}

/** A prior's output names can differ from both the underlying variates and
 * the inputs to a likelihood. Follow the actual record and kernel mappings. */
export function priorBindings(ctx: Ctx, name: string, measure: any) {
  const { derivations, bindings } = ctx.derivationsState!;
  const source = (key: string) => resolveMeasureAlias(key, derivations, bindings) ?? key;
  const prior = source(name);
  const record = derivations[prior];
  const inputs = new Map<string, string>();
  const predictions = new Map<string, any>();
  if (record?.kind === 'record') {
    for (const [key, ref] of Object.entries(record.fields)) {
      if (typeof ref === 'string' && measure.fields[key]) inputs.set(ref, key);
    }
  }
  for (const label of Object.keys(derivations)) {
    const d = derivations[label];
    if (d?.kind !== 'bayesupdate' || source(d.from) !== prior) continue;
    const terms = d.subs ?? [d];
    for (const [i, term] of terms.entries()) {
      const keys = term.paramKwargs;
      if (!keys?.length || !keys.every((k: string) => measure.fields[k]?.samples)) continue;
      keys.forEach((key: string, j: number) => inputs.set(term.params?.[j] ?? key, key));
      if (term.bodyName || term.bodyIR?.op === 'lawof') {
        predictions.set(terms.length > 1 ? label + ' [' + (i + 1) + ']' : label,
          { ...term, kind: 'bayesupdate' });
      }
    }
  }
  const boundary = { kind: 'likelihood', inputs: Array.from(inputs, ([paramName, kwargName]) => ({ paramName, kwargName })) };
  return { boundary, predictions };
}

/** Fits use a single model point. Both paths resolve the same deterministic
 * quantities on demand and share the binding and dependency checks. */
export function generatedColumns(ctx: Ctx, measure: any, boundary: any, isCurrent: () => boolean) {
  const state = ctx.derivationsState;
  const columns = new Map<string, () => Promise<any>>();
  if (!boundary || !ctx.currentBindings || !state || !measure?.fields) return columns;
  const projection = { ...state, sendWorker: (m: any) => isCurrent() ? sendWorker(ctx, m) : Promise.reject(new Error('model changed')) };
  const derived = FlatPPLEngine.generatedQuantities.posteriorVectors(projection, measure, boundary, ctx.currentBindings.keys(), true);
  for (const [name, evaluate] of derived) columns.set(name, evaluate);
  // A named draw can also appear under another name in the likelihood.
  if (boundary.kind === 'bayesupdate') {
    for (const spec of detectGeneratedQuantities(ctx, measure)) {
      if (columns.has(spec.name) || !ctx.currentBindings.has(spec.name)) continue;
      columns.set(spec.name, async () => ({
        samples: FlatPPLEngine.generatedQuantities.deriveColumn(spec.ir, measure, fixedEnvFor(ctx, measure, [spec])),
        logWeights: measure.logWeights,
      }));
    }
  }
  return columns;
}
