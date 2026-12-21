// @flatppl/engine — generated quantities (Stan-style).
//
// Evaluate a deterministic binding's RHS samplewise over a record measure's
// per-field sample columns, producing a derived column that inherits the
// measure's importance weights. Projections run on retained draws only.

// sampler.ts re-exports evaluateExprN and calls initARITHOPSN at load time,
// so ARITH_OPS_N is populated when evaluateExprN is first invoked.
const sampler = require('./sampler.ts');
const { collectSelfRefs } = require('./ir-shared.ts');
const { inlineUserCalls } = require('./derivations.ts');
const { collectRefArrays, inlineBoundaryDerivations, measureFromReply, measureN, measureToRefValue, pushModuleRegistry, valueOf } = require('./materialiser-shared.ts');
const { isValue } = require('./value.ts');

/** Evaluate `ir` (a deterministic binding RHS referencing record field names
 *  as ns:'self' refs) samplewise over `recordMeasure`'s field columns. */
function deriveColumn(ir: any, recordMeasure: any, baseEnv: any): Float64Array {
  const fields = recordMeasure.fields || {};
  const N = measureN(recordMeasure);
  const refArrays: Record<string, any> = {};
  for (const name of collectSelfRefs(ir)) {
    if (Object.prototype.hasOwnProperty.call(fields, name)) {
      refArrays[name] = valueOf(fields[name]) ?? measureToRefValue(fields[name], name, 'generated quantity');
    }
  }
  const out = sampler.evaluateExprN(ir, refArrays, N, baseEnv || {}, null);
  if (typeof out === 'number') return new Float64Array(N).fill(out);
  if (isValue(out) && out.shape.length === 0) return new Float64Array(N).fill(out.data[0]);
  return isValue(out) ? out.data : out;
}

/** Return a shallow-cloned record measure with each spec appended as a field
 *  carrying the measure's logWeights. specs: Array<{name, ir}>. */
function appendGeneratedQuantities(recordMeasure: any, specs: any[], baseEnv: any): any {
  if (!specs || specs.length === 0) return recordMeasure;
  const lw = recordMeasure.logWeights || null;
  const fields = Object.assign({}, recordMeasure.fields);
  for (let i = 0; i < specs.length; i++) {
    const s = specs[i];
    const col = deriveColumn(s.ir, recordMeasure, baseEnv);
    fields[s.name] = { samples: col, logWeights: lw };
  }
  return Object.assign({}, recordMeasure, { fields: fields });
}

/** Named arrays and optionally scalar columns determined by draws or a fitted point (§04, §06).
 *  Follow the likelihood's actual boundary names. An unobserved draw or
 *  unfitted input cannot contribute to a deterministic posterior projection. */
function posteriorVectors(ctx: any, posterior: any, deriv: any, names: Iterable<string>, includeScalars = false,
    { includeBoolean = false } = {}) {
  const vectors = new Map<string, () => Promise<any>>();
  if (!posterior.fields) return vectors;
  const fields = new Map<string, any>();
  const terms = deriv?.kind === 'likelihood'
    ? [{ params: deriv.inputs.map((p: any) => p.paramName), paramKwargs: deriv.inputs.map((p: any) => p.kwargName ?? p.paramName) }]
    : deriv?.kind === 'bayesupdate' ? deriv.subs || [deriv] : [];
  for (const term of terms) {
    for (const [i, key] of (term.paramKwargs || []).entries()) {
      if (Object.prototype.hasOwnProperty.call(posterior.fields, key)) {
        fields.set(term.params?.[i] || key, posterior.fields[key]);
      }
    }
  }
  // A fixed dependency contributes no draw. A fitted dependency contributes
  // the atom at this row. Every other stochastic source is outside the cut.
  const status = new Map<string, 'fixed' | 'fitted' | 'unavailable'>();
  function dependency(name: string): 'fixed' | 'fitted' | 'unavailable' {
    if (fields.has(name)) return 'fitted';
    const known = status.get(name);
    if (known) return known;
    const b = ctx.bindings.get(name);
    if (!b || b.phase === 'fixed') return 'fixed';
    status.set(name, 'unavailable');
    if (b.type === 'draw' || b.type === 'input' || !b.ir) return 'unavailable';
    // The linked IR includes lifted draws inside expressions such as
    // [x, draw(Normal(x, 1))]. Surface dependency names omit that draw.
    const deps = Array.from(collectSelfRefs(b.ir) as Set<string>, dependency);
    const result = deps.includes('unavailable') || !deps.includes('fitted') ? 'unavailable' : 'fitted';
    status.set(name, result);
    return result;
  }
  const supported = (prim: string) => prim === 'real' || prim === 'integer' || (includeBoolean && prim === 'boolean');
  for (const name of names) {
    const b = ctx.bindings.get(name);
    const t = b?.inferredType;
    const scalar = includeScalars && t?.kind === 'scalar' && supported(t.prim)
        && !Object.prototype.hasOwnProperty.call(posterior.fields, name);
    const array = (t?.kind === 'array' && supported(t.elem?.prim))
      || (t?.kind === 'deferred' && b.ir?.op === 'array');
    if ((!scalar && !array) || fields.has(name) || dependency(name) !== 'fitted') continue;
    vectors.set(name, async () => {
      // Use the pushforward evaluator on the retained atoms, including
      // vector inputs and fixed data. Shared dependencies stay in local lets.
      const body = inlineUserCalls(inlineBoundaryDerivations(b.ir, new Set(fields.keys()), ctx, { letForm: true }), ctx.bindings);
      const inputs: Record<string, any> = {};
      for (const ref of collectSelfRefs(body)) {
        // Restored arrays carry samples and per-draw dims without a cached Value.
        if (fields.has(ref)) inputs[ref] = valueOf(fields.get(ref)) ?? measureToRefValue(fields.get(ref), ref, name);
      }
      const fed = { ...ctx, _extraRefArrays: inputs, getMeasure: (ref: string) => {
        throw new Error(`'${name}' requires '${ref}', which is absent from the fitted draws.`);
      } };
      await pushModuleRegistry(ctx);
      const fixed = await collectRefArrays(body, fed);
      const count = measureN(posterior);
      const reply = await ctx.sendWorker({ type: 'evaluateN', ir: body, count, refArrays: { ...fixed, ...inputs } });
      return measureFromReply(reply, count, { logWeights: posterior.logWeights });
    });
  }
  // Only an explicit posterior bind authorizes new randomness. A nearby
  // unobserved draw alone is not a generated quantity. Share one cache across
  // outputs so, for example, a population count agrees with its indicators.
  if (includeScalars && deriv?.kind === 'bayesupdate') {
    for (const binding of ctx.bindings.values()) {
      const chain = binding.ir;
      if (chain?.op !== 'kchain' || chain.args?.length !== 2) continue;
      const [base, step] = chain.args;
      if (base.ns !== 'self' || ctx.derivations[base.name] !== deriv || step.ns !== 'self') continue;
      const kernel = ctx.bindings.get(step.name)?.ir;
      const output = kernel?.body?.args?.[0];
      if (kernel?.body?.op !== 'lawof' || output?.op !== 'record') continue;
      let conditional: any;
      for (const { name, value } of output.fields) {
        if (value.kind !== 'ref' || value.ns !== 'self' || value.name !== name
            || vectors.has(name) || fields.has(name) || Object.prototype.hasOwnProperty.call(posterior.fields, name)) continue;
        const t = ctx.bindings.get(name)?.inferredType;
        if (!['integer', 'real'].includes((t?.elem ?? t)?.prim)) continue;
        vectors.set(name, async () => {
          conditional ??= require('./posterior-predictive.ts').conditionKernel(
            { ...kernel, kind: 'kernel' }, ctx, posterior);
          const column = await conditional.getMeasure(name);
          return { ...column, logWeights: posterior.logWeights };
        });
      }
    }
  }
  return vectors;
}

module.exports = { deriveColumn, appendGeneratedQuantities, posteriorVectors };
