'use strict';

// §06 Posterior construction. Fix one finite joint assignment at a time.
// The usual WASM compiler then differentiates only continuous coordinates,
// including their chart volume. The original source and model stay intact.
const { countingPlan } = require('./mixed-posterior.ts');
const { enumerateLatents, priorFieldSources } = require('./model-spec.ts');
const { logSumExp, multinomialResample } = require('./empirical.ts');
const { numel } = require('./value.ts');

/** A common chart for all assignments. Never select one component's
 * moving boundary as the support of the sum. */
function continuousSet(latent: any, field: any) {
  const s = latent.support;
  const shape = field.kind === 'array' ? field.shape : [];
  if (!shape?.every((n: number) => Number.isSafeInteger(n) && n > 0)) return null;
  let set: string;
  switch (s.kind) {
    case 'real': set = 'reals'; break;
    case 'positive': set = 'posreals'; break;
    case 'interval': set = `interval(${s.a}, ${s.b})`; break;
    case 'greaterThan': set = `interval(${s.lo}, inf)`; break;
    case 'lessThan': set = `interval(-inf, ${s.hi})`; break;
    case 'simplex': case 'ordered': case 'zerosum':
      if (shape.length !== 1) return null;
      return `${s.kind === 'simplex' ? 'stdsimplex' : s.kind}(${shape[0]})`;
    default: return null;
  }
  return shape.length ? `cartpow(${set}, ${shape.length === 1 ? shape[0] : JSON.stringify(shape)})` : set;
}

/** Construct conditional queries only for a complete record of the
 * posterior coordinates. A hidden or derived field is not a free axis. */
function prepareMixed(model: any, target: string, prepare: (suffix: string, name: string) => any) {
  const fields = model.linkedBindings.get(target)?.inferredType?.domain?.fields;
  if (!fields) return null;
  const ctx = require('./orchestrator.ts').buildDerivations(model.linkedBindings, { moduleRegistry: model.linkedModuleRegistry });
  const d = ctx.derivations[target];
  if (d?.kind !== 'bayesupdate') return null;
  const latents = enumerateLatents(d, ctx);
  const names = Object.keys(fields);
  const sources = priorFieldSources(d, ctx);
  const labels = new Map(names.map(k => [sources?.[k] ?? k, k]));
  if (labels.size !== names.length || latents.length !== names.length) return null;
  for (const l of latents) {
    if (!labels.has(l.name)) return null;
    l.name = labels.get(l.name);
  }
  const counting = countingPlan(latents);
  if (!counting) return null;
  if (!counting.atoms.length) throw Error('The discrete posterior needs integer updates. Choose a gradient-free method such as MH or slice.');
  const sets: string[] = [];
  const discrete: any[] = [];
  for (const l of latents) {
    const field = fields[l.name];
    if (l.support.kind === 'integer') {
      if (field.kind === 'array' && (!field.shape?.length || numel(field.shape) !== l.shape.dims?.[0])) return null;
      discrete.push(l);
    } else {
      if ((field.elem ?? field).prim !== 'real') return null;
      const set = continuousSet(l, field);
      if (!set) return null;
      sets.push(l.name + ' = ' + set);
    }
  }
  if (!sets.length) throw Error('This posterior is entirely discrete. Choose a gradient-free method for exact enumeration.');
  let name = '__conditional';
  while ([name, name + '_score', name + '_point'].some(k => model.linkedBindings.has(k))) name += '_';
  const arg = name + '_point', fn = name + '_score';
  const atoms: Record<string, any>[] = [];
  const parts = counting.atoms.map((row: Record<string, number>) => {
    const atom: Record<string, any> = {};
    const literals = new Map<string, string>();
    for (const l of discrete) {
      const k = l.name;
      if (l.shape.kind === 'scalar') {
        atom[k] = row[k];
        literals.set(k, String(row[k]));
      } else {
        const shape = fields[k].shape;
        const values = Array.from({ length: l.shape.dims[0] }, (_, j) => row[`${k}[${j}]`]);
        atom[k] = { shape, data: Float64Array.from(values) };
        const data = JSON.stringify(values);
        const order = shape.map((_: number, i: number) => i + 1);
        literals.set(k, shape.length === 1 ? data : `array(${data}, ${JSON.stringify(shape)}, ${JSON.stringify(order)})`);
      }
    }
    const point = names.map(k => k + ' = ' + (literals.get(k) ?? arg + '.' + k));
    const score = `logdensityof(${target}, record(${point.join(', ')}))`;
    atoms.push(atom);
    // Each _ in fn(...) denotes a distinct parameter. Use one named
    // record parameter even when the score reads several coordinates.
    try {
      return prepare(`\n${fn}(${arg}) = ${score}\n${name} = logweighted(${fn}, Lebesgue(cartprod(${sets.join(', ')})))\n`, name);
    } catch (error) {
      if (String(error).includes('a discrete base needs static interval bounds'))
        throw Error('Cannot compile the conditional density of the truncated discrete prior. Use MH or SMC.');
      throw error;
    }
  });
  return { ...parts[0], mixture: { atoms, rest: parts.slice(1) } };
}

/** The gradient of log-sum-exp is the conditional mean of the component
 * gradients. Zero-mass components have no gradient contribution. */
function mixTargets(parts: any[], atoms: Record<string, any>[]) {
  const base = parts[0];
  const scores = (q: Float64Array) => parts.map(p => p.score(q));
  return {
    ...base,
    score: (q: Float64Array) => logSumExp(scores(q)),
    valueGrad(q: Float64Array) {
      const terms = parts.map(p => p.valueGrad(q, true));
      const max = Math.max(...terms.map(t => t.value));
      const grad = new Float64Array(base.dimension);
      if (!Number.isFinite(max)) return { value: max, grad };
      let mass = 0;
      for (const term of terms) {
        const w = Math.exp(term.value - max);
        if (!w) continue;
        mass += w;
        for (let j = 0; j < grad.length; j++) grad[j] += w * term.grad[j];
      }
      for (let j = 0; j < grad.length; j++) grad[j] /= mass;
      return { value: max + Math.log(mass), grad };
    },
    drawPoint(q: Float64Array, random: () => number) {
      const mass = scores(q);
      if (!Number.isFinite(logSumExp(mass))) throw Error('The discrete posterior has no finite positive mass.');
      const atom = atoms[multinomialResample(mass, 1, random)[0]];
      return Object.assign(base.constrain(q), atom);
    },
  };
}

module.exports = { prepareMixed, mixTargets };
