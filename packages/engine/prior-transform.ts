// packages/engine/prior-transform.ts
'use strict';
// Unit-cube prior transform T:[0,1]^d → θ for nested sampling. Walks the prior's
// latents in declaration (= topological) order; for each, expands its measure IR,
// unwraps to a base distribution, resolves that dist's params in a running env
// holding already-realised parents (via sampler.evaluateExpr — the same param
// resolution the density path uses), and maps the latent's cube coordinate(s)
// through the inverse-CDF ladder. The transform must push uniform cube volume
// to the normalized prior; it need not be one-to-one (sorting is many-to-one).
const orchestrator = require('./orchestrator.ts');
const sampler      = require('./sampler.ts');
const modelSpec    = require('./model-spec.ts');
const { quantile, hasQuantile } = require('./inverse-cdf.ts');
const { truncatedQuantile } = require('./forward-cdf.ts');
const { regionBounds } = require('./transforms.ts');
const { orderedDerivedBindings, collectSelfRefs } = require('./ir-shared.ts');
const { recognizeCompositeIidDraw } = require('./composite-prior.ts');
const { recordDerivedFailure, derivedFailureOf } = require('./derived-failures.ts');
const valueLib     = require('./value.ts');

// Evaluate a param IR to a number in env. A failure names `what` and the
// cause, or the derived binding whose failure left a ref unbound.
function evalParam(ir: any, env: Record<string, any>, what: string): number {
  try {
    const v = sampler.evaluateExpr(ir, env);
    return typeof v === 'number' ? v : +v;
  } catch (err: any) {
    const cause = derivedFailureOf(err, env) ?? (err?.message ?? String(err));
    throw new Error(`prior-transform: cannot resolve ${what}: ${cause}`);
  }
}

// Evaluate a truncation bound IR — handles the ±inf sentinel that a plain
// evaluateExpr can't (there's no numeric literal for infinity in the IR). An
// infinite bound is legitimate and returns ±Infinity; a bound that fails to
// resolve to a finite number (unresolvable param, or NaN) throws rather than
// silently falling back to a sentinel — the nested-sampling invariant demands
// the transform fail loudly, never mis-map a coordinate (see resolveParams,
// which throws the same way on an unresolvable dist param).
function evalBound(ir: any, env: Record<string, any>): number {
  if (ir && ir.kind === 'const' && ir.name === 'inf') return Infinity;
  if (ir && ir.kind === 'call' && ir.op === 'neg' && ir.args && ir.args[0] && ir.args[0].kind === 'const' && ir.args[0].name === 'inf') return -Infinity;
  const v = evalParam(ir, env, 'truncate bound');
  if (Number.isNaN(v)) throw new Error('prior-transform: cannot resolve truncate bound: it is not a number');
  return v;
}

// A vector plan's realised value as flat storage. A pushfwd that changes the
// variate's rank has no plan here, so it refuses.
function asVector(y: any): Float64Array {
  if (y instanceof Float64Array) return y;
  if (Array.isArray(y) && y.every((v) => typeof v === 'number')) return Float64Array.from(y);
  if (y && Array.isArray(y.shape) && y.shape.length === 1 && y.data) return Float64Array.from(y.data);
  throw new Error('prior-transform: a pushfwd of a vector base must return a vector');
}

// Map a base distribution's arg IRs → the params object the ladder expects.
// Positional-arg convention per dist (matches inverse-cdf.ts param field names).
const ARG_NAMES: Record<string, string[]> = {
  Normal: ['mu', 'sigma'], LogNormal: ['mu', 'sigma'], Exponential: ['rate'],
  Uniform: ['lo', 'hi'], Beta: ['alpha', 'beta'], Gamma: ['shape', 'rate'],
  HalfNormal: ['sigma'], HalfCauchy: ['scale'], Cauchy: ['location', 'scale'],
  Logistic: ['mu', 's'], Weibull: ['shape', 'scale'], Rayleigh: ['scale'],
  Pareto: ['shape', 'scale'],
  Laplace: ['location', 'scale'], Dirac: ['value'], InverseGamma: ['shape', 'scale'],
  StudentT: ['nu'], ChiSquared: ['k'],
};
// Resolve a distribution's params from its call node. A call carries EITHER
// positional `args` (`Gamma(4, 2)`) OR by-name `kwargs` (`Gamma(shape=4,
// rate=2)`) — resolve each declared param name from `kwargs[name]` when present,
// else the positional slot. `node` is the `{op, args?, kwargs?}` call IR.
function resolveParams(distOp: string, node: any, env: Record<string, any>): any {
  // Uniform's sole parameter is a support set (§08), including when it is
  // nested under truncate. Its quantile/CDF helpers consume the endpoints.
  if (distOp === 'Uniform') {
    const support = require('./let-view.ts').topOf(node.kwargs?.support ?? node.args?.[0]);
    if (support?.kind !== 'call' || support.op !== 'interval') {
      throw new Error('prior-transform: Uniform expects interval(lo,hi) support');
    }
    return { lo: evalBound(support.args[0], env), hi: evalBound(support.args[1], env) };
  }
  const names = ARG_NAMES[distOp];
  if (!names) throw new Error(`prior-transform: unsupported base distribution '${distOp}'`);
  const kwargs = node && node.kwargs, args = (node && node.args) || [];
  // §04. Let the constructor bind a single record argument by field name.
  if (names.length > 1 && args.length === 1 && !Object.keys(kwargs || {}).length) {
    const values = sampler.resolveParams(node, sampler.lookupDistribution(node), env);
    return Object.fromEntries(names.map((name, i) => [name, +values[i]]));
  }
  const q: any = {};
  for (let i = 0; i < names.length; i++) {
    const ir = (kwargs && kwargs[names[i]] != null) ? kwargs[names[i]] : args[i];
    q[names[i]] = evalParam(ir, env, `param '${names[i]}' of ${distOp}`);
  }
  return q;
}

// Resolve a `Dirichlet(alpha)` call's concentration vector in `env`.
function resolveAlpha(measureIR: any, env: Record<string, any>): number[] {
  const ir = (measureIR.kwargs && measureIR.kwargs.alpha) || (measureIR.args && measureIR.args[0]);
  if (!ir) throw new Error('prior-transform: Dirichlet has no alpha argument');
  const v = sampler.evaluateExpr(ir, env);
  const arr = Array.isArray(v) ? v
    : (v && v.data) ? Array.from(v.data as Float64Array) : null;
  if (!arr || arr.length < 2) throw new Error('prior-transform: Dirichlet alpha must resolve to a vector of length ≥ 2');
  return arr.map(Number);
}

// A per-latent plan: how many cube coords it consumes and how to realise it from
// (coords, env). Built once per latent; `realise` returns the latent's value and
// its cube-coord count. Extended by later tasks (iid/truncate/pushfwd/composite).
// A plan carrying `sizeVec`/`realiseVec` realises its WHOLE value at once — the
// shape a `Dirichlet` needs, whose K−1 cube coordinates map jointly onto K
// constrained ones.
interface LatentPlan {
  count: number;
  /** Present only on a vector plan: cube-coord count and constrained width. */
  sizeVec?: (env: Record<string, any>) => { coords: number; width: number };
  /** Set from `sizeVec` at build time. */
  width?: number;
  realise: (u: Float64Array, off: number, env: Record<string, any>, localIdx?: number) => number;
  /** Present only on a vector plan: realises the whole value at once. */
  realiseVec?: (u: Float64Array, off: number, env: Record<string, any>) => Float64Array;
}

function planLatent(measureIR: any, ctx: any): LatentPlan {
  if (measureIR.kind !== 'call') throw new Error('prior-transform: non-call measure IR');
  const op = measureIR.op;
  if (op === 'tilt') {
    const tilt = require('./tilt.ts');
    const law = measureIR.tiltLaw || tilt.exactLaw(measureIR);
    if (law?.kind !== 'iidNormal') {
      throw new Error('nested backend: tilt prior transform supports iid Normal on ordered/zerosum sets');
    }
    const { n, set } = law;
    return {
      count: 0,
      sizeVec: () => ({ coords: set === 'ordered' ? n : n - 1, width: n }),
      realise: () => { throw new Error('prior-transform: tilt is a vector plan'); },
      realiseVec: (u, off, env) => {
        const mu = evalParam(law.mu, env, "param 'mu' of Normal");
        const sigma = evalParam(law.sigma, env, "param 'sigma' of Normal");
        // The zero-sum law loses its common mean, but an invalid source Normal
        // remains invalid. Resolve both parameters after the parent cube draws.
        tilt.checkParameters(mu, sigma);
        const x = new Float64Array(n);
        if (set === 'ordered') {
          for (let i = 0; i < n; i++) x[i] = quantile('Normal', u[off + i], { mu, sigma });
          tilt.transform(x, set);
        } else {
          // Orthonormal Helmert columns map n−1 independent Normals to the
          // conditional covariance sigma²(I−11ᵀ/n). The backward sum applies
          // that map in O(n), without allocating an n×(n−1) matrix.
          let sum = 0;
          for (let j = n - 1; j > 0; j--) {
            const z = quantile('Normal', u[off + j - 1], { mu: 0, sigma }) / Math.sqrt(j * (j + 1));
            x[j] = sum - j * z;
            sum += z;
          }
          x[0] = sum;
        }
        return x;
      },
    };
  }
  if (op === 'Dirichlet') {
    // Spec §08 "Dirichlet": canonical transport to/from standard uniform is the
    // Connor–Mosimann stick-breaking map — "the i-th break is
    // Beta(alpha_i, sum_{j>i} alpha_j), accumulated by stick-breaking onto
    // stdsimplex(n)". Each beta quantile consumes one cube coordinate, for
    // K−1 coordinates in total.
    return {
      count: 0,                                        // set from sizeVec at build time
      sizeVec: (env) => {
        const K = resolveAlpha(measureIR, env).length;
        return { coords: K - 1, width: K };
      },
      realise: () => { throw new Error('prior-transform: Dirichlet is a vector plan'); },
      realiseVec: (u, off, env) => {
        const alpha = resolveAlpha(measureIR, env);
        const K = alpha.length;
        const p = new Float64Array(K);
        let remaining = 1;
        for (let i = 0; i < K - 1; i++) {
          let tail = 0;
          for (let j = i + 1; j < K; j++) tail += alpha[j];
          const z = quantile('Beta', u[off + i], { alpha: alpha[i], beta: tail });
          p[i] = remaining * z;
          remaining -= p[i];
        }
        p[K - 1] = remaining > 0 ? remaining : 0;
        return p;
      },
    };
  }
  if (op === 'Uniform') {
    // Uniform has an exact affine quantile; resolve its support in the same
    // place as the truncated-Uniform plan below.
    return {
      count: 1,
      realise: (u, off, env) => {
        const { lo, hi } = resolveParams(op, measureIR, env);
        return lo + u[off] * (hi - lo);
      },
    };
  }
  if (hasQuantile(op) || ARG_NAMES[op]) {
    // Scalar base distribution: one coord.
    return {
      count: 1,
      realise: (u, off, env) => {
        const params = resolveParams(op, measureIR, env);
        return quantile(op, u[off], params);
      },
    };
  }
  if (op === 'iid') {
    const inner = measureIR.args[0];
    const nVal = measureIR.args[1];
    const n = (nVal && nVal.kind === 'lit') ? nVal.value : null;
    if (!Number.isInteger(n) || n <= 0) throw new Error('prior-transform: iid size must be a positive integer literal');
    const innerPlan = planLatent(inner, ctx);     // recurse — inner is a base dist (or truncate/pushfwd via later tasks)
    if (innerPlan.count !== 1 || typeof innerPlan.realiseVec === 'function') {
      throw new Error('prior-transform: iid inner measure must be scalar per element');
    }
    // A vector plan even at n = 1: iid(D, 1) is a length-1 vector (spec §06).
    return {
      count: n,
      realise: () => { throw new Error('prior-transform: iid is a vector plan'); },
      realiseVec: (u, off, env) => {
        const x = new Float64Array(n);
        for (let i = 0; i < n; i++) x[i] = innerPlan.realise(u, off + i, env);
        return x;
      },
    };
  }

  if (op === 'normalize') {
    return planLatent(measureIR.args[0], ctx);   // normalizing a truncation → its truncated quantile
  }
  if (op === 'truncate') {
    const D = measureIR.args[0];
    const region = require('./let-view.ts').topOf(measureIR.args[1]);
    if (!D || D.kind !== 'call' || !ARG_NAMES[D.op]) throw new Error(`prior-transform: truncate base '${D && D.op}' unsupported`);
    return {
      count: 1,
      realise: (u, off, env) => {
        const params = resolveParams(D.op, D, env);
        const bounds = regionBounds(region, (bound: any) => evalBound(bound, env));
        if (!bounds) throw new Error('prior-transform: truncate region must be a real interval');
        const [lo, hi] = bounds;
        if (!(lo <= hi)) throw new Error(`prior-transform: truncate lo>hi (lo=${lo},hi=${hi})`);
        return truncatedQuantile(D.op, u[off], params, lo, hi);
      },
    };
  }

  if (op === 'pushfwd') {
    const fnRef = measureIR.args[0];
    const base = measureIR.args[1];
    const basePlan = planLatent(base, ctx);
    const vectorBase = typeof basePlan.realiseVec === 'function';
    if (!vectorBase && basePlan.count !== 1) throw new Error('prior-transform: pushfwd base must be scalar');
    // The forward function is a `functionof` binding referenced by name — for a
    // bare `pushfwd(fn(...), D)`, args[0] IS that binding. For `locscale(D, loc,
    // scale)` (the non-centered reparameterisation, ubiquitous in hierarchical
    // models), args[0] is instead a `bijection` binding whose FIRST arg is the
    // forward `functionof` (args[1] is the inverse). Unwrap that one hop.
    const fb = ctx.bindings && ctx.bindings.get && ctx.bindings.get(fnRef && fnRef.name);
    let fir = fb && (fb.ir || fb.node || fb);
    // A lifted MvNormal or matrix-scale bijection carries an identity fn(_)
    // stub as its forward; only the registry map is real.
    if (fb && fb.bijection && fb.bijection.stubForward) {
      if (!vectorBase) {
        throw new Error(`prior-transform: the '${fb.bijection.registryName}' registry bijection `
          + `needs a vector base`);
      }
      const bij = fb.bijection;
      return {
        count: basePlan.count,
        realise: () => { throw new Error('prior-transform: registry pushfwd is a vector plan'); },
        realiseVec: (u, off, env) => asVector(
          sampler._internal.registryForward(bij, fnRef.name, basePlan.realiseVec!(u, off, env), env)),
      };
    }
    if (fir && fir.op === 'bijection' && fir.args && fir.args[0] && fir.args[0].name) {
      const fwd = ctx.bindings.get(fir.args[0].name);
      fir = fwd && (fwd.ir || fwd.node || fwd);
    }
    if (!fir || fir.op !== 'functionof' || !fir.body || !fir.params || !fir.params[0]) {
      throw new Error(`prior-transform: cannot resolve pushfwd forward function '${fnRef && fnRef.name}'`);
    }
    const placeholder = fir.params[0];
    const body = fir.body;
    if (vectorBase) {
      return {
        count: basePlan.count,
        realise: () => { throw new Error('prior-transform: pushfwd of a vector base is a vector plan'); },
        // The variate is bound as a Value: an array-domain op such as `neg`
        // evaluates a Value whole and gives null for a plain JS array.
        realiseVec: (u, off, env) => asVector(sampler.evaluateExpr(body, Object.assign({}, env,
          { [placeholder]: valueLib.vector(Float64Array.from(basePlan.realiseVec!(u, off, env))) }))),
      };
    }
    return {
      count: 1,
      realise: (u, off, env) => {
        const baseVal = basePlan.realise(u, off, env);
        const y = sampler.evaluateExpr(body, Object.assign({}, env, { [placeholder]: baseVal }));
        return typeof y === 'number' ? y : +y;
      },
    };
  }

  throw new Error(`nested backend: prior form '${op}' is not yet supported by the nested prior transform`);
}

function buildPriorTransform(ctx: any, d: any, marginal = false) {
  if (!d || d.kind !== 'bayesupdate') throw new Error('buildPriorTransform: derivation must be kind=bayesupdate');
  const sources = modelSpec.priorLatentSources(d, ctx);
  if (sources.length === 0) throw new Error('buildPriorTransform: prior has no stochastic draws');
  const leaf = modelSpec.enumerateLatents(d, ctx);
  const shapeOf: Record<string, any> = {};
  const supportOf: Record<string, any> = {};
  for (const l of leaf) {
    shapeOf[l.name] = l.shape;
    supportOf[l.name] = l.support;
  }

  // Fixed-value env seed (data constants).
  const fixedEnv: Record<string, any> = {};
  if (ctx.fixedValues) ctx.fixedValues.forEach((v: any, k: string) => { fixedEnv[k] = v; });

  // A prior parameter may depend on an earlier draw through a derived
  // value. Resolve only the inputs of this latent, after its parents exist.
  function resolveInputs(env: Record<string, any>, inputs: { name: string; ir: any }[]): void {
    for (const db of inputs) {
      if (Object.prototype.hasOwnProperty.call(env, db.name)) continue;
      try { env[db.name] = sampler.evaluateExpr(db.ir, env); } catch (err) { recordDerivedFailure(env, db.name, err); }
    }
  }

  // Coerce a resolved value (JS array | Value{shape,data} | scalar) to a flat JS array.
  function asArr(x: any): number[] {
    if (Array.isArray(x)) return x;
    if (x && x.data && (x.data instanceof Float64Array || Array.isArray(x.data))) return Array.from(x.data);
    return [x];
  }

  // A composite-iid draw (kernel-broadcast over a user function returning an
  // iid block, e.g. `p ~ beta_row_K.(a,b)` where each row has its own params)
  // has no single measure IR `planLatent` can walk — `enumerateLatents`
  // reports it as a fromPool placeholder shape (dims:[0], not the real size).
  // Build its plan directly from the recognizer: `comp.D` is the inner iid
  // axis length (N); `G` (row count) is the length of the first resolved
  // sub-param vector. The block is [G,D] row-major — element `i` maps to row
  // `g = ⌊i/D⌋`, whose per-row params come from `comp.sub[name][g]`.
  function makeCompositePlan(comp: any, buildEnv: Record<string, any>) {
    const D = comp.D;
    const g0 = asArr(sampler.evaluateExpr(comp.sub[comp.paramNames[0]], buildEnv));
    const G = g0.length;
    return {
      count: G * D,
      realise: (u: Float64Array, off: number, env: Record<string, any>, localIdx?: number) => {
        const g = Math.floor((localIdx || 0) / D);
        const rowParams: any = {};
        for (const pn of comp.paramNames) {
          const pv = asArr(sampler.evaluateExpr(comp.sub[pn], env));
          rowParams[pn] = pv[g < pv.length ? g : pv.length - 1];
        }
        return quantile(comp.distOp, u[off], rowParams);
      },
    };
  }

  const plans: Array<{ name: string; plan: LatentPlan; inputs: { name: string; ir: any }[] }> = [];
  const latentNames: string[] = [];
  const coordSupports: any[] = [];
  let dim = 0;
  for (const { latentName, measureName, measureIR } of sources) {
    const comp = recognizeCompositeIidDraw(measureName, ctx);
    const measure = comp ? null : measureIR || orchestrator.expandMeasure(measureName,
      { derivations: ctx.derivations, bindings: ctx.bindings });
    // A normalised counting factor integrates to one given its parents.
    // The remaining prior is still a cube transform unless a continuous
    // child needs that missing parent. Other factors need their own transform.
    if (marginal && supportOf[latentName]?.kind === 'integer') {
      let base = measure;
      while (base?.op === 'iid') base = base.args[0];
      if (!orchestrator.DISCRETE_DISTRIBUTIONS.has(base?.op)) {
        const mass = require('./normalize-mass.ts').totalMassExpr(measure);
        if (!mass || require('./ir-shared.ts').resolveConstant(mass, ctx.bindings, new Set(), ctx.fixedValues) !== 1)
          throw Error(`nested backend: cannot marginalise the prior of '${latentName}' in the unit cube`);
      }
      continue;
    }
    const refs = new Set<string>();
    for (const ir of comp ? Object.values(comp.sub) : [measure]) {
      for (const name of collectSelfRefs(ir, true)) refs.add(name);
    }
    const inputs = orderedDerivedBindings(ctx, undefined, refs);
    if (marginal) {
      for (const binding of inputs) for (const name of collectSelfRefs(binding.ir, true)) refs.add(name);
      for (const name of refs) {
        if (supportOf[name]?.kind === 'integer')
          throw Error(`nested backend: the prior of '${latentName}' depends on discrete '${ctx.bindings.get(name)?.closureOf ?? name}'. Use SMC instead.`);
      }
    }
    const seedEnv = { ...fixedEnv };
    if (comp) resolveInputs(seedEnv, inputs);
    const plan: LatentPlan = comp ? makeCompositePlan(comp, seedEnv) : planLatent(measure, ctx);
    // A vector plan (Dirichlet) consumes fewer cube coords than the constrained
    // width it produces; size both from the seed env.
    if (typeof plan.sizeVec === 'function') {
      resolveInputs(seedEnv, inputs);
      const { coords, width } = plan.sizeVec(seedEnv);
      plan.count = coords;
      plan.width = width;
    }
    plans.push({ name: latentName, plan, inputs });
    latentNames.push(latentName);
    for (let i = 0; i < plan.count; i++) coordSupports.push(supportOf[latentName] || { kind: 'real' });
    dim += plan.count;
  }

  function transform(u: Float64Array): Record<string, any> {
    const env: Record<string, any> = Object.assign({}, fixedEnv);
    const rec: Record<string, any> = {};
    let off = 0;
    for (const { name, plan, inputs } of plans) {
      resolveInputs(env, inputs);
      if (typeof plan.realiseVec === 'function') {
        const v = plan.realiseVec(u, off, env);
        rec[name] = v; env[name] = Array.from(v);
      } else if (plan.count === 1) {
        const x = plan.realise(u, off, env);
        rec[name] = x; env[name] = x;
      } else {
        const v = new Float64Array(plan.count);
        for (let i = 0; i < plan.count; i++) v[i] = plan.realise(u, off + i, env, i);
        rec[name] = v; env[name] = Array.from(v);
      }
      off += plan.count;
    }
    return rec;
  }

  return { dim, latentNames, coordSupports, transform };
}
module.exports = { buildPriorTransform };
