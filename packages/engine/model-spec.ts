'use strict';

// model-spec.ts — build a ModelView spec from a classified 'bayesupdate'
// derivation for the backend:'mh' posterior path.
//
// buildPosteriorSpec(d, ctx) → { latents, logLikelihood }
//
// `latents` — transitively-required `draw`-type bindings of the prior,
// each carrying distOp, resolved scalar params, support, and discrete flag.
// Walks the prior's effective dependencies in topological order and uses
// classifyForChain + lowerExpr to extract distIR.
//
// `logLikelihood(theta)` — synchronously scores the likelihood body at a
// single theta point using density.logDensityN with refArrays built from
// theta. Uses the body obtained from clm.lowerMeasure (the same lowering
// matBayesupdate uses for the IS path, so identical boundary coverage).

import type { IRNode } from './engine-types';

const orchestrator = require('./orchestrator.ts');
const transforms    = require('./transforms.ts');
const { numel } = require('./value.ts');
const density       = require('./density.ts');
const clm           = require('./clm.ts');
const { isEngineLimitation } = require('./limitations.ts');
const sampler       = require('./sampler.ts');

const { collectSelfRefs } = require('./ir-shared.ts');
const { lowerExpr }             = require('./lower.ts');
const { DISCRETE_DISTRIBUTIONS } = orchestrator;
const bijReg                    = require('./bijection-registry.ts');

/** §04: the source dependencies of draw(lawof(...)) include the old
 * draws, but none of them is a parent of the fresh draw. Follow lifted
 * measure aliases only, stopping at the reification. */
function isReifiedLaw(measure: any, bindings: any): boolean {
  const seen = new Set<string>();
  while (measure?.kind === 'ref' && measure.ns === 'self' && !seen.has(measure.name)) {
    seen.add(measure.name);
    measure = bindings.get(measure.name)?.ir;
  }
  return measure?.op === 'lawof';
}

/** The prior scorer and quantile transform consume ordinary measure IR.
 * Preserve a closed scalar marginal (§06) before either expands the draw
 * to its conditional distribution. */
function freshMeasure(name: string, ctx: any, augment?: (names: string[]) => boolean): any {
  const node = clm.lowerMeasure(name, ctx, { density: true });
  // The standalone marginal integrates the caller's draws as well as
  // private ancestors. A joint prior needs the conditional at those draws.
  const inputs = node?.inputs.filter((i: any) => i.source.kind === 'shared') ?? [];
  const conditional = inputs.some((i: any) => !ctx.bindings.get(i.source.ref)?.absorbedByLaw);
  if (augment && (conditional || node?.reduce?.method === 'refuse' || node?.reduce?.method === 'analytic-enumeration' || node?.repeated || node?.body?.op === 'joint')) {
    const parents = new Set<string>();
    for (const { source } of inputs) {
      for (const n of collectDrawNames(source.ref, ctx)) parents.add(n);
    }
    if (parents.size && augment([...parents])) return node.body;
  }
  if (!node || node.densityRefusal || node.repeated || node.factors || node.mc) {
    throw new Error(`prior draw '${name}' requires a marginal: ${node?.densityRefusal || 'unsupported law'}`);
  }
  if (!node.reduce) return node.body;
  const r = node.reduce;
  const g = r.gaussian;
  const scalar = (b: any) => !b.meanIn && b.mean.length === 1;
  const normal = (b: any) => ({ kind: 'call', op: 'Normal', args: [
    { kind: 'lit', value: b.mean[0] }, { kind: 'lit', value: Math.sqrt(b.cov[0][0]) },
  ] });
  if (r.method === 'analytic-gaussian' && !g.labels && scalar(g)) return normal(g);
  if (r.method === 'analytic-mixture' && !g.labels && g.mixture.every(scalar)) {
    return { kind: 'call', op: 'superpose', args: g.mixture.map((b: any) => ({
      kind: 'call', op: 'logweighted', args: [{ kind: 'lit', value: b.logw }, normal(b)],
    })) };
  }
  throw new Error(`prior draw '${name}' requires a marginal: ${r.reason || r.method}`);
}

// Collect transitively-required `draw`-type bindings of `rootName`.
// Visits dependencies before their draws, including synthesized marginals.
// For each draw-type binding, extracts distIR via classifyForChain (same accessor
// used at orchestrator.ts:244), resolves scalar params via orchestrator.resolveIRToValue,
// and looks up support via transforms.supportOf.
function collectLatents(rootName: string, ctx: any): any[] {
  const bindings = ctx.bindings;
  const fixedValues = ctx.fixedValues || new Map();
  const latents: any[] = [];

  function visit(name: string) {
    const b = bindings.get(name);
    const fresh = isReifiedLaw(b.ir?.args?.[0], bindings);
    if (b.type === 'draw') {
      // Lower the RHS (same as orchestrator.ts:228).
      let rhsIR: IRNode | null = null;
      try {
        rhsIR = lowerExpr(b.effectiveValue || b.node.value);
      } catch (err: any) {
        throw new Error(`latent '${name}' could not be lowered: ${err?.message ?? String(err)}`);
      }

      // Classify to extract distIR (same call as orchestrator.ts:244).
      const orc = require('./orchestrator.ts');
      const stepKind = fresh ? { kind: 'sample', distIR: freshMeasure(name, ctx) }
        : orc._internal.classifyForChain(b, rhsIR, bindings);
      if (!stepKind || stepKind.kind !== 'sample') return;
      const distIR = stepKind.distIR;

      // Resolve scalar params from distIR.kwargs (same lookup resolveIRToValue uses).
      const params: Record<string, any> = {};
      if (distIR.kwargs && typeof distIR.kwargs === 'object') {
        for (const [k, expr] of Object.entries(distIR.kwargs)) {
          try {
            params[k] = orchestrator.resolveIRToValue(
              expr as any, bindings, fixedValues,
            );
          } catch (_) { /* leave unresolved */ }
        }
      }
      // Positional args (e.g. Normal(0, 1) without kwargs).
      if (distIR.args && Array.isArray(distIR.args) && distIR.args.length > 0
          && Object.keys(params).length === 0) {
        for (let i = 0; i < distIR.args.length; i++) {
          try {
            params[String(i)] = orchestrator.resolveIRToValue(
              distIR.args[i], bindings, fixedValues,
            );
          } catch (_) { /* leave unresolved */ }
        }
      }

      const discrete = DISCRETE_DISTRIBUTIONS && DISCRETE_DISTRIBUTIONS.has(distIR.op);
      let support: any = null;
      if (!discrete) {
        // Uniform's bounds live in its support SET, which supportOf cannot
        // read from resolved scalar params — extract them from the IR.
        if (distIR.op === 'Uniform') {
          support = uniformSupportFromDistIR(distIR, bindings, fixedValues);
        }
        if (!support) {
          try {
            support = transforms.supportOf(distIR.op, params);
          } catch (_) {
            // Unknown distribution: mark discrete to force refusal downstream.
            latents.push({ name, distOp: distIR.op, params, support: null, discrete: true });
            return;
          }
        }
      }
      latents.push({ name, distOp: distIR.op, params, support, discrete: !!discrete });
    }
  }

  for (const name of collectDrawNames(rootName, ctx)) visit(name);
  return latents;
}

// Build { latents, logLikelihood } from a classified 'bayesupdate' derivation
// and the materialiser ctx. Called by the matBayesupdate MH branch.
//
// Real accessor names confirmed against the codebase:
//   orchestrator.resolveIRToValue  — ir-shared.ts:214, re-exported at orchestrator.ts:523
//   binding.deps                   — orchestrator.ts:217 (confirmed field name)
//   classifyForChain               — orchestrator.ts:244, _internal export
//   d.bodyIR / d.bodyName          — derivations.ts:3758–3765 (classifyBayesupdate return)
//   d.paramKwargs                  — same (the kernel's parametric input names)
//   clm.lowerMeasure(body, ctx, {derivation:d}) — mat-density.ts:165 (IS path)
//   density.logDensityN(ir, value, refArrays, count, opts) — density.ts:2407
function buildPosteriorSpec(d: any, ctx: any): { latents: any[]; logLikelihood: (theta: any) => number } {
  const latents = collectLatents(d.from, ctx);
  for (const l of latents) {
    if (l.discrete) {
      throw new Error(
        `backend 'mh' (continuous): latent '${l.name}' is discrete (${l.distOp}); `
        + `use backend 'is' or a discrete MH path`,
      );
    }
  }

  // Resolve the observation value (same call as mat-density.ts:169).
  const observed = orchestrator.resolveIRToValue(d.obsIR, ctx.bindings, ctx.fixedValues || new Map());

  // Lower the likelihood body once (same as mat-density.ts:165, IS path).
  // lowerMeasure expands bodyIR/bodyName, inlines derived value bindings,
  // and declares the kernel's parametric inputs as boundary inputs (the
  // boundary-feeding fix, audit §3 / H1/H6). node.body is ready for
  // density.logDensityN with refArrays feeding the boundary inputs.
  const node = clm.lowerMeasure(d.bodyIR || d.bodyName, ctx, { derivation: d });
  if (!node) {
    throw new Error('buildPosteriorSpec: cannot expand the likelihood body into measure IR');
  }

  // The kernel's parametric input names (boundary names in node.body).
  // d.paramKwargs are the call-site names (confirmed: derivations.ts:3649–3651).
  const paramNames: string[] = d.paramKwargs || [];

  function logLikelihood(theta: any): number {
    // Build refArrays: each latent's current value as a Float64Array(1).
    // The density walker resolves boundary refs from refArrays per atom (count=1).
    const refArrays: Record<string, Float64Array> = {};
    for (const nm of paramNames) {
      if (!(nm in theta)) {
        throw new Error(
          `logLikelihood: required kernel kwarg '${nm}' has no corresponding `
          + `latent value in theta (available: ${Object.keys(theta).join(', ') || '(none)'}). `
          + `Kwarg names must match latent names in the model.`,
        );
      }
      const val = theta[nm];
      refArrays[nm] = Float64Array.from([typeof val === 'number' ? val : 0]);
    }
    // A throw is not a zero density, so it surfaces instead of -Infinity.
    let logps: any;
    try {
      logps = density.logDensityN(node.body, observed, refArrays, 1, {});
    } catch (err: any) {
      if (err?.undefinedNormalize || err?.modelRefusal || isEngineLimitation(err)) throw err;
      throw new Error(`the likelihood failed to evaluate: ${err?.message ?? String(err)}`);
    }
    const lp = logps[0];
    return Number.isFinite(lp) ? lp : -Infinity;
  }

  return { latents, logLikelihood };
}

// ---------------------------------------------------------------------------
// enumerateLatents(d, ctx) — new vector-aware latent enumerator for the
// async ModelView path.  Uses d.paramKwargs (the kernel's parametric input
// names — confirmed at derivations.ts:3649-3651) as the ordered latent list.
//
// Key insight: latent derivations may be alias chains (e.g. theta → __anon5
// (iid) → __anon4 (sample)); tau may be alias → normalize → truncate →
// sample.  We walk the chain to find the effective kind (iid or scalar) and
// to determine the support.
//
// For each param name:
//   • Effective kind is 'iid'  → vector with dims from the iid derivation
//   • Otherwise               → scalar
//
// Support: walkDerivChainForSupport follows alias/normalize links and reads
// the setDescr from a truncate node (positive/interval) or falls back to
// supportOf on the leaf distribution.
// ---------------------------------------------------------------------------

// A `Uniform` draw's support is the SET passed as its `support` argument
// (spec 08-distributions "Uniform"): `Uniform(interval(0.1, 20))` is supported
// on [0.1, 20]. transforms.supportOf cannot recover it — resolveIRToValue
// throws on an `interval` call ("not evaluable"), so the bounds must be read
// from the distribution IR's support arg here. Resolves the interval's two
// endpoint exprs (which DO resolve — they are literals or fixed bindings).
// Returns { kind:'interval', a, b } for a finite interval, else null (caller
// falls back). `bindings`/`fixedValues` may be undefined when no resolution
// context is threaded through; literal endpoints still resolve.
function uniformSupportFromDistIR(distIR: any, bindings: any, fixedValues: any): any {
  if (!distIR) return null;
  const supIR = (distIR.kwargs && distIR.kwargs.support)
    || (Array.isArray(distIR.args) && distIR.args.length > 0 ? distIR.args[0] : null);
  if (!supIR) return null;
  const fv = fixedValues || new Map();
  let bounds: [number, number] | null = null;
  try {
    // Shared region parser (transforms.regionBounds) recognises interval(...)
    // and the region consts; endpoints resolve in the orchestrator's context.
    bounds = transforms.regionBounds(
      supIR, (a: any) => orchestrator.resolveIRToValue(a, bindings, fv));
  } catch (_) { return null; }       // unresolvable endpoint
  if (!bounds) return null;          // not a recognised region
  const [lo, hi] = bounds;
  // A Uniform needs a finite, non-degenerate interval (0 < λ(S) < ∞); a
  // half-line/real region (posreals, reals) is improper — fall back rather
  // than hand the transform infinite bounds.
  if (Number.isFinite(lo) && Number.isFinite(hi) && hi > lo) {
    return { kind: 'interval', a: lo, b: hi };
  }
  return null;
}

// Image support of pushfwd(f, base) for a MONOTONE elementary f, derived by
// probing f over the base support's bounds. The samplers explore an
// unconstrained ℝ mapped onto the latent's support; if a pushfwd latent's
// support is left at the default `real` (e.g. the Pareto `pushfwd(0.1·exp,
// Exponential)` whose true support is [0.1, ∞)), the unconstraining transform
// is the identity and the chain proposes out-of-support points where the prior
// density is −∞ — chains stall and SMC's β=0 cloud loses all mass. Returns a
// support object, or null when the image can't be confidently derived
// (non-monotone, NaN, unknown base) → the caller falls back to `real` (never
// worse than the pre-existing default).
//
// Symbolic exact-bounds path (hardening): first attempts bijection-registry
// invertExpr on fnBody to confirm the function is a provably invertible
// elementary bijection. If successful, the bijectivity check is exact (no
// heuristic multi-point probe) and finite base bounds yield exact closed image
// bounds via direct f evaluation. The numeric magnitude-probe is kept as the
// fallback for infinite base ends and for functions invertExpr cannot handle.
function pushfwdImageSupport(fnBody: any, paramName: string, baseSupport: any): any {
  const f = (x: number): number => {
    try { const v = sampler.evaluateExpr(fnBody, { [paramName]: x }); return typeof v === 'number' ? v : NaN; }
    catch (_) { return NaN; }
  };
  let blo: number, bhi: number;
  if (baseSupport.kind === 'positive') { blo = 0; bhi = Infinity; }
  else if (baseSupport.kind === 'interval') { blo = baseSupport.a; bhi = baseSupport.b; }
  else if (baseSupport.kind === 'real') { blo = -Infinity; bhi = Infinity; }
  else return null;

  // --- Symbolic exact-bounds path ---
  // invertExpr with the %local namespace used for fn-body parameters.
  const freeRef = { name: paramName, ns: '%local' };
  const outputValue = { kind: 'lit', value: 0 };   // placeholder; only bijectivity matters here
  const invResult = bijReg.invertExpr({ outputExpr: fnBody, freeRef, outputValue });

  if (invResult != null) {
    // Function is a provably-invertible elementary bijection.
    // Determine monotonicity direction with two evaluation points.
    const xl = Number.isFinite(blo) ? blo : -1;
    const xh = Number.isFinite(bhi) ? bhi : 1;
    if (!(xh > xl)) return null;
    const fLo = f(xl), fHi = f(xh);
    if (!Number.isFinite(fLo) || !Number.isFinite(fHi)) return null;
    const inc = fHi > fLo;

    // Image bound at one base end. Finite base end → exact f(end). Infinite
    // base end → numeric magnitude-probe (same heuristic as the fallback path,
    // retained because determining the asymptotic limit symbolically would
    // require annotating the ELEMENTARY_BIJECTIONS table with limit behaviour).
    function imageEndSym(bound: number, dir: number): any {
      if (Number.isFinite(bound)) {
        const v = f(bound);
        return Number.isFinite(v) ? { v } : null;
      }
      const a = f(dir * 15), b = f(dir * 30), c = f(dir * 60);
      if (!Number.isFinite(a) || !Number.isFinite(b) || !Number.isFinite(c)) return { inf: dir };
      const d1 = Math.abs(b - a), d2 = Math.abs(c - b);
      if (d2 < d1 * 0.5 && d2 < 1e-6) return { v: c };   // finite asymptote
      return { inf: c >= a ? +1 : -1 };
    }

    const atLo = imageEndSym(blo, -1);
    const atHi = imageEndSym(bhi, +1);
    if (atLo == null || atHi == null) return null;

    const lowImg = inc ? atLo : atHi;
    const highImg = inc ? atHi : atLo;
    const lowInf = ('inf' in lowImg), highInf = ('inf' in highImg);
    if (!lowInf && !highInf) {
      return (highImg.v > lowImg.v) ? { kind: 'interval', a: lowImg.v, b: highImg.v } : null;
    }
    if (!lowInf && highInf) {
      return (Math.abs(lowImg.v) < 1e-12) ? { kind: 'positive' } : { kind: 'greaterThan', lo: lowImg.v };
    }
    if (lowInf && !highInf) {
      return (Math.abs(highImg.v) < 1e-12) ? { kind: 'real' } : { kind: 'lessThan', hi: highImg.v };
    }
    return { kind: 'real' };   // both ends infinite
  }

  // --- Numeric fallback path (for functions invertExpr cannot handle) ---
  // Monotonicity over the base support (finite proxies for ±∞).
  const xl = Number.isFinite(blo) ? blo : -30;
  const xh = Number.isFinite(bhi) ? bhi : 30;
  if (!(xh > xl)) return null;
  const vals = [0, 0.25, 0.5, 0.75, 1].map((t) => f(xl + (xh - xl) * t));
  if (!vals.every(Number.isFinite)) return null;
  let inc = true, dec = true;
  for (let i = 1; i < vals.length; i++) {
    if (!(vals[i] > vals[i - 1])) inc = false;
    if (!(vals[i] < vals[i - 1])) dec = false;
  }
  if (!inc && !dec) return null;   // non-monotone → no 1-D interval image

  // Image bound at one base end. Finite base end → closed f(end). Infinite base
  // end → converging (finite asymptote, e.g. exp(−∞)=0) vs diverging (±∞),
  // judged by whether |Δf| collapses across growing magnitudes.
  function imageEnd(bound: number, dir: number): any {
    if (Number.isFinite(bound)) return { v: f(bound) };
    const a = f(dir * 15), b = f(dir * 30), c = f(dir * 60);
    if (!Number.isFinite(a) || !Number.isFinite(b) || !Number.isFinite(c)) return { inf: dir };
    const d1 = Math.abs(b - a), d2 = Math.abs(c - b);
    if (d2 < d1 * 0.5 && d2 < 1e-6) return { v: c };   // finite asymptote
    return { inf: c >= a ? +1 : -1 };
  }
  const atLo = imageEnd(blo, -1), atHi = imageEnd(bhi, +1);
  const lowImg = inc ? atLo : atHi;   // image lower end ← base lower end iff increasing
  const highImg = inc ? atHi : atLo;
  const lowInf = ('inf' in lowImg), highInf = ('inf' in highImg);
  if (!lowInf && !highInf) {
    return (highImg.v > lowImg.v) ? { kind: 'interval', a: lowImg.v, b: highImg.v } : null;
  }
  if (!lowInf && highInf) {
    return (Math.abs(lowImg.v) < 1e-12) ? { kind: 'positive' } : { kind: 'greaterThan', lo: lowImg.v };
  }
  if (lowInf && !highInf) {
    return (Math.abs(highImg.v) < 1e-12) ? { kind: 'real' } : { kind: 'lessThan', hi: highImg.v };
  }
  return { kind: 'real' };   // both ends infinite
}

// Lebesgue and Uniform share the reference set's intrinsic coordinates (§03).
function setSupportInfo(measureIR: any, ctx?: any): any {
  const support = require('./reference-support.ts');
  const { resolveConstant, resolveIRToValue } = require('./ir-shared.ts');
  const fixed = (n: any) => resolveConstant(n, ctx?.bindings || new Map(), new Set(), ctx?.fixedValues);
  // Unknown interval bounds use real coordinates, preserving the shape of
  // surrounding products. The density still enforces the original bounds.
  const geometry = require('./ir-walk.ts').mapIR(require('./let-view.ts').topOf(support.supportArg(measureIR)), (n: any) =>
    n.op === 'interval' && n.args?.some((bound: any) => fixed(bound) == null)
      ? { kind: 'const', name: 'reals' } : n);
  const resolved = support.resolveSupport(geometry, (n: any) => {
    const scalar = fixed(n);
    if (scalar != null) return scalar;
    try { return resolveIRToValue(n, ctx?.bindings, ctx?.fixedValues, true); } catch (_) { return null; }
  }, (n: any) => ctx?.bindings.get(n.name)?.ir);
  // Dependent bounds remain density constraints. A static chart must not
  // freeze them to a prior draw or another parameter point.
  return resolved ? support.transformSupport(resolved)
    : { kind: 'unsupported', distOp: 'Lebesgue with unresolved support' };
}

// Support descriptors contain only scalar bounds, dimensions and subcharts.
function sameChart(a: any, b: any): boolean {
  if (a === b) return true;
  if (!a || !b || typeof a !== 'object' || typeof b !== 'object') return false;
  return Object.keys(a).length === Object.keys(b).length
    && Object.keys(a).every(k => sameChart(a[k], b[k]));
}

// A real fallback can cover differing intervals, but it would propose off
// a simplex or zero-sum subspace with probability one.
function needsIntrinsicChart(p: any): boolean {
  if (p.isIid) return needsIntrinsicChart(p.element);
  if (p.kind === 'product') return p.elements.some(needsIntrinsicChart);
  return p.kind === 'simplex' || p.kind === 'zerosum' || p.kind === 'integer' || p.kind === 'unsupported';
}

const emptyChart = { kind: 'unsupported', distOp: 'zero measure', empty: true };

// A counting coordinate indexes the distinct values of its variate. Keep
// consecutive integers in their own coordinates, including negative images.
function atomChart(values: number[]): any {
  const labels = [...new Set(values)].sort((a, b) => a - b);
  if (!labels.length) return emptyChart;
  if (labels.every((v, i) => Number.isSafeInteger(v) && v === labels[0] + i))
    return { kind: 'integer', lo: labels[0], hi: labels[labels.length - 1] };
  return { kind: 'integer', lo: 0, hi: labels.length - 1, labels };
}

function atomValues(s: any): number[] | undefined {
  if (s.kind !== 'integer' || s.n != null) return;
  if (s.labels) return s.labels;
  const n = s.hi - s.lo + 1;
  if (n > require('./linear-gaussian.ts').MAX_ATOMS) return;
  return Array.from({ length: n }, (_, i) => i + s.lo);
}

// §06 gives a point and a diffuse law a common density reference,
// but a continuous proposal cannot reach the point with positive probability.
function discreteChart(ir: any, ctx: any, cuts: any[]) {
  if (ir?.op === 'Dirac') {
    const value = ir.kwargs?.value ?? ir.args?.[0];
    let point: any;
    try { point = orchestrator.resolveIRToValue(value, ctx.bindings, ctx.fixedValues); }
    catch (_) { /* A varying location may still be inside the restriction. */ }
    if (point != null && cuts.some(s => !require('./reference-support.ts').contains(s, point))) {
      return emptyChart;
    }
    if (Number.isFinite(point)) return atomChart([point]);
  }
  if (ir?.op === 'Dirac') return { kind: 'unsupported', counting: true, distOp: 'discrete ' + ir.op };
  return DISCRETE_DISTRIBUTIONS.has(ir?.op) ? integerSupport(ir, ctx) : null;
}

// §08 Univariate discrete distributions. Only the support size has to be
// fixed for enumeration. The mass of each atom may depend on other draws.
function integerSupport(ir: any, ctx: any) {
  const lo = ir.op === 'Categorical' ? 1 : 0;
  let hi = Infinity;
  if (ir.op === 'Bernoulli') hi = 1;
  if (ir.op === 'Binomial') {
    const n = ir.kwargs?.n ?? ir.args?.[0];
    const value = n && require('./ir-shared.ts').resolveConstant(n, ctx.bindings, new Set(), ctx.fixedValues);
    if (Number.isSafeInteger(value) && value >= 1) hi = value;
  }
  if (ir.op === 'Categorical' || ir.op === 'Categorical0') {
    const p = ir.kwargs?.p ?? ir.args?.[0];
    const n = vectorWidth(p, ctx) ?? ctx.bindings.get(p?.name)?.inferredType?.shape?.[0];
    if (Number.isSafeInteger(n) && n > 0) hi = lo + n - 1;
  }
  return { kind: 'integer', lo, hi };
}

// Walk the derivation chain starting at `name` and return support info.
// Returns { isIid, dims, element } for an iid latent, or a support
// object { kind: 'real'|'positive'|'interval'|'greaterThan'|'lessThan', … } for
// a scalar. `ctx` (optional) supplies bindings/fixedValues so a Uniform leaf's
// interval bounds resolve AND enables the pushfwd-image-support derivation.
function walkDerivChain(name: string, derivations: any, ctx?: any, visited = new Set<string>(), cuts: any[] = []): any {
  let cur: string = name;
  while (cur && !visited.has(cur)) {
    visited.add(cur);
    const d = derivations[cur];
    if (!d) return { kind: 'real' };
    if (d.kind === 'alias') { cur = d.from; continue; }
    if (d.kind === 'normalize') { cur = d.from; continue; }
    // A weight changes the density on the base measure's coordinates.
    if (d.kind === 'weighted') {
      if (d.logShift === -Infinity) return emptyChart;
      cur = d.from; continue;
    }
    // §06 tilt(M, B) keeps B's reference measure. Its lifted base is a
    // measure binding, so reuse the same support walk as an ordinary draw.
    if (d.kind === 'tilt' && d.measureIR.args[1]?.kind === 'ref') {
      cur = d.measureIR.args[1].name; continue;
    }
    if (d.kind === 'lebesguevecset'
        && (d.set === 'ordered' || d.set === 'zerosum' || d.set === 'stdsimplex')) {
      return { kind: d.set === 'stdsimplex' ? 'simplex' : d.set, n: d.n };
    }
    if (d.kind === 'lebesguevecset' && d.set === 'cartpow') {
      return require('./reference-support.ts').transformSupport({ kind: 'power', elem: d.elem, n: d.n });
    }
    if (d.kind === 'lebesgue') return setSupportInfo(d.measureIR, ctx);
    // Restrictions apply to the same variate through sums and weights,
    // never to an individual product factor or a pushforward's preimage.
    const child = (n: string, restrictions: any[] = []) =>
      walkDerivChain(n, derivations, ctx, new Set(visited), restrictions);
    const discrete = d.kind === 'kernelbroadcast'
      ? discreteChart({ op: d.distOp }, ctx, []) : discreteChart(d.distIR, ctx, cuts);
    if (discrete) return discrete;
    if (d.kind === 'superpose' || d.kind === 'select') {
      const branches = d.kind === 'superpose'
        ? d.fromNames.map((n: string) => child(n, cuts))
        : d.branches.map((b: any, i: number) => {
          if (d.logweightIRs?.[i]?.value === -Infinity) return emptyChart;
          return b.ref ? child(b.ref, cuts) : discreteChart(b.ir, ctx, cuts) ?? { kind: 'real' };
        });
      const parts = branches.filter((p: any) => !p.empty)
        .map((p: any) => p.kind === 'product' && p.elements.length === 1 ? p.elements[0] : p);
      if (!parts.length) return emptyChart;
      if (parts.every((p: any) => sameChart(p, parts[0]))) return parts[0];
      if (parts.every((p: any) => p.kind === 'integer' || p.counting)) {
        const values = parts.map(atomValues);
        if (values.every(Boolean)) return atomChart(values.flat());
        return { kind: 'unsupported', counting: true, distOp: 'discrete mixture' };
      }
      return parts.some(needsIntrinsicChart)
        ? { kind: 'unsupported', distOp: 'mixture with incompatible coordinate charts' }
        : { kind: 'real' };
    }
    if (d.kind === 'record') return { kind: 'record', fields: d.fields };
    if (d.kind === 'tuple') {
      // §06 positional joint concatenates vectors. Preserve each block's
      // constrained width so its free width can differ independently.
      const elements = d.elems.flatMap((name: string) => {
        const p = child(name);
        if (p.kind === 'product') return p.elements;
        if (p.isIid) return [{ ...p.element, n: numel(p.dims) }];
        // A scalar chart can repeat over a vector. Read the component's
        // output type before concatenation loses its individual width.
        const type = ctx?.bindings?.get(name)?.inferredType;
        const domain = type?.kind === 'measure' ? type.domain : type;
        if (p.n == null && domain?.kind === 'array' && domain.rank === 1
            && Number.isInteger(domain.shape?.[0])) return [{ ...p, n: domain.shape[0] }];
        return [p];
      });
      if (elements.some((p: any) => p.kind === 'integer')) {
        const { n, ...first } = elements[0];
        if (elements.every(({ n, ...p }: any) => sameChart(p, first)))
          return { ...first, n: elements.reduce((s: number, p: any) => s + (p.n ?? 1), 0) };
        return { kind: 'unsupported', distOp: 'joint with incompatible component charts' };
      }
      const missing = elements.find((p: any) => p.kind === 'unsupported' || p.kind === 'complex'
        || (['simplex', 'ordered', 'zerosum'].includes(p.kind) && p.n == null));
      if (missing?.kind === 'unsupported') return missing;
      if (missing) return { kind: 'unsupported', distOp: 'joint with unresolved component chart' };
      return { kind: 'product', elements,
        n: elements.reduce((n: number, p: any) => n + (p.n ?? 1), 0) };
    }
    if (d.kind === 'kernelbroadcast' && transforms.SUPPORT_BY_DIST[d.distOp]) {
      // A scalar kernel repeats the same chart over the broadcast axes.
      // Lifted inline calls sometimes carry the result type only on the draw.
      const type = ctx?.bindings?.get(cur)?.inferredType ?? ctx?.bindings?.get(name)?.inferredType;
      const domain = type?.kind === 'measure' ? type.domain : type;
      const dims = domain?.kind === 'array' ? domain.shape : null;
      const element = transforms.supportOf(d.distOp);
      return dims?.length && dims.every(Number.isInteger)
        ? { isIid: true, dims, element } : element;
    }
    if (d.kind === 'iid') {
      // §06: iid adds outer axes to its base. Keep the chart of the
      // innermost variate when the base already repeats a chart.
      const base = child(d.from);
      if (base.kind === 'unsupported') return base;
      return base.isIid
        ? { isIid: true, dims: [...d.dims, ...base.dims], element: base.element }
        : { isIid: true, dims: d.dims, element: base };
    }
    if (d.kind === 'pushfwd') {
      // Latent support = image of the base support under f. Without bindings
      // (no fn body) or for a non-derivable image, fall back to real.
      const baseSupport = child(d.from);
      if (baseSupport.kind === 'unsupported') return baseSupport;
      // Map the support itself. Integer preimages may have real labels.
      if ((baseSupport.element ?? baseSupport).kind === 'integer') {
        const values = atomValues(baseSupport);
        if (values && ctx) {
          try {
            const f = orchestrator.expandMeasure(cur, ctx)?.bijection?.fForward;
            if (f?.body) {
              const env = Object.fromEntries(ctx.fixedValues ?? []);
              const { evaluateExpr } = require('./sampler.ts');
              const image = values.map(v => evaluateExpr(f.body, { ...env, [f.paramName]: v }));
              if (image.every(Number.isFinite)) return atomChart(image);
            }
          } catch (_) { /* A parameter-dependent map has no fixed table. */ }
        }
        return { kind: 'unsupported', counting: true, distOp: 'discrete image' };
      }
      const bindings = ctx && ctx.bindings;
      const fb = bindings && bindings.get(d.fnRef);
      if (fb && fb.ir && fb.ir.kind === 'call' && fb.ir.op === 'functionof'
          && Array.isArray(fb.ir.params) && fb.ir.params.length === 1 && fb.ir.body) {
        if (baseSupport && baseSupport.kind && !baseSupport.isIid) {
          const img = pushfwdImageSupport(fb.ir.body, fb.ir.params[0], baseSupport);
          if (img) return img;
        }
      }
      return { kind: 'real' };
    }
    if (d.kind === 'truncate') {
      const { supports, from, scalar: s } = truncateChain(cur, derivations, ctx);
      const base = child(from, cuts.concat(supports));
      if (base.kind === 'unsupported') return base;
      if (base.kind === 'integer') {
        if (base.labels) return atomChart(base.labels.filter((v: number) =>
          supports.every((cut: any) => require('./reference-support.ts').contains(cut, v))));
        let { lo, hi } = base;
        for (const cut of supports.length ? supports : [s]) {
          if (cut?.kind === 'posreals') lo = Math.max(lo, 1);
          if (Number.isFinite(cut?.lo)) lo = Math.max(lo, Math.ceil(cut.lo));
          if (Number.isFinite(cut?.hi)) hi = Math.min(hi, Math.floor(cut.hi));
        }
        return { ...base, lo, hi };
      }
      const vector = truncateChartOf(supports);
      if (vector) return vector;
      if (s?.kind === 'posreals' || s?.kind === 'nonnegreals') return { kind: 'positive' };
      if (s) {
        const lo = (s.lo != null && Number.isFinite(+s.lo)) ? +s.lo : -Infinity;
        const hi = (s.hi != null && Number.isFinite(+s.hi)) ? +s.hi : Infinity;
        if (lo === 0 && !Number.isFinite(hi)) return { kind: 'positive' };
        if (!Number.isFinite(lo) && hi === 0) return { kind: 'real' }; // negative half-line: no standard transform; use real as fallback
        if (Number.isFinite(lo) && Number.isFinite(hi)) return { kind: 'interval', a: lo, b: hi };
      }
      return base;
    }
    if (d.kind === 'sample') {
      const distIR = d.distIR;
      if (!distIR) return { kind: 'real' };
      if (distIR.op === 'Uniform') {
        const s = uniformSupportFromDistIR(
          distIR, ctx && ctx.bindings, ctx && ctx.fixedValues);
        if (s) return s;
        const vector = setSupportInfo(distIR, ctx);
        if (vector.kind === 'simplex' || vector.kind === 'zerosum') return vector;
      }
      // No static support (a Uniform bound that is another latent, a
      // distribution with no chart): `real` is a superset chart, and the prior
      // density is -Infinity outside the true support, so the target is exact.
      try {
        return transforms.supportOf(distIR.op, {});
      } catch (_) { return { kind: 'real' }; }
    }
    // Multivariate draws classify to their OWN derivation kind (derivations.ts
    // 'Multivariate sampleable distributions go through dedicated kind
    // handlers'), so they never reach the 'sample' branch above. Falling through
    // to `real` here silently told the samplers that a whole-vector-constrained
    // latent lives in ℝ^d: a Dirichlet's coordinates then explored off
    // `stdsimplex(n)`, where spec §08 "Dirichlet" leaves the density undefined
    // (it is stated only "for x ∈ {p ∈ ℝⁿ : Σpᵢ = 1, pᵢ ≥ 0}") and the engine's
    // unconstrained continuation grows without bound. Name each kind instead.
    if (d.kind === 'dirichlet') return { kind: 'simplex', ...dirichletWidth(d.distIR, ctx) };
    if (MULTIVARIATE_DERIV_KINDS.has(d.kind)) {
      return { kind: 'unsupported', distOp: (d.distIR && d.distIR.op) || d.kind };
    }
    // Unrecognised kind: treat as scalar real
    return { kind: 'real' };
  }
  return { kind: 'real' };
}

// A Dirichlet's simplex width is its concentration vector's length, so the
// chart is known without a prior pool. Empty when alpha does not resolve.
function dirichletWidth(distIR: any, ctx: any): { n?: number } {
  const alpha = distIR && (distIR.kwargs?.alpha ?? distIR.args?.[0]);
  const n = vectorWidth(alpha, ctx);
  return n != null && n >= 2 ? { n } : {};
}

function vectorWidth(alpha: any, ctx: any): number | undefined {
  if (!alpha) return;
  if (alpha.kind === 'call' && alpha.op === 'vector' && Array.isArray(alpha.args)) return alpha.args.length;
  try {
    const v = orchestrator.resolveIRToValue(alpha, ctx && ctx.bindings, ctx && ctx.fixedValues, true);
    const n = Array.isArray(v) ? v.length : v && v.BYTES_PER_ELEMENT !== undefined ? v.length
      : v && Array.isArray(v.shape) && v.shape.length === 1 ? v.shape[0] : null;
    return n ?? undefined;
  } catch (_) { return; }
}

function truncateChain(from: string, derivations: any, ctx: any) {
  const refSupport = require('./reference-support.ts');
  const { resolveConstant } = require('./ir-shared.ts');
  const number = (ir: any) => {
    const v = resolveConstant(ir, ctx && ctx.bindings, new Set(), ctx && ctx.fixedValues);
    return typeof v === 'number' ? v : null;
  };
  const reference = (ir: any) => (ir?.kind === 'ref' && ir.ns === 'self' ? ctx?.bindings?.get(ir.name)?.ir : null);
  const supports = [];
  let scalar;
  while (derivations[from]?.kind === 'truncate') {
    const d = derivations[from];
    const s = d.supportIR ? refSupport.resolveSupport(d.supportIR, number, reference) : null;
    if (s) supports.push(s);
    scalar ??= d.setDescr;
    from = d.from;
  }
  return { supports, from, scalar };
}

// The chart of a truncation to a vector set (§03 ordered, stdsimplex,
// zerosum, cartpow, cartprod), or null for a scalar one. Nested truncations
// restrict to the INTERSECTION of their sets, and any chart whose image
// contains that intersection is exact, because the truncated density is -inf
// off it (the superset-chart rule of the 'sample' arm). Two cases:
//   - a lower-dimensional set (stdsimplex, zerosum) anywhere in the chain fixes
//     the chart: a full-dimensional chart reaches it only on a null set;
//   - otherwise the outermost truncation's chart, the last restriction applied.
function truncateChartOf(supports: any[]): any {
  const refSupport = require('./reference-support.ts');
  const isVector = (s: any) => ['vectorset', 'power', 'product'].includes(s.kind);
  if (!supports.some(isVector)) return null;
  const lowerDim = supports.filter((s: any) => s.kind === 'vectorset' && s.set !== 'ordered');
  if (lowerDim.length > 1 && !lowerDim.every((s: any) => s.set === lowerDim[0].set && s.n === lowerDim[0].n)) {
    return { kind: 'unsupported', distOp: 'truncate to two different lower-dimensional sets' };
  }
  return refSupport.transformSupport(lowerDim[0] || supports[0]);
}

// Derivation kinds for multivariate draws whose support is a constrained
// manifold (positive-definite / correlation matrices, integer compositions) for
// which no unconstraining bijection exists in transforms.ts. `walkDerivChain`
// reports them as `unsupported` so model-view REFUSES instead of sampling the
// ambient space. `dirichlet` is handled above — its stick-breaking transform
// exists.
const MULTIVARIATE_DERIV_KINDS = new Set([
  'mvnormal', 'multinomial', 'wishart', 'inversewishart', 'lkj', 'lkjcholesky',
]);

// Collect the STOCHASTIC `draw`-type bindings transitively feeding `rootName`,
// in dependency order. These — NOT the kernel's parametric inputs
// (d.paramKwargs) — are the model's free latents. The distinction matters when
// a kernel input is a DERIVED quantity: e.g. `sigma = sqrt(sigma2)` with
// `sigma2 ~ InverseGamma(...)` makes `sigma2` the latent and `sigma` a
// deterministic transform. Parameterising by draws (sigma2) rather than kernel
// inputs (sigma) is what lets the per-draw scorer evaluate the prior without
// densifying `sqrt` in a `lawof` record.
function collectDrawNames(rootName: string, ctx: any): string[] {
  const bindings = ctx.bindings;
  const seen = new Set<string>();
  const out: string[] = [];
  (function visit(n: string, inMeasure = false) {
    if (seen.has(n)) return;
    const b = bindings.get(n);
    if (!b || (inMeasure && b.ir?.op === 'lawof')) return;
    seen.add(n);
    // After lowering, a draw's measure refers to the caller's arguments.
    // The source dependencies still include the kernel's original draws.
    // A nested lawof absorbs its own ancestors (§04).
    const measure = inMeasure || b.type === 'draw';
    const deps = b.effectiveDeps ?? (measure && b.ir ? collectSelfRefs(b.ir) : b.deps);
    for (const dep of deps || []) visit(dep, measure);
    if (b.type === 'draw') out.push(n);
  })(rootName);
  return out;
}

// Resolve the prior's latent SOURCES as { latentName, measureName } pairs.
// `latentName` is the free-variate name the kernel and the point record key on;
// `measureName` is the binding whose measure scores that variate. They differ
// only for a joint-of-distributions prior (see below); on the canonical draw
// path the mapping is identity.
//
//   • Canonical draw path: prior = lawof(record-of-draws). Each stochastic
//     `~` draw transitively feeding the prior IS both the latent and its own
//     measure (e.g. sigma2 ~ InverseGamma → sigma2 scores sigma2).
//
//   • Joint-of-distributions prior: prior = joint(theta1 = D1, theta2 = D2, …)
//     built directly from distributions, with the variates supplied as
//     `elementof` boundary inputs (06-measure-algebra.md §joint — "the keyword
//     form names the component variates"; those named variates are what
//     bayesupdate combines with the like-named kernel inputs). This classifies
//     as a `record`-kind derivation whose fields map each variate LABEL to the
//     distribution binding. There are no `~` draws, so the latents are the field
//     labels and each label's measure is the binding it points at.
type PriorLatentSource = { latentName: string; measureName: string; measureIR?: any };

function priorLatentSources(d: any, ctx: any): PriorLatentSource[] {
  if (!d) throw new Error('model-view: the posterior has no resolved derivation');
  if (d.wholePrior) return [{ latentName: d.from, measureName: d.from }];
  const ir = ctx.bindings.get(d.from)?.ir;
  const der = (ctx.derivations || {})[d.from];
  if (ir?.op === 'lawof' && der?.kind === 'alias') {
    const record = ctx.derivations[der.from];
    const fields = Object.entries(record?.fields || {}) as Array<[string, string]>;
    if (fields.some(([, name]) => ctx.bindings.get(name)?.absorbedByLaw)) {
      // A copied law keeps its public field names. Internal draw names only
      // connect factors within that copy, never to another product component.
      const names = new Map(fields.filter(([, name]) => ctx.bindings.get(name)?.type === 'draw')
        .map(([label, name]) => [name, label]));
      const boundary = new Set(names.keys());
      return collectDrawNames(d.from, ctx).map(name => ({
        latentName: names.get(name) || name,
        measureName: name,
        measureIR: require('./ir-walk.ts').mapIRScoped(
          require('./materialiser-shared.ts').inlineBoundaryDerivations(
            orchestrator.expandMeasure(name, ctx), boundary, ctx, { valueLets: true }),
          (n: any, shadowed: Set<string>) =>
            n?.kind === 'ref' && n.ns === 'self' && !shadowed.has(n.name) && names.has(n.name)
              ? { ...n, name: names.get(n.name) } : n),
      }));
    }
  }
  if (der?.kind === 'jointchain' && !der.marginalize) {
    // §06 record chains already lower to conditional field densities. Reuse
    // that lowering rather than treating boundary-bound draws as prior draws.
    const expanded = orchestrator.expandMeasure(d.from, ctx);
    if (!expanded?.fields) throw new Error('model-view: a prior jointchain must produce named fields');
    const names = new Map<string, string>(expanded.fields.map((f: any) => [f.source, f.name]));
    return expanded.fields.map((f: any) => ({
      latentName: f.name,
      measureName: f.source || f.name,
      measureIR: require('./ir-walk.ts').mapIRScoped(f.value, (n: any, shadowed: Set<string>) =>
        n?.kind === 'ref' && (n.ns === 'self' || n.ns === '%local')
          && !shadowed.has(n.name) && names.has(n.name)
          ? { ...n, name: names.get(n.name) } : n),
    }));
  }
  if (ir?.op === 'joint' && ir.args?.length && !ir.fields?.length) {
    const sources = ir.args.flatMap((component: any) =>
      component.kind === 'ref' && component.ns === 'self'
        ? priorLatentSources({ from: component.name }, ctx) : []);
    const unique = new Map<string, PriorLatentSource>();
    for (const source of sources) {
      const previous = unique.get(source.latentName);
      if (previous && previous.measureName !== source.measureName) {
        throw new Error(`model-view: prior field '${source.latentName}' conflicts with a draw name; rename the field or draw`);
      }
      unique.set(source.latentName, source);
    }
    return Array.from(unique.values());
  }
  // A named joint scores each component's measure under its public label.
  // Draws inside a component's lawof are local to it and do not replace the
  // other factors' variates (spec §06, "Keyword form" of joint).
  const draws = ir?.op === 'joint' && ir.fields?.length ? [] : collectDrawNames(d.from, ctx);
  const factors: PriorLatentSource[] = [];
  const included = new Set<string>();
  function factor(latentName: string, measureName: string) {
    if (included.has(latentName)) return;
    included.add(latentName);
    const source: PriorLatentSource = { latentName, measureName };
    const ir = ctx.bindings.get(measureName)?.ir;
    if (isReifiedLaw(ir?.op === 'draw' ? ir.args[0] : ir, ctx.bindings)) {
      source.measureIR = freshMeasure(measureName, ctx, parents => {
        if (!draws.length) return false;
        // Each parent can itself reify a law with private ancestors.
        for (const n of parents) {
          // A reused inner law can name the same draw in two independent
          // copies. One coordinate would tie their states and prior pools.
          if (included.has(n) && ctx.bindings.get(n)?.absorbedByLaw) {
            throw new Error('model-view: cannot allocate independent hidden draws for repeated nested laws');
          }
          factor(n, n);
        }
        return true;
      });
    }
    factors.push(source);
  }
  if (draws.length > 0) {
    for (const nm of draws) factor(nm, nm);
  } else if (der?.kind === 'record' && der.fields) {
    for (const label of Object.keys(der.fields)) factor(label, der.fields[label]);
  }
  return factors;
}

// A lawof record can label a draw differently from its internal name.
// Keep the original point keys for conditional priors and derived values.
function priorFieldSources(d: any, ctx: any): Record<string, string> | undefined {
  let binding = ctx.bindings.get(d.from);
  const seen = new Set<string>();
  while (binding?.ir?.kind === 'ref' && binding.ir.ns === 'self') {
    if (seen.has(binding.name)) return;
    seen.add(binding.name);
    binding = ctx.bindings.get(binding.ir.name);
  }
  const base = ctx.derivations[binding?.name];
  if (binding?.ir?.op !== 'lawof' || base?.kind !== 'alias') return;
  const fields = ctx.derivations[base.from]?.fields;
  if (!fields || !Object.keys(fields).some(k => k !== fields[k])) return;
  const names = new Map(priorLatentSources(d, ctx).map(s => [s.measureName, s.latentName]));
  const sources = Object.fromEntries(Object.keys(fields).map(k => [k, names.get(fields[k]) ?? fields[k]]));
  if (Object.keys(sources).some(k => sources[k] !== k)) return sources;
}

function enumerateLatents(d: any, ctx: any): any[] {
  // Latents are the prior's free variates — the stochastic draws on the
  // canonical path, or the joint's named fields for a joint-of-distributions
  // prior. priorLatentSources resolves both to { latentName, measureName }.
  return latentShapes(priorLatentSources(d, ctx), ctx);
}

function latentShapes(sources: PriorLatentSource[], ctx: any): any[] {
  const derivations = ctx.derivations || {};
  const result: any[] = [];

  const { recognizeCompositeIidDraw } = require('./composite-prior.ts');

  for (const { latentName, measureName, measureIR } of sources) {
    // A chain step written inline in a function body (`K(r) = joint(b = Lebesgue(cartpow(..., 2)))`)
    // names its field after the step's own boundary input, which has no derivation to walk: the
    // measure IR carries the support, including its vector width.
    let base = measureIR;
    while (base?.op === 'weighted' || base?.op === 'logweighted') base = base.args[1];
    const inlineLebesgue = base?.kind === 'call' && base.op === 'Lebesgue'
      && derivations[measureName]?.kind !== 'lebesgue' && derivations[measureName]?.kind !== 'lebesguevecset';
    const info = inlineLebesgue ? setSupportInfo(base, ctx)
      : DISCRETE_DISTRIBUTIONS.has(base?.op) ? integerSupport(base, ctx)
      : walkDerivChain(measureName, derivations, ctx);

    if (info?.kind === 'record') {
      const fields = Object.keys(info.fields).map(label => ({
        latentName: label, measureName: info.fields[label],
      }));
      result.push({ name: latentName, measureName, support: info,
        shape: { kind: 'record', fields: latentShapes(fields, ctx) } });
      continue;
    }
    if (info && info.isIid) {
      // Vector latent
      const dims: number[] = info.dims || [1];
      const totalDim = dims.reduce((a: number, b: number) => a * b, 1);
      const support = info.element;
      if (['simplex', 'ordered', 'zerosum', 'product'].includes(support.kind)) {
        const shape = support.n == null
          ? { kind: 'vector', outerRank: dims.length, dims: [0], fromPool: true }
          : { kind: 'vector', outerRank: dims.length, dims: [totalDim * support.n], atomShape: [...dims, support.n] };
        result.push({ name: latentName, measureName, shape, support });
        continue;
      }
      const shape = support.kind === 'complex'
        ? { kind: 'vector', dims: [totalDim * numel(support.atomShape)], atomShape: [...dims, ...support.atomShape] }
        : { kind: 'vector', dims: [totalDim], ...(dims.length > 1 ? { atomShape: dims } : {}) };
      result.push({ name: latentName, measureName, shape, support });
      continue;
    }

    if (info?.kind === 'complex' && info.atomShape.length > 0) {
      const atomShape = info.atomShape;
      result.push({ name: latentName, measureName,
        shape: { kind: 'vector', dims: [numel(atomShape)], atomShape }, support: info });
      continue;
    }

    // Whole-vector reference measures carry their width even without a
    // materialised prior pool, including the one-vector/zero-free-axis case.
    if (info && info.n != null) {
      result.push({ name: latentName, measureName, shape: { kind: 'vector', dims: [info.n] }, support: info });
      continue;
    }

    // A draw whose measure is a kernel-broadcast over a user function returning
    // an iid block (e.g. p ~ beta_row_K.(a,b), a [G,N] matrix of Betas). The
    // elementwise support comes from the inner builtin distribution; the total
    // size is determined from the materialised prior pool in buildModelView.
    const comp = recognizeCompositeIidDraw(measureName, ctx);
    if (comp) {
      let support: any;
      // `real` is a superset chart: the density is -Infinity outside the support.
      try { support = transforms.supportOf(comp.distOp, {}); } catch (_) { support = { kind: 'real' }; }
      result.push({ name: latentName, measureName, shape: { kind: 'vector', dims: [0], fromPool: true }, support });
      continue;
    }

    // Scalar latent — support from chain walk
    const support = info || { kind: 'real' };
    result.push({ name: latentName, measureName, shape: { kind: 'scalar' }, support });
  }

  // A mixture or a pushforward can hide the elementary distribution.
  // Its inferred variate type still determines the counting reference.
  for (const l of result) {
    if (l.support.kind === 'unsupported' && !l.support.counting) continue;
    const type = ctx.bindings.get(l.measureName)?.inferredType;
    const field = type?.domain ?? type;
    const prim = (field?.elem ?? field)?.prim;
    if (l.support.kind !== 'integer') {
      if (prim === 'boolean') l.support = { kind: 'integer', lo: 0, hi: 1 };
      else if (prim === 'integer') l.support = { kind: 'integer', lo: -Infinity, hi: Infinity };
      else continue;
    }
    const shape = field?.kind === 'array' && field.shape;
    if (shape?.length && shape.every(Number.isSafeInteger)) {
      l.shape = { kind: 'vector', dims: [numel(shape)], atomShape: shape };
    }
  }
  return result;
}

// Detect whether the UNCONSTRAINED prior is an independent Gaussian with
// constant parameters — i.e. every latent is Normal(μ,σ) with numeric-literal
// μ,σ and real support (so the identity transform leaves it Normal). Returns a
// per-latent { name → { mu, sigma } } map (a vector latent shares one μ,σ across
// its iid elements), or null if any latent disqualifies. Used by the elliptical
// slice sampler to pick its EXACT Gaussian reference; null ⇒ the fitted path.
function leafSampleDist(name: string, derivations: any): any {
  let cur = name; const seen = new Set<string>();
  while (cur && !seen.has(cur)) {
    seen.add(cur);
    const d = derivations[cur];
    if (!d) return null;
    if (d.kind === 'alias' || d.kind === 'normalize' || d.kind === 'iid') { cur = d.from; continue; }
    if (d.kind === 'sample') return d.distIR || null;
    return null;   // truncate / pushfwd / kernelbroadcast / … → not a plain Normal
  }
  return null;
}

function detectGaussianPrior(d: any, ctx: any): Record<string, { mu: number; sigma: number }> | null {
  const latents = enumerateLatents(d, ctx);
  const derivations = ctx.derivations || {};
  const out: Record<string, { mu: number; sigma: number }> = {};
  const lit = (ir: any) => (ir && ir.kind === 'lit' && typeof ir.value === 'number') ? ir.value : null;
  for (const l of latents) {
    if (l.discrete) return null;
    if (!(l.support && l.support.kind === 'real')) return null;   // Normal latents are real-support
    const dist = leafSampleDist(l.measureName || l.name, derivations);
    if (!dist || dist.op !== 'Normal') return null;
    let muIR: any, sigIR: any;
    const kw = dist.kwargs || dist.kwargIRs;
    if (kw) { muIR = kw.mu ?? kw.loc ?? kw.mean; sigIR = kw.sigma ?? kw.scale ?? kw.sd; }
    const args = dist.args || dist.argIRs;
    if (Array.isArray(args)) { if (muIR == null) muIR = args[0]; if (sigIR == null) sigIR = args[1]; }
    const mu = lit(muIR), sigma = lit(sigIR);
    if (mu == null || sigma == null || !(sigma > 0)) return null;
    out[l.name] = { mu, sigma };
  }
  return Object.keys(out).length > 0 ? out : null;
}

module.exports = { buildPosteriorSpec, collectLatents, enumerateLatents, collectDrawNames, priorLatentSources, priorFieldSources, detectGaussianPrior, uniformSupportFromDistIR };
