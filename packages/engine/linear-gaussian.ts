'use strict';

// ════════════════════════════════════════════════════════════════════════
// Linear-Gaussian marginal recognition — the ANALYTIC closed form for a
// reified law's density, optionally mass-weighted over a finite discrete
// latent's support. §04 preserves dependence within one law. §06 products of
// law values instead own independent copies of those absorbed graphs.
//
// `lawof(record(a = a, b = b))` over draws that share a stochastic ancestor is
// therefore the MARGINAL law of the component vector, ∫ p(a, b | z) p(z) dz.
// The same section states how such a marginal may be evaluated, for `kchain`:
// "This is generally intractable; an engine evaluates it in closed form, or by
// enumeration of a discrete latent, and otherwise reports a static error." That
// wording is scoped to `kchain` at 52df5de, and reaches this construct only as
// an ANALOGY — the same marginal integral, arrived at through the equivalent
// record law.
//
// Nothing NORMATIVE forces exact-or-refuse here. flatppl-design#72 (which would
// have made "closed form, enumeration, or static error" general) was closed
// unmerged, and the owner's call of 2026-08-06 leaves the evaluation method
// unruled for now: an engine may evaluate a density however it likes, so a
// Monte-Carlo marginal would be conformant today. Exact-or-refuse is this
// module's own choice, kept because a caller cannot otherwise tell a closed form
// from an estimate. See flatppl-dev/decisions-log.md 2026-08-06 and
// TODO-flatppl-js.md's three remaining MC density sites. Both exact devices the
// §06 sentence names are implemented:
//
//   closed form   — every node of the shared sub-DAG is Normal with an AFFINE
//                   location in its ancestors and a CONSTANT scale, so the
//                   marginal is exactly multivariate normal: returns
//                   { labels, mean, cov }.
//   enumeration   — some ancestors are finite discrete (Bernoulli, Categorical,
//                   Categorical0, Binomial) and the rest are linear-Gaussian
//                   given their atoms, so the marginal is a finite mixture:
//                   returns { labels, mixture: [{ logw, mean, cov }, …] }.
//                   Deterministic and exact — NOT Monte Carlo.
//
// A second closed form covers Normal observations with one shared Exponential
// variance. normalMarginal selects between the two families. Other shapes refuse.
//
// ── the linear-Gaussian sub-DAG ────────────────────────────────────────
//
// Recognition runs over ONE node table covering the joint's COMPONENTS and
// every stochastic ancestor they reach, closed transitively: a location that
// references a stochastic name adds that name's own law as a node. Composing
// affine maps through the intermediate nodes is what makes a hierarchical CHAIN
// analytic — `z ~ Normal(0,1); a ~ Normal(z,1); b ~ Normal(a,1)` scored as
// `lawof(record(a = a, b = b))` is exactly MvNormal([0,0], [[2,2],[2,3]]),
// with `a` a component AND `b`'s parent. Propagating moments over the whole
// table (rather than substituting a sibling's location into `b`) is what keeps
// Cov(a, b) = Var(a) = 2 instead of dropping the noise `a` and `b` share.
//
// Nodes are keyed by DRAW IDENTITY (the caller's `identity.keyOf` — clm's alias
// root), not by name, so a component and a marginalised ancestor that are the
// SAME draw collapse to one node. Without that they double-count: the component
// contributes fresh noise while the ancestor is integrated out separately, which
// silently under-states the cross-covariance of exactly the chain shape above.
//
// The moment propagation is the textbook one, over the nodes in topological
// order: for a node x_i = c_i + Σ_j b_ij x_j + ε_i with ε_i ~ Normal(0, σ_i²)
// independent of every ancestor,
//     mean_i    = c_i + Σ_j b_ij mean_j
//     cov[i][k] = Σ_j b_ij cov[j][k]        (k already placed, k ≠ i)
//     cov[i][i] = Σ_j b_ij cov[i][j] + σ_i²
// and the component block is the sub-matrix of the component rows — the
// remaining nodes are integrated out by construction. Pinned against
// Distributions.jl / scipy in test/joint-shared-ancestor-density.test.ts.
//
// CALLER-SUPPLIED INPUTS. A boundary the caller feeds (`opts.boundaries`) or a
// prior latent a likelihood is scored at is not a node of the sub-DAG: it enters
// each location as a symbolic INPUT, `%in:<name>`, with its coefficient. Means are
// affine in the inputs and covariances do not depend on them, since a scale is a
// constant. With the values known (a fed boundary) the means fold to numbers. With
// the values unknown until scoring (an MCMC point) the recognition carries
// `meanIn` and `scoreGaussianMarginal` evaluates it at the point. A FREE profile
// axis still refuses (`_reachesBlocked`): its values vary per grid point inside the
// worker, which this closed form never sees.
// ════════════════════════════════════════════════════════════════════════

const orchestrator = require('./orchestrator.ts');

// The enumeration cap, mirroring flatppl-rust's determiniser
// (`crates/determinizer/src/marginal.rs`, `MAX_ATOMS`): an enumerated logsumexp
// must stay small, so a finite but large support is treated as non-enumerable.
// Applied to each latent's own support AND to the product over several latents,
// which is the number of Gaussian blocks the mixture carries.
const MAX_ATOMS = 256;

// The finite-discrete distributions this module enumerates, with their atom sets
// per spec §08: `Bernoulli` support `booleans` ⇒ {0,1}; `Categorical(p)` support
// `interval(1, n)` ⇒ {1,…,n} ("Categories are numbered starting from 1,
// consistent with FlatPPL's 1-based indexing convention"); `Categorical0(p)`
// support `interval(0, n-1)`; `Binomial(n, p)` support `interval(0, n)`.
const DISCRETE_OPS = new Set(['Bernoulli', 'Categorical', 'Categorical0', 'Binomial']);

// An affine form over the sub-DAG's nodes: value = c + Σ coefs[key]·node(key).
type Affine = { c: number; coefs: Map<string, number> };

const ZERO = (): Affine => ({ c: 0, coefs: new Map() });
const AFFINE_VARIATE = '%gaussian-affine-variate';
// A caller-supplied input in an affine form: `{kind:'ref', ns:'%in', name}` in the
// IR, the key `%in:<name>` in a coefficient map. Never a node of the table.
const INPUT_NS = '%in';
const INPUT_PREFIX = '%in:';

// The inputs a recognition treats as symbolic. `scalars` are refs read as a
// number, `fields` are record-valued refs read through `get_field`. `values`
// holds `<name>` / `<record>.<field>` -> number when the caller knows them.
type LgInputs = {
  lawBoundary?: (name: string) => string;
  scalars: Set<string>;
  fields: Map<string, Set<string>>;
  values?: Record<string, number>;
};

// Rewrite an input to a symbolic ref, or substitute its supplied numeric value
// for a fixed-parameter marginal. Unresolved fixed-only inputs stay blocked.
function _inputMapper(inputs: LgInputs, fixedOnly = false): (ir: any) => any {
  const { mapIR } = require('./ir-walk.ts');
  const inputRef = (name: string, original: any) => {
    if (!fixedOnly) return { kind: 'ref', ns: INPUT_NS, name };
    const value = inputs.values?.[name];
    return Number.isFinite(value) ? { kind: 'lit', value } : original;
  };
  return (ir) => mapIR(ir, (n: any) => {
    // An integrated ancestor's law is expanded after the outer kernel cut.
    if (n?.kind === 'ref' && n.ns === 'self' && inputs.lawBoundary) {
      const name = inputs.lawBoundary(n.name);
      if (name !== n.name) n = { ...n, name };
    }
    if (n && n.kind === 'ref' && (n.ns === 'self' || n.ns === '%local')
        && inputs.scalars.has(n.name)) {
      return inputRef(n.name, n);
    }
    if (n && n.kind === 'call' && n.op === 'get_field' && Array.isArray(n.args)
        && n.args.length === 2 && n.args[0]?.kind === 'ref'
        && (n.args[0].ns === 'self' || n.args[0].ns === '%local')
        && n.args[1]?.kind === 'lit' && typeof n.args[1].value === 'string'
        && inputs.fields.get(n.args[0].name)?.has(n.args[1].value)) {
      return inputRef(n.args[0].name + '.' + n.args[1].value, n);
    }
    return n;
  });
}

function _addAffine(x: Affine, y: Affine, sign: number): Affine {
  const out: Affine = { c: x.c + sign * y.c, coefs: new Map(x.coefs) };
  y.coefs.forEach((v, k) => out.coefs.set(k, (out.coefs.get(k) || 0) + sign * v));
  return out;
}

function _scaleAffine(x: Affine, k: number): Affine {
  const out: Affine = { c: x.c * k, coefs: new Map() };
  x.coefs.forEach((v, n) => out.coefs.set(n, v * k));
  return out;
}

const _isConst = (a: Affine): boolean => a.coefs.size === 0;

// A numeric constant an IR expression resolves to, or null. A ref to a
// STOCHASTIC binding is never a constant — refuse rather than let
// resolveIRToValue walk into its law and evaluate a distribution call.
function _constant(ir: any, ctx: any): number | null {
  if (_refsStochastic(ir, ctx)) return null;
  let v: any;
  try { v = orchestrator.resolveIRToValue(ir, ctx.bindings, ctx.fixedValues); }
  catch (_) { return null; }
  return typeof v === 'number' && Number.isFinite(v) ? v : null;
}

// A constant numeric VECTOR an IR resolves to (a `Categorical`'s `p`), or null.
function _constantVector(ir: any, ctx: any): number[] | null {
  if (!ir || _refsStochastic(ir, ctx)) return null;
  let v: any;
  try { v = orchestrator.resolveIRToValue(ir, ctx.bindings, ctx.fixedValues); }
  catch (_) { return null; }
  const arr = Array.isArray(v) ? v
    : (v && v.data && typeof v.data.length === 'number' ? Array.from(v.data as any) : null);
  if (!arr || arr.length === 0) return null;
  return arr.every((e: any) => typeof e === 'number' && Number.isFinite(e))
    ? (arr as number[]) : null;
}

function _isStochasticBinding(b: any): boolean {
  return !!(b && b.phase === 'stochastic');
}

function _stochasticName(name: string, ctx: any): boolean {
  const b = ctx.bindings && ctx.bindings.get ? ctx.bindings.get(name) : null;
  return _isStochasticBinding(b);
}

function _refsStochastic(ir: any, ctx: any): boolean {
  const { walkIR } = require('./ir-walk.ts');
  let found = false;
  walkIR(ir, (n: any) => {
    if (found || !n || n.kind !== 'ref' || n.ns !== 'self') return;
    if (_stochasticName(n.name, ctx)) found = true;
  });
  return found;
}

// The refs an IR mentions, in either namespace. `%local` counts: an explicit
// boundary is fed under both its own name and its `%local` param alias.
// A `let` name (let-view.ts) is the let's value, not the binding it shares a
// spelling with, and its value's names are listed where it is read.
function _refNames(ir: any): string[] {
  const { walkIR } = require('./ir-walk.ts');
  const view = require('./let-view.ts').letView(ir);
  const out: string[] = [];
  walkIR(view.ir, (n: any) => {
    if (n && n.kind === 'ref' && (n.ns === 'self' || n.ns === '%local') && !view.isBound(n)) out.push(n.name);
  });
  return out;
}

// The STOCHASTIC names an IR references directly, deduplicated. Drives the
// transitive closure of the node table.
function _stochasticRefs(ir: any, ctx: any): string[] {
  const out: string[] = [];
  const seen = new Set<string>();
  for (const nm of _refNames(ir)) {
    if (seen.has(nm) || !_stochasticName(nm, ctx)) continue;
    seen.add(nm);
    out.push(nm);
  }
  return out;
}

// The first `blocked` name the given IRs reach, transitively through binding
// bodies, or null.
//
// This is the CALLER-SUBSTITUTED-VALUE guard. Every constant in the closed form
// is resolved from the model's own `bindings`/`fixedValues`, so a caller that
// substitutes a boundary — `lowerMeasure`'s `opts.boundaries` (the viewer's
// kernel/profile route, spec §04 functionof boundary substitution) or
// `opts.freeInputs` (the profile sweep axis the worker varies per grid point) —
// would get a number computed from the ORIGINAL value, silently ignoring the
// substitution. Refusing is the only sound answer available here: the previous
// MC reduce at least fed the boundary to the worker, so an exact-looking number
// that does not track the override would be a regression dressed as a fix.
//
// A stochastic binding is not followed: it is a node of the table, whose law is
// among `irs` already, with the inputs substituted. Following its raw binding body
// would find the substituted name there and refuse a marginal that is exact.
function _reachesBlocked(irs: any[], blocked: Set<string>, ctx: any): string | null {
  if (blocked.size === 0) return null;
  const seen = new Set<string>();
  const stack = irs.slice();
  while (stack.length > 0) {
    const ir = stack.pop();
    if (!ir) continue;
    for (const ref of _refNames(ir)) {
      if (blocked.has(ref)) return ref;
      if (seen.has(ref)) continue;
      seen.add(ref);
      const b = ctx.bindings && ctx.bindings.get ? ctx.bindings.get(ref) : null;
      if (b && b.ir && !_isStochasticBinding(b)) stack.push(b.ir);
    }
  }
  return null;
}

// Parse `ir` as an affine form over the sub-DAG's nodes. `keyFor` maps a
// stochastic name to its node key; `atoms` pins the nodes an enumeration has
// fixed to a value, which enter as plain constants. Returns null when the
// expression is not affine (a product of two nodes, a nonlinear op, a ref to a
// stochastic name with no node).
// A shared intermediate of a parameter is a `let` name (let-view.ts): the
// parse reads it as its value.
function _affine(ir: any, keyFor: (nm: string) => string | null,
                 atoms: Map<string, number>, ctx: any, formal?: string, view?: any): Affine | null {
  if (!ir || typeof ir !== 'object') return null;
  if (!view) {
    view = require('./let-view.ts').letView(ir);
    ir = view.ir;
  }
  if (view.isBound(ir) || (ir.kind === 'call' && ir.op === 'let')) {
    return _affine(view.resolve(ir), keyFor, atoms, ctx, formal, view);
  }
  if (ir.kind === 'lit') {
    return typeof ir.value === 'number' && Number.isFinite(ir.value)
      ? { c: ir.value, coefs: new Map() } : null;
  }
  if (ir.kind === 'ref') {
    if (ir.ns === INPUT_NS) return { c: 0, coefs: new Map([[INPUT_PREFIX + ir.name, 1]]) };
    if (formal && ir.name === formal && (ir.ns === '%local' || ir.ns === 'self')) {
      return { c: 0, coefs: new Map([[AFFINE_VARIATE, 1]]) };
    }
    if (ir.ns === 'self' && _stochasticName(ir.name, ctx)) {
      const key = keyFor(ir.name);
      if (key == null) return null;
      const pinned = atoms.get(key);
      if (pinned !== undefined) return { c: pinned, coefs: new Map() };
      return { c: 0, coefs: new Map([[key, 1]]) };
    }
    /* c8 ignore start -- unexercised: a fixed-phase ref the fold left in place.
       Every fixed binding in the tested models reaches _affine already folded
       to a `lit`, so this is the capability rather than the common path;
       dropping it would refuse an otherwise-analytic marginal. */
    const k = _constant(ir, ctx);
    return k == null ? null : { c: k, coefs: new Map() };
    /* c8 ignore stop */
  }
  if (ir.kind !== 'call' || !Array.isArray(ir.args)) return null;
  const container = view.resolve(ir.args[0]);
  if (ir.op === 'sum' && ir.args.length === 1 && container?.op === 'vector') {
    return _affine({ kind: 'call', op: 'add', args: container.args }, keyFor, atoms, ctx, formal, view);
  }
  if (ir.op === 'get' && container?.kind === 'ref' && container.ns === 'self') {
    const k = _constant(view.close(ir), ctx);
    return k == null ? null : { c: k, coefs: new Map() };
  }
  if (ir.op === 'get' && ir.args.length === 2 && container?.op === 'vector') {
    const index = _constant(view.close(ir.args[1]), ctx);
    return index != null && Number.isInteger(index)
      ? _affine(container.args[index - 1], keyFor, atoms, ctx, formal, view) : null;
  }
  const parts: Affine[] = [];
  for (const a of ir.args) {
    const p = _affine(a, keyFor, atoms, ctx, formal, view);
    if (!p) return null;
    parts.push(p);
  }
  switch (ir.op) {
    case 'add':
      return parts.length >= 1
        ? parts.reduce((acc, p) => _addAffine(acc, p, 1), ZERO()) : null;
    case 'sub':
      return parts.length === 2 ? _addAffine(parts[0], parts[1], -1) : null;
    case 'neg':
      return parts.length === 1 ? _scaleAffine(parts[0], -1) : null;
    case 'mul': {
      if (parts.length !== 2) return null;
      if (_isConst(parts[1])) return _scaleAffine(parts[0], parts[1].c);
      if (_isConst(parts[0])) return _scaleAffine(parts[1], parts[0].c);
      return null;                       // node × node — not affine
    }
    case 'divide': {
      if (parts.length !== 2 || !_isConst(parts[1]) || parts[1].c === 0) return null;
      return _scaleAffine(parts[0], 1 / parts[1].c);
    }
    default:
      return null;
  }
}

// Affine pushforwards preserve Gaussianity. Keep the variate symbolic while
// parsing the map, so nonlinear maps and latent coefficients still refuse.
function _gaussianLaw(ir: any, keyFor: (nm: string) => string | null,
                      atoms: Map<string, number>, ctx: any): any {
  if (ir?.op === 'pushfwd' && ir.bijection?.fForward) {
    const f = ir.bijection.fForward;
    const map = _affine(f.body, keyFor, atoms, ctx, f.paramName);
    const scale = map?.coefs.get(AFFINE_VARIATE);
    if (!map || scale == null || !Number.isFinite(scale) || scale === 0) {
      return { refuse: ' has no scalar affine map with a constant nonzero scale' };
    }
    const base = _gaussianLaw(ir.args[1], keyFor, atoms, ctx);
    if (base.refuse) return base;
    map.coefs.delete(AFFINE_VARIATE);
    return { loc: _addAffine(_scaleAffine(base.loc, scale), map, 1),
      sd: Math.abs(scale) * base.sd };
  }
  if (ir?.op !== 'Normal' && ir?.op !== 'Dirac') {
    return { refuse: ' does not have a scalar Gaussian base' };
  }
  const deterministic = ir.op === 'Dirac';
  const loc = _affine(_distParamIR(ir, deterministic ? 'value' : 'mu'), keyFor, atoms, ctx);
  if (!loc) {
    return { refuse: "'s location is not an affine function of the "
      + "sub-DAG's stochastic nodes with constant coefficients" };
  }
  const sd = deterministic ? 0 : _constant(_distParamIR(ir, 'sigma'), ctx);
  if (sd == null || (!deterministic && !(sd > 0))) {
    return { refuse: "'s scale is not a positive constant (a latent in "
      + 'the scale is not a linear-Gaussian shape)' };
  }
  return { loc, sd };
}

// A distribution call's parameter IR by declared name, accepting both the
// keyword and the positional spelling. The name→position mapping comes from
// the sampler registry (the ONE catalogue), mirroring density.ts's broadcast
// parameter resolution rather than restating the order here.
function _distParamIR(ir: any, param: string): any {
  const samplerLib = require('./sampler.ts');
  // Throws for an unknown op; callers reach here only for a known distribution.
  const entry = samplerLib.lookupDistribution(ir);
  const kwargs = ir.kwargs || {};
  if (Object.prototype.hasOwnProperty.call(kwargs, param)) return kwargs[param];
  /* c8 ignore start -- unexercised: the registry keyword-alias path. None of the
     distributions this module reads (`Normal`, `Bernoulli`, `Categorical`,
     `Categorical0`, `Binomial`) declares an alias; the lookup stays generic so
     adding one cannot silently read the wrong keyword. */
  const alias = (entry.aliases || {})[param];
  if (alias && Object.prototype.hasOwnProperty.call(kwargs, alias)) return kwargs[alias];
  /* c8 ignore stop */
  if (Object.keys(kwargs).length > 0) return null;
  const idx = entry.params.indexOf(param);
  const args = Array.isArray(ir.args) ? ir.args : [];
  return idx >= 0 && idx < args.length ? args[idx] : null;
}

function _describeOp(ir: any): string {
  if (ir && ir.kind === 'call' && typeof ir.op === 'string') return "a '" + ir.op + "'";
  /* c8 ignore start -- unexercised: a component that is not a call at all.
     clm's _isMeasureNode gate keeps the BODY a call and every joint field in
     the tested models is one; kept so the refusal still reads sanely. */
  return 'not a distribution call';
  /* c8 ignore stop */
}

type ComponentLabel = string | (string | number)[];
type DrawIdentity = {
  keyOf: (nm: string) => string;
  componentKeys?: Array<string | null> | null;
  reified?: boolean;
  children?: (name: string) => Array<{ label: string; binding: string }> | null;
};

// §06: a nested record or vector still contributes one observed coordinate
// per draw. Keep the path into the point and the identity of the draw together
// so a shared parent contributes covariance across the whole product.
function _components(body: any, identity: DrawIdentity) {
  const labels: ComponentLabel[] | null = body?.fields ? [] : null;
  const irs: any[] = [], sources: (string | null)[] = [];
  function visit(ir: any, path: (string | number)[], source: string | null) {
    if (ir?.op === 'joint' || ir?.op === 'record') {
      const children = source && identity.children?.(source);
      const parts = ir.fields ?? ir.args;
      if (parts?.length) {
        parts.forEach((part: any, i: number) => {
          const key = !path.length ? identity.componentKeys?.[i] : null;
          const name = key ?? part.source ?? (children ? children[i]?.binding : null);
          visit(ir.fields ? part.value : part, [...path, ir.fields ? part.name : i], name);
        });
        return;
      }
    }
    labels?.push(path.length === 1 ? String(path[0]) : path);
    irs.push(ir);
    sources.push(source);
  }
  visit(body, [], null);
  return { labels, irs, sources, reified: identity.reified };
}

// ── the node table ────────────────────────────────────────────────────────

// One node of the shared sub-DAG. `component` marks the observed coordinates;
// every other node is integrated out (Gaussian) or enumerated (discrete).
type TableNode = {
  copyOf?: string;           // independent draw with the same Gaussian moments
  scope?: string;            // private ancestor identities of a nested law
  key: string;
  what: string;              // how a refusal names this node
  ir: any;                   // the distribution call
  component: number | null;  // component index, or null
  atoms?: number[];          // discrete only
  logMass?: number[];        // discrete only
};

// Classify a distribution call as a finite discrete latent and return its atoms
// with their log-masses. Returns null when the call is not one of the four
// enumerable distributions, or `{ refuse }` when it is one but its support is
// not a statically-resolvable size within the cap.
function _discreteNode(ir: any, what: string, ctx: any, conditional = false): any {
  if (!ir || ir.kind !== 'call' || !DISCRETE_OPS.has(ir.op)) return null;
  const prims = require('./density-prims.ts');
  const tooBig = (n: number) => ({ refuse: what + ' has ' + n + ' atoms, above the '
    + 'enumeration cap of ' + MAX_ATOMS + ' — a finite but large discrete latent is '
    + 'treated as non-enumerable (the cap matches the determiniser\'s)' });
  let atoms: number[];
  let params: any;
  if (ir.op === 'Bernoulli') {
    const p = _constant(_distParamIR(ir, 'p'), ctx);
    if (conditional && p == null) return { atoms: [0, 1] };
    if (p == null || !(p >= 0 && p <= 1)) {
      return { refuse: what + "'s `p` is not a constant in [0, 1] given the enumerated ancestors" };
    }
    atoms = [0, 1];
    params = { p };
  } else if (ir.op === 'Binomial') {
    const n = _constant(_distParamIR(ir, 'n'), ctx);
    const p = _constant(_distParamIR(ir, 'p'), ctx);
    if (n == null || !Number.isInteger(n) || n < 1 || (p == null ? !conditional : !(p >= 0 && p <= 1))) {
      return { refuse: what + "'s `n`/`p` are not constants with an integer `n` ≥ 1, "
        + 'so its atom masses are unknown' };
    }
    if (n + 1 > MAX_ATOMS) return tooBig(n + 1);
    atoms = [];
    for (let k = 0; k <= n; k++) atoms.push(k);
    if (p == null) return { atoms };
    params = { n, p };
  } else {
    const p = _constantVector(_distParamIR(ir, 'p'), ctx);
    if (!p) {
      return { refuse: what + "'s `p` is not a constant probability vector, so its "
        + 'category count is not statically known' };
    }
    if (p.length > MAX_ATOMS) return tooBig(p.length);
    const base = ir.op === 'Categorical' ? 1 : 0;   // §08: Categorical is 1-based
    atoms = [];
    for (let i = 0; i < p.length; i++) atoms.push(base + i);
    params = { p };
  }
  const logMass = atoms.map((k) => prims.builtinLogdensityof(ir.op, params, k));
  return { atoms, logMass };
}

/**
 * Build the node table: the components plus every stochastic ancestor they
 * reach, closed transitively and keyed by draw identity. Returns
 * `{ nodes, compKeys }` or `{ refuse }`.
 */
function _buildTable(comps: any, marginalize: string[], keyOf: (nm: string) => string,
                     ctx: any, mapIR: (ir: any) => any, boundaries: Set<string>): any {
  const nodes = new Map<string, TableNode>();
  const compKeys: string[] = [];

  // Components first, so a marginalised ancestor that IS one of them merges
  // into the component's node instead of being integrated out separately.
  for (let i = 0; i < comps.irs.length; i++) {
    const what = comps.labels ? "component '" + comps.labels[i] + "'" : 'the component measure';
    const src = comps.sources[i];
    // A component with no recoverable draw identity gets a private key. Safe for
    // a single component (nothing can reference it), but with siblings an
    // unidentified component could BE one of the ancestors — refuse rather than
    // risk double-counting it.
    const key = src != null ? keyOf(src) : '%component' + i;
    if (src == null && comps.irs.length > 1) {
      return { refuse: what + ' carries no draw identity, so the recogniser cannot '
        + 'tell whether it is one of the marginalised ancestors — refused rather '
        + 'than risk double-counting a shared draw' };
    }
    if (nodes.has(key)) {
      return { refuse: what + ' and ' + (nodes.get(key) as TableNode).what
        + ' are the same draw, so the joint law is singular' };
    }
    nodes.set(key, { key, what, ir: mapIR(comps.irs[i]), component: i });
    compKeys.push(key);
  }

  // The marginalised ancestors, plus the transitive closure over every node's
  // location — a chain's intermediate node is not in `marginalize` when it is a
  // component's parent only, and composing through it is what makes the chain
  // analytic. `keyOfName` records how each name resolved, for the affine parse.
  const keyOfName = new Map<string, string>();
  const discrete: TableNode[] = [];
  let combos = 1;
  const visitLaw = (n: TableNode): { refuse: string } | null => {
    if (n.ir && n.ir.kind === 'call'
        && (n.ir.op === 'Normal' || (n.ir.op === 'Dirac' && (n.component == null || comps.reified))
          || (n.ir.op === 'pushfwd' && n.ir.bijection?.fForward))) {
      for (const ref of _stochasticRefs(n.ir, ctx)) {
        const bad = visit(ref, "the stochastic ancestor '" + ref + "'", n.scope);
        if (bad) return bad;
      }
      return null;
    }
    // A named record can observe a finite coordinate alongside Gaussian
    // coordinates. Its mass is pinned to the observed value when scoring.
    if (n.component == null || comps.labels) {
      // §08: Bernoulli and Binomial have fixed atoms for fixed trial
      // count. A probability may depend on earlier finite draws.
      const d = _discreteNode(n.ir, n.what, ctx, true);
      if (d && d.refuse) return d;
      if (d) {
        if (!d.logMass) {
          for (const ref of _stochasticRefs(n.ir, ctx)) {
            const bad = visit(ref, "the stochastic ancestor '" + ref + "'", n.scope);
            if (bad) return bad;
          }
        }
        n.atoms = d.atoms;
        n.logMass = d.logMass;
        discrete.push(n);
        combos *= d.atoms.length;
        if (combos > MAX_ATOMS) {
          return { refuse: 'enumerating ' + discrete.length + ' discrete ancestors takes '
            + combos + ' atom combinations, above the cap of ' + MAX_ATOMS };
        }
        return null;
      }
    }
    return { refuse: n.what + ' is ' + _describeOp(n.ir) + ', not a Normal in a '
      + 'linear-Gaussian sub-DAG or an enumerable discrete ancestor' };
  };

  // §04: each nested lawof absorbs a private graph. Once that graph is
  // Gaussian, further draws can copy its scalar moments without copying
  // its ancestors. Each nontrivial discrete choice needs its own pin.
  const gaussianDraw = new Map<string, TableNode>();
  const visit = (name: string, what: string, scope = ''): { refuse: string } | null => {
    const key = scope + keyOf(name);
    keyOfName.set(scope + name, key);
    if (nodes.has(key)) return null;
    const b = ctx.bindings?.get(name);
    const inner = b?.absorbedByLaw && b.ir?.op === 'draw' && b.ir.args[0]?.name;
    // A captured kernel already has private copies of its internal draws.
    // Re-scoping its supplied inputs would detach them from their siblings.
    const source = inner && ctx.bindings.get(inner);
    const output = source?.ir?.args?.[0]?.name;
    const nested = source?.type === 'lawof' && !ctx.bindings.get(output)?.lawInputs?.size;
    const first = nested && gaussianDraw.get(inner);
    if (first) {
      nodes.set(key, { key, what, ir: first.ir, component: null, copyOf: first.key });
      return null;
    }
    let law: any = null;
    try { law = orchestrator.expandMeasure(name, ctx); } catch (_) { /* refused below */ }
    if (!law) return { refuse: what + ' has no expandable law' };
    // Hidden draws can use the same deterministic arguments as the output.
    if (_stochasticRefs(law, ctx).some(n => ctx.derivations?.[n]?.kind === 'evaluate')) {
      law = require('./materialiser-shared.ts').inlineBoundaryDerivations(law, boundaries, ctx, { valueLets: true });
    }
    const childScope = nested ? '%law' + nodes.size + ':' : scope;
    const node: TableNode = { key, what, ir: mapIR(law), component: null, scope: childScope };
    nodes.set(key, node);
    const before = combos;
    const bad = visitLaw(node);
    if (bad) return bad;
    if (nested && combos === before && !node.atoms) gaussianDraw.set(inner, node);
    return null;
  };
  for (const name of marginalize) {
    const bad = visit(name, "the marginalised ancestor '" + name + "'");
    if (bad) return bad;
  }
  for (const key of compKeys) {
    const bad = visitLaw(nodes.get(key)!);
    if (bad) return bad;
  }
  return { nodes, compKeys, discrete, keyOfName };
}

// ── moments ───────────────────────────────────────────────────────────────

// The component block's (mean, cov) for one pinned assignment of the discrete
// ancestors. Returns `{ refuse }` when a location or scale is not linear-Gaussian.
function _blockMoments(nodes: Map<string, TableNode>, compKeys: string[],
                       keyOfName: Map<string, string>, atoms: Map<string, number>,
                       ctx: any): any {
  // Every Gaussian node's (affine location, constant scale) under this pinning.
  // The null return is defensive: `_buildTable` registers a node for every
  // stochastic ref it finds in every node's IR, so a ref reaching the affine
  // parse always has one. Returning null makes an unregistered ref a refusal
  // rather than a coefficient on a key with no moments.
  const keyFor = (nm: string, scope = ''): string | null => {
    const k = keyOfName.get(scope + nm);
    return k !== undefined && nodes.has(k) ? k : null;
  };
  const laws = new Map<string, { loc: Affine; sd: number }>();
  for (const n of nodes.values()) {
    if (atoms.has(n.key)) continue;                 // enumerated, not Gaussian
    if (n.copyOf) continue;                         // use the original moments below
    const law = _gaussianLaw(n.ir, name => keyFor(name, n.scope), atoms, ctx);
    if (law.refuse) return { refuse: n.what + law.refuse };
    laws.set(n.key, law);
  }

  // Topological order over the node-to-node affine dependencies.
  const order: string[] = [];
  const state = new Map<string, number>();          // 1 in progress, 2 done
  const visit = (key: string): string | null => {
    if (state.get(key) === 2) return null;
    /* c8 ignore start -- defensive: a cyclic node graph. A binding cycle
       (including a mutual stochastic one) is dropped with a diagnostic long
       before any derivation is buildable (self-referential-derivation.test.ts),
       so this turns an unreachable infinite recursion into a refusal. */
    if (state.get(key) === 1) {
      return "the sub-DAG's dependency graph is cyclic through "
        + (nodes.get(key) as TableNode).what;
    }
    /* c8 ignore stop */
    state.set(key, 1);
    const copy = nodes.get(key)!.copyOf;
    for (const p of copy ? [copy] : laws.get(key)!.loc.coefs.keys()) {
      if (p.startsWith(INPUT_PREFIX)) continue;     // an input is not a node
      const bad = visit(p);
      if (bad) return bad;
    }
    state.set(key, 2);
    order.push(key);
    return null;
  };
  for (const key of nodes.keys()) {
    if (atoms.has(key)) continue;
    const bad = visit(key);
    if (bad) return { refuse: bad };
  }

  // Node moments, parents first.
  const idx = new Map<string, number>();
  order.forEach((key, i) => idx.set(key, i));
  const n = order.length;
  const mean = new Array(n).fill(0);
  // The part of each mean that is affine in the inputs: input key -> coefficient.
  const meanIn: Array<Record<string, number>> = Array.from({ length: n }, () => ({}));
  const cov: number[][] = Array.from({ length: n }, () => new Array(n).fill(0));
  for (let i = 0; i < n; i++) {
    const copy = nodes.get(order[i])!.copyOf;
    if (copy) {
      const j = idx.get(copy)!;
      mean[i] = mean[j];
      meanIn[i] = meanIn[j];
      cov[i][i] = cov[j][j];  // all cross-covariances start at zero
      continue;
    }
    const { loc, sd } = laws.get(order[i]) as { loc: Affine; sd: number };
    let m = loc.c;
    loc.coefs.forEach((b, p) => {
      if (p.startsWith(INPUT_PREFIX)) {
        meanIn[i][p] = (meanIn[i][p] || 0) + b;
        return;
      }
      const j = idx.get(p) as number;
      m += b * mean[j];
      for (const key in meanIn[j]) meanIn[i][key] = (meanIn[i][key] || 0) + b * meanIn[j][key];
    });
    mean[i] = m;
    for (let k = 0; k < i; k++) {
      let c = 0;
      loc.coefs.forEach((b, p) => { if (!p.startsWith(INPUT_PREFIX)) c += b * cov[idx.get(p) as number][k]; });
      cov[i][k] = c;
      cov[k][i] = c;
    }
    let vi = sd * sd;
    loc.coefs.forEach((b, p) => { if (!p.startsWith(INPUT_PREFIX)) vi += b * cov[i][idx.get(p) as number]; });
    cov[i][i] = vi;
  }

  // The component block: the observed rows/columns. The remaining nodes are
  // integrated out by having contributed their moments to these.
  const k = compKeys.length;
  const rows = compKeys.map((key) => idx.get(key) as number);
  const cMean = rows.map((r) => mean[r]);
  const cMeanIn = rows.map((r) => meanIn[r]);
  const cCov: number[][] = Array.from({ length: k },
    (_v, i) => Array.from({ length: k }, (_w, j) => cov[rows[i]][rows[j]]));
  if (cCov.some((row, i) => row[i] === 0)) return { refuse: 'the observed law contains a deterministic coordinate' };
  // A point-valued component can be a linear combination of several others.
  // Test in units of each coordinate's standard deviation. Testing a
  // Cholesky pivot against zero admits a rounded positive pivot on a line.
  if (k > 1 && compKeys.some(key => laws.get(key)?.sd === 0)) {
    const scales = cCov.map((row, i) => Math.sqrt(row[i]));
    const data = Float64Array.from(cCov.flatMap((row, i) => row.map((x, j) => x / scales[i] / scales[j])));
    if (require('./ext-linalg.ts')._rank({ shape: [k, k], data }, -1, 0) < k) {
      return { refuse: 'the observed Gaussian coordinates do not have a full-rank covariance' };
    }
  }
  return { mean: cMean, meanIn: cMeanIn, cov: cCov };
}

/**
 * Recognise the marginal of a shared-ancestor joint law, or refuse.
 *
 * `body` is a clm body containing Normal or scalar affine Gaussian measures;
 * `marginalize` names the stochastic ancestors integrated out. `substituted`
 * names the inputs the CALLER feeds instead of the model's own values (clm's
 * `explicit` / `free` input kinds); the closed form reads constants from the
 * model, so any dependence on one of those is refused rather than answered from
 * the un-substituted value.
 *
 * `identity` is REQUIRED and throws when absent. Its `keyOf` maps a binding name
 * to its draw identity (clm's alias root) so a component and an ancestor that are
 * the same draw collapse to one node. Defaulting it to the identity function
 * `nm => nm` would incorrectly treat aliases within one law as independent
 * draws. Product components already have distinct law scopes. A caller that
 * cannot supply draw identities must get an error, never a number.
 *
 * Returns `{ labels, mean, cov }` for a pure linear-Gaussian sub-DAG,
 * `{ labels, mixture: [{ logw, mean, cov }, …] }` when a finite discrete
 * ancestor is enumerated, or `{ refuse: <reason> }`. `labels` is null for a
 * positional/scalar variate.
 */
function recogniseGaussianMarginal(
  body: any, marginalize: string[], ctx: any, substituted: Set<string> | undefined,
  identity: DrawIdentity,
  inputs: LgInputs = { scalars: new Set<string>(), fields: new Map<string, Set<string>>() },
): any {
  if (!identity || typeof identity.keyOf !== 'function') {
    throw new Error('linear-gaussian.recogniseGaussianMarginal: identity.keyOf is '
      + 'required — without draw identities a component and a marginalised ancestor '
      + 'that are the same draw are double-counted, which scores a wrong covariance '
      + 'instead of refusing');
  }
  const keyOf = identity.keyOf;
  // §04: a projection reads the corresponding draw, whether its product
  // is hidden or observed alongside another marginalised coordinate.
  const products = new Set([...marginalize, ...(identity.componentKeys ?? [])]);
  const projected = new Set<string>();
  body = require('./ir-walk.ts').mapIRScoped(body, (ir: any, shadowed: Set<string>) => {
    if (!['get_field', 'get', 'get0'].includes(ir?.op) || ir.args?.length !== 2) return ir;
    const [base, index] = ir.args;
    if (base.ns !== 'self' || index.kind !== 'lit'
        || shadowed.has(base.name) || !products.has(base.name)) return ir;
    const parts = identity.children?.(base.name);
    const child = ir.op === 'get_field' ? parts?.find(p => p.label === index.value)
      : parts?.[index.value - Number(ir.op === 'get')];
    if (!child || (ctx.bindings?.get(child.binding)?.type !== 'draw'
        && !identity.children?.(child.binding))) return ir;
    // The chosen field may itself be a record or vector. A subsequent
    // projection reads that private product in the same trace.
    products.add(child.binding);
    projected.add(base.name);
    if (ctx.bindings.get(child.binding)?.phase === 'fixed') {
      const law = orchestrator.expandMeasure(child.binding, ctx);
      if (law?.op === 'Dirac') return law.kwargs?.value ?? law.args[0];
    }
    return { kind: 'ref', ns: 'self', name: child.binding };
  });
  const comps = _components(body, identity);
  const mapIR = _inputMapper(inputs);
  const blocked = new Set<string>(substituted);
  inputs.scalars.forEach((nm) => blocked.add(nm));
  inputs.fields.forEach((_f, nm) => blocked.add(nm));
  const table = _buildTable(comps, marginalize.filter(n => !projected.has(n)), keyOf, ctx, mapIR, blocked);
  if (table.refuse) return table;
  const { nodes, compKeys, discrete, keyOfName } = table as {
    nodes: Map<string, TableNode>; compKeys: string[]; discrete: TableNode[];
    keyOfName: Map<string, string>;
  };

  // Caller-substituted inputs (see _reachesBlocked): checked over the body AND
  // every node's law, since a substituted value most often reaches the marginal
  // through an ancestor's parameters (`z ~ Normal(m, 1)` with `m` overridden)
  // rather than through a component directly.
  const irs: any[] = [mapIR(body)];
  nodes.forEach((n) => irs.push(n.ir));
  // An input is read only through its `%in` ref. Any other route to its name is
  // a binding the closed form would evaluate from the model's own value.
  const hit = _reachesBlocked(irs, blocked, ctx);
  if (hit) {
    return { refuse: "the marginal depends on '" + hit + "', which the caller "
      + 'substitutes (an explicit boundary value or a free profile axis). The '
      + "closed form is built from the model's own constants, so it would ignore "
      + 'the substitution — refused rather than returning an exact-looking number '
      + 'that does not track the fed value' };
  }

  if (discrete.length === 0) {
    const b = _blockMoments(nodes, compKeys, keyOfName, new Map<string, number>(), ctx);
    if (b.refuse) return b;
    return { labels: comps.labels, ..._withInputs(b, inputs) };
  }

  // Enumeration (§06's second permitted device): one Gaussian block per atom
  // combination, weighted by the atoms' joint mass. Deterministic and exact —
  // density(y) = Σ_k P(z = k) · density(y | z = k).
  const gaussianKeys = compKeys.filter(key => !nodes.get(key)!.atoms);
  const labels = comps.labels?.filter((_, i) => !nodes.get(compKeys[i])!.atoms) ?? null;
  const observed = discrete.filter(n => n.component != null);
  const mixture = [];
  const sizes = discrete.map((n) => (n.atoms as number[]).length);
  const total = sizes.reduce((a, b) => a * b, 1);
  for (let c = 0; c < total; c++) {
    const atoms = new Map<string, number>();
    let logw = 0;
    let rest = c;
    for (let d = 0; d < discrete.length; d++) {
      const j = rest % sizes[d];
      rest = (rest - j) / sizes[d];
      atoms.set(discrete[d].key, (discrete[d].atoms as number[])[j]);
      if (discrete[d].logMass) logw += discrete[d].logMass![j];
    }
    // A component may occur before its parent in the record. Evaluate
    // conditional masses only once the entire assignment is available.
    for (const n of discrete) {
      if (n.logMass || logw === -Infinity) continue;
      const ir = require('./ir-walk.ts').mapIRScoped(n.ir, (a: any, bound: Set<string>) => {
        if (a.kind !== 'ref' || a.ns !== 'self' || bound.has(a.name)) return a;
        const key = keyOfName.get((n.scope ?? '') + a.name);
        return key && atoms.has(key) ? { kind: 'lit', value: atoms.get(key) } : a;
      });
      const d = _discreteNode(ir, n.what, ctx);
      if (d.refuse) return d;
      logw += d.logMass[atoms.get(n.key)!];
    }
    if (logw === -Infinity) continue;               // a zero-mass atom drops out
    const b = _blockMoments(nodes, gaussianKeys, keyOfName, atoms, ctx);
    if (b.refuse) return b;
    const pins = observed.map(n => ({ label: comps.labels![n.component!], value: atoms.get(n.key) }));
    mixture.push({ logw, pins, ..._withInputs(b, inputs) });
  }
  return { labels, mixture };
}

// Fold the inputs' numeric values into a block's means when every one is known.
// Otherwise keep the affine part (`meanIn`) for `scoreGaussianMarginal`, which
// takes the values at the point it scores.
function _withInputs(b: any, inputs: LgInputs): any {
  const needed = new Set<string>();
  b.meanIn.forEach((row: Record<string, number>) => { for (const key in row) needed.add(key); });
  if (needed.size === 0) return { mean: b.mean, cov: b.cov };
  const values = inputs.values;
  if (values && [...needed].every((key) => Number.isFinite(values[key.slice(INPUT_PREFIX.length)]))) {
    const mean = b.mean.map((m: number, k: number) => {
      let out = m;
      for (const key in b.meanIn[k]) out += b.meanIn[k][key] * values[key.slice(INPUT_PREFIX.length)];
      return out;
    });
    return { mean, cov: b.cov };
  }
  return { mean: b.mean, meanIn: b.meanIn, cov: b.cov };
}

/**
 * Score a recognised marginal at `observed`, reusing the engine's canonical
 * MvNormal / Normal closed forms (density-prims) rather than a second
 * implementation of the same maths. A mixture logsumexps its mass-weighted
 * blocks (§06's enumeration device).
 */
function scoreGaussianMarginal(g: any, observed: any, inputValues?: Record<string, number>): number {
  if (!g.mixture) return _scoreBlock(_meanAt(g, inputValues), g.cov, g.labels, observed);
  let max = -Infinity;
  const terms = g.mixture.map((b: any) => {
    for (const pin of b.pins ?? []) {
      const v = observedField(observed, pin.label);
      if ((typeof v === 'boolean' ? Number(v) : v) !== pin.value) return -Infinity;
    }
    const t = b.logw + (b.mean.length ? _scoreBlock(_meanAt(b, inputValues), b.cov, g.labels, observed) : 0);
    if (t > max) max = t;
    return t;
  });
  /* c8 ignore start -- unexercised: every block underflowing to -∞ at once.
     Zero-mass atoms are dropped at recognition and each surviving block is a
     proper Gaussian, so a finite point always leaves one finite term. Guards
     the logsumexp shift against NaN if that ever stops holding. */
  if (max === -Infinity) return -Infinity;
  /* c8 ignore stop */
  let sum = 0;
  for (const t of terms) sum += Math.exp(t - max);
  return max + Math.log(sum);
}

/** §06 marginal integral for Normal observations sharing one Exponential
 * variance. Only the variance draw is absorbed; the location, rate and shape
 * must be fixed at this call. An iid product of already reified laws is
 * lowered separately, with an independent variance for each copy. */
function exponentialVariance(body: any, marginalize: string[], ctx: any, blocked: Set<string>,
                            inputs: LgInputs, keyOf: (name: string) => string): any {
  const normal = body.op === 'iid' ? body.args[0] : body;
  if (normal?.op !== 'Normal' || marginalize.length !== 1) return null;
  const scale = _distParamIR(normal, 'sigma');
  if (scale?.op !== 'sqrt' && scale?.op !== 'pow') return null;
  const bind = _inputMapper(inputs, true);
  if (scale.op === 'pow' && _constant(bind(scale.args[1]), ctx) !== 0.5) return null;
  const variance = scale.args[0];
  if (variance?.kind !== 'ref' || variance.ns !== 'self'
      || keyOf(variance.name) !== keyOf(marginalize[0])) return null;
  const law = bind(orchestrator.expandMeasure(marginalize[0], ctx));
  if (law?.op !== 'Exponential') return null;
  const cuts = new Set([...blocked, ...inputs.scalars, ...inputs.fields.keys()]);
  const boundBody = bind(body);
  if (_reachesBlocked([boundBody, law], cuts, ctx)) return null;
  const rate = _constant(_distParamIR(law, 'rate'), ctx);
  const mean = _constant(bind(_distParamIR(normal, 'mu')), ctx);
  const dims = body.op === 'iid'
    ? require('./derivations.ts').iidDims(boundBody, ctx.bindings, ctx.fixedValues) : [];
  return rate != null && rate > 0 && mean != null && dims ? { rate, mean, dims } : null;
}

/** Recognise the supported Normal marginal families for a CLM density reduce. */
function normalMarginal(body: any, marginalize: string[], ctx: any, blocked: Set<string>, identity: any,
                        inputs: LgInputs = { scalars: new Set(), fields: new Map() }): any {
  const variance = exponentialVariance(body, marginalize, ctx, blocked, inputs, identity.keyOf);
  if (variance) return { method: 'analytic-exponential-variance', variance };
  const g = recogniseGaussianMarginal(body, marginalize, ctx, blocked, identity, inputs);
  return g.refuse ? { method: 'refuse', reason: g.refuse }
    : { method: g.mixture ? 'analytic-mixture' : 'analytic-gaussian', gaussian: g };
}

/** Integrate λ exp(-λv) (2πv)^(-n/2) exp(-r²/(2v)) over v > 0 (DLMF 10.32.10).
 * The modified Bessel K integral has order 1-n/2 and argument √(2λ) r.
 * For n=1 and 3, K_{±1/2} gives the elementary Laplace and radial laws. */
function scoreExponentialVariance({ rate, mean, dims }: any, observed: any): number {
  const values = require('./value.ts');
  const point = values._logicalDense(values.asValue(observed));
  if (point.im || values.outerRankOf(point) !== dims.length || point.shape.length !== dims.length
      || dims.some((d: number, i: number) => d !== point.shape[i])) {
    throw new Error('density: expected a real variate of shape [' + dims + '] for the Normal variance mixture');
  }
  const n = point.data.length;
  if (n === 0) return 0;
  let r = 0;
  for (const x of point.data) r = Math.hypot(r, x - mean);
  const logRate = Math.log(rate);
  const z = Math.SQRT2 * Math.sqrt(rate) * r;
  if (n === 1) return (logRate - Math.LN2) / 2 - z;
  if (r === 0) return Infinity;
  if (z === Infinity) return -Infinity;
  const log2pi = Math.log(2 * Math.PI);
  if (n === 3) return logRate - log2pi - Math.log(r) - z;
  const order = 1 - n / 2;
  return Math.LN2 + logRate - n / 2 * log2pi
    + order * (Math.log(r) - (Math.LN2 + logRate) / 2)
    + require('./bessel-real-order.ts').logBesselK(order, z);
}

// The input names a recognised marginal's mean still depends on, as `scoreGaussianMarginal`
// reads them from its `inputValues`. Empty when the means are numbers.
function inputKeysOf(g: any): string[] {
  const keys = new Set<string>();
  for (const block of g.mixture || [g]) {
    for (const row of block.meanIn || []) {
      for (const key in row) keys.add(key.slice(INPUT_PREFIX.length));
    }
  }
  return [...keys];
}

// A block's mean at the given input values: its constant part plus the affine
// part. `inputValues` is keyed by input name, as in `LgInputs.values`.
function _meanAt(block: any, inputValues?: Record<string, number>): number[] {
  if (!block.meanIn) return block.mean;
  return block.mean.map((m: number, k: number) => {
    let out = m;
    for (const key in block.meanIn[k]) {
      const v = inputValues?.[key.slice(INPUT_PREFIX.length)];
      if (typeof v !== 'number') {
        throw new Error("linear-gaussian: the marginal's mean depends on input '"
          + key.slice(INPUT_PREFIX.length) + "', which has no value at this point");
      }
      out += block.meanIn[k][key] * v;
    }
    return out;
  });
}

function _scoreBlock(mean: number[], cov: number[][], labels: ComponentLabel[] | null,
                     observed: any): number {
  const k = mean.length;
  const x = _observedVector(observed, labels, k);
  const prims = require('./density-prims.ts');
  if (k === 1) {
    return prims.builtinLogdensityof(
      'Normal', { mu: mean[0], sigma: Math.sqrt(cov[0][0]) }, x[0]);
  }
  const flat = new Float64Array(k * k);
  for (let i = 0; i < k; i++) for (let j = 0; j < k; j++) flat[i * k + j] = cov[i][j];
  return prims.builtinLogdensityof('MvNormal', {
    mu: { shape: [k], data: new Float64Array(mean) },
    cov: { shape: [k, k], data: flat },
  }, { shape: [k], data: new Float64Array(x) });
}

function observedField(observed: any, label: ComponentLabel) {
  let v = observed;
  for (const key of typeof label === 'string' ? [label] : label) {
    if (typeof key === 'number' && v?.shape && v.data) v = require('./value.ts')._logicalDense(v).data;
    v = v?.[key];
  }
  return v;
}

// The observed variate as a plain number[] in component order.
function _observedVector(observed: any, labels: ComponentLabel[] | null, k: number): number[] {
  const out = new Array(k);
  if (labels) {
    if (observed == null || typeof observed !== 'object' || Array.isArray(observed)) {
      throw new Error('density: the shared-ancestor joint law has a record variate {'
        + labels.join(', ') + '}, but the point scored is not a record');
    }
    for (let i = 0; i < k; i++) {
      const v = observedField(observed, labels[i]);
      if (typeof v !== 'number' || !Number.isFinite(v)) {
        throw new Error("density: the point scored has no finite field '" + labels[i]
          + "' for the shared-ancestor joint law's variate");
      }
      out[i] = v;
    }
    return out;
  }
  const flat = _flattenNumbers(observed);
  if (flat.length !== k) {
    throw new Error('density: the shared-ancestor joint law has ' + k
      + ' components, but the point scored has ' + flat.length + ' element(s)');
  }
  return flat;
}

function _flattenNumbers(v: any): number[] {
  if (typeof v === 'number') return [v];
  if (Array.isArray(v)) {
    const out: number[] = [];
    for (const e of v) out.push(..._flattenNumbers(e));
    return out;
  }
  if (v && v.data && typeof v.data.length === 'number') return Array.from(v.data as any);
  throw new Error('density: cannot read the point scored as a numeric variate '
    + 'for the shared-ancestor joint law');
}

module.exports = { MAX_ATOMS, normalMarginal, recogniseGaussianMarginal, scoreGaussianMarginal, scoreExponentialVariance, inputKeysOf,
  enumerateFiniteMeasure: (ir: any, ctx: any, conditional = false) => _discreteNode(ir, 'the chain latent', ctx, conditional) };
