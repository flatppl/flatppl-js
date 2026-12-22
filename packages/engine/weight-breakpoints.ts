'use strict';
// weight-breakpoints — where a normalizer's weight w(x; θ) may jump in x.
//
// A quadrature rule resolves a jump only when the integral is split at it. A
// window narrower than the node spacing is otherwise never sampled, and the
// rule's own error estimate cannot see it: `1 + 100 · [abs(x - 0.5) < 5e-5]`
// over [0, 1] scored log-density 0 against −0.00995.
//
// The weight's IR is walked once. A test whose sides are affine in x gives one
// cut, `abs(affine)` against a value gives two, and floor, ceil or round of an
// affine argument gives a step at every integer (half-integer for round) it
// crosses. The cuts are IR expressions in θ, so a caller with θ fixed
// evaluates them and a caller building a per-θ expression embeds them.
//
// Any other way x reaches a jump REFUSES: a test on a non-affine expression
// (`x*x < c`), mod, integer division, a predicate, a density, or an op this
// file does not know to be continuous. Guessing a window there would score a
// silently wrong normalizer.

const { letView } = require('./let-view.ts');

const _lit = (v: number) => ({ kind: 'lit', value: v });
const _call = (op: string, ...args: any[]) => ({ kind: 'call', op, args });

// Ops continuous in every real argument (domain edges aside: a NaN region of
// `sqrt` or `log` is one jump, which an adaptive rule detects and bisects).
// `equal` and `unequal` jump on a set of measure zero, which no integral sees.
// A standard-module function (`target` instead of `op`) is one of the
// engine's closed-form special functions, and is continuous the same way.
const CONTINUOUS_OPS = new Set([
  'add', 'sub', 'mul', 'divide', 'neg', 'pow',
  'exp', 'log', 'log2', 'log10', 'log1p', 'expm1', 'sqrt', 'abs', 'abs2',
  'sin', 'cos', 'tan', 'asin', 'acos', 'atan', 'atan2',
  'sinh', 'cosh', 'tanh', 'asinh', 'acosh', 'atanh',
  'min', 'max', 'gamma', 'loggamma', 'logit', 'invlogit', 'probit', 'invprobit',
  'polynomial', 'bernstein', 'real',
  // Reductions over an array, and selecting one element.
  'sum', 'prod', 'mean', 'l1norm', 'l2norm', 'linfnorm', 'logsumexp', 'maximum', 'minimum', 'get',
  // Constructors and complex parts.
  'vector', 'tuple', 'record', 'cat', 'rowstack', 'colstack', 'transpose', 'adjoint',
  'complex', 'imag', 'conj', 'cis',
  'ifelse', 'land', 'lor', 'lnot', 'lxor', 'equal', 'unequal',
]);
const COMPARISONS = new Set(['lt', 'le', 'gt', 'ge']);
const STEP_OPS = new Set(['floor', 'ceil', 'round']);

interface Affine { a: any; b: any }
interface Step { op: string; a: any; b: any }
interface Discontinuities {
  // Points where w may jump, as IR expressions in θ.
  cuts: any[];
  // Smooth arguments whose zero crossings need numeric bracketing.
  crossings: any[];
  // `op(a·x + b)` for op in floor/ceil/round: a jump at every integer
  // (half-integer for round) that a·x + b crosses.
  steps: Step[];
  // The first x-dependent jump that is not solved, as a message naming it.
  refuse: string | null;
}

const isLit = (n: any, v: number) => n && n.kind === 'lit' && n.value === v;

function add(p: any, q: any): any {
  if (isLit(p, 0)) return q;
  if (isLit(q, 0)) return p;
  return _call('add', p, q);
}
function sub(p: any, q: any): any {
  if (isLit(q, 0)) return p;
  return _call('sub', p, q);
}
function mul(p: any, q: any): any {
  if (isLit(p, 0) || isLit(q, 0)) return _lit(0);
  if (isLit(p, 1)) return q;
  if (isLit(q, 1)) return p;
  return _call('mul', p, q);
}

// x where a·x + b = c.
function root(f: Affine, c: any): any {
  return _call('divide', sub(c, f.b), f.a);
}

function where(n: any): string {
  const s = n && n.loc && n.loc.start;
  // loc is 0-based.
  return s ? ' at line ' + (s.line + 1) + ', column ' + (s.col + 1) : '';
}

// Is `f`, applied elementwise by `broadcast`, continuous in its arguments? A
// `functionof` (an operator `.+`, or `fn(...)`) is when its body has no jump
// in its parameters. A standard-module function is (see CONTINUOUS_OPS).
function continuousFunction(f: any): boolean {
  if (f && f.kind === 'ref') return f.ns !== 'self' && f.ns !== '%local';
  if (!f || f.kind !== 'call' || f.op !== 'functionof' || !Array.isArray(f.params)) return false;
  const params = new Set(f.params);
  const isParam = (n: any) => !!n && n.kind === 'ref' && params.has(n.name);
  const mentions = (n: any): boolean => {
    if (!n || typeof n !== 'object') return false;
    if (Array.isArray(n)) return n.some(mentions);
    if (isParam(n)) return true;
    for (const k in n) if (k !== 'loc' && k !== 'meta' && mentions(n[k])) return true;
    return false;
  };
  const d = weightDiscontinuities(f.body, () => false, mentions);
  return !d.refuse && d.cuts.length === 0 && d.steps.length === 0;
}

/** Affine in the variate, with coefficients independent of it (§06). */
function affineReader(view: any, isVariate: (n: any) => boolean, mentions: (n: any) => boolean) {
  const { isBound, bound } = view;
  // Keep the input's sharing in both coefficient expressions. Memoizing
  // just the pair would still double the evaluator's work at each x + x.
  const pairs = new Map<string, Affine | null>();
  const bind = (value: any) => {
    if (value.kind !== 'call') return value;
    const name = '%affine:' + bound.size;
    bound.set(name, { value, order: bound.size });
    return { kind: 'ref', ns: '%local', name };
  };
  const affine = (n: any): Affine | null => {
    if (isVariate(n)) return { a: _lit(1), b: _lit(0) };
    if (!mentions(n)) return { a: _lit(0), b: n };
    if (isBound(n)) {
      if (pairs.has(n.name)) return pairs.get(n.name)!;
      const f = affine(bound.get(n.name).value);
      const pair = f && { a: bind(f.a), b: bind(f.b) };
      pairs.set(n.name, pair);
      return pair;
    }
    if (n.op === 'let') return affine(n.body);
    if (n.kind !== 'call' || !Array.isArray(n.args)) return null;
    const [p, q] = n.args;
    if (n.op === 'neg' && n.args.length === 1) {
      const f = affine(p);
      return f && { a: mul(_lit(-1), f.a), b: mul(_lit(-1), f.b) };
    }
    if (n.args.length !== 2) return null;
    if (n.op === 'add' || n.op === 'sub') {
      const f = affine(p), g = affine(q);
      if (!f || !g) return null;
      return n.op === 'add' ? { a: add(f.a, g.a), b: add(f.b, g.b) } : { a: sub(f.a, g.a), b: sub(f.b, g.b) };
    }
    if (n.op === 'mul') {
      const [k, v] = mentions(p) ? [q, p] : [p, q];
      if (mentions(k)) return null;
      const f = affine(v);
      return f && { a: mul(k, f.a), b: mul(k, f.b) };
    }
    if (n.op === 'divide' && !mentions(q)) {
      const f = affine(p);
      return f && { a: _call('divide', f.a, q), b: _call('divide', f.b, q) };
    }
    return null;
  };
  return affine;
}

function fixedWeightBody(body: any, param: string, fixedValues?: any) {
  if (!fixedValues) return body;
  return require('./ir-walk.ts').mapIR(body, (n: any) => {
    if (n?.kind !== 'ref' || n.ns !== 'self' || n.name === param || !fixedValues.has(n.name)) return n;
    const value = fixedValues.get(n.name);
    return Number.isFinite(value) ? _lit(value) : n;
  });
}

// A fixed map of a count law still sums over the original integers. Compose
// before evaluating so e.g. 0.1·3 is never rounded on its way to the weight.
function countWeight(base: any, body: any, param: string, fixedValues?: any) {
  let leaf = base;
  while (leaf?.op === 'pushfwd') leaf = leaf.args[1];
  const atoms = require('./discrete-product.ts').discreteInterval(leaf, fixedValues);
  if (!atoms) return null;
  body = fixedWeightBody(body, param, fixedValues);
  const maps: { forward: any; inverse: any; x: string; y: string }[] = [];
  while (base !== leaf) {
    const { fForward, fInv } = base.bijection ?? {};
    if (!fForward?.body || !fInv?.body) return null;
    const forward = fixedWeightBody(fForward.body, fForward.paramName, fixedValues);
    const inverse = fixedWeightBody(fInv.body, fInv.paramName, fixedValues);
    const { collectSelfRefs } = require('./ir-shared.ts');
    if (collectSelfRefs(forward).size || collectSelfRefs(inverse).size) return null;
    maps.push({ forward, inverse, x: fForward.paramName, y: fInv.paramName });
    const { mapIR } = require('./ir-walk.ts');
    const expression = mapIR(forward, (n: any) => n?.kind === 'ref' && n.name === fForward.paramName
      ? { kind: 'ref', ns: '%local', name: param } : n);
    body = mapIR(body, (n: any) => n?.kind === 'ref' && n.name === param ? expression : n);
    base = base.args[1];
  }
  // A draw is already mapped. Accept an integer preimage only if playing
  // the original floating-point map forward reproduces the draw exactly.
  const countAt = (value: number) => {
    if (!maps.length) return value;
    const { evaluateExpr } = require('./sampler.ts');
    let k = value;
    for (const m of maps) k = evaluateExpr(m.inverse, { [m.y]: k });
    k = Math.round(k);
    let point = k;
    for (let i = maps.length - 1; i >= 0; i--) {
      const m = maps[i];
      point = evaluateExpr(m.forward, { [m.x]: point });
    }
    return point === value ? k : NaN;
  };
  return { atoms, body, countAt };
}

/** §06. Keep decimal arithmetic rational through cancellation and division.
 * Round at the input to a nonlinear operation, so log and sqrt see an
 * exact zero. Leave live parameters and non-scalar operations to the caller. */
function decimalAtomWeight(body: any, param: string, k: number): number | null {
  return Number.isSafeInteger(k) ? decimalWeight(body, param, k) : null;
}

function decimalWeight(body: any, param: string, k: number): number | null {
  if (!Number.isFinite(k)) return null;
  type Fraction = [bigint, bigint];
  const decimal = (value: number): Fraction => {
    const [digits, exponent] = String(value).split('e');
    const scale = (digits.split('.')[1]?.length ?? 0) - Number(exponent ?? 0);
    const m = BigInt(digits.replace('.', ''));
    return scale >= 0 ? [m, 10n ** BigInt(scale)] : [m * 10n ** BigInt(-scale), 1n];
  };
  const rounded = (f: Fraction | number) => {
    if (typeof f === 'number') return f;
    const value = Number(f[0]) / Number(f[1]);
    return !Number.isFinite(value) || (value === 0 && f[0] !== 0n) ? null : value;
  };
  type Scalar = Fraction | number | null;
  const memo = new Map<any, Scalar>();
  const read = (n: any): Scalar => {
    if (n?.kind === 'ref' && n.name === param) return decimal(k);
    if (n?.kind === 'lit' && Number.isFinite(n.value)) return decimal(n.value);
    if (!n?.args?.length || !CONTINUOUS_OPS.has(n.op) || n.kwargs) return null;
    if (memo.has(n)) return memo.get(n)!;
    let value = apply(n, n.args.map(read));
    // Bound repeated products on shared expressions to the range the
    // final division can convert to numbers.
    if (Array.isArray(value) && !value.every(t => Number.isFinite(Number(t)))) value = null;
    memo.set(n, value);
    return value;
  };
  const apply = (n: any, args: Scalar[]): Scalar => {
    const [a, b] = args;
    if (Array.isArray(a)) {
      if (n.op === 'neg') return [-a[0], a[1]];
      if (Array.isArray(b) && args.length === 2) {
        switch (n.op) {
          case 'add':
          case 'sub': {
            const c = n.op === 'add' ? b[0] : -b[0];
            return a[1] === b[1] ? [a[0] + c, a[1]] : [a[0]*b[1] + c*a[1], a[1]*b[1]];
          }
          case 'mul': return [a[0]*b[0], a[1]*b[1]];
          case 'divide': return b[0] === 0n ? null : [a[0]*b[1], a[1]*b[0]];
        }
      }
    }
    const values = args.map(v => v == null ? null : rounded(v));
    if (values.includes(null)) return null;
    const result = require('./sampler.ts').evaluateExpr(_call(n.op, ...values.map(v => _lit(v!))), {});
    if (typeof result !== 'number') return null;
    // The rounded result can be a coefficient of further arithmetic.
    return Number.isFinite(result) ? decimal(result) : result;
  };
  const f = read(letView(body).expand());
  return f == null ? null : rounded(f);
}

/** Fixed scalar map or weight, sharing the breakpoint solver's affine rules. */
function fixedAffine(body: any, param: string): { scale: number; shift: number } | null {
  const view = letView(body);
  const isX = (n: any) => n?.kind === 'ref' && n.name === param;
  const mentions = view.mentions((n: any) => {
    let found = false;
    require('./ir-walk.ts').walkIR(n, (m: any) => { if (isX(m)) found = true; });
    return found;
  });
  const f = affineReader(view, isX, mentions)(view.ir);
  if (!f) return null;
  // Evaluate the closed let directly. Expanding it for constant folding
  // would visit the same shared subexpression once per incoming path.
  const num = (x: any) => {
    try { return require('./sampler.ts').evaluateExpr(view.close(x), {}); }
    catch { return null; } // a coefficient depends on an external parameter
  };
  const scale = num(f.a), shift = num(f.b);
  return Number.isFinite(scale) && Number.isFinite(shift) ? { scale, shift } : null;
}

function weightDiscontinuities(body: any, isVariate: (n: any) => boolean,
  baseMentions: (n: any) => boolean, smoothCuts = false): Discontinuities {
  const cuts: any[] = [];
  const steps: Step[] = [];
  const crossings: any[] = [];
  let refuse: string | null = null;

  // A `let` name reads its value. After renaming, no name shadows another or
  // the variate, so a name mentions the variate exactly when its value does.
  const view = letView(body);
  body = view.ir;
  const { close } = view;
  const deref = view.resolve;
  const bound = view.bound;
  const mentions = view.mentions(baseMentions);

  const affine = affineReader(view, isVariate, mentions);

  // `l <op> r` jumps where l = r. `abs(f) <op> c` jumps where f = ±c.
  const test = (l: any, r: any): boolean => {
    const f = affine(l), g = affine(r);
    if (f && g) { cuts.push(root({ a: sub(f.a, g.a), b: sub(f.b, g.b) }, _lit(0))); return true; }
    for (const [bside, other] of [[l, r], [r, l]]) {
      const side = deref(bside);
      if (side && side.kind === 'call' && side.op === 'abs' && side.args?.length === 1 && !mentions(other)) {
        const h = affine(side.args[0]);
        if (h) { cuts.push(root(h, other), root(h, _call('neg', other))); return true; }
      }
    }
    return false;
  };

  const visit = (n: any) => {
    if (refuse || !n || typeof n !== 'object') return;
    if (Array.isArray(n)) { n.forEach(visit); return; }
    if (n.kind !== 'call' || isVariate(n) || !mentions(n)) return;
    if (COMPARISONS.has(n.op) && n.args?.length === 2) {
      if (!test(n.args[0], n.args[1])) refuse = 'a `' + n.op + '` test on an expression that is not affine in the variate' + where(n);
      return;
    }
    if (n.op === 'in' && n.args?.length === 2) {
      const v = n.args[0], set = deref(n.args[1]);
      // §03's named real intervals have the same finite cuts. Open/closed
      // endpoints remain owned by `in`; isolated points have zero Lebesgue mass.
      const bounds = set?.kind === 'const'
        ? set.name === 'posreals' || set.name === 'nonnegreals' ? [_lit(0)]
          : set.name === 'unitinterval' ? [_lit(0), _lit(1)] : null
        : set?.kind === 'call' && set.op === 'interval' && set.args?.length === 2 ? set.args : null;
      const ok = bounds && bounds.every((bound: any) => test(v, bound));
      if (!ok) refuse = 'an `in` test on an expression that is not affine in the variate, or on a set that is not an interval' + where(n);
      return;
    }
    if (n.op === 'let') {
      for (const a of n.assigns) if (mentions(a.value)) visit(a.value);
      visit(n.body);
      return;
    }
    if (STEP_OPS.has(n.op)) {
      const f = n.args?.length === 1 ? affine(n.args[0]) : null;
      if (!f) { refuse = '`' + n.op + '` of an expression that is not affine in the variate' + where(n); return; }
      steps.push({ op: n.op, a: f.a, b: f.b });
      return;
    }
    if (n.op === 'broadcast' && n.args?.length >= 2) {
      if (!continuousFunction(deref(n.args[0]))) {
        refuse = 'a `broadcast` of the variate through a function that may jump' + where(n);
        return;
      }
      n.args.slice(1).forEach(visit);
      return;
    }
    if (n.op !== undefined && !CONTINUOUS_OPS.has(n.op)) {
      refuse = '`' + n.op + '` of the variate, which may jump' + where(n);
      return;
    }
    for (const k in n) if (k !== 'loc' && k !== 'meta') visit(n[k]);
    // §06. A narrow feature can occur where an argument changes sign,
    // even if the weight itself is flat and positive at every seed node.
    // Preserve the argument before a nonlinear operation hides that change.
    if (smoothCuts && (n.args?.length === 1 || n.op === 'pow' || n.op === 'divide'
        || n.op === 'mul' && n.args.every(mentions))) {
      for (const arg of n.op === 'divide' ? n.args.slice(1) : n.args) {
        if (!mentions(arg)) continue;
        const f = affine(arg);
        if (f) cuts.push(root(f, _lit(0)));
        else crossings.push(close(arg));
      }
    }
  };
  visit(body);
  if (bound.size === 0) return { cuts, steps, crossings, refuse };
  // A cut may read let names. Close it over the assigns it reads, so a caller
  // evaluates it in θ alone.
  return {
    cuts: cuts.map(close), crossings,
    steps: steps.map((st) => ({ op: st.op, a: close(st.a), b: close(st.b) })),
    refuse,
  };
}

module.exports = { fixedWeightBody, countWeight, decimalWeight, decimalAtomWeight, fixedAffine, weightDiscontinuities, CONTINUOUS_OPS };
