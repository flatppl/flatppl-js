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

// Keep low-degree polynomials in ascending powers with expression
// coefficients, so decimal cancellation can happen before rounding.
function polynomialReader(param: string, maxDegree = 8) {
  // Bound coefficient expansion. Higher powers still use numeric
  // bracketing and can expose affine arguments directly.
  const zero = _lit(0);
  const coefficients = new Map<any, any[]>();
  const polynomial = (n: any): any[] | undefined => {
    if (n?.kind === 'lit' && Number.isFinite(n.value)) return [n];
    if (n?.kind === 'ref' && n.name === param) return [zero, _lit(1)];
    return coefficients.get(n);
  };
  const combine = (n: any) => {
    const p = polynomial(n.args[0]);
    if (!p) return;
    if (n.op === 'neg') return p.map(t => sub(zero, t));
    const q = polynomial(n.args[1]);
    if (!q) return;
    if (n.op === 'add' || n.op === 'sub') {
      const op = n.op === 'add' ? add : sub;
      return Array.from({ length: Math.max(p.length, q.length) }, (_, i) => op(p[i] ?? zero, q[i] ?? zero));
    }
    if (n.op === 'divide' && q.length === 1) return p.map(t => _call('divide', t, q[0]));
    const product = (u: any[], v: any[]) => {
      const out = Array(u.length + v.length - 1).fill(zero);
      u.forEach((a, i) => v.forEach((b, j) => { out[i+j] = add(out[i+j], mul(a,b)); }));
      return out;
    };
    if (n.op === 'mul' && p.length + q.length - 2 <= maxDegree) return product(p, q);
    const k = n.args[1]?.value;
    if (n.op === 'pow' && Number.isInteger(k) && k >= 1 && k <= maxDegree && (p.length-1)*k <= maxDegree) {
      let out = p;
      for (let i = 1; i < k; i++) out = product(out, p);
      return out;
    }
  };
  return { polynomial, combine, coefficients };
}

function polynomialCoefficients(body: any, param: string, maxDegree?: number): any[] | null {
  const { polynomial, combine, coefficients } = polynomialReader(param, maxDegree);
  const ir = letView(body).expand();
  require('./ir-walk.ts').mapIR(ir, (n: any) => {
    const p = n?.args?.length && n.args.length <= 2 && combine(n);
    if (p) coefficients.set(n, p);
    return n;
  });
  return polynomial(ir) ?? null;
}

// The derivative roots partition a polynomial into monotone pieces.
// Keep the lower derivatives' turns too, so a multiple root cannot be
// lost for lack of a sign change. Only odd crossings need bisection.
function polynomialTurns(body: any, param: string, p = polynomialCoefficients(body, param), extrema?: 'maxima' | 'all'): number[] | null {
  if (!p || p.length < 3) return null;
  const roots = (c: number[], peaks = false): number[] => {
    while (c.length && c[c.length-1] === 0) c.pop();
    const degree = c.length-1;
    if (degree < 1 || !c.every(Number.isFinite)) return [];
    if (degree === 1) return peaks && c[1] > 0 ? [] : [-c[0]/c[1]];
    const turns = roots(c.slice(1).map((v, i) => (i+1)*v));
    const radius = 1 + Math.max(...c.slice(0,-1).map(v => Math.abs(v/c[degree])));
    const xs = [-radius, ...turns.filter(x => Math.abs(x) < radius), radius];
    const value = (x: number) => c.reduceRight((s, v) => s*x + v, 0);
    const out = peaks ? turns.filter(x => value(x) === 0) : turns.slice();
    for (let i = 1; i < xs.length; i++) {
      let l = xs[i-1], h = xs[i];
      const sign = Math.sign(value(l));
      if (!(sign*value(h) < 0) || peaks && sign < 0) continue;
      while (true) {
        const m = l/2 + h/2;
        if (!(l < m && m < h)) break;
        const v = value(m);
        if (!v) { l = m; break; }
        if (sign*v > 0) l = m;
        else h = m;
      }
      out.push(l);
    }
    return out.sort((a,b) => a-b);
  };
  const derivative = p.slice(1).map((v,i) => mul(_lit(i+1), v));
  const values = derivative.map(t => decimalWeight(t, param, 0));
  if (values.includes(null)) return null;
  const maxima = extrema === 'maxima';
  const turns = roots(values as number[], maxima);
  if (!extrema) return turns;
  // Horner evaluation in floating point can lose the last digits when
  // a polynomial has large, nearly cancelling terms. Refine the isolated
  // roots against the original decimal coefficients.
  const second = derivative.slice(1).map((v,i) => mul(_lit(i+1), v));
  const at = (terms: any[], x: number) => decimalWeight(terms.reduceRight((s,v) => add(v, mul(_lit(x), s))), param, 0);
  return turns.map(x => {
    const d = at(derivative, x), dd = at(second, x);
    if (!d || !dd || maxima && dd > 0) return x;
    const y = x - d/dd;
    return Number.isFinite(y) && Math.abs(at(derivative, y) ?? Infinity) < Math.abs(d) ? y : x;
  });
}

// Exact decimal Taylor coefficients by repeated synthetic division.
function shiftPolynomial(p: any[], param: string, h: number, x: any) {
  const q = p.slice();
  for (let j = 0; j < q.length-1; j++) {
    for (let i = q.length-2; i >= j; i--) q[i] = add(q[i], mul(_lit(h), q[i+1]));
  }
  const values = q.map(v => decimalWeight(v, param, 0));
  if (values.some(v => v == null)) return null;
  return values.slice(1).reduce((sum: any, v, i) =>
    add(sum, mul(_lit(v!), i ? _call('pow', x, _lit(i+1)) : x)), _lit(values[0]!));
}

// Center an expanded polynomial at a stationary point near zero. The
// shift that removes the next-to-leading term can be far from a peak,
// so it can introduce cancellation even for an already factored input.
function centerWeight(body: any, param: string, env: Record<string, any>) {
  const { mapIR } = require('./ir-walk.ts');
  const view = letView(body);
  const x = { kind: 'ref', ns: '%local', name: param };
  const { polynomial, combine, coefficients } = polynomialReader(param);
  const rewrite = (n: any) => {
    if (view.isBound(n)) {
      const value = view.bound.get(n.name)!.value;
      if (value.kind === 'lit') return value;
      const p = polynomial(value);
      if (p) coefficients.set(n, p);
      return n;
    }
    if (n?.kind === 'ref' && n.name !== param && n.ns === 'self' && Number.isFinite(env[n.name])) {
      return _lit(env[n.name]);
    }
    if (n?.op === 'let') return n.body;
    if (!n?.args?.length || n.args.length > 2) return n;
    // Subtract the tangent before rounding the exponential to a
    // value near one. Convexity ensures expm1(t) - t is nonnegative.
    if (n.op === 'sub' && n.args[0]?.op === 'exp') {
      const t = n.args[0].args[0];
      const remainder = sub(add(_lit(1), t), n.args[1]);
      const p = polynomialCoefficients(remainder, param);
      if (p && p.slice(1).every(v => decimalWeight(v, param, 0) === 0)) {
        const c = decimalWeight(p[0], param, 0);
        if (c != null) return add(sub(_call('expm1', t), t), _lit(c));
      }
    }
    // Avoid subtracting two rounded ones on the decaying side of a peak.
    if (n.op === 'sub' && isLit(n.args[0], 1)) {
      const t = view.resolve(n.args[1]);
      if (t?.op === 'invlogit') return _call('invlogit', _call('neg', t.args[0]));
      if (t?.op === 'tanh') return mul(_lit(2), _call('invlogit', mul(_lit(-2), t.args[0])));
      if (t?.op === 'pow' && isLit(t.args[1], 2) && t.args[0]?.op === 'tanh') {
        return _call('divide', _lit(1), _call('pow', _call('cosh', t.args[0].args[0]), _lit(2)));
      }
    }
    const p = combine(n);
    if (!p) return n;
    if (p.length === 1) {
      // Fold shared fixed coefficients once, before the quadrature loop.
      const value = require('./sampler.ts').evaluateExpr(n, env);
      return Number.isFinite(value) ? _lit(value) : n;
    }
    if (p.length >= 3 && (n.op === 'add' || n.op === 'sub') && !isLit(n.args[0], 0)) {
      const num = (v: any) => decimalWeight(v, param, 0);
      let h = 0, best = Math.abs(num(p[0]) ?? 0);
      const turns = polynomialTurns(n, param, p, 'all') ?? [];
      // For a repeated power the highest linear derivative gives its
      // center without subtracting nearly equal floating point values.
      const degree = p.length-1;
      const center = num(_call('divide', _call('neg', p[degree-1]), mul(_lit(degree), p[degree])));
      if (center !== null) turns.push(center);
      for (const turn of turns) {
        const value = num(p.reduceRight((s,v) => add(v, mul(_lit(turn), s))));
        if (value !== null && Math.abs(value) < best) { best = Math.abs(value); h = turn; }
      }
      if (h) n = shiftPolynomial(p, param, h, sub(x, _lit(h))) ?? n;
    }
    coefficients.set(n, p);
    return n;
  };
  for (const binding of view.bound.values()) binding.value = mapIR(binding.value, rewrite);
  return view.close(mapIR(view.ir, rewrite));
}

// At a tangency the residual may be much smaller than the roundoff of
// either operand. Keep integer powers in the rational part of the sum.
function integerPowers(n: any) {
  if (n?.op !== 'pow') return n;
  const k = n.args[1]?.value;
  if (!Number.isSafeInteger(k) || k < 1) return n;
  const power = (m: number): any => {
    if (m === 1) return n.args[0];
    if (m % 2) return mul(power(m-1), n.args[0]);
    const half = power(m/2);
    return mul(half, half);
  };
  return power(k);
}

// A single affine phase and its outer affine scale and offset.
function affineWave(arg: any, param: string) {
  let wave: any;
  const name = '%wave';
  const outer = require('./ir-walk.ts').mapIR(arg, (n: any) => {
    if (wave || (n?.op !== 'sin' && n?.op !== 'cos')) return n;
    wave = n;
    return { kind: 'ref', ns: '%local', name };
  });
  if (!wave) return null;
  const factor = fixedAffine(outer, name), phase = fixedAffine(wave.args[0], param);
  if (!factor?.scale || !phase?.scale) return null;
  const minimum = decimalWeight(outer, name, -Math.sign(factor.scale)) ?? factor.shift - Math.abs(factor.scale);
  return { factor, phase, wave, minimum };
}

// A sum or product need not turn at the extrema of its components.
// Bracket local minima on the phase scale, including either side of
// the origin for infinite supports. Only a negative value on an open
// interval is evidence against the law. This search cannot certify
// positivity of an arbitrary callback.
function negativeWave(arg: any, param: string, lo: number, hi: number) {
  if (arg.op === 'abs' || arg.op === 'exp' ||
      (arg.op === 'pow' && arg.args[1]?.value % 2 === 0)) return false;
  let frequency = 0, nonlinear = false, open = false;
  require('./ir-walk.ts').walkIR(arg, (n: any) => {
    if (n?.kind === 'ref' && n.name !== param) open = true;
    if (n?.op !== 'sin' && n?.op !== 'cos') return;
    const phase = fixedAffine(n.args[0], param);
    if (!phase) nonlinear = true;
    else frequency = Math.max(frequency, Math.abs(phase.scale));
  });
  if (open || !(frequency || nonlinear)) return false;
  const { evaluateExpr } = require('./sampler.ts');
  const env = { [param]: 0 };
  const at = (x: number) => {
    env[param] = x;
    return +evaluateExpr(arg, env);
  };
  const witness = (x: number, v: number) => {
    if (!(v < 0 && lo < x && x < hi)) return false;
    // Confirm the sign against rounding of the terms that cancel.
    const delta = Math.sqrt(Number.EPSILON) * Math.max(Math.abs(x), step);
    const a = Math.max(lo/2 + x/2, x-delta), b = Math.min(hi/2 + x/2, x+delta);
    if (!(a < x && x < b && at(a) < 0 && at(b) < 0)) return false;
    env[param] = x;
    const size = (n: any): number => n.op === 'add' || n.op === 'sub'
      ? size(n.args[0]) + size(n.args[1]) : Math.abs(+evaluateExpr(n, env));
    return -v > Number.EPSILON * size(arg);
  };
  // Start at the projection of zero. Sample affine waves at least
  // eight times per period, with extra resolution on short intervals.
  const step = Math.min((hi-lo)/16, Math.PI / (4 * (frequency || 1)));
  const start = Math.min(hi, Math.max(lo, 0));
  for (const dir of [-1, 1]) {
    const end = dir < 0 ? lo : hi;
    let a = start, fa = at(start);
    if (witness(start, fa)) return true;
    let x = start, fx = fa;
    for (let i = 1; i <= 256 && x !== end; i++) {
      const b = dir < 0 ? Math.max(end, start-i*step) : Math.min(end, start+i*step);
      const fb = at(b);
      if (witness(b, fb)) return true;
      if (fx < fa && fx < fb) {
        let l = a, r = b, m = x, fm = fx;
        while (true) {
          const u = l/2+m/2, v = r/2+m/2;
          if (u === l || u === m || v === m || v === r) break;
          const fu = at(u), fv = at(v);
          if (witness(u, fu) || witness(v, fv)) return true;
          if (fu < fm) { r = m; m = u; fm = fu; }
          else if (fv < fm) { l = m; m = v; fm = fv; }
          else { l = u; r = v; }
        }
      }
      a = x; fa = fx; x = b; fx = fb;
    }
  }
  return false;
}

// A negative minimum of a continuous weight invalidates an interval of
// positive mass, however small. Check polynomial extrema and affine
// functions of a single sine or cosine, independently of quadrature nodes.
function negativeMinimum(arg: any, param: string, lo: number, hi: number) {
  const { mapIR } = require('./ir-walk.ts');
  const p = polynomialCoefficients(arg, param, 16);
  const turns = p && polynomialTurns(arg, param, p);
  if (turns && p) {
    const exact = mapIR(arg, integerPowers);
    while (p.length > 1 && decimalWeight(p[p.length-1], param, 0) === 0) p.pop();
    const leading = decimalWeight(p[p.length-1], param, 0);
    if (leading != null && (hi === Infinity && leading < 0
        || lo === -Infinity && (p.length % 2 ? leading : -leading) < 0)) return true;
    return [lo, ...turns, hi].some(x => lo <= x && x <= hi && Number.isFinite(x)
      && (decimalWeight(exact, param, x) ?? 0) < 0);
  }
  const trig = affineWave(arg, param);
  if (!trig) return negativeWave(arg, param, lo, hi);
  const { factor, phase, wave } = trig;
  if (trig.minimum >= 0) return false;
  const a = phase.scale * (phase.scale > 0 ? lo : hi) + phase.shift;
  const b = phase.scale * (phase.scale > 0 ? hi : lo) + phase.shift;
  const period = 2*Math.PI;
  const min = (factor.scale > 0 ? Math.PI : 0) + (wave.op === 'sin' ? Math.PI/2 : 0);
  const f = wave.op === 'sin' ? Math.sin : Math.cos;
  return b-a >= period || min + period*Math.ceil((a-min)/period) <= b
    || factor.shift + factor.scale*f(a) < 0 || factor.shift + factor.scale*f(b) < 0;
}

// On a panel starting at r, keep the displacement u separate. Forming
// x = r + u before evaluating x - r loses the small displacement; the
// same cancellation occurs in e.g. exp(x) - exp(r) near a nonlinear cut.
function translatedWeight(body: any, param: string, r: number) {
  if (!r || !Number.isFinite(r)) return null;
  const { mapIR } = require('./ir-walk.ts');
  const changes = new Map<any, { at: number; delta: any }>();
  let changed = false;
  const shifted = mapIR(body, (n: any) => {
    if (n?.kind === 'ref' && n.name === param) {
      const arg = add(_lit(r), n);
      changes.set(arg, { at: r, delta: n });
      return arg;
    }
    if (n?.kind === 'lit' && Number.isFinite(n.value)) changes.set(n, { at: n.value, delta: _lit(0) });
    if (!n?.args?.length) return n;
    const a = changes.get(n.args[0]), b = changes.get(n.args[1]);
    if (n.op === 'logdensityof' && b && ['Normal', 'Logistic', 'Laplace', 'Cauchy'].includes(n.args[0].op)) {
      // Subtract the location before adding the displacement. Rounding
      // the point first can lose most of a narrow likelihood's width.
      const m = n.args[0];
      const params = require('./leaf-params.ts').leafParamIRs(m)?.paramIRs;
      const location = params && changes.get(params[0]);
      if (location && params[1]) {
        changed = true;
        const residual = add(_lit(b.at - location.at), sub(b.delta, location.delta));
        return _call('logdensityof', _call(m.op, _lit(0), params[1]), residual);
      }
    }
    if (!a) return n;
    const save = (at: number, delta: any) => {
      if (!Number.isFinite(at)) return;
      if (n.op === 'add' || n.op === 'sub') {
        if (b && 2*Math.abs(at) < Math.min(Math.abs(a.at), Math.abs(b.at))) {
          at = decimalWeight(mapIR(n, integerPowers), param, 0) ?? at;
          // At a second peak the displacement terms can cancel as
          // well. Collect powers of the local coordinate before rounding.
          const p = polynomialCoefficients(n, param);
          if (p && p.length >= 3) {
            p[0] = _lit(0);
            delta = shiftPolynomial(p, param, 0, { kind: 'ref', ns: '%local', name: param }) ?? delta;
          }
          n = add(_lit(at), delta);
          changed = true;
        }
      }
      changes.set(n, { at, delta });
    };
    const t = a.delta, x = a.at;
    if (n.op === 'neg') save(-x, _call('neg', t));
    if (n.op === 'exp') save(Math.exp(x), mul(_lit(Math.exp(x)), _call('expm1', t)));
    if (n.op === 'sin' || n.op === 'cos') {
      // Reduce the phase once. Adding a small displacement to a large
      // multiple of π before reduction loses digits near an extremum.
      const ds = _call('sin', t);
      const dc = mul(_lit(-2), _call('pow', _call('sin', mul(_lit(0.5), t)), _lit(2)));
      const s = _lit(Math.sin(x)), c = _lit(Math.cos(x));
      if (n.op === 'sin') save(s.value, add(mul(s, dc), mul(c, ds)));
      else save(c.value, sub(mul(c, dc), mul(s, ds)));
    }
    if (n.op === 'sinh') {
      const half = mul(_lit(0.5), t);
      save(Math.sinh(x), mul(_call('cosh', add(_lit(x), half)), mul(_lit(2), _call('sinh', half))));
    }
    if (b) {
      if (n.op === 'add') save(x + b.at, add(t, b.delta));
      if (n.op === 'sub') save(x - b.at, sub(t, b.delta));
      if (n.op === 'mul') save(x * b.at, add(mul(t, n.args[1]), mul(_lit(x), b.delta)));
      if (n.op === 'divide' && isLit(b.delta, 0)) save(x / b.at, _call('divide', t, _lit(b.at)));
      if (n.op === 'pow' && Number.isSafeInteger(b.at) && b.at > 0 && isLit(b.delta, 0)) {
        // Factor z^k - x^k recursively, with z = x + t.
        const z = n.args[0];
        const diff = (k: number): any => {
          if (k === 1) return t;
          if (k % 2) return add(mul(z, diff(k-1)), mul(_lit(x**(k-1)), t));
          const half = k === 2 ? z : _call('pow', z, _lit(k/2));
          return mul(diff(k/2), add(half, _lit(x**(k/2))));
        };
        save(x**b.at, diff(b.at));
      }
    }
    return n;
  });
  return changed ? shifted : null;
}

function weightDiscontinuities(body: any, isVariate: (n: any) => boolean,
  baseMentions: (n: any) => boolean, smoothCuts = false, env?: Record<string, any>): Discontinuities {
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
    // §06 density weights can jump at support edges or concentrate
    // around a narrow mode. Split in the coordinates of the scored point.
    if (env && n.op === 'logdensityof' && n.args?.length === 2) {
      const [law, point] = n.args;
      const { scalarInterval } = require('./normalize-mass.ts');
      const fixed = new Map(Object.entries(env));
      const split = (m: any): boolean => {
        if (m.op === 'select' && !m.selectorName && !mentions(m.logweights)) return m.branches.every(split);
        if (m.op === 'superpose') return m.args.every(split);
        if (m.op === 'normalize') return split(m.args[0]);
        if (['weighted', 'logweighted'].includes(m.op) && !mentions(m.args[0])
            && m.args[0]?.op !== 'functionof') return split(m.args[1]);
        // In a location family the likelihood can move with the
        // variate. Its mode occurs where the point meets the location.
        if (mentions(m) && ['Normal', 'Logistic', 'Laplace', 'Cauchy'].includes(m.op)) {
          const params = require('./leaf-params.ts').leafParamIRs(m)?.paramIRs;
          if (!params) return false;
          if (mentions(params[1])) {
            // At a fixed observation the Normal scale likelihood has
            // its mode at |y - mu| and its support starts at zero.
            return m.op === 'Normal' && !mentions(point) && !mentions(params[0])
              && test(params[1], _lit(0)) && test(params[1], _call('abs', sub(point, params[0])));
          }
          if (test(point, params[0])) return true;
          if (!smoothCuts) return false;
          visit(point);
          visit(params[0]);
          crossings.push(close(sub(point, params[0])));
          return true;
        }
        // Locate likelihood maxima as functions of their parameters.
        if (!mentions(point) && ['Poisson', 'Exponential', 'Binomial'].includes(m.op)) {
          const args = require('./leaf-params.ts').leafParamIRs(m)?.paramIRs;
          if (!args) return false;
          const [a, b] = args;
          if (m.op === 'Binomial') return !mentions(a) && test(b, _lit(0)) && test(b, _lit(1))
            && test(b, _call('divide', point, a));
          const mode = m.op === 'Poisson' ? point : _call('divide', _lit(1), point);
          if (a.op === 'exp') return test(a.args[0], _call('log', mode));
          return test(a, _lit(0)) && test(a, mode);
        }
        const interval = !mentions(m) && scalarInterval(m, fixed);
        if (!interval || !require('./inverse-cdf.ts').hasQuantile(interval.leaf.op)) return false;
        const dist = require('./sampler.ts').makeAnalytical(interval.leaf, env);
        const center = Number.isFinite(dist.mode) ? dist.mode : dist.quantile(0.5);
        const levels = [interval.lo, interval.hi, interval.forward(center)].filter(Number.isFinite);
        return levels.every(x => test(point, _lit(x)));
      };
      if (split(law)) return;
      refuse = 'a density whose support or mode cannot be located' + where(n);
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
    if (smoothCuts && (n.op === 'max' || n.op === 'min') && n.args?.length === 2) {
      const [l, r] = n.args;
      if (!test(l, r)) crossings.push(close(sub(l, r)));
    }
    if (smoothCuts && (n.args?.length === 1 && n.op !== 'sin' && n.op !== 'cos' || n.op === 'pow' || n.op === 'divide'
        || n.op === 'mul' && n.args.every(mentions))) {
      for (const arg of n.op === 'divide' ? n.args.slice(1) : n.args) {
        if (!mentions(arg)) continue;
        // These functions never cross zero. Underflow is not a cut.
        if (['exp', 'cosh', 'invlogit'].includes(deref(arg)?.op)) continue;
        // Strip finite nonzero factors before solving for zero. Otherwise the
        // coefficients of (x-c)/s can round its cut to the neighbour of c
        // and leave a panel without any representable interior point.
        let term = arg;
        while (term.op === 'mul' || term.op === 'divide') {
          const [l, r] = term.args;
          const factor = !mentions(r) ? r : term.op === 'mul' && !mentions(l) ? l : null;
          if (!factor) break;
          const scale = factor.kind === 'lit' ? factor.value
            : env && require('./sampler.ts').evaluateExpr(close(factor), env);
          if (!Number.isFinite(scale) || scale === 0) break;
          term = factor === r ? l : r;
        }
        const f = affine(term);
        if (f) cuts.push(root(f, _lit(0)));
        else crossings.push(close(term));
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

module.exports = { affineWave, negativeMinimum, polynomialCoefficients, polynomialTurns, translatedWeight, centerWeight, fixedWeightBody, countWeight, decimalWeight, decimalAtomWeight, fixedAffine, weightDiscontinuities, CONTINUOUS_OPS };
