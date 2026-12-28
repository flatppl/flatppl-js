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
  'min', 'max', 'gamma', 'loggamma', 'logit', 'invlogit', 'softplus', 'probit', 'invprobit',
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

// A positive scalar does not affect a weight's sign or the order of
// two transitions. Keep the original arithmetic for all other uses.
function weightScale(t: any): [number,any] {
  let a = 1;
  while (t.op === 'mul' || t.op === 'divide') {
    const [u,c] = t.op === 'mul' && t.args[0].kind === 'lit' ? [t.args[1],t.args[0]] : t.args;
    if (c.kind !== 'lit' || !(c.value > 0) || !Number.isFinite(c.value)) break;
    const b = t.op === 'mul' ? a*c.value : a/c.value;
    if (!(b > 0 && Number.isFinite(b))) break;
    a = b;
    t = u;
  }
  return [a,t];
}

// Reduce equivalent positive weights once, before the support test, the
// point score and the integral diverge into different numerical methods.
const reducedWeights = new WeakMap<object, any>();
function reduceWeight(body: any, param=''): any {
  if (!body?.args && body?.op !== 'let' || body?.weightGuard) return body;
  const cached = reducedWeights.get(body);
  if (cached?.param === param) return cached.result;
  const view = letView(body);
  const tree = view.expand();
  const reduced = require('./weight-algebra.ts').canonicalWeight(tree,param,sameTerm);
  const result = reduced === tree ? body : view.reclose(reduced);
  reducedWeights.set(body,{param,result});
  return result;
}

function logisticArgument(n: any): any {
  return n?.op === 'invlogit' ? n.args[0] : null;
}

// Subtract common translations before evaluating them. A window of
// width h in x-p and x-p-h still has width h when p+h rounds to p.
function edgeDifference(v:any, u:any): any {
  if (sameTerm(v,u)) return _lit(0);
  if (v.op === 'sub' && sameTerm(v.args[0],u)) return _call('neg',v.args[1]);
  if (u.op === 'sub' && sameTerm(u.args[0],v)) return u.args[1];
  if (v.op === 'add' && sameTerm(v.args[0],u)) return v.args[1];
  if (u.op === 'add' && sameTerm(u.args[0],v)) return _call('neg',u.args[1]);
  if (v.op === u.op && (u.op === 'add' || u.op === 'sub') && sameTerm(v.args[0],u.args[0]))
    return u.op === 'add' ? sub(v.args[1],u.args[1]) : sub(u.args[1],v.args[1]);
  if (v.op === u.op && (u.op === 'add' || u.op === 'sub') && sameTerm(v.args[1],u.args[1]))
    return edgeDifference(v.args[0],u.args[0]);
  if (v.op === 'add' && sameTerm(v.args[1],u)) return v.args[0];
  if (u.op === 'add' && sameTerm(u.args[1],v)) return _call('neg',u.args[0]);
  if (v.op === 'mul' && u.op === 'mul') {
    for (const i of [0,1]) {
      if (sameTerm(v.args[i],u.args[i])) return mul(v.args[i],edgeDifference(v.args[1-i],u.args[1-i]));
    }
  }
  if (v.op === 'divide' && u.op === 'divide' && sameTerm(v.args[1],u.args[1]))
    return _call('divide',edgeDifference(v.args[0],u.args[0]),u.args[1]);
  return sub(v,u);
}

// Keep a difference as a sign and a log magnitude until the enclosing
// product or power has accounted for its sign. Treat 1 as exp(0).
function windowParts(n: any) {
  if (n?.op !== 'sub') return null;
  const [x,y] = n.args;
  const op = isLit(x,1) || isLit(y,1) ? 'exp' : x.op;
  if (!['invprobit','invlogit','exp'].includes(op)) return null;
  const edge = (v: any) => v.op === op ? v.args[0] : isLit(v,1) ? _lit(0) : null;
  const u = edge(x), v = edge(y);
  if (!u || !v) return null;
  const gap = isLit(u,0) ? v : isLit(v,0) ? _call('neg',u) : edgeDifference(v,u);
  return { op, u, v, gap };
}

// A difference of exponents can itself be exponentially small.
// Find its log magnitude before either edge rounds to zero.
function logGap(gap: any) {
  const term = (n: any, sign: number) => {
    while (n.op === 'neg') { sign = -sign; n = n.args[0]; }
    return n.op === 'exp' ? { log:n.args[0], sign } : null;
  };
  while (gap.op === 'neg') gap = gap.args[0];
  if (gap.op === 'exp') return gap.args[0];
  if (gap.op !== 'add' && gap.op !== 'sub') return null;
  const a = term(gap.args[0],1), b = term(gap.args[1],gap.op === 'add' ? 1 : -1);
  if (!a || !b) return null;
  if (a.sign === b.sign) return _call('logaddexp',a.log,b.log);
  const d = _call('abs',edgeDifference(a.log,b.log));
  return add(_call('max',a.log,b.log),_call('log1mexp',_call('neg',d)));
}

// σ(u) - σ(v) = σ(u) σ(-v) (1 - exp(v-u)). For Φ, use the
// probability of the interval directly, reflecting its right tail.
function logWindow({ op, u, v, gap }: any, magnitude = false) {
  const hi = magnitude ? _call('max',u,v) : u;
  const lo = magnitude ? _call('min',u,v) : v;
  if (op === 'invprobit') return _call('_logNormalCDF',hi,lo);
  const delta = magnitude ? _call('neg',_call('abs',gap)) : gap;
  let width = _call('log1mexp',delta);
  // For a gap exp(z) below machine precision, log(1-exp(-exp(z)))
  // rounds to z even when the gap itself rounds to zero.
  const z = logGap(gap);
  if (z) {
    width = _call('ifelse',_call('lt',z,_lit(Math.log(Number.EPSILON))),z,width);
  }
  if (op === 'exp') return add(hi,width);
  return sub(width,add(_call('softplus',_call('neg',hi)),_call('softplus',lo)));
}

function logTransition(n: any, signedProduct = false): any {
  const t = logisticArgument(n);
  if (t) return _call('neg', _call('softplus', _call('neg',t)));
  if (n?.op === 'invprobit') return _call('_logNormalCDF', n.args[0]);
  if (n?.op === 'softplus') {
    const z = n.args[0];
    return _call('ifelse',_call('lt',z,_lit(Math.log(Number.EPSILON))),z,_call('log',n));
  }
  if (!signedProduct && n?.op === 'neg' && n.args[0]?.op === 'expm1')
    return _call('log1mexp',n.args[0].args[0]);
  // A difference can be negative even when a product containing it
  // is positive. Only pull strictly positive factors out of a product.
  const window = !signedProduct && windowParts(n);
  if (window) return logWindow(window);
  return null;
}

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

// Collect the exponential and its multiplier separately. Only the sign
// of the full multiplier matters, including signs inside subproducts.
function exponentialWeight(body: any, param?: string, variate=''): any | null {
  if (!param && variate) body = reduceWeight(body,variate);
  if (!param && body?.weightGuard) {
    const [test, reduced, original] = body.args;
    const log = exponentialWeight(reduced);
    return log && _call('ifelse', test, log, _call('log',original));
  }
  if (!param && body?.op === 'sqrt') {
    const log = exponentialWeight(body.args[0]);
    if (log) return mul(_lit(0.5),log);
  }
  if (!param && body?.op === 'let') {
    const log = exponentialWeight(body.body);
    return log && { ...body, body: log };
  }
  if (body?.op === 'exp') return body.args[0];
  if (!param) {
    const log = logTransition(body);
    if (log) return log;
    if (body?.op === 'divide' && body.args[1].value > 0 && Number.isFinite(body.args[1].value)) {
      const inner = exponentialWeight(body.args[0]);
      if (inner) return sub(inner,_lit(Math.log(body.args[1].value)));
    }
    if (body?.op === 'mul') {
      const [u,v] = body.args;
      const [scale,term] = u.kind === 'lit' ? [u,v] : [v,u];
      if (scale.kind === 'lit' && scale.value > 0) {
        const inner = exponentialWeight(term);
        if (inner) return add(_lit(Math.log(scale.value)),inner);
      }
    }
  }
  // Sum positive terms before either rounds to zero. A signed summand
  // can be valid in a sum even though it has no logarithm of its own.
  if (!param && body?.op === 'add') {
    const memo = new Map<any,any>();
    const logs = (n: any): any => {
      if (memo.has(n)) return memo.get(n);
      if (n.kind === 'lit' && n.value > 0) return _lit(Math.log(n.value));
      if (n.op === 'exp') return n.args[0];
      if (n.op !== 'add' && n.op !== 'mul' && n.op !== 'divide') return logTransition(n,true);
      const a = logs(n.args[0]);
      const b = a && logs(n.args[1]);
      const log = b ? _call(n.op === 'add' ? 'logaddexp' : n.op === 'mul' ? 'add' : 'sub',a,b) : null;
      memo.set(n,log);
      return log;
    };
    return logs(body);
  }
  if (!['mul', 'divide', 'pow', 'neg'].includes(body?.op)) return null;
  let exponent: any;
  const split = (n: any, degree = 1): any => {
    // (s exp(l))^k = s^k exp(k l). Carry the sign through the
    // integer power before taking any logarithm of the residual.
    const power = (x: any) => degree === 1 ? x : _call('pow', x, _lit(degree));
    const accumulate = (log: any) => {
      const term = degree === 1 ? log : mul(_lit(degree), log);
      exponent = exponent ? add(exponent, term) : term;
    };
    const window = !param && windowParts(n);
    if (window) {
      accumulate(logWindow(window,true));
      if (degree % 2 === 0) return _lit(1);
      return _call('ifelse',_call('lt',_lit(0),window.gap),_lit(-1),_lit(1));
    }
    const log = n.op === 'exp' ? n.args[0]
      : degree > 1 && n.op === 'add' ? exponentialWeight(n)
      : !param && logTransition(n,true);
    if (log) {
      accumulate(log);
      return _lit(1);
    }
    if (n.op === 'neg') {
      const x = split(n.args[0], degree);
      return degree % 2 === 0 ? x : _call('neg', x);
    }
    if (n.op === 'mul') return mul(split(n.args[0], degree), split(n.args[1], degree));
    if (n.op === 'divide' || n.op === 'pow') {
      const [a, b] = n.args;
      if (n.op === 'pow') {
        if (!param && b.kind === 'lit' && b.value > 0 && Number.isSafeInteger(b.value)
            && Number.isSafeInteger(degree * b.value)) return split(a, degree * b.value);
        const x = b.kind === 'lit' && Number.isFinite(b.value) && exponentialWeight(a, param);
        return x ? split(_call('exp', mul(b, x)), degree) : power(n);
      }
      const x = split(a, degree);
      const y = exponentialWeight(b, param);
      if (!y) return _call('divide', x, power(b));
      exponent = sub(exponent ?? _lit(0), degree === 1 ? y : mul(_lit(degree), y));
      return x;
    }
    return power(n);
  };
  const factor = split(body);
  if (!exponent) return null;
  const c = factor.kind === 'lit' ? factor.value
    : require('./ir-shared.ts').resolveConstant(factor, new Map(), new Set(), new Map());
  if (c != null) return c > 0 && Number.isFinite(c) ? add(_lit(Math.log(c)), exponent) : null;
  // Quadrature needs the original variable factor for its roots and
  // endpoint powers. Point evaluation can take its log immediately.
  if (param) {
    let varies = false;
    require('./ir-walk.ts').walkIR(factor, (n: any) => {
      if (n.kind === 'ref' && n.name === param) varies = true;
    });
    if (varies) return null;
  }
  return add(_call('log', factor), exponent);
}

function fixedWeightBody(body: any, param: string, fixedValues?: any, definitions?: Map<any, any>) {
  // FixedValues resolves on demand. Reading its size or iterating it
  // evaluates every fixed binding, even for one scalar selection.
  if (!fixedValues) return body;
  const { mapIR, walkIR } = require('./ir-walk.ts');
  // Keep the surrounding scalar arithmetic intact for decimalWeight.
  // A let may bind the whole parameter before the weight selects a field.
  return mapIR(letView(body).expand(), (n: any) => {
    if (n?.op === 'get_field' || n?.op === 'get') {
      let fixed = true;
      const env = Object.create(null);
      walkIR(n, (v: any) => {
        // An aggregate binds its axes at each iteration, even for
        // selections from a fixed array.
        if (v.kind === 'axis') fixed = false;
        if (v.kind !== 'ref') return;
        if (v.ns !== 'self' || v.name === param || !fixedValues.has(v.name)) fixed = false;
        else env[v.name] = fixedValues.get(v.name);
      });
      if (fixed) {
        const x = require('./sampler.ts').evaluateExpr(n, env);
        if (Number.isFinite(x)) return _lit(x);
      }
    }
    if (n?.kind !== 'ref' || n.ns !== 'self' || n.name === param || !fixedValues.has(n.name)) return n;
    const value = fixedValues.get(n.name);
    if (!Number.isFinite(value)) return n;
    const point = _lit(value);
    // Keep numeric cuts and exponents, but retain the defining arithmetic
    // when the coefficient later cancels a computed support bound.
    if (definitions) definitions.set(point, n);
    return point;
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

// Preserve two decimal significands when a logarithm cancels an additive
// constant. Reduce to [1,2), then log(x) = 2 atanh((x-1)/(x+1)).
function logFraction([p, q]: [bigint,bigint]): [bigint,bigint] | null {
  if (p*q <= 0n) return null;
  if (p < 0n) { p = -p; q = -q; }
  let exponent = 0n;
  while (p < q) { p *= 2n; --exponent; }
  while (p >= 2n*q) { q *= 2n; ++exponent; }
  const unit = 10n**36n;
  const log = (u: bigint, v: bigint) => {
    const t = unit*(u-v)/(u+v);
    let sum = 0n;
    for (let term = t, k = 1n; term; term = term*t*t/(unit*unit), k += 2n) sum += term/k;
    return 2n*sum;
  };
  const value = log(p,q) + exponent*log(2n,1n);
  return value || (exponent === 0n && p === q) ? [value,unit] : null;
}

function decimalWeight(body: any, param: string, k: number, logInputs?: Map<any,any>): number | null {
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
    if (n?.kind === 'lit' && Number.isFinite(n.value)) {
      if (logInputs?.has(n)) {
        const input = read(logInputs.get(n));
        if (Array.isArray(input)) return logFraction(input) ?? decimal(n.value);
      }
      return decimal(n.value);
    }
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
            // Decimal denominators commonly divide one another. Keep
            // the common scale when adding high powers of a displacement.
            if (a[1] % b[1] === 0n) return [a[0] + c*(a[1]/b[1]), a[1]];
            if (b[1] % a[1] === 0n) return [a[0]*(b[1]/a[1]) + c, b[1]];
            return [a[0]*b[1] + c*a[1], a[1]*b[1]];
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
function affineParts(body: any, param: string) {
  const view = letView(body);
  const isX = (n: any) => n?.kind === 'ref' && n.name === param;
  const mentions = view.mentions((n: any) => {
    let found = false;
    require('./ir-walk.ts').walkIR(n, (m: any) => { if (isX(m)) found = true; });
    return found;
  });
  const f = affineReader(view, isX, mentions)(view.ir);
  return f && { scale: view.close(f.a), shift: view.close(f.b) };
}

function fixedAffine(body: any, param: string): { scale: number; shift: number } | null {
  const f = affineParts(body,param);
  if (!f) return null;
  // Evaluate the closed let directly. Expanding it for constant folding
  // would visit the same shared subexpression once per incoming path.
  const num = (x: any) => {
    try { return require('./sampler.ts').evaluateExpr(x, {}); }
    catch { return null; } // a coefficient depends on an external parameter
  };
  const scale = num(f.scale), shift = num(f.shift);
  return Number.isFinite(scale) && Number.isFinite(shift) ? { scale, shift } : null;
}

// Keep low-degree polynomials in ascending powers with expression
// coefficients, so decimal cancellation can happen before rounding.
const MAX_POLYNOMIAL_DEGREE = 16;
function polynomialReader(param: string, maxDegree = MAX_POLYNOMIAL_DEGREE) {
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
    if (n.op === 'sqrt' && p.length === 1) return [n];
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
    if (n.op === 'pow' && p.length === 1 && q.length === 1) return [n];
    const k = n.args[1]?.value;
    if (n.op === 'pow' && Number.isInteger(k) && k >= 1 && k <= maxDegree && (p.length-1)*k <= maxDegree) {
      let out = p;
      for (let i = 1; i < k; i++) out = product(out, p);
      return out;
    }
  };
  return { polynomial, combine, coefficients };
}

function polynomialCoefficients(body: any, param: string, maxDegree?: number, live = false): any[] | null {
  const { polynomial, combine, coefficients } = polynomialReader(param, maxDegree);
  const view = letView(body);
  const ir = view.expand();
  const { mapIR, forEachIRChild } = require('./ir-walk.ts');
  const depends = live && new Set<any>();
  mapIR(ir, (n: any) => {
    // A coefficient can be any parameter expression, including a field
    // selection. Let the usual evaluator read it in the current frame.
    if (depends && n) {
      if (n.kind === 'ref' && n.name === param) depends.add(n);
      forEachIRChild(n, (child: any) => { if (depends.has(child)) depends.add(n); });
      if (!depends.has(n)) {
        coefficients.set(n, [n]);
        return n;
      }
    }
    const p = n?.args?.length && n.args.length <= 2 && combine(n);
    if (p) coefficients.set(n, p);
    return n;
  });
  const result = polynomial(ir);
  return live && result && view.bound.size ? result.map(view.reclose) : result ?? null;
}

// A log-affine term plus a linear drift has a stationary point at
// -b/a - 1/c for log(ax+b) + cx + d. Divide before rounding so
// e.g. x/h has its unit argument exactly at the resulting cut.
function logAffineTurn(n: any, param: string) {
  if (n?.op !== 'add' && n?.op !== 'sub') return null;
  const [a,b] = n.args;
  const [log, drift] = a.op === 'log' ? [a,b] : [b,a];
  if (log.op !== 'log') return null;
  const f = polynomialCoefficients(log.args[0], param), g = polynomialCoefficients(drift, param);
  if (f?.length !== 2 || g?.length !== 2) return null;
  const x = sub(_call('divide', _lit(n.op === 'sub' ? 1 : -1), g[1]), _call('divide', f[0], f[1]));
  const argument = decimalWeight(add(mul(f[1], x), f[0]), param, 0);
  return argument && argument > 0 ? decimalWeight(x, param, 0) : null;
}

// Keep explicit factors and their individual cuts. Re-expanding a
// product about a single root can destroy the others, and a numerical
// derivative root one ulp from a known cut creates an empty panel.
function factored(v: any): boolean {
  if (v.op === 'neg') return factored(v.args[0]);
  if (v.op === 'sub' && isLit(v.args[0], 0)) return factored(v.args[1]);
  if (v.op !== 'mul' && v.op !== 'divide') return v.op === 'pow';
  const [a,b] = v.args;
  if (a.kind === 'lit') return factored(b);
  if (b.kind === 'lit') return factored(a);
  return true;
}

// The derivative roots partition a polynomial into monotone pieces.
// Keep the lower derivatives' turns too, so a multiple root cannot be
// lost for lack of a sign change. Only odd crossings need bisection.
function polynomialTurns(body: any, param: string, p = polynomialCoefficients(body, param), extrema?: 'maxima' | 'all'): number[] | null {
  if (!p || p.length < 3 || extrema === 'maxima' && factored(body)) return null;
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
    let d = at(derivative, x);
    while (d) {
      const dd = at(second, x);
      if (!dd || maxima && dd > 0) break;
      const y = x - d/dd;
      const next = Number.isFinite(y) && y !== x ? at(derivative, y) : null;
      if (next === null || Math.abs(next) >= Math.abs(d)) break;
      x = y;
      d = next;
    }
    return x;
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

// Expose tangent zeros before rounding either side of a subtraction.
// Collect the affine part separately from the exponential terms, so the
// order of addition and scalar multiplication cannot hide a cancellation.
function stableWeight(body: any, param: string): any {
  let x: any;
  const square = (a: any) => _call('pow', a, _lit(2));
  if (body.op === 'pow' && body.args[0].op === 'sub') {
    const [a, b] = body.args[0].args;
    if (a.op === 'exp' && isLit(b, 1)) return _call('pow', _call('expm1', a.args[0]), body.args[1]);
  }
  if (body.op !== 'add' && body.op !== 'sub') return body;
  let affine = _lit(0), reciprocal = _lit(0);
  const exponentials: { t: any; scale: any }[] = [];
  function collect(n: any, scale: any): boolean {
    const [a,b] = n.args ?? [];
    if (n.op === 'add' || n.op === 'sub') return collect(a, scale)
      && collect(b, n.op === 'add' ? scale : _call('neg', scale));
    if (n.op === 'mul' && a.kind === 'lit') return collect(b, mul(a, scale));
    if (n.op === 'mul' && b.kind === 'lit') return collect(a, mul(b, scale));
    if (n.op === 'exp') exponentials.push({ t: a, scale });
    else if (n.op === 'divide' && b.kind === 'ref' && b.name === param && a.kind === 'lit') {
      x = b;
      reciprocal = add(reciprocal, mul(a, scale));
    } else if (n.kind === 'lit' || n.kind === 'ref' && n.name === param || n.op === 'neg') {
      affine = add(affine, mul(scale, n));
    } else return false;
    return true;
  }
  if (!collect(body, _lit(1)) || (!x && !exponentials.length)) return body;
  const num = (n: any) => decimalWeight(n, param, 0);
  const constant = (n: any) => {
    const p = polynomialCoefficients(n, param);
    return p && p.slice(1).every(t => num(t) === 0) ? num(p[0]) : null;
  };
  if (num(reciprocal) !== 0) {
    // a*x + b + c/x = a*(x-h)^2/x when b=-2ah and c=ah².
    if (exponentials.length) return body;
    const p = polynomialCoefficients(affine, param);
    if (!p || p.length !== 2 || !num(p[1])) return body;
    const h = _lit(-num(p[0])!/(2*num(p[1])!));
    if (Number.isFinite(h.value) && num(add(p[0],mul(_lit(2),mul(h,p[1])))) === 0
        && num(sub(reciprocal,mul(mul(h,h),p[1]))) === 0) {
      return _call('divide', mul(p[1],square(sub(x,h))), x);
    }
  } else if (exponentials.length === 1) {
    const { t, scale } = exponentials[0];
    const c = constant(add(affine, mul(scale, add(_lit(1), t))));
    if (c != null) return add(mul(scale, sub(_call('expm1', t), t)), _lit(c));
  } else if (exponentials.length === 2) {
    const [u,v] = exponentials;
    if (constant(add(u.t,v.t)) === 0 && num(sub(u.scale,v.scale)) === 0) {
      return add(affine, mul(mul(_lit(2),u.scale),_call('cosh',u.t)));
    }
    // exp(2t) - 2*exp(t) + 1 = expm1(t)^2.
    for (const [a,b] of [exponentials, exponentials.slice().reverse()]) {
      if (constant(sub(a.t,mul(_lit(2),b.t))) !== 0 || num(add(mul(_lit(2),a.scale),b.scale)) !== 0) continue;
      const c = constant(sub(affine, a.scale));
      if (c != null) return add(mul(a.scale, square(_call('expm1', b.t))), _lit(c));
    }
  }
  return body;
}

// Center an expanded polynomial at a stationary point near zero. The
// shift that removes the next-to-leading term can be far from a peak,
// so it can introduce cancellation even for an already factored input.
function centerWeight(body: any, param: string, env: Record<string, any>) {
  body = stableWeight(body, param);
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
    // Adding a constant to a product does not move its roots as
    // features of the integrand. Expanding it about one of them can
    // destroy the other factors through coefficient roundoff.
    const offsetProduct = n.args.length === 2 && (n.args[0].kind === 'lit' && factored(n.args[1])
      || n.args[1].kind === 'lit' && factored(n.args[0]));
    if (p.length >= 3 && !offsetProduct && (n.op === 'add' || n.op === 'sub') && !isLit(n.args[0], 0)) {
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

// A support boundary expressed as a multiple of pi can leave a signed
// residual in Math.sin or Math.cos. Require the exact half-pi product
// so even an adjacent representable boundary keeps its own sign.
function waveEndpoint(op: string, t: number): number {
  const k = Math.round(t/(Math.PI/2));
  if (Number.isSafeInteger(k) && t === k*(Math.PI/2)
      && (k%2 === 0) === (op === 'sin')) return 0;
  return op === 'sin' ? Math.sin(t) : Math.cos(t);
}

// Natural interval arithmetic treats the two operands as independent.
// Tighten the enclosure when they share an argument. These bounds use
// the stationary values of a product or a sum, including tangent zeros.
function sameTerm(x: any, y: any): boolean {
  if (x === y) return true;
  if (!x || !y || x.kind !== y.kind) return false;
  if (x.kind === 'ref') return x.name === y.name && x.ns === y.ns;
  if (x.kind === 'lit') return x.value === y.value;
  return x.op === y.op && (CONTINUOUS_OPS.has(x.op) || x.op === 'get_field') && !x.kwargs && !y.kwargs
    && Array.isArray(x.args) && Array.isArray(y.args)
    && x.args.length === y.args.length && x.args.every((t: any,i: number) => sameTerm(t,y.args[i]));
}

function dependentRange(op: string, x: any, y: any, u: Range): Range | null {
  const [a] = u;
  if (op === 'sub') {
    // (t-1)exp(t) has its global minimum at t=0.
    if (y.op === 'exp' && x.op === 'mul' && sameTerm(x.args[1],y)
        && sameTerm(x.args[0],y.args[0])) return [-1,Infinity];
    if (x.op === 'expm1' && sameTerm(x.args[0],y)) return [0, Infinity];
    if (y.op === 'sin' && sameTerm(y.args[0],x) && a >= 0) return [0, Infinity];
    if (y.op === 'log' && x.op === 'sub' && sameTerm(y.args[0],x.args[0])
        && isLit(x.args[1],1)) return [0, Infinity];
  }
  if (op === 'add' || op === 'sub') {
    const scaled = y.op === 'mul' && y.args[0].kind === 'lit';
    const t = scaled ? y.args[1] : y;
    const c = (op === 'sub' ? 1 : -1)*(scaled ? y.args[0].value : 1);
    // exp(t)-ct and t^p-c*t^q each have one interior minimum
    // for c > 0 and p > q > 0 on the positive half-line.
    if (c > 0 && x.op === 'exp' && sameTerm(x.args[0],t)) return [c*(1-Math.log(c)),Infinity];
    const p = x.op === 'sqrt' ? 0.5 : x.op === 'pow' && x.args[1].value;
    if (p && sameTerm(x.args[0],t) && p === 2) return [-c*c/4,Infinity];
    if (p && t.op === 'pow' && sameTerm(x.args[0],t.args[0])) {
      const q = t.args[1].value;
      if (c > 0 && p > q && q > 0 && (p%2 === 0 || !Number.isInteger(p))) {
        return [-c*(p-q)/p * (c*q/p)**(q/(p-q)),Infinity];
      }
    }
  }
  if (op === 'mul' && sameTerm(x,y)) return [0, Infinity];
  if (op === 'mul' && y.op === 'log') {
    const p = sameTerm(x,y.args[0]) ? 1 : x.op === 'pow' && sameTerm(x.args[0],y.args[0]) && x.args[1].value;
    // t^p log(t) reaches its minimum at exp(-1/p).
    if (p > 0) return [-1/(Math.E*p), Infinity];
  }
  if (op === 'mul' && y.op === 'exp') {
    const t = y.args[0];
    if (sameTerm(x,t)) return [-1/Math.E, Infinity];
    if (t.op === 'neg' && sameTerm(x,t.args[0])) return [-Infinity, 1/Math.E];
    if (t.op === 'neg' && t.args[0].op === 'pow' && sameTerm(x,t.args[0].args[0])) {
      const p = t.args[0].args[1]?.value;
      if (p > 0 && p%2 === 0) {
        const bound = (1/(Math.E*p))**(1/p);
        return [-bound,bound];
      }
    }
  }
  if (x.op === 'sin' && y.op === 'cos' && sameTerm(x.args[0],y.args[0])) {
    if (op === 'mul') return [-0.5,0.5];
    if (op === 'add' || op === 'sub') return [-Math.SQRT2,Math.SQRT2];
  }
  if (op === 'add' && x.op === 'cos' && y.op === 'cos') {
    const t = y.args[0];
    if (t.op === 'mul' && isLit(t.args[0],2) && sameTerm(x.args[0],t.args[1])) {
      // cos(t)+cos(2t) = 2(cos(t)+1/4)^2 - 9/8.
      return [-9/8,2];
    }
  }
  return null;
}

// Bound the image of the whole interval. A point inside it can disprove
// nonnegativity, but cannot certify it. Arithmetic at infinite endpoints
// uses one-sided limits; a zero times an unbounded interval contributes 0.
type Range = [number, number];
function weightRange(body: any, param: string, lo: number, hi: number, point?: Map<string, any>,
    allRealInputs = false): Range | null {
  const product = (a: number, b: number) => a && b ? a*b : 0;
  const times = ([a,b]: Range, [c,d]: Range): Range => {
    const p = [product(a,c),product(a,d),product(b,c),product(b,d)];
    return [Math.min(...p), Math.max(...p)];
  };
  const full: Range = [-Infinity, Infinity];
  // Expanded let references point at the same node. A shared product
  // needs just one enclosure per node on each subinterval.
  const ranges = new Map<any, Range | null>();
  const range = (n: any): Range | null => {
    if (!ranges.has(n)) ranges.set(n, read(n));
    return ranges.get(n)!;
  };
  const read = (n: any): Range | null => {
    if (n?.kind === 'ref' && n.name === param) return [lo,hi];
    if (allRealInputs && n?.kind === 'ref' && n.ns === 'self') return full;
    if (point && n?.kind === 'ref' && n.ns === 'self') {
      const x = point.get(n.name);
      return Number.isFinite(x) ? [x,x] : null;
    }
    if (n?.kind === 'lit' && typeof n.value === 'number') return [n.value,n.value];
    if (n?.kind === 'const') {
      const value = require('./ir-shared.ts').resolveConstant(n, null, new Set());
      return Number.isFinite(value) ? [value,value] : null;
    }
    if (!n?.args?.length) return null;
    if (n.op === 'densityof') return [0,Infinity];
    if (n.op === 'logdensityof') return full;
    const [x,y] = n.args;
    if (n.op === 'ifelse') {
      const a = range(y), b = range(n.args[2]);
      if (!a || !b) return null;
      if (COMPARISONS.has(x.op)) {
        const d = range(sub(x.args[0],x.args[1]));
        if (d && d[0] > 0) return x.op === 'gt' || x.op === 'ge' ? a : b;
        if (d && d[1] < 0) return x.op === 'gt' || x.op === 'ge' ? b : a;
      }
      return [Math.min(a[0],b[0]), Math.max(a[1],b[1])];
    }
    if (n.op === 'get_field' && y?.kind === 'lit') {
      if (x?.op === 'record') {
        const field = x.fields.find((f: any) => f.name === y.value);
        if (field) return range(field.value);
      }
      if (point && x?.kind === 'ref' && x.ns === 'self' && x.name !== param) {
        const value = point.get(x.name)?.[y.value];
        if (Number.isFinite(value)) return [value, value];
      }
    }
    const u = range(x);
    if (!u) return null;
    const [a,b] = u;
    const abs: Range = [Math.max(0,a,-b), Math.max(-a,b)];
    switch (n.op) {
      case 'neg': return [-b,-a];
      case 'abs': return abs;
      case 'cosh': return [Math.cosh(abs[0]),Math.cosh(abs[1])];
      case 'invlogit': return [1/(1+Math.exp(-a)),1/(1+Math.exp(-b))];
      case 'invprobit': return [0,1];
      case 'softplus': return [Math.max(0, a), Math.max(0, b) + Math.LN2];
      case 'sin': case 'cos': {
        if (b-a >= 2*Math.PI || !Number.isSafeInteger(Math.floor(a/(2*Math.PI)))) return [-1,1];
        const f = (t: number) => waveEndpoint(n.op, t);
        const turn = (t: number) => t + 2*Math.PI*Math.ceil((a-t)/(2*Math.PI)) <= b;
        const peak = n.op === 'sin' ? Math.PI/2 : 0;
        return [turn(peak+Math.PI) ? -1 : Math.min(f(a),f(b)), turn(peak) ? 1 : Math.max(f(a),f(b))];
      }
      case 'exp': case 'expm1': case 'tanh': case 'atan': case 'sinh':
      case 'log': case 'log1p': case 'sqrt': case 'floor': case 'ceil': {
        if (allRealInputs && (n.op === 'log' && a <= 0 || n.op === 'log1p' && a <= -1)) return null;
        const f = Math[n.op as 'exp'];
        if (Number.isNaN(f(a))) return null;
        return [f(a),f(b)];
      }
    }
    const v = range(y);
    if (!v) return null;
    const [c,d] = v;
    switch (n.op) {
      case 'add': case 'sub': case 'mul': {
        const base: Range = n.op === 'add' ? [a+c,b+d] : n.op === 'sub' ? [a-d,b-c] : times(u,v);
        const tight = dependentRange(n.op,x,y,u) ?? (n.op !== 'sub' && dependentRange(n.op,y,x,v));
        return tight ? [Math.max(base[0],tight[0]),Math.min(base[1],tight[1])] : base;
      }
      case 'divide': {
        if (allRealInputs && c <= 0 && d >= 0) return null;
        if (c < 0 && d > 0 || !c && !d) return full;
        return times(u, [d === 0 ? -Infinity : 1/d, c === 0 ? Infinity : 1/c]);
      }
      case 'min': return [Math.min(a,c),Math.min(b,d)];
      case 'max': return [Math.max(a,c),Math.max(b,d)];
      case 'pow': {
        if (allRealInputs && c < 0 && a <= 0 && b >= 0) return null;
        if (c !== d || !Number.isFinite(c)) return null;
        if (c % 2 === 0) return c >= 0 ? [abs[0]**c,abs[1]**c] : [abs[1]**c,abs[0]**c];
        if (a < 0 && !Number.isInteger(c)) return null;
        if (c < 0 && a < 0 && b >= 0) return full;
        return c < 0 ? [b**c,a**c] : [a**c,b**c];
      }
    }
    return null;
  };
  return range(body);
}

// Only subdivide where the sign is still ambiguous. Unbounded parts
// remain in the queue until bounded as a whole; no finite search radius
// or grid spacing establishes positivity.
function negativeInterval(arg: any, param: string, lo: number, hi: number) {
  const body = letView(centerWeight(arg, param, {})).expand();
  const pending: Range[] = [[lo,hi]];
  for (let i = 0; i < pending.length; i++) {
    const [a,b] = pending[i];
    const image = weightRange(body,param,a,b);
    if (!image) return false; // Other operations retain their domain checks.
    if (image[0] >= 0) continue;
    if (image[1] < 0) return true;
    const mid = a === -Infinity ? (b === Infinity ? 0 : b-Math.max(1,Math.abs(b)))
      : b === Infinity ? a+Math.max(1,Math.abs(a)) : a/2+b/2;
    // A strict upper bound on a small interior interval establishes
    // invalidity without refining the rest of the domain to that scale.
    const delta = Number.EPSILON * Math.max(1,Math.abs(mid));
    const witness = weightRange(body,param,Math.max(a,mid-delta),Math.min(b,mid+delta));
    if (witness && witness[1] < 0) return true;
    if (!(a < mid && mid < b) || pending.length >= 16384) {
      throw require('./limitations.ts').engineLimitation('establishing a non-negative weight on the entire support', 'weighted');
    }
    pending.push([a,mid],[mid,b]);
  }
  return false;
}

/** §06. If r = a^e, r^k = a^(k e). Require integer k e in the
 * defining decimal arithmetic. A nearby rounded exponent does not
 * establish an identity, even when its floating-point product is integral. */
function boundaryPower(base: any, exponent: any, k: number, integralOnly = false) {
  if (!k) return _lit(1);
  const product = mul(exponent, _lit(k));
  const e = decimalWeight(product, '', 0);
  if (e == null) return null;
  const n = Math.round(e);
  if (!Number.isSafeInteger(n)) return null;
  const residual = decimalWeight(sub(product, _lit(n)), '', 0);
  if (residual == null || integralOnly && residual !== 0) return null;
  const power = n ? integerPowers(_call('pow', base, _lit(Math.abs(n)))) : _lit(1);
  const whole = n < 0 ? _call('divide', _lit(1), power) : power;
  if (!residual) return whole;
  // Preserve the displacement from an integer separately. Taking the
  // reciprocal for negative shifts avoids cancellation in 1 + expm1.
  const a = decimalWeight(base, '', 0);
  if (a == null || !(a > 0)) return null;
  const shift = residual * Math.log(a);
  const factor = add(_lit(1), _lit(Math.expm1(Math.abs(shift))));
  return shift < 0 ? _call('divide', whole, factor) : mul(whole, factor);
}

/** §06. Keep each root symbolic until the polynomial in that root
 * has been collected. Roots in a coefficient can cancel roots in the
 * endpoint. Reduce both together, including in the numerator formed
 * by multiplying by the conjugate. */
function boundaryWeight(body: any, isPoint: (n: any) => boolean, edge: any) {
  const { mapIR } = require('./ir-walk.ts');
  const roots: Array<{ name: string; base: any; exponent: any; value: any }> = [];
  const read = (n: any) => decimalWeight(n, '', 0);
  // Collect like powers before introducing variables. This also keeps
  // a product that is itself rational exact, even in a linear weight.
  const substituted = mapIR(body, (n: any) => isPoint(n) ? edge : n);
  const factors = mapIR(substituted, (n: any) => {
    if (n?.op === 'sqrt') return _call('pow', n.args[0], _lit(0.5));
    if (n?.op !== 'mul' && n?.op !== 'divide') return n;
    const [a,b] = n.args;
    if (b.op !== 'pow') return n;
    const [base, exponent] = b.args;
    if (a.op === 'pow' && read(sub(a.args[1], exponent)) === 0)
      return _call('pow', _call(n.op, a.args[0], base), exponent);
    return n.op === 'divide' ? mul(a, _call('pow', base, _call('neg', exponent))) : n;
  });
  const expression = mapIR(factors, (n: any) => {
    if (n?.op !== 'pow') return n;
    const [base, exponent] = n.args;
    const power = boundaryPower(base, exponent, 1, true);
    if (power) return power;
    const known = roots.find(r => sameTerm(r.value, n));
    if (known) return { kind: 'ref', ns: '%local', name: known.name };
    const name = '%boundary' + roots.length;
    roots.push({ name, base, exponent, value: n });
    return { kind: 'ref', ns: '%local', name };
  });
  const evaluate = (at: any, count: number): number | null => {
    if (!count) return read(at);
    const { name, base, exponent, value } = roots[count-1];
    const remaining = (x: any) => evaluate(x, count-1);
    const p = polynomialCoefficients(at, name, undefined, true);
    if (!p) return null;
    if (p.length === 1) return remaining(p[0]);
    // Reduce modulo r^d - q before evaluating any residual powers.
    let d = 2, q = boundaryPower(base, exponent, d, true);
    while (!q && d < MAX_POLYNOMIAL_DEGREE) q = boundaryPower(base, exponent, ++d, true);
    if (q) {
      while (p.length > d) {
        const c = p.pop();
        p[p.length-d] = add(p[p.length-d], mul(c, q));
      }
      while (p.length > 1 && isLit(p[p.length-1], 0)) p.pop();
      if (p.length === 1) return remaining(p[0]);
      // When a + b r cancels, compute the sign from a^d - (-b)^d q
      // exactly. All terms in the divided difference have the same
      // sign. For a square root this is the usual conjugate.
      if (p.length === 2) {
        const [a,b] = p, u = remaining(a), v = remaining(b), t = remaining(q);
        if (u == null || v == null || t == null || t < 0) return null;
        const w = -v * t**(1/d);
        if (!u || !w || Math.sign(u) !== Math.sign(w)) return u - w;
        const power = (x: any) => integerPowers(_call('pow', x, _lit(d)));
        const diff = remaining(sub(power(a), mul(power(_call('neg', b)), q)));
        let divisor = 1;
        for (let i = 1; i < d; ++i) divisor = u * divisor + w**i;
        return diff == null || !divisor || !Number.isFinite(divisor) ? null : diff / divisor;
      }
    }
    return remaining(p.reduce((sum, coeff, i) => isLit(coeff, 0) ? sum : add(sum, mul(coeff,
      boundaryPower(base, exponent, i) ?? integerPowers(_call('pow', value, _lit(i))))), _lit(0)));
  };
  return evaluate(expression, roots.length);
}

// A negative minimum of a continuous weight invalidates an interval of
// positive mass, however small. Check polynomial extrema and affine
// functions of a single sine or cosine, independently of quadrature nodes.
// The sampling precheck uses only polynomial witnesses. An inconclusive
// range must leave the ordinary point checks in place.
function negativeMinimum(arg: any, param: string, lo: number, hi: number, polynomialOnly = false, boundary?: (x: number) => any, coefficient?: (n: any) => any) {
  const { mapIR } = require('./ir-walk.ts');
  const p = polynomialCoefficients(arg, param);
  const turns = p && ((polynomialOnly || boundary) && p.length <= 2 ? [] : polynomialTurns(arg, param, p));
  if (turns && p) {
    const exact = mapIR(arg, integerPowers);
    const expanded = coefficient ? mapIR(arg, coefficient) : arg;
    while (p.length > 1 && decimalWeight(p[p.length-1], param, 0) === 0) p.pop();
    const leading = decimalWeight(p[p.length-1], param, 0);
    if (leading != null && (hi === Infinity && leading < 0
        || lo === -Infinity && (p.length % 2 ? leading : -leading) < 0)) return true;
    for (const x of [lo, ...turns, hi]) {
      if (!(lo <= x && x <= hi && Number.isFinite(x))) continue;
      const edge = boundary?.(x);
      const at = boundaryWeight(expanded, n => n?.kind === 'ref' && n.name === param, edge ?? _lit(x));
      const v = at ?? decimalWeight(exact, param, x) ?? decimalWeight(arg, param, x);
      if (v == null) return !polynomialOnly && negativeInterval(arg, param, lo, hi);
      if (v < 0) return true;
    }
    return false;
  }
  if (polynomialOnly) return false;
  const trig = affineWave(arg, param);
  if (!trig) return negativeInterval(arg, param, lo, hi);
  const { factor, phase, wave } = trig;
  if (trig.minimum >= 0) return false;
  const a = phase.scale * (phase.scale > 0 ? lo : hi) + phase.shift;
  const b = phase.scale * (phase.scale > 0 ? hi : lo) + phase.shift;
  const period = 2*Math.PI;
  const min = (factor.scale > 0 ? Math.PI : 0) + (wave.op === 'sin' ? Math.PI/2 : 0);
  const f = (t: number) => waveEndpoint(wave.op, t);
  return b-a >= period || min + period*Math.ceil((a-min)/period) <= b
    || factor.shift + factor.scale*f(a) < 0 || factor.shift + factor.scale*f(b) < 0;
}

// On a panel starting at r, keep the displacement u separate. Forming
// x = r + u before evaluating x - r loses the small displacement; the
// same cancellation occurs in e.g. exp(x) - exp(r) near a nonlinear cut.
function translatedWeight(body: any, param: string, r: number, edge?: any) {
  if (!r || !Number.isFinite(r)) return null;
  const { mapIR } = require('./ir-walk.ts');
  const changes = new Map<any, { at: number; delta: any }>();
  const logInputs = new Map<any, any>();
  let changed = false;
  const origin = _lit(r);
  const shifted = mapIR(body, (n: any) => {
    if (n?.kind === 'ref' && n.name === param) {
      const arg = add(origin, n);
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
          const constant = edge && boundaryWeight(mapIR(n, (v: any) =>
            v?.kind === 'ref' && v.name === param ? _lit(0) : v), v => v === origin, edge);
          // Keep the distance between nearby literal cuts in binary.
          const direct = (a.delta.kind === 'ref' && n.args[1].kind === 'lit')
            || (b.delta.kind === 'ref' && n.args[0].kind === 'lit');
          if (!direct || (edge && edge.kind !== 'lit')) {
            at = constant ?? decimalWeight(mapIR(n, integerPowers), param, 0, logInputs) ?? at;
          }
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
    if (n.op === 'log' && x > 0) {
      // Preserve the residual of a log argument near unity. This is
      // material when two log terms cancel at the maximum of a product.
      const offset = decimalWeight(sub(n.args[0], _lit(1)), param, 0) ?? x-1;
      const at = Math.abs(offset) < x ? Math.log1p(offset) : Math.log(x);
      const delta = _call('log1p', _call('divide', t, _lit(x)));
      const center = _lit(at);
      logInputs.set(center, n.args[0]);
      n = add(center, delta);
      if (Math.abs(offset) < x) changed = true;
      changes.set(n, { at, delta });
      return n;
    }
    if (n.op === 'neg') save(-x, _call('neg', t));
    if (n.op === 'exp') save(Math.exp(x), mul(_lit(Math.exp(x)), _call('expm1', t)));
    if (n.op === 'sin' || n.op === 'cos') {
      // Reduce the phase once. Adding a small displacement to a large
      // multiple of π before reduction loses digits near an extremum.
      const [v, derivative] = n.op === 'sin' ? [Math.sin(x), Math.cos(x)] : [Math.cos(x), -Math.sin(x)];
      // If the phase rounds to an extremum the derivative can still
      // retain a small residual. Keep it inside the squared sine so
      // that an exactly nonnegative trough stays nonnegative.
      const angle = Math.abs(v) === 1 ? sub(t, _lit(Math.atan(derivative/v))) : t;
      const dc = mul(_lit(-2*v), _call('pow', _call('sin', mul(_lit(0.5), angle)), _lit(2)));
      save(v, Math.abs(v) === 1 ? dc : add(dc, mul(_lit(derivative), _call('sin', t))));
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
        if (!mentions(point) && ['Poisson', 'Exponential', 'Binomial', 'Bernoulli'].includes(m.op)) {
          const args = require('./leaf-params.ts').leafParamIRs(m)?.paramIRs;
          if (!args) return false;
          const [a, b] = args;
          if (m.op === 'Bernoulli') return test(a, _lit(0)) && test(a, _lit(1));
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
        if (['exp', 'cosh', 'invlogit'].includes(deref(arg)?.op) || n.op === 'exp' && deref(arg)?.op === 'logdensityof') continue;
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

module.exports = { boundaryWeight, weightScale, edgeDifference, affineParts, logAffineTurn, stableWeight, affineWave, negativeMinimum, weightRange, polynomialCoefficients, polynomialTurns, translatedWeight, centerWeight, fixedWeightBody, exponentialWeight, logisticArgument, reduceWeight, countWeight, decimalWeight, decimalAtomWeight, fixedAffine, weightDiscontinuities, CONTINUOUS_OPS };
