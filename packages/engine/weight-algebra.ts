'use strict';
// §06 density reweighting. Collect the algebra of the weight before
// constructing either the point log weight or the mass integral.
// Terms are scalar multiples of products. Keep powers and exponentials
// factored, including the two terms of a logistic denominator.

const lit = (value: number) => ({ kind: 'lit', value });
const call = (op: string, ...args: any[]) => ({ kind: 'call', op, args });
const one = lit(1),
  zero = lit(0);
const is = (x: any, k: number) => x?.kind === 'lit' && x.value === k;
const number = (x: any) => x?.kind === 'lit' && Number.isFinite(x.value);
const gate = (x: any) => x?.op === 'invlogit' || x?.op === 'invprobit';
const scale = (c: number, x: any): any =>
  c === 1 ? x : is(x, 1) ? lit(c) : c === -1 ? neg(x) : call('mul', lit(c), x);
const neg = (x: any): any =>
  x.op === 'neg'
    ? x.args[0]
    : number(x)
      ? lit(-x.value)
      : x.op === 'sub' && !is(x.args[0], 1)
        ? call('sub', x.args[1], x.args[0])
        : call('neg', x);
const times = (a: any, b: any): any => (is(a, 1) ? b : is(b, 1) ? a : call('mul', a, b));
const exponent = (x: any) => (is(x, 0) ? one : call('exp', x));
const logInvlogit = (x: any) => neg(call('softplus', x.kernelInput || x.target ? call('neg', x) : neg(x)));
const power = (x: any, k: number) => (k === 1 ? x : k === 0.5 ? call('sqrt', x) : call('pow', x, lit(k)));
type Term = { c: number; x: any };

// §06–07: keep the log of a linked probability before it rounds to zero.
// Only resolve names when evaluating a module value. Reified functions and
// kernels must substitute their own inputs first (§04).
function probabilitySource(p: any, bindings?: any, supplied?: any) {
  if (p?.kernelInput || p?.target || p?.kwargs) return null;
  const named = p?.kind === 'ref' && p.ns === 'self' && supplied?.[p.name] === undefined
    ? bindings?.get(p.name) : null;
  return named?.node?.fixedInputSet ? null : named?.ir ?? p;
}

function foldLogProbability(node: any, bindings?: any, supplied?: any) {
  if (node.target || node.kwargs || (node.op !== 'log' && node.op !== 'weighted')) return node;
  if (node.args?.length !== (node.op === 'log' ? 1 : 2)) return node;
  const [p, base] = node.args;
  const value = probabilitySource(p, bindings, supplied);
  const complement = value?.op === 'sub' && !value.kernelInput && !value.target && !value.kwargs
    && is(value.args[0], 1);
  const link = complement ? probabilitySource(value.args[1], bindings, supplied) : value;
  if (link?.op !== 'invlogit' || link.args?.length !== 1 || link.target || link.kwargs || link.kernelInput) return node;
  const log = complement ? neg(call('softplus', link.args[0])) : logInvlogit(link.args[0]);
  return node.op === 'weighted' ? { ...node, op: 'logweighted', args: [log, base] }
    : { ...node, ...log };
}

function combine(terms: Term[]) {
  let sum: any;
  for (const { c, x } of terms) {
    if (c === 0) continue;
    if (!sum) sum = scale(c, x);
    else sum = call(c < 0 ? 'sub' : 'add', sum, scale(Math.abs(c), x));
  }
  return sum ?? zero;
}

// Collect coefficients in a sum without expanding products of sums.
// This also cancels a shared translation before subtracting two logits.
function linear(nodes: Term[], same: any): Term[] {
  const out: Term[] = [];
  function append(c: number, x: any) {
    const [u, v] = x.args ?? [];
    if (x.op === 'add' && u === v) append(c * 2, u);
    else if (x.op === 'add' || x.op === 'sub') {
      append(c, u);
      append(x.op === 'add' ? c : -c, v);
    } else if (x.op === 'neg') append(-c, u);
    else if (x.op === 'mul' && number(u)) append(c * u.value, v);
    else if (x.op === 'mul' && number(v)) append(c * v.value, u);
    else if (x.op === 'divide' && number(v) && v.value) append(c / v.value, u);
    else {
      if (number(x)) {
        c *= x.value;
        x = one;
      }
      const prev = out.find((t) => same(t.x, x));
      if (prev) prev.c += c;
      else out.push({ c, x });
    }
  }
  for (const t of nodes) append(t.c, t.x);
  return out.filter((t) => t.c !== 0);
}

type Product = { c: number; exp: any; factors: Term[] };

/** Read the multiplicative group only where inversion and fractional
 * powers preserve the domain. In particular sqrt(x²) need not be x. */
function product(n: any, same: any): Product {
  let c = 1;
  const factors: Term[] = [],
    exp: Term[] = [];
  const append = (x: any, k: number) => {
    const [u, v] = x.args ?? [];
    if (number(x) && x.value !== 0 && Number.isFinite(x.value ** k)) c *= x.value ** k;
    else if (x.op === 'neg' && Number.isInteger(k)) {
      c *= (-1) ** k;
      append(u, k);
    } else if (x.op === 'mul' && Number.isInteger(k)) {
      append(u, k);
      append(v, k);
    } else if (x.op === 'divide' && Number.isInteger(k)) {
      append(u, k);
      append(v, -k);
    } else if (
      x.op === 'pow' &&
      number(v) &&
      ((Number.isInteger(k) && (Number.isInteger(v.value) && (k > 0 || v.value > 0)
        || u.op === 'abs' && k * v.value !== 0)) || gate(u) || u.op === 'exp')
    )
      append(u, k * v.value);
    else if (x.op === 'sqrt' && (gate(u) || u.op === 'exp')) append(u, k / 2);
    else if (x.op === 'exp') exp.push({ c: k, x: u });
    else {
      const t = factors.find((f) => same(x, f.x) && Math.sign(f.c) === Math.sign(k));
      if (t) t.c += k;
      else factors.push({ x, c: k });
    }
  };
  append(n, 1);
  return { c, exp: exp.length === 1 ? scale(exp[0].c, exp[0].x) : combine(linear(exp, same)), factors };
}
function material(p: Product) {
  let x = exponent(p.exp);
  for (const f of p.factors) x = times(x, power(f.x, f.c));
  return scale(p.c, x);
}

/** Convert the callback's scalar expression to sums of positive profiles.
 * Keep polynomial factors intact for exact zeros, extrema and root cuts.
 * The guard records sign hypotheses on live coefficients, so a valid
 * signed quotient can still use its original integrand. */
function canonicalWeight(tree: any, param: string, same: any): any {
  const { mapIR, forEachIRChild } = require('./ir-walk.ts');
  const varies = new Set<any>(),
    active = new Set<any>(),
    conditions: any[] = [];
  const sum = (x: any, y: any, k = 1) =>
    combine(
      linear(
        [
          { c: 1, x },
          { c: k, x: y },
        ],
        same
      )
    );
  // Take a difference in the coefficient space. In particular, keep
  // (a+d)x-ax independent of a even when a+d rounds to a.
  const diff = (x: any, y: any) => {
    if (x.op === 'mul' && y.op === 'mul') {
      for (const i of [0, 1])
        for (const j of [0, 1])
          if (same(x.args[i], y.args[j])) {
            const c = sum(x.args[1 - i], y.args[1 - j], -1);
            return is(c, 0) ? zero : times(c, x.args[i]);
          }
    }
    return sum(x, y, -1);
  };
  const pos = (x: any) => {
    if (number(x)) return x.value > 0;
    if (x.op === 'exp') return true;
    if (!param || varies.has(x)) return false;
    let live = false;
    require('./ir-walk.ts').walkIR(x, (r: any) => {
      if (r.kind === 'ref' && r.name === param) live = true;
    });
    if (live) return false;
    conditions.push(call('gt', x, zero));
    return true;
  };
  const lp = (x: any) => (is(x, 1) ? zero : x.op === 'exp' ? x.args[0] : call('log', x));
  const logRatio = (x: any, y: any) => (same(x, y) ? zero : diff(lp(x), lp(y)));

  // If D=A exp(u)+B exp(v), each numerator term is its quotient
  // by one summand times σ(u-v+log(A/B)). Choose the summand that
  // cancels the most factors in the numerator, independent of order.
  function binomial(x: any) {
    const terms = linear([{ c: 1, x }], same);
    if (terms.length !== 2) return null;
    const parts = terms.map((t) => product(scale(t.c, t.x), same));
    if (parts.every((p) => is(p.exp, 0))) return null;
    const coeff = parts.map((p) => material({ ...p, exp: zero }));
    if (!coeff.every(pos)) return null;
    return { parts, coeff };
  }
  // A square has two square monomials and twice their geometric
  // mean. Compare multiplicities as well as exponential shifts.
  function squareRoot(n: any) {
    const ts = linear([{ c: 1, x: n }], same);
    if (ts.length !== 3) return null;
    const parts = ts.map(t => product(scale(t.c,t.x),same));
    for (let i = 0; i < 3; i++) {
      const m = parts[i], a = parts[(i+1)%3], b = parts[(i+2)%3];
      if (!(a.c > 0 && b.c > 0 && Number.isFinite(m.c) && m.c !== 0)
          || !(m.c*m.c > 0) || m.c*m.c !== 4*a.c*b.c || !Number.isFinite(m.c*m.c)
          || !is(diff(sum(a.exp,b.exp),scale(2,m.exp)),0)) continue;
      const ends = [...a.factors,...b.factors];
      if (ends.some(f => f.c%2 !== 0)) continue;
      const degree = (fs: Term[], t: Term) => fs.reduce((s,f) =>
        same(f.x,t.x) && Math.sign(f.c) === Math.sign(t.c) ? s+f.c : s,0);
      if ([...ends,...m.factors].some(t => degree(ends,t) !== 2*degree(m.factors,t))) continue;
      const root = (p: Product) => material({ c: Math.sqrt(p.c), exp: is(p.exp,0) ? zero : scale(0.5,p.exp),
        factors: p.factors.map(f => ({ c:f.c/2, x:f.x })) });
      const u = root(a), v = root(b);
      return m.c > 0 && number(v) ? call('add',v,u) : call(m.c > 0 ? 'add' : 'sub', u,v);
    }
    return null;
  }
  function quotient(p: Product, d: Term): any {
    const q = binomial(d.x);
    if (!q) return null;
    const { parts, coeff } = q;
    const k = -d.c;
    const rest = p.factors.filter((f) => f !== d);
    const numer = material({ c: p.c, exp: zero, factors: rest });
    const options = parts.map((u, i) => {
      const extra = linear(
        [
          { c: 1, x: p.exp },
          { c: -k, x: u.exp },
        ],
        same
      );
      const cancels = k === 1 && same(numer, coeff[i]);
      const size = extra.length * 3 + (cancels ? 0 : is(coeff[i], 1) ? 1 : 2);
      return { i, size, cancels, extra: combine(extra) };
    });
    const { i, cancels, extra } = options[0].size <= options[1].size ? options[0] : options[1];
    const t = sum(diff(parts[i].exp, parts[1 - i].exp), logRatio(coeff[i], coeff[1 - i]));
    const other = cancels ? one : is(coeff[i], 1) ? numer : call('divide', numer, power(coeff[i], k));
    // exp(-t) σ(t)^k = σ(-t) σ(t)^(k-1).
    if (k >= 1 && is(sum(extra, t), 0)) {
      const left = call('invlogit', neg(t));
      return times(other, k === 1 ? left : times(left, power(call('invlogit', t), k - 1)));
    }
    const g = power(call('invlogit', t), k);
    return times(times(other, exponent(extra)), g);
  }
  function divide(p: Product, d: Term) {
    const rest = p.factors.filter((f) => f !== d);
    // A linear combination in the numerator has the same denominator.
    // Split only that single sum, never a Cartesian product of sums.
    if (d.c === -1 && rest.length === 1 && rest[0].c === 1 && is(p.exp, 0)) {
      const terms = linear([rest[0]], same);
      if (terms.length > 1) {
        const qs = terms.map((t) => {
          if (same(t.x, d.x)) return lit(t.c);
          const f = product(scale(t.c, t.x), same);
          return quotient({ ...f, factors: [...f.factors, d] }, d);
        });
        if (qs.every(Boolean)) return scale(p.c, addition(combine(qs.map((x) => ({ c: 1, x })))));
      }
    }
    return quotient(p, d);
  }
  function addition(n: any): any {
    const terms = linear([{ c: 1, x: n }], same);
    if (!terms.length) return zero;
    // On the real line σ(-x)=1-σ(x), Φ(-x)=1-Φ(x). Orient
    // negative terms toward their positive complement when possible.
    const constant = terms.find((t) => is(t.x, 1));
    if (constant && terms.length === 2) {
      const f = terms.find((t) => t !== constant)!;
      if (f.c === -constant.c) {
        // The complement is stable even when its outer scale is negative.
        if (gate(f.x)) return scale(constant.c, call(f.x.op, neg(f.x.args[0])));
        if (f.x.op === 'pow' && is(f.x.args[1], 2) && active.has(f.x.args[0])) {
          const x = f.x.args[0];
          const a = addition(call('sub', one, x)),
            b = addition(call('add', one, x));
          return scale(constant.c, arithmetic(call('mul', a, b)));
        }
        if (f.x.op === 'exp' && constant.c > 0) return scale(constant.c, call('sub', one, f.x));
        if (f.x.op === 'divide') {
          const [a, b] = f.x.args;
          if (b.op === 'add' && b.args.some((v: any) => same(v, a))) {
            const rest = b.args[same(b.args[0], a) ? 1 : 0];
            return scale(constant.c, call('divide', rest, b));
          }
        }
      }
    }
    const edges = terms.filter((t) => gate(t.x));
    for (const t of edges) {
      if (t.c < 0 && constant && constant.c >= -t.c) {
        constant.c += t.c;
        t.c = -t.c;
        t.x = call(t.x.op, neg(t.x.args[0]));
      }
    }
    // Terms with equal amplitudes form one interval. Keep the two
    // endpoints together even under an outer offset or a live scale.
    if (terms.length === 2 && !constant) {
      const [a, b] = terms[0].c > 0 ? terms : [terms[1], terms[0]];
      if (a.c === -b.c) {
        const u = product(a.x, same),
          v = product(b.x, same);
        // A shared multiplier belongs outside the difference. In
        // particular each translated edge can carry the same offset.
        if (u.c === v.c && same(u.exp,v.exp) && (!is(u.exp,0) || u.factors.length > 1)) {
          const rest = v.factors.slice(), shared: Term[] = [];
          for (const f of u.factors) {
            const j = rest.findIndex(g => f.c === g.c && same(f.x,g.x));
            if (j >= 0) { shared.push(f); rest.splice(j,1); }
          }
          if (!is(u.exp,0) || shared.length) {
            const left = material({c:1,exp:zero,factors:u.factors.filter(f=>!shared.includes(f))});
            const right = material({c:1,exp:zero,factors:rest});
            return times(material({...u,c:a.c*u.c,factors:shared}),addition(call('sub',left,right)));
          }
        }
        if (!is(u.exp, 0) || !is(v.exp, 0) || u.factors.length || v.factors.length) {
          const left = u.factors.find((f) => gate(f.x) && f.c === 1);
          const right = v.factors.find((f) => gate(f.x) && f.c === 1);
          if (left || right) {
            const c = material({ ...u, factors: u.factors.filter((f) => f !== left) });
            const e = material({ ...v, factors: v.factors.filter((f) => f !== right) });
            if (same(c, e) && !(left && is(c, 1) && right)) {
              const diff =
                left && right
                  ? call('sub', left.x, right.x)
                  : right
                    ? call(right.x.op, neg(right.x.args[0]))
                    : neg(call(left!.x.op, neg(left!.x.args[0])));
              return scale(a.c, times(c, diff));
            }
          }
        }
      }
    }
    if (edges.length === 2 && edges[0].x.op === edges[1].x.op && edges[0].c === -edges[1].c) {
      const [a, b] = edges[0].c > 0 ? edges : [edges[1], edges[0]];
      const gap = call('sub', a.x, b.x);
      return combine([...terms.filter((t) => !edges.includes(t)), { c: a.c, x: gap }]);
    }
    if (edges.length === 1 && terms.length === 2) {
      const t = edges[0],
        u = terms.find((f) => f !== t)!;
      if (u.c === -t.c && u.x.op === 'pow' && same(u.x.args[0], t.x) && is(u.x.args[1], 2))
        return scale(t.c, times(t.x, call(t.x.op, neg(t.x.args[0]))));
    }
    // softplus(t)=t+softplus(-t). Apply this in log coordinates,
    // where translating by a common large value must cancel exactly.
    const soft = terms.find((t) => t.x.op === 'softplus');
    if (soft) {
      const rest = terms.filter((t) => t !== soft);
      const shifted = linear([...rest, { c: soft.c, x: soft.x.args[0] }], same);
      if (shifted.length < rest.length)
        return combine([...shifted, { c: soft.c, x: call('softplus', neg(soft.x.args[0])) }]);
    }
    // Keep a difference of exponentials scaled by its larger term.
    if (terms.length === 2 && terms[0].c === -terms[1].c) {
      const [a, b] = terms[0].c > 0 ? terms : [terms[1], terms[0]];
      if (a.x.op === 'exp' && b.x.op === 'exp') {
        const u = a.x.args[0],
          v = b.x.args[0];
        return scale(a.c, times(a.x, call('sub', one, exponent(diff(v, u)))));
      }
    }
    if (!edges.length && !soft) return n;
    if (constant) return combine([constant, ...terms.filter((t) => t !== constant)]);
    return combine(terms);
  }
  function logarithm(x: any): any {
    if (x.op === 'invlogit') return logInvlogit(x.args[0]);
    if (x.op === 'exp') return x.args[0];
    const p = product(x, same);
    if (p.c > 0 && (p.c !== 1 || !is(p.exp, 0) || p.factors.some((f) => f.c !== 1))) {
      const terms = [
        { c: 1, x: lp(lit(p.c)) },
        { c: 1, x: p.exp },
      ];
      for (const f of p.factors) {
        if (f.x.op !== 'invlogit' && !binomial(f.x)) return null;
        const log = logarithm(f.x);
        if (!log) return null;
        terms.push({ c: f.c, x: log });
      }
      return combine(linear(terms, same));
    }
    const q = binomial(x);
    if (q) {
      const [a, b] = q.parts.map((f, i) => sum(f.exp, lp(q.coeff[i])));
      const [v, u] = is(b, 0) || q.parts[1].exp.value === 0 ? [b, a] : [a, b];
      return sum(v, call('softplus', diff(u, v)));
    }
    if (x.op === 'add') {
      const [a, b] = x.args;
      if (is(a, 1) || is(b, 1)) return call('log1p', is(a, 1) ? b : a);
    }
    return null;
  }
  function exponential(t: any) {
    const terms = linear([{ c: 1, x: t }], same);
    let out = one;
    const rest = [];
    for (const f of terms) {
      const u = f.x.args?.[0];
      if (f.x.op === 'softplus' && f.c < 0) out = times(out, power(call('invlogit', neg(u)), -f.c));
      else if (f.x.op === 'log1p' && f.c < 0) out = times(out, power(call('add', one, u), f.c));
      else rest.push(f);
    }
    return is(out, 1) ? exponent(t) : times(exponent(combine(rest)), out);
  }
  function arithmetic(n: any, rational = false): any {
    const [x, y] = n.args;
    if (n.op === 'add' || n.op === 'sub' || (n.op === 'neg' && x.op !== 'mul')) return addition(n);
    if (n.op === 'pow' && x.op === 'exp')
      return exponential(number(y) ? scale(y.value, x.args[0]) : times(y, x.args[0]));
    const p = product(n, same);
    if (!p.c || !Number.isFinite(p.c)) return n;
    // Keep a denominator intact while comparing numerator factors.
    const denominators = p.factors.filter((f) => f.c < 0 && (f.x.op === 'add' || f.x.op === 'sub'));
    for (const d of denominators) {
      if (!Number.isInteger(d.c)) continue;
      const root = squareRoot(d.x);
      if (root) { d.x = root; d.c *= 2; }
    }
    // Keep an explicit denominator for the singularity analysis. For
    // a rational function every factor with negative degree is a pole
    // candidate, including one hidden inside an outer power.
    if (rational) {
      if (!p.factors.some(f => f.c < 0)) return n;
      const top = material({...p,factors:p.factors.filter(f => f.c >= 0)});
      const bottom = material({c:1,exp:zero,factors:p.factors.filter(f => f.c<0).map(f=>({...f,c:-f.c}))});
      return call('divide',top,bottom);
    }
    if (denominators.length === 1) {
      const ratio = divide(p, denominators[0]);
      if (ratio) return ratio;
    }
    if (denominators.length > 1) {
      let out = exponent(p.exp);
      for (const f of p.factors) {
        const q = f.c < 0 && quotient({ c: 1, exp: zero, factors: [f] }, f);
        out = times(out, q || power(f.x, f.c));
      }
      return scale(p.c, out);
    }
    if (!p.factors.length && p.exp.op === 'neg' && p.exp.args[0].op === 'softplus')
      return scale(p.c, exponential(p.exp));
    if (p.factors.length === 1 && p.factors[0].c === 1) {
      const t = p.factors[0].x;
      if (t.op === 'sub' && (is(t.args[0], 1) || is(t.args[1], 1))) {
        const [u, v] = p.c < 0 ? [t.args[1], t.args[0]] : t.args;
        if (is(u, 1) && v.op === 'exp') return scale(Math.abs(p.c), times(exponent(p.exp), call('sub', one, v)));
        if (u.op === 'exp' && is(v, 1) && !is(p.exp, 0)) {
          const arg = u.args[0];
          const shift =
            p.exp.op === 'mul' && p.exp.args[0].op === 'neg'
              ? diff(arg, times(p.exp.args[0].args[0], p.exp.args[1]))
              : sum(p.exp, arg);
          return scale(Math.abs(p.c), times(exponent(shift), call('sub', one, exponent(neg(arg)))));
        }
      }
      if (gate(t) && t.op === 'invlogit' && is(sum(t.args[0], p.exp), 0)) return scale(p.c, call('invlogit', p.exp));
      if (t.op === 'sub' && p.c < 0 && is(p.exp, 0)) return scale(-p.c, neg(t));
    }
    return material(p);
  }
  function reduce(n: any): any {
    if (!n || typeof n !== 'object') return n;
    if (n.kind === 'ref' && n.name === param) varies.add(n);
    let relevant = false,
      depends = varies.has(n);
    forEachIRChild(n, (v: any) => {
      if (active.has(v)) relevant = true;
      if (varies.has(v)) depends = true;
    });
    const [x, y] = n.args ?? [];
    let r = n;
    if (n.op === 'get_field' && x.op === 'record' && y.kind === 'lit')
      r = x.fields.find((f: any) => f.name === y.value)?.value ?? n;
    else if (n.op === 'pow' && is(y, 0)) r = one;
    else if (n.op === 'neg' && number(x)) r = lit(-x.value);
    else if (n.op === 'tanh') r = call('sub', scale(2, call('invlogit', scale(2, x))), one);
    else if (n.op === 'log' || n.op === 'log1p') r = logarithm(n.op === 'log' ? x : call('add', one, x)) ?? n;
    else if (n.op === 'exp') r = exponential(x);
    else if (n.op === 'expm1') r = addition(call('sub', exponential(x), one));
    else if (n.op === 'cosh') r = scale(0.5, call('add', exponent(x), exponent(neg(x))));
    else if (n.op === 'sqrt' && x.op === 'pow' && gate(x.args[0]) && number(x.args[1]))
      r = power(x.args[0], 0.5 * x.args[1].value);
    else if (relevant && ['add', 'sub', 'mul', 'divide', 'neg', 'pow'].includes(n.op)) r = arithmetic(n);
    else if ((n.op === 'divide' && varies.has(y)) ||
             (n.op === 'pow' && x.op === 'divide' && Number.isInteger(y.value)) ||
             (n.op === 'mul' && (x.op === 'divide' || y.op === 'divide'))) r = arithmetic(n,true);
    else if (n.op === 'pow' && is(y, 1)) r = x;
    else if (n.op === 'sub' && is(x, 1) && y.op === 'divide') r = addition(n);
    if (depends) varies.add(r);
    if (
      relevant ||
      ['exp', 'invlogit', 'invprobit', 'softplus', 'tanh', 'expm1', 'log', 'log1p', 'cosh'].includes(n.op)
    )
      active.add(r);
    return r;
  }
  const result = mapIR(tree, reduce);
  const guard = conditions.reduce((a, b) => (a ? call('land', a, b) : b), null);
  return guard ? { ...call('ifelse', guard, result, tree), weightGuard: true } : result;
}
module.exports = { canonicalWeight, foldLogProbability };
