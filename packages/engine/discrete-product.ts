'use strict';

// §06 reweighting retains the base reference. §08 discrete kernels therefore
// normalize by a support sum. Tail bounds below bound every remaining adjacent
// ratio, not just the last term. An anchor changes cost, never the answer.
const { builtinLogdensityof } = require('./density-prims.ts');

type Factor = { kernel: string; input: Record<string, any> };
type Support = {
  lo: number; hi: number;
  right?: (k: number) => number;
  left?: (k: number) => number;
};
const LOG_TOL = Math.log(1e-14);
const MAX_TERMS = 1000000;

function logadd(a: number, b: number): number {
  if (a === Infinity || b === Infinity) return Infinity;
  if (a === -Infinity) return b;
  if (b === -Infinity) return a;
  const hi = Math.max(a, b);
  return hi + Math.log1p(Math.exp(Math.min(a, b) - hi));
}

// Finite supports include degenerate parameter endpoints. Infinite supports
// carry log bounds for forward and reverse ratios over their entire tails.
function support(f: Factor): Support {
  const p = f.input;
  const check = (valid: boolean): void => {
    if (!valid) throw new Error('normalize density: invalid ' + f.kernel + ' parameters');
  };
  switch (f.kernel) {
    case 'Bernoulli':
      check(p.p >= 0 && p.p <= 1);
      return { lo: p.p === 1 ? 1 : 0, hi: p.p === 0 ? 0 : 1 };
    case 'Binomial':
      check(Number.isSafeInteger(p.n) && p.n > 0 && p.p >= 0 && p.p <= 1);
      return { lo: p.p === 1 ? p.n : 0, hi: p.p === 0 ? 0 : p.n };
    case 'Categorical':
    case 'Categorical0': {
      check(p.p.length > 0 && p.p.every((v: number) => v >= 0 && v <= 1)
        && Math.abs(p.p.reduce((s: number, v: number) => s + v, 0) - 1) <= 1e-12);
      const start = f.kernel === 'Categorical' ? 1 : 0;
      return { lo: start, hi: start + p.p.length - 1 };
    }
    case 'Poisson':
      check(p.rate >= 0);
      if (p.rate === 0) return { lo: 0, hi: 0 };
      return { lo: 0, hi: Infinity,
        right: k => Math.log(p.rate) - Math.log(k + 1),
        left: k => Math.log(k) - Math.log(p.rate) };
    case 'Geometric': {
      check(p.p > 0 && p.p <= 1);
      if (p.p === 1) return { lo: 0, hi: 0 };
      const q = Math.log1p(-p.p);
      return { lo: 0, hi: Infinity, right: () => q, left: () => -q };
    }
    case 'NegativeBinomial':
    case 'NegativeBinomial2': {
      const r = f.kernel === 'NegativeBinomial' ? p.alpha : p.psi;
      check(r > 0 && (f.kernel === 'NegativeBinomial' ? p.beta > 0 : p.mu > 0));
      const q = f.kernel === 'NegativeBinomial' ? -Math.log1p(p.beta) : -Math.log1p(p.psi / p.mu);
      return { lo: 0, hi: Infinity,
        right: k => q + Math.max(0, Math.log1p((r - 1) / (k + 1))),
        left: k => -q + Math.max(-Math.log(r), -Math.log1p((r - 1) / k)) };
    }
    // A continuous density may be a weight on a counting base. Normal ratios
    // decrease monotonically, so their boundary values bound the whole tail.
    case 'Normal':
      check(p.sigma > 0);
      return { lo: 0, hi: Infinity,
      right: k => (p.mu - k - 0.5) / (p.sigma * p.sigma),
      left: k => (k - p.mu - 0.5) / (p.sigma * p.sigma) };
    default: return { lo: 0, hi: Infinity };
  }
}

/** §06. Retain the occupied integer endpoints, including closed cuts and
 * degenerate parameter values. Restriction leaves scalar factors intact. */
function discreteInterval(ir: any, fixedValues?: any) {
  const { DISCRETE_DISTRIBUTIONS, scalarSetBounds, parseSetIR, resolveConstant } = require('./ir-shared.ts');
  let lo = 0, hi = Infinity, logFactor = 0;
  while (ir?.op === 'truncate' || ir?.op === 'weighted' || ir?.op === 'logweighted') {
    if (ir.op !== 'truncate') {
      const shift = require('./normalize-mass.ts').fixedLogFactor(ir, fixedValues);
      if (shift == null) return null;
      logFactor += shift;
      ir = ir.args[1];
      continue;
    }
    const bounds = scalarSetBounds(parseSetIR(ir.args[1], null, fixedValues));
    if (!bounds) return null;
    const { below, upTo } = require('./forward-cdf.ts').discreteSetEnds(bounds);
    lo = Math.max(lo, below + 1);
    hi = Math.min(hi, upTo);
    ir = ir.args[0];
  }
  if (!DISCRETE_DISTRIBUTIONS.has(ir?.op)) return null;
  const bound = require('./leaf-params.ts').leafParamIRs(ir);
  if (!bound) return null;
  if (ir.op === 'Categorical' || ir.op === 'Categorical0') {
    const probabilities = bound.paramIRs[0];
    const env: Record<string, any> = {};
    for (const name of require('./ir-shared.ts').collectSelfRefs(probabilities)) {
      if (!fixedValues?.has(name)) return null;
      env[name] = fixedValues.get(name);
    }
    let value;
    try { value = require('./sampler.ts').evaluateExpr(probabilities, env); }
    catch { return null; }
    const p = value?.data ?? value;
    if (!p?.length) return null;
    const span = support({ kernel: ir.op, input: { p } });
    lo = Math.max(lo, span.lo);
    hi = Math.min(hi, span.hi);
    // Interior holes are skipped by the PMF sum. Endpoint sign checks
    // need the first and last atoms with positive probability.
    while (lo <= hi && p[lo - span.lo] === 0) lo++;
    while (hi >= lo && p[hi - span.lo] === 0) hi--;
    return { kernel: ir.op, input: { p }, lo, hi, logFactor };
  }
  const input: Record<string, number> = {};
  for (const [i, name] of bound.entry.params.entries()) {
    const x = resolveConstant(bound.paramIRs[i], new Map(), new Set(), fixedValues);
    if (!Number.isFinite(x)) return null;
    input[name] = x;
  }
  const span = support({ kernel: ir.op, input });
  return { kernel: ir.op, input, lo: Math.max(lo, span.lo), hi: Math.min(hi, span.hi), logFactor };
}

// Certify nonnegative increasing weights whose ratio between positive
// integers is bounded by that of k^degree. Products add their degrees.
function positiveDegree(body: any, param: string): number | null {
  if (body?.kind === 'ref' && body.name === param) return 1;
  if (body?.kind === 'lit' && body.value >= 0 && Number.isFinite(body.value)) {
    return body.value === 0 ? -Infinity : 0;
  }
  if (body?.op === 'sqrt') {
    const d = positiveDegree(body.args[0], param);
    return d == null ? null : d / 2;
  }
  if (body?.op === 'log' || body?.op === 'log1p') {
    const line = require('./weight-breakpoints.ts').fixedAffine(body.args[0], param);
    // Concavity and f(0) >= 0 give f(k+1)/f(k) <= (k+1)/k.
    return line?.scale > 0 && line.shift >= (body.op === 'log' ? 1 : 0) ? 1 : null;
  }
  if (!['pow', 'mul', 'add', 'min', 'max'].includes(body?.op) || body.args?.length !== 2) return null;
  const [a, b] = body.args;
  const x = positiveDegree(a, param);
  if (x == null) return null;
  if (body.op === 'pow') {
    if (b.kind !== 'lit' || !(b.value >= 0) || !Number.isFinite(b.value)) return null;
    return b.value === 0 ? 0 : b.value * x;
  }
  const y = positiveDegree(b, param);
  if (y == null) return null;
  if (body.op === 'min' && (x === -Infinity || y === -Infinity)) return -Infinity;
  return body.op === 'mul' ? x + y : Math.max(x, y);
}

// A zero or oscillation defeats a ratio bound on the weight itself.
// For k >= 1 certify 0 <= w(k) <= scale * k^degree instead.
function countEnvelope(body: any, param: string): { scale: number; degree: number } | null {
  const { fixedAffine, affineWave } = require('./weight-breakpoints.ts');
  const [a, b] = body.args ?? [];
  const line = fixedAffine(body, param);
  if (line && line.scale >= 0 && line.shift >= 0) {
    return { scale: line.scale + line.shift, degree: line.scale ? 1 : 0 };
  }
  if (body.op === 'ifelse' && (b.kind !== 'lit' || body.args[2].kind !== 'lit')
      && ['gt', 'ge', 'lt', 'le', 'equal', 'unequal'].includes(a.op)
      && fixedAffine(op('sub', a.args[0], a.args[1]), param)) {
    const yes = countEnvelope(b, param), no = countEnvelope(body.args[2], param);
    if (yes && no) return { scale: Math.max(yes.scale, no.scale), degree: Math.max(yes.degree, no.degree) };
  }
  if (body.op === 'add' || body.op === 'mul' || body.op === 'sub') {
    const x = countEnvelope(a, param), y = countEnvelope(b, param);
    if (x && y) {
      if (body.op === 'mul') return { scale: x.scale*y.scale, degree: x.degree+y.degree };
      if (body.op === 'add') return { scale: x.scale+y.scale, degree: Math.max(x.degree,y.degree) };
      if (a.kind === 'lit' && !y.degree && a.value >= y.scale) return x;
    }
  }
  if (body.op === 'max' && b.kind === 'lit' && b.value >= 0) {
    const f = fixedAffine(a, param);
    if (f) return { scale: Math.max(f.shift, b.value) + Math.max(f.scale, 0), degree: 1 };
  }
  if (body.op === 'pow' && b.kind === 'lit' && b.value > 0) {
    if (b.value % 2 === 0) {
      const bound = countEnvelope({ op: 'abs', args: [a] }, param);
      if (bound) return { scale: bound.scale ** b.value, degree: bound.degree * b.value };
    }
    const inner = countEnvelope(a, param);
    return inner && { scale: inner.scale ** b.value, degree: inner.degree * b.value };
  }
  // A positive constant term bounds the reciprocal of a positive sum.
  // For an even power of a line the nearest lattice sites give its minimum.
  if (body.op === 'divide') {
    const numerator = countEnvelope(a, param);
    if (!numerator) return null;
    let lower = 0;
    if (b.op === 'add' && b.args.every((t: any) => countEnvelope(t, param)
        || t.op === 'exp' && fixedAffine(t.args[0], param))) {
      lower = Math.max(...b.args.map((t: any) => t.kind === 'lit' ? t.value : 0));
    } else if (b.op === 'pow' && b.args[1].kind === 'lit' && b.args[1].value > 0 && b.args[1].value % 2 === 0) {
      const f = fixedAffine(b.args[0], param);
      if (f?.scale) {
        const k = Math.max(0, -f.shift/f.scale);
        const evalAt = (i: number) => require('./weight-breakpoints.ts').decimalWeight(b, param, i) ?? 0;
        if (Number.isSafeInteger(Math.ceil(k))) lower = Math.min(evalAt(Math.floor(k)), evalAt(Math.ceil(k)));
      }
    }
    if (lower > 0 && Number.isFinite(lower)) return { ...numerator, scale: numerator.scale/lower };
  }
  if (body.op === 'invlogit' && fixedAffine(a, param)) return { scale: 1, degree: 0 };
  if (body.op === 'tanh' && countEnvelope(a, param)) return { scale: 1, degree: 0 };
  if (['abs', 'exp'].includes(body.op) && ['sin', 'cos'].includes(a.op) && fixedAffine(a.args[0], param)) {
    return { scale: body.op === 'abs' ? 1 : Math.E, degree: 0 };
  }
  if (body.op === 'exp') {
    const u = a.op === 'divide' && a.args[1].kind === 'lit' && a.args[1].value > 0 ? a.args[0] : a;
    if (u.op === 'neg' && countEnvelope(u.args[0], param)) return { scale: 1, degree: 0 };
  }
  if (['floor', 'ceil', 'round', 'abs'].includes(body.op)) {
    const f = fixedAffine(a, param);
    if (!f || body.op !== 'abs' && (f.scale < 0 || f.shift < 0)) return null;
    return { scale: Math.abs(f.shift) + Math.abs(f.scale) + Number(body.op === 'ceil' || body.op === 'round'), degree: 1 };
  }
  const wave = affineWave(body, param);
  return wave && wave.minimum >= 0
    ? { scale: wave.factor.shift + Math.abs(wave.factor.scale), degree: 0 } : null;
}

function numericCoefficients(expr: any, param: string): number[] | null {
  const { polynomialCoefficients, decimalWeight } = require('./weight-breakpoints.ts');
  const c = polynomialCoefficients(expr, param)?.map((v: any) => decimalWeight(v, param, 0));
  if (!c?.every(Number.isFinite)) return null;
  while (c.length > 1 && c[c.length - 1] === 0) c.pop();
  return c;
}

const lit = (value: number) => ({ kind: 'lit', value });
const op = (op: string, a: any, b: any) => ({ kind: 'call', op, args: [a, b] });

// At exact cancellation of the geometric decay the summand, up to a
// constant, is binom(k+r-1,r-1)/P(k)^s. For integral r the binomial is
// polynomial too. Sum the prefix directly and expand the tail in 1/k.
function cancelledPowerSum(r: number, logSuccess: number, lo: number, denominator: any, param: string): number | null {
  const pow = denominator.op === 'pow';
  const s = pow ? denominator.args[1].value : 1;
  const c = numericCoefficients(pow ? denominator.args[0] : denominator, param);
  if (!(r > 0) || !Number.isFinite(s) || !c || !Number.isSafeInteger(lo)) return null;
  const d = c.length - 1;
  if (!(c[d] > 0) || !(lo || c[0])) return null;
  if (c.some(a => a < 0) && !(d === 1 && c[0] + c[1]*lo > 0)) return null;
  // Keep the distance to the harmonic boundary accurate even for
  // exponents just above one, where the integral grows like 1/gap.
  const gap = require('./weight-breakpoints.ts').decimalWeight(
    op('sub', op('mul', lit(d), lit(s)), lit(r)), param, 0);
  if (gap == null) return null;
  if (gap <= 0) throw new Error('weighted: infinite count mass');
  const gammaln = require('@stdlib/math-base-special-gammaln');
  if (r === 1 && d === 1 && Number.isSafeInteger(s)) {
    // Hurwitz zeta via polygamma also covers arbitrarily large shifts.
    const psi = require('@stdlib/math-base-special-polygamma')(s - 1, lo + c[0] / c[1]);
    if (Number.isFinite(psi) && psi !== 0) {
      return logSuccess + Math.log(Math.abs(psi)) - gammaln(s) - s*Math.log(c[1]);
    }
  }

  // u = start/k. Bound the ratio of successive binomial-series terms
  // uniformly by 1/16, so the omitted terms after order 12 are < 3e-16.
  let start = Math.max(lo, Math.ceil(r*r), Math.ceil(32 * (d*(s+12) + 1)));
  const h = [0];
  for (;;) {
    if (start > MAX_TERMS) return null;
    for (let j = 1; j <= d; j++) h[j] = c[d-j] / c[d] / start**j;
    if (h.reduce((a,b) => a+Math.abs(b)) * Math.max(1, s) <= 1/16) break;
    start *= 2;
  }
  let logBinomial = lo ? gammaln(lo+r) - gammaln(lo+1) - gammaln(r) : 0;
  const prefix = finiteSum(lo, start - 1, k => {
    const value = logBinomial - s*Math.log(c.reduceRight((a,b) => a*k + b));
    logBinomial += Math.log1p((r-1)/(k+1));
    return value;
  });

  // Euler–Maclaurin for sum_{k>=start} (start/k)^p. The next term
  // bounds the remainder for inverse powers, and p/start <= 1/32.
  const powerSum = (i: number) => {
    const p = 1 + gap + i;
    const pair = (j: number) => (p+j)*(p+j+1)/(start*start);
    return start/(gap+i) + 0.5 + p/start * (1/12 + pair(1) * (-1/720
      + pair(3) * (1/30240 + pair(5) * (-1/1209600 + pair(7)/47900160))));
  };
  const multiply = (a: number[], b: number[]) => {
    const product = new Array(a.length + b.length - 1).fill(0);
    for (let i = 0; i < a.length; i++) {
      for (let j = 0; j < b.length; j++) product[i+j] += a[i]*b[j];
    }
    return product;
  };
  let coefficients = [1], tail = 0;
  // B(k+1)/B(k) = (k+r)/(k+1). For fractional shape,
  // B(k) ~ k^(r-1)/Gamma(r) sum a_i (start/k)^i. Matching powers
  // of 1/k in the recurrence gives n*a_n from earlier coefficients.
  if (Number.isInteger(r)) {
    for (let j = 1; j < r; j++) coefficients = multiply(coefficients, [1, j/start]);
  } else {
    for (let n = 1; n <= 12; n++) {
      let total = 0;
      for (let i = 0; i < n; i++) {
        let term = coefficients[i] * (r-i);
        for (let j = 1; j <= n-i; j++) term *= (r-i-j)/((j+1)*start);
        total += term;
      }
      coefficients.push(total/n);
    }
  }
  for (let n = 0; n <= 12; n++) {
    tail += coefficients.reduce((sum, a, i) => sum + a*powerSum(i), 0);
    coefficients = multiply(coefficients, h).map(a => -a*((s+n)/(n+1)));
  }
  const logTail = Math.log(tail) - (1+gap)*Math.log(start) - s*Math.log(c[d]) - gammaln(r);
  return r*logSuccess + logadd(prefix, logTail);
}

function weightedCountLogMass(base: Factor & Support, logWeight: (k: number, expr?: any) => number,
  { body, param, log, visit }: {
    body: any; param: string; log: boolean; visit?: (k: number, logMass: number) => void;
  }) {
  const { kernel, input: p, lo, hi } = base;
  const { fixedAffine, decimalWeight } = require('./weight-breakpoints.ts');
  if (hi < lo) return -Infinity;
  const term = (k: number) => {
    const lp = builtinLogdensityof(kernel, p, k);
    const value = lp === -Infinity ? lp : lp + logWeight(k);
    visit?.(k, value);
    return value;
  };
  if (hi !== Infinity) return finiteSum(lo, hi, term);
  const affine = !log && lo === 0 && !visit && fixedAffine(body, param);
  if (affine && affine.scale >= 0 && affine.shift >= 0) {
    const mean = kernel === 'Poisson' ? p.rate : kernel === 'Geometric' ? (1 - p.p) / p.p
      : kernel === 'NegativeBinomial' ? p.alpha / p.beta : p.mu;
    return logWeight(mean);
  }
  const bounds = support(base);
  if (!bounds.left || !bounds.right) return null;
  // (k+1)^(k+1) / k^k cancels the Poisson factorial ratio.
  // (1+1/k)^k < e and the boundary terms are asymptotic to C/sqrt(k).
  const selfPower = (expr: any): { scale: number; shift: number } | null => {
    const identity = (n: any) => {
      const f = fixedAffine(n, param);
      return f?.scale === 1 && f.shift === 0;
    };
    if (expr.op === 'pow' && expr.args.every(identity)) return { scale: 1, shift: 0 };
    // exp(k log(max(k,c))) equals k^k for 0 < c <= 1 on nonnegative integers.
    if (expr.op === 'exp' && expr.args[0].op === 'mul') {
      const [x,y] = expr.args[0].args;
      const log = identity(x) ? y : identity(y) ? x : null;
      const base = log?.op === 'log' && log.args[0];
      if (base?.op === 'max' && base.args.some(identity)
          && base.args.some((v: any) => v.kind === 'lit' && v.value > 0 && v.value <= 1)) return { scale: 1, shift: 0 };
    }
    if (expr.op !== 'add' && expr.op !== 'mul') return null;
    const [a,b] = expr.args;
    const c = a.kind === 'lit' ? a : b;
    if (c.kind !== 'lit' || !(c.value >= 0)) return null;
    const f = selfPower(c === a ? b : a);
    if (!f) return null;
    return expr.op === 'mul' ? { scale: f.scale*c.value, shift: f.shift*c.value }
      : { scale: f.scale, shift: f.shift+c.value };
  };
  const divisor = !log && body.op === 'divide' ? body.args[1] : null;
  const self = !log && selfPower(divisor ? body.args[0] : body);
  if (self && self.scale > 0) {
    const ratio = Math.log(p.rate) + 1;
    if (divisor && (positiveDegree(divisor, param) == null || !(decimalWeight(divisor, param, lo) > 0)
        || kernel !== 'Poisson' || ratio >= 0)) return null;
    if (kernel !== 'Poisson' || ratio >= 0) throw new Error('weighted: infinite count mass');
    const evaluate = logWeight;
    logWeight = k => logadd(Math.log(self.shift), Math.log(self.scale) + (k === 0 ? 0 : k * Math.log(k)))
      - (divisor ? evaluate(k, divisor) : 0);
    return sumTails(lo, lo, term, [{ lo, hi, right: () => ratio }]);
  }
  // A sum of exponentials has adjacent ratio bounded by the largest
  // component ratio. Use the same estimate for unbounded arguments.
  if (!log && body.op === 'add' && body.args.every((t: any) => t.op === 'exp')) {
    const [a, b] = body.args.map((t: any) => fixedAffine(t.args[0], param));
    if (a && b) {
      const slope = Math.max(a.scale, b.scale);
      if (bounds.right(Infinity) + slope >= 0) throw new Error('weighted: infinite count mass');
      logWeight = k => logadd(a.scale*k + a.shift, b.scale*k + b.shift);
      return sumTails(lo, lo, term, [{ lo, hi, right: k => bounds.right!(k) + slope }]);
    }
  }
  if (!log && body.op === 'cosh') {
    const f = fixedAffine(body.args[0], param);
    if (f) {
      // cosh(t+s) / cosh(t) <= exp(|s|).
      const slope = Math.abs(f.scale);
      if (bounds.right(Infinity) + slope >= 0) throw new Error('weighted: infinite count mass');
      logWeight = k => logadd(f.scale*k + f.shift, -f.scale*k - f.shift) - Math.LN2;
      return sumTails(lo, lo, term, [{ lo, hi, right: k => bounds.right!(k) + slope }]);
    }
  }
  // Factor out an exponential tilt. Evaluate it in log space even when
  // its value alone overflows at a count with non-negligible mass.
  const inverse = !log && body.op === 'pow' && body.args[1].kind === 'lit' && body.args[1].value < 0;
  const denominator = inverse ? op('pow', body.args[0], lit(-body.args[1].value))
    : divisor && !countEnvelope(body, param) ? divisor : null;
  const numerator = inverse ? lit(1) : denominator ? body.args[0] : body;
  const exponential = (n: any) => n?.op === 'exp'
    || n?.op === 'pow' && n.args[0].kind === 'lit' && n.args[0].value > 0;
  let residual = numerator, tilt = null;
  if (log || exponential(numerator) && !countEnvelope(numerator, param)) {
    tilt = numerator;
    residual = null;
  } else if (numerator.op === 'mul' && numerator.args.some(exponential)) {
    const index = numerator.args.findIndex(exponential);
    tilt = numerator.args[index];
    residual = numerator.args[1 - index];
  }
  let slope = 0, shift = 0, quadratic = 0;
  const power = !log && tilt?.op === 'pow';
  if (tilt) {
    const exponent = log ? tilt : tilt.args[power ? 1 : 0];
    const scale = power ? Math.log(tilt.args[0].value) : 1;
    const line = fixedAffine(exponent, param);
    const c = line ? [line.shift, line.scale] : numericCoefficients(exponent, param);
    if (!c || c.length > 3) return null;
    shift = c[0] * scale;
    slope = (c[1] ?? 0) * scale;
    quadratic = (c[2] ?? 0) * scale;
    const evaluate = logWeight;
    logWeight = k => shift + k * (slope + quadratic * k)
      + (residual ? evaluate(k, residual) : 0) - (denominator ? evaluate(k, denominator) : 0);
  }
  if (denominator) {
    if (kernel !== 'Poisson' && power && !residual && tilt.args[1].kind === 'ref'
        && tilt.args[1].name === param) {
      // Compare the geometric ratio with one before taking logarithms.
      // Near cancellation a rounded log difference can have the wrong sign.
      const b = tilt.args[0];
      const difference = kernel === 'Geometric'
        ? op('sub', op('mul', b, op('sub', lit(1), lit(p.p))), lit(1))
        : kernel === 'NegativeBinomial' ? op('sub', op('sub', b, lit(1)), lit(p.beta))
        : op('sub', op('mul', op('sub', b, lit(1)), lit(p.mu)), lit(p.psi));
      if (decimalWeight(difference, param, 0) === 0) {
        const r = kernel === 'Geometric' ? 1 : (p.alpha ?? p.psi);
        const logSuccess = kernel === 'Geometric' ? Math.log(p.p) : Math.log(p.beta ?? p.psi / p.mu) - Math.log(b.value);
        return cancelledPowerSum(r, logSuccess, lo, denominator, param);
      }
    }
    // A positive increasing denominator cannot increase a forward ratio.
    if (positiveDegree(denominator, param) == null || !(decimalWeight(denominator, param, lo) > 0)) return null;
  }
  let degree = residual ? positiveDegree(residual, param) : 0;
  let radius = 0;
  const envelope = degree == null && countEnvelope(residual, param);
  if (envelope) {
    if (!Number.isFinite(envelope.scale) || !(envelope.scale > 0)) return null;
    degree = envelope.degree;
  } else if (residual?.op === 'ifelse') {
    const [condition, a, b] = residual.args;
    if (!['gt', 'ge', 'lt', 'le', 'equal', 'unequal'].includes(condition.op)
        || a.kind !== 'lit' || b.kind !== 'lit') return null;
    const line = fixedAffine({ kind: 'call', op: 'sub', args: condition.args }, param);
    if (!line?.scale) return null;
    radius = Math.max(0, -line.shift / line.scale);
    degree = 0;
  } else if (degree == null) {
    const abs = residual.op === 'abs';
    const c = numericCoefficients(abs ? residual.args[0] : residual, param);
    if (!c) return null;
    degree = c.length - 1;
    const leading = c[c.length - 1];
    if (leading === 0) return -Infinity;
    if (!abs && leading < 0) throw new Error('weighted: negative weight in count tail');
    // Beyond Cauchy's root bound every factor |k-root| increases,
    // with adjacent ratio at most 1 + 1/(k-radius). Check every atom
    // before then, including negative values and interior zeros.
    for (let i = 0; i < degree; i++) radius = Math.max(radius, 1 + Math.abs(c[i] / leading));
  }
  if (degree === -Infinity) return -Infinity;
  if (degree == null || !Number.isFinite(degree)) return null;
  const start = Math.max(lo, Math.floor(radius) + 1);
  const prefix = finiteSum(lo, start - 1, term);
  if (!envelope && residual?.op === 'ifelse' && logWeight(start) === -Infinity) return prefix;
  if (quadratic > 0) throw new Error('weighted: infinite count mass');
  if (quadratic === 0 && bounds.right(Infinity) + slope >= 0) {
    if (denominator || envelope) return null;
    throw new Error('weighted: infinite count mass');
  }
  const right = (k: number) => bounds.right!(k) + slope + quadratic * (2 * k + 1)
    + degree * Math.log1p(1 / (k - radius));
  const left = (k: number) => bounds.left!(k) - slope;
  const anchor = !quadratic && kernel === 'Poisson'
    ? Math.max(start, Math.floor(p.rate * Math.exp(slope))) : start;
  // To the left of the mode an increasing denominator can only be
  // replaced by its lower bound. On the right keep its tighter value.
  const logMin = denominator ? Math.log(decimalWeight(denominator, param, lo)) : 0;
  const ceiling = (k: number, side: 'left' | 'right', t: number) => {
    if (envelope) return builtinLogdensityof(kernel, p, k) + shift + k * (slope + quadratic*k)
      + Math.log(envelope.scale) + degree * Math.log(k) - logMin;
    if (!denominator || side === 'right') return t;
    return t + Math.log(decimalWeight(denominator, param, k) ?? Infinity) - logMin;
  };
  return sumTails(start, anchor, term, [{ lo: start, hi, left, right }], ceiling, LOG_TOL, prefix);
}

function finiteSum(lo: number, hi: number, logterm: (k: number) => number) {
  if (!Number.isSafeInteger(lo) || !Number.isSafeInteger(hi) || hi - lo >= MAX_TERMS) {
    throw new Error('normalize density: discrete support sum exceeds the work limit');
  }
  let sum = -Infinity;
  for (let k = lo; k <= hi; k++) sum = logadd(sum, logterm(k));
  return sum;
}

/** Log of the counting-reference product mass, with omitted tail mass ≤1e-14
 * of the sum. This certificate does not bound floating-point primitive error.
 * Finite intersections sum exactly. Infinite sums use two geometric bounds.
 * A zero product is valid for totalmass, undefined for normalization.
 */
function discreteProductLogZ(factors: Factor[], allowZero = false,
  visit?: (k: number, logMass: number) => void, logTolerance = LOG_TOL): number {
  const supports = factors.map(f => ({ ...support(f), ...f }));
  const lo = Math.max(...supports.map(s => s.lo));
  const hi = Math.min(...supports.map(s => s.hi));
  const logterm = (k: number): number => {
    let sum = 0;
    for (const f of factors) {
      const lp = builtinLogdensityof(f.kernel, f.input, k);
      // A null atom stays null even if another density is infinite there.
      if (lp === -Infinity) return -Infinity;
      sum += lp;
    }
    visit?.(k, sum);
    return sum;
  };
  const finish = (sum: number): number => {
    if (allowZero && sum === -Infinity) return sum;
    if (!Number.isFinite(sum)) throw new Error('normalize density: product mass is zero or infinite');
    return sum;
  };
  if (!Number.isSafeInteger(lo) || (hi !== Infinity && !Number.isSafeInteger(hi))) {
    throw new Error('normalize density: discrete support exceeds safe integer indexing');
  }
  if (hi < lo) return finish(-Infinity);
  if (hi !== Infinity) return finish(finiteSum(lo, hi, logterm));
  if (supports.some(s => !s.right || !s.left)) {
    throw new Error('normalize density: this infinite-support product has no implemented tail bound');
  }
  // For a Poisson product the mode is near the geometric mean of its rates.
  // Else start at zero. No unimodality assumption enters either certificate.
  const anchor = factors.every(f => f.kernel === 'Poisson')
    ? Math.max(lo, Math.floor(Math.exp(factors.reduce((s, f) => s + Math.log(f.input.rate), 0) / factors.length)))
    : lo;
  return finish(sumTails(lo, anchor, logterm, supports, undefined, logTolerance));
}

function sumTails(lo: number, anchor: number, logterm: (k: number) => number, supports: Support[],
    ceiling?: (k: number, side: 'left' | 'right', term: number) => number, logTolerance = LOG_TOL, prefix = -Infinity) {
  if (!Number.isSafeInteger(anchor)) throw new Error('normalize density: product mode exceeds safe integer indexing');
  let a = anchor, b = anchor;
  let ta = logterm(a), tb = ta, sum = logadd(prefix, ta);
  const tail = (term: number, k: number, side: 'left' | 'right'): number => {
    const ratio = supports.reduce((s, bounds) => s + bounds[side]!(k), 0);
    if (ceiling) term = ceiling(k, side, term);
    return ratio < 0 ? term + ratio - Math.log(-Math.expm1(ratio)) : Infinity;
  };
  for (let count = 1; count < MAX_TERMS; count++) {
    const left = a === lo ? -Infinity : tail(ta, a, 'left');
    const right = tail(tb, b, 'right');
    if (Number.isFinite(sum) && logadd(left, right) <= sum + logTolerance) return sum;
    if (left > right) { a--; ta = logterm(a); sum = logadd(sum, ta); }
    else {
      if (!Number.isSafeInteger(b + 1)) break;
      b++; tb = logterm(b); sum = logadd(sum, tb);
    }
  }
  throw new Error('normalize density: discrete product tail did not converge within the work limit');
}

module.exports = { MAX_TERMS, LOG_TOL, support, logadd, discreteProductLogZ, discreteInterval, weightedCountLogMass, positiveDegree };
