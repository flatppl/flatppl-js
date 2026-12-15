'use strict';

// Regularized gamma P/Q, DLMF 8.7.1, 8.9.2 and 8.12.3–10. The central
// prefactor uses Stirling's remainder instead of subtracting two O(a log a)
// values. Temme's uniform expansion handles shapes too large for a series.
const V = require('./value.ts');
const logGamma = (a: number) => require('./value-ops.ts').loggammaElem(V.scalar(a)).data[0];
const erfcx = require('@stdlib/math-base-special-erfcx');

/** log(1-exp(x)) for x <= 0, retaining either small complementary tail. */
function log1mexp(x: number): number {
  return x < -Math.LN2 ? Math.log1p(-Math.exp(x)) : Math.log(-Math.expm1(x));
}

function log1pmx(x: number): number {
  if (Math.abs(x) >= 0.125) return Math.log1p(x) - x;
  let term = -x * x, sum = term / 2;
  for (let n = 3; n < 64; n++) {
    term *= -x;
    const add = term / n; sum += add;
    if (Math.abs(add) <= Number.EPSILON * Math.abs(sum)) break;
  }
  return sum;
}

function prefactor(a: number, x: number): number {
  if (a < 8) return a * Math.log(x) - x - logGamma(a);
  const delta = (x - a) / a;
  // Far below the mean delta can round to -1 while x is still positive.
  // Direct log ratios retain that lower tail; log1pmx handles cancellation
  // near the mean where the two O(a) terms nearly cancel.
  const exponent = Math.abs(delta) < 0.5 ? a * log1pmx(delta)
    : a * (Math.log(x) - Math.log(a)) + a - x;
  return exponent + (Math.log(a) - Math.log(2 * Math.PI)) / 2 - stirlingRemainder(a);
}

function stirlingRemainder(a: number): number {
  const r = 1 / a, square = r * r;
  const coefficients = [1 / 12, -1 / 360, 1 / 1260, -1 / 1680, 1 / 1188,
    -691 / 360360, 1 / 156, -3617 / 122400];
  let correction = coefficients[7];
  for (let n = 6; n >= 0; n--) correction = coefficients[n] + square * correction;
  return r * correction;
}

function polynomial(coefficients: number[], x: number): number {
  let value = coefficients[coefficients.length - 1];
  for (let i = coefficients.length - 2; i >= 0; i--) value = value * x + coefficients[i];
  return value;
}

/** DLMF 5.7.3 retains log Γ(1+a) when adding a to one would lose bits. */
function logGamma1pOverA(a: number): number {
  if (a >= 0.125) return logGamma(1 + a) / a;
  const zeta = [0.8224670334241132, -0.40068563438653143, 0.27058080842778455,
    -0.20738555102867399, 0.1695571769974082, -0.14404989676884612,
    0.12550966952474304, -0.11133426586956469, 0.10009945751278181,
    -0.09095401714582904, 0.083353840546109, -0.0769325164113522,
    0.07143294629536134, -0.06666870588242047, 0.06250095514121304];
  return -0.5772156649015329 + a * polynomial(zeta, a);
}

function logTemme(a: number, x: number, upper: boolean): number {
  const delta = (x - a) / a;
  const eta = Math.sign(delta) * Math.sqrt(-2 * log1pmx(delta));
  const c0 = Math.abs(delta) < 0.01 ? polynomial([-1 / 3, 1 / 12, -23 / 540,
    353 / 12960, -589 / 30240, 81083 / 5443200, -7783 / 653184,
    514303 / 52254720, -646245559 / 77598259200], delta) : 1 / delta - 1 / eta;
  const c1 = Math.abs(delta) < 0.01 ? polynomial([-1 / 540, -1 / 288, 23 / 6048,
    -3733 / 1088640, 3253 / 1088640, -135719 / 52254720, 176215213 / 77598259200], delta)
    : 1 / eta ** 3 - 1 / delta ** 3 - 1 / delta ** 2 - 1 / (12 * delta);
  const argument = eta * Math.sqrt(a / 2);
  // Factor out exp(-argument²) before adding the correction. The small
  // tail stays representable as a log even when both ordinary terms vanish.
  const smallUpper = argument >= 0;
  const correction = (c0 + c1 / a) / Math.sqrt(2 * Math.PI * a);
  const logSmall = -argument * argument
    + Math.log(erfcx(Math.abs(argument)) / 2 + (smallUpper ? correction : -correction));
  return upper === smallUpper ? logSmall : log1mexp(logSmall);
}

/** The upper continued fraction keeps tiny survival probabilities in log scale. */
function logRegularizedGamma(a: number, x: number, upper = false): number {
  if (!(a > 0) || !(x >= 0)) return NaN;
  if (x === 0) return upper ? 0 : -Infinity;
  if (x === Infinity) return a === Infinity ? NaN : upper ? -Infinity : 0;
  if (a === Infinity) return upper ? 0 : -Infinity;
  // Far from the transition, the series/fraction converge quickly and avoid
  // eta's singular limit when (x-a)/a rounds to -1.
  if (a >= 1e7 && Math.abs(x - a) <= a / 2) return logTemme(a, x, upper);
  if (a < 0.5 && x <= 1) {
    // Complement the alternating lower-gamma series before its leading one
    // rounds away a small upper tail. This is stable even as a tends to zero.
    const coefficient = Math.log(x) - logGamma1pOverA(a), log = a * coefficient;
    let term = -x, sum = term / (a + 1);
    for (let n = 2; n < 1000; n++) {
      term *= -x / n;
      const add = term / (a + n); sum += add;
      if (Math.abs(add) <= Number.EPSILON * Math.abs(sum)) break;
    }
    // Factor out a before forming Q; Q may be below the subnormal range.
    const exprel = log === 0 ? 1 : Math.expm1(log) / log;
    const logQ = Math.log(a) + Math.log(-exprel * coefficient - Math.exp(log) * sum);
    const logP = log + Math.log1p(a * sum);
    return upper ? logP < -Math.LN2 ? log1mexp(logP) : logQ : logP;
  }
  const logScale = prefactor(a, x);
  if (x < a + 1) {
    let term = 1 / a, sum = term;
    for (let n = 1; n < 1000000; n++) {
      term *= x / (a + n); sum += term;
      if (Math.abs(term) <= Number.EPSILON * Math.abs(sum)) {
        const logP = logScale + Math.log(sum);
        return upper ? log1mexp(logP) : logP;
      }
    }
  } else {
    const tiny = 1e-300;
    let b = x + 1 - a, c = 1 / tiny, d = 1 / b, h = d;
    for (let n = 1; n < 1000000; n++) {
      const an = -n * (n - a); b += 2;
      d = an * d + b; if (Math.abs(d) < tiny) d = Math.sign(d || 1) * tiny;
      c = b + an / c; if (Math.abs(c) < tiny) c = Math.sign(c || 1) * tiny;
      d = 1 / d;
      const delta = d * c; h *= delta;
      if (Math.abs(delta - 1) <= 4 * Number.EPSILON) {
        const logQ = logScale + Math.log(h);
        return upper ? logQ : log1mexp(logQ);
      }
    }
  }
  throw new Error('Regularized gamma did not converge');
}

function regularizedGamma(a: number, x: number, upper = false): number {
  return Math.exp(logRegularizedGamma(a, x, upper));
}

/** Invert P/Q with a library seed and safeguarded Newton refinement. The
 * smaller probability tail is evaluated directly, including upper tails far
 * below epsilon. Refinement uses the same stable prefactor as the CDF. */
function inverseRegularizedGamma(a: number, p: number, upper = false): number {
  if (!(a > 0) || !(p >= 0 && p <= 1)) return NaN;
  if (p === 0) return upper ? Infinity : 0;
  if (p === 1) return upper ? 0 : Infinity;
  if (p > 0.5) { p = 1 - p; upper = !upper; }
  let x = require('@stdlib/math-base-special-gammaincinv')(p, a, upper);
  if (x === 0) return 0; // the inverse is below the representable range
  if (!(x > 0) || !Number.isFinite(x)) x = Math.max(a, 1);
  let lo = 0, hi = Math.max(x, a, 1);
  const below = (v: number) => upper ? v > p : v < p;
  while (below(regularizedGamma(a, hi, upper))) hi *= 2;
  for (let i = 0; i < 256; i++) {
    const residual = regularizedGamma(a, x, upper) - p;
    if (Math.abs(residual) <= 8 * Number.EPSILON * p) return x;
    if (upper ? residual > 0 : residual < 0) lo = x; else hi = x;
    const density = Math.exp(prefactor(a, x) - Math.log(x));
    const next = x - residual / (upper ? -density : density);
    // In a far tail one ulp of a large x can change the probability by much
    // more than one ulp of p. Stop at x precision before rejecting the step.
    if (Math.abs(next - x) <= 4 * Number.EPSILON * x) return next;
    const candidate = next > lo && next < hi ? next : lo / 2 + hi / 2;
    if (candidate === x || candidate === lo || candidate === hi) return candidate;
    x = candidate;
  }
  throw new Error('Inverse regularized gamma did not converge');
}

/** dP(a, x)/da. Below max(2, a+1) the series
 * P = x^a e^-x / Gamma(a + 1) sum_n x^n / ((a + 1) ... (a + n)) (DLMF 8.7.1) is
 * differentiated term by term; above, the continued fraction of Q (DLMF 8.9.2) is,
 * through its convergents, and the slope is negated. */
function regularizedGammaSlopeA(a: number, x: number): number {
  if (x === 0 || x === Infinity) return 0;
  const digamma = require('@stdlib/math-base-special-digamma');
  // Factor dQ/da = x^a exp(-x) H / Gamma(a+1). Differentiating in x gives
  // d H - (1+d) H'/a = log(1+d) + log(a) - psi(a), d=(x-a)/a.
  // The first three orders in 1/a are regular at the transition x=a.
  if (a >= 1e5) {
    const d = (x - a) / a;
    if (Math.abs(d) > 0.15) return 0; // the density factor already underflows
    let h = 0;
    for (let k = 19; k >= 0; k--) {
      const h2 = (1 - k) / ((k + 3) * (k + 4) * (k + 5));
      const h1 = 1 / ((k + 2) * (k + 3));
      h = 1 / (k + 1) + (h1 + h2 / a) / a - d * h;
    }
    return -h * Math.exp(prefactor(a, x) - Math.log(a));
  }
  if (x < Math.max(2, a + 1)) {
    let c = 1, sum = 1, dc = 0, dsum = 0;
    for (let n = 1; n <= 16384; n++) {
      const r = a + n;
      dc = (dc - c / r) * (x / r);
      dsum += dc;
      c *= x / r;
      sum += c;
      if (Math.abs(dc) <= Number.EPSILON * Math.abs(dsum)) {
        const scale = a < 1 ? Math.exp(a * Math.log(x) - x - logGamma(a + 1))
          : Math.exp(prefactor(a, x) - Math.log(a));
        return (dsum + sum * (Math.log(x) - digamma(a + 1))) * scale;
      }
    }
    throw new Error('gammainc_grad_a series did not converge');
  }
  if (x > 1e6) return 0; // a < 1e5 here
  let y = 1 - a, z = x + y + 1;
  let p2 = 1, q2 = x, p1 = x + 1, q1 = z * x;
  let ans = p1 / q1;
  let dp2 = 0, dq2 = 0, dp1 = 0, dq1 = -x;
  let dans = (dp1 - ans * dq1) / q1;
  const big = 4503599627370496, bigInverse = 1 / big;
  for (let c = 1; c <= 4096; c++) {
    y += 1; z += 2;
    const yc = y * c;
    const pk = p1 * z - p2 * yc, qk = q1 * z - q2 * yc;
    // dz/da = dy/da = -1.
    const dpk = dp1 * z - p1 - dp2 * yc + p2 * c;
    const dqk = dq1 * z - q1 - dq2 * yc + q2 * c;
    let converged = false;
    if (qk !== 0) {
      ans = pk / qk;
      const next = (dpk - ans * dqk) / qk;
      converged = Math.abs(next - dans) <= Number.EPSILON * Math.abs(next);
      dans = next;
    }
    p2 = p1; q2 = q1; p1 = pk; q1 = qk;
    dp2 = dp1; dq2 = dq1; dp1 = dpk; dq1 = dqk;
    if (Math.abs(pk) > big) {
      p2 *= bigInverse; q2 *= bigInverse; p1 *= bigInverse; q1 *= bigInverse;
      dp2 *= bigInverse; dq2 *= bigInverse; dp1 *= bigInverse; dq1 *= bigInverse;
    }
    if (converged) {
      if (a < 1) {
        const scale = Math.exp(a * Math.log(x) - x - logGamma(a + 1));
        return -(a * dans + ans * (1 + a * (Math.log(x) - digamma(a + 1)))) * scale;
      }
      const scale = Math.exp(prefactor(a, x));
      return -(dans + ans * (Math.log(x) - digamma(a))) * scale;
    }
  }
  throw new Error('gammainc_grad_a continued fraction did not converge');
}

module.exports = { regularizedGamma, logRegularizedGamma, inverseRegularizedGamma, regularizedGammaSlopeA,
  log1pmx, log1mexp, stirlingRemainder, logGamma1pOverA,
  logGamma1p: (a: number) => a * logGamma1pOverA(a) };
