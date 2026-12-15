'use strict';

// Real-order Bessel functions, §09. The convergent series and real integrals
// are DLMF 10.2.2, 10.9.6–7, 10.25.2, 10.32.9. Hankel's expansions (10.17,
// 10.40) avoid resolving a rapidly oscillating integral at large arguments.
// J/I continue negative real arguments on the principal complex branch.
const V = require('./value.ts');
const digamma = require('@stdlib/math-base-special-digamma');
const logGamma = (x: number): number => require('./value-ops.ts').loggammaElem(V.scalar(x)).data[0];
const PI = Math.PI;

function sinpi(x: number): number {
  const n = Math.round(x);
  return (n % 2 === 0 ? 1 : -1) * Math.sin(PI * (x - n));
}
function cospi(x: number): number {
  const n = Math.round(x);
  if (Math.abs(x - n) === 0.5) return 0;
  return (n % 2 === 0 ? 1 : -1) * Math.cos(PI * (x - n));
}

const { integral } = require('./scalar-quadrature.ts');

/** The positive series is accumulated with rescaling, before its log prefactor. */
function series(v: number, x: number, modified: boolean, logarithm = false, derivative = false): number {
  // DLMF 10.15.1: each term acquires the factor log(x/2) - ψ(v+k+1).
  const logHalf = Math.log(x) - Math.LN2;
  let weight = derivative ? logHalf - digamma(v + 1) : 1;
  let term = 1, sum = 1, scale = 0;
  let slope = weight;
  for (let k = 1; k < 100000; k++) {
    term *= (modified ? 1 : -1) * (x / 2 / k) * (x / 2 / (v + k));
    sum += term;
    if (derivative) { weight -= 1 / (v + k); slope += term * weight; }
    if (Math.abs(term) <= 2 * Number.EPSILON * Math.abs(sum)) {
      const value = derivative ? slope : sum;
      const log = v * logHalf - logGamma(v + 1) + Math.log(Math.abs(value)) + scale;
      return logarithm ? log : Math.sign(value) * Math.exp(log);
    }
    if (Math.abs(sum) > 1e200) { term *= 1e-200; sum *= 1e-200; slope *= 1e-200; scale += Math.log(1e200); }
  }
  throw new Error('Bessel series did not converge');
}

/** Optimal truncation stops before divergent asymptotic terms grow. */
function hankel(v: number, x: number): [number, number] {
  const mu = 4 * v * v;
  let p = 1, q = 0, term = 1, previous = Infinity;
  for (let k = 1; k < 100; k++) {
    term *= (mu - (2 * k - 1) ** 2) / (8 * k * x);
    if (Math.abs(term) > previous) break;
    previous = Math.abs(term);
    if (k % 2 === 0) p += (k % 4 === 0 ? 1 : -1) * term;
    else q += (k % 4 === 1 ? 1 : -1) * term;
    if (Math.abs(term) < Number.EPSILON) break;
  }
  const phase = x - v * PI / 2 - PI / 4, scale = Math.sqrt(2 / PI / x);
  return [scale * (Math.cos(phase) * p - Math.sin(phase) * q),
    scale * (Math.sin(phase) * p + Math.cos(phase) * q)];
}

function logcosh(x: number): number {
  const a = Math.abs(x);
  return a + Math.log1p(Math.exp(-2 * a)) - Math.LN2;
}

/** Integrate the nonoscillating tail after scaling near its saddle point. */
function tail(v: number, x: number, kind: 'k' | 'positive' | 'negative' | 'i',
    weight?: (t: number) => number): number {
  const logx = Math.log(x);
  const exponent = (t: number) => {
    const e = Math.exp(logx + t - Math.LN2), r = Math.exp(logx - t - Math.LN2);
    return kind === 'k' ? -(e + r) + logcosh(v * t) : kind === 'i' ? -(e + r) - v * t
      : -(e - r) + (kind === 'positive' ? v * t : -v * t);
  };
  const saddle = kind === 'negative' || kind === 'i' ? 0
    : Number.isFinite(v / x) ? Math.asinh(v / x) : Math.log(v) + Math.LN2 - logx;
  const peak = Math.max(exponent(0), exponent(saddle));
  if (peak > Math.log(Number.MAX_VALUE)) return Math.sign(weight ? weight(saddle) : 1) * Infinity;
  let upper = Math.max(1, saddle + 1);
  while (exponent(upper) > peak - 45) upper += 1;
  const value = integral((t: number) => Math.exp(exponent(t) - peak) * (weight ? weight(t) : 1),
    0, upper, Math.ceil(upper / 2));
  return Math.sign(value) * Math.exp(peak + Math.log(Math.abs(value)));
}

function positiveJ(v: number, x: number): number {
  if (x === 0) return v === 0 ? 1 : 0;
  if (x < 10 || x * x < 8 * (v + 1)) return series(v, x, false);
  if (x > Math.max(40, 2 * v * v)) return hankel(v, x)[0];
  if (v > 8 && v > x / 2) return millerJ(v, x);
  const oscillating = integral((t: number) => Math.cos(v * t - x * Math.sin(t)), 0, PI,
    Math.max(1, Math.ceil((x + v) / 8)));
  return (oscillating - sinpi(v) * tail(v, x, 'negative')) / PI;
}

/** Miller recursion avoids subtracting two O(1) integrals for a tiny Jν. */
function millerJ(v: number, x: number, derivative = false): number {
  const order = Math.floor(v), fraction = v - order;
  const j0 = positiveJ(fraction, x), j1 = positiveJ(fraction + 1, x);
  const d0 = derivative ? orderJY(fraction, x, false) : 0;
  const d1 = derivative ? orderJY(fraction + 1, x, false) : 0;
  function recur(top: number): number {
    let next = 0, cur = 1, selected = 0;
    let dnext = 0, dcur = 0, dselected = 0;
    for (let n = top; n > 0; n--) {
      if (n === order) { selected = cur; dselected = dcur; }
      const coefficient = 2 * (n + fraction) / x;
      const prev = coefficient * cur - next;
      if (derivative) {
        const dprev = coefficient * dcur + 2 / x * cur - dnext;
        dnext = dcur; dcur = dprev;
      }
      next = cur; cur = prev;
      if (Math.abs(cur) > 1e150) {
        cur *= 1e-150; next *= 1e-150; selected *= 1e-150;
        dcur *= 1e-150; dnext *= 1e-150; dselected *= 1e-150;
      }
    }
    // Either adjacent normalization point may lie near a zero.
    const first = Math.abs(cur) > Math.abs(next);
    const denominator = first ? cur : next, base = first ? j0 : j1;
    const ratio = selected / denominator;
    if (!derivative) return ratio * base;
    const dratio = (dselected - ratio * (first ? dcur : dnext)) / denominator;
    return dratio * base + ratio * (first ? d0 : d1);
  }
  let top = Math.ceil(Math.max(v, x)) + 32 + Math.ceil(Math.sqrt(40 * x));
  let previous = recur(top);
  for (let k = 0; k < 8; k++) {
    top += 16;
    const value = recur(top);
    // Oscillatory zeros are conditioned in absolute error: rounding the
    // normalization can exceed a near-zero result's relative precision.
    // Below the turning point retain relative precision for tiny Jν values.
    const scale = x > v ? Math.max(Math.abs(value), Math.abs(j0), Math.abs(j1)) : Math.abs(value);
    if (Math.abs(value - previous) <= 64 * Number.EPSILON * scale) return value;
    previous = value;
  }
  throw new Error('Bessel backward recurrence did not converge');
}

function positiveY(v: number, x: number): number {
  if (x === 0) return -Infinity;
  if (x > Math.max(40, 2 * v * v)) return hankel(v, x)[1];
  const oscillating = integral((t: number) => Math.sin(x * Math.sin(t) - v * t), 0, PI,
    Math.max(1, Math.ceil((x + v) / 8)));
  return (oscillating - tail(v, x, 'positive') - cospi(v) * tail(v, x, 'negative')) / PI;
}

// Debye polynomials U_k, generated once from DLMF 10.41.9. Ten terms at
// v >= 64 keep the omitted term below binary64 precision across x/v.
const DEBYE: number[][] = [[1]];
for (let k = 0; k < 10; k++) {
  const previous = DEBYE[k], next = new Array(previous.length + 3).fill(0);
  previous.forEach((c, p) => {
    next[p + 1] += c * (p / 2 + 1 / (8 * (p + 1)));
    next[p + 3] -= c * (p / 2 + 5 / (8 * (p + 3)));
  });
  DEBYE.push(next);
}

/** DLMF 10.41.3, uniform in the positive argument/order ratio. Compute
 * v*eta-x directly so a scaled value never subtracts two O(x) logarithms. */
function logUniformI(v: number, x: number, scaled: boolean, derivative = false): number {
  const radius = Math.hypot(v, x), t = v / radius;
  const ratio = v / x;
  const saddle = Number.isFinite(ratio) ? Math.asinh(ratio) : Math.log(v) + Math.LN2 - Math.log(x);
  const exponent = (scaled ? v * t / (1 + x / radius) : radius) - v * saddle;
  const dt = (x / radius) ** 2 / radius;
  let sum = 1, inversePower = 1, slope = 0;
  for (let k = 1; k < DEBYE.length; k++) {
    inversePower /= v;
    let polynomial = 0, dpoly = 0;
    for (let p = DEBYE[k].length - 1; p >= 0; p--) {
      if (derivative) dpoly = dpoly * t + polynomial;
      polynomial = polynomial * t + DEBYE[k][p];
    }
    const term = polynomial * inversePower; sum += term;
    if (derivative) slope += (dpoly * dt - k * polynomial / v) * inversePower;
  }
  const log = exponent - (Math.log(2 * PI) + Math.log(radius)) / 2 + Math.log(sum);
  // The exponent's order derivative simplifies to -asinh(v/x).
  return derivative ? log + Math.log(saddle + t / (2 * radius) - slope / sum) : log;
}

function logPositiveI(v: number, x: number, scaled = false): number {
  if (x === 0) return v === 0 ? 0 : -Infinity;
  if (x <= 1) {
    // log(I0(x)) is O(x²); summing the leading one first would round it
    // away long before I0 itself underflows or overflows.
    let term = 1, sum = 0;
    for (let k = 1; k < 100; k++) {
      term *= (x / 2 / k) * (x / 2 / (v + k)); sum += term;
      if (term <= Number.EPSILON * sum || term === 0) break;
    }
    const normalization = v < 0.125 ? require('./incomplete-gamma.ts').logGamma1p(v) : logGamma(v + 1);
    return v * (Math.log(x) - Math.LN2) - normalization + Math.log1p(sum) - (scaled ? x : 0);
  }
  if (v >= 64) return logUniformI(v, x, scaled);
  if (x <= Math.max(40, 2 * v * v)) return series(v, x, true, true) - (scaled ? x : 0);
  let term = 1, sum = 1, previous = Infinity;
  for (let k = 1; k < 100; k++) {
    term *= -(4 * v * v - (2 * k - 1) ** 2) / (8 * k * x);
    if (Math.abs(term) > previous) break;
    previous = Math.abs(term); sum += term;
    if (Math.abs(term) < Number.EPSILON) break;
  }
  return (scaled ? 0 : x) - (Math.log(2 * PI) + Math.log(x)) / 2 + Math.log(sum);
}

function positiveI(v: number, x: number): number {
  return Math.exp(logPositiveI(v, x));
}

/** DLMF 10.32.9 with the exp(-x) and peak factored out. A saddle-width
 * coordinate keeps the peak resolved at both large argument and large order. */
function logPositiveK(v: number, x: number, scaled = false, derivative = false): number {
  const ratio = v / x;
  const saddle = Number.isFinite(ratio) ? Math.asinh(ratio) : Math.log(v) + Math.LN2 - Math.log(x);
  const curvature = Math.hypot(x, v);
  const width = Math.min(1, 1 / Math.sqrt(curvature));
  const cost = (t: number) => {
    // cosh(t)-1 = 2*sinh(t/2)^2 avoids cancellation around the origin.
    const s = Math.sinh(t / 2);
    return 2 * (x * s) * s;
  };
  const exponent = (t: number) => -cost(t) + logcosh(v * t);
  // For large saddle, exponent(t)-exponent(saddle) avoids cancellation
  // of O(v log(v/x)) terms by using the hyperbolic addition formula.
  const peak = exponent(saddle);
  const difference = (u: number) => {
    const d = width * u, t = saddle + d;
    if (saddle < 0.5) return exponent(t) - peak;
    const half = Math.sinh(d / 2);
    // For negative d of large magnitude, the cosh/sinh terms nearly cancel.
    // curvature-v = x²/(curvature+v) keeps their small coefficient intact.
    const change = Math.abs(d) < 0.5 ? -2 * (curvature * half) * half - v * (Math.sinh(d) - d)
      : -(curvature / 2 + v / 2) * Math.expm1(d)
        - x * (x / curvature / (1 + v / curvature)) / 2 * Math.expm1(-d) + v * d;
    return change
      + Math.log1p(Math.exp(-2 * v * t)) - Math.log1p(Math.exp(-2 * v * saddle));
  };
  let lower = Math.max(-saddle / width, -12), upper = 12;
  while (difference(lower) > -45 && lower > -saddle / width) lower = Math.max(-saddle / width, lower * 2);
  while (difference(upper) > -45) upper *= 2;
  const tolerance = derivative ? 2e-15 * Math.min(1, v) / Math.max(1, x) : 2e-15;
  const value = integral((u: number) => {
    const t = saddle + width * u;
    return Math.exp(difference(u)) * (derivative ? t * Math.tanh(v * t) : 1);
  }, lower, upper, Math.max(1, Math.ceil((upper - lower) / 4)), 2e-13, tolerance);
  return (scaled ? 0 : -x) + peak + Math.log(width) + Math.log(value);
}

function logBesselK(v: number, x: number, scaled = false): number {
  if (!(x >= 0) || !Number.isFinite(v)) return NaN;
  if (x === 0) return Infinity;
  if (x === Infinity) return -Infinity;
  return logPositiveK(Math.abs(v), x, scaled);
}

/** Scaled I shares the existing principal continuation on negative reals.
 * Signed-log reflection retains a finite scaled value without forming I or K. */
function besselIScaled(v: number, x: number): number | { re: number; im: number } {
  if (Number.isNaN(x) || !Number.isFinite(v)) return NaN;
  if (x < 0) {
    const magnitude = besselIScaled(v, -x) as number;
    return Number.isInteger(v) ? cospi(v) * magnitude
      : { re: cospi(v) === 0 ? 0 : cospi(v) * magnitude, im: sinpi(v) * magnitude };
  }
  if (x === Infinity) return 0;
  const n = Math.abs(v), logI = logPositiveI(n, x, true);
  if (v >= 0 || Number.isInteger(v)) return Math.exp(logI);
  const coefficient = -2 / PI * sinpi(v);
  const logK = logBesselK(n, x) - x + Math.log(Math.abs(coefficient));
  const peak = Math.max(logI, logK);
  if (peak === Infinity) return Math.sign(coefficient) * Infinity;
  const difference = Math.exp(logI - peak) + Math.sign(coefficient) * Math.exp(logK - peak);
  return Math.sign(difference) * Math.exp(peak + Math.log(Math.abs(difference)));
}

/** Real log I on nonnegative order and argument, including its zero limits. */
function logBesselI(v: number, x: number): number {
  if (!(v >= 0) || !(x >= 0) || !Number.isFinite(v)) return NaN;
  if (x === Infinity) return Infinity;
  return logPositiveI(v, x);
}

function besselY(v: number, x: number): number {
  if (!(x >= 0) || !Number.isFinite(v)) return NaN;
  if (x === Infinity) return 0;
  if (v >= 0) return positiveY(v, x);
  if (Number.isInteger(v)) return cospi(v) * positiveY(-v, x);
  if (cospi(v) === 0) return -sinpi(v) * positiveJ(-v, x);
  return cospi(v) * positiveY(-v, x) - sinpi(v) * positiveJ(-v, x);
}

function besselK(v: number, x: number): number {
  if (!(x >= 0) || !Number.isFinite(v)) return NaN;
  if (x === 0) return Infinity;
  if (x === Infinity) return 0;
  return tail(Math.abs(v), x, 'k');
}

/** Principal continuation through arg(z)=+π for the negative real axis. */
function besselJI(v: number, x: number, modified: boolean): number | { re: number; im: number } {
  if (Number.isNaN(x) || !Number.isFinite(v)) return NaN;
  if (x < 0) {
    const magnitude = besselJI(v, -x, modified) as number;
    return Number.isInteger(v) ? cospi(v) * magnitude
      : { re: cospi(v) * magnitude, im: sinpi(v) * magnitude };
  }
  if (x === Infinity) return modified ? Infinity : 0;
  const n = Math.abs(v), base = modified ? positiveI(n, x) : positiveJ(n, x);
  if (v >= 0) return base;
  if (Number.isInteger(v)) return modified ? base : cospi(v) * base;
  return modified ? base - 2 / PI * sinpi(v) * besselK(n, x)
    : cospi(v) * base + sinpi(v) * positiveY(n, x);
}

/** Differentiate DLMF 10.17 and 10.40 for x > max(40, 2v²). At half
 * integers a zero coefficient can still have a nonzero derivative. */
function asymptoticOrder(v: number, x: number, kind: 'j' | 'y' | 'i'): number {
  const modified = kind === 'i';
  let term = 1, slope = 0, p = 1, q = 0, dp = 0, dq = 0;
  for (let k = 1; k <= 32; k++) {
    const r = (4 * v * v - (2 * k - 1) ** 2) / (8 * k * x);
    slope = r * slope + v / (k * x) * term;
    term *= r;
    if (modified) dp += k % 2 === 0 ? slope : -slope;
    else {
      const sign = k % 4 <= 1 ? 1 : -1;
      if (k % 2 === 0) { p += sign * term; dp += sign * slope; }
      else { q += sign * term; dq += sign * slope; }
    }
  }
  if (modified) {
    const log = x - (Math.log(2 * PI) + Math.log(x)) / 2 + Math.log(Math.abs(dp));
    return Math.sign(dp) * Math.exp(log);
  }
  const phase = x - v * PI / 2 - PI / 4;
  dp += PI / 2 * q; dq -= PI / 2 * p;
  return Math.sqrt(2 / PI / x) * (kind === 'j' ? Math.cos(phase) * dp - Math.sin(phase) * dq
    : Math.sin(phase) * dp + Math.cos(phase) * dq);
}

/** DLMF 10.9.6–7 hold for signed orders, including negative integers.
 * The derivative of the angular phase and each tail brings down t. */
function orderJY(v: number, x: number, second: boolean): number {
  if (!(x > 0) || !Number.isFinite(v)) return NaN;
  if (x === Infinity) return 0;
  if (v === 0) return PI / 2 * (second ? -positiveJ(0, x) : positiveY(0, x));
  if (x > Math.max(40, 2 * v * v)) return asymptoticOrder(v, x, second ? 'y' : 'j');
  if (!second && v > 0) {
    if (x < 5 || x * x < 8 * (v + 1)) return series(v, x, false, false, true);
    if (v > 8 && v > x / 2) return millerJ(v, x, true);
  }
  const n = Math.abs(v), s = sinpi(v), c = cospi(v);
  // The absolute rounding error in the phase grows with x + |v|.
  const angular = integral((t: number) => {
    const phase = x * Math.sin(t) - v * t;
    return t * (second ? -Math.cos(phase) : Math.sin(phase));
  }, 0, PI, Math.ceil((x + n) / 8), 2e-13, 8 * (x + n) * Number.EPSILON);
  const minus = tail(n, x, v < 0 ? 'positive' : 'negative',
    second ? t => s + c * t / PI : t => -c + s * t / PI);
  const plus = second ? tail(n, x, v < 0 ? 'negative' : 'positive', t => t / PI) : 0;
  return angular / PI + minus - plus;
}

function orderK(v: number, x: number): number {
  if (!(x > 0) || !Number.isFinite(v)) return NaN;
  if (v === 0 || x === Infinity) return 0;
  return Math.sign(v) * Math.exp(logPositiveK(Math.abs(v), x, false, true));
}

function orderI(v: number, x: number): number {
  if (v === 0) return -Math.exp(logPositiveK(0, x));
  if (v < 0) {
    const s = sinpi(v), c = cospi(v);
    // Differentiate I_{-v} = I_v + 2 sin(πv) K_v / π. Combine the two
    // K terms before exponentiating since both can exceed binary64.
    const k = logPositiveK(-v, x);
    const dk = s === 0 ? -Infinity : logPositiveK(-v, x, false, true);
    const peak = Math.max(k, dk);
    const correction = 2 / PI * s * Math.exp(dk - peak) - 2 * c * Math.exp(k - peak);
    return -orderI(-v, x) + Math.sign(correction) * Math.exp(peak + Math.log(Math.abs(correction)));
  }
  if (v >= 64 && x > 1) return -Math.exp(logUniformI(v, x, false, true));
  if (x > Math.max(40, 2 * v * v)) {
    // The exponentially small slope at zero survives for tiny orders.
    return asymptoticOrder(v, x, 'i') - (v < Number.EPSILON ? Math.exp(logPositiveK(0, x)) : 0);
  }
  if (v >= 1 || x <= 1) return series(v, x, true, false, true);
  // Near order zero the series derivative cancels. Differentiate DLMF
  // 10.32.4 instead, keeping the small decaying tail separate.
  const s = sinpi(v), c = cospi(v);
  const angular = integral((t: number) => t * Math.sin(v * t) * Math.exp(x * Math.cos(t)), 0, PI);
  return -angular / PI + tail(v, x, 'i', t => -c + s * t / PI);
}

function orderJI(v: number, z: number, modified: boolean): number | { re: number; im: number } {
  if (!Number.isFinite(v) || !Number.isFinite(z)) return NaN;
  if (z === 0) return v > 0 ? 0 : NaN;
  const x = Math.abs(z);
  const slope = modified ? orderI(v, x) : orderJY(v, x, false);
  if (z > 0) return slope;
  // d/dv [exp(iπv) B_v(x)] includes the phase term even at integer v.
  const value = besselJI(v, x, modified) as number;
  const s = sinpi(v), c = cospi(v);
  if (s === 0) return { re: c * slope, im: PI * c * value };
  if (c === 0) return { re: -PI * s * value, im: s * slope };
  return { re: c * slope - PI * s * value, im: s * slope + PI * c * value };
}

function airyGradX(x: number): number {
  // Ai'' = x Ai gives the Taylor expansion near zero. Else DLMF 9.6.3–6.
  const magnitude = Math.abs(x);
  if (magnitude < 1e-3) {
    const a = 0.3550280538878172, b = -0.2588194037928068;
    return b + x * x * (a / 2 + x * b / 3);
  }
  const z = 2 / 3 * magnitude ** 1.5;
  if (!Number.isFinite(z)) return x > 0 ? 0 : NaN;
  if (x > 0) return -Math.exp(Math.log(x) + logPositiveK(2 / 3, z) - Math.log(PI * Math.sqrt(3)));
  return magnitude / 3 * (positiveJ(2 / 3, z) - (besselJI(-2 / 3, z, false) as number));
}

function airy(x: number): number {
  if (Number.isNaN(x)) return NaN;
  if (x === 0) return Math.exp(-2 / 3 * Math.log(3) - logGamma(2 / 3));
  if (x === Infinity || x === -Infinity) return 0;
  const z = 2 / 3 * Math.abs(x) ** 1.5;
  if (x > 0) return Math.sqrt(x / 3) / PI * besselK(1 / 3, z);
  return Math.sqrt(-x) / 3 * ((besselJI(-1 / 3, z, false) as number) + positiveJ(1 / 3, z));
}

module.exports = { besselJ: (v: number, x: number) => besselJI(v, x, false),
  besselI: (v: number, x: number) => besselJI(v, x, true), besselY, besselK, airy,
  besselJGradV: (v: number, x: number) => orderJI(v, x, false),
  besselYGradV: (v: number, x: number) => orderJY(v, x, true),
  besselIGradV: (v: number, x: number) => orderJI(v, x, true), besselKGradV: orderK, airyGradX,
  besselIScaled, besselKScaled: (v: number, x: number) => Math.exp(logBesselK(v, x, true)),
  logBesselI, logBesselK };
