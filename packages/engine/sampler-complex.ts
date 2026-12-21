// =====================================================================
// sampler-complex.ts — scalar complex arithmetic primitives (spec §03/§07)
// =====================================================================
//
// Extracted from sampler.ts as part of the sampler split
// (engine-concepts §11). Pure leaf module — no engine-internal deps.
//
// Scalar complex representation: a plain JS object `{re, im}` of two
// numbers. Operations auto-promote real → complex when meeting a
// complex operand. Storage is plain-object rather than a class so
// JSON round-trips work and structured clone preserves shape across
// postMessage.
//
// For atom-batched complex storage (a per-atom complex value), the
// design is: Value with `dtype: 'complex'`, `data: Float64Array(N)` for
// real parts, `im: Float64Array(N)` for imaginary parts (separate
// buffers, matching TF.js's complex-tensor representation). That
// extension lands when a concrete use case demands it; for now scalar
// complex values are sufficient for the spec §07 operator set.

export function _isComplex(v: any) {
  return v != null && typeof v === 'object'
    && typeof v.re === 'number' && typeof v.im === 'number';
}

export function _toComplex(v: any) {
  if (_isComplex(v)) return v;
  if (typeof v === 'number') return { re: v, im: 0 };
  if (typeof v === 'boolean') return { re: v ? 1 : 0, im: 0 };
  throw new Error('cannot promote ' + typeof v + ' to complex');
}

export function _cAdd(a: any, b: any) { return { re: a.re + b.re, im: a.im + b.im }; }
export function _cSub(a: any, b: any) { return { re: a.re - b.re, im: a.im - b.im }; }
export function _cNeg(a: any)    { return { re: -a.re,       im: -a.im }; }
export function _cMul(a: any, b: any) {
  return { re: a.re * b.re - a.im * b.im,
           im: a.re * b.im + a.im * b.re };
}
export function _cDiv(a: any, b: any) {
  const d = b.re * b.re + b.im * b.im;
  return { re: (a.re * b.re + a.im * b.im) / d,
           im: (a.im * b.re - a.re * b.im) / d };
}
export function _cConj(a: any)   { return { re: a.re, im: -a.im }; }
export function _cAbs(a: any)    { return Math.hypot(a.re, a.im); }
export function _cAbs2(a: any)   { return a.re * a.re + a.im * a.im; }
export function _cExp(z: any) {
  const r = Math.exp(z.re);
  return { re: r * Math.cos(z.im), im: r * Math.sin(z.im) };
}
export function _cLog(z: any) {
  // Principal branch: arg ∈ (-π, π] per spec §07.
  return { re: Math.log(Math.hypot(z.re, z.im)),
           im: Math.atan2(z.im, z.re) };
}
export function _cSqrt(z: any) {
  // §07 takes arg = π on the negative axis, including an imaginary −0.
  if (z.im === 0) return z.re < 0
    ? { re: 0, im: Math.sqrt(-z.re) } : { re: Math.sqrt(z.re), im: 0 };
  // Scale before forming (|z| + |x|)/2. Recover the smaller component
  // from 2uv = y to avoid subtracting two nearly equal magnitudes.
  const x = Math.abs(z.re), y = Math.abs(z.im), scale = Math.max(x, y);
  if (y === Infinity) return { re: Infinity, im: z.im };
  const large = x === Infinity ? x
    : Math.sqrt(scale) * Math.sqrt((Math.hypot(x / scale, y / scale) + x / scale) / 2);
  return z.re < 0
    ? { re: y / (2 * large), im: z.im < 0 ? -large : large }
    : { re: large, im: z.im / (2 * large) };
}
export function _cPow(base: any, exp: any) {
  // z^w = exp(w · log(z)), principal branch (spec §07).
  return _cExp(_cMul(exp, _cLog(base)));
}

// =====================================================================
// Complex trig + hyperbolic (spec §07)
// =====================================================================
//
//   sin(z) = sin(re)·cosh(im) + i·cos(re)·sinh(im)
//   cos(z) = cos(re)·cosh(im) − i·sin(re)·sinh(im)
//   tan(z) = sin(z) / cos(z)            (could overflow near poles;
//                                       use the safer formulation below)
//   sinh(z) = i^{-1} · sin(i · z)       (= -i · sin(iz))
//   cosh(z) =          cos(i · z)
//   tanh(z) = sinh(z) / cosh(z)

export function _cSin(z: any) {
  return { re: Math.sin(z.re) * Math.cosh(z.im),
           im: Math.cos(z.re) * Math.sinh(z.im) };
}
export function _cCos(z: any) {
  return { re:  Math.cos(z.re) * Math.cosh(z.im),
           im: -Math.sin(z.re) * Math.sinh(z.im) };
}
export function _cTan(z: any) {
  // tan(z) = −i tanh(iz).
  const t = _cTanh({ re: -z.im, im: z.re });
  return { re: t.im, im: -t.re };
}
export function _cSinh(z: any) {
  return { re: Math.sinh(z.re) * Math.cos(z.im),
           im: Math.cosh(z.re) * Math.sin(z.im) };
}
export function _cCosh(z: any) {
  return { re: Math.cosh(z.re) * Math.cos(z.im),
           im: Math.sinh(z.re) * Math.sin(z.im) };
}
export function _cTanh(z: any) {
  // Divide numerator and denominator by cosh²(x). The sum of squares
  // stays bounded for large x and avoids cancellation near a pole.
  const t = Math.tanh(z.re), c = Math.cosh(z.re);
  const u = Math.cos(z.im) / c;
  const d = t * t + u * u;
  return { re: t / d, im: (Math.sin(z.im) / c) * u / d };
}

function _cReal(x: number) { return { re: x, im: 0 }; }

export function _cAsinh(z: any) {
  // asinh(z) = −i asin(iz).
  const a = _cAsin({ re: -z.im, im: z.re });
  return { re: a.im, im: -a.re };
}
export function _cAcosh(z: any) {
  // acosh(z) = ±i acos(z), choosing the nonnegative real part.
  const a = _cAcos(z);
  return { re: Math.abs(a.im), im: z.im < 0 ? -a.re : a.re };
}
export function _cAtanh(z: any) {
  // 0.5 · log((1 + z) / (1 - z))
  const num = _cAdd(_cReal(1), z);
  const den = _cSub(_cReal(1), z);
  return _cMul(_cReal(0.5), _cLog(_cDiv(num, den)));
}
/** For w = acos(z) (§07), sqrt(1−z) and sqrt(1+z) are √2 times sin(w/2)
 * and cos(w/2). Their product gives sin(w), and conjugating the second
 * factor gives sinh(Im w) in the imaginary part. Compute each angle
 * directly to retain small angles at either end of the quadrant. */
function _inverseCircular(z: any, cosine: boolean) {
  // Where even |z| can overflow, the O(1/|z|²) correction to log(2|z|)
  // is below rounding error. Keep the same side of each real-axis cut.
  if (Math.max(Math.abs(z.re), Math.abs(z.im)) > Number.MAX_VALUE / 2) {
    const height = Math.sign(z.im === 0 ? z.re : -z.im)
      * (Math.log(Math.hypot(z.re / 2, z.im / 2)) + 2 * Math.LN2);
    return cosine
      ? { re: Math.atan2(Math.abs(z.im), z.re), im: height }
      : { re: Math.atan2(z.re, Math.abs(z.im)), im: -height };
  }
  const a = _cSqrt({ re: 1 - z.re, im: -z.im });
  const b = _cSqrt({ re: 1 + z.re, im: z.im });
  const height = Math.asinh(a.im * b.re - a.re * b.im);
  return cosine
    ? { re: 2 * Math.atan2(a.re, b.re), im: height }
    : { re: Math.atan2(z.re, a.re * b.re - a.im * b.im), im: -height };
}
export function _cAsin(z: any) {
  return _inverseCircular(z, false);
}
export function _cAcos(z: any) {
  return _inverseCircular(z, true);
}
export function _cAtan(z: any) {
  // atan(z) = -i · atanh(i·z)
  const iz = { re: -z.im, im: z.re };
  const r = _cAtanh(iz);
  return { re: r.im, im: -r.re };
}
