'use strict';

// Continuous reference supports (§03, §06). This resolver
// keeps support geometry separate from probability normalization and sampling.
// Numeric bounds may be fixed during planning or supplied by a density's env.
const { parseSetIR } = require('./ir-shared.ts');
const values = require('./value.ts');

type Support = { kind: string; [key: string]: any };

function supportArg(ir: any): any {
  return ir.kwargs?.support ?? ir.args?.[0];
}

/** Resolve the continuous subset of §03; null means unavailable geometry. */
function resolveSupport(
  ir: any, valueOf: (ir: any) => any,
  reference: (ir: any) => any = () => null,
): Support | null {
  if (!ir) return null;
  // A shared bound, as in `interval(m_lo, m_hi)` read by several sets, is
  // a let name (let-view.ts). Its value is the set the inlined tree held.
  if (ir.kind === 'call' && ir.op === 'let') ir = require('./let-view.ts').letView(ir).top();
  if (ir.kind === 'ref') {
    const resolved = reference(ir);
    if (resolved && resolved !== ir) return resolveSupport(resolved, valueOf, reference);
  }
  if (ir.kind === 'lit') {
    const s = ir.value;
    if (s?.kind === 'interval' && 'a' in s) return { kind: 'interval', lo: s.a, hi: s.b };
    if (['interval', 'vectorset', 'power', 'product', 'record'].includes(s?.kind)) return s;
  }
  if (ir.kind === 'const' || ir.kind === 'ref') {
    if (ir.name === 'complexes') return { kind: 'complexes' };
    const s = parseSetIR(ir, new Map());
    return s && ['reals', 'posreals', 'nonnegreals', 'interval'].includes(s.kind) ? s : null;
  }
  if (ir.kind !== 'call') return null;
  const args = ir.args || [];
  if (ir.op === 'interval' && args.length === 2) {
    const lo = valueOf(args[0]), hi = valueOf(args[1]);
    return lo == null || hi == null ? null : { kind: 'interval', lo, hi };
  }
  if (['stdsimplex', 'ordered', 'zerosum'].includes(ir.op)) {
    const n = valueOf(args[0]);
    return n != null && Number.isInteger(n) && n >= 1 ? { kind: 'vectorset', set: ir.op, n } : null;
  }
  if (ir.op === 'cartpow') {
    let elem = resolveSupport(args[0], valueOf, reference);
    if (!elem) return null;
    const size = args[1];
    const dims = size?.kind === 'call' && size.op === 'vector'
      ? size.args.map(valueOf) : dimensionsOf(valueOf(size));
    if (dims.length === 0 || dims.some((n: number | null) => n == null || !Number.isInteger(n) || n < 0)) return null;
    for (let i = dims.length - 1; i >= 0; i--) elem = { kind: 'power', elem, n: dims[i] };
    elem.rank = dims.length;
    return elem;
  }
  if (ir.op === 'cartprod') {
    const fields = ir.fields ?? Object.entries(ir.kwargs || {}).map(([name, value]) => ({ name, value }));
    if (fields.length) {
      const parts = fields.map((f: any) => ({ name: f.name, support: resolveSupport(f.value, valueOf, reference) }));
      return parts.every((p: any) => p.support) ? { kind: 'record', fields: parts } : null;
    }
    const parts = args.map((a: any) => resolveSupport(a, valueOf, reference));
    return parts.every((p: any) => p) ? { kind: 'product', parts } : null;
  }
  return null;
}

/** Use evaluated support bindings as well as inline set expressions. */
function resolveValueSupport(ir: any, valueOf: (ir: any) => any): Support | null {
  return resolveSupport(ir, valueOf, ref => {
    if (ref.ns === 'self' && parseSetIR(ref, new Map())) return null;
    return { kind: 'lit', value: valueOf(ref) };
  });
}

/** Leave scalar Uniforms on their existing leaf fast paths. */
function usesStructuredSupport(ir: any): boolean {
  const support = supportArg(ir);
  if (support?.kind === 'call' && ['cartpow', 'cartprod', 'stdsimplex', 'zerosum', 'ordered'].includes(support.op)) return true;
  if (support?.kind === 'lit') return ['power', 'product', 'record', 'vectorset'].includes(support.value?.kind);
  return support?.kind === 'ref' && !parseSetIR(support, new Map())
    && ir.meta?.type?.domain?.kind !== 'scalar';
}

/** §08 Uniform requires strictly positive, finite support volume. */
function uniformLogVolume(s: Support): number {
  const volume = logVolume(s);
  if (!Number.isFinite(volume)) throw new Error('Uniform: support must have positive finite Lebesgue volume (spec §08)');
  return volume;
}

/** Ranks of the array levels within a Cartesian power (§03). */
function levels(s: Support): number[] {
  if (s.kind !== 'power') return [];
  const rank = s.rank ?? 1;
  let inner = s;
  for (let i = 0; i < rank; i++) inner = inner.elem;
  return axes(inner).length ? [rank, ...levels(inner)] : [];
}

function dimensionsOf(size: any): number[] {
  if (values.isValue(size) && size.shape.length === 1) return Array.from(size.data);
  if (Array.isArray(size) || size?.BYTES_PER_ELEMENT) return Array.from(size);
  return [size];
}

/** Log volume uses the free-coordinate reference, not embedded surface area. */
function logVolume(s: Support): number {
  if (s.kind === 'interval') {
    if (s.hi <= s.lo) return -Infinity;
    const width = s.hi - s.lo;
    return width < Infinity ? Math.log(width) : Math.log(s.hi / 2 - s.lo / 2) + Math.LN2;
  }
  if (s.kind === 'vectorset') {
    if (s.set === 'zerosum') return s.n === 1 ? 0 : Infinity;
    if (s.set === 'ordered') return Infinity;
    let logFactorial = 0;
    for (let k = 2; k < s.n; k++) logFactorial += Math.log(k);
    return -logFactorial;
  }
  if (s.kind === 'power') return s.n === 0 ? 0 : s.n * logVolume(s.elem);
  if (s.kind === 'product' || s.kind === 'record') {
    const terms = (s.parts ?? s.fields.map((f: any) => f.support)).map(logVolume);
    return terms.includes(-Infinity) ? -Infinity : terms.reduce((a: number, b: number) => a + b, 0);
  }
  return Infinity;
}

/** A product is flattened by cat (§03); a record retains its field structure. */
function width(s: Support): number {
  if (s.kind === 'vectorset') return s.n;
  if (s.kind === 'power') return s.n * width(s.elem);
  if (s.kind === 'product') return s.parts.reduce((n: number, p: Support) => n + width(p), 0);
  if (s.kind === 'record') throw new Error('reference support: a record support is not a positional vector');
  return 1;
}

/** Cartesian powers retain nesting; positional products concatenate entries. */
function axes(s: Support): number[] {
  if (s.kind === 'power') return [s.n, ...axes(s.elem)];
  if (s.kind === 'vectorset' || s.kind === 'product') return [width(s)];
  return [];
}

/** A complex scalar and its Cartesian powers use paired real coordinates. */
function isComplexSupport(s: Support): boolean {
  return s.kind === 'complexes' || (s.kind === 'power' && isComplexSupport(s.elem));
}

/** Density one on support. Affine vector sets reuse the engine's chart convention. */
function contains(s: Support, value: any): boolean {
  if (s.kind === 'record') return s.fields.every((f: any) => contains(f.support, value?.[f.name]));
  if (isComplexSupport(s)) {
    if (value == null) return false;
    const v = values.asValue(value), shape = axes(s);
    return v.shape.length === shape.length && shape.every((n, i) => n === v.shape[i])
      && v.data.every(Number.isFinite) && (!v.im || v.im.every(Number.isFinite));
  }
  const data = values.isValue(value) ? value.data : Array.isArray(value) ? value.flat(Infinity) : value;
  if (s.kind === 'vectorset') {
    return data?.length === s.n && Array.from(data as ArrayLike<number>).every(Number.isFinite)
      && require('./sampler.ts').inVectorSet(data, s.set);
  }
  if (s.kind === 'power' || s.kind === 'product') {
    if (data?.length !== width(s)) return false;
    const parts = s.kind === 'power' ? Array(s.n).fill(s.elem) : s.parts;
    let offset = 0;
    return parts.every((p: Support) => {
      const n = width(p), part = data.slice(offset, offset + n);
      offset += n;
      return contains(p, ['vectorset', 'power', 'product'].includes(p.kind) ? part : part[0]);
    });
  }
  const x = typeof data === 'number' ? data : data?.length === 1 ? data[0] : NaN;
  if (!Number.isFinite(x)) return false;
  if (s.kind === 'posreals') return x > 0;
  if (s.kind === 'nonnegreals') return x >= 0;
  if (s.kind === 'interval') return x >= s.lo && x <= s.hi;
  return s.kind === 'reals';
}

/** Use the established scalar/vector charts; unsupported structured charts refuse. */
function transformSupport(s: Support): any {
  if (isComplexSupport(s)) return { kind: 'complex', atomShape: axes(s) };
  if (s.kind === 'reals') return { kind: 'real' };
  if (s.kind === 'posreals' || s.kind === 'nonnegreals') return { kind: 'positive' };
  if (s.kind === 'interval') {
    if (Number.isFinite(s.lo) && Number.isFinite(s.hi)) return { kind: 'interval', a: s.lo, b: s.hi };
    if (Number.isFinite(s.lo)) return { kind: 'greaterThan', lo: s.lo };
    if (Number.isFinite(s.hi)) return { kind: 'lessThan', hi: s.hi };
    return { kind: 'real' };
  }
  if (s.kind === 'vectorset') return { kind: s.set === 'stdsimplex' ? 'simplex' : s.set, n: s.n };
  if (s.kind === 'power' && width(s.elem) === 1 && s.elem.kind !== 'vectorset') {
    return { ...transformSupport(s.elem), n: s.n };
  }
  if (s.kind === 'product' && s.parts.every((p: Support) => width(p) === 1 && p.kind !== 'vectorset')) {
    return { kind: 'product', elements: s.parts.map(transformSupport), n: s.parts.length };
  }
  return { kind: 'unsupported', distOp: 'Lebesgue with structured support' };
}

module.exports = { supportArg, resolveSupport, resolveValueSupport, usesStructuredSupport,
  logVolume, uniformLogVolume, width, axes, levels, contains, transformSupport, isComplexSupport };
