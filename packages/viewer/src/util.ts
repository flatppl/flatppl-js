// @flatppl/viewer — pure utility/formatter module —

import { renderDoc } from './markdown.js';
import type { Ctx } from './types';

/**
 * Get an element by ID from the viewer's DOM skeleton, throwing if
 * absent. The skeleton is owned by templates.js (`VIEWER_BODY_HTML`,
 * `ensureCssInjected`) — every ID the viewer's modules look up is
 * laid down by `mount()` before any handler can run. A missing ID is
 * therefore a template/accessor drift bug (someone renamed the markup
 * but not the lookup, or vice versa), not a runtime condition.
 *
 * Throwing here surfaces the drift at the call site with a useful
 * message, instead of emitting `Cannot read property 'X' of null`
 * deep inside a handler somewhere downstream — exactly the bug class
 * that bit us across the Ctx-migration fixes (
 * 3435094). It also lets TypeScript narrow the return to `HTMLElement`
 * so every call site loses its `if (el) {...}` boilerplate.
 *
 * For the genuinely-conditional case (a child created only when a
 * branch fires, e.g. the cancellable `plot-stop-btn`), call
 * `document.getElementById(id)` directly and keep the null check —
 * `$()` is for the stable skeleton, not conditional widgets.
 *
 * @param {string} id
 * @returns {HTMLElement}
 */
export function $(id: string): HTMLElement {
  const el = document.getElementById(id);
  if (!el) throw new Error('viewer: missing #' + id + ' (template/accessor drift?)');
  return el;
}
//
// Functions in this module have no per-mount state dependency: they
// take only their declared parameters (plus a few that consult the
// runtime global `FlatPPLEngine.rng` and `FlatPPLEngine.empirical` /
// `FlatPPLEngine.orchestrator` namespaces — same pattern the rest of
// the viewer uses for the engine bundle). Safe to test in isolation,
// safe to import from any other viewer module.
export function esc(s: any) {
  return String(s).replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;');
}

/** Escape for a double-quoted HTML attribute value (esc plus the quote). */
export function escAttr(s: any) {
  return esc(s).replace(/"/g, '&quot;');
}

// A cross-module member's LINKED binding name (module-link.ts) is
// `module$field`, `$`-joined so it can't collide with a source
// identifier. That separator is an internal wiring detail; the DAG
// node for the same member already displays it dotted (`module.field`,
// engine/dag.ts), so any user-facing label does the same conversion.
// No ordinary binding name contains `$`, so this is a no-op elsewhere.
export function displayBindingName(name: any): any {
  return typeof name === 'string' && name.indexOf('$') !== -1
    ? name.replace(/\$/g, '.')
    : name;
}

/**
 * Look up the doc-comment carried by a named binding, the same source
 * the DAG hover tooltip reads (`dag.ts`'s `doc: node.doc || null`).
 */
function docForBinding(ctx: any, bindingName: any): { markup: string; lines: string[] } | null {
  if (!bindingName || !ctx || !ctx.currentState || !ctx.currentState.data
      || !ctx.currentState.data.nodes) return null;
  const nodes = ctx.currentState.data.nodes;
  for (let i = 0; i < nodes.length; i++) {
    if (nodes[i].id === bindingName) return nodes[i].doc || null;
  }
  return null;
}

/**
 * Render a binding's doc-comment math into `hostEl` when it carries
 * `$...$` content, via the same marked+temml pipeline the DAG tooltip
 * uses (`renderDoc`, which owns all escaping — never innerHTML anything
 * else here). Returns true when a title was rendered, so callers can
 * skip the slot entirely and leave the plain-text label as it was —
 * a binding with no math stays exactly as it rendered before.
 */
export function renderDocTitle(ctx: any, hostEl: HTMLElement, bindingName: any): boolean {
  const doc = docForBinding(ctx, bindingName);
  if (!doc || !doc.lines || !doc.lines.some(function(l) { return l.indexOf('$') >= 0; })) return false;
  const html = renderDoc(doc as any);
  if (!html) return false;
  hostEl.innerHTML = html;
  return true;
}

export function truncateExpr(expr: any) {
  if (!expr) return '';
  // Truncate array literals: [1, 2, 3, ..., 8, 9, 10]
  const arrMatch = expr.match(/^\\[(.+)\\]$/);
  if (arrMatch) {
    const items = arrMatch[1].split(/\\s*,\\s*/);
    if (items.length > 6) {
      const head = items.slice(0, 3).join(', ');
      const tail = items.slice(-3).join(', ');
      return '[' + head + ', \u2026, ' + tail + ']';
    }
  }
  // Truncate other long expressions in the middle
  if (expr.length > 80) {
    return expr.slice(0, 38) + ' \u2026 ' + expr.slice(-38);
  }
  return expr;
}

/**
 * True when every sample equals the first one. Catches:
 *   - literal bindings (c = 5.0)
 *   - derived constants (d = c + 1) — same value at every i
 *   - aliases to constants
 *   - degenerate distributions (e.g. Normal(0, 0))
 * Plotting a histogram for these is just a single tall bar; render
 * the scalar value as text instead. The check is O(n) but n=5000
 * floats is sub-millisecond.
 */
export function samplesAreConstant(samples: any) {
  if (!samples || samples.length === 0) return false;
  const v = samples[0];
  for (let i = 1; i < samples.length; i++) if (samples[i] !== v) return false;
  return true;
}

export function formatScalar(v: any) {
  if (!Number.isFinite(v)) return String(v);
  if (Number.isInteger(v)) return String(v);
  return String(parseFloat(v.toPrecision(4)));
}

export function formatComplexScalar(re: any, im: any) {
  const imv = im === 0 ? 0 : im;            // normalise -0 → 0
  const sign = imv < 0 ? ' - ' : ' + ';
  return formatScalar(re) + sign + formatScalar(Math.abs(imv)) + ' i';
}

export function complexReBadge() {
  const b = document.createElement('span');
  b.textContent = 'complex — showing Re(z)';
  b.title = 'This binding is complex-valued; the histogram is its '
    + 'real part. Modulus / Im / Argand views are planned.';
  b.style.padding = '0.15em 0.6em';
  b.style.borderRadius = '3px';
  b.style.fontSize = '0.92em';
  b.style.background = 'var(--vscode-badge-background, #4d4d4d)';
  b.style.color = 'var(--vscode-badge-foreground, #fff)';
  return b;
}

export function formatArrayParts(parts: any, fullLength: any, maxShown: any) {
  const max = maxShown == null ? 8 : maxShown;
  const n = parts.length;
  if (fullLength == null) fullLength = n;
  if (n <= max) return '[' + parts.join(', ') + ']';
  const headN = 3, tailN = 1;
  const head = parts.slice(0, headN);
  const tail = parts.slice(n - tailN, n);
  // No "(length N)" suffix — see formatValue array branch for
  // rationale. Keeping both array-formatters in sync.
  return '[' + head.join(', ') + ', …, ' + tail.join(', ') + ']';
}

export function formatArrayWithEllipsis(values: any, maxShown: any) {
  const parts = new Array(values.length);
  for (let i = 0; i < values.length; i++) parts[i] = formatScalar(values[i]);
  return formatArrayParts(parts, values.length, maxShown);
}

/**
 * Pretty-print a FlatPIR IR node as canonical FlatPPL surface
 * syntax. Used by the fixed-Dirac viewer path to render the
 * value argument of `Dirac(value = ...)` without evaluating it
 * (since the value may be non-scalar — record, array — that
 * the engine's main-thread evaluator can't materialise without
 * running the worker).
 *
 * Handles the IR shapes the value-position of a fixed binding
 * can plausibly take: literals, named constants (pi, inf),
 * binding refs, unary neg of literals, vector / record literals.
 * Anything more exotic (calls into transcendental ops, etc.)
 * gets a placeholder "<op>(…)" so the surface form stays
 * legible without claiming false precision.
 */
export function formatIRValue(ir: any): any {
  if (!ir) return '?';
  if (ir.kind === 'lit')   return formatScalar(ir.value);
  if (ir.kind === 'const') return ir.name; // pi / e / inf / true / false
  if (ir.kind === 'ref') {
    return (ir.ns && ir.ns !== 'self' ? ir.ns + '.' : '') + ir.name;
  }
  if (ir.kind === 'call' && ir.op === 'neg' && ir.args && ir.args.length === 1) {
    return '-' + formatIRValue(ir.args[0]);
  }
  if (ir.kind === 'call' && ir.op === 'vector' && Array.isArray(ir.args)) {
    return '[' + ir.args.map(formatIRValue).join(', ') + ']';
  }
  if (ir.kind === 'call' && ir.op === 'record') {
    const entries: string[] = [];
    const kwargs = ir.kwargs || {};
    for (const k in kwargs) {
      entries.push(k + ' = ' + formatIRValue(kwargs[k]));
    }
    return 'record(' + entries.join(', ') + ')';
  }
  if (ir.kind === 'call' && ir.op === 'tuple' && Array.isArray(ir.args)) {
    return '(' + ir.args.map(formatIRValue).join(', ') + ')';
  }
  if (ir.kind === 'call' && ir.op) {
    // Generic call: op(arg1, arg2, k=v) — useful for
    // fchain-style nestings without committing to a precise
    // pretty-print of unknown ops.
    const parts: string[] = [];
    if (Array.isArray(ir.args)) {
      for (let i = 0; i < ir.args.length; i++) parts.push(formatIRValue(ir.args[i]));
    }
    const kw = ir.kwargs || {};
    for (const k2 in kw) parts.push(k2 + ' = ' + formatIRValue(kw[k2]));
    return ir.op + '(' + parts.join(', ') + ')';
  }
  return '?';
}

export function formatValue(v: any, opts: any) {
  if (typeof v === 'number')  return formatScalar(v);
  if (typeof v === 'boolean') return String(v);
  if (typeof v === 'string')  return JSON.stringify(v);
  if (v == null)              return 'null';
  // Note: keep as `let`, not `const` — `const` makes TS treat this as a
  // narrowing alias (any → any[] | ArrayBufferView) which then breaks the
  // generic-indexing v[i] and v.length uses below.
  let isArrayLike = Array.isArray(v) || ArrayBuffer.isView(v);
  if (isArrayLike) {
    const len = v.length;
    const max = (opts && opts.maxArray) || 8;
    if (len <= max) {
      const parts = new Array(len);
      for (let i = 0; i < len; i++) parts[i] = formatValue(v[i], opts);
      return '[' + parts.join(', ') + ']';
    }
    const headN = 3, tailN = 1;
    const head = new Array(headN);
    for (let hi = 0; hi < headN; hi++) head[hi] = formatValue(v[hi], opts);
    const tail = new Array(tailN);
    for (let ti = 0; ti < tailN; ti++) {
      tail[ti] = formatValue(v[len - tailN + ti], opts);
    }
    // Ellipsis form drops the explicit "(length N)" suffix —
    // panes are often narrow and the elided "…" already signals
    // the array continues. Callers that need the count can
    // surface it separately (the corner-plot axis labels and
    // the info panel both already do).
    return '[' + head.join(', ') + ', …, ' + tail.join(', ') + ']';
  }
  if (typeof v === 'object') {
    const keys = Object.keys(v);
    const entries = new Array(keys.length);
    for (let k = 0; k < keys.length; k++) {
      entries[k] = keys[k] + ' = ' + formatValue(v[keys[k]], opts);
    }
    return 'record(' + entries.join(', ') + ')';
  }
  return String(v);
}

export function formatLogTotalmass(logTotalmass: any) {
  if (!Number.isFinite(logTotalmass)) {
    return logTotalmass === -Infinity ? '0 (zero mass)' : null;
  }
  if (Math.abs(logTotalmass) < 1e-9) return null;   // ≈ normalized
  // Float64 representable: ~ log(Number.MAX_VALUE) ≈ 709.78. Use a
  // tighter range so the linear form stays human-readable; outside
  // that, render in exp(...) form which stays meaningful at any
  // scale.
  if (Math.abs(logTotalmass) <= 12) {
    const linear = Math.exp(logTotalmass);
    if (linear >= 0.01 && linear < 10000) return linear.toPrecision(4);
    return linear.toExponential(3);
  }
  return 'exp(' + (logTotalmass >= 0 ? '+' : '') + logTotalmass.toPrecision(5) + ')';
}

/**
 * Tooltip text for the quality-readout span. Spells out the
 * diagnostic ingredients so a hover gives the full picture.
 */
export function qualityTooltip(q: any) {
  const parts = [
    'Importance-sampling quality: ' + q.label,
    '',
    'Kish ESS: ' + Math.round(q.ess).toLocaleString('en-US')
      + ' / ' + q.N.toLocaleString('en-US')
      + ' (' + (q.ratio * 100).toFixed(1) + '%)',
  ];
  if (Number.isFinite(q.kHat)) {
    parts.push('PSIS k̂: ' + q.kHat.toFixed(3)
      + '  (≤0.5 finite variance · ≤0.7 usable · >1 untrustworthy)');
  } else {
    parts.push('PSIS k̂: not applicable (unweighted measure)');
  }
  parts.push('Max single-atom weight: ' + (q.wmax * 100).toFixed(2) + '%');
  parts.push('Effective DOF (estimate): ' + q.dof);
  return parts.join('\n');
}

export function measureAtomCount(measure: any): any {
  // Record / tuple measures have no top-level .samples; pull
  // length from any sub-measure's samples — all components share
  // the same atom count by construction.
  if (measure.fields) {
    const anyKey = Object.keys(measure.fields)[0];
    return anyKey ? measureAtomCount(measure.fields[anyKey]) : 0;
  }
  if (Array.isArray(measure.elems) && measure.elems.length > 0) {
    return measureAtomCount(measure.elems[0]);
  }
  // Array-shape measure: samples is a flat atom-major buffer of
  // length N × stride (e.g. iid(Normal, 10) at N=100k → buffer
  // length 1M, dims=[10]). Divide out the stride so N reads as
  // 100,000, not 1,000,000. Scalar measures have no dims (or
  // dims=[]) and pass through unchanged.
  if (measure.samples) {
    if (measure.dims && measure.dims.length > 0) {
      const stride = measure.dims.reduce(function(p: any, n: any) { return p * n; }, 1);
      return stride > 0 ? measure.samples.length / stride : 0;
    }
    return measure.samples.length;
  }
  return 0;
}

export function formatCount(n: any) {
  // Integer-formatted count with thousands separators.
  return Math.round(n).toLocaleString('en-US');
}

export function formatSampleCount(n: any) {
  if (n > 0 && Math.floor(n) === n) {
    const lg = Math.log10(n);
    if (lg >= 2 && Number.isInteger(lg)) {
      let sup = '';
      const s = String(lg);
      for (let i = 0; i < s.length; i++) {
        sup += '⁰¹²³⁴⁵⁶⁷⁸⁹'[+s[i]];
      }
      return '10' + sup;
    }
  }
  return formatCount(n);
}

export function hexToRgba(hex: any, alpha: any) {
  const m = /^#([0-9a-f]{6})$/i.exec(hex);
  if (!m) return hex;
  const n = parseInt(m[1], 16);
  const r = (n >> 16) & 0xff, g = (n >> 8) & 0xff, b = n & 0xff;
  return 'rgba(' + r + ',' + g + ',' + b + ',' + alpha + ')';
}

/**
 * Wrap a Philox state in a closure that returns U(0,1) uniforms,
 * matching the "() => number" callback shape that
 * empirical.systematicResample / multinomialResample expect.
 * Used for deterministic main-thread resampling under a
 * per-binding seed (currently: superpose).
 *
 * Same-engine RNG as the worker's sampleN, but instantiated locally
 * so empirical.js stays dep-free of rng.js — visualPanel does
 * the wiring at the call site.
 */
export function makeMainThreadPrng(seed: any) {
  let state = FlatPPLEngine.rng.stateFromKey(seed);
  return function() {
    const pair = FlatPPLEngine.rng.nextUniform(state);
    state = pair[1];
    return pair[0];
  };
}

/**
 * Common echarts zoom config — mouse-wheel + drag zoom on x via
 * the inside-type dataZoom, plus a top-left toolbox button for
 * rectangle-select zoom and a reset button. y-axis stays fixed:
 * zooming probability values alone is rarely useful and the
 * rectangle-select would otherwise need a second click to reset
 * each axis.
 *
 * filterMode 'none' keeps out-of-window data rendered (just
 * clipped) so panning is smooth.
 *
 * Returned fresh each call so the caller can pass to setOption.
 */
export function plotZoomOptions(fg: any) {
  return {
    dataZoom: [
      { type: 'inside', xAxisIndex: 0, filterMode: 'none' },
    ],
    toolbox: {
      show: true,
      left: 51, top: 1, padding: 1,
      itemSize: 14,
      iconStyle: { borderColor: fg, opacity: 0.55 },
      emphasis: { iconStyle: { borderColor: fg, opacity: 1 } },
      feature: {
        dataZoom: {
          yAxisIndex: 'none',
          title: { zoom: 'Zoom rectangle', back: 'Reset zoom' },
        },
        restore: { title: 'Reset' },
      },
    },
  };
}

/**
 * Enumerate the plottable scalar leaves of a multivariate
 * EmpiricalMeasure, with display labels and synthetic per-axis
 * sample arrays.
 *
 *   - record fields with scalar samples → axis with the field name.
 *   - record fields with array samples → one axis per array slot,
 *     labelled "field[i]" (1-indexed per spec §03 line 148);
 *     the per-axis samples array is a strided extract from the
 *     atom-major buffer.
 *   - top-level array measures → one axis per slot, labelled
 *     "[i]" (the binding name itself shows up in the bubble).
 *
 * Strided extracts allocate fresh Float64Arrays — small (~N
 * elements) so cheap; gives downstream code the same scalar-shape
 * Float64Array regardless of whether the source was a flat record
 * field or a column of an iid array.
 */
export function listScalarAxes(measure: any): Array<{ key: string; label: string; samples: Float64Array }> {
  const out: Array<{ key: string; label: string; samples: Float64Array }> = [];
  function walk(m: any, prefix: string): void {
    if (m.fields) {
      const ks = Object.keys(m.fields);
      for (var i = 0; i < ks.length; i++) {
        walk(m.fields[ks[i]], prefix ? (prefix + '.' + ks[i]) : ks[i]);
      }
      return;
    }
    if (m.shape === 'tuple' && Array.isArray(m.elems)) {
      // Positional analogue of record. 1-indexed component
      // labels per FlatPPL convention (xs[1], xs[2], ...).
      for (let ti = 0; ti < m.elems.length; ti++) {
        var label = (prefix ? prefix : '') + '[' + (ti + 1) + ']';
        walk(m.elems[ti], label);
      }
      return;
    }
    if (m.component) {
      // An archived trace is contiguous. Ask only for components the
      // view actually reads, without rebuilding a row-major array.
      const width = m.dims?.reduce((p:number, n:number) => p*n, 1) ?? 1;
      for (let slot = 0; slot < width; slot++) {
        const key = m.dims ? prefix + '[' + (slot + 1) + ']' : prefix;
        out.push({ key, label:key, get samples() { return m.component(slot); } });
      }
      return;
    }
    if (m.shape === 'array' && m.samples instanceof Float64Array && m.dims) {
      // Total inner stride per atom = prod(dims).
      const k = m.dims.reduce(function(p: any, n: any) { return p * n; }, 1);
      const N = m.samples.length / k;
      for (let slot = 0; slot < k; slot++) {
        // Stride-extract slot j across atoms.
        const col = new Float64Array(N);
        for (var i = 0; i < N; i++) col[i] = m.samples[i * k + slot];
        // 1-indexed labels per FlatPPL convention.
        var label = (prefix ? prefix : '') + '[' + (slot + 1) + ']';
        out.push({ key: label, label: label, samples: col });
      }
      return;
    }
    if (m.samples instanceof Float64Array) {
      // Plain scalar leaf.
      out.push({ key: prefix, label: prefix, samples: m.samples });
    }
  }
  walk(measure, '');
  return out;
}

/** Posterior aliases and normalizations have the same continuous sampling target. */
/** Backends that sample a prepared continuous target; they mirror the engine's GRADIENT_METHODS. */
export const GRADIENT_BACKENDS = ['nuts', 'mala', 'balls', 'pathfinder', 'mclmc', 'svgd', 'mgvi', 'geovi', 'laplace', 'nested-laplace', 'inla'];

export function defaultAcceptance(backend: string) {
  return backend === 'nuts' ? 0.9 : backend === 'mala' ? 0.7 : null;
}

export function isGradientPosterior(ctx: Ctx, name: string | null): boolean {
  return !!posteriorDerivation(ctx, name);
}

/** Find the posterior whose retained atoms also belong to an alias or normalization. */
export function posteriorDerivation(ctx: Ctx, name: string | null): any {
  const derivations = ctx.derivationsState?.derivations;
  let normalized = false;
  while (name && derivations) {
    const d: any = derivations[name];
    if (d?.kind === 'bayesupdate') return d;
    if (!normalized && d?.kind === 'weighted'
        && (d.isLog || ctx.derivationsState?.bindings.get(name)?.ir?.op === 'logweighted')) return d;
    if (d?.kind !== 'alias' && d?.kind !== 'normalize') break;
    if (d.kind === 'normalize') normalized = true;
    name = d.from;
  }
  return null;
}

/**
 * Walk the derivation chain for a measure binding to find the
 * value-typed binding it's mathematically equivalent to (if any).
 * Two equivalence forms after engine canonicalisation:
 *
 *   m = lawof(observed_data)   → derivation 'alias' to observed_data
 *   m = Dirac(observed_data)   → derivation 'sample' on Dirac IR
 *                                whose kwargs.value is a ref to
 *                                observed_data
 *
 * Both routes resolve to 'observed_data' here. Composes through
 * multiple alias hops; cycle-guarded.
 *
 * Returns null when the chain doesn't bottom out on a single
 * named value-typed source binding (e.g. Dirac(value = literal),
 * Dirac(value = inline-call), or a non-degenerate sample step).
 * The caller then falls through to the existing dispatch.
 */
export function resolveMeasureAlias(name: any, derivations: any, bindings: any) {
  if (!derivations || !bindings) return null;
  const seen = new Set<any>();
  let cur = name;
  while (cur && !seen.has(cur)) {
    seen.add(cur);
    const d = derivations[cur];
    if (!d) return null;
    if (d.kind === 'alias') { cur = d.from; continue; }
    // Engine-canonicalised Dirac with a ref to a known binding
    // → follow the ref. Anything else (literal value, inline
    // expression, non-Dirac sample) terminates the resolution.
    if (d.kind === 'sample' && d.distIR
        && d.distIR.kind === 'call' && d.distIR.op === 'Dirac'
        && d.distIR.kwargs && d.distIR.kwargs.value) {
      const v = d.distIR.kwargs.value;
      if (v.kind === 'ref' && v.ns === 'self' && bindings.has(v.name)) {
        cur = v.name;
        continue;
      }
    }
    break;
  }
  return cur === name ? null : cur;
}

export function domainBoundsText(kwargOrder: string[], ranges: Record<string, { lo: number; hi: number }> | null | undefined, setNames: Record<string, string> | null | undefined): string {
  const parts: string[] = [];
  for (let i = 0; i < kwargOrder.length; i++) {
    const k = kwargOrder[i];
    const r = ranges && ranges[k];
    if (r) {
      parts.push(k + ' ∈ [' + formatScalar(r.lo) + ', ' + formatScalar(r.hi) + ']');
    } else if (setNames && setNames[k]) {
      parts.push(k + ' ∈ ' + setNames[k]);
    }
  }
  return parts.length ? parts.join(', ') : '(no range)';
}

// A number literal as written, with an optional leading minus: `-3.0`
// parses as a unary negation of the literal `3.0`.
export function isNumberLiteralNode(v: any): boolean {
  if (!v) return false;
  if (v.type === 'NumberLiteral') return true;
  return v.type === 'UnaryExpr' && v.op === '-' && !!v.operand && v.operand.type === 'NumberLiteral';
}

// The source text of a number or boolean literal node, verbatim, so an
// unedited field keeps its spelling (`3.0` stays real, `3` stays integer).
export function literalSourceText(v: any): string | null {
  if (!v) return null;
  if (v.type === 'NumberLiteral') return v.raw != null ? String(v.raw) : String(v.value);
  if (v.type === 'BoolLiteral') return v.value ? 'true' : 'false';
  if (isNumberLiteralNode(v)) return '-' + literalSourceText(v.operand);
  return null;
}

// The value of a number literal node, negated literals included; else null.
export function literalNumberValue(v: any): number | null {
  if (!isNumberLiteralNode(v)) return null;
  return v.type === 'NumberLiteral' ? v.value : -v.operand.value;
}

export function isPersistableSetField(v: any) {
  if (!v) return false;
  if (v.type === 'CallExpr' && v.callee && v.callee.name === 'interval'
      && Array.isArray(v.args) && v.args.length === 2
      && isNumberLiteralNode(v.args[0])
      && isNumberLiteralNode(v.args[1])) return true;
  if (v.type === 'Identifier' && KNOWN_NAMED_SETS[v.name]) return true;
  // `cartpow(<base>, <n>)` for array-typed inputs: accept when the
  // base is itself a persistable scalar set field and the count is
  // a positive integer literal.
  if (v.type === 'CallExpr' && v.callee && v.callee.name === 'cartpow'
      && Array.isArray(v.args) && v.args.length === 2
      && v.args[1].type === 'NumberLiteral'
      && Number.isInteger(v.args[1].value)
      && v.args[1].value > 0
      && isPersistableSetField(v.args[0])) return true;
  return false;
}

// Recognised cartprod named-set identifiers (the bareword form a
// FlatPPL domain may use, e.g. `cartprod(x = reals, y = posreals)`).
// Used by isPersistableSetField above. Defined as a module-private
// const — not exported because no other module reads it.
const KNOWN_NAMED_SETS: Record<string, number> = {
  reals: 1, posreals: 1, nonnegreals: 1, unitinterval: 1,
  integers: 1, posintegers: 1, nonnegintegers: 1, booleans: 1,
};

export function presetValuesText(values: unknown): string {
  const text = formatValue(values, undefined);
  if (text.indexOf('record(') === 0 && text.charAt(text.length - 1) === ')') {
    return text.slice('record('.length, -1);
  }
  return text;
}

export function defaultValueForLeafType(leafType: any) {
  if (!leafType) return 0;
  if (leafType.kind === 'scalar') {
    // Integer inputs default to 1, not 0: the dominant integer-input
    // role is a COUNT (an iid size `n = elementof(posintegers)`, a
    // trial count) where 0 is out-of-domain (posintegers) or a
    // degenerate empty product — it silently broke the k_model_n
    // kernel plot (`iid(…, 0)` declines the applied-kernel route and
    // the fallback error is cryptic). 1 is valid for posintegers,
    // nonnegintegers, and plain integers alike.
    if (leafType.prim === 'integer') return 1;
    if (leafType.prim === 'boolean') return false;
    return 0;
  }
  return 0;
}

/**
 * Structural default for a whole callable input type, used to seed the
 * env for an input no active preset covers. Mirrors the shape the
 * input-supply path then lowers via `substituteLocals`/`envValueToIR`:
 *
 *   - scalar / any / dynamic  → `defaultValueForLeafType` (a scalar)
 *   - record                  → a plain object of per-field defaults
 *   - static-shape array      → a flat Array of per-element defaults
 *
 * Recursive, so a record input like `pars = elementof(cartprod(a, b,
 * mu))` seeds `{a: 0, b: 0, mu: 0}` (a real default per field) rather
 * than a single scalar — which is what made the kernel body's
 * `pars.mu` crash with "get_field target is not a record". The real
 * parameter point comes from the `glob_pars` preset; this is just the
 * pre-selection placeholder so the binding plots at all.
 */
export function defaultValueForInputType(type: any): any {
  if (type && type.kind === 'record' && type.fields) {
    const rec: Record<string, any> = {};
    for (const f in type.fields) {
      if (!Object.prototype.hasOwnProperty.call(type.fields, f)) continue;
      rec[f] = defaultValueForInputType(type.fields[f]);
    }
    return rec;
  }
  if (type && type.kind === 'array' && Array.isArray(type.shape)
      && !type.shape.some((d: any) => d === '%dynamic')) {
    let n = 1;
    for (const d of type.shape) n *= d;
    const def = defaultValueForInputType(type.elem);
    return new Array(n).fill(def);
  }
  return defaultValueForLeafType(type);
}

/**
 * Total slot count of an array-typed callable input, or null if the
 * type isn't a statically-shaped array. Thin wrapper over engine's
 * `orchestrator.arrayInputLength` — single source of truth in the
 * engine (where it's tested in isolation), re-surfaced here as the
 * usual viewer import path so callers don't have to thread
 * FlatPPLEngine through util.ts consumers.
 */
export function arrayInputLength(type: any): number | null {
  return FlatPPLEngine.orchestrator.arrayInputLength(type);
}

export function defaultRangeForLeafType(leafType: any) {
  if (leafType && leafType.kind === 'scalar' && leafType.prim === 'integer') {
    return [-10, 10];
  }
  return [-5, 5];
}

export function rangeFromSetDescriptor(descriptor: any) {
  if (!descriptor) return null;
  switch (descriptor.kind) {
    case 'interval':       return [descriptor.lo, descriptor.hi];
    case 'reals':          return [-5, 5];
    case 'posreals':       return [0.01, 5];
    case 'nonnegreals':    return [0, 5];
    case 'unitinterval':   return [0, 1];
    case 'integers':       return [-10, 10];
    case 'posintegers':    return [1, 20];
    case 'nonnegintegers': return [0, 20];
    case 'booleans':       return [0, 1];
    default:               return null;
  }
}

export function filterOverrideToAxes(override: any, axisKwargs: any, key: any) {
  if (!override) return null;
  const src = override[key] || {};
  const dst: Record<string, any> = {};
  let kept = false;
  for (const k in src) {
    if (!Object.prototype.hasOwnProperty.call(src, k)) continue;
    if (!axisKwargs.has(k)) continue;
    dst[k] = src[k];
    kept = true;
  }
  if (!kept) return null;
  const out = Object.assign({}, override);
  out[key] = dst;
  return out;
}

export function bubbleMemberIds(r: any, allReifications: any) {
  const ids: Record<string, boolean> = {};
  for (let i = 0; i < r.kernel.length; i++) ids[r.kernel[i]] = true;
  for (let j = 0; j < allReifications.length; j++) {
    const r2 = allReifications[j];
    if (r2 === r || !ids[r2.name]) continue;
    for (let k = 0; k < r2.kernel.length; k++) ids[r2.kernel[k]] = true;
  }
  return ids;
}


/** Fixed column tuples and tables have a row axis, not a posterior draw axis. */
export function hasRows(ctx: Ctx, measure: any): boolean {
  return !!measure?.dataset || measure?.shape === 'table' || measure?.__table__ === true
    || ctx.currentPlotPlan?.mode === 'tuple';
}
