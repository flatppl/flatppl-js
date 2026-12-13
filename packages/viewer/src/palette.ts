// @ts-check
// @flatppl/viewer — palette-driven node colour helpers —
//
// resolveNodeColor / colorForBinding look up colours from the
// per-mount ctx.PALETTE / ctx.PHASE_COLORS / ctx.TYPE_STYLE objects
// (built in mount's prologue). No external function dependencies.

/** @typedef {import('./types').Ctx} Ctx */

/**
 * Single source of truth for "what colour does this node get?".
 * Used by the DAG renderer, the plot-view colorForBinding lookup,
 * and the reification-bubble fill so all three views stay coherent.
 *
 * Decision tree:
 *   kind === 'kernel'         → kernelof teal (overrides type)
 *   kind === 'measure'        → lawof blue   (overrides type)
 *   type ∈ {'draw', 'call'}   → ctx.PHASE_COLORS[phase]   (value node)
 *   else                      → ctx.TYPE_STYLE[type].color (structural)
 *
 * Inside a reification bubble, node.phase has already been
 * overridden to the scope-local phase by dag.js's
 * applyScopeLocalPhases — so the same theta1 reads stochastic in
 * the main view and parametric inside a kernel bubble.
 *
 * @param {Ctx} ctx
 * @param {{ kind?: string; type?: string; phase?: 'stochastic'|'parametric'|'fixed' }} node
 * @returns {string}
 */
import type { Ctx } from './types';

type Palette = Record<string, string>;

export const DARK_PALETTE: Palette = {
  phaseStochastic: '#B39DDB', phaseParametric: '#4DD0E1', phaseFixed: '#90A4AE',
  measure: '#42A5F5', kernel: '#26A69A', fn: '#66BB6A',
  likelihood: '#EF9A9A', bayesupdate: '#FFAB91', module: '#80CBC4',
  table: '#A1887F', unknown: '#BDBDBD', drawEdge: '#7E57C2',
  fixedInk: '#90A4AE',
};

// Blue inputs, pink draws and soft white fixed values. Fills carry dark labels.
// A soft white line does not show on the light ground, so plots of a
// fixed value use `fixedInk`.
export const LIGHT_PALETTE: Palette = {
  phaseStochastic: '#F5A9B8', phaseParametric: '#5BCEFA', phaseFixed: '#F4F1F6',
  measure: '#4FA3DD', kernel: '#7C8FD9', fn: '#B58AD6',
  likelihood: '#E0709C', bayesupdate: '#E58FB0', module: '#B9C7F0',
  table: '#C2A6B4', unknown: '#C9C5CE', drawEdge: '#B0245F',
  fixedInk: '#8D87A0',
};

// Colours of the graph that mark state, not a kind of node. They stay out of
// the palettes, so a plot colour that happens to equal one never follows them.
type Chrome = {
  boundary: string; unsupported: string; error: string; target: string; selected: string;
  edge: string; callEdge: string; nodeInk: string; nodeBorder: string;
  /** Outline of observed data beside a predictive plot. Empty: the text ink. */
  observed: string;
};
export const DARK_CHROME: Chrome = {
  boundary: '#FFD600', unsupported: '#FF8A65', error: '#E57373', target: '#1565C0', selected: '#2196F3',
  edge: '#999', callEdge: '#bbb', nodeInk: '#1a1a1a', nodeBorder: '#888', observed: '',
};
// The label ink has contrast 4.5 or more on every light fill.
export const LIGHT_CHROME: Chrome = {
  boundary: '#A8326A', unsupported: '#B26A00', error: '#C62828', target: '#0B6A94', selected: '#1783C4',
  edge: '#9A93A8', callEdge: '#BDB6C8', nodeInk: '#2f2a36', nodeBorder: '#8D87A0', observed: '#0B6A94',
};

export function graphChrome(ctx: Ctx): Chrome {
  return ctx.PALETTE === LIGHT_PALETTE ? LIGHT_CHROME : DARK_CHROME;
}

type Ramp = readonly string[];
// Signed values: low, zero, high.
const DARK_DIVERGING: Ramp = ['#3b6ad6', '#f4f4f4', '#d6543b'];
// The pale pair sits near zero. Deeper ends of the same hues keep large values apart.
const LIGHT_DIVERGING: Ramp = ['#1783C4', '#5BCEFA', '#faf8f9', '#F5A9B8', '#D6457E'];

/** The palette of the host theme. A host that names no theme keeps the dark set,
 *  which was the only palette before themes existed. */
export function paletteFor(doc: Document | null | undefined): Palette {
  if (!doc) return DARK_PALETTE;
  const body = doc.body && doc.body.classList;
  const light = (doc.documentElement && doc.documentElement.dataset
      && doc.documentElement.dataset.theme === 'light')
    || !!(body && (body.contains('vscode-light') || body.contains('vscode-high-contrast-light')));
  return light ? LIGHT_PALETTE : DARK_PALETTE;
}

function recolor(color: string, next: Palette): string {
  if (typeof color !== 'string') return color;
  const wanted = color.toLowerCase();
  for (const palette of [DARK_PALETTE, LIGHT_PALETTE]) {
    for (const key in palette) {
      if (palette[key].toLowerCase() === wanted) return next[key];
    }
  }
  return color;
}

/** A colour that was read from either palette, in the current palette.
 *  Plots and graph nodes keep the colour they were built with. */
export function themedColor(ctx: Ctx, color: string): string {
  return recolor(color, ctx.PALETTE);
}

// Distribution strokes use the first two Compare series colours, independent of graph node fills.
const DARK_PLOT = { distribution: '#7fdafa', quantile: '#ffabc9' };
const LIGHT_PLOT = { distribution: '#09769c', quantile: '#b02465' };
export function plotInk(ctx: Ctx) {
  return ctx.PALETTE === LIGHT_PALETTE ? LIGHT_PLOT : DARK_PLOT;
}

/** A plot colour in the current palette. */
export function plotColor(ctx: Ctx, color: string): string {
  // A renderer that runs without a mount has no palette to follow.
  if (!ctx.PALETTE) return color;
  if (color === DARK_PLOT.distribution || color === LIGHT_PLOT.distribution) return plotInk(ctx).distribution;
  if (color === DARK_PLOT.quantile || color === LIGHT_PLOT.quantile) return plotInk(ctx).quantile;
  const themed = recolor(color, ctx.PALETTE);
  return themed === ctx.PALETTE.phaseFixed ? ctx.PALETTE.fixedInk : themed;
}

/** The colour ramp for signed values in the current palette. */
export function divergingRamp(ctx: Ctx): string[] {
  return divergingRampOf(ctx.PALETTE);
}

/** The same ramp for a renderer that holds a palette and no mount. */
export function divergingRampOf(palette: Palette): string[] {
  return [...(palette === LIGHT_PALETTE ? LIGHT_DIVERGING : DARK_DIVERGING)];
}

// Unsigned values: low to high. Low sits near the page ground in both themes.
const DARK_SEQUENTIAL: Ramp = ['#1a1d2e', '#4b6aa8', '#a8c4e8'];
const LIGHT_SEQUENTIAL: Ramp = ['#f4f1f6', '#8FD3F4', '#1783C4'];

/** The colour ramp for unsigned values in a palette. */
export function sequentialRampOf(palette: Palette): string[] {
  return [...(palette === LIGHT_PALETTE ? LIGHT_SEQUENTIAL : DARK_SEQUENTIAL)];
}

/** A ramp built under either theme, in the current palette. Other ramps stay. */
export function themedRamp(ctx: Ctx, ramp: string[]): string[] {
  const same = (known: Ramp) => known.length === ramp.length
    && known.every((color, i) => color.toLowerCase() === String(ramp[i]).toLowerCase());
  if (same(DARK_DIVERGING) || same(LIGHT_DIVERGING)) return divergingRamp(ctx);
  if (same(DARK_SEQUENTIAL) || same(LIGHT_SEQUENTIAL)) return sequentialRampOf(ctx.PALETTE);
  return ramp;
}

/** Point the mount at the host theme's palette. Returns whether it changed. */
export function applyPalette(ctx: Ctx, doc: Document): boolean {
  const next = paletteFor(doc);
  if (ctx.PALETTE === next) return false;
  ctx.PALETTE = next;
  ctx.PHASE_COLORS = {
    stochastic: next.phaseStochastic, parametric: next.phaseParametric, fixed: next.phaseFixed,
  };
  ctx.DRAW_EDGE_COLOR = next.drawEdge;
  for (const type in ctx.TYPE_STYLE || {}) {
    ctx.TYPE_STYLE[type].color = recolor(ctx.TYPE_STYLE[type].color, next);
  }
  // The #info .phase-* tag rules read these, so the stylesheet holds no second copy.
  const style = doc.documentElement.style;
  style.setProperty('--phase-stochastic', next.phaseStochastic);
  style.setProperty('--phase-parametric', next.phaseParametric);
  style.setProperty('--phase-fixed', next.phaseFixed);
  return true;
}

export function resolveNodeColor(ctx: Ctx, node: any) {
  if (node.kind === 'kernel')  return ctx.TYPE_STYLE.kernelof.color;
  if (node.kind === 'measure') return ctx.TYPE_STYLE.lawof.color;
  const ts = (node.type && ctx.TYPE_STYLE[node.type]) || ctx.TYPE_STYLE.unknown;
  if (node.type === 'draw' || node.type === 'call') {
    return (node.phase && (ctx.PHASE_COLORS as any)[node.phase]) || ts.color;
  }
  return ts.color;
}

/**
 * @param {Ctx} ctx
 * @param {string} bindingName
 * @returns {string}
 */
export function colorForBinding(ctx: Ctx, bindingName: any) {
  if (ctx.currentState && ctx.currentState.data && ctx.currentState.data.nodes) {
    const nodes = ctx.currentState.data.nodes;
    for (let i = 0; i < nodes.length; i++) {
      if (nodes[i].id === bindingName) return plotColor(ctx, resolveNodeColor(ctx, nodes[i]));
    }
  }
  // Fallback when the plot is updating ahead of the DAG (rare, but
  // possible during config-update reflows). currentBindings has
  // .type but not .kind/.phase, so resolveNodeColor naturally
  // degrades to the type colour.
  const binding = ctx.currentBindings && ctx.currentBindings.get(bindingName);
  return plotColor(ctx, resolveNodeColor(ctx, { type: (binding && binding.type) || 'draw' }));
}
