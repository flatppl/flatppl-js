// @flatppl/viewer — DAG (cytoscape) layer —
//
// initCy builds the cytoscape instance + style stanzas + tap/dbltap/
// hover/zoom handlers; renderDAG repopulates from a parsed module's
// data; focusNode / enterModuleView are the navigation entry points
// (drill into sub-DAGs / back to the module overview);
// drawReificationLassos draws the bubblesets around reification
// groups; teardownBubbles tears them down on free-event. The small
// info-bar helpers (showNodeInfo, updateHeader, updateBackBtn) live
// here too — they're only called from the DAG event handlers.

import { selectFromGesture, updatePlotForBinding } from './render-plot.js';
import { $, bubbleMemberIds, esc, hexToRgba, truncateExpr } from './util.js';
import { renderDoc } from './markdown.js';
import { paintCode } from './code-highlight.js';
import { graphChrome, resolveNodeColor, themedColor } from './palette.js';
import { errorsForBinding, saveViewState, applyPanelLayout } from './render-frame.js';
import { formatDiagnosticMessage } from './diagnostics.js';
import { libraryReady, loadLibrary } from './libraries.js';
import type { Ctx } from './types';
// The `load_module` registry entry for a DAG node, if it is a user
// module-load binding with a resolved path (spec §04) — the handle for
// cross-module navigation. Returns null for any other node.
function _loadModuleEntry(ctx: Ctx, nodeId: any): { path: string } | null {
  const reg = ctx.currentLoweredModule && ctx.currentLoweredModule.moduleRegistry;
  const e = reg && reg[nodeId];
  return (e && e.kind === 'load_module' && e.path) ? e : null;
}

// Per-character label width used to size a node (see renderDAG's
// `width`). Node sizing only — deliberately generous, and NOT usable for
// locating anything inside the label: the render font is proportional, so
// at 13px Helvetica a 17-character label measures ~103px against this
// estimate's 153px. The glyph region is measured instead (see
// glyphStartOffset).
const LABEL_CHAR_PX = 9;

// Left-hand slop on the measured glyph region. Absorbs the sub-pixel gap
// between the glyph's advance width and its inked extent so a click that
// looks like it landed on the glyph's left edge still counts.
export const GLYPH_SLOP_PX = 5;

export const GLYPH_COLLAPSED = '⊞';
export const GLYPH_EXPANDED = '⊟';

/**
 * The clickable collapse/expand glyph appended to every reification
 * anchor's label. A collapsed anchor carries its drop count after the
 * glyph. The two leading spaces separate it from the binding name and
 * are not part of the hit target.
 */
export function anchorGlyphSuffix(collapsed: boolean, dropCount: number): string {
  return '  ' + (collapsed ? GLYPH_COLLAPSED + String(dropCount) : GLYPH_EXPANDED);
}

/**
 * Where an anchor's glyph region starts, as an offset from the node's
 * centre in model pixels. Both widths must come from measuring the real
 * render font — anything estimated per character drifts, because the font
 * is proportional and the ⊞/⊟ glyphs are wider than a letter.
 *
 * The label is centre-aligned, so its right edge sits at
 * `centre + labelWidth / 2` however wide the node itself is, and the
 * glyph is the tail of that text.
 */
export function glyphStartOffset(
  labelWidth: number,
  glyphWidth: number,
  slop: number = GLYPH_SLOP_PX,
): number {
  return labelWidth / 2 - glyphWidth - slop;
}

/**
 * True when a tap landed on an anchor's glyph. Cytoscape gives a node no
 * sub-element hit targets, so the region is bounded by the measured glyph
 * start (`glyphStartOffset`, stamped on the node as `glyphStart`) on the
 * left and the node's own right edge on the right. Running to the edge
 * rather than to the end of the text keeps the target generous — the
 * border a collapsed anchor draws is inside the region, not shaved off it
 * — and puts every miss on the label side, where the click keeps its
 * select-and-plot meaning.
 *
 * `pos` and `box` are both cytoscape model coordinates, so the test is
 * zoom- and pan-independent. A null `glyphStart` means the node has no
 * glyph.
 */
export function hitsAnchorGlyph(
  pos: { x: number; y: number },
  box: { x1: number; x2: number; y1: number; y2: number },
  glyphStart: number | null,
): boolean {
  if (glyphStart == null) return false;
  if (pos.y < box.y1 || pos.y > box.y2) return false;
  return pos.x >= (box.x1 + box.x2) / 2 + glyphStart && pos.x <= box.x2;
}

// Canvas 2D context kept for text measurement, created on first use.
// `null` once we know we cannot have one (no document, no 2d context) so
// the failed lookup is not retried per node per render.
let _labelMetrics: any;

/**
 * Measure `text` in the font cytoscape renders node labels in. The font
 * is read back off a live node rather than restated here, so a style
 * change cannot silently desynchronise the hit region from the glyph the
 * user sees. Returns null when no canvas is available (non-browser test
 * env), which leaves the anchor without a glyph region — shift+click
 * still toggles.
 */
export function measureLabelPx(node: any, text: string): number | null {
  if (_labelMetrics === undefined) {
    _labelMetrics = null;
    if (typeof document !== 'undefined') {
      const canvas = document.createElement('canvas');
      if (canvas && typeof canvas.getContext === 'function') {
        _labelMetrics = canvas.getContext('2d') || null;
      }
    }
  }
  if (!_labelMetrics) return null;
  _labelMetrics.font = node.style('font-size') + ' ' + node.style('font-family');
  return _labelMetrics.measureText(text).width;
}

/**
 * Stamp every reification anchor with its measured `glyphStart`. Runs
 * after the nodes are in the graph, because the measurement needs each
 * node's resolved label font, which only exists once cytoscape owns the
 * element.
 */
export function stampGlyphRegions(cy: any): void {
  cy.nodes().forEach(function(node: any) {
    const glyph = node.data('glyph');
    if (!glyph) return;
    const labelW = measureLabelPx(node, String(node.data('label') || ''));
    const glyphW = measureLabelPx(node, glyph);
    if (labelW == null || glyphW == null) return;
    node.data('glyphStart', glyphStartOffset(labelW, glyphW));
  });
}

const LONG_TYPE_LENGTH = 100;

// Keep the controls in the bottom row while the extra content opens above
// them. The choice belongs to the viewer, so it survives a change of node.
function compactInfo(info: HTMLElement, help?: HTMLElement) {
  const bar = document.createElement('div');
  bar.className = 'info-bar';
  const details = document.createElement('div');
  details.id = 'binding-details';
  const infer = info.querySelector('.infer');
  if (infer) details.append(infer);
  const toggle = document.createElement('button');
  toggle.id = 'details-toggle';
  toggle.type = 'button';
  toggle.textContent = 'Details';
  toggle.setAttribute('aria-controls', details.id);
  bar.append(...info.children, toggle);
  if (help) {
    const link = help.querySelector('a');
    if (link) {
      link.title = link.textContent || '';
      link.textContent = 'Spec ↗';
      bar.append(link);
    }
    details.append(help);
  }
  info.append(details, bar);

  // The pane can shrink independently of the window. Repeat only the
  // parts that no longer fit, or the expression when it is all we have.
  const label = bar.querySelector<HTMLElement>('.row');
  const expr = bar.querySelector<HTMLElement>('.expr, .hint');
  const clipped = (el: Element) => !el.clientWidth || el.scrollWidth > el.clientWidth;
  function showOverflow() {
    if (!bar.isConnected) {
      observer.disconnect();
      return;
    }
    details.querySelectorAll('.row, .expr, .hint').forEach(el => el.remove());
    if (expr && (clipped(expr) || (!infer && !help))) details.prepend(expr.cloneNode(true));
    if (label && Array.from(label.children).some(clipped)) {
      details.prepend(label.cloneNode(true));
    }
  }
  const observer = new ResizeObserver(showOverflow);
  function setOpen(open: boolean) {
    info.classList.toggle('details-open', open);
    toggle.setAttribute('aria-pressed', String(open));
    details.hidden = !open;
    if (open) observer.observe(bar);
    else observer.disconnect();
  }
  toggle.onclick = () => setOpen(!info.classList.contains('details-open'));
  info.onkeydown = event => {
    if (event.key === 'Escape' && !details.hidden) {
      setOpen(false);
      toggle.focus();
    }
  };
  setOpen(info.classList.contains('details-open'));
}

function showHint(ctx: Ctx, hint: string) {
  const info = $('info');
  info.innerHTML = '<span class="hint">' + hint + '</span>';
  if (ctx.host.compactInfo) compactInfo(info);
}

export function showNodeInfo(ctx: Ctx, d: any) {
  const phase = d.phase || 'unknown';
  const phaseTag = '<span class="phase phase-' + esc(phase) + '">' + esc(phase) + ' phase</span>';
  let unsupportedRow = '';
  if (d.unsupported) {
    let msg = 'disintegration unresolved: ' + esc(d.unsupportedReason || '');
    if (d.unsupportedDetail) msg += ' — ' + esc(d.unsupportedDetail);
    unsupportedRow = '<div class="expr info-unsupported">' + msg + '</div>';
  }
  // Type-error row(s). Drawn in the same red as the node border so
  // the visual link reads at a glance. Each diagnostic gets its own
  // line — a single binding can pick up several mismatches if its
  // RHS has multiple bad arg positions.
  let errorRow = '';
  const errors = errorsForBinding(ctx, d.id);
  if (errors && errors.length > 0) {
    for (let i = 0; i < errors.length; i++) {
      errorRow += '<div class="expr" style="color:var(--vscode-errorForeground, #f48771);">' + esc(formatDiagnosticMessage(errors[i].message)) + '</div>';
    }
  }
  // Construction kind (binding.type — draw, lawof, call, …) is
  // intentionally omitted: the expression always starts with the
  // operator, and the DAG node's shape + color already encodes
  // the same axis. The inferred FlatPIR type/shape carries
  // strictly richer information (structural result type) and
  // takes that pill's slot.
  const inferredType = d.inferredType || '';
  let inferTag = '';
  if (inferredType.length > LONG_TYPE_LENGTH) {
    inferTag = '<details class="infer"><summary>Inferred type</summary>'
      + '<div class="infer-detail">' + esc(inferredType) + '</div></details>';
  } else if (inferredType) {
    inferTag = '<span class="infer">' + esc(inferredType) + '</span>';
  }
  // A `load_module` node is navigable — surface that it opens another
  // file on double-click (spec §04 cross-module navigation).
  let moduleRow = '';
  const modEntry = _loadModuleEntry(ctx, d.id);
  if (modEntry) {
    moduleRow = '<div class="expr info-module">↳ loaded module — '
      + 'double-click to open ' + esc(modEntry.path) + '</div>';
  }
  const info = $('info');
  info.innerHTML = '<div class="row"><span class="name">' + esc(d.label) + '</span>'
    + phaseTag
    + inferTag + '</div>';
  const exprRow = document.createElement('div');
  exprRow.className = 'expr';
  info.appendChild(exprRow);
  paintCode(exprRow, d.expr || '');
  info.insertAdjacentHTML('beforeend', moduleRow + unsupportedRow + errorRow);
  const value = ctx.currentBindings?.get(d.id)?.node?.value;
  const help = value && ctx.currentBindings ? ctx.host.bindingHelp?.(value, ctx.currentBindings) : undefined;
  // Diagnostics and module navigation must stay visible without a click.
  if (ctx.host.compactInfo && !moduleRow && !unsupportedRow && !errorRow) {
    compactInfo(info, help);
  } else if (help) {
    info.appendChild(help);
  }
}

export function updateHeader(ctx: Ctx, data: any) {
  const el = $('header-expr');
  // Module view: no per-node target; just label the view.
  if (ctx.currentState && ctx.currentState.targetName === ctx.MODULE_TARGET) {
    el.innerHTML = '<span class="target-name">module</span>';
    return;
  }
  let target: any = null;
  for (let i = 0; i < data.nodes.length; i++) {
    if (data.nodes[i].isTarget) { target = data.nodes[i]; break; }
  }
  if (!target) { el.innerHTML = ''; return; }
  const name = target.label || target.id;
  const expr = truncateExpr(target.expr);
  el.textContent = '';
  const nameEl = document.createElement('span');
  nameEl.className = 'target-name';
  nameEl.textContent = name;
  el.appendChild(nameEl);
  if (!expr) return;
  const eq = document.createElement('span');
  eq.className = 'target-eq';
  eq.textContent = '=';
  el.appendChild(eq);
  const exprEl = document.createElement('span');
  el.appendChild(exprEl);
  paintCode(exprEl, expr);
}

export function updateBackBtn(ctx: Ctx) {
  $('back-btn').style.display = ctx.history.length > 0 ? 'block' : 'none';
}

export function teardownBubbles(ctx: Ctx) {
  if (!ctx.bb) return;
  ctx.bb.getPaths().forEach(function(p: any) {
    p.update = function() {};
    ctx.bb.removePath(p);
  });
  ctx.cy.elements().forEach(function(el: any) { el.removeScratch('bubbleSets'); });
}

export function initCy(ctx: Ctx) {
  ctx.cy = cytoscape({
    container: $('cy'),
    style: [
      {
        selector: 'node',
        style: {
          'label': 'data(label)',
          'text-valign': 'center',
          'text-halign': 'center',
          'font-size': '13px',
          // Each theme's ink keeps its darkest fill at 4.5:1 or more.
          'color': () => graphChrome(ctx).nodeInk,
          'background-color': 'data(color)',
          'shape': 'data(shape)',
          'width': 'data(width)',
          'height': 36,
          'border-width': 2,
          'border-color': () => graphChrome(ctx).nodeBorder,
        }
      },
      {
        // Reification anchor nodes — bindings that head a
        // reification group (lawof / functionof / kernelof / fn
        // with internal kernel members). They sit at the entrance
        // of their bubble; the translucent fill + same-color
        // border read as belonging to the bubble rather than
        // floating inside it.
        //
        // Selecting on the engine-computed isReifAnchor flag
        // (rather than nodeType alone) excludes synthesized
        // measure bindings that happen to have type=lawof but no
        // visible bubble (e.g. prior2 = lawof(disintegrate(…))
        // where disintegrate produces a closed-form rewrite, no
        // new scope to render). Those fall through to the default
        // solid fill — same visual treatment as joint_model and
        // other measure-producing operations without a bubble.
        selector: 'node[?isReifAnchor]',
        style: {
          'background-color': 'data(color)',
          'background-opacity': 0.18,
          'border-color': 'data(color)',
          'border-width': 1.5,
          // The fill is a faint tint of the pane, so the label takes the
          // host's text colour. The node colour on its own tint reached
          // only 1.6-4.2:1.
          'color': () => ctx.graphInk || '#333',
        }
      },
      {
        selector: 'node[?isBoundary]',
        style: {
          'border-color': () => graphChrome(ctx).boundary,
          'border-width': 3,
          'border-style': 'dashed',
        }
      },
      {
        // Disintegration result whose Plan came back Unsupported —
        // the trace through it is the user's literal source, not a
        // structural decomposition. Dotted orange border distinguishes
        // it from boundary inputs (dashed yellow) and target (solid blue).
        selector: 'node[?unsupported]',
        style: {
          'border-color': () => graphChrome(ctx).unsupported,
          'border-width': 3,
          'border-style': 'dotted',
        }
      },
      {
        // Bindings with analyzer-level error diagnostics (typeinfer
        // mismatch, undefined ref, etc.) get a solid red border.
        // Distinct from the dashed yellow boundary and dotted orange
        // unsupported markers so the three semantic signals don't
        // collide visually.
        selector: 'node[?hasError]',
        style: {
          'border-color': () => graphChrome(ctx).error,
          'border-width': 3,
          'border-style': 'solid',
        }
      },
      {
        selector: 'node[?isTarget]',
        style: {
          'border-color': () => graphChrome(ctx).target,
          'border-width': 4,
        }
      },
      {
        selector: 'edge',
        style: {
          'width': 2,
          'line-color': () => graphChrome(ctx).edge,
          'target-arrow-color': () => graphChrome(ctx).edge,
          'target-arrow-shape': 'triangle',
          'curve-style': 'bezier',
          'arrow-scale': 1.0,
        }
      },
      {
        selector: 'edge[edgeType = "call"]',
        style: {
          'line-style': 'dashed',
          'line-dash-pattern': [6, 4],
          'line-color': () => graphChrome(ctx).callEdge,
          'target-arrow-color': () => graphChrome(ctx).callEdge,
          'width': 1.5,
        }
      },
      {
        // Draw edges: the boundary between deterministic and
        // stochastic. Solid line in a darker purple than the
        // node fill so it reads boldly as a line; thicker than
        // dataflow edges so the eye lands on where stochasticity
        // enters the model.
        selector: 'edge[edgeType = "draw"]',
        style: {
          'line-color': () => ctx.DRAW_EDGE_COLOR,
          'target-arrow-color': () => ctx.DRAW_EDGE_COLOR,
          'width': 2.5,
        }
      },
      {
        // Hidden edges — present so dagre uses them for layout, but
        // not rendered (the enclosing bubble conveys the relation).
        selector: 'edge[?hidden]',
        style: {
          'visibility': 'hidden',
        }
      },
      {
        // Tether: faint connection from a reified value to its
        // reification node. Same kernel-internal flow as the hidden
        // edges, but drawn so you can see what is being reified.
        // Labeled with the reification keyword (lawof / functionof /
        // kernelof / fn) so the operation is legible without having
        // to read the target node.
        selector: 'edge[edgeType = "tether"]',
        style: {
          'line-color': function(ele: any) { return ele.target().data('color') || '#aaa'; },
          'opacity': 0.6,
          'width': 1.5,
          'target-arrow-shape': 'none',
          'curve-style': 'straight',
          'label': 'data(tetherLabel)',
          'font-size': '10px',
          'font-style': 'italic',
          'color': function(ele: any) { return ele.target().data('color') || '#aaa'; },
          // Full text opacity overrides the edge's 0.6 — the line stays
          // faint, the label reads as bright as a node label.
          'text-opacity': 1,
          // Center the label on the line and let an opaque background
          // pad visually break the line at the label — the tether
          // appears to connect into the lawof/kernelof/… box on both
          // sides, like a labeled link in an electrical schematic.
          // Literal hex (not a CSS var) — cytoscape draws on HTML canvas
          // and cannot resolve "var(--name)" values, so a CSS variable
          // would silently fall back to a transparent background and
          // let the line show through.
          'text-rotation': 'autorotate',
          'text-background-color': '#1e1e1e',
          'text-background-opacity': 1,
          'text-background-padding': '2px',
          'text-background-shape': 'roundrectangle',
          'text-border-width': 1,
          'text-border-color': function(ele: any) { return ele.target().data('color') || '#aaa'; },
          'text-border-opacity': 0.6,
        }
      },
      {
        selector: 'node:selected',
        style: {
          'border-color': () => graphChrome(ctx).selected,
          'border-width': 3,
          'overlay-opacity': 0,
        }
      },
      {
        // Collapsed reification anchor: its bubble's members are hidden
        // behind it (see renderDAG's `dropped` map). Double border reads
        // as "this node stands in for a container", distinct from the
        // thin translucent isReifAnchor treatment an expanded anchor gets.
        // Listed after node[?isReifAnchor] so border-width/style here win
        // on a node matching both selectors.
        selector: 'node[?collapsed]',
        style: {
          'border-style': 'double',
          'border-width': 7,
        }
      },
    ],
    elements: [],
    layout: { name: 'preset' },
    wheelSensitivity: 2,
  });
  ctx.cy.on('pan zoom', () => {
    if (!ctx._fittingGraph) ctx.graphAutoFit = false;
  });

  if (typeof ctx.cy.bubbleSets === 'function') {
    // bubblesets uses one scratch key per cytoscape node; when paths
    // share nodes (e.g. theta1 belongs to both prior and forward_kernel),
    // their cached geometry stomps on each other and one path goes empty
    // on update. Workaround: tear down and rebuild all paths on drag
    // release, rAF-batched. Updates skipped during drag for snappiness.
    ctx.bb = ctx.cy.bubbleSets({ interactive: false });
    let bbRedrawScheduled = false;
    ctx.cy.on('free', 'node', function() {
      if (!ctx.bb || bbRedrawScheduled || !ctx.currentState) return;
      bbRedrawScheduled = true;
      requestAnimationFrame(function() {
        bbRedrawScheduled = false;
        if (ctx.currentState) drawReificationLassos(ctx, ctx.currentState.data);
      });
    });
  }

  // Ctrl/Cmd+click: jump to source.
  // Plain click: select the node — info bar updates AND the plot
  // panel re-targets to this binding. The plot follows the
  // selection rather than the DAG's terminal target so users can
  // explore the graph node-by-node and read each binding's
  // distribution in place.
  ctx.cy.on('tap', 'node', function(evt: any) {
    const oe = evt.originalEvent;
    // Shift+click on a reification anchor (collapsed or not) toggles
    // its bubble's collapse state and re-renders. Plain tap keeps its
    // select-and-plot meaning below; dbltap keeps drill-in — neither
    // is touched by this gesture.
    if (oe && oe.shiftKey) {
      const d = evt.target.data();
      if (d.collapsed || d.isReifAnchor) {
        toggleReification(ctx, d.id);
      }
      return;
    }
    if (oe && (oe.ctrlKey || oe.metaKey)) {
      const line = evt.target.data('line');
      if (line >= 0) {
        if (ctx.host.revealSourceLine) ctx.host.revealSourceLine(line);
      }
      return;
    }
    const d = evt.target.data();
    // Plain click on the ⊞/⊟ glyph at the right end of a reification
    // anchor's label toggles that one bubble. Anywhere else on the node
    // keeps the select-and-plot meaning below.
    if ((d.collapsed || d.isReifAnchor)
        && hitsAnchorGlyph(evt.position, evt.target.boundingBox(),
                           d.glyphStart == null ? null : d.glyphStart)) {
      toggleReification(ctx, d.id);
      return;
    }
    showNodeInfo(ctx, d);
    // Cross-module member node (spec §04, "Stochastic boundary": only
    // fixed/parametric members are reachable across the boundary, so
    // this always lands on the profile or fixed-value paths, never a
    // sampled histogram). `moduleMember` is also stamped on an ORDINARY
    // top-level alias of a member (`f_b = common.f_b`, for dbltap's
    // drill-in) — that node's id is its own plain name and it's already
    // a key in ctx.currentBindings, so it must NOT take this branch; only
    // the anonymous `module.field` access node (id === the dotted form)
    // has no such key. buildPlotPlan/updatePlotForBinding resolve THAT
    // one against the LINKED binding graph instead, under its
    // `module$field` name (module-link.ts), via a shallow ctx clone. The
    // clone's writes (currentPlotPlan etc.) don't touch the real ctx, so
    // the DAG's own selection/back-stack state is untouched — this is a
    // one-off side-plot, not a navigation. It is not reported through
    // host.onSelect: the linked name is no binding of the model another
    // window holds.
    const mm = d.moduleMember;
    if (mm && mm.module && d.id === mm.module + '.' + mm.field && ctx.currentLinkedBindings) {
      const linkedName = mm.module + '$' + mm.field;
      updatePlotForBinding({ ...ctx, currentBindings: ctx.currentLinkedBindings, executionOwner: ctx }, linkedName);
      return;
    }
    // Always re-target the plot to whatever the user clicked. For
    // synthetic nodes (anonymous inline expressions, placeholders,
    // holes — recognised by ':' in the id) there's no binding to
    // sample, so updatePlotForBinding ends up rendering a
    // "Not plottable" placeholder. Either way the plot reflects
    // the current selection rather than a stale earlier focus.
    selectFromGesture(ctx, d.id);
  });

  ctx.cy.on('tap', function(evt: any) {
    if (evt.target === ctx.cy) {
      showHint(ctx, ctx.HINT);
    }
  });

  // Double-click: drill into node's sub-DAG. Handled locally — the
  // webview owns the parsed bindings and recomputes the sub-DAG itself
  // (no host round-trip). Title sync to the editor still goes via a
  // postMessage to the host since the title is on the VS Code panel.
  ctx.cy.on('dbltap', 'node', function(evt: any) {
    const node = evt.target;
    const nodeId = node.data('id');
    // Don't drill into synthetic nodes (placeholder/hole inputs).
    if (nodeId.indexOf(':') !== -1) return;
    // A cross-module member node (`common.f_a`) OR a bare alias of one
    // (`f_b = common.f_b`): double-click drills INTO the loaded module's
    // DAG focused on that member (spec §04) — as if its source were opened
    // and DAG-view selected for it. The owning module's resolved path
    // comes from the moduleRegistry keyed by the member's module name.
    // Drilling INTO a loaded module pushes the loader's CURRENT state first so
    // the in-DAG back-button can return here: the host's openModule REPLACES
    // the model (web router / VS Code editor) and its cross-model re-render
    // does NOT push (the hosts pass pushHistory=false on that re-render), so
    // without this the loader drops out of history and there's no way back.
    const pushLoaderState = function () {
      if (ctx.currentState) {
        ctx.history.push(ctx.currentState);
        if (ctx.history.length > ctx.HISTORY_CAP) ctx.history.shift();
      }
    };
    const mm = node.data('moduleMember');
    if (mm && mm.module && ctx.host && typeof ctx.host.openModule === 'function') {
      const owner = _loadModuleEntry(ctx, mm.module);
      if (owner) { pushLoaderState(); ctx.host.openModule(owner.path, mm.field); return; }
    }
    // The `load_module` binding itself: drill into the WHOLE loaded module
    // (no member focus). A module boundary has no sub-DAG in the primary
    // graph; the resolved path is the bundle / router key from lowering.
    const modEntry = _loadModuleEntry(ctx, nodeId);
    if (modEntry && ctx.host && typeof ctx.host.openModule === 'function') {
      pushLoaderState(); ctx.host.openModule(modEntry.path);
      return;
    }
    focusNode(ctx, nodeId, /* pushHistory */ true);
    if (ctx.host.setTitle) ctx.host.setTitle(nodeId);
  });

  const tip = $('tooltip');
  // Hover-intent delay before the tooltip appears. The doc-comment now renders
  // as full HTML/MathML, so the tooltip can be large enough to sit over the
  // node beneath; an INSTANT pop made neighbouring nodes hard to aim at while
  // moving the cursor across to click one. (#tooltip is pointer-events:none so
  // it never eats the click — this is purely about it not flashing in the way.)
  const TOOLTIP_DELAY_MS = 450;
  let tipTimer: any = null;
  function hideTip() {
    if (tipTimer) { clearTimeout(tipTimer); tipTimer = null; }
    tip.style.display = 'none';
  }
  ctx.cy.on('mouseover', 'node', function(evt: any) {
    const d = evt.target.data();
    const expr = d.expr || '';
    const doc = d.doc;
    const hasDoc = doc && Array.isArray(doc.lines) && doc.lines.length > 0;
    if (!expr && !hasDoc) return;
    if (tipTimer) clearTimeout(tipTimer);
    const pos = evt.renderedPosition;  // node position; stable until a viewport move (which hides the tip)
    tipTimer = setTimeout(function() {
      tipTimer = null;
      const cyEl = $('cy');
      if (!cyEl) return;  // viewer torn down mid-hover
      // Tooltip shows the existing `label = expr` line on top; the attached
      // doc-comment renders below in dimmer styling (spec §04
      // §sec:documentation). The doc body goes through marked + Temml (see
      // markdown.ts) so `**bold**`, lists, code, and math render as
      // HTML/MathML. The `label = expr` line is FlatPPL source: paintCode
      // highlights it with text nodes only, so identifier-derived strings
      // cannot smuggle HTML.
      tip.textContent = '';
      if (expr) {
        const exprLine = document.createElement('div');
        exprLine.className = 'tooltip-expr';
        paintCode(exprLine, d.label ? (d.label + ' = ' + expr) : expr);
        tip.appendChild(exprLine);
      }
      if (hasDoc) {
        const docBlock = document.createElement('div');
        docBlock.className = 'tooltip-doc';
        const html = renderDoc(doc);
        if (html) docBlock.innerHTML = html;
        else      docBlock.textContent = doc.lines.join('\n');
        tip.appendChild(docBlock);
      }
      tip.style.display = 'block';
      const cRect = cyEl.getBoundingClientRect();
      let tx = pos.x + cRect.left + 12;
      let ty = pos.y + cRect.top - 30;
      if (tx + tip.offsetWidth > cRect.right - 8) tx = cRect.right - tip.offsetWidth - 8;
      if (ty < cRect.top + 4) ty = pos.y + cRect.top + 16;
      tip.style.left = tx + 'px';
      tip.style.top = ty + 'px';
    }, TOOLTIP_DELAY_MS);
  });
  ctx.cy.on('mouseout', 'node', hideTip);
  ctx.cy.on('viewport', hideTip);
}

export function drawReificationLassos(ctx: Ctx, data: any) {
  if (!ctx.bb || !data.reifications) return;
  teardownBubbles(ctx);

  for (let k = 0; k < data.reifications.length; k++) {
    const r = data.reifications[k];
    if (r.kernel.length < 2) continue;
    if (!ctx.TYPE_STYLE[r.type]) continue;
    // Collapsed: its members aren't in the graph to lasso around.
    if (ctx.collapsedReifications.has(r.name)) continue;
    // Same colour the bubble's reification node would get — keeps
    // bubble fill, bubble stroke, and node fill in lockstep.
    const bubbleColor = resolveNodeColor(ctx, r);

    const memberIds = bubbleMemberIds(r, data.reifications);
    var nodes = ctx.cy.collection();
    for (const memId in memberIds) {
      nodes = nodes.union(ctx.cy.getElementById(memId));
    }
    // Hidden edges (visibility:hidden) can return undefined endpoints,
    // which silently corrupts bubblesets' potential field — exclude.
    const edges = ctx.cy.edges().filter(function(e: any) {
      return nodes.contains(e.source())
        && nodes.contains(e.target())
        && !e.data('hidden');
    });
    const avoid = ctx.cy.nodes().difference(nodes);

    ctx.bb.addPath(nodes, edges, avoid, {
      // virtualEdges: connect spatially-disconnected member groups via
      // routed connectors. Required for kernels spread across the
      // canvas — marching squares only traces one component per call.
      virtualEdges: true,
      style: {
        fill: hexToRgba(bubbleColor, 0.12),
        stroke: bubbleColor,
        strokeWidth: '1.5px',
        strokeOpacity: '0.7',
      },
    });
  }
}

/**
 * Flip one reification anchor's collapse state and re-render the
 * currently focused sub-DAG. No-op with no current view (nothing to
 * re-render against).
 */
export function toggleReification(ctx: Ctx, anchorName: string): void {
  if (ctx.collapsedReifications.has(anchorName)) ctx.collapsedReifications.delete(anchorName);
  else ctx.collapsedReifications.add(anchorName);
  saveViewState(ctx);
  if (ctx.currentState) renderDAG(ctx, ctx.currentState.data);
}

/**
 * Toolbar collapse-all / expand-all: acts on every reification
 * anchor in the currently rendered sub-DAG (not the whole model —
 * consistent with renderDAG itself only ever seeing one sub-DAG's
 * `data.reifications` at a time).
 */
export function toggleAllReifications(ctx: Ctx, collapse: boolean): void {
  if (!ctx.currentState || !ctx.currentState.data.reifications) return;
  const reifications = ctx.currentState.data.reifications;
  for (let i = 0; i < reifications.length; i++) {
    const name = reifications[i].name;
    if (collapse) ctx.collapsedReifications.add(name);
    else ctx.collapsedReifications.delete(name);
  }
  saveViewState(ctx);
  renderDAG(ctx, ctx.currentState.data);
}

/**
 * Follow a chain of dropped-member -> anchor mappings to the
 * surviving anchor at its end. A collapsed reification's anchor can
 * itself be a member of an OUTER collapsed reification — e.g.
 * phase_weight ⊃ intensity_fn ⊃ angular_tensors in
 * dminus-to-3pi-amplitude.flatppl, where each anchor is directly
 * listed as a member of the one enclosing it. A single-hop
 * `dropped.get(id)` stops at `intensity_fn`, which is itself dropped
 * under `phase_weight` — pure-testable seam for the #176 regression
 * (a dangling edge crashed cytoscape's whole render).
 */
export function resolveDroppedChain(dropped: Map<string, string>, id: string): string {
  let cur = id;
  let hops = 0;
  while (dropped.has(cur) && hops < dropped.size + 1) {
    cur = dropped.get(cur) as string;
    hops++;
  }
  return cur;
}

/**
 * Rewrite a collapsed sub-DAG's edges through `dropped` (chain-
 * resolved via resolveDroppedChain) so every endpoint that used to
 * point into a hidden bubble member now points at the surviving
 * anchor instead. A self-edge produced by both endpoints resolving to
 * the same anchor is dropped (the bubble it explained is gone).
 * Duplicate (source, target, edgeType) triples produced by collapsing
 * distinct member-to-member edges into one anchor-to-anchor edge are
 * deduped. Finally, ANY edge whose resolved endpoint still isn't in
 * `survivingNodeIds` is dropped rather than kept — cytoscape throws
 * hard on a dangling edge and takes down the whole render, so a gap
 * in the drop/resolve accounting must fail quiet, not fail loud.
 */
export function rewriteEdgesForCollapse(
  edges: Array<{ source: string; target: string; edgeType: string; [extra: string]: any }>,
  dropped: Map<string, string>,
  survivingNodeIds: Set<string>,
): Array<{ source: string; target: string; edgeType: string; [extra: string]: any }> {
  const seenEdgeKeys = new Set<string>();
  const out: Array<{ source: string; target: string; edgeType: string; [extra: string]: any }> = [];
  for (let i = 0; i < edges.length; i++) {
    const e = edges[i];
    const src = resolveDroppedChain(dropped, e.source);
    const tgt = resolveDroppedChain(dropped, e.target);
    if (src === tgt) continue;
    if (!survivingNodeIds.has(src) || !survivingNodeIds.has(tgt)) continue;
    const key = src + '|' + tgt + '|' + e.edgeType;
    if (seenEdgeKeys.has(key)) continue;
    seenEdgeKeys.add(key);
    out.push(Object.assign({}, e, { source: src, target: tgt }));
  }
  return out;
}

/** Follow a host theme change in the canvas-drawn labels. */
export function setGraphInk(ctx: Ctx, foreground: string): void {
  if (!foreground || foreground === ctx.graphInk) return;
  ctx.graphInk = foreground;
  if (ctx.cy) ctx.cy.style().update();
}

/** Follow a palette change in place, so the layout, pan and zoom stay. */
export function repaintGraph(ctx: Ctx): void {
  if (!ctx.cy) return;
  ctx.cy.batch(() => {
    ctx.cy.nodes().forEach((node: any) => {
      const color = node.data('color');
      if (color) node.data('color', themedColor(ctx, color));
    });
  });
  ctx.cy.style().update();
  if (ctx.currentState && ctx.currentState.data) drawReificationLassos(ctx, ctx.currentState.data);
}

/** Fit large graphs, but keep small graphs at their normal drawing scale. */
export function fitGraph(ctx: Ctx): void {
  if (!ctx.cy || !ctx.cy.nodes().length) return;
  const width = ctx.cy.width(), height = ctx.cy.height();
  // A hidden pane has no size. Fit once it gets one.
  if (width <= 0 || height <= 0) { ctx.graphAutoFit = true; return; }
  ctx._fittingGraph = true;
  try {
    // A padding wider than half the pane gives a negative zoom, which
    // cytoscape clamps to its minimum: the graph vanishes in a short pane.
    ctx.cy.fit(undefined, Math.min(40, Math.floor(Math.min(width, height) / 8)));
    if (ctx.cy.zoom() > 1) { ctx.cy.zoom(1); ctx.cy.center(); }
    ctx.graphAutoFit = true;
  } finally {
    ctx._fittingGraph = false;
  }
}

/** Zoom around the pane's center. A manual viewport survives pane resizes. */
export function zoomGraph(ctx: Ctx, factor: number): void {
  if (!ctx.cy) return;
  ctx.graphAutoFit = false;
  ctx.cy.zoom({ level: Math.max(ctx.cy.minZoom(), Math.min(ctx.cy.maxZoom(), ctx.cy.zoom() * factor)),
    renderedPosition: { x: ctx.cy.width() / 2, y: ctx.cy.height() / 2 } });
}

const EMPTY_GRAPH_HINT = 'Add a binding to see its graph and plot.';

/** Render the latest requested graph once the graph library has loaded. */
function renderWhenGraphLibraryLoads(ctx: Ctx, data: any) {
  ctx.pendingDagData = data;
  loadLibrary('graph').then(function() {
    const latest = ctx.pendingDagData;
    ctx.pendingDagData = undefined;
    if (ctx.disposed || latest === undefined) return;
    renderDAG(ctx, latest);
    // The plot may have selected a default while the graph was loading.
    if (ctx.currentState?.targetName === ctx.MODULE_TARGET && ctx.currentPlotBindingName) {
      selectGraphNode(ctx, ctx.currentPlotBindingName);
    }
  }, function(err: any) {
    if (!ctx.disposed) $('info').textContent = err && err.message ? err.message : String(err);
  });
}

/** `flatppl_compat` names the language version, not part of the model, so
 *  the graph leaves it out unless it is the binding in focus. */
export function withoutCompatNode(data: any): any {
  const hide = (node: any) => node.id === 'flatppl_compat' && !node.isTarget;
  if (!data.nodes.some(hide)) return data;
  return {
    ...data,
    nodes: data.nodes.filter((node: any) => !hide(node)),
    edges: data.edges.filter((edge: any) => edge.source !== 'flatppl_compat' && edge.target !== 'flatppl_compat'),
  };
}

/** Restore selection without rebuilding the plot or reporting a tap. */
function selectGraphNode(ctx: Ctx, name: string): void {
  const node = ctx.cy && ctx.cy.getElementById(name);
  if (node && node.nonempty()) {
    ctx.cy.nodes(':selected').unselect();
    node.select();
    showNodeInfo(ctx, node.data());
  }
}

/** Select `name` in the graph and the plot, as a tap would, without
 *  reporting it to the host: the viewer chose it, not the user. */
export function selectDefaultNode(ctx: Ctx, name: string): void {
  selectGraphNode(ctx, name);
  updatePlotForBinding(ctx, name);
}

export function renderDAG(ctx: Ctx, data: any) {
  data = withoutCompatNode(data);
  if (!ctx.cy && libraryReady('graph')) initCy(ctx);
  updateHeader(ctx, data);
  $('graph-actions').hidden = data.nodes.length === 0;
  applyPanelLayout(ctx);
  if (!ctx.cy) {
    // An empty graph draws nothing, so the welcome screen loads no library.
    if (data.nodes.length > 0) renderWhenGraphLibraryLoads(ctx, data);
    else {
      ctx.pendingDagData = undefined;
      showHint(ctx, EMPTY_GRAPH_HINT);
    }
    return;
  }

  const elements: any[] = [];

  // Reification anchor names — bindings that head a reification
  // group (i.e. spawn a bubble with internal kernel members).
  // Used to gate the "hollow fill" cytoscape style: only nodes
  // that actually anchor a visible bubble get the translucent
  // treatment, so synthesized bindings like prior2 =
  // lawof(disintegrate(...)) (no internal scope, no bubble
  // drawn) render with the default solid measure style.
  const reifAnchorNames: Record<string, boolean> = {};
  if (data.reifications) {
    for (let ra = 0; ra < data.reifications.length; ra++) {
      reifAnchorNames[data.reifications[ra].name] = true;
    }
  }

  // Graph-view compactor: decide which reification bubbles render
  // collapsed. A bubble not yet decided this session defaults to
  // collapsed at >= 3 members (`_reifSeen` marks the decision so a
  // later re-render, e.g. after shift+click-expanding a *different*
  // anchor, doesn't reconsider this one). `dropped` maps every member
  // id hidden by a collapsed bubble to its anchor's name; moduleMember
  // nodes are excluded so cross-module drill-in targets stay tappable
  // even while their enclosing bubble is collapsed.
  const dropped: Map<string, string> = new Map();
  const nodeById: Record<string, any> = {};
  for (let ni2 = 0; ni2 < data.nodes.length; ni2++) nodeById[data.nodes[ni2].id] = data.nodes[ni2];
  if (data.reifications) {
    for (let rd = 0; rd < data.reifications.length; rd++) {
      const r = data.reifications[rd];
      if (!ctx._reifSeen.has(r.name)) {
        ctx._reifSeen.add(r.name);
        const memberCount = Object.keys(bubbleMemberIds(r, data.reifications)).length;
        if (memberCount >= 3) ctx.collapsedReifications.add(r.name);
      }
      if (!ctx.collapsedReifications.has(r.name)) continue;
      const memberIds = bubbleMemberIds(r, data.reifications);
      for (const memId in memberIds) {
        if (memId === r.name) continue;
        const n = nodeById[memId];
        if (n && n.moduleMember) continue;
        dropped.set(memId, r.name);
      }
    }
  }
  const collapseButton = document.getElementById('collapse-all-btn') as HTMLButtonElement | null;
  if (collapseButton) {
    const groups = data.reifications || [];
    const allCollapsed = groups.length > 0 && groups.every((group: any) => ctx.collapsedReifications.has(group.name));
    collapseButton.textContent = allCollapsed ? 'Expand all' : 'Collapse all';
    collapseButton.title = (allCollapsed ? 'Expand' : 'Collapse') + ' every reification bubble in view';
    collapseButton.disabled = !ctx.graphEnabled || groups.length === 0;
    collapseButton.hidden = groups.length === 0;
  }
  const dropCountByAnchor: Record<string, number> = {};
  dropped.forEach(function(_anchorName, memId) {
    const finalAnchor = resolveDroppedChain(dropped, memId);
    dropCountByAnchor[finalAnchor] = (dropCountByAnchor[finalAnchor] || 0) + 1;
  });

  for (let i = 0; i < data.nodes.length; i++) {
    const node = data.nodes[i];
    // Hidden behind a collapsed reification bubble it belongs to.
    if (dropped.has(node.id)) continue;
    const ts = ctx.TYPE_STYLE[node.type] || ctx.TYPE_STYLE.unknown;

    // Shape: type-driven (carries the structural info — what *kind*
    // of binding this is). The engine-computed reification kind
    // overrides for "functionof acting on a measure → render as a
    // kernel" so the user sees a kernel regardless of which
    // keyword they wrote.
    let shape = ts.shape;
    if (node.kind === 'kernel')      shape = 'round-hexagon';
    else if (node.kind === 'measure') shape = 'round-rectangle';

    const color = resolveNodeColor(ctx, node);
    // Anonymous nodes (inline-expression targets) have label === ''
    // deliberately and show their expression on hover only. Others
    // fall back to their id.
    let displayLabel = node.label === '' ? '' : (node.label || node.id);
    const isReifAnchor = !!reifAnchorNames[node.id];
    const collapsed = isReifAnchor && ctx.collapsedReifications.has(node.id);
    // Every anchor advertises the gesture: ⊞ with the drop count when
    // collapsed, ⊟ when expanded. `glyph` is the clickable tail of the
    // label; stampGlyphRegions measures it once the node is in the graph
    // and adds the `glyphStart` the tap hit-test needs.
    let glyph = '';
    if (isReifAnchor) {
      const suffix = anchorGlyphSuffix(collapsed, dropCountByAnchor[node.id] || 0);
      displayLabel = displayLabel + suffix;
      glyph = suffix.trim();
    }
    const width = displayLabel === ''
      ? 60
      : Math.max(displayLabel.length * 9 + 24, 60);
    elements.push({
      group: 'nodes',
      data: {
        id: node.id,
        label: displayLabel,
        color: color,
        shape: shape,
        nodeType: node.type,
        phase: node.phase || '',
        expr: node.expr || '',
        doc: node.doc || null,
        line: node.line != null ? node.line : -1,
        isBoundary: node.isBoundary || false,
        isTarget: node.isTarget || false,
        unsupported: !!node.unsupported,
        unsupportedReason: node.unsupportedReason || '',
        unsupportedDetail: node.unsupportedDetail || '',
        inferredType: node.inferredType || '',
        hasError: !!(node.errors && node.errors.length > 0),
        isReifAnchor: isReifAnchor,
        collapsed: collapsed,
        glyph: glyph,
        glyphStart: null,
        // Cross-module member node (spec §04): `{ module, field }` drill-in
        // target for the dbltap handler; null for ordinary bindings.
        moduleMember: node.moduleMember || null,
        width: width,
      },
    });
  }

  // For edges entering a reification node from inside its bubble:
  //   - if source is one of the reification's targets (the value being
  //     reified): keep visible but render as a faint "tether"
  //   - else (boundary arg or other kernel member): fully hide; the
  //     bubble already conveys that flow. Edge is kept in cy so dagre
  //     uses it for layout.
  const reifMembers: Record<string, Record<string, boolean>> = {}; // reifName -> {memberId: true}
  const reifTargets: Record<string, Record<string, boolean>> = {}; // reifName -> {targetId: true}
  if (data.reifications) {
    for (let ri = 0; ri < data.reifications.length; ri++) {
      const rf = data.reifications[ri];
      reifMembers[rf.name] = {};
      for (let mi = 0; mi < rf.kernel.length; mi++) reifMembers[rf.name][rf.kernel[mi]] = true;
      reifTargets[rf.name] = {};
      const ts2 = rf.targets || [];
      for (let ti = 0; ti < ts2.length; ti++) reifTargets[rf.name][ts2[ti]] = true;
    }
  }

  // Map binding name -> binding type, used to label tether edges with
  // the reification keyword (lawof / functionof / kernelof / fn).
  const typeByName: Record<string, string> = {};
  for (let ni = 0; ni < data.nodes.length; ni++) {
    typeByName[data.nodes[ni].id] = data.nodes[ni].type;
  }

  for (let j = 0; j < data.edges.length; j++) {
    const edge = data.edges[j];
    let edgeType = edge.edgeType || 'data';
    let hidden = false;
    const membersForTarget = reifMembers[edge.target];
    if (membersForTarget && membersForTarget[edge.source] && edge.source !== edge.target) {
      if (reifTargets[edge.target] && reifTargets[edge.target][edge.source]) {
        edgeType = 'tether';
      } else {
        hidden = true;
      }
    }
    let tetherLabel = '';
    if (edgeType === 'tether') {
      const t = typeByName[edge.target];
      if (t === 'lawof' || t === 'functionof' || t === 'kernelof'
          || t === 'fn' || t === 'bijection' || t === 'fchain') {
        tetherLabel = t;
      }
    }
    elements.push({
      group: 'edges',
      data: {
        source: edge.source,
        target: edge.target,
        edgeType: edgeType,
        hidden: hidden,
        tetherLabel: tetherLabel,
      },
    });
  }

  // Rewrite edges through `dropped` (chain-resolved) and drop any
  // edge a future gap in the accounting still leaves dangling — see
  // rewriteEdgesForCollapse's own doc comment for the #176 story.
  if (dropped.size > 0) {
    const survivingNodeIds = new Set<string>();
    const nodeElements: any[] = [];
    const edgeData: any[] = [];
    for (let ei = 0; ei < elements.length; ei++) {
      const el = elements[ei];
      if (el.group === 'nodes') { survivingNodeIds.add(el.data.id); nodeElements.push(el); }
      else edgeData.push(el.data);
    }
    const newEdgeData = rewriteEdgesForCollapse(edgeData, dropped, survivingNodeIds);
    elements.length = 0;
    for (let ei = 0; ei < nodeElements.length; ei++) elements.push(nodeElements[ei]);
    for (let ei = 0; ei < newEdgeData.length; ei++) elements.push({ group: 'edges', data: newEdgeData[ei] });
  }

  // Tear down old bubble paths BEFORE detaching elements so we can
  // clear scratch on still-attached cytoscape elements.
  teardownBubbles(ctx);
  ctx.cy.elements().remove();
  ctx.cy.add(elements);
  stampGlyphRegions(ctx.cy);

  // Dagre can spend minutes minimizing crossings on large graphs. A grid
  // keeps all bindings visible, even with thousands of nodes at one depth.
  if (elements.length > 1000) {
    const nodes = ctx.cy.nodes();
    const width = nodes.reduce((w: number, n: any) => Math.max(w, n.data('width')), 1);
    const aspect = ctx.cy.height() > 0 ? ctx.cy.width() / ctx.cy.height() : 1;
    const cols = Math.max(1, Math.round(Math.sqrt(nodes.length * aspect * nodes[0].height() / width)));
    ctx.cy.layout({ name: 'grid', cols, condense: true, animate: false, fit: false }).run();
  } else {
    ctx.cy.layout({
      name: 'dagre',
      rankDir: 'TB',
      nodeSep: 40,
      rankSep: 55,
      padding: 30,
      animate: false,
      fit: false,
    }).run();
  }

  fitGraph(ctx);
  drawReificationLassos(ctx, data);

  // Show details for the target node automatically (the cursor is already
  // on it in the source). Falls back to the hint if no target is present.
  const target = data.nodes.find(function(n: any) { return n.isTarget; });
  if (target) {
    showNodeInfo(ctx, {
      id: target.id,
      label: target.label || target.id,
      nodeType: target.type,
      phase: target.phase || '',
      expr: target.expr || '',
      inferredType: target.inferredType?.length > LONG_TYPE_LENGTH ? target.inferredType : '',
    });
  } else {
    showHint(ctx, data.nodes.length ? ctx.HINT : EMPTY_GRAPH_HINT);
  }
}

/**
 * Re-render the DAG focused on targetName using the cached bindings.
 * If pushHistory is true, the current view is pushed onto the back-
 * button stack first. If targetName is null, falls back to the last
 * binding in document order (the same default the extension ctx.host used
 * before this refactor).
 */
export function focusNode(ctx: Ctx, targetName: any, pushHistory: any) {
  if (!ctx.currentBindings) return;
  if (ctx.currentBindings.size === 0) { enterModuleView(ctx, pushHistory); return; }
  // No targetName supplied → prefer keeping the current focus.
  // This is the path used by source-only updates from the host
  // (the user is editing the RHS of the already-shown binding —
  // they don't want their place reset to "last binding"). Falls
  // through to the last binding when there's no prior focus or
  // the focused binding was deleted by the edit.
  if (!targetName) {
    if (ctx.currentState && ctx.currentBindings.has(ctx.currentState.targetName)) {
      targetName = ctx.currentState.targetName;
    } else {
      const allNames: string[] = [];
      ctx.currentBindings.forEach(function(_b: unknown, name: string) { allNames.push(name); });
      if (allNames.length === 0) return;
      targetName = allNames[allNames.length - 1];
    }
  }
  const dagData = FlatPPLEngine.computeSubDAG(ctx.currentBindings, targetName,
    { linkedBindings: ctx.currentLinkedBindings });
  if (!dagData) return;

  // History grows only when (a) the caller asked us to push, and
  // (b) the target actually changed from what's currently shown.
  //   - cursor moves / ctrl-click / drill-down → push (target moved)
  //   - source-only updates (RHS edits) → no-op (target preserved)
  //   - same-target refocus → no-op
  // Capped at HISTORY_CAP entries to bound memory: each entry holds
  // a sub-DAG's nodes + edges (~few KB), so a few hundred entries
  // is plenty for navigation but well below any pressure point. On
  // overflow we drop the oldest entry (FIFO trim) — going way back
  // is rare enough that this is the right trade-off.
  if (pushHistory && ctx.currentState && ctx.currentState.targetName !== targetName) {
    ctx.history.push(ctx.currentState);
    if (ctx.history.length > ctx.HISTORY_CAP) ctx.history.shift();
  }

  ctx.currentState = { data: dagData, targetName: targetName, path: ctx.currentPath };
  renderDAG(ctx, dagData);
  updateBackBtn(ctx);
  updatePlotForBinding(ctx, targetName);
  // Notify the host so any URL / panel state stays in sync with
  // the viewer's actual focus. Internal navigations (DAG node
  // clicks, double-clicks, "show whole module" toolbar) used to
  // diverge from the host's recorded target, which then leaked
  // back into the viewer when the host pushed a fresh
  // sourceUpdate carrying its (stale) target — e.g. typing in
  // an editor triggered a debounced update that yanked focus
  // back to a previous binding. With this call, host and viewer
  // share one target.
  if (ctx.host && typeof ctx.host.setTarget === 'function') {
    try { ctx.host.setTarget(targetName); } catch (_) {}
  }
}

/**
 * Render the module-level (multi-root) DAG. Plot pane shows a
 * "click a binding to plot it" message because there's no single
 * focused binding here. Pushes onto ctx.history when requested and
 * the previous view wasn't already the module view.
 */
export function enterModuleView(ctx: Ctx, pushHistory: any) {
  if (!ctx.currentBindings) return;
  const dagData = FlatPPLEngine.computeFullDAG(ctx.currentBindings,
    { linkedBindings: ctx.currentLinkedBindings });
  if (!dagData) return;

  if (pushHistory && ctx.currentState && ctx.currentState.targetName !== ctx.MODULE_TARGET) {
    ctx.history.push(ctx.currentState);
    if (ctx.history.length > ctx.HISTORY_CAP) ctx.history.shift();
  }

  ctx.currentState = { data: dagData, targetName: ctx.MODULE_TARGET, path: ctx.currentPath };
  renderDAG(ctx, dagData);
  updateBackBtn(ctx);
  // Mirror module-view focus to the host (null = whole module).
  if (ctx.host && typeof ctx.host.setTarget === 'function') {
    try { ctx.host.setTarget(null); } catch (_) {}
  }
  // No specific binding to plot in module view. Pass null so the
  // Plot panel renders its placeholder; renderPlotForCurrent
  // recognizes module mode and tailors the message.
  updatePlotForBinding(ctx, null);
}
