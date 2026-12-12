// @ts-check
// @flatppl/viewer — DOM templates + CSS injection —
//
// VIEWER_CSS is injected once into <head>; VIEWER_BODY_HTML is the
// markup mount() drops into its container. ensureCssInjected is
// idempotent — the cssInjected flag is module-level state so a
// second mount() on the same page doesn't re-inject.
export const VIEWER_HINT = 'Select a node or equation for details · double-click to drill down · Ctrl/Cmd+click to show source · select ⊞/⊟ to expand or collapse a group';

export var VIEWER_CSS = `
* { box-sizing: border-box; margin: 0; padding: 0; }
body {
  background: var(--vscode-editor-background);
  color: var(--vscode-editor-foreground);
  font-family: var(--vscode-font-family, sans-serif);
  font-size: var(--vscode-font-size, 13px);
  overflow: hidden;
}
#header {
  padding: 5px 14px;
  border-bottom: 1px solid var(--vscode-panel-border, #444);
  font-family: var(--vscode-editor-font-family, monospace);
  font-size: var(--vscode-editor-font-size, 14px);
  white-space: nowrap;
  overflow: visible;
  min-height: 26px;
  display: flex;
  align-items: center;
  gap: 0.4em;
  /* Own stacking context above the graph canvas (#main paints after #header
     in DOM order); without this a cytoscape layer can sit over the header and
     swallow clicks on the sampler controls. */
  position: relative;
  z-index: 10;
}
/* The expression is the element that shrinks/ellipsizes — NOT the controls.
   Without this a long model expression pushed the right-aligned sampler
   selector off-screen (header overflow), making it unclickable. */
#header-expr {
  flex: 0 1 auto;
  min-width: 0;
  overflow: hidden;
  text-overflow: ellipsis;
}
#inference-controls { flex: 0 0 auto; }
#header .target-name { font-weight: 600; }
#header .target-eq { color: var(--vscode-descriptionForeground, #767676); margin: 0 4px; }
/* Independent Graph / Plots / Math toggles, hosted here or in the web
   header. The visible panels share the content area by the weights in
   panels.ts (graph 3 : plots 2 : math 2 — two panels keep the historical
   60/40 split; a lone panel fills the area). Graph defaults on, plots
   and math off (hosts pick their own first-use default). A panel renders
   whenever enabled — even for a non-plottable binding the plot pane shows
   a "Not plottable" message, so users navigating the graph see a stable
   layout instead of panels appearing/disappearing.

   Heights subtract header(~32px) + info(60px). */
#view-controls { display: flex; gap: 6px; margin-left: auto; }
#graph-toggle, #plot-toggle, #math-toggle {
  background: var(--vscode-button-secondaryBackground, #3a3d41);
  color: var(--vscode-button-secondaryForeground, #ccc);
  border: 1px solid var(--vscode-button-border, transparent);
  border-radius: 3px;
  padding: 2px 10px;
  font-size: 12px;
  cursor: pointer;
  font-family: var(--vscode-font-family, sans-serif);
  flex-shrink: 0;
}
#graph-toggle:hover, #plot-toggle:hover, #math-toggle:hover { background: var(--vscode-button-secondaryHoverBackground, #505355); }
#graph-toggle.on, #plot-toggle.on, #math-toggle.on {
  background: var(--vscode-button-background, #0e639c);
  color: var(--vscode-button-foreground, #fff);
  border-color: var(--vscode-button-border, transparent);
}
#graph-toggle.on:hover, #plot-toggle.on:hover, #math-toggle.on:hover { background: var(--vscode-button-hoverBackground, #1177bb); }
#main {
  display: flex; flex-direction: column;
  width: 100vw; height: calc(100vh - 86px);
  overflow: hidden;
}
/* Each panel's flex share is set INLINE by applyPanelLayout from
   panels.ts (the one layout rule); the rules here carry only what is
   not a share: the minimum height, the top border between panels, and
   the hidden / full states. */
.viewer-panel {
  flex: 1 1 0; min-height: 80px; position: relative; overflow: hidden;
  border-top: 1px solid var(--vscode-panel-border, #444);
}
/* Floor for the skeleton before the first applyPanelLayout; the inline
   share written by the layout rule overrides it. */
.viewer-panel.full { flex: 1 1 100%; }
/* Hidden panels. Spelled with the ids so the rule outranks the per-panel
   id rules below (#plot-panel sets display: flex; an id beats any number
   of classes) — a bare .viewer-panel.hidden left the plot panel and its
   toolbar on screen at min-height while "off". */
#graph-panel.hidden, #plot-panel.hidden, #math-panel.hidden { display: none; }
/* The first visible panel sits directly under the header: no border. */
.viewer-panel.first { border-top: none; }
#plot-panel {
  display: flex; flex-direction: column;
}
#graph-panel, #math-panel { display: flex; flex-direction: column; }
.panel-toolbar {
  display: flex; flex-wrap: wrap; align-items: center; gap: 6px; flex: 0 0 auto;
  min-height: 32px; padding: 3px 8px; font-size: 12px;
  background: var(--vscode-editor-background);
}
.panel-toolbar > strong { font-weight: 500; opacity: 0.8; }
.graph-actions { display: flex; flex-wrap: wrap; gap: 4px; min-width: 0; }
.graph-actions[hidden] { display: none; }
.viewer-action {
  min-height: 28px; min-width: 28px; padding: 3px 8px;
  background: var(--vscode-button-secondaryBackground, #3a3d41);
  color: var(--vscode-button-secondaryForeground, #ccc);
  border: 1px solid var(--vscode-button-border, transparent);
  border-radius: 3px; font: inherit; cursor: pointer;
}
.viewer-action:hover { background: var(--vscode-button-secondaryHoverBackground, #505355); }
.viewer-control { min-height: 28px; }
.fit-control {
  font: inherit; color: var(--vscode-dropdown-foreground, #ccc);
  background: var(--vscode-dropdown-background, #3c3c3c);
  border: 1px solid var(--vscode-dropdown-border, #555);
  padding: 2px 6px; border-radius: 3px; cursor: pointer; max-width: 22em;
}
.fit-control:is(select) { field-sizing: content; }
.fit-run { background: var(--vscode-button-background, #0e639c); color: var(--vscode-button-foreground, white); }
.fit-results { height: 100%; overflow: auto; line-height: 1.5; }
.fit-results > strong { display: block; margin: .4em 0; }
.fit-results table { width: 100%; border-collapse: collapse; font-variant-numeric: tabular-nums; }
.fit-results td, .fit-results th { text-align: right; padding: 3px 6px; border-bottom: 1px solid var(--vscode-panel-border, #555); }
.fit-results th { position: sticky; top: 0; background: var(--vscode-editor-background, #252526); }
.fit-results :is(th, td):nth-child(2) { text-align: left; }
.fit-results input[type=number] { width: 9em; cursor: text; text-align: right; }
.fit-results pre:empty { display: none; }
.viewer-source-notice {
  flex: 0 0 auto; padding: 4px 8px; font-size: 12px;
  color: var(--vscode-errorForeground, #f48771);
}
.viewer-source-notice[hidden] { display: none; }
.viewer-action:focus-visible, .viewer-divider:focus-visible,
#main button:focus-visible, #main input:focus-visible, #main select:focus-visible {
  outline: 2px solid var(--vscode-focusBorder, #3794ff); outline-offset: -2px;
}
#graph-panel > #cy, #plot-content, #math-content { flex: 1 1 0; min-height: 0; }
#panels-hidden { margin: auto; padding: 1em; color: var(--vscode-descriptionForeground, #767676); text-align: center; }
#panels-hidden[hidden] { display: none; }
#plot-content { width: 100%; height: 100%; }
#plot-content:has(.vector-summary-chart) { overflow-y: auto; }
#plot-content:has(.vector-summary-chart) .plot-frame-toolbar > select { field-sizing: content; max-width: 14em; }
.vector-summary-chart { min-height: 84px; }
.plot-pannable, .plot-pannable canvas { cursor: grab !important; }
.plot-panning, .plot-panning canvas { cursor: grabbing !important; user-select: none; }
/* Rust supplies the document's scoped layout. Host rules only set the pane's
   spacing, theme and interactive row states. */
#math-content .flatppl-doc { margin: 0 auto; padding: 0.5em 1em; font-family: inherit; font-size: 16px; }
/* Temml's global flex layout is for its own output. Rust emits native MathML,
   whose table spacing requires the browser's math formatting context. */
#math-content .flatppl-doc math { display: inline math; font-family: math; }
#math-content .flatppl-doc math[display="block"] { display: block math; }
#math-content .flatppl-doc math > mrow { padding: 0; }
#math-content .flatppl-doc mtd { padding: 0.5ex 0.4em; }
#math-content .flatppl-doc .flatppl-data, #math-content .flatppl-doc .flatppl-notation { overflow-x: auto; }
#math-content .flatppl-doc [data-flatppl-binding] { cursor: pointer; }
#math-content .flatppl-doc mtr[data-flatppl-binding]:hover > mtd { background: rgba(127, 127, 127, 0.08); }
#math-content .flatppl-doc mtr.focused > mtd { background: var(--vscode-list-inactiveSelectionBackground, rgba(14, 99, 156, 0.18)); }
/* The document dims annotations with opacity, which fails 4.5:1 on the
   focused row's tint. Use the description colour, and full ink there. */
#math-content .flatppl-doc .flatppl-annot { opacity: 1; color: var(--vscode-descriptionForeground, #767676); }
#math-content .flatppl-doc mtr.focused .flatppl-annot { color: inherit; }
#math-content .flatppl-doc .flatppl-diagnostics,
#math-content .flatppl-doc .flatppl-row-diag,
#math-content .flatppl-doc .math-error { color: var(--vscode-errorForeground, #f48771); }
#math-content {
  width: 100%; height: 100%;
  overflow: auto;
}
/* The pane's placeholder messages ("not available", "rendering…"),
   styled like the plot pane's hints. */
#math-content .math-empty {
  padding: 1.6em; text-align: center;
  font-size: 1.08em; line-height: 1.5;
  font-style: italic; color: var(--vscode-descriptionForeground, #767676);
}
/* The pane's own notice above the article (stale source, out of date). */
#math-content .math-notice {
  margin: 0.6em 1em 0.2em; padding: 0.4em 0.8em;
  font-size: 0.92em; opacity: 0.85;
  border-left: 3px solid #FFB300;
}
#math-content .math-empty .math-retry { color: var(--vscode-textLink-foreground, #3794ff); font-style: normal; }
/* Doc-comment fragments the renderer could not convert: Typst markup is
   shown as source. */
#math-content .flatppl-typst-src {
  font-family: var(--vscode-editor-font-family, monospace); font-size: 0.9em;
  margin: 0.2em 0; white-space: pre-wrap;
}
#math-content [data-flatppl-ref] { cursor: pointer; border-radius: 2px; }
#math-content [data-flatppl-ref]:hover {
  background: var(--vscode-editor-selectionBackground, rgba(14, 99, 156, 0.35));
}
/* Drag handles between adjacent visible panels (one after the graph
   panel, one after the plot panel — see panels.ts for the pairing rule).
   Hidden when their panel or every later panel is hidden; the border-top
   on the following panel doubles as the handle's visible band while in
   resting state, so the divider only adds the interactive hover
   affordance. */
.viewer-divider {
  flex: 0 0 12px;
  cursor: row-resize;
  user-select: none;
  touch-action: none;
  position: relative;
  background: transparent;
}
.viewer-divider::before {
  content: '';
  position: absolute;
  left: 0; right: 0; top: 5px; bottom: 5px;
  background: var(--vscode-panel-border, #444);
  transition: background 0.15s ease;
}
.viewer-divider:hover::before {
  background: var(--vscode-button-background, #0e639c);
}
.viewer-divider.hidden { display: none; }
/* Plot pane layout, controls, and chart ctx.host are styled inline by
   renderPlotFrame — no CSS rules needed here for the per-renderer
   layout. The constant-value / message blocks below still rely on
   global rules. */
/* Muted text uses the host's description colour, never opacity: at 0.5
   opacity the hints reached only 2.8:1 (light) and 3.1:1 (dark). */
#plot-empty {
  opacity: 0.7; padding: 1.6em; text-align: center;
  font-size: 1.08em; line-height: 1.5;
  max-width: 45em; margin: 0 auto;
}
/* Italics for the placeholder hints ("Click a binding…", "Not
   plottable…") but NOT for type-error messages — those need to
   read clearly. */
#plot-empty.hint { font-style: italic; opacity: 1; color: var(--vscode-descriptionForeground, #767676); }
#plot-empty ul { text-align: left; display: inline-block; }
/* Stop button shown alongside "Sampling…" while a request is in
   flight. Clicking it terminates the worker (which aborts any
   running tight loop) and rejects in-flight promises; the cache
   on the main thread is preserved, so any binding that finished
   before the cancel stays available. */
#plot-content .plot-stop-btn {
  margin-top: 14px;
  background: var(--vscode-button-secondaryBackground, #3a3d41);
  color: var(--vscode-button-secondaryForeground, #ccc);
  border: 1px solid var(--vscode-button-border, transparent);
  border-radius: 3px;
  padding: 4px 14px;
  font-size: 12px;
  cursor: pointer;
  font-style: normal; opacity: 0.9;
  font-family: var(--vscode-font-family, sans-serif);
}
#plot-content .plot-stop-btn:hover {
  background: var(--vscode-button-secondaryHoverBackground, #505355);
  opacity: 1;
}
/* Determinate progress bar for off-thread samplers (MH / emcee / AMIS),
   updated by updatePlotProgress as the worker streams progress. */
#plot-content .plot-progress {
  margin: 14px auto 4px;
  width: 220px; height: 6px;
  background: var(--vscode-progressBar-background, rgba(255,255,255,0.12));
  border-radius: 3px; overflow: hidden;
}
#plot-content .plot-progress-fill {
  width: 0%; height: 100%;
  background: var(--vscode-progressBar-foreground, #0e70c0);
  transition: width 0.15s linear;
}
#plot-content .plot-progress-label {
  font-size: 11px; color: var(--vscode-descriptionForeground, #767676); font-style: normal;
  font-family: var(--vscode-font-family, sans-serif);
}
/* Constant-value display: shown when every sample is the same
   value (literal binding, deterministic arithmetic of literals,
   or a degenerate distribution). A histogram of identical values
   is uninformative, so we render the value as readable text. */
#plot-content .scalar-display {
  width: 100%; height: 100%;
  display: flex; flex-direction: column;
  align-items: center; justify-content: center;
  gap: 6px;
  font-family: var(--vscode-editor-font-family, monospace);
}
#plot-content .scalar-display .name {
  font-size: 13px; color: var(--vscode-descriptionForeground, #767676);
}
#plot-content .scalar-display .value {
  font-size: 36px; font-weight: 300;
  max-width: 100%; box-sizing: border-box; padding: 0 16px;
  overflow-wrap: anywhere; text-align: center;
}
/* Composite values (records, arrays, Dirac wrappers around
   non-trivial bodies, …) drop to a comfortable monospace size
   so long surface forms don't overflow the pane. The class is
   applied by renderTextValue when the text contains structural
   punctuation. */
#plot-content .scalar-display .value.composite {
  font-size: 16px; font-weight: normal; line-height: 1.4;
}
/* Importance-sampling quality readout in the toolbar.
   The base layout is set inline by renderSampleStats; this
   block only carries the colour by quality band. The same
   palette as the phase tags (with green added) so the visual
   vocabulary is consistent across phase / type / quality. */
.is-quality.is-good     { color: #66BB6A; }   /* green     */
.is-quality.is-ok       { color: #FFD54F; }   /* yellow    */
.is-quality.is-bad      { color: #FFB300; }   /* orange    */
.is-quality.is-unusable { color: #E57373; }   /* red       */
/* The four above are too pale on a light ground. Each light value has
   contrast 4.5 or more on the light page ground. */
:root[data-theme="light"] .is-quality.is-good,     body.vscode-light .is-quality.is-good     { color: #2a742e; }
:root[data-theme="light"] .is-quality.is-ok,       body.vscode-light .is-quality.is-ok       { color: #7d6300; }
:root[data-theme="light"] .is-quality.is-bad,      body.vscode-light .is-quality.is-bad      { color: #a85200; }
:root[data-theme="light"] .is-quality.is-unusable, body.vscode-light .is-quality.is-unusable { color: #c62828; }
/* Graph internals fill graph-panel — switched from full-viewport
   sizing to 100% of the parent so the split-flex layout governs. */
#cy { width: 100%; height: 100%; }
/* All font-sizes in this stylesheet are relative units (em),
   so the panel scales with VS Code's zoom factor (which adjusts
   --vscode-font-size at the root). The body sets the base font
   size from --vscode-font-size; everything else here is a multiple
   of that. */
#info {
  min-height: 5.5em;
  padding: 0.6em 1em;
  border-top: 1px solid var(--vscode-panel-border, #444);
  font-size: 1em;
  overflow: hidden;
  display: flex;
  flex-direction: column;
  justify-content: center;
  gap: 0.3em;
}
#info .row { display: flex; gap: 0.75em; align-items: baseline; flex-wrap: wrap; }
#info .name { font-weight: 600; font-size: 1.15em; }
/* The inferred FlatPIR type/shape — sits to the right of the
   name and phase, monospaced so types like "array of real
   (length 10)" align consistently. */
#info .infer {
  font-size: 0.92em; opacity: 0.8;
  font-family: var(--vscode-editor-font-family, monospace);
  padding: 0.05em 0.45em; border-radius: 3px;
  background: rgba(255,255,255,0.04);
  border: 1px solid rgba(255,255,255,0.08);
}
#info details.infer { max-width: 100%; }
#info .infer > summary { cursor: pointer; }
#info .infer-detail {
  max-height: min(12em, 25vh);
  overflow: auto;
  overflow-wrap: anywhere;
}
#info .phase {
  font-size: 0.92em;
  padding: 0.05em 0.45em; border-radius: 3px;
  color: #fff;
}
/* Phase tag colors. CSS custom properties are set at startup from
   the JS ctx.PALETTE so the in-bar tag and the node fill share one
   source of truth. */
#info .phase-fixed         { background: var(--phase-fixed);         color: #222; }
#info .phase-parametric { background: var(--phase-parametric); color: #222; }
#info .phase-stochastic    { background: var(--phase-stochastic);    color: #222; }
#info .expr {
  color: var(--vscode-descriptionForeground, #767676); white-space: nowrap;
  overflow: hidden; text-overflow: ellipsis;
  font-size: 1em;
}
#info .hint { color: var(--vscode-descriptionForeground, #767676); font-style: italic; font-size: 1em; }
/* Status rows take the syntax tokens, which pass 4.5:1 in both themes. The
   fallbacks are the light values, and the dark ones under body.vscode-dark. */
#info .expr.info-unsupported { color: var(--fp-syn-red, #a31515); }
#info .expr.info-module      { color: var(--fp-syn-cyan, #007181); }
body.vscode-dark #info .expr.info-unsupported,
body.vscode-high-contrast:not(.vscode-high-contrast-light) #info .expr.info-unsupported { color: var(--fp-syn-red, #fe8019); }
body.vscode-dark #info .expr.info-module,
body.vscode-high-contrast:not(.vscode-high-contrast-light) #info .expr.info-module { color: var(--fp-syn-cyan, #8ec5f0); }
#info .expr.fp-highlight { color: inherit; font-family: var(--vscode-editor-font-family, monospace); }
/* Source text painted by code-highlight.ts with the grammar's tok-* classes,
   in the playground editor's palette. The playground defines --fp-syn-*; a
   VS Code webview has no token colours, so it takes the same values, picked
   by VS Code's theme class on <body>. Copied from flatppl-theme tokens.css;
   WCAG AA (>= 4.9) on the Light/Dark Modern and high-contrast editor and hover
   backgrounds. */
.fp-highlight {
  --hl-comment: var(--fp-syn-comment, #6f5a4d); --hl-string: var(--fp-syn-red, #a31515);
  --hl-number: var(--fp-syn-green, #397900);   --hl-keyword: var(--fp-syn-purple, #6f42c1);
  --hl-dist: var(--fp-syn-cyan, #007181);      --hl-set: var(--fp-syn-blue, #1c4d9a);
  --hl-func: var(--fp-syn-yellow, #8c5c00);
}
body.vscode-dark .fp-highlight,
body.vscode-high-contrast:not(.vscode-high-contrast-light) .fp-highlight {
  --hl-comment: var(--fp-syn-comment, #8fb39c); --hl-string: var(--fp-syn-red, #fe8019);
  --hl-number: var(--fp-syn-green, #ebdbb2);   --hl-keyword: var(--fp-syn-purple, #fb6a8a);
  --hl-dist: var(--fp-syn-cyan, #8ec5f0);      --hl-set: var(--fp-syn-blue, #d3869b);
  --hl-func: var(--fp-syn-yellow, #fabd2f);
}
.fp-highlight .tok-comment { color: var(--hl-comment); font-style: italic; }
.fp-highlight .tok-doc     { color: var(--hl-comment); }
.fp-highlight .tok-string  { color: var(--hl-string); }
.fp-highlight .tok-number  { color: var(--hl-number); }
.fp-highlight .tok-keyword, .fp-highlight .tok-special, .fp-highlight .tok-mop,
.fp-highlight .tok-reserved { color: var(--hl-keyword); }
.fp-highlight .tok-dist, .fp-highlight .tok-placeholder,
.fp-highlight .tok-hole    { color: var(--hl-dist); }
.fp-highlight .tok-set, .fp-highlight .tok-const { color: var(--hl-set); }
.fp-highlight .tok-func    { color: var(--hl-func); }
#tooltip {
  position: absolute;
  display: none;
  pointer-events: none;
  background: var(--vscode-editorHoverWidget-background, #2d2d30);
  color: var(--vscode-editorHoverWidget-foreground, #ccc);
  border: 1px solid var(--vscode-editorHoverWidget-border, #454545);
  border-radius: 3px;
  padding: 4px 8px;
  font-family: var(--vscode-editor-font-family, monospace);
  font-size: var(--vscode-editor-font-size, 14px);
  white-space: pre;
  max-width: 400px;
  overflow: hidden;
  text-overflow: ellipsis;
  z-index: 100;
}
#tooltip .tooltip-expr { white-space: pre; }
#tooltip .tooltip-doc {
  margin-top: 4px;
  padding-top: 4px;
  border-top: 1px solid var(--vscode-editorHoverWidget-border, #454545);
  opacity: 0.95;
  font-family: var(--vscode-font-family, sans-serif);
  /* white-space:normal lets the marked-emitted HTML use its own
     block-level layout (paragraphs, lists, headings) instead of
     being treated as a single preformatted line. The doc body can
     still wrap; the outer #tooltip max-width:400px keeps it
     bounded. */
  white-space: normal;
  max-width: 380px;
}
/* Tighten the default user-agent margins inside the tooltip — full
   browser <p>/<h1>/<ul> margins are too generous in a hover popup
   and push the content off-screen quickly. The selectors stay
   scoped to #tooltip .tooltip-doc so nothing leaks into the rest
   of the viewer or the surrounding page. */
#tooltip .tooltip-doc p,
#tooltip .tooltip-doc ul,
#tooltip .tooltip-doc ol,
#tooltip .tooltip-doc pre {
  margin: 0.25em 0;
}
#tooltip .tooltip-doc h1,
#tooltip .tooltip-doc h2,
#tooltip .tooltip-doc h3,
#tooltip .tooltip-doc h4 {
  margin: 0.4em 0 0.2em;
  font-size: 1.05em;
  font-weight: 600;
}
#tooltip .tooltip-doc code {
  font-family: var(--vscode-editor-font-family, monospace);
  font-size: 0.95em;
  background: rgba(255, 255, 255, 0.07);
  padding: 0 3px;
  border-radius: 2px;
}
#tooltip .tooltip-doc pre {
  font-family: var(--vscode-editor-font-family, monospace);
  font-size: 0.95em;
  background: rgba(255, 255, 255, 0.05);
  padding: 4px 6px;
  border-radius: 3px;
  overflow-x: auto;
}
#tooltip .tooltip-doc pre code { background: none; padding: 0; }
/* MathML rendered by Temml. Inline math inherits surrounding text
   colour and size; display math is centred with a small vertical
   margin so it doesn't crowd adjacent prose. */
#tooltip .tooltip-doc math[display="block"] {
  display: block;
  margin: 0.4em 0;
  text-align: center;
}
.tooltip-typst-src {
  font-family: var(--vscode-editor-font-family, monospace);
  font-size: 0.95em;
  white-space: pre-wrap;
  margin: 0.25em 0;
}
#back-btn {
  display: none;
  background: var(--vscode-button-secondaryBackground, #3a3d41);
  color: var(--vscode-button-secondaryForeground, #ccc);
  border: 1px solid var(--vscode-button-border, transparent);
  border-radius: 3px;
  padding: 2px 8px;
  font-size: 12px;
  cursor: pointer;
  font-family: var(--vscode-font-family, sans-serif);
  flex-shrink: 0;
  margin-right: 10px;
}
#back-btn:hover {
  background: var(--vscode-button-secondaryHoverBackground, #505355);
}
#collapse-all-btn {
  background: var(--vscode-button-secondaryBackground, #3a3d41);
  color: var(--vscode-button-secondaryForeground, #ccc);
  border: 1px solid var(--vscode-button-border, transparent);
  border-radius: 3px;
  padding: 2px 8px;
  font-size: 12px;
  cursor: pointer;
  font-family: var(--vscode-font-family, sans-serif);
}
#collapse-all-btn:hover {
  background: var(--vscode-button-secondaryHoverBackground, #505355);
}
#collapse-all-btn[hidden] { display: none; }
@media (max-width: 900px), (pointer: coarse) {
  #header button, .viewer-panel button, .viewer-panel select, .viewer-panel input { min-height: 44px; }
  .viewer-panel button { min-width: 44px; }
  .viewer-divider { flex-basis: 24px; }
  .viewer-divider::before { top: 11px; bottom: 11px; }
}
@media (max-width: 600px) {
  #header { padding: 4px 8px; }
  #info { min-height: 0; max-height: 4em; overflow: auto; }
}
`;

export var VIEWER_BODY_HTML = `
<div id="header">
<button id="back-btn">&larr; Back</button>
<span id="header-expr"></span>
<span id="inference-controls"></span>
<span id="view-controls">
<button id="graph-toggle" type="button" aria-pressed="true" title="Toggle the graph panel">Graph</button>
<button id="plot-toggle" type="button" aria-pressed="false" title="Toggle the plot panel">Plots</button>
<button id="math-toggle" type="button" aria-pressed="false" title="Toggle the math panel">Math</button>
</span>
</div>
<div id="main">
<div id="graph-panel" class="viewer-panel full">
  <div class="panel-toolbar">
    <strong>Graph</strong>
    <span id="graph-actions" class="graph-actions" hidden>
      <button id="graph-fit" class="viewer-action" type="button" aria-label="Fit graph" title="Fit graph">Fit</button>
      <button id="graph-zoom-out" class="viewer-action" type="button" aria-label="Zoom out graph" title="Zoom out">−</button>
      <button id="graph-zoom-in" class="viewer-action" type="button" aria-label="Zoom in graph" title="Zoom in">+</button>
      <button id="collapse-all-btn" class="viewer-action" type="button" title="Collapse every reification bubble in view" hidden>Collapse all</button>
    </span>
  </div>
  <p id="graph-source-notice" class="viewer-source-notice" role="status" hidden></p>
  <div id="cy"></div>
</div>
<div id="plot-divider" class="viewer-divider hidden" role="separator" tabindex="0" aria-orientation="horizontal" aria-valuemin="0" aria-valuemax="100" aria-valuenow="60" aria-label="Resize graph and plots" title="Drag or use arrow keys to resize"></div>
<div id="plot-panel" class="viewer-panel hidden">
  <div id="plot-content"></div>
</div>
<div id="math-divider" class="viewer-divider hidden" role="separator" tabindex="0" aria-orientation="horizontal" aria-valuemin="0" aria-valuemax="100" aria-valuenow="50" aria-label="Resize plots and math" title="Drag or use arrow keys to resize"></div>
<div id="math-panel" class="viewer-panel hidden">
  <div class="panel-toolbar"><strong>Math</strong></div>
  <div id="math-content"></div>
</div>
<p id="panels-hidden" hidden>Graph, plots and math are hidden.</p>
</div>
<div id="tooltip"></div>
<div id="info">
<span class="hint">Open a model, then select a binding in its source or graph.</span>
</div>
`;

var cssInjected = false;
export function ensureCssInjected() {
  if (cssInjected) return;
  const styleEl = document.createElement('style');
  styleEl.setAttribute('data-flatppl-viewer-css', '');
  styleEl.textContent = VIEWER_CSS;
  document.head.appendChild(styleEl);
  cssInjected = true;
}
