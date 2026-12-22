// @flatppl/web — source editor (view + edit, unified on CodeMirror).
//
// FlatPPL-specific glue around CodeMirror 6 (loaded eagerly from
// vendor/codemirror.min.js — see index.html). Replaces the previous
// dual surface (read-only `<pre>` + syntax.ts on one side, lazy
// CodeMirror on the other) with a single CodeMirror instance whose
// `readOnly` / `editable` flags toggle between view and edit modes
// via Compartment reconfiguration.
//
// Exposes window.FlatPPLWebEditor.mountEditor(container, opts) →
//   { setSource, getSource, setReadOnly, setLanguage, revealLine,
//     replaceRange, getViewState, setViewState, destroy }
//
// opts:
//   initialSource (string, '')
//   initialReadOnly (boolean, true) — start in view mode by default;
//                                     the gallery toggles to edit mode
//                                     when the user flips the source-
//                                     pane edit button.
//   onChange(text, changes) — fired on every doc change but setSource;
//                    gallery debounces and re-renders the viewer.
//                    `changes` is the CodeMirror ChangeSet.
//   onNavigate(name) — fired when the main cursor lands on an
//                      identifier that resolves to a defined binding,
//                      or when the user Ctrl/Cmd-clicks one.
//   lintBundle(text) — returns diagnostics from the viewer's matching analysis
//                      or a resolved bundle to lint. A null result uses the standalone parse.
//
// Visual differentiation between modes is the editor's natural
// affordance: view mode has no caret, no active-line highlight,
// no editable input area; edit mode shows the caret and the
// active-line stripe. Same text rendering, same syntax highlight,
// same hover — only the input behaviour changes.

'use strict';

(function (globalScope: any) {
  const config = globalScope.__FLATPPL_CONFIG__;
  const embed = config?.embed;
  // Links, hover and completion need only the source syntax. Leave full
  // analysis to the viewer and linter, which can resolve imported modules.
  interface BindingRef { from: number; to: number; name: string }
  interface Definition { signature: string; description: string; targetId: string }
  const definitions = new Map<string, Definition>(Object.entries(config?.definitions ?? {}));
  interface Parsed {
    text: string;
    lineStarts: number[];
    bindings: Map<string, { node: any; nameLoc: any }>;
    refs: BindingRef[];
    builtins: BindingRef[];
  }
  let memo: Parsed | undefined;
  function parseCached(text: string): Parsed {
    if (memo && text === memo.text) return memo;
    const FE = globalScope.FlatPPLEngine;
    memo = { text, lineStarts: computeLineStarts(text), bindings: new Map(), refs: [], builtins: [] };
    if (!FE) return memo;
    let parsed;
    try { parsed = FE.parse(FE.tokenize(text).tokens); }
    catch (_) { return memo; }
    for (const node of parsed.ast.body) {
      if (node.type !== 'AssignStatement') continue;
      for (const id of node.names) memo.bindings.set(id.name, { node, nameLoc: id.loc });
    }
    collectRefs(memo, parsed.ast);
    return memo;
  }

  // Resolve only actual built-ins. An ordinary record field called Normal
  // has no connection to the distribution, and a local binding wins.
  function specName(node: any, bindings: Map<string, any>): string | undefined {
    if (node?.type === 'Identifier' && !bindings.has(node.name)) return node.name;
    if (node?.type === 'SetRef' || node?.type === 'ConstantRef') return node.name;
    if (node?.type === 'BoolLiteral') return String(node.value);
    if (node?.type !== 'FieldAccess' || node.object.type !== 'Identifier') return;
    if (node.object.name === 'base') return node.field;
    const module = bindings.get(node.object.name)?.node?.value;
    if (module?.type === 'CallExpr' && module.callee.name === 'standard_module'
        && module.args[0]?.type === 'StringLiteral') return module.args[0].value + '.' + node.field;
  }

  function bindingSpec(value: any, bindings: Map<string, any>): Definition | undefined {
    // The parser wraps `y ~ Normal.(mu, sigma)` in draw and broadcast.
    // Prefer the distribution actually written by the author.
    if (value?.type === 'CallExpr' && value.builtin && value.callee.name === 'draw') value = value.args[0];
    if (value?.type === 'CallExpr' && value.builtin && value.callee.name === 'broadcast') value = value.args[0];
    if (value?.fromLambda) return;
    const callee = value?.type === 'CallExpr' ? value.callee : value;
    const name = value?.builtin ? callee.name : specName(callee, bindings);
    return name ? definitions.get(name) : undefined;
  }

  function specHelp(entry: Definition): HTMLElement {
    const help = document.createElement('div');
    help.className = 'spec-help';
    const signature = document.createElement('code');
    signature.textContent = entry.signature;
    const description = document.createElement('span');
    const viewer = globalScope.FlatPPLViewer;
    // The Spec uses inline TeX. Use the same safe math renderer as doc comments.
    for (const [i, part] of entry.description.split('$').entries()) {
      if (i % 2 && viewer?.renderMath) description.insertAdjacentHTML('beforeend', viewer.renderMath(part, false));
      else description.append(part);
    }
    const link = document.createElement('a');
    link.href = 'https://spec.flatppl.org/#' + entry.targetId;
    link.target = '_blank';
    link.rel = 'noopener noreferrer';
    link.textContent = 'Read the specification ↗';
    help.append(signature, ' — ', description, ' ', link);
    return help;
  }

  /** Source ranges of binding targets, references and built-ins. A token-name
      match also hits keyword-argument names, record fields, member names
      and function or lambda parameters that shadow a binding. The parser
      keeps those out of Identifier nodes, so the AST is the authority.
      Parser-made callees (`pow` for `^`, `broadcast` for `f.(…)`) carry
      the location of other text, so a range must spell the name. */
  function collectRefs({ bindings, text, lineStarts, refs, builtins }: Parsed, ast: any): void {
    const seen = new Set<number>();
    const visited = new WeakSet<object>();
    const walk = (node: any): void => {
      if (!node || typeof node !== 'object' || visited.has(node)) return;
      visited.add(node);
      if (Array.isArray(node)) { for (const child of node) walk(child); return; }
      if (node.loc && (node.type === 'Identifier' || node.type === 'FieldAccess'
          || node.type === 'SetRef' || node.type === 'ConstantRef' || node.type === 'BoolLiteral')) {
        let from = offsetOf(node.loc.start, lineStarts);
        const to = offsetOf(node.loc.end, lineStarts);
        // The parser resolves a call shadowing a built-in as self.name.
        // An explicit base.name call can have a single Identifier spanning both.
        const member = node.type === 'FieldAccess';
        const base = node.type === 'Identifier' && text.slice(from, to) === 'base.' + node.name;
        const token = member ? node.field : node.type === 'BoolLiteral' ? String(node.value) : node.name;
        if (member || base) from = to - token.length;
        const local = member ? node.object?.name === 'self' : !base && node.type !== 'BoolLiteral';
        if (text.slice(from, to) === token && !seen.has(from)) {
          if (local && bindings.has(token)) {
            refs.push({ from, to, name: token });
          } else {
            const name = base ? token : specName(node, bindings);
            if (name && definitions.has(name)) builtins.push({ from, to, name });
          }
          seen.add(from);
        }
      }
      for (const key in node) {
        if (key !== 'loc') walk(node[key]);
      }
    };
    walk(ast);
    refs.sort((a, b) => a.from - b.from);
  }

  // Fold multi-line `[ … ]` regions. FlatPPL's `{ }` are measure/record
  // literals that read better left open; the bracket-heavy multi-line
  // constructs worth collapsing are the `[ ]` lists (data vectors, index
  // sets). Heuristic depth-count over raw text — does not special-case
  // brackets inside comments/strings (rare; folding is forgiving).
  function flatpplFold(bundle: any) {
    return bundle.foldService.of(function (state: any, lineStart: number, lineEnd: number) {
      const line = state.doc.sliceString(lineStart, lineEnd);
      const open = line.lastIndexOf('[');
      if (open < 0) return null;
      const docStr = state.doc.toString();
      let depth = 1;
      for (let i = lineStart + open + 1; i < docStr.length; i++) {
        const c = docStr.charCodeAt(i);
        if (c === 91 /* [ */) depth++;
        else if (c === 93 /* ] */) {
          depth--;
          if (depth === 0) {
            if (i <= lineEnd) return null;          // closes on the same line — not foldable
            return { from: lineStart + open + 1, to: i };
          }
        }
      }
      return null;
    });
  }

  function computeLineStarts(src: any) {
    const starts = [0];
    for (let i = 0; i < src.length; i++) {
      if (src.charCodeAt(i) === 10 /* \n */) starts.push(i + 1);
    }
    return starts;
  }

  function offsetOf(loc: any, lineStarts: any) {
    const ls = lineStarts[loc.line];
    return (typeof ls === 'number' ? ls : 0) + loc.col;
  }

  /** Build the FlatPPL highlight ViewPlugin. Base lexical highlight comes from
      the canonical TextMate grammar (window.FlatPPLTextmate, loaded eagerly via
      the <script> tag in index.html; its grammar parse is async and repaints
      when ready). This plugin adds ONLY the engine-derived semantic overlay:
      identifiers that resolve to a defined binding get `tok-ident-binding` + a
      `data-binding` attribute (the gallery's Ctrl-click navigation).

      Base + overlay are two separate mark decorations over the same range, so
      CodeMirror renders them as NESTED spans (not one element with two classes).
      The inner span wraps the text node directly, so its colour wins by the CSS
      cascade — and in CM6 the HIGHER-precedence decoration is the inner span.
      So for `.tok-ident-binding` to win over the TextMate base mark, this plugin
      must outrank FlatPPLTextmate's; the caller wraps it in `bundle.Prec.high(...)`
      to guarantee that regardless of extension-list order. (Verified in-browser:
      without the Prec bump the base scope, e.g. `tok-reserved`, nests inside and
      the binding colour is lost. Not "CSS source order" — decoration precedence
      drives the span nesting.) */
  function makeHighlightPlugin(bundle: any) {
    const ViewPlugin = bundle.ViewPlugin;
    const Decoration = bundle.Decoration;
    const FE = globalScope.FlatPPLEngine;

    function bindingOverlay(view: any) {
      if (!FE) return Decoration.none;
      const { refs } = parseCached(view.state.doc.toString());
      if (refs.length === 0) return Decoration.none;
      return Decoration.set(refs.map((ref) =>
        Decoration.mark({
          class: 'tok-ident-binding',
          attributes: { 'data-binding': ref.name },
        }).range(ref.from, ref.to)
      ), true);
    }

    return ViewPlugin.fromClass(
      function (this: any, view: any) {
        this.decorations = bindingOverlay(view);
        this.update = function (this: any, u: any) {
          if (u.docChanged) {
            this.decorations = bindingOverlay(u.view);
          }
        };
      },
      { decorations: function (v: any) { return v.decorations; } }
    );
  }

  /** Hover-tooltip extension: on hover over an identifier that
      resolves to a defined binding, render the same content as the
      DAG-view tooltip (`name = expr` + attached doc-comment as
      Markdown + MathML via the viewer's renderDoc helper). Built-ins
      instead show the signature and explanation from the Spec. */
  function makeHoverTooltip(bundle: any) {
    const hoverTooltip = bundle.hoverTooltip;
    const FE = globalScope.FlatPPLEngine;
    if (!FE || typeof hoverTooltip !== 'function') return [];

    // Resolve the FlatPPLViewer's renderDoc lazily — the viewer
    // bundle loads after the editor bundle, so at module-eval time
    // it may not yet be present. Lookup on each hover (cheap) lets
    // us pick it up as soon as it's available.
    function renderDoc(doc: any): string | null {
      const v = (globalScope.FlatPPLViewer || {});
      return typeof v.renderDoc === 'function' ? v.renderDoc(doc) : null;
    }

    return hoverTooltip(function (view: any, pos: number, side: number) {
      const { text, lineStarts, bindings, refs, builtins } = parseCached(view.state.doc.toString());
      // Locate the binding reference under `pos`. CodeMirror's hover API
      // gives us a `side`: -1 means the caret is on the left edge
      // of `pos`, +1 the right edge. We accept any reference whose
      // range [from, to] contains pos in the half-open sense
      // [from, to), with the side handling the boundary case.
      const underPointer = ({ from, to }: BindingRef) =>
        (pos > from || (pos === from && side >= 0)) && (pos < to || (pos === to && side <= 0));
      const builtin = builtins.find(underPointer);
      if (builtin) {
        return {
          pos: builtin.from, end: builtin.to, above: true,
          create() {
            const dom = specHelp(definitions.get(builtin.name)!);
            dom.classList.add('cm-source-hover');
            return { dom };
          },
        };
      }
      const ref = refs.find(underPointer);
      if (ref) {
        const { from, to, name } = ref;
        const binding = bindings.get(name);
        if (!binding) return null;
        // Build the tooltip body. The `name = expr` line is built
        // from text nodes only (the viewer's paintCode, else
        // textContent), so identifier-derived strings can't smuggle HTML; the
        // doc-comment HTML comes from the viewer's renderDoc which
        // owns its own escaping pipeline (marked + temml).
        return {
          pos: from,
          end: to,
          above: true,
          create: function () {
            const dom = document.createElement('div');
            dom.className = 'cm-source-hover';
            const exprLine = document.createElement('div');
            exprLine.className = 'cm-source-hover-expr';
            const { start, end } = binding.node.value.loc;
            const line = name + ' = ' + text.slice(offsetOf(start, lineStarts), offsetOf(end, lineStarts));
            const viewer = globalScope.FlatPPLViewer || {};
            if (typeof viewer.paintCode === 'function') viewer.paintCode(exprLine, line);
            else exprLine.textContent = line;
            dom.appendChild(exprLine);
            if (binding.node && binding.node.doc
                && binding.node.doc.lines
                && binding.node.doc.lines.length > 0) {
              const docBlock = document.createElement('div');
              docBlock.className = 'cm-source-hover-doc';
              const html = renderDoc(binding.node.doc);
              if (html) docBlock.innerHTML = html;
              else      docBlock.textContent = binding.node.doc.lines.join('\n');
              dom.appendChild(docBlock);
            }
            return { dom: dom };
          },
        };
      }
      return null;
    }, { hideOnChange: true });
  }

  /** Build a small EditorView theme from the host's shared design tokens. */
  function makeTheme(bundle: any, dark: boolean) {
    return bundle.EditorView.theme({
      '&': {
        height: '100%',
        fontSize: '13px',
        backgroundColor: 'var(--fp-bg)',
        color: 'var(--fp-text)',
      },
      '.cm-scroller': {
        fontFamily: 'var(--fp-font-mono)',
        lineHeight: '1.45',
      },
      '.cm-content':  { caretColor: 'var(--fp-text)' },
      '.cm-placeholder': { color: 'var(--fp-text-muted)' },
      '.cm-gutters':  {
        backgroundColor: 'var(--fp-bg)',
        borderRight: '1px solid var(--fp-border)',
        color: 'var(--fp-text-muted)',
      },
      // The selection layer sits behind the lines, so an opaque active line
      // hides the selection on that line. Keep the active line translucent.
      '.cm-activeLine': {
        backgroundColor: 'var(--fp-active-line, color-mix(in srgb, var(--fp-text) 6%, transparent))',
      },
      '.cm-activeLineGutter': { backgroundColor: 'var(--fp-surface-2)' },
      '&.cm-focused .cm-cursor': { borderLeftColor: 'var(--fp-text)' },
      // The long selector matches the specificity of CodeMirror's own focused
      // rule; a shorter one loses to its default selection colour.
      '.cm-selectionBackground, &.cm-focused > .cm-scroller > .cm-selectionLayer .cm-selectionBackground, .cm-content ::selection': {
        backgroundColor: 'color-mix(in srgb, var(--fp-accent) 17%, transparent)',
      },
    }, { dark });
  }

  // Surface engine diagnostics (tokenizer/parser/analyzer) as CM lint markers.
  // CM debounces linter runs itself. A standalone parse cannot see a loaded
  // module, so a typo in `m.name` or a phase error across the boundary would
  // surface only in the viewer. The host can share its original diagnostics
  // or resolve the dependencies for an edit the viewer hasn't analyzed.
  async function lintDiagnostics(text: string, lintBundle: any): Promise<any[]> {
    const FE = globalScope.FlatPPLEngine;
    if (FE && typeof lintBundle === 'function') {
      try {
        const result = await lintBundle(text);
        if (Array.isArray(result)) return result;
        if (result) return FE.processSource(text, { path: result.primaryPath, bundle: result }).diagnostics;
      } catch (_) { /* an unresolvable bundle falls back to the standalone parse */ }
    }
    try { return FE?.processSource(text).diagnostics || []; }
    catch (_) { return []; }
  }

  function makeLinter(bundle: any, lintBundle?: any) {
    return bundle.linter(async function (view: any) {
      const text = view.state.doc.toString();
      const diags = await lintDiagnostics(text, lintBundle);
      if (view.state.doc.toString() !== text) return [];
      if (!diags.length) return [];
      const lineStarts = computeLineStarts(text);
      const out: any[] = [];
      for (let i = 0; i < diags.length; i++) {
        const d = diags[i];
        if (!d || !d.loc || !d.loc.start) continue;
        if (String(d.message).includes('__error__') && diags.some((other: any) =>
          other !== d && other.severity === 'error' && !String(other.message).includes('__error__'))) continue;
        let from = offsetOf(d.loc.start, lineStarts);
        let to = d.loc.end ? offsetOf(d.loc.end, lineStarts) : from;
        from = Math.max(0, Math.min(from, text.length));
        to = Math.max(0, Math.min(to, text.length));
        if (to <= from) to = Math.min(from + 1, text.length);
        const sev = (d.severity === 'warning' || d.severity === 'info') ? d.severity : 'error';
        const format = globalScope.FlatPPLViewer?.formatDiagnosticMessage;
        const message = format ? format(String(d.message || 'error')) : String(d.message || 'error');
        out.push({ from: from, to: to, severity: sev, message: message });
      }
      return out;
    });
  }

  // Identifier completions: in-scope bindings (from parseCached) first, then
  // FlatPPL builtins from FlatPPLEngine.builtins. Lists may be arrays or Sets.
  function makeCompletion(bundle: any, notebook?: () => any) {
    function names(src: any): string[] {
      if (!src) return [];
      if (Array.isArray(src)) return src;
      if (typeof src.forEach === 'function' && typeof src.size === 'number') return Array.from(src as Set<string>);
      return Object.keys(src);
    }
    return bundle.autocompletion({
      addToOptions: notebook ? [{ position: 80, render({label}: {label: string}) {
        const cell = notebook()?.byName.get(label);
        const dom = document.createElement('span');
        dom.className = 'nb-cm-math';
        if (cell?.formula) {
          const tpl = document.createElement('template');
          tpl.innerHTML = cell.formula;
          dom.append(...tpl.content.querySelectorAll('math'));
        } else {
          const spec = definitions.get(label);
          if (!spec) return null;
          const formula = spec.description.match(/^\$([^$]+)\$/);
          if (formula && globalScope.FlatPPLViewer?.renderMath) dom.innerHTML = globalScope.FlatPPLViewer.renderMath(formula[1], false);
          else dom.textContent = spec.signature;
        }
        return dom;
      } }] : [],
      override: [function (context: any) {
        const word = context.matchBefore(/[A-Za-z_][A-Za-z0-9_]*/);
        if (!word || (word.from === word.to && !context.explicit)) return null;
        const seen: Record<string, boolean> = {};
        const options: any[] = [];
        function add(list: any, type: string) {
          const arr = names(list);
          for (let i = 0; i < arr.length; i++) {
            const n = arr[i];
            if (n && !seen[n]) { seen[n] = true; options.push({ label: n, type: type }); }
          }
        }
        // Bindings first (most relevant), then builtins by category.
        const { bindings } = parseCached(context.state.doc.toString());
        add(Array.from(bindings.keys()), 'variable');
        if (notebook) add(Array.from(notebook().analysis.bindings.keys()), 'variable');
        const FE = globalScope.FlatPPLEngine;
        const B = FE && FE.builtins;
        if (B) {
          add(B.DISTRIBUTIONS, 'class');
          add(B.BUILTIN_FUNCTIONS, 'function');
          add(B.MEASURE_OPS, 'keyword');
          add(B.MEASURE_PRODUCING, 'keyword');
          add(B.SPECIAL_OPERATIONS, 'keyword');
          add(B.CONSTANTS, 'constant');
          add(B.BOOL_LITERALS, 'constant');
          add(B.SETS, 'type');
          add(B.SET_CONSTRUCTORS, 'type');
        }
        if (options.length === 0) return null;
        return { from: word.from, options: options };
      }],
    });
  }

  function mountEditor(container: any, opts: any) {
    opts = opts || {};
    const bundle = globalScope.FlatPPLEditorBundle;
    if (!bundle) {
      throw new Error('FlatPPLEditorBundle missing — load vendor/codemirror.min.js first');
    }

    // readOnly + editable live in a Compartment so the view ↔ edit
    // toggle can reconfigure them on the fly without rebuilding the
    // editor. We toggle both together: `readOnly: true` blocks
    // programmatic edits via dispatch (transactions can still apply
    // selection-only changes), and `editable: false` blocks user
    // input + hides the caret. View mode wants both off; edit mode
    // wants both unset (the defaults are writable + editable).
    const initialReadOnly = opts.initialReadOnly !== false;
    const readOnlyCompartment = new bundle.Compartment();
    const history = new bundle.Compartment();
    const themeCompartment = new bundle.Compartment();
    const wrapCompartment = new bundle.Compartment();
    let lineWrapping = readWrapPref();
    function readOnlyExtensions(ro: boolean) {
      return [
        bundle.EditorState.readOnly.of(ro),
        bundle.EditorView.editable.of(!ro),
        bundle.EditorView.contentAttributes.of({ 'aria-label': 'Model source', 'aria-readonly': String(ro), tabindex: '0' }),
        ...(ro ? [] : [bundle.placeholder(window.FlatPPLDesktop ? 'Write a model or open a file.' : 'Write a model, open an example, or upload a file.')]),
      ];
    }

    // Click-navigation (Ctrl/Cmd-click on a defined binding → jump
    // to its definition). Works regardless of mode: in view mode
    // the editor isn't focusable for typing, but it still receives
    // mousedown events.
    function jumpToBindingDefinition(name: any) {
      if (activeLang !== 'flatppl') return;
      const FE = globalScope.FlatPPLEngine;
      if (!FE) return;
      const doc = view.state.doc.toString();
      const { bindings, lineStarts } = parseCached(doc);
      const nameLoc = bindings.get(name)?.nameLoc.start;
      if (!nameLoc) return;
      const pos = offsetOf(nameLoc, lineStarts);
      view.dispatch({
        selection: { anchor: pos },
        effects: bundle.EditorView.scrollIntoView(pos, { y: 'center' }),
      });
      view.focus();
    }

    const domEventHandlers = {
      mousedown: function (ev: any) {
        // Ctrl/Cmd-click on a defined-binding identifier: jump to its
        // definition. Works in both view and edit modes.
        if (ev.ctrlKey || ev.metaKey) {
          let t = ev.target;
          let name: any = null;
          while (t) {
            if (t.dataset && t.dataset.binding) { name = t.dataset.binding; break; }
            t = t.parentNode;
          }
          if (!name) return false;
          ev.preventDefault();
          jumpToBindingDefinition(name);
          if (typeof opts.onNavigate === 'function') {
            opts.onNavigate(name);
          }
          return true;
        }
        // Plain click in view mode: CodeMirror's editable=false stops
        // the caret from following the click — but the gallery's
        // click-to-focus-binding UX depends on cursor-driven
        // onNavigate firing when the new caret lands on a defined
        // binding. Dispatch the selection move manually here so the
        // selectionSet event fires; the docChangeListener picks it
        // up and routes onNavigate just like it would in edit mode.
        // We don't preventDefault so native text-selection (click +
        // drag) still works. In edit mode CodeMirror handles caret
        // movement natively, so the branch is a no-op there.
        if (view.state.readOnly) {
          const pos = view.posAtCoords({ x: ev.clientX, y: ev.clientY });
          if (pos != null && pos !== view.state.selection.main.head) {
            view.dispatch({ selection: { anchor: pos } });
          }
        }
        return false;
      },
    };

    let suppressOnChange = false;
    let suppressNavigate = false;
    let lastCursorBinding: any = null;

    function bindingAtCursor() {
      if (activeLang !== 'flatppl' || largeJson(view.state.doc)) return null;
      const FE = globalScope.FlatPPLEngine;
      if (!FE) return null;
      const head = view.state.selection.main.head;
      const doc = view.state.doc.toString();
      const { refs } = parseCached(doc);
      for (const { from, to, name } of refs) {
        if (head >= from && head <= to) return name;
      }
      return null;
    }

    const docChangeListener = bundle.EditorView.updateListener.of(function (u: any) {
      if (suppressOnChange) return;
      if (u.docChanged && typeof opts.onChange === 'function') {
        opts.onChange(u.state.doc.toString(), u.changes);
      }
      if ((u.selectionSet || u.docChanged)
          && !suppressNavigate
          && typeof opts.onNavigate === 'function') {
        const binding = bindingAtCursor();
        // A deliberate click on an identifier always navigates, even when
        // the caret was already there (a silent reveal from the math pane
        // may have put it there); the router de-duplicates identical
        // targets. Keyboard moves and edits still navigate only on a change.
        const pointer = u.transactions.some((t: any) => t.isUserEvent('select.pointer'));
        if (binding !== lastCursorBinding || (pointer && binding)) {
          lastCursorBinding = binding;
          if (binding) opts.onNavigate(binding);
        }
      }
    });

    // The line-flash decoration set: a single mark on the target
    // line that the gallery's revealLine method installs, then
    // removes after ~1.5 s. Implementing the flash as a Decoration
    // (rather than mutating DOM directly) keeps it correct under
    // CodeMirror's virtual scrolling — the line can scroll out and
    // back without losing the highlight.
    const flashState = bundle.StateField
      ? null
      : null;
    // Use a ViewPlugin to manage flash decorations instead of
    // StateField (StateField requires importing more from
    // @codemirror/state into the bundle). The plugin holds a
    // mutable DecorationSet and a small API for installing /
    // clearing flashes.
    let flashView: any = null;
    const flashPlugin = bundle.ViewPlugin.fromClass(
      function (this: any, view: any) {
        flashView = this;
        this.view = view;
        this.decorations = bundle.Decoration.none;
        this.timer = null;
        this.flashLine = function (line1: number) {
          if (line1 < 1 || line1 > view.state.doc.lines) return;
          const info = view.state.doc.line(line1);
          const deco = bundle.Decoration.line({ class: 'cm-line-flash' })
            .range(info.from);
          this.decorations = bundle.Decoration.set([deco]);
          view.requestMeasure();
          if (this.timer) clearTimeout(this.timer);
          const self = this;
          this.timer = setTimeout(function () {
            self.decorations = bundle.Decoration.none;
            view.requestMeasure();
          }, 1500);
        };
        this.update = function () { /* nothing — decorations persist
          across viewport changes until the timer clears them. */ };
        this.destroy = function () {
          if (this.timer) clearTimeout(this.timer);
          flashView = null;
        };
      },
      { decorations: function (v: any) { return v.decorations; } }
    );

    // Hanging indent for soft-wrapped lines: a continuation starts past the
    // line's own indent, so it cannot read as a new statement. Each line
    // pads by its indent plus the hang and pulls its first row back by the
    // same amount, so an unwrapped line renders exactly as before.
    const hangingIndent = bundle.ViewPlugin.fromClass(
      function (this: any, view: any) {
        const build = (v: any) => {
          const decos: any[] = [];
          const tab = v.state.tabSize;
          for (const { from, to } of v.visibleRanges) {
            for (let pos = from; pos <= to;) {
              const line = v.state.doc.lineAt(pos);
              let cols = 0;
              for (const ch of line.text) {
                if (ch === ' ') cols++;
                else if (ch === '\t') cols += tab - (cols % tab);
                else break;
              }
              decos.push(bundle.Decoration.line({
                class: 'cm-hang', attributes: { style: '--cm-indent: ' + cols + 'ch' },
              }).range(line.from));
              pos = line.to + 1;
            }
          }
          return bundle.Decoration.set(decos);
        };
        this.decorations = build(view);
        this.update = function (u: any) {
          if (u.docChanged || u.viewportChanged) this.decorations = build(u.view);
        };
      },
      { decorations: function (v: any) { return v.decorations; } }
    );
    const wrapExtensions = (plain: boolean) => lineWrapping && !plain ? [bundle.EditorView.lineWrapping, hangingIndent] : [];

    // Language pack: the file-type-specific extension set, swapped via a
    // Compartment when the loaded file changes (showSource → setLanguage).
    // This is the single gate that keeps non-FlatPPL files OFF the FlatPPL
    // grammar + engine: only `.flatppl` gets the TextMate highlight, the
    // engine binding overlay, diagnostics + lint gutter, hover, completion,
    // and the `[ ]` fold. `.json` (incl. .hs3.json / .pyhf.json) and `.md`
    // get a real language parser — proper highlighting and native
    // (foldNodeProp) folding, which for JSON collapses both `{}` and `[]`.
    // Anything else renders as plain text.
    const languageCompartment = new bundle.Compartment();

    function languagePack(key: string): any[] {
      if (key === 'json') {
        return [bundle.langJson(), bundle.syntaxHighlighting(bundle.defaultHighlightStyle)];
      }
      if (key === 'markdown') {
        return [bundle.langMarkdown(), bundle.syntaxHighlighting(bundle.defaultHighlightStyle)];
      }
      if (key === 'flatppl') {
        const fppl: any[] = [];
        if (opts.onTable) {
          class TableMarker extends bundle.GutterMarker {
            readonly name: string;
            constructor(name: string) { super(); this.name = name; }
            eq(other: TableMarker) { return this.name === other.name; }
            toDOM() {
              const button = document.createElement('button');
              button.type = 'button';
              button.className = 'table-marker';
              button.title = 'Edit ' + this.name + ' as table';
              button.setAttribute('aria-label', button.title);
              button.innerHTML = '<svg width="14" height="14" viewBox="0 0 16 16" stroke="currentColor" fill="none"><rect x="1.5" y="2" width="13" height="12" rx="1.5"/><path d="M2 6h12M2 10h12M7 6v8"/></svg>';
              button.onmousedown = e => e.preventDefault();
              button.onclick = () => opts.onTable(this.name);
              return button;
            }
          }
          let doc: any;
          const marks = new Map<number, TableMarker>();
          fppl.push(bundle.gutter({ class: 'cm-table-gutter', lineMarker(view: any, line: any) {
            if (doc !== view.state.doc) {
              doc = view.state.doc;
              marks.clear();
              const parsed = parseCached(doc.toString());
              const arrays = new Set<string>();
              for (const [name, { node }] of parsed.bindings) {
                const v = node.value;
                if (v?.type === 'ArrayLiteral' || v?.broadcast || ['table','rowstack','colstack','ones','zeros','diagmat','transpose','inv'].includes(v?.callee?.name)) arrays.add(name);
              }
              for (const name of arrays) {
                const binding = parsed.bindings.get(name)!;
                marks.set(parsed.lineStarts[binding.nameLoc.start.line], new TableMarker(name));
              }
            }
            return marks.get(line.from) || null;
          }}));
        }
        // TextMate base highlighter, when its bundle loaded. init() kicks off
        // the async grammar/WASM load (fire-and-forget; the plugin repaints on
        // ready). Must precede the binding overlay — see makeHighlightPlugin's
        // doc on span-nesting precedence.
        if (globalScope.FlatPPLTextmate) {
          globalScope.FlatPPLTextmate.init();
          fppl.push(globalScope.FlatPPLTextmate.makeHighlightPlugin(bundle));
        }
        // Prec.high so the binding overlay nests INSIDE the TextMate base mark
        // (higher precedence => inner span => its colour wins). See
        // makeHighlightPlugin's doc comment.
        fppl.push(bundle.Prec.high(makeHighlightPlugin(bundle)));
        fppl.push(makeHoverTooltip(bundle));
        if (!opts.notebook) fppl.push(makeLinter(bundle, opts.lintBundle));
        if (opts.notebook) fppl.push(bundle.tooltips({ parent: document.body }));
        // A click on a completion dispatches an edit even in a read-only view.
        if (!embed || (embed.edit && config.allowEdit)) fppl.push(makeCompletion(bundle, opts.notebook));
        fppl.push(bundle.lintGutter());
        fppl.push(flatpplFold(bundle));
        return fppl;
      }
      return [];   // plain text (unknown / placeholder file types)
    }

    // Map the gallery's surface type to a language-pack key. hs3/pyhf files
    // are JSON-shaped (.hs3.json / .pyhf.json), so they ride the json pack.
    function langKeyFor(type: any): string {
      if (type === 'flatppl' || type === 'markdown') return type;
      if (type === 'json' || type === 'hs3' || type === 'pyhf') return 'json';
      return 'plaintext';
    }

    const initialLang = langKeyFor(opts.fileType || 'flatppl');
    let activeLang = initialLang;

    // A compact workspace can be a single line of several million characters.
    // Reconfigure in the paste transaction, before TextMate or layout sees it.
    function largeJson(doc: any) {
      return doc.length > 1024 * 1024 && (activeLang === 'json'
        || (activeLang !== 'markdown' && /^\s*\{/.test(doc.slice(0, 256).toString())));
    }
    function documentEffects(doc: any) {
      const plain = largeJson(doc);
      return [
        languageCompartment.reconfigure(plain ? [] : languagePack(activeLang)),
        wrapCompartment.reconfigure(wrapExtensions(plain)),
      ];
    }
    const initialDoc = typeof opts.initialSource === 'string' ? opts.initialSource : '';
    const initialPlain = largeJson(initialDoc);
    const extensions: any[] = [
      bundle.EditorState.transactionExtender.of((tr: any) => {
        if (tr.docChanged && largeJson(tr.startState.doc) !== largeJson(tr.newDoc)) {
          return { effects: documentEffects(tr.newDoc) };
        }
        return null;
      }),
      bundle.EditorState.allowMultipleSelections.of(true),
      bundle.drawSelection(),
      // CM6 picks the mouse-selection style at mousedown, before any drag
      // distance is known — Alt-click-adds-cursor and Alt-drag-rectangle
      // can't share bare Alt. Rectangle moves to Alt+Shift (VS Code's
      // column-select binding) so plain Alt-click is free for multicursor.
      bundle.rectangularSelection({
        eventFilter: function (ev: any) { return ev.altKey && ev.shiftKey && ev.button === 0; },
      }),
      bundle.crosshairCursor(),
      // CM6's default click-adds-cursor modifier is Ctrl/Cmd (platform-
      // dependent), which collides with this editor's own Ctrl/Cmd-click
      // jump-to-definition (see domEventHandlers.mousedown below).
      // Rebind multicursor clicks to Alt, freeing Ctrl/Cmd for navigation.
      bundle.EditorView.clickAddsSelectionRange.of(function (ev: any) { return ev.altKey; }),
      bundle.lineNumbers(),
      bundle.highlightActiveLine(),
      bundle.highlightActiveLineGutter(),
      bundle.bracketMatching(),
      bundle.codeFolding(),
      bundle.foldGutter(),
      history.of(bundle.history()),
      bundle.keymap.of(
        // The Ctrl/Cmd-S binding gets `preventDefault: true` so the
        // browser's "save page" dialog doesn't fire on top of our
        // save action. The handler is callable in view mode too —
        // the gallery's onSave decides whether there's anything to
        // do (no-op when no editable buffer / no dirty changes).
        ([{
          key: 'Mod-s',
          preventDefault: true,
          run: function () {
            if (typeof opts.onSave === 'function') opts.onSave();
            return true;
          },
        }, {
          key: 'Mod-/',
          preventDefault: true,
          run: function () { return toggleLineComment(); },
        }, {
          key: 'Mod-d',
          run: bundle.selectNextOccurrence,
        }] as any[]).concat(
          bundle.defaultKeymap || [],
          bundle.historyKeymap || [],
          bundle.searchKeymap || [],
          bundle.foldKeymap || [],
          bundle.completionKeymap || []
        )
      ),
      languageCompartment.of(initialPlain ? [] : languagePack(initialLang)),
      flashPlugin,
      themeCompartment.of(makeTheme(
        bundle,
        document.documentElement.dataset.theme === 'dark',
      )),
      bundle.EditorView.domEventHandlers(domEventHandlers),
      docChangeListener,
      readOnlyCompartment.of(readOnlyExtensions(initialReadOnly)),
      wrapCompartment.of(wrapExtensions(initialPlain)),
    ];

    const state = bundle.EditorState.create({
      doc: initialDoc,
      extensions: extensions,
    });

    var view = new bundle.EditorView({ state: state, parent: container });

    // CodeMirror's dark facet affects its built-in UI and default highlight
    // style, so keep it synchronized with the shared shell's data-theme toggle.
    let editorDark = document.documentElement.dataset.theme === 'dark';
    const ThemeObserver = globalScope.MutationObserver;
    const themeObserver = ThemeObserver ? new ThemeObserver(function () {
      const nextDark = document.documentElement.dataset.theme === 'dark';
      if (nextDark === editorDark) return;
      editorDark = nextDark;
      view.dispatch({
        effects: themeCompartment.reconfigure(makeTheme(bundle, editorDark)),
      });
    }) : null;
    if (themeObserver) {
      themeObserver.observe(document.documentElement, {
        attributes: true,
        attributeFilter: ['data-theme'],
      });
    }

    // Toggle FlatPPL line comments (`#`) on the active line / selection.
    // Standard editor behaviour: if every non-blank affected line is already
    // commented, uncomment; otherwise comment. One transaction → one undo
    // step. No-op in view mode. FlatPPL's line comment is `#`; `%` doc-comments
    // and `###` block fences are treated as ordinary text (no special-casing).
    function toggleLineComment(): boolean {
      if (view.state.readOnly) return false;
      const state = view.state;
      const ranges = state.selection.ranges;
      const lineNums: number[] = [];
      const seen: Record<number, boolean> = {};
      for (let r = 0; r < ranges.length; r++) {
        const fromLine = state.doc.lineAt(ranges[r].from).number;
        const toLine   = state.doc.lineAt(ranges[r].to).number;
        for (let ln = fromLine; ln <= toLine; ln++) {
          if (!seen[ln]) { seen[ln] = true; lineNums.push(ln); }
        }
      }
      if (lineNums.length === 0) return true;

      // Remove only if EVERY non-blank affected line is already commented.
      let anyNonBlank = false;
      let allCommented = true;
      for (let i = 0; i < lineNums.length; i++) {
        const text = state.doc.line(lineNums[i]).text;
        const firstNW = text.search(/\S/);
        if (firstNW < 0) continue;
        anyNonBlank = true;
        if (text.charAt(firstNW) !== '#') { allCommented = false; break; }
      }
      if (!anyNonBlank) return true;

      const changes: Array<{ from: number; to: number; insert?: string }> = [];
      for (let i = 0; i < lineNums.length; i++) {
        const line = state.doc.line(lineNums[i]);
        const text = line.text;
        const firstNW = text.search(/\S/);
        if (allCommented) {
          if (firstNW < 0 || text.charAt(firstNW) !== '#') continue;
          const hashPos = line.from + firstNW;
          const hasSpace = text.charAt(firstNW + 1) === ' ';
          changes.push({ from: hashPos, to: hashPos + (hasSpace ? 2 : 1), insert: '' });
        } else {
          if (firstNW < 0) continue;             // skip blank lines on add
          changes.push({ from: line.from + firstNW, to: line.from + firstNW, insert: '# ' });
        }
      }
      if (changes.length === 0) return true;
      view.dispatch({ changes });
      return true;
    }

    return {
      view,
      setSource: function (text: any) {
        if (text === view.state.doc.toString()) return;
        suppressOnChange = true;
        try {
          // readOnly: true blocks `changes` transactions by default.
          // Programmatic source loads bypass that via the
          // `userEvent: 'input'`-free dispatch — readOnly only
          // rejects *user* edits in CodeMirror's contract, but to
          // be defensive we temporarily reconfigure to writable.
          const wasRO = view.state.readOnly;
          if (wasRO) {
            view.dispatch({
              effects: readOnlyCompartment.reconfigure(readOnlyExtensions(false)),
            });
          }
          // A frame can switch from a module to the main file. Undo must
          // never replace that document with source from another file.
          if (embed) view.dispatch({ effects: history.reconfigure([]) });
          view.dispatch({ changes: { from: 0, to: view.state.doc.length, insert: text } });
          if (embed) view.dispatch({ effects: history.reconfigure(bundle.history()) });
          if (wasRO) {
            view.dispatch({
              effects: readOnlyCompartment.reconfigure(readOnlyExtensions(true)),
            });
          }
        } finally {
          suppressOnChange = false;
        }
      },
      getSource: function () { return view.state.doc.toString(); },
      getLineWrapping: function () { return largeJson(view.state.doc) ? null : lineWrapping; },
      /** Soft wrap is a per-browser preference, shared by every editor. */
      setLineWrapping: function (on: boolean) {
        lineWrapping = !!on;
        writeWrapPref(lineWrapping);
        view.dispatch({
          effects: wrapCompartment.reconfigure(wrapExtensions(largeJson(view.state.doc))),
        });
      },
      /** Toggle the editor between view (readOnly + non-editable)
       *  and edit (writable + editable). The doc, selection,
       *  history and decorations all persist across the toggle —
       *  same instance, different input behaviour. */
      setReadOnly: function (ro: boolean) {
        view.dispatch({
          effects: readOnlyCompartment.reconfigure(readOnlyExtensions(!!ro)),
        });
      },
      /** Swap the file-type language pack (highlight + folding +, for
       *  FlatPPL, the engine overlay/diagnostics). `type` is the gallery's
       *  surface type (surfaces.typeForPath): 'flatppl' | 'markdown' |
       *  'hs3' | 'pyhf' | 'unknown'. Called from showSource on every file
       *  load so a `.md` / `.json` buffer never rides the FlatPPL grammar. */
      setLanguage: function (type: any) {
        activeLang = langKeyFor(type);
        view.dispatch({ effects: documentEffects(view.state.doc) });
      },
      /** Scroll the editor to the given source line (zero-indexed,
          matching the engine's tokenizer's positions). Adds a
          short-lived line-flash decoration so the destination is
          visually obvious. The DAG → source flow lands here. */
      // `silent` (the math pane's plain click): the caret and viewport
      // move and the line flashes, but the move neither fires onNavigate
      // nor takes focus — the code follows the pane, nothing else changes.
      revealLine: function (line: any, revealOpts: any) {
        const silent = !!(revealOpts && revealOpts.silent);
        const totalLines = view.state.doc.lines;
        const n = Math.max(1, Math.min(((line | 0) + 1), totalLines));
        const info = view.state.doc.line(n);
        if (silent) suppressNavigate = true;
        try {
          view.dispatch({
            selection: { anchor: info.from },
            effects: bundle.EditorView.scrollIntoView(info.from, { y: 'center' }),
          });
        } finally {
          if (silent) suppressNavigate = false;
        }
        // A later user click on the same identifier must still navigate
        // only when it is a change, exactly as if the caret had been
        // moved by hand: record where the caret now is.
        if (silent) lastCursorBinding = bindingAtCursor();
        if (flashView) flashView.flashLine(n);
        if (silent) return;
        // Don't auto-focus in view mode — the caret isn't visible
        // there anyway, and focusing the editor steals focus from
        // the DAG pane (Ctrl-click target).
        if (view.state.readOnly === false) view.focus();
      },
      replaceRange: function (from: any, to: any, text: any) {
        suppressNavigate = true;
        try {
          const wasRO = view.state.readOnly;
          if (wasRO) {
            view.dispatch({
              effects: readOnlyCompartment.reconfigure(readOnlyExtensions(false)),
            });
          }
          view.dispatch({
            changes: { from: from, to: to, insert: text },
          });
          if (wasRO) {
            view.dispatch({
              effects: readOnlyCompartment.reconfigure(readOnlyExtensions(true)),
            });
          }
        } finally {
          suppressNavigate = false;
        }
      },
      /** Selection and scroll position, for moving the buffer to another
       *  window (pane breakout). Undo history does not travel. */
      getViewState: function () {
        const sel = view.state.selection.main;
        return { anchor: sel.anchor, head: sel.head, scrollTop: view.scrollDOM.scrollTop };
      },
      setViewState: function (state: any) {
        if (!state) return;
        const length = view.state.doc.length;
        const clamp = (n: any) => Math.max(0, Math.min(length, n | 0));
        suppressNavigate = true;
        try {
          view.dispatch({ selection: { anchor: clamp(state.anchor), head: clamp(state.head) } });
        } finally {
          suppressNavigate = false;
        }
        lastCursorBinding = bindingAtCursor();
        if (typeof state.scrollTop === 'number') view.scrollDOM.scrollTop = state.scrollTop;
      },
      destroy: function () {
        if (themeObserver) themeObserver.disconnect();
        try { view.destroy(); } catch (_) {}
      },
    };
  }

  const WRAP_STORAGE_KEY = 'flatppl-web-wrap';
  function readWrapPref(): boolean {
    if (embed) return true;
    try { return globalScope.localStorage?.getItem(WRAP_STORAGE_KEY) !== '0'; }
    catch (_) { return true; }
  }
  function writeWrapPref(on: boolean): void {
    if (embed) return;
    try { globalScope.localStorage?.setItem(WRAP_STORAGE_KEY, on ? '1' : '0'); }
    catch (_) {}
  }

  globalScope.FlatPPLWebEditor = {
    mountEditor: mountEditor,
    hasBinding: (text: string, name: string) => parseCached(text).bindings.has(name),
    bindingNames: (text: string) => [...parseCached(text).bindings.keys()],
    bindingRefs: (text: string) => parseCached(text).refs,
    builtinRefs: (text: string) => parseCached(text).builtins,
    bindingSpec,
    bindingHelp(value: any, bindings: Map<string, any>) {
      const entry = bindingSpec(value, bindings);
      return entry && specHelp(entry);
    },
  };
})(typeof window !== 'undefined' ? window : globalThis);
