// @flatppl/web — right-pane surface registry (Phase 1).
//
// The gallery's right pane is no longer "the FlatPPL viewer" — it is a
// file-type-dependent SURFACE chosen from a registry. This is the
// mechanism that keeps the gallery framework-neutral: FlatPPL is ONE
// registered surface (wrapping the shared viewer bundle), Markdown is
// another (a live preview), and any unrecognised type falls back to a
// neutral placeholder — the reserved slot for future native pyhf / HS3 /
// Stan / … surfaces. No type is privileged or hard-wired; the FlatPPL
// surface happens to be the rich one only because FlatPPL ships a JS
// engine, which is a capability difference, not a structural one.
//
// Contract (mirrors the viewer's own mount→{update,dispose} lifecycle):
//
//   SurfaceFactory(container, ctx) -> SurfaceHandle
//   SurfaceHandle { update(input), dispose() }
//   SurfaceInput  { source, target?, fileName?, opts? }
//   SurfaceCtx    { host?, config? }
//
// The PaneController owns the single right-pane container and dispatches
// by file type: a SAME-type switch just calls update() (cheap — no
// re-mount); a CROSS-type switch disposes the active surface and mounts
// the new one. The dispose() is load-bearing — without it a FlatPPL→
// Markdown switch would orphan a sampler worker + cytoscape/echarts +
// the window 'message' listener (see the viewer's mount() teardown).
//
// Loaded as a plain <script> installing window.FlatPPLWebSurfaces, like
// every other gallery sub-module (no ES module graph — see globals.d.ts).

(function (globalScope: any) {
  'use strict';

  // ---- file-type detection -------------------------------------------
  //
  // Derived from the path extension. The classification itself lives in the
  // shared file-types module (window.FlatPPLFileTypes, bundled to
  // vendor/file-types.js and loaded before this script) so build.mts and
  // the runtime can't drift. This wrapper stays the gallery's public API
  // (window.FlatPPLWebSurfaces.typeForPath) and degrades gracefully to
  // 'flatppl' if the global is somehow absent.
  function typeForPath(path: any): string {
    const ft = (globalScope as any).FlatPPLFileTypes;
    return ft && typeof ft.typeForPath === 'function' ? ft.typeForPath(path) : 'flatppl';
  }

  // ---- surfaces ------------------------------------------------------

  // FlatPPL: the existing viewer bundle is one surface. mount() injects
  // its own markup into `container`; we adapt its (source, target, opts)
  // update signature to the registry's input object and delegate dispose
  // to the viewer's real teardown.
  function flatpplSurface(container: any, ctx: any): any {
    const V = globalScope.FlatPPLViewer;
    if (!V || typeof V.mount !== 'function') {
      container.innerHTML =
        '<div class="surface-placeholder"><p>FlatPPL viewer unavailable.</p></div>';
      return { update: function () {}, dispose: function () {} };
    }
    const embed = ctx?.config?.embed;
    const panel = embed && embed.view !== 'full' ? embed.panel : null;
    const handle = V.mount(container, {
      host: ctx && ctx.host,
      panels: panel ? [panel === 'plots' ? 'plot' : panel] : undefined,
      defaultPlotEnabled: true,
      defaultGraphEnabled: !globalScope.matchMedia?.('(max-width: 600px)').matches,
    });
    return {
      // The viewer's own handle, for the pane breakout (pane-owner.ts).
      viewer: handle,
      update: function (input: any) {
        handle.update(input.source, input.target || null, input.opts || {});
      },
      dispose: function () {
        try { if (handle && handle.dispose) handle.dispose(); } catch (_) {}
      },
    };
  }

  // Markdown: a live preview over the viewer's renderDoc pipeline
  // (marked + Temml MathML) — the SAME renderer that drives the DAG
  // tooltips, so styling stays consistent and the gallery bundles no
  // extra markdown library. The renderer escapes HTML and the web host
  // supplies image consent for every Markdown surface, including hovers.
  function markdownSurface(container: any, _ctx: any): any {
    container.innerHTML = '<div class="surface-markdown markdown-body" tabindex="0"></div>';
    const host = container.querySelector('.surface-markdown');
    const renderDoc = globalScope.FlatPPLViewer && globalScope.FlatPPLViewer.renderDoc;
    return {
      update: function (input: any) {
        const md = input && input.source != null ? String(input.source) : '';
        if (!host) return;
        // renderDoc takes a DocComment ({ markup, lines }), NOT a raw
        // string — it is the FlatPPL doc-comment renderer (marked + Temml
        // MathML). Wrap the file body as a `md` doc-comment so the whole
        // document (headings / tables / code / $math$) rides the same
        // pipeline. It returns null for empty content → plain-text fallback.
        if (typeof renderDoc === 'function') {
          try {
            const html = renderDoc({ markup: 'md', lines: md.split(/\r?\n/) });
            if (html != null) { host.innerHTML = html; return; }
          } catch (_) { /* fall through to plain text */ }
        }
        host.textContent = md;  // no renderer / empty / error → readable fallback
      },
      dispose: function () { try { container.innerHTML = ''; } catch (_) {} },
    };
  }

  // HTML: the page as the browser shows it — the "Export math as HTML"
  // document (MathML + its own scoped CSS, no scripts) or any .html the
  // user uploaded. Shown in a sandboxed iframe with an EMPTY sandbox
  // list: no scripts, no forms, no same-origin access, so an uploaded
  // page cannot reach the gallery's storage or run anything. Content
  // rides `srcdoc`; a fresh iframe per update keeps a page's own state
  // from leaking across files.
  function htmlSurface(container: any, _ctx: any): any {
    container.innerHTML = '<div class="surface-html"></div>';
    const host = container.querySelector('.surface-html');
    return {
      update: function (input: any) {
        if (!host) return;
        host.innerHTML = '';
        const source = input && input.source != null ? String(input.source) : '';
        let frame: HTMLIFrameElement | undefined;
        function render(allowNetwork: boolean) {
          frame?.remove();
          frame = document.createElement('iframe');
          frame.setAttribute('sandbox', '');
          frame.setAttribute('title', (input && input.fileName) || 'HTML document');
          // The empty sandbox blocks scripts and storage, not resource loads.
          // Install CSP before any document bytes, including its own meta tags.
          const policy = "default-src 'none'; base-uri 'none'; form-action 'none';"
            + " style-src 'unsafe-inline'; img-src data: blob:; font-src data:; media-src data: blob:";
          // Explicit approval restores the existing HTML rendering contract,
          // including media, embedded resources and relative URLs via <base>.
          // The empty sandbox remains in force for both versions.
          frame.srcdoc = allowNetwork ? source
            : '<!doctype html><meta http-equiv="Content-Security-Policy" content="' + policy + '">' + source;
          host.appendChild(frame);
        }
        const load = document.createElement('button');
        load.className = 'fp-btn';
        load.textContent = 'Load external resources';
        load.title = 'Allow this HTML document to contact external servers, including redirect destinations.';
        load.onclick = () => { load.remove(); render(true); };
        host.appendChild(load);
        render(false);
      },
      dispose: function () { try { container.innerHTML = ''; } catch (_) {} },
    };
  }

  function previewSurface(container: any): any {
    return {
      update(input: any) {
        container.innerHTML = '';
        const note = document.createElement('p');
        note.textContent = 'Shared model preview. Inspect the files before running. Models can use substantial time and memory.';
        const run = document.createElement('button');
        run.className = 'fp-btn';
        run.textContent = 'Run preview';
        run.onclick = input.opts.run;
        container.appendChild(note);
        container.appendChild(run);
      },
      dispose() { container.innerHTML = ''; },
    };
  }

  // Data are text, never markup or FlatPPL. Preserve the original numeric
  // tokens rather than parsing and serializing JSON through binary64.
  function dataSurface(container: any, _ctx: any): any {
    const pre = document.createElement('pre');
    pre.className = 'surface-data';
    pre.tabIndex = 0;
    pre.setAttribute('aria-label', 'Data file');
    container.appendChild(pre);
    return {
      update: function (input: any) {
        pre.textContent = input && input.source != null ? String(input.source) : '';
      },
      dispose: function () { pre.remove(); },
    };
  }

  // Placeholder: neutral "nothing to visualise yet" pane for any type
  // without a registered surface (pyhf / HS3 / Stan / Julia / …). The
  // reserved slot a future native surface drops into. hs3/pyhf get a
  // pointer to the Tools button's converter — those two DO have a path
  // to a visualisable surface, just not directly; the LaTeX and Typst
  // math exports are sources for a compiler, so they name it.
  function placeholderSurface(container: any, _ctx: any): any {
    return {
      update: function (input: any) {
        const type = input && input.type;
        let msg = 'No visualization available.';
        if (type === 'hs3' || type === 'pyhf' || type === 'model-json') {
          msg = 'For HS³ or pyhf models, choose Tools → Convert to FlatPPL.';
        } else if (type === 'latex') {
          msg = 'A LaTeX source. Compile it with LuaLaTeX or XeLaTeX (unicode-math).';
        } else if (type === 'typst') {
          msg = 'A Typst source. Compile it with the typst compiler.';
        }
        container.innerHTML = '<div class="surface-placeholder"><p>' + msg + '</p></div>';
      },
      dispose: function () { try { container.innerHTML = ''; } catch (_) {} },
    };
  }

  // ---- registry ------------------------------------------------------
  //
  // type → factory. The SOLE right-pane dispatch — no FlatPPL fast-path
  // anywhere else. New surfaces register here (later: lazily, so a
  // deployment only ships what it registers).
  const REGISTRY: Record<string, any> = {
    flatppl: flatpplSurface,
    markdown: markdownSurface,
    html: htmlSurface,
    json: dataSurface,
    data: dataSurface,
    preview: previewSurface,
  };

  function resolveSurface(type: any): any {
    return REGISTRY[type] || placeholderSurface;
  }

  // ---- pane controller -----------------------------------------------
  //
  // Owns the single right-pane container + the active surface. update()
  // keeps the existing `viewer.update(source, target, opts)` signature so
  // every call site is unchanged; it derives the active file from
  // getActivePath() (the router is the source of truth for "what's
  // shown"), picks the surface, disposes-and-remounts on a type change,
  // and forwards the update.
  function createPaneController(container: any, ctx: any, getActivePath: any): any {
    const embed = ctx?.config?.embed;
    const sourceOnly = embed?.view === 'source' || embed?.view === 'notebook';
    let currentType: string | null = null;
    let handle: any = null;

    function ensure(type: string) {
      if (type === currentType && handle) return;
      if (handle) { try { handle.dispose(); } catch (_) {} handle = null; }
      // CodeMirror can lint the resolved bundle without a hidden viewer.
      if (!sourceOnly || type === 'preview') handle = resolveSurface(type)(container, ctx || {});
      currentType = type;
    }

    return {
      // The first set of controls does not depend on resolving the model.
      mountCurrent() {
        // A shared embed starts with an inert preview, even for viewer-only presets.
        if (!embed) ensure(typeForPath(getActivePath()));
      },
      update: function (source: any, target: any, opts: any) {
        const path = (typeof getActivePath === 'function') ? getActivePath() : null;
        let type = opts?.preview ? 'preview' : typeForPath(path);
        if (!opts?.preview && (globalScope.FlatPPLFileTypes?.isJsonDraft(path, source)
            || (type === 'json' && source.length > 1024 * 1024))) {
          type = 'model-json';
        }
        ensure(type);
        if (handle) {
          handle.update({ source: source, target: target || null, fileName: path, type: type, opts: opts });
        }
      },
      dispose: function () {
        if (handle) { try { handle.dispose(); } catch (_) {} handle = null; }
        currentType = null;
      },
      // Exposed for tests / diagnostics — the active surface type.
      currentType: function () { return currentType; },
      // The FlatPPL viewer's handle while that surface is active, else null.
      viewerHandle: function () { return handle && handle.viewer ? handle.viewer : null; },
    };
  }

  globalScope.FlatPPLWebSurfaces = {
    typeForPath: typeForPath,
    resolveSurface: resolveSurface,
    createPaneController: createPaneController,
  };
})(typeof window !== 'undefined' ? window : globalThis);
