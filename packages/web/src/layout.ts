// @flatppl/web — responsive workspace layout.
//
// Wide screens retain the user's saved pane widths. Narrow screens use one
// column with a modal Files drawer, without overwriting those desktop widths.
// Content toggles always leave at least one pane visible, at every viewport size.
// The viewer observes its container, so changing panes needs no data reload.

'use strict';

(function (globalScope: any) {
  const STORAGE_KEY = 'flatppl-web-layout-v1';
  const MIN_FILES_WIDTH = 120;
  const MAX_FILES_WIDTH = 600;
  const MIN_PANE_PX = 200;
  const HANDLE_PX = 12;
  const embed = globalScope.__FLATPPL_CONFIG__?.embed?.view;

  interface LayoutState {
    filesWidth: number;
    sourceFrac: number;
    viewerFrac: number;
    collapsed: boolean;
  }
  type MainPane = 'source' | 'viewer';
  type Divider = 'files-source' | 'source-viewer';
  const DEFAULTS: LayoutState = {
    filesWidth: 240, sourceFrac: 1, viewerFrac: 1.5, collapsed: false,
  };

  /** Ignore malformed or unavailable preferences without preventing startup. */
  function loadState(): LayoutState {
    try {
      const parsed = JSON.parse(globalScope.localStorage.getItem(STORAGE_KEY));
      return {
        filesWidth: clamp(parsed.filesWidth, MIN_FILES_WIDTH, MAX_FILES_WIDTH, DEFAULTS.filesWidth),
        sourceFrac: clamp(parsed.sourceFrac, 0.01, 10, DEFAULTS.sourceFrac),
        viewerFrac: clamp(parsed.viewerFrac, 0.01, 10, DEFAULTS.viewerFrac),
        collapsed: parsed.collapsed === true,
      };
    } catch (_) {
      return { ...DEFAULTS };
    }
  }

  function saveState(state: LayoutState) {
    if (embed) return;
    try {
      globalScope.localStorage.setItem(STORAGE_KEY, JSON.stringify(state));
    } catch (_) { /* Preferences are optional when browser storage is unavailable. */ }
  }

  function clamp(n: number, lo: number, hi: number, fallback = lo) {
    return typeof n === 'number' && Number.isFinite(n) ? Math.max(lo, Math.min(hi, n)) : fallback;
  }

  /** Own the workspace geometry and focus lifecycle, independent of file routing. */
  function install(opts?: { toggleButton?: HTMLElement | null; onDockSource?: () => void }) {
    const app = document.getElementById('app');
    const filesPane = document.getElementById('files-pane');
    const sourcePane = document.getElementById('source-pane');
    const viewerPane = document.getElementById('viewer-pane');
    if (!app || !filesPane || !sourcePane || !viewerPane) {
      console.warn('[@flatppl/web] layout.install: required elements missing');
      return null;
    }

    const toggleButton = opts?.toggleButton;
    const closeButton = document.getElementById('close-files-btn');
    const backdrop = document.getElementById('files-backdrop');
    const sourceButton = document.getElementById('show-source-btn');
    const viewerButton = document.getElementById('show-viewer-btn');
    const sourceToolbar = document.getElementById('source-toolbar');
    const paneSwitch = document.getElementById('pane-switch');
    const media = globalScope.matchMedia('(max-width: 900px)') as MediaQueryList;
    const state = embed ? { ...DEFAULTS, collapsed: embed !== 'full' } : loadState();
    let compact = media.matches;
    let focusedPane: MainPane | null = compact ? 'source' : null;
    let preview = false;
    const fixedPane: MainPane | null = !embed || embed === 'split' || embed === 'full' ? null
      : embed === 'source' || embed === 'notebook' ? 'source' : 'viewer';
    const canShowFiles = () => !embed || (embed === 'full' && !preview);
    // Pane breakout: the source editor lives in another window, so only the
    // visualization shows here, and the Source button brings the editor back.
    let sourceDetached = false;
    const effective = (): MainPane | null => preview ? 'source' : fixedPane ?? (sourceDetached ? 'viewer' : focusedPane);
    let drawerOpen = false;
    let drawerOpener: HTMLElement | null = null;
    let finishResize: (() => void) | null = null;

    const handleFS = createHandle('files-source', 'Resize Files', 'files-pane source-pane');
    const handleSV = createHandle('source-viewer', 'Resize Source and Visualization', 'source-pane viewer-pane');
    app.insertBefore(handleFS, sourcePane);
    app.insertBefore(handleSV, viewerPane);

    /** Expose the same constrained resize operation to pointer and keyboard users. */
    function createHandle(which: Divider, label: string, controls: string) {
      const el = document.createElement('div');
      el.className = 'resize-handle';
      el.dataset.resize = which;
      el.tabIndex = 0;
      el.setAttribute('role', 'separator');
      el.setAttribute('aria-label', label);
      el.setAttribute('aria-orientation', 'vertical');
      el.setAttribute('aria-controls', controls);
      el.title = 'Drag or use Left and Right arrow keys to resize';
      el.addEventListener('pointerdown', (ev) => startResize(el, which, ev));
      el.addEventListener('keydown', (ev) => {
        if (compact || (which === 'source-viewer' && effective())) return;
        const { filesWidth, area, maxFiles } = measure();
        const current = which === 'files-source' ? filesWidth : sourceWidth(area);
        const min = which === 'files-source' ? MIN_FILES_WIDTH : MIN_PANE_PX;
        const max = which === 'files-source' ? maxFiles : area - MIN_PANE_PX;
        const step = ev.shiftKey ? 50 : 20;
        let next: number;
        if (ev.key === 'ArrowLeft') next = current - step;
        else if (ev.key === 'ArrowRight') next = current + step;
        else if (ev.key === 'Home') next = min;
        else if (ev.key === 'End') next = max;
        else return;
        ev.preventDefault();
        resize(which, next);
        saveState(state);
      });
      return el;
    }

    /** Clamp display widths against this viewport, while retaining saved preferences. */
    function measure() {
      const style = globalScope.getComputedStyle(app);
      const width = app!.clientWidth - parseFloat(style.paddingLeft) - parseFloat(style.paddingRight);
      const mainMinimum = effective() ? MIN_PANE_PX : MIN_PANE_PX * 2 + HANDLE_PX;
      const maxFiles = Math.max(MIN_FILES_WIDTH, Math.min(MAX_FILES_WIDTH, width - mainMinimum - HANDLE_PX));
      const filesWidth = state.collapsed || preview ? 0 : clamp(state.filesWidth, MIN_FILES_WIDTH, maxFiles);
      const area = width - (filesWidth ? filesWidth + HANDLE_PX : 0) - (effective() ? 0 : HANDLE_PX);
      return { filesWidth, area, maxFiles };
    }

    function sourceWidth(area: number) {
      return clamp(area * state.sourceFrac / (state.sourceFrac + state.viewerFrac), MIN_PANE_PX, area - MIN_PANE_PX);
    }

    /** Keep hidden panes out of both keyboard navigation and the accessibility tree. */
    function applyGrid() {
      const { filesWidth, area, maxFiles } = measure();
      const sourcePx = sourceWidth(area);
      const sourcePart = effective() === 'viewer' ? '0px' : effective() === 'source' ? '1fr' : sourcePx + 'fr';
      const viewerPart = effective() === 'source' ? '0px' : effective() === 'viewer' ? '1fr' : (area - sourcePx) + 'fr';
      app!.style.gridTemplateColumns = compact ? 'minmax(0, 1fr)'
        : `${filesWidth}px ${filesWidth ? HANDLE_PX : 0}px minmax(0, ${sourcePart}) ${effective() ? 0 : HANDLE_PX}px minmax(0, ${viewerPart})`;
      app!.dataset.layout = compact ? 'compact' : 'wide';
      app!.dataset.mainPane = effective() || 'split';
      filesPane!.hidden = compact ? !drawerOpen : !filesWidth;
      sourcePane!.hidden = effective() === 'viewer';
      if (sourceToolbar) sourceToolbar.hidden = !!embed || sourcePane!.hidden;
      if (paneSwitch && embed) paneSwitch.hidden = preview || !!fixedPane || (embed === 'split' && !compact);
      if (toggleButton && embed) toggleButton.hidden = !canShowFiles();
      viewerPane!.hidden = effective() === 'source';
      handleFS.hidden = compact || !filesWidth;
      handleSV.hidden = compact || effective() !== null;
      if (backdrop) backdrop.hidden = !compact || !drawerOpen;
      if (compact && drawerOpen) {
        filesPane!.setAttribute('role', 'dialog');
        filesPane!.setAttribute('aria-modal', 'true');
      } else {
        filesPane!.removeAttribute('role');
        filesPane!.removeAttribute('aria-modal');
      }
      for (const child of Array.from(app!.children)) {
        if (child !== filesPane && child !== backdrop) (child as HTMLElement).inert = compact && drawerOpen;
      }
      const filesVisible = !filesPane!.hidden;
      toggleButton?.setAttribute('aria-expanded', String(filesVisible));
      toggleButton?.setAttribute('aria-pressed', String(filesVisible));
      if (toggleButton) toggleButton.title = filesVisible ? 'Hide file list' : 'Show file list';
      sourceButton?.setAttribute('aria-pressed', String(!sourcePane!.hidden));
      viewerButton?.setAttribute('aria-pressed', String(!viewerPane!.hidden));
      if (sourceButton) sourceButton.title = sourceDetached ? 'Source is in a separate window. Select to return it here.'
        : sourcePane!.hidden || (embed && compact) ? 'Show Source'
        : effective() ? 'Switch to Visualization' : 'Hide Source';
      // Shown, in another window.
      if (sourceDetached) sourceButton?.setAttribute('aria-pressed', 'true');
      sourceButton?.classList.toggle('detached', sourceDetached);
      if (viewerButton) viewerButton.title = viewerPane!.hidden || (embed && compact) ? 'Show Visualization'
        : effective() ? 'Switch to Source' : 'Hide Visualization';
      if (!handleFS.hidden) setRange(handleFS, MIN_FILES_WIDTH, maxFiles, filesWidth, 'Files');
      if (!handleSV.hidden) setRange(handleSV, MIN_PANE_PX, area - MIN_PANE_PX, sourcePx, 'Source');
    }

    function setRange(handle: HTMLElement, min: number, max: number, value: number, name: string) {
      handle.setAttribute('aria-valuemin', String(Math.round(min)));
      handle.setAttribute('aria-valuemax', String(Math.round(max)));
      handle.setAttribute('aria-valuenow', String(Math.round(value)));
      handle.setAttribute('aria-valuetext', `${name} width ${Math.round(value)} pixels`);
    }

    /** Convert pixel input to the existing saved ratio, shared by both input methods. */
    function resize(which: Divider, width: number) {
      const { area, maxFiles } = measure();
      if (which === 'files-source') {
        state.filesWidth = clamp(width, MIN_FILES_WIDTH, maxFiles);
      } else {
        const fraction = clamp(width, MIN_PANE_PX, area - MIN_PANE_PX) / area;
        state.sourceFrac = fraction * 2.5;
        state.viewerFrac = (1 - fraction) * 2.5;
      }
      applyGrid();
    }

    /** Pointer capture also handles touch, pen, and a drag leaving its divider. */
    function startResize(handle: HTMLElement, which: Divider, ev: PointerEvent) {
      if (ev.button !== 0 || compact) return;
      ev.preventDefault();
      finishResize?.();
      handle.focus();
      const { filesWidth, area } = measure();
      const startWidth = which === 'files-source' ? filesWidth : sourceWidth(area);
      const onMove = (move: PointerEvent) => {
        if (move.pointerId === ev.pointerId) resize(which, startWidth + move.clientX - ev.clientX);
      };
      const onEnd = (end: PointerEvent) => {
        if (end.pointerId === ev.pointerId) finishResize?.();
      };
      const oldCursor = app!.style.cursor;
      const oldSelect = app!.style.userSelect;
      finishResize = () => {
        document.removeEventListener('pointermove', onMove);
        document.removeEventListener('pointerup', onEnd);
        document.removeEventListener('pointercancel', onEnd);
        handle.removeEventListener('lostpointercapture', onEnd);
        if (handle.hasPointerCapture(ev.pointerId)) handle.releasePointerCapture(ev.pointerId);
        app!.style.cursor = oldCursor;
        app!.style.userSelect = oldSelect;
        finishResize = null;
        saveState(state);
      };
      handle.setPointerCapture(ev.pointerId);
      app!.style.cursor = 'col-resize';
      app!.style.userSelect = 'none';
      document.addEventListener('pointermove', onMove);
      document.addEventListener('pointerup', onEnd);
      document.addEventListener('pointercancel', onEnd);
      handle.addEventListener('lostpointercapture', onEnd);
    }

    /** Opening the finder must work even when the desktop sidebar was collapsed. */
    function revealFiles() {
      if (!canShowFiles()) return;
      if (compact) {
        if (!drawerOpen) drawerOpener = document.activeElement as HTMLElement | null;
        drawerOpen = true;
      } else if (state.collapsed) {
        state.collapsed = false;
        saveState(state);
      }
      applyGrid();
      document.getElementById('file-filter')?.focus();
    }

    /** File selection closes only the mobile drawer, preserving the desktop sidebar. */
    function closeFiles() {
      if (!drawerOpen) return;
      drawerOpen = false;
      applyGrid();
      if (drawerOpener?.isConnected && !drawerOpener.closest('[hidden]')) drawerOpener.focus();
      else toggleButton?.focus();
      drawerOpener = null;
    }

    function toggleFiles() {
      if (!canShowFiles()) return;
      if (compact) {
        if (drawerOpen) closeFiles();
        else revealFiles();
      } else {
        state.collapsed = !state.collapsed;
        applyGrid();
        saveState(state);
      }
    }

    /** Reveal cross-pane navigation targets without changing an existing split view. */
    function showPane(pane: MainPane) {
      if (preview || fixedPane || (sourceDetached && pane === 'source')) return;
      const otherPane = pane === 'source' ? viewerPane : sourcePane;
      const moveFocus = focusedPane !== null && (otherPane!.contains(document.activeElement)
        || (pane === 'viewer' && sourceToolbar?.contains(document.activeElement)));
      if (focusedPane) focusedPane = pane;
      closeFiles();
      applyGrid();
      if (moveFocus) (pane === 'source' ? sourceButton : viewerButton)?.focus();
    }

    /** Hiding the sole visible pane switches to its peer, so the workspace stays usable. */
    function togglePane(pane: MainPane) {
      if (preview || fixedPane) return;
      if (embed && compact) return showPane(pane);
      if (sourceDetached) {
        if (pane === 'source') opts?.onDockSource?.();
        return;
      }
      finishResize?.();
      const other = pane === 'source' ? 'viewer' : 'source';
      // Give the plot the full height on phones. Source can still restore the split.
      focusedPane = compact && pane === 'viewer' && focusedPane === 'source'
        ? 'viewer' : focusedPane === other ? null : other;
      applyGrid();
    }

    toggleButton?.addEventListener('click', toggleFiles);
    closeButton?.addEventListener('click', closeFiles);
    backdrop?.addEventListener('click', closeFiles);
    sourceButton?.addEventListener('click', () => togglePane('source'));
    viewerButton?.addEventListener('click', () => togglePane('viewer'));

    // The modal drawer keeps focus within Files. Inert siblings also block
    // pointer activation and screen-reader navigation through the backdrop.
    document.addEventListener('keydown', (ev) => {
      if (!compact || !drawerOpen) return;
      if (ev.key === 'Escape') {
        ev.preventDefault();
        closeFiles();
      } else if (ev.key === 'Tab') {
        const controls = Array.from(filesPane!.querySelectorAll<HTMLElement>(
          'button:not([disabled]), input:not([disabled]), a[href], [tabindex="0"]',
        )).filter((el) => el.getClientRects().length > 0);
        const first = controls[0];
        const last = controls[controls.length - 1];
        if (ev.shiftKey && document.activeElement === first) { ev.preventDefault(); last?.focus(); }
        else if (!ev.shiftKey && document.activeElement === last) { ev.preventDefault(); first?.focus(); }
      }
    });
    media.addEventListener('change', () => {
      finishResize?.();
      closeFiles();
      compact = media.matches;
      if (embed) focusedPane = compact ? 'source' : null;
      applyGrid();
    });
    globalScope.addEventListener('resize', () => { finishResize?.(); applyGrid(); });
    applyGrid();

    return {
      toggleFiles, revealFiles, closeFiles, showPane,
      // Preview takes precedence over navigation, pane clicks and viewport
      // changes until the reader lets the requested view run.
      setPreview(on: boolean) {
        if (!embed || preview === on) return;
        finishResize?.();
        closeFiles();
        preview = on;
        app.dataset.preview = String(on);
        applyGrid();
      },
      setSourceDetached(on: boolean) { sourceDetached = !!on; finishResize?.(); applyGrid(); },
      isCollapsed: () => filesPane.hidden,
    };
  }

  globalScope.FlatPPLWebLayout = { install };
})(typeof window !== 'undefined' ? window : globalThis);
