// Ambient declarations for the @flatppl/web gallery shell.
//
// The src/*.ts files in this package are loaded into the page as plain
// <script src="..."> tags (NOT type="module") and share state via
// window.FlatPPL* globals. Each file is its own IIFE; there's no ES
// module graph. This means tsc treats them as scripts and the shared
// runtime contract — engine, viewer, web sub-modules, vendor libs —
// has to be declared globally here.
//
// Mirror of packages/viewer/src/types.d.ts in spirit; intentionally
// kept permissive (`any` everywhere) for the initial migration so we
// don't repeat the engine surface here.

// Runtime globals injected by <script> tags BEFORE the gallery
// scripts load — see src/index.html.
declare const FlatPPLEngine: any;
declare const echarts: any;
declare const cytoscape: any;
declare const dagre: any;

interface Window {
  // The local desktop host supplies a narrow, sandboxed file bridge.
  FlatPPLDesktop?: any;
  // Engine & viewer bundles (injected by vendor/<bundle>.js).
  FlatPPLEngine?: any;
  FlatPPLViewer?: any;
  FlatPPLEditorBundle?: any;
  FlatPPLWebNotebook?: {
    isNotebook(name: string): boolean;
    mountScratch: typeof import('./scratch.js').mountScratch;
    presentation: typeof import('../../viewer/src/math-presentation.js').presentation;
    mount(host: {
      editor: any; path: string | null; context: any; editing: boolean;
      draftSnapshot(): Record<string, string>;
      setEditMode(on: boolean): void; loadWasmApi(): Promise<any>; save(): void;
      loadAnalysis(): Promise<typeof import('./analysis.js')>;
      download(bytes: Uint8Array, name: string, type?: string): void;
      navigate(path: string): void;
      pickNotebook(): void;
      pickRun?(): Promise<File | undefined>;
      changed?(): void;
      saveExport?(snapshot: any, command: string): Promise<void>;
      resolveCells?(source: string): Promise<any>;
      showSource?(): void;
    }): {
      open(files: File[]): Promise<void>; finish(): boolean; changeFile(): void;
      showSaveMenu(): boolean; moveDraft(from: string, to: string): void;
      hasUnsavedWork(): boolean; sourceChanged(): void; readOnly(on: boolean): void;
      reveal(line: number, silent: boolean): boolean;
    };
  };

  // Host config consumed by the gallery + viewer on boot.
  __FLATPPL_CONFIG__?: {
    samplerWorkerUrl?: string;
    allowEdit?: boolean;
    playground?: boolean;
    // Gallery footer links (Legal Notice, …); baked into build-flags.js
    // from the site overlay, or set by an embedding host's bootstrap.
    footerLinks?: { label: string; href: string }[];
    [extra: string]: any;
  };

  // Shared file-type / tree-bucket helpers (bundled from src/file-types.mts
  // to vendor/file-types.js; the single source of truth shared with build.mts).
  FlatPPLFileTypes?: typeof import('./file-types.mts');

  // Web sub-modules — each src/*.ts file installs its own surface here.
  FlatPPLWebRouter?: any;
  FlatPPLWebManifest?: any;
  FlatPPLWebResolver?: any;
  FlatPPLWebSurfaces?: any;
  FlatPPLWebLayout?: any;
  FlatPPLWebFooter?: any;
  FlatPPLWebEditor?: any;
  FlatPPLWebEphemeral?: any;
  FlatPPLWebUserStore?: any;
  FlatPPLWebBundles?: any;
  FlatPPLWebFormula: {
    open(load: () => Promise<any>, files: {
      path?: string;
      tables: HTMLOptionElement[];
      read(path: string): Promise<Uint8Array | null>;
    },
      save: (name: string, files: Record<string, Uint8Array>) => Promise<void>): void;
  };
  FlatPPLWeb?: any;
  // Pane breakout: the session between the playground and detached panels.
  FlatPPLPaneSession?: any;
  FlatPPLPaneOwner?: any;
  FlatPPLWebRemoteEditor?: any;
}

// Share-link dictionaries (packages/share), embedded in the share worker by esbuild's binary loader.
declare module '*.zdict' {
  const bytes: Uint8Array;
  export default bytes;
}
