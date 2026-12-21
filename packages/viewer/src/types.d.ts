// Type-only imports from the engine package — pulled in via the
// cross-package subpath. `import type` is erased at runtime, so the
// viewer bundle stays decoupled from the engine bundle at build time;
// the types just sharpen our Ctx field declarations below.
import type {
  DerivationsState as EngineDerivationsState,
  EmpiricalMeasure as EngineEmpiricalMeasure,
} from '@flatppl/engine/engine-types';

// Ambient declarations for the viewer's host environment.
//
// The viewer is a browser IIFE bundle loaded into a webview (VS Code) or
// a standalone HTML page (web gallery, embed-test.html). Several runtime
// dependencies arrive as globals injected by <script> tags BEFORE the
// viewer bundle runs:
//
//   - FlatPPLEngine   — packages/engine bundle (engine.min.js)
//   - echarts         — chart library
//   - cytoscape       — graph layout / rendering
//   - dagre / cytoscape-dagre / cytoscape-bubblesets / cytoscape-layers
//
// They are not imported because the host loads them; tsc just needs to
// know they exist. ECharts and the Cytoscape group may instead arrive on
// demand (libraries.ts).
//
// The FlatPPLViewer global is the viewer's own export surface — set up
// by src/index.js and consumed by the host page.

declare global {
  // --- runtime globals injected by the host page ---

  // The engine bundle is large and dynamically structured; we leave it as
  // `any` so each call site doesn't pull in a full d.ts of the engine
  // surface (which lives in packages/engine and would couple the two
  // packages tightly via types). Tighten per-call-site with JSDoc casts
  // when a particular shape matters.
  const FlatPPLEngine: any;

  const echarts: any;
  const cytoscape: any;
  const dagre: any;

  // VS Code webview API factory. Present only inside a webview; bare-global
  // because host code references it without `window.` (matches the
  // vscode-webview runtime contract).
  function acquireVsCodeApi(): VsCodeApi;

  interface Window {
    FlatPPLViewer?: FlatPPLViewerGlobal;
    __FLATPPL_CONFIG__?: FlatPPLConfig;
    acquireVsCodeApi?: () => VsCodeApi;
  }

  // The viewer's own global. index.js merges into a pre-existing
  // FlatPPLViewer if the host populated one — see src/index.js.
  interface FlatPPLViewerGlobal {
    mount?: (container: HTMLElement, opts?: MountOpts) => void;
    [extra: string]: any;
  }

  interface FlatPPLConfig {
    /** Keep sampler rows and weights instead of mapping them to the display count. */
    retainDraws?: boolean;
    samplerWorkerUrl?: string;
    /** URL of the flatppl_wasm_api wasm-pack `--target web` glue
     *  (its .wasm next to it); unset ⇒ the math pane is unavailable. */
    wasmApiUrl?: string;
    /** Hosts that prohibit module imports inside workers load the compiler in the viewer. */
    workerModuleImports?: boolean;
    /** Where window.FlatPPLTextmate fetches its grammar and onig.wasm;
     *  unset ⇒ its page-relative `vendor/` defaults. */
    textmateGrammarUrl?: string;
    textmateWasmUrl?: string;
    /** Script URLs, in load order, of libraries the host did not load
     *  up front (see libraries.ts). */
    libraries?: { graph?: string[]; plot?: string[] };
    playground?: boolean;
    [extra: string]: any;
  }

  // VsCodeApi is exported below (out of the global block) so it can be
  // imported via `import('./types').VsCodeApi`. The interface alias here
  // keeps `acquireVsCodeApi`'s return type and `window.acquireVsCodeApi`
  // resolvable at the global scope without two separate declarations.
  type VsCodeApi = import('./types').VsCodeApi;
}

/** VS Code webview API surface. */
export interface VsCodeApi {
  postMessage(msg: any): void;
  getState(): any;
  setState(s: any): void;
}

// --- viewer-internal types ---
// Imported via JSDoc `@import { Ctx } from './types'` in source modules,
// or referenced as `import('./types').Ctx`.

// --- Plot Plan discriminated union ---
//
// buildPlotPlan() in plot-plan.ts returns one of six concrete plan
// shapes, each with a literal `mode` tag. Consumers — render-frame /
// render-plot / render-controls / render-kernel / render-profile /
// render-samples / persist / overrides — dispatch on mode. The union
// captures the structural difference (e.g. only 'profile' has
// sweepKey / outputs); the per-mode interfaces share PlanBase.
//
// Most interior fields are still `any` for v1 — they reference engine
// types (signatures, axes, presets, domains, IR) that don't yet have a
// shared TS-typed surface. Tightening them is the next per-module
// follow-up after the Plan typedef itself lands.

export interface PlanBase {
  name: string;
}

export interface ProfilePlan extends PlanBase {
  // 'profile-grid' is the same plan under a second axis: the Surface toggle in
  // the profile toolbar flips the mode, buildPlotPlan never emits it.
  mode: 'profile' | 'profile-grid';
  signature: any;
  axes: any[];
  sweepKey: string;
  /** The y (grid) axis in 'profile-grid' mode. Unused in 'profile' mode. */
  gridKey?: string | null;
  matchedPresets: any[];
  presetName: string | null;
  outputs: any[];
  outputKey: string | null;
  autoOverride: any;
  matchedDomains: any[];
  domainName: string | null;
  domainAutoOverride: any;
  /** Set lazily by buildProfileControls when the user picks a y-cutoff. */
  yCutoff?: number;
}

export interface KernelSamplePlan extends PlanBase {
  mode: 'kernel-sample';
  signature: any;
  axes: any[];
  matchedPresets: any[];
  presetName: string | null;
  autoOverride: any;
  matchedDomains: any[];
  domainName: string | null;
  domainAutoOverride: any;
}

export interface SamplesPlan extends PlanBase {
  mode: 'samples';
  discrete: boolean;
  analyticalIR: any | null;
}

export interface ArrayPlan extends PlanBase {
  mode: 'array';
}

export interface MatrixPlan extends PlanBase {
  mode: 'matrix';
  // Optional static shape hint. Present when typeinfer pinned both
  // axis lengths to literal integers; absent for computed-shape
  // rank-2 bindings (`iid(M, length(data))`, `cartpow(reals, n)`,
  // etc.). The renderer prefers the runtime measure's
  // `intrinsicShape` when both are available; this field is just a
  // performance hint that lets it skip the lookup.
  shape?: [number, number];   // rows, cols
}

export interface FixedScalarPlan extends PlanBase {
  mode: 'fixed-scalar';
  discrete: boolean;
}

export interface FixedRecordPlan extends PlanBase {
  mode: 'fixed-record';
}

export interface TuplePlan extends PlanBase {
  mode: 'tuple';
  // Provenance labels for a literal tuple construction (`(xs, ys)`):
  // element i's binding name when it's a bare ref, else `name[i+1]`.
  // Absent when the RHS isn't a literal tuple construction — the
  // renderer falls back to listScalarAxes's own `[k]` labels.
  axisLabels?: string[];
}

/** Discriminated union over the eight plan modes buildPlotPlan emits. */
export type Plan =
  | ProfilePlan
  | KernelSamplePlan
  | SamplesPlan
  | ArrayPlan
  | MatrixPlan
  | FixedScalarPlan
  | FixedRecordPlan
  | TuplePlan;

export interface PlotLevels {
  axes?: Record<string, import('./plot-axes').AxisOptions>;
  quantiles: number[];
  contours: number[];
  quick: 'violin' | 'box' | 'whiskers';
  marginal?: 'violin' | 'box' | 'whiskers' | 'jitter';
  threshold?: import('./comparison-stats').Threshold & { key: string; hidden?: boolean };
  full: boolean;
  bins: number;
  distribution?: string;
}

export interface VectorDisplay {
  style: 'auto' | 'points' | 'band';
  median: boolean;
  mean: boolean;
  interval: boolean;
  deviation: boolean;
  percent: number;
  quantiles?: number[];
  multiplier: number;
  xAxis?: import('./plot-axes').AxisOptions;
  yAxis?: import('./plot-axes').AxisOptions;
}

export type TableColumn = 'mean' | 'std' | 'ess' | 'rhat' | 'mcse' | 'histogram';

export interface TableDisplay {
  columns: Record<TableColumn, boolean>;
  showQuantiles: boolean;
  quantiles: number[];
}

/** Per-record-binding selection state set up by renderRecordMarginals. */
export interface RecordSelection {
  bindingName: string;
  focus?: string;
  /** Overview checkboxes in selection order. An empty list shows all marginals. */
  checked: string[];
  mode: 'overview' | 'density' | 'scatter' | 'correlations' | 'marginals' | 'table' | 'intervals' | 'ppc';
  intervalQuantities?: string[];
  vectorDisplay?: VectorDisplay;
  tableDisplay?: TableDisplay;
  /** Per-axis selection (correlations mode) — list of axis keys. */
  selected: string[];
  /** Generated-quantity names currently toggled on (bayesupdate posteriors only).
   *  Default []; selected columns are evaluated on the retained draws. */
  genQuantities?: string[];
}

/**
 * Per-mount context object. All viewer state lives here; every module
 * function that needs it takes `ctx` as its first or last parameter
 * (style varies per module — see each module's own JSDoc). Never
 * reach for it through a closure that wasn't passed in.
 *
 * The contract: ONE ctx per call to mount(). Field tightening from
 * `any` is incremental — the high-value fields (recordSelection,
 * Plan-typed currentPlotPlan, EmpiricalMeasure-typed measureCache,
 * etc.) have already been narrowed; the rest carry the
 * `[extra: string]: any` escape hatch until each consumer is
 * tightened.
 */
type SamplerIntegrator = 'leapfrog' | 'minimal-norm' | 'yoshida' | 'omelyan';
type SamplerCovariance = number[] | number[][] | null;
export interface Ctx {
  // ---- host adapter ----
  host: HostAdapter;

  // ---- config + constants (set in mount prologue) ----
  CONFIG: FlatPPLConfig;
  HINT: string;
  SAMPLE_COUNT: number;
  /** MC sample count M for marginalizing internal latents in an
   *  intractable density (likelihood / posterior); separate from
   *  SAMPLE_COUNT. VS Code: flatppl.visualization.marginalizationSampleCount. */
  MARGINALIZATION_COUNT: number;
  REJECTION_BUDGET: number;
  /** Inference backend + knobs for posterior (bayesupdate) measures. The
   *  engine's matBayesupdate reads this off the matCtx; 'is' (default) is the
   *  importance-sampling path, 'mh'/'emcee' run the MCMC driver. */
  inferenceOpts: { backend: string; chains: number; walkers: number | null; warmup: number; draws: number; seed: number | null; amisIters: number; amisSamples: number; smcParticles: number; smcSteps: number; smcCESS: number; nLive: number; dlogz: number;
    /** Nested-sampling constrained-draw region (mlfriends.ts). 'off' (default,
     *  region-free) is the shipped default for evidence reliability; 'whitened'
     *  (global MLFriends ellipsoid), 'identity' (RadFriends balls), and
     *  'cluster' (per-cluster local ellipsoids — fastest sampling, but logZ
     *  less reliable) are opt-in. mat-density.ts derives useRegion/region from
     *  this field, falling back to raw useRegion/region for direct runNested
     *  callers that predate this field. */
    regionMetric?: 'off' | 'whitened' | 'identity' | 'cluster';
    targetAcceptance?: number | null; maxTreeDepth?: number; maxEnergyError?: number; stepSize?: number;
    candidates?: number; radius?: number;
    metric?: 'auto' | 'diagonal' | 'dense' | 'gradient' | 'fisher' | 'priorFisher' | 'fixed' | 'pathfinder' | 'unit';
    meanTolerance?: number; importance?: boolean; linearFallback?: boolean;
    mgviMetric?: 'fisher' | 'lbfgs'; mgviSteps?: number; meanSteps?: number; residualPairs?: number;
    inlaCurvature?: 'auto' | 'observed' | 'poisson'; laplaceAxis?: number;
    solver?: 'auto' | 'dense' | 'cg'; cgTolerance?: number; cgSteps?: number;
    inverseMetric?: SamplerCovariance; integrator?: SamplerIntegrator;
    mclmcMetric?: 'diagonal' | 'unit'; mclmcStep?: number; mclmcIntegrator?: SamplerIntegrator; momentumDecay?: number;
    maxIterations?: number; historySize?: number; elboDraws?: number;
    bandwidth?: number; svgdPaths?: number;
    smcResampling?: 'systematic' | 'stratified' | 'multinomial' | 'residual';
    proposalCovariance?: SamplerCovariance; proposalScale?: number; proposalAcceptance?: number;
    essMean?: number[] | null; essCovariance?: SamplerCovariance; essMaxShrink?: number;
    initPositions?: unknown[] | null;
    // MCLMC, SVGD and birth-death Langevin; undefined selects the engine default.
    energyErrorTarget?: number; particles?: number; iterations?: number; noise?: boolean; svgdStep?: number };
  inferenceByBackend?: Map<string, Ctx['inferenceOpts']>;
  inferenceError?: { backend: string; message: string } | null;
  inferenceTargets?: Map<string, Promise<any>>;
  /** Shared onChange closure for the inference-backend selector. Clears
   *  caches, persists the choice, and re-renders. Set once in main.ts init;
   *  consumed by the record-measure plot toolbar (bayesupdate-only). */
  onInferenceChange?: () => void;
  onPriorSample?: (append: boolean) => void;
  priorSettings?: Map<string, import('./prior-sampling').PriorSettings>;
  priorDefaultCount?: number;
  /** Mouse-drag listeners owned by the currently mounted corner viewport. */
  stopPlotPanning?: () => void;
  SAMPLER_WORKER_URL: string;
  HISTORY_CAP: number;
  MODULE_TARGET: string;
  PALETTE: Record<string, string>;
  PHASE_COLORS: Record<'stochastic' | 'parametric' | 'fixed', string>;
  DRAW_EDGE_COLOR: string;
  TYPE_STYLE: Record<string, { color: string; shape: string; label: string }>;
  CODICON_PATHS: Record<string, string>;

  // ---- DOM root + cytoscape ----
  /** Container element handed to mount(). */
  X?: HTMLElement;
  cy: any;
  bb: any;
  /** The latest graph data that waits for the graph library. */
  pendingDagData?: any;
  /** Set by dispose(); a library load that settles later must not render. */
  disposed?: boolean;

  // ---- navigation history ----
  history: any[];
  currentState: any;

  // ---- sampler worker ----
  samplerWorker: Worker | null;
  samplerWorkerPromise: Promise<Worker> | null;
  samplerWorkerError: Error | null;
  /** The sampler worker's session env as of the last derivations rebuild. */
  workerEnvReset?: Record<string, any>;
  samplerReqId: number;
  pendingRequests: Map<number, { worker?: Worker; resolve: (v: any) => void; reject: (e: any) => void; onProgress?: (m: any) => void }>;
  /** Set by render-plot before an MCMC/AMIS run; runMcmcPool calls it with an
   *  aggregated fraction in [0,1] and phase string so a determinate progress
   *  bar can be drawn. Cleared when the run settles. */
  onSamplingProgress?: ((frac: number, phase: string) => void) | null;
  mcmcPool?: any[];   // transient worker pool for an in-flight MCMC posterior run
  idlePool?: { workers: Worker[]; execution: object; target?: object };

  // ---- current-render state ----
  plotEchart: any;
  plotEnabled: boolean;
  graphEnabled: boolean;
  panelSizes?: Partial<Record<import('./panels').PanelId, string>>;
  /** Pane breakout: the panels this mount may show (null: all three). */
  panelAllowed: Set<import('./panels').PanelId> | null;
  /** Pane breakout: where each panel is shown (null: never set, all docked). */
  panelPlacement: Partial<Record<import('./panels').PanelId, import('./panels').PanelPlacement>> | null;
  /** Pane breakout: re-evaluates the Pop out button; null without one. */
  refreshDetachControl: (() => void) | null;
  /** Pane breakout: samples from another window, adopted on the next plot render. */
  pendingHandover?: import('./measure-handover').MeasureHandover | null;
  handoverStatus?: import('./measure-handover').HandoverStatus;
  graphAutoFit?: boolean;
  /** Host text colour for graph labels drawn on the pane background. */
  graphInk?: string;
  sourceErrors?: import('./diagnostics').SourceDiagnostic[];
  /** Math pane (render-math.ts) visibility — the third panel of the
   *  vertical split (panels.ts). Persisted with the other two. */
  mathEnabled: boolean;
  /** Lazy-loaded flatppl_wasm_api `render_math` (render-math.ts). */
  mathRenderer?: { status: 'unconfigured' | 'loading' | 'ready' | 'failed'; render: ((requestJson: string) => string) | null; error: string | null } | null;
  /** Shared lazy instance for math rendering and derivative expansion. */
  wasmApiLoading?: Promise<any> | null;
  /** The math pane's last rendering: the model key it was built for,
   *  the Rust response (null after a failed first render) and the row
   *  count. */
  mathView?: { key: string; response: import('./math-view').MathResponse | null; rowCount: number } | null;
  /** The source text the current bindings were analysed from. Differs from
   *  `currentSource` while the editor's text fails to parse (the viewer
   *  keeps the last valid model); the math pane renders THIS source. */
  analyzedSource?: string | null;
  sourceDiagnostics?: import('./diagnostics').SourceDiagnostic[] | null;
  currentSource: string | null;
  /** Prepared source and bundle sent to model-processing workers. Editor and
   * navigation continue to use currentSource and the original bundle. */
  currentExecution?: {
    source: string;
    opts: any;
    inferenceInput?: () => unknown;
    optimise?: (rewrite: (request: any) => Promise<any>, pause?: () => Promise<void>) => Promise<any>;
  } | null;
  /** The optional rewrite is prepared on the first ordinary execution per bundle. */
  optimisingExecution?: Promise<void>;
  executionOwner?: Ctx;
  optimisedModel?: {
    execution: { source: string; opts: any };
    linkedBindings: Map<string, any>;
    linkedModuleRegistry: Record<string, any>;
    loweredModule: any;
  } | null;
  /** Latest navigation received while this model's preparation is pending. */
  pendingSourceUpdate?: { msg: any; prepared: Promise<unknown> } | null;
  /** Resolved path of the module whose DAG is currently shown (the host's
   *  bundle / router key). Drives cross-module back source-sync (spec §04);
   *  undefined for hosts that don't supply a path (plain embeds). */
  currentPath?: string | null;
  /** Original `load_module` bundle (resolved-path → source) from the host,
   *  retained for source navigation and math. Prepared worker inputs live in
   *  currentExecution. Null/undefined for a single-file model (spec §04). */
  currentBundleSources?: Record<string, string> | null;
  currentBundleFiles?: import('./bundle-context').BundleFiles | null;
  currentBundleResolutions?: import('./bundle-context').BundleResolutions | null;
  /** Engine's binding map from processSource — Map<name, BindingInfo>.
   *  The PRIMARY module alone (the DAG renders this). Null at boot before
   *  the first source loads. */
  currentBindings: Map<string, any> | null;
  /** Engine's LINKED (flattened) binding map — primary + every
   *  transitively-loaded module spliced under namespaced names (spec §04
   *  load_module). Drives derivation building / materialisation so
   *  cross-module refs resolve. Equals `currentBindings` for a single-file
   *  model. Null at boot. */
  currentLinkedBindings: Map<string, any> | null;
  currentLoweredModule: any;
  currentModuleRegistry?: Record<string, any>;
  currentVariantId: string | null;
  currentPlotBindingName: string | null;
  currentPlotPlan: Plan | null;
  /** Per-record-binding selection state. */
  recordSelection: RecordSelection | null;
  plotLevels?: PlotLevels;
  /** Anchor names (reification binding ids) whose bubble is collapsed
   *  in the DAG view. Defaults to collapsed for a bubble with >= 3
   *  members (dag.ts renderDAG), user-toggled via shift+click on the
   *  anchor node and the collapse-all/expand-all toolbar buttons.
   *  Persisted alongside plotEnabled/inferenceOpts via saveViewState. */
  collapsedReifications: Set<string>;
  rootSeed: number;

  // ---- caches ----
  /** Output of buildDerivations — bindings, derivations, fixedValues,
   *  discrete. See engine-types.d.ts DerivationsState. Null at boot
   *  before the first source is loaded; populated by mountViewer's
   *  applySourceUpdate path. */
  derivationsState: EngineDerivationsState | null;
  /** Atom-major samples keyed by binding name; sub-fields populated per
   *  measure shape (scalar / array / record / tuple / complex). The
   *  engine's shape is reused so the engine and viewer agree on the
   *  empirical-measure contract — see engine-types.d.ts EmpiricalMeasure. */
  measureCache: Map<string, EngineEmpiricalMeasure>;
  seriesCache: Map<string, { samples: Float64Array; series: import('./comparison-stats').Series }>;
  /** Cached auto-fit ranges, keyed by `${planName}|${kwarg}|D=${domainName}`.
   *  `fromAuto: true` indicates the range was computed by resolveSweepRange
   *  rather than user-set. */
  profileRangeCache: Map<string, { lo: number; hi: number; fromAuto?: boolean }>;
  /** Per-binding MLE point for likelihood plots, populated best-effort in the
   *  background (populateModeCache) and offered as the labelled `auto (MLE)`
   *  preset. 'failed' (incl. timeout) → the option is omitted. Cleared on every
   *  source rebuild. */
  modeCenterCache?: Map<string, {
    status: 'pending' | 'ready' | 'failed';
    /** Per-kwarg MLE: a scalar input → number; an array input → number[]. */
    values?: Record<string, number | number[]>;
    /** Per-AXIS-KEY Laplace curvature std (x-space) at the MLE — keyed like
     *  distributeAxes (`mu`, `theta[3]`) — the half-width a likelihood plot
     *  uses to auto-frame each sweep axis's peak (mode ± k·sd). */
    sd?: Record<string, number>;
    reason?: string;
  }>;
  /** Memoised plan-selection state per binding name. */
  planMemoryByName: Map<string, any>;
  presetOverrides: Map<string, any>;
  domainOverrides: Map<string, any>;
  pendingPresetName: string | null;
  pendingDomainName: string | null;

  // ---- escape hatch for fields that haven't been typed yet ----
  // Keep last; tighten and remove as modules are converted.
  [extra: string]: any;
}

/**
 * Host adapter. Each method is optional; viewer call sites guard with
 * `if (host.foo)` so a missing host method becomes a no-op. The default
 * adapter (host-adapter.js / defaultVscodeHost) wires the four methods
 * to vscode-webview postMessage / getState / setState; non-VS-Code hosts
 * (web gallery, embed-test) provide their own implementations.
 */
export interface HostAdapter {
  /** Optional desktop progress. A null fraction ends a run, including cancellation. */
  startRun?(): (fraction: number | null) => void;
  /** Use a single selection row with a Details toggle below the panels. */
  compactInfo?: boolean;
  /** Apply the host's equation layout without replacing the pane's navigable rows. */
  formatMath?(article: HTMLElement, bindings: import('./math-view.js').MathBinding[], response: import('./math-view.js').MathResponse): void;
  /** Optional contextual help for the selected binding's expression. */
  bindingHelp?(value: any, bindings: Map<string, any>): HTMLElement | undefined;
  postMessage?(msg: any): void;
  getState?(): any;
  setState?(s: any): void;
  /** Move the host's source view to `line` (0-based). With
   *  `preserveFocus` the cursor and viewport move but keyboard focus
   *  stays where it is (the math pane's plain click); without it the
   *  host takes the user into the editor (Ctrl/Cmd+click). */
  revealSourceLine?(line: number, name?: string, opts?: { preserveFocus?: boolean }): void;
  setTitle?(title: string): void;
  /** Navigate the host to a loaded module's file (spec §04 load_module).
   *  `path` is the resolved module path (the bundle / router key); `member`,
   *  when present, focuses the module DAG on that binding. Fired by
   *  double-clicking a `load_module` node (whole module) or a member /
   *  member-alias node (that member). */
  openModule?(path: string, member?: string): void;
  /** Move a panel into its own window. Its presence is the capability: the
   *  viewer shows the Pop out control only when the host defines it, so a
   *  host without it (VS Code) renders exactly as before. */
  detachPanel?(panel: import('./panels').PanelId | string): void;
  /** Host panes outside the viewer that the Pop out menu also lists, such
   *  as the web playground's source editor. */
  extraDetachTargets?(): { id: string; label: string }[];
  /** Bring a detached panel back; called when its toggle is clicked. */
  redockPanel?(panel: import('./panels').PanelId): void;
  /** A user gesture (graph tap, math click) changed the plotted binding.
   *  Not called for host-initiated `select`. */
  onSelect?(name: string | null): void;
  [extra: string]: any;
}

/** Arguments accepted by FlatPPLViewer.mount(). */
export interface MountOpts {
  host?: HostAdapter;
  controlsContainer?: HTMLElement | null;
  defaultPlotEnabled?: boolean;
  defaultGraphEnabled?: boolean;
  /** First-use default for the math pane (off unless the host says
   *  otherwise); a persisted user choice from loadState() wins. */
  defaultMathEnabled?: boolean;
  /** Panels this mount may show; the others lose their toggles. Absent
   *  means all three. Listed panels start enabled. */
  panels?: import('./panels').PanelId[];
  [extra: string]: any;
}

/** Plain-data state that travels with a panel between windows. */
export interface PanelSnapshot {
  graph?: {
    collapsedReifications: string[];
    viewport: { zoom: number; pan: { x: number; y: number } } | null;
    history: { targetName: string; path: string | null }[];
  };
  plot?: {
    sampleCount: number;
    marginalizationCount: number;
    rejectionBudget: number;
    rootSeed: number;
    inferenceOpts: Record<string, any>;
    recordSelection: Record<string, any> | null;
    plotLevels?: PlotLevels;
    presetOverrides: [string, any][];
    domainOverrides: [string, any][];
    planMemory: [string, any][];
  };
  math?: { scrollTop: number };
}

/** What FlatPPLViewer.mount() returns. */
export interface ViewerHandle {
  update(source: any, target: any, opts?: any): void;
  /** Original-source lint diagnostics for this exact input, including a pending preparation. */
  sourceDiagnosticsFor(source: string, context: import('./bundle-context').BundleContext):
    Promise<import('./diagnostics').SourceDiagnostic[] | null>;
  dispose(): void;
  /** Plot and highlight a binding on the host's behalf (no onSelect). */
  select(name: string | null): void;
  /** Mark a panel as shown in another window, or shown here again. */
  setPanelPlacement(panel: import('./panels').PanelId, placement: import('./panels').PanelPlacement): void;
  snapshotPanel(panel: import('./panels').PanelId): PanelSnapshot;
  restorePanel(panel: import('./panels').PanelId, snapshot: PanelSnapshot): void;
  /** Take the cached samples of a binding out of this mount, for another window. */
  exportMeasures(binding?: string | null, capBytes?: number): import('./measure-handover').MeasureHandover | null;
  /** The binding the plot panel shows, or null. */
  plottedBinding(): string | null;
  /** Park samples from another window; the next plot render adopts them if they match. */
  importMeasures(handover: import('./measure-handover').MeasureHandover | null): void;
  measureHandoverStatus(): import('./measure-handover').HandoverStatus;
}

// Module — must export something for TS to treat as a module file
// (otherwise the `declare global` block is in a script context, not a
// module-augmentation context, and `import('./types').Ctx` doesn't work).
export {};
