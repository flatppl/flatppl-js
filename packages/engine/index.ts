'use strict';

const variants = require('./variants.ts');
const { tokenize, T } = require('./tokenizer.ts');
const { parse } = require('./parser.ts');
const { analyze, collectIdentRefs, sliceSource,
  planRename, isValidBindingName, isValidPlaceholderText,
  findEnclosingRanges, computePhases } = require('./analyzer.ts');
const { computeSubDAG, computeFullDAG, findBindingAtLine } = require('./dag.ts');
const disintegrate = require('./disintegrate.ts');
const AST = require('./ast.ts');
const builtins = require('./builtins.ts');
const rng = require('./rng.ts');
const lower = require('./lower.ts');
const orchestrator = require('./orchestrator.ts');
const histogram = require('./histogram.ts');
const empirical = require('./empirical.ts');
const materialiser = require('./materialiser.ts');
const density = require('./density.ts');
const mcRecipe = require('./mc-recipe.ts');
const clm = require('./clm.ts');
const value = require('./value.ts');
const types = require('./types.ts');
const typeinfer = require('./typeinfer.ts');
const pir = require('./pir.ts');
const pirSexpr = require('./pir-sexpr.ts');
const standardModules = require('./standard-modules.ts');
const dataload = require('./dataload.ts');
const { resolveModulePath, resolveBundlePath } = require('./module-resolve.ts');
const { loadDependencies, fixedStringAliases } = require('./bundle-deps.ts');
const { linkModules } = require('./module-link.ts');
const perfConfig = require('./perf-config.ts');
const optimizer = require('./optimizer/index.ts');
const generatedQuantities = require('./generated-quantities.ts');
const posteriorPredictive = require('./posterior-predictive.ts');
const limitations = require('./limitations.ts');
const { runPreparation } = require('./preparation.ts');
// NOTE: ./sampler and ./worker are NOT re-exported here. The main-thread
// engine bundle (lib/engine.min.js) is kept small by stubbing @stdlib at
// build time via build-vendor.mts + build-stdlib-stub.mts; the sampler-
// worker bundle (lib/sampler-worker.min.js) carries the real numerics.
// Main-thread code that needs sampling must route through the worker's
// postMessage protocol — see engine/worker.ts for the protocol.

/**
 * Parse and analyze a FlatPPL source text in one call.
 *
 * @param {string} source — surface source
 * @param {object} [opts]
 *   - opts.variant — variant id string ('flatppl') or a variant
 *                    object from ./variants. Canonical FlatPPL is
 *                    the only surface form (spec §05); the seam is
 *                    retained for forward-compatibility. Wins over
 *                    path.
 *   - opts.path    — source path, used to resolve relative module/data paths.
 *   - opts.bundle  — prefetched module/data bundle (spec §04/§07). Shape:
 *                      { sources, files?, resolutions? }
 *                    Sources hold module text, files hold data bytes, and
 *                    resolutions retain mounted module/data edges.
 *                    async I/O is the host's responsibility (VS Code:
 *                    vscode.workspace.fs; web: fetch). Defaults to an
 *                    empty bundle when omitted. Architectural decisions
 *                    locked 2026-05-10 (see TODO-flatppl-js.md
 *                    "Multi-file models").
 * Returns { ast, bindings, symbols, diagnostics, variant, bundle }.
 */
type LoadedDataVisitor = (path: string, offset: number, schema: any, expression: any) => void;
type DataLoad = Parameters<LoadedDataVisitor>;

function processSource(source: string, opts?: any, onBuiltinCall?: (name: string, loc: any, path: string) => void,
  onLoadedData?: LoadedDataVisitor) {
  return runPreparation(processSourceSteps(source, opts, onBuiltinCall, onLoadedData));
}

function* processSourceSteps(source: string, opts?: any, onBuiltinCall?: (name: string, loc: any, path: string) => void,
  onLoadedData?: LoadedDataVisitor) {
  const variant = variants.resolveVariant(opts);
  // Normalise the bundle to its canonical shape — every downstream
  // consumer can read `bundle.sources` without null-guarding.
  const bundle = _normaliseBundle(opts && opts.bundle);
  // Did the host opt into multi-file resolution by supplying a bundle?
  // A bundle-less call (an editor's inline-lint pass, a unit test) hasn't
  // pre-fetched the `.flatppl` dependencies, so an unresolvable
  // `load_module` is NOT reported — it would be spurious noise on a valid
  // multi-file model. With a bundle present, a genuinely missing
  // dependency IS an error.
  const bundleProvided = !!(opts && opts.bundle);
  // The primary module's own path: the importer path against which its
  // `load_module(...)` dependencies resolve (spec §04 "Path resolution").
  // The host supplies it via `opts.path`; a standalone compile (no path)
  // resolves deps relative to the bundle root.
  const entryPath = (opts && typeof opts.path === 'string' && opts.path)
    ? opts.path : '<entry>';

  const { primary, modules } = yield* _compileModuleGraph(source, entryPath, bundle, variant, bundleProvided, onBuiltinCall, onLoadedData);

  // `linkedBindings` is the engine-internal FLATTENED binding map (spec
  // §11: tooling may flatten internally) — the primary plus every
  // transitively-loaded module spliced under namespaced names, with refs
  // rewritten and load-time substitutions rewired. It feeds
  // `buildDerivations` so cross-module materialisation works with the
  // unchanged by-name materialiser. For a single-file source (no
  // dependencies) it is exactly the primary's bindings — no relink. The
  // re-analysis diagnostics are dropped: the per-module diagnostics on
  // `primary`/`modules` are authoritative (the canonical, non-flattened
  // view), and the DAG uses `bindings` (the primary module alone).
  let linkedBindings = primary.bindings;
  let linkedModuleRegistry = primary.loweredModule.moduleRegistry;
  if (modules.size > 0) {
    const linkedAst = linkModules(primary, modules);
    yield;
    const linked = analyze(linkedAst, '', { linked: true });
    linkedBindings = linked.bindings;
    primary.diagnostics.push(..._fixedInputDiagnostics(linked));
    // Linking renames standard-module aliases too (e.g. child$poly).
    // Keep the matching registry for evaluation of the flattened graph.
    linkedModuleRegistry = linked.loweredModule.moduleRegistry;
  }
  if (!primary.diagnostics.some((d: any) => d.severity === 'error')) {
    primary.diagnostics.push(..._chainDensityDiagnostics(linkedBindings, linkedModuleRegistry));
  }

  // loweredModule is forwarded for downstream consumers that need
  // on-demand type specialization (e.g. typeinfer.inferExprInScope used
  // by the plot dispatcher). `modules` is the registry of compiled
  // dependency modules (resolved-path → compiled module); empty for a
  // single-file source. Modules do NOT flatten in the canonical IR (spec
  // §11) — each is its own LoweredModule, reached by `(%ref <alias> X)`
  // cross-module refs; `linkedBindings` is the internal materialisation view.
  return {
    ast: primary.ast,
    bindings: primary.bindings,
    loweredModule: primary.loweredModule,
    symbols: primary.symbols,
    diagnostics: primary.diagnostics,
    variant, bundle, modules, linkedBindings, linkedModuleRegistry, path: entryPath,
  };
}

type DerivativeSite = { path: string; loc: any };
type DerivativeWasm = { expand_derivatives(input: string): string };
type ResolvedEdges = Record<string, { modules: Record<string, string>; data: Record<string, string> }>;
type Expansion = {
  source: string;
  sources: Record<string, string>;
  resolutions?: ResolvedEdges;
};
type ExpansionError = { error: { message: string; path?: string; loc?: { start: number; end: number } } };
type SourceRewrite = { source: string; sources: Record<string, string> };
type OptimiserWasm = { optimise_source?: (input: string) => string };

function wasmSourceRequest(model: any, source: string) {
  const sources = Object.fromEntries([...model.modules.keys()].map(path => [path, model.bundle.sources[path]]));
  const resolutions = Object.fromEntries([[model.path, model], ...model.modules].map(([path, module]) => {
    const edges = { modules: Object.create(null), data: Object.create(null) };
    for (const dep of loadDependencies(module.ast)) {
      if (dep.source !== null) edges[dep.kind as 'modules' | 'data'][dep.source] =
        resolveBundlePath(path, dep.source, model.bundle.resolutions, dep.kind);
    }
    return [path, edges];
  }));
  return { source, path: model.path, sources, resolutions };
}

type SourceRequest = ReturnType<typeof wasmSourceRequest>;

/** JS can execute models outside the Rust front end's supported subset. */
async function optimiseSource(request: SourceRequest, loadWasm: () => Promise<OptimiserWasm>): Promise<SourceRewrite | null> {
  const wasm = await loadWasm().catch(() => null);
  if (!wasm?.optimise_source) return null;
  const result: SourceRewrite | ExpansionError | null = JSON.parse(wasm.optimise_source(JSON.stringify(request)));
  return result && !('error' in result) ? result : null;
}

/** Recompile a rewrite against the same JS data and module resolutions (§04).
 * The worker gets only source and resolution edges, never bundled data bytes. */
function executionSource(model: any, source: string, opts: any, loads: DataLoad[]) {
  // Keep the resolved imports and typed loads with this execution. Only
  // inference needs the JSON values, and several targets can share them.
  let input: InferenceInput | undefined;
  return { source, opts, inferenceInput: () => input ??= inferenceInput(model, source, loads), async optimise(
    rewrite: (request: SourceRequest) => Promise<SourceRewrite | null>, pause?: () => Promise<void>,
  ) {
    if (model.diagnostics.some((d: any) => d.severity === 'error')) return null;
    const changed = await rewrite(wasmSourceRequest(model, source));
    if (!changed) return null;
    const bundle = { ...model.bundle, sources: { ...model.bundle.sources, ...changed.sources } };
    const execOpts = { ...opts, bundle };
    const compiled = await runPreparation(processSourceSteps(changed.source, execOpts), pause);
    if (compiled.diagnostics.some((d: any) => d.severity === 'error')) return null;
    const { linkedBindings, linkedModuleRegistry, loweredModule } = compiled;
    return { execution: { source: changed.source, opts: execOpts }, linkedBindings, linkedModuleRegistry, loweredModule };
  } };
}

function jsonData(x: any, schema: any): any {
  if (value.isValue(x)) x = require('./ir-shared.ts').valueToPlain(value._logicalDense(x));
  if (ArrayBuffer.isView(x)) x = Array.from(x as any);
  if (Array.isArray(x)) return x.map(v => jsonData(v, schema?.element ?? schema));
  if (x && typeof x === 'object') {
    const fields = (x.__table__ ? schema?.element : schema)?.fields;
    return Object.fromEntries(Object.entries(x.__table__ ? x.columns : x).map(([k, v]) =>
      [k, jsonData(v, fields?.find((f: any) => f.name === k)?.schema)]));
  }
  return schema?.kind === 'booleans' ? Boolean(x) : x;
}

type InferenceInput = ReturnType<typeof inferenceInput>;

function inferenceInput(model: any, source: string, loads: DataLoad[]) {
  const fixedCalls: Record<string, Record<number, any>> = {};
  for (const [path, offset, schema, expression] of loads) {
    const data = require('./sampler.ts').evaluateExpr(lower.lowerExpr(expression), {});
    (fixedCalls[path] ??= {})[offset] = jsonData(data, schema);
  }
  return { ...wasmSourceRequest(model, source), fixedCalls };
}

/** Compile a selected measure into ordinary numeric queries for the sampling worker. */
async function prepareInferenceTarget(source: string, target: string, opts: any,
  loadWasm: () => Promise<{ prepare_inference_target(input: string): string }>, input?: InferenceInput) {
  let model;
  if (!input) {
    const loads: DataLoad[] = [];
    model = processSource(source, opts, undefined, (...load) => loads.push(load));
    input = inferenceInput(model, source, loads);
  }
  const request = input;
  const original = _normaliseBundle(opts?.bundle);
  const wasm = await loadWasm();
  const prepare = (checkFixedDesign: boolean, name = target, suffix = '') => {
    const result = JSON.parse(wasm.prepare_inference_target(JSON.stringify({
      ...request, source: request.source + suffix, target: name, checkFixedDesign, inspect: opts?.inspect, fit: opts?.fit, poissonFisher: opts?.poissonFisher, fisher: opts?.fisher, geometric: opts?.geometric,
    })));
    if (result.error) throw new Error(result.error.message);
    const bundle = { ...original, sources: { ...original.sources, ...result.sources },
      resolutions: { ...original.resolutions, ...result.resolutions } };
    return { ...result, opts: { ...opts, path: result.path || request.path, bundle } };
  };
  if (opts?.inspect || opts?.fisher) return prepare(false);
  // Rust's compact Gaussian target is valid only for this bundle's fixed data.
  // A singular QR or an unevaluable guard leaves the ordinary row target usable.
  try {
    const candidate = prepare(true);
    if (!candidate.fixedDesignCheck) return candidate;
    const check = processSource(candidate.fixedDesignCheck, candidate.opts);
    const graph = orchestrator.buildDerivations(check.linkedBindings, { moduleRegistry: check.linkedModuleRegistry });
    if (graph.fixedValues.get('outputs') === true) return candidate;
  } catch {
    // The row compiler supplies the original error if the model itself is invalid.
  }
  try { return prepare(false); }
  catch (error) {
    // A counting coordinate has no continuous chart. For sampling, try
    // differentiating the finite marginal instead. Appending the query
    // keeps every original data-load offset and module resolution intact.
    if (opts?.fit || opts?.poissonFisher || opts?.geometric) throw error;
    model ??= processSource(request.source, opts);
    const mixed = require('./mixed-gradient.ts').prepareMixed(model, target,
      (suffix: string, name: string) => prepare(false, name, suffix));
    if (mixed) return mixed;
    throw error;
  }
}

function sourcePosition(source: string, offset: number) {
  const prefix = source.slice(0, offset);
  return { line: prefix.split('\n').length - 1, col: offset - prefix.lastIndexOf('\n') - 1 };
}

/** Prepare execution source. The viewer can yield between modules while loading data. */
function prepareSource(source: string, opts: any = {}, loadWasm?: () => Promise<DerivativeWasm>, pause?: () => Promise<void>) {
  let first: DerivativeSite | undefined;
  const loads: DataLoad[] = [];
  const original = runPreparation(processSourceSteps(source, opts, (name, loc, path) => {
    if (!first && builtins.DERIVATIVE_OPERATIONS.has(name)) first = { path, loc };
  }, (...load) => loads.push(load)), pause);
  function finish(compiled: any) {
    const model = { ...compiled, execution: executionSource(compiled, source, opts, loads) };
    if (!first) return model;
    return expand({ ...model, originalDiagnostics: model.diagnostics.slice() }, first);
  }
  return original instanceof Promise ? original.then(finish) : finish(original);

  async function expand(model: any, site: DerivativeSite) {
    try {
      if (!loadWasm) throw new Error('Derivative expressions require the Rust WASM module.');
      const wasm = await loadWasm();
      const request = wasmSourceRequest(model, source);
      const { sources } = request;
      const expanded: Expansion | ExpansionError = JSON.parse(wasm.expand_derivatives(JSON.stringify(request)));
      if ('error' in expanded) {
        const { message, path = site.path, loc } = expanded.error;
        const text = path === model.path ? source : sources[path];
        model.diagnostics.push({ severity: 'error', path, message,
          loc: loc && text !== undefined ? { start: sourcePosition(text, loc.start), end: sourcePosition(text, loc.end) } : site.loc });
        return model;
      }
      let execOpts = opts;
      if (Object.keys(expanded.sources).length || expanded.resolutions) {
        const bundle = { ...model.bundle, sources: { ...model.bundle.sources, ...expanded.sources } };
        if (expanded.resolutions) bundle.resolutions = expanded.resolutions;
        execOpts = { ...opts, bundle };
      }
      const expandedLoads: DataLoad[] = [];
      const compiled = await runPreparation(processSourceSteps(expanded.source, execOpts, undefined,
        (...load) => expandedLoads.push(load)), pause);
      for (const [path, changed] of [[model.path, compiled], ...compiled.modules]) {
        const before = path === model.path ? model : model.modules.get(path);
        if (!before) continue;
        // A derivative of a draw can be fixed even when the draw is stochastic.
        // Keep source locations for errors that still occur after expansion.
        const remaining = new Set(changed.diagnostics.filter((d: any) => d.severity === 'error')
          .map((d: any) => d.message));
        const keep = (d: any) => d.severity !== 'error' || remaining.has(d.message);
        before.diagnostics = before.diagnostics.filter(keep);
        for (const [name, binding] of before.bindings) {
          const resolved = changed.bindings.get(name);
          if (resolved) {
            binding.inferredType = resolved.inferredType;
            binding.phase = resolved.phase;
          }
          if (binding.diagnostics) binding.diagnostics = binding.diagnostics.filter(keep);
        }
        for (const d of changed.diagnostics) {
          if (d.severity !== 'error' || before.diagnostics.some((old: any) => old.message === d.message)) continue;
          const owner = d.loc && findBindingAtLine(changed.bindings, d.loc.start.line, d.loc.start.col);
          const binding = before.bindings.get(owner?.name);
          const loc = binding?.node?.value?.loc;
          const diagnostic = { ...d, path: loc ? path : site.path, loc: loc || site.loc };
          before.diagnostics.push(diagnostic);
          if (binding) (binding.diagnostics ??= []).push(diagnostic);
          if (before !== model) model.diagnostics.push(diagnostic);
        }
      }
      model.execution = executionSource(compiled, expanded.source, execOpts, expandedLoads);
      model.linkedBindings = compiled.linkedBindings;
      model.linkedModuleRegistry = compiled.linkedModuleRegistry;
      model.loweredModule = compiled.loweredModule;
    } catch (error) {
      model.diagnostics.push({ severity: 'error', path: site.path, loc: site.loc,
        message: error instanceof Error ? error.message : String(error) });
    }
    return model;
  }
}

// §04 load-time substitutions retain their §03 vector constraints through
// linking. Resolve only the substituted values whose declared set needs
// validation; forwarded host inputs are checked when supplied later.
function _fixedInputDiagnostics(linked: any): any[] {
  const { resolveFixedVectorSet, validateFixedVectorInput } = require('./fixed-inputs.ts');
  const resolve = require('./fixed-eval.ts').makeResolver({ loweredModule: linked.loweredModule });
  const resolveSet = (name: string) => linked.loweredModule.bindings.get(name)?.rhs;
  const diagnostics: any[] = [];
  for (const [name, binding] of linked.bindings) {
    const set = binding.node?.fixedInputSet;
    if (!set) continue;
    const domain = resolveFixedVectorSet(lower.lowerExpr(set), resolve, resolveSet);
    if (!domain) continue;
    const value = resolve(linked.loweredModule.bindings.get(name)?.rhs);
    if (value === undefined || value === resolve.UNSUPPORTED) continue;
    try { validateFixedVectorInput(name, value, domain); }
    catch (e: any) {
      diagnostics.push({ severity: 'error', message: e.message, loc: binding.node.value.loc });
    }
  }
  return diagnostics;
}

// §06 permits kchain sampling independently of whether its marginal density
// has a closed form. Ask the same CLM capability that the scoring path uses,
// only for actual scoring demands in a module containing a kchain.
function _chainDensityDiagnostics(bindings: any, moduleRegistry: any): any[] {
  let chain = false, score = false;
  const outputs = new Set<string>();
  const refs = new Set<string>();
  const seen = new Set<object>();
  function scan(node: any): void {
    if (!node || typeof node !== 'object' || node.type === 'NumberLiteral' || seen.has(node)) return;
    seen.add(node);
    if (Array.isArray(node)) {
      for (const child of node) scan(child);
      return;
    }
    const name = node.type === 'CallExpr' && node.callee?.type === 'Identifier'
      ? node.callee.name : node.type === 'Identifier' ? node.name
        : node.type === 'FieldAccess' && node.object?.name === 'base' ? node.field : null;
    if (name === 'kchain') chain = true;
    if (node.type === 'Identifier') refs.add(node.name);
    if (node.type === 'FieldAccess') refs.add(node.field);
    if (name === 'densityof' || name === 'logdensityof' || name === 'bayesupdate') score = true;
    for (const key of Object.keys(node)) if (key !== 'meta' && key !== 'loc') scan(node[key]);
  }
  for (const [name, binding] of bindings) {
    const rhs = binding.effectiveValue || binding.node?.value;
    // A terminal predictive chain cannot feed a score elsewhere in the
    // module. Still check its operands for nested chains and scoring calls.
    if (rhs?.type === 'CallExpr' && rhs.callee?.type === 'Identifier' && rhs.callee.name === 'kchain') {
      outputs.add(name);
      scan(rhs.args);
    } else scan(rhs);
  }
  if (!score || (!chain && ![...outputs].some(name => refs.has(name)))) return [];
  const ctx = orchestrator.buildDerivations(bindings, { moduleRegistry });
  const diagnostics: any[] = [];
  for (const [name, derivation] of Object.entries(ctx.derivations)) {
    const d: any = derivation;
    const targets: any[] = [];
    if (d.kind === 'logdensityof' || d.kind === 'broadcast_logdensity') {
      targets.push({ input: d.measureName });
    } else if (d.kind === 'likelihood_density' || d.kind === 'bayesupdate'
        || d.kind === 'joint_likelihood_density' || d.kind === 'posterior_density') {
      if (d.priorName) targets.push({ input: d.priorName });
      for (const term of d.subs || [d]) {
        targets.push({ input: term.bodyIR || term.bodyName, opts: { derivation: term } });
      }
    }
    for (const target of targets) {
      if (target.input == null) continue;
      let reason: string | null;
      try { reason = clm.chainDensityRefusal(target.input, ctx, target.opts); }
      catch (_) { continue; } // Other lowering refusals retain their existing diagnostic path.
      if (reason) {
        const binding = bindings.get(name) || ctx.bindings.get(name);
        diagnostics.push({ severity: 'error',
          message: reason,
          loc: binding?.node?.value?.loc || binding?.node?.loc,
        });
        break;
      }
    }
  }
  return diagnostics;
}

// Compile the primary source plus, transitively, every `.flatppl` module
// it loads via `load_module(...)`. The host has already pre-resolved the
// dependency text into `bundle.sources` (keyed by resolved path); this
// stays synchronous. Dependencies compile BEFORE their importer so that
// cross-module type inference can read each dep's typed bindings.
// Resolution failures (missing source, dependency cycle, non-fixed
// path) become diagnostics on the importing module — never crashes or
// infinite loops.
function* _compileModuleGraph(
  entrySource: string, entryPath: string,
  bundle: { sources: Record<string, string>; files?: Record<string, Uint8Array>; resolutions?: any }, variant: any,
  bundleProvided: boolean, onBuiltinCall?: (name: string, loc: any, path: string) => void,
  onLoadedData?: LoadedDataVisitor,
): Generator<void, { primary: any; modules: Map<string, any> }> {
  // Resolved-path → compiled module. Holds the dependencies only; the
  // primary is returned separately as the top-level result.
  const modules = new Map<string, any>();

  // `stack` is the active ancestor chain (importer paths currently being
  // compiled) — used for cycle detection. A path already in `modules` is a
  // diamond dependency (compile once), distinct from a path on `stack`
  // (a cycle).
  function* compile(path: string, src: string, stack: Set<string>): Generator<void, any> {
    const { tokens, diagnostics: tokenDiags } = tokenize(src, variant);
    const { ast, diagnostics: parseDiags } = _parseWithinDepth(tokens, variant);

    const depDiags: any[] = [];
    const visit = onBuiltinCall ? (name: string, loc: any) => onBuiltinCall(name, loc, path) : undefined;
    for (const dep of loadDependencies(ast, visit)) {
      if (dep.kind !== 'modules') continue;
      if (dep.source == null) {
        depDiags.push({ severity: 'error',
          message: 'load_module(...) requires a fixed string path '
            + '(module paths are resolved at load time, spec §04)',
          loc: dep.loc });
        continue;
      }
      let resolved: string;
      try { resolved = resolveBundlePath(path, dep.source, bundle.resolutions); }
      catch (e: any) {
        depDiags.push({ severity: 'error', message: e.message, loc: dep.loc });
        continue;
      }
      if (stack.has(resolved)) {
        depDiags.push({ severity: 'error',
          message: "Module dependency cycle detected: '" + resolved
            + "' is already being loaded (via '" + path + "')",
          loc: dep.loc });
        continue;
      }
      if (modules.has(resolved)) continue;          // diamond dep — compile once
      const depSource = bundle.sources[resolved];
      if (depSource === undefined) {
        // Only a flagged error when the host opted into bundle
        // resolution; a bundle-less call (editor lint) just leaves the
        // dependency unresolved.
        if (bundleProvided) {
          depDiags.push({ severity: 'error',
            message: "Module source not found in bundle: could not resolve '"
              + dep.source + "' (looked for '" + resolved + "')",
            loc: dep.loc });
        }
        continue;
      }
      const childStack = new Set(stack); childStack.add(resolved);
      modules.set(resolved, yield* compile(resolved, depSource, childStack));
    }

    yield;
    let lineStarts: number[] | undefined;
    const a = analyze(ast, src, { modulePath: path, modules,
      dataSources: bundleProvided ? bundle.sources : undefined,
      dataFiles: bundle.files, resolutions: bundle.resolutions,
      pathAliases: fixedStringAliases(ast),
      onLoadedData: onLoadedData && ((loc: any, schema: any, expression: any) => {
        if (!lineStarts) {
          lineStarts = [0];
          for (let i = src.indexOf('\n'); i >= 0; i = src.indexOf('\n', i + 1)) lineStarts.push(i + 1);
        }
        onLoadedData(path, lineStarts[loc.start.line] + loc.start.col, schema, expression);
      }) });
    return {
      path, ast,
      bindings: a.bindings,
      loweredModule: a.loweredModule,
      symbols: a.symbols,
      diagnostics: [...tokenDiags, ...parseDiags, ...depDiags, ...a.diagnostics],
    };
  }

  const primary = yield* compile(entryPath, entrySource, new Set([entryPath]));
  yield;
  return { primary, modules };
}

// The engine's passes recurse over expressions, so a nesting deeper than
// this exhausts the JS stack: about 600 levels of `t + t + ...` already
// overflow while scoring. Surface models nest about 15 levels, and a
// determinized module balances its sums. Refuse a deeper statement up front
// instead of crashing in some later pass.
const MAX_EXPRESSION_DEPTH = 256;

function _expressionDepth(node: any): number {
  let max = 0;
  const stack: Array<[any, number]> = [[node, 1]];
  while (stack.length > 0) {
    const [n, d] = stack.pop()!;
    if (d > max) max = d;
    for (const key in n) {
      if (key === 'loc') continue;
      const child = n[key];
      if (child === null || typeof child !== 'object') continue;
      if (Array.isArray(child)) {
        for (const c of child) if (c !== null && typeof c === 'object') stack.push([c, d + 1]);
      } else {
        stack.push([child, d + 1]);
      }
    }
  }
  return max;
}

function _depthDiagnostic(loc: any, depth?: number): any {
  return {
    severity: 'error',
    message: 'engine limitation: this expression nests '
      + (depth ? depth + ' levels deep' : 'too deeply to parse') + '; this engine handles up to '
      + MAX_EXPRESSION_DEPTH + ' levels. The model is not invalid. Split the '
      + 'expression into intermediate bindings.',
    loc,
  };
}

// Parse, then drop each statement nested deeper than the engine's passes can
// recurse, with a located error. A parse that itself overflows yields an empty
// module with one error.
function _parseWithinDepth(tokens: any, variant: any): { ast: any; diagnostics: any[] } {
  let parsed: any;
  try {
    parsed = parse(tokens, variant);
  } catch (e) {
    if (!(e instanceof RangeError)) throw e;
    return { ast: { type: 'Program', body: [], comments: [] }, diagnostics: [_depthDiagnostic(undefined)] };
  }
  const diagnostics = [...parsed.diagnostics];
  const body = parsed.ast.body.filter((stmt: any) => {
    const depth = _expressionDepth(stmt);
    if (depth <= MAX_EXPRESSION_DEPTH) return true;
    diagnostics.push(_depthDiagnostic(stmt.loc, depth));
    return false;
  });
  return { ast: { ...parsed.ast, body }, diagnostics };
}

// Host helper (spec §04): the relative module paths a source loads via
// `load_module("path")`, in source order, deduplicated. The host's
// resolver uses this (with `moduleResolve.resolveModulePath`) to walk the
// transitive `.flatppl` dependency tree and pre-fetch each into
// `bundle.sources` before calling `processSource`. Lightweight — tokenize
// + parse only, no analysis. Non-fixed `load_module` paths are skipped
// (they error at compile time).
function moduleDeps(source: string, opts?: any): string[] {
  const variant = variants.resolveVariant(opts);
  const { tokens } = tokenize(source, variant);
  const { ast } = _parseWithinDepth(tokens, variant);
  const seen = new Set<string>();
  const out: string[] = [];
  for (const d of _collectLoadModuleDeps(ast)) {
    if (d.relPath != null && !seen.has(d.relPath)) { seen.add(d.relPath); out.push(d.relPath); }
  }
  return out;
}

// Host-agnostic transitive module/data bundle walker (spec §04/§07).
// The web gallery and the VS Code extension share THIS one
// walk — load-call discovery, `resolveModulePath` to key each dependency by
// its resolved path, dedupe by resolved path, tolerate a missing dep — and
// supply ONLY their own async `readSource(resolvedPath)` primitive (web's
// three-tier fetch vs VS Code's `workspace.fs`). Owning the structure here
// is what stops the two host resolvers from drifting apart (the drift caused
// the cross-module path bugs: a leaf dep that sent no path, a dep URI that
// collapsed to the filesystem root).
//
// `readSource(resolvedPath)` resolves to the dependency's text, or returns
// null / rejects for a missing dep — left out of the bundle, after which the
// engine emits the precise "module source not found" diagnostic at the call.
//
// Returns `{ primaryPath, primarySource, sources }`; `sources` maps each
// RESOLVED dependency path to its text — the canonical key `processSource`'s
// bundle compiler expects, in the SAME path convention the host passes as
// `primaryPath` (gallery-root-relative for web, URI path for VS Code).
async function resolveBundle(
  primaryPath: string,
  primarySource: string,
  readSource: (resolvedPath: string) => Promise<string | null | undefined>,
): Promise<{ primaryPath: string; primarySource: string; sources: Record<string, string> }> {
  const sources: Record<string, string> = Object.create(null);
  const seen = new Set<string>([primaryPath]);
  const walked = new Set<string>();
  async function walk(importerPath: string, text: string): Promise<void> {
    if (walked.has(importerPath)) return;
    walked.add(importerPath);
    let dependencies: Array<{ relPath: string | null; module: boolean }>;
    try {
      const { tokens } = tokenize(text, variants.resolveVariant());
      const { ast } = parse(tokens, variants.resolveVariant());
      dependencies = [
        ..._collectLoadModuleDeps(ast).map(dep => ({ ...dep, module: true })),
        ..._collectLoadDeps(ast, 'load_data').map(dep => ({ ...dep, module: false })),
      ];
    } catch (_) { return; }
    for (const dep of dependencies) {
      if (dep.relPath == null) continue;
      let resolved: string;
      try { resolved = resolveModulePath(importerPath, dep.relPath); }
      catch (_) { continue; } // Compilation reports the source error.
      if (!seen.has(resolved)) {
        seen.add(resolved);
        let depText: string | null | undefined;
        try { depText = await readSource(resolved); } catch (_) { depText = null; }
        if (depText != null) sources[resolved] = depText;
      }
      // Data text shares the cache, never the FlatPPL parser/module graph.
      if (dep.module && sources[resolved] !== undefined) await walk(resolved, sources[resolved]);
    }
  }
  await walk(primaryPath, primarySource);
  return { primaryPath, primarySource, sources };
}

// Pre-scan an AST for `load_module("path", …)` calls (spec §04). A
// `load_module` result is a module reference, not a value (it cannot be
// passed to functions or stored), so in practice it appears only as a
// binding RHS — but we walk the whole tree defensively. Returns one entry
// per call: `relPath` is the fixed string or string alias, or null when
// the argument cannot be resolved (an error, surfaced by the caller).
function _collectLoadModuleDeps(ast: any): Array<{ relPath: string | null; loc: any }> {
  return _collectLoadDeps(ast, 'load_module');
}

function _collectLoadDeps(ast: any, operation: string): Array<{ relPath: string | null; loc: any }> {
  const kind = operation === 'load_module' ? 'modules' : 'data';
  return loadDependencies(ast).filter((dep: any) => dep.kind === kind)
    .map((dep: any) => ({ relPath: dep.source, loc: dep.loc }));
}

// Canonicalise the bundle: accept undefined / empty / partial shapes
// and always return { sources: Record<string, string> }. Subsequent
// passes can read bundle.sources directly without conditional checks.
function _normaliseBundle(b: any): { sources: Record<string, string>; files?: Record<string, Uint8Array>; resolutions?: any } {
  if (!b || typeof b !== 'object') return { sources: {} };
  const sources: Record<string, string> = {};
  if (b.sources && typeof b.sources === 'object') {
    for (const k in b.sources) {
      if (Object.prototype.hasOwnProperty.call(b.sources, k)
          && typeof b.sources[k] === 'string') {
        sources[k] = b.sources[k];
      }
    }
  }
  return { sources, ...(b.files ? { files: b.files } : {}),
    ...(b.resolutions ? { resolutions: b.resolutions } : {}) };
}

module.exports = {
  // High-level
  processSource,
  prepareSource,
  optimiseSource,
  prepareInferenceTarget,
  // Multi-file host helpers (spec §04): dependency discovery + path
  // resolution + the shared transitive bundle walk for the host's pre-fetch
  // (web fetch / vscode fs supply only the readSource primitive).
  moduleDeps,
  resolveBundle,
  // Async host loading remains outside processSource and worker execution.
  ...require('./bundle.ts'),
  moduleResolve: require('./module-resolve.ts'),
  variants,
  // Components
  tokenize, T,
  parse,
  analyze, collectIdentRefs, sliceSource,
  planRename, isValidBindingName, isValidPlaceholderText,
  findEnclosingRanges, computePhases,
  computeSubDAG, computeFullDAG, findBindingAtLine,
  disintegrate,
  AST, builtins,
  // Lightweight sampling-stack components (no stdlib pull-in)
  rng, lower, orchestrator, histogram, empirical, materialiser, density,
  mcRecipe, clm,
  value,
  types, typeinfer, pir, pirSexpr, standardModules, dataload,
  // Optimization toggles for dual-mode testing (engine-concepts §15).
  perfConfig,
  // Plot-pane "Find maximum" optimizer (CMA-ES + FD polish → ModeFit).
  optimizer,
  // Stan-style generated quantities: samplewise evaluation over a record measure.
  generatedQuantities,
  // Posterior-predictive sampling for plain-distribution likelihoods.
  posteriorPredictive,
  // Tell an unimplemented route apart from an invalid model: a host or a
  // conformance harness matches `err.code === ENGINE_LIMITATION` instead of
  // grepping the message text.
  limitations,
};
