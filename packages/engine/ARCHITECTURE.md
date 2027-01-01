# `@flatppl/engine` — Architecture

Deep-dive companion to the root [`AGENTS.md`](../../AGENTS.md), covering the
engine package only. For the language semantics it implements, read the spec
in **flatppl-design** (resolution order in `AGENTS.md`); for cross-engine
architectural concepts (the shape contract, FlatPDL, dissolution, the
multivariate-as-derived-measure doctrine), read
`flatppl-dev/flatppl-engine-concepts.md` — this doc is the JS-specific
realisation and does not repeat that rationale.

## Status

Reference implementation of FlatPPL v0.1. All sources TypeScript
(`strict: true`). The engine drives the VS Code visualizer and the web
gallery end-to-end; the measure-algebra core is feature-complete for the
spec's Bayesian / measure-theoretic vocabulary. Univariate + multivariate
distributions (MvNormal, Dirichlet, Multinomial, Wishart, InverseWishart,
LKJ / LKJCholesky, BinnedPoissonProcess), the FlatPDL measure-eval primitives
(`builtin_logdensityof` / `builtin_sample` / the four transports), `metricsum`
(metric-aware Einstein summation), and spec §03 vec-of-vec ≠ matrix
enforcement all landed. The §22 multivariate-as-derived-measure arc is live:
MvNormal lowers at lift to `pushfwd(affine, iid(Normal, D))` and dispatches
through the bijection registry on both sample and density sides (rationale:
engine-concepts §22; status/scope incl. the 5h-A/5h-B split: TODO §5.1).

Outstanding work + per-area status: `flatppl-dev/TODO-flatppl-js.md` and
`git log` (not duplicated here).

Multivariate density binds positional parameters through `density-prims` using
the declared `types.ts` signature order before resolving shapes or live values.
FlatPDL bare inputs stay whole, including Dirichlet's concentration vector.

VonMises scoring uses `bessel.ts`'s scaled, double-precision Cephes expansion for
log I0. Static and live parameters share that normalization; sampling is separate.

Binned scalar interval masses use `forward-cdf.ts`'s `logIntervalProbability`.
Exponential and shape-one Gamma tails stay logarithmic through normalization.
Weibull probabilities and log densities share the log ratio near the scale,
so steep powers retain the displacement from it.

`regression.ts` owns the ten §09 GLM numeric kernels. `mat-regression.ts`
binds live matrices and shared parameters. Each constructor returns one vector
law, with explicit ordinary outer broadcasting.

`standard-distances.ts` owns the nine §09 distance members. Higher-order module
arguments use the ordinary callable evaluator and retain their captured values.

The §09 special-functions module covers the full catalogue. Real-order Bessel
and Airy kernels live in `bessel-real-order.ts`; J/I use a complex codomain for
their principal branch on negative real arguments. Incomplete gamma/beta share
the existing scalar CDF implementations in `forward-cdf.ts`.

`hep-sampling.ts` supplies the seven normalized §09 HEP samplers. The registry
shares the supplied Philox stream across each law's mixture or transform.
ARGUS normalization and sampling cover negative, zero and positive slopes.
ContinuedPoisson remains density-only because its measure is not normalized.

Batched numeric cell packing retains both planes of complex matrices, including
real cells embedded into a complex batch. Record-valued numerical calls retain
whole atoms through the existing record-measure path; record field access uses
the common Value row slicer so it preserves imaginary planes and layout tags.

General `ext-linear-algebra.eigen` uses complex unitary Schur iteration in
`general-eigen.ts`, with column-scaled Householder steps in `complex-qr.ts`.
It retains the real symmetric Jacobi fast path. Eigenpairs have a conservative
complex codomain; real-spectrum extrema remain real, and matrix decomposition
descriptors specialize real-preserving results when all inputs are real.

Economy SVD supports tall/wide real and complex matrices, including null-space
completion. The complex Jacobi path in `complex-svd.ts` scales columns separately
and certifies unitary factors. `lstsq`, `rank` and `pinv` share the strict
`max(atol,rtol*smax)` cutoff; `cond` uses the untruncated spectral ratio.
`ext-linalg-solves.ts` substitutes against ordinary LU records and Cholesky
triangles without refactorization, preserving vector or matrix RHS rank.
`eigh` reuses real symmetric Jacobi and adds phase-aware Hermitian rotations
in `hermitian-eigen.ts`; `eigvalsh` omits the vector accumulator.

Complex matrix exponentials use the real block representation of a complex
linear map, sharing the existing real Padé13 scaling-and-squaring solver.

Aggregate canonical metadata retains only statically inferred dimensions.
Runtime axis lengths stay local to each invocation, since generic callbacks
share IR across calls with different array shapes.

Fixed scalar array literals also use value materialisation when a cell, such
as a density score, has no synchronous fixed value. Reference-only stochastic
arrays retain their joint-law derivation.

Lifted record arrays retain their inferred shape. The fixed-value display adapter
also retains the whole fixed atom privately, so record feeds reuse fixed fields
without slicing their intrinsic axes. Boundary feeds pack whole atoms before
worker dispatch, including projected fixed fields and named record arguments.
Live tables use ordinary value derivations and retain table atoms through the
worker. Batched broadcast packing preserves vector-valued rows.

Sampled scalar multiplication uses reference provenance to distinguish a scalar
batch from a shared vector of the same length. The per-atom evaluator retains
complex coordinates and vector orientation, and packs diagonal cells logically.

## Pipeline overview

For shared matrix × sampled vector evaluation, IR reference provenance resolves
the case where a matrix row count equals the sample count. The atom-aware
`mulN` kernels accept those explicit axis facts instead of inferring them from
equal dimensions.

```
source → tokenizer.ts → parser.ts → analyzer.ts → pir.ts (LoweredModule)
         → typeinfer.ts (+ fixed-eval.ts) → orchestrator.ts
         → materialiser.ts → worker.ts → sampler / density
```

```
┌──────────────┐  source text
│ tokenizer.ts │
└──────┬───────┘ Token[]
┌──────▼───┐
│ parser.ts │  recursive-descent precedence climbing → AST
└──────┬───┘
┌──────▼─────┐
│ analyzer.ts│  bindings, deps, classification, phase analysis, multi-LHS
└──────┬─────┘  rewrite, disintegrate detection, restrict expansion
       ├── dag.ts                          ── ancestor / full DAG (viewer)
       ├── disintegrate.ts                  ── structural disintegration plans
       │ analyzer.bindings (Map<name, BindingInfo>)
┌──────▼──────┐
│   pir.ts    │  LoweredModule = ordered LoweredBinding(rhs = PIR-JSON)
└──────┬──────┘
       ├── lower.ts        ── AST → FlatPIR-JSON
       ├── types.ts        ── type constructors, unify, signatureOf
       ├── typeinfer.ts + fixed-eval.ts  ── inferTypes; demand-driven
       │                                    const-eval at shape positions
       ├── pir-sexpr.ts    ── FlatPIR S-expr printer + reader
┌──────▼─────────┐
│ orchestrator.ts│  buildSampleChain, buildDerivations, scope materialisation
└──────┬─────────┘  (facade over ir-shared / lift / derivations / signatures /
       │             profile-plan; dissolver runs here after lift)
       │ derivations: Map<name, Derivation> + fixedValues
┌──────▼──────────┐
│ materialiser.ts │  per-kind handlers → EmpiricalMeasure
└──────┬──────────┘  (samples + value + logWeights + n_eff + logTotalmass)
       │ worker messages (postMessage)
┌──────▼──────┐
│ worker.ts   │  thin shell over sampler / density
└─────────────┘
```

Each layer is independently testable; the suite covers per-module unit tests
plus broad cross-cutting suites (`closed-form-measure-algebra`,
`measure-algebra`, `broadcast-semantics`, `kernel-broadcast`,
`jointchain-first-class`, …).

## Public entry, bundles, multi-file

`processSource(source, opts?)` runs tokenize → parse → analyze and returns
`{ ast, bindings, loweredModule, symbols, diagnostics, variant, bundle, modules, linkedBindings, linkedModuleRegistry, path }` — the
extension-host entry point. `opts`: `variant` (canonical FlatPPL is the only
surface form, spec §05; seam retained for forward-compat), `path` (the primary
module's own path — the importer for `load_module` resolution; defaults to
`<entry>`), `bundle` (`{ sources, files?, resolutions? }` of pre-resolved dependencies —
the engine pipeline stays **synchronous**; async I/O is the host's job:
`vscode.workspace.fs` in the extension, `fetch()` in the web host).

The viewer requests the Rust WASM source optimizer on the first ordinary
evaluation of a prepared model. It sends source text and resolved dependency
edges. The JS engine recompiles a rewrite with the same bundle data, and the
viewer shares that execution graph across bindings and sampler workers. Editor
positions, the DAG and math keep the original model. Gradient samplers use
Rust's own target preparation.

`resolveBundleBytes(path, bytes, readBytes)` loads ZIP entry modules and their
dependencies. `sources` contains module text, while `files` preserves data bytes.
`resolutions[importer].modules[source]` and `.data[source]` retain resolved edges,
including ZIP and directory entry modules. Virtual member IDs retain distinct
archive roots. Hosts must carry these fields through workers and Math requests.
The outer ZIP has its own archive byte limit, including when opening a member
directly. The member and expanded byte limits cover its contents and nested ZIPs.
With `preview: true`, directory imports still work. ZIP imports wait until Run.
Strict resolution reports `ZIP_PREVIEW` for a deferred ZIP import.
The older text-only `resolveBundle` remains tolerant for editor diagnostics.

`bundle.ts` owns STORE/Deflate archives, bounded lazy reads, CRC checks, contained
symlinks, and portable export. `packBundle` follows parsed load calls, including
fixed string aliases, and rewrites only path argument spans. `bundleFiles`
maps source paths to archive names so folder copies keep their layout.
Models that share an outside dependency use one copy. Hosts retain URL
trust policy and capture drafts before loading. Opening an archive extracts no
files. `readArchive` exposes explicit member metadata, `read`, `readLink`, and
`close`; `stat` also finds implicit directories. A component trie keeps deep
paths linear. Path and link-target bytes default to ZIP's 65,535-byte filename
ceiling, with at most 40 link expansions.

Build runtime derivations with
`buildDerivations(result.linkedBindings, { moduleRegistry: result.linkedModuleRegistry })`.
The linked registry contains renamed standard-module aliases. Pass the resulting
`state.moduleRegistry` to materialisation contexts alongside `state.fixedValues`.
The canonical `result.loweredModule.moduleRegistry` still describes the primary
module and serves source/type tooling.

Linked external vector substitutions retain their declared sets. Fixed data
is checked at load time when available, or before entering `FixedValues` when
supplied by the host. `fixed-inputs.ts` owns the source-precision sum bound;
inequalities remain exact and accepted data is never projected. These checks
are separate from runtime `in`/density membership, which omits linear equalities.
Validation-bearing aliases survive canonicalization so forwarded inputs keep
their constraints. `Value.dtype = 'f32'` preserves exactly widened host precision.

Mass inference recognizes simplex-weighted probability mixtures: whole vectors
for `ksuperpose`, or every coordinate of the same node exactly once for `superpose`.
Reference measures and unnormalized components do not satisfy this proof.
Normalization functions establish simplex membership only for provably nonempty inputs.

Truncated array boxes intersect the reference support and use proved polynomial,
affine-exponential, separable Gaussian/CDF or axis-cut constant integrals.
Gaussian proofs retain one source affine square per axis. Centered scoring
cancels finite independent offsets before exponentiation.
MCMC setup also retains proved finite truncated-box masses as live parameter
expressions. Unresolved density limitations propagate through scoring and probes.
Other weights refuse; agreeing cubature grids do not establish a normalizer.
Positional-product truncation gates reuse the Lebesgue support walker.

Record Lebesgue supports lower to named products of reference measures.
Positional record joints merge fields. MCMC collects each component's free
coordinates, including explicit improper measures alongside reified proper laws.
Record prior chains reuse their expanded conditional field densities and support
sources, so proper and improper blocks can depend on preceding coordinates.

`tilt` retains both measure operands and live parameters until evaluation.
`tilt.ts` recognizes continuous scalar iid laws on ordered Lebesgue bases and
independent Normal laws on zero-sum bases, including scalar/vector broadcasting.
Ordered truncation of the same iid laws has mass `1/n!`. Its normalized law
shares the tilt scorer and sampler. Sorting preserves the iid RNG successor.
Ties from finite precision refuse the draw because retrying would bias it. The
zero-sum Normal normalizer is the sum density at zero. Density and sampling
share the conditional mean and scale-relative variance calculation. Existing
iid Normal arithmetic and RNG consumption remain unchanged. Parameter rows
use the existing broadcast shape rules so inferred parameters stay live.
Unsupported ordered/zero-sum source laws refuse with a named diagnostic.
Other bases expand to the defining normalize/logweighted expression and use
its existing capabilities. Unsupported normalizers or samplers refuse queries.
Normalizer discontinuity walks solve affine membership in `posreals`,
`nonnegreals` and `unitinterval` at their finite endpoints, as for `interval`.

Record-valued broadcasts collect into tables, including nested record columns.
Bare `record` heads infer their fields from keyword cell types and share the
one-axis rule with record-returning functions.
Inference retains table schemas on source calls across lift's re-lowering, so
empty broadcasts keep their columns without evaluating a cell.

Array indexing preserves nested element types and runtime nesting tags.
Statically sized `splitblocks` retains both the block grid and the cell shape
in its inferred type.
Lift visits indexed objects and index expressions so user calls beneath either
position receive ordinary argument substitution before worker evaluation.
An argument that the inlined body reads two or more times, and that is not a
leaf, is evaluated once: a synthetic `__argN` binding when it reads only module
bindings, otherwise a call left for the IR inliner, which binds it in a `let`.
Tuple evaluation retains callable components as body/interface descriptors;
projected call heads reuse the ordinary runtime argument binder. These opaque
objects carry no JavaScript closure and remain serializable across workers.
Leading slices retain complex components and view semantics; transposed matrix
rows gather only the selected row, while contiguous slices borrow storage.
Arithmetic consumes unpacked per-atom `Value` cells before numeric coercion,
preserving row-vector orientation and complex scalar results across batching.
Stochastic real scalar vector literals expose packed values for arithmetic.
Reference-only forms retain joint derivations and component measures for laws
and plotting; mixed or computed scalar entries use the value evaluator.

Broadcast density distinguishes sample axes from collection axes through input
references. A matrix dimension equal to the sample
count does not establish a sample axis. Kernel broadcasts keep each vector
parameter whole. Dirichlet and Multinomial use the worker's per-atom walker
and retain the event axis inside the collection axes.

**`sampler.ts` / `worker.ts` are deliberately NOT re-exported** from the main
entry — they pull in ~1 MB of stdlib distribution code only needed in the
worker bundle. Host/main-thread code that needs to sample drives the worker
via postMessage.

**Four bundle entry points.** (1) `engine.min.js` (`engine/index.ts`) — main
entry; excludes sampler/worker. (2) `sampler-worker.min.js`
(`engine/worker-entry.ts`) — transport shim → `worker.createWorkerHandler`;
detects Web Worker vs Node `worker_threads`; bundled with full stdlib. (3)
`viewer.js` (`viewer/src/index.ts`) — visualization src + marked/temml only;
loads engine (`engine.min.js`), cytoscape, echarts, and sampler-worker
externally as host-provided globals (it does NOT bundle the engine). (4) the
VS Code extension is `extension.js` (`vscode-extension/extension.ts`,
per-file type-stripped, deliberately NOT bundled) + the vendored `lib/*.cjs`
Node bundles.

**Multi-file models (decisions locked 2026-05-10; `load_module` LANDED).**
Engine stays sync (the host pre-resolves `.flatppl` dependency text into
`opts.bundle.sources`; async I/O is the host's job). In the canonical IR
modules don't flatten — each compiles to its own `LoweredModule`; cross-module
access (`mod.x`) lowers to `(ref mod x)`; cross-module type inference reads the
loaded module's typed bindings (spec §11). Standard modules are engine-provided
(a JS registry, not `.flatppl` text).

The analyzer resolves shadowed builtin call heads to `self` before classifying
special operations. Parser-generated operations and explicit `base` calls retain
a builtin marker so operators, lambdas, and implicit aggregate reducers cannot
capture module bindings. Linking rewrites explicit `self` references within the
loaded instance and preserves those builtin markers.

Type inference checks a generic `kchain` or `jointchain` step on a private
copy of its body in the defining module. Errors specific to the fed variate
belong to the step's use in the chain, so other callers can reuse the kernel.

`processSource` checks demanded `kchain` densities through CLM's shared
`chainDensityRefusal` capability. A source scan requires both a `kchain` reference
and a scoring reference before building derivations for this check; ordinary
density programs and sampling-only chains do not pay for that extra build.
Construction of a chain whose density is unsupported remains valid.
CLM scores recognized affine Gaussian chains through the shared moment
recognizer and finite discrete priors through exact enumeration. It preserves
shared draw identities and constant measure masses in both paths. Other chain
densities are refused; ancestral sampling remains available. Truncation uses
stable interval probabilities where a CDF is registered, using exact CDF and
survival limits at infinite endpoints rather than passing them to special
functions. Inverse-CDF draws validate parameters once per slice. Fixed IID
restrictions also use CDFs supplied by scalar sampler constructors. Different
intervals in a product box are sampled coordinate by coordinate. Each parameter
slice's mass contributes one weight event, including IID's product of slice
masses. Without a CDF, raw parametric truncation uses a proposal and support
indicator; normalized truncation uses bounded rejection.

Value expressions lift `totalmass` to the same derivation as a named query.
In callbacks the measure closes at each application. The evaluator binds
that point and uses the fixed component integral in `mat-density.ts`.

Mixture reference classification follows the density walker's measure resolver,
including references retained inside pointwise callbacks. Fixed scalar atoms
extend Lebesgue; unresolved moving atom locations still refuse density scoring.

`load_module` end-to-end works as follows:
- **Compile** — `processSource` reads `opts.bundle.sources`, recursively
  compiles each `load_module`-referenced dependency into its own
  `LoweredModule` (`result.modules`, keyed by resolved path), with
  cycle / missing-source / non-fixed-path diagnostics. Path resolution is
  `module-resolve.ts` (spec §04: `/`-separator, `..`, relative-to-importer,
  absolute importer preserved). A bundle-LESS call (editor lint) does not flag
  unresolved deps; a provided bundle does.
- **Type** — `typeinfer.resolveUserModuleRef` types `mod.x` from the dependency's
  inferred binding type, enforcing the spec §04 access rules (only public,
  fixed/parametric bindings cross the boundary — the stochastic boundary);
  `analyzer._validateModuleSubstitutions` phase-checks load-time substitutions
  (external←fixed, elementof←parametric, never stochastic).
- **Materialise** — `result.linkedBindings` is the engine-INTERNAL flattened
  binding map (spec §11 "tooling may flatten internally"): `module-link.ts`
  splices every transitively-loaded module under namespaced names (`m$x`,
  `m$s$y`), rewrites refs (`mod.x` → the loaded binding) and rewires
  substituted inputs as aliases, then re-analyzes the combined AST. The
  UNCHANGED by-name materialiser / density / sampler then handle everything —
  the classic linker / symbol-resolution model (cf. `alias-resolution`,
  `deriveAppliedKernel`). The worker never sees a cross-module `{ns}` ref.
- **Host** — the web resolver (`packages/web/src/resolver.ts`) and the VS Code
  panel (`visualPanel._resolveBundle`) walk `moduleDeps(source)` +
  `moduleResolve.resolveModulePath` to pre-fetch the dependency tree; the DAG's
  `load_module` node double-click fires `host.openModule(path)` to navigate
  between module files. The DAG renders only the primary module
  (`ctx.currentBindings`); materialisation uses `ctx.currentLinkedBindings`.
- **URL sources** — an `http`/`https` `load_module` source (spec §04
  #sec:url-cache) is resolved by the URL-aware `resolveModulePath` and fetched
  by each host's `readSource`: the VS Code host routes it through the Node
  on-disk cache (`url-cache.ts`, vendored as `lib/url-cache.cjs`) with a
  per-URL trust prompt before each redirect hop. Only file/http/https schemes
  are accepted after URL normalization; file URLs require a local hostname,
  including network-path references resolved against file URL importers. The
  browser fetches directly (CORS-limited, browser-cached) and refuses redirects because Fetch hides their destinations.

Open: `load_data` URL sources (gated on `load_data` end-to-end below). (The VS Code
"Download / Update Dependencies" commands over the cache's `force` re-fetch have
landed.) `load_data` end-to-end
(the `dataResolver(path)` callback path);
substitution-aware re-typing of a dependency (a fixed substitution sharpening a
`%dynamic` shape — the standalone-inferred type is sound but not maximally
precise); threading the bundle into the editors' inline-lint diagnostics.

## Bundle build gotcha — ESM/CJS mixing (load-bearing)

esbuild infers each engine source file's module format from its syntax. A file
must be **pure CJS** (no top-level `export`/`import`; runtime exports via one
`module.exports = {…}`) or **pure ESM** (every binding `export`ed; no
`module.exports`). The trap: a top-level `export interface Foo {…}` (types-only)
in a file that *also* ends with `module.exports = {…}` makes esbuild classify it
ESM and emit the `commonjs-variable-in-esm` warning; the bundle then **crashes in
the VS Code webview's strict-CSP Chromium sandbox** (`module is not defined`,
blank viewer, no engine-side error) while loading fine in Node. Fix: drop
`export` from types-only `interface`/`type` in a CJS file (or make the whole file
pure ESM). That esbuild warning is the canary — SHOULD be `logOverride: error`
(not yet wired into the build scripts).

## Module reference

Density coordinate identity stops at each `draw(M)` even when its derivation
uses an alias edge. Structural measure lookup still follows that edge, so
singularity inside a drawn joint remains visible. Fresh draws from a reified
scalar transform reuse the inverse/Jacobian lowering with a closed forward map.

Dirac density consumes one complete atom. Its static footprint follows the
atom's inferred domain; runtime consumption preserves joint suffixes and
ordered record fields. Only numeric/Boolean scalar atoms use scalar-leaf
optimizations. The Dirac primitive compares exact structural values, including
array nesting and logical matrix views. Observation resolution opts into
`resolveIRToValue`'s shape-preserving mode so matrices do not become nested
vectors before scoring; other resolver callers retain the plain-JS default.
Dirac sampling keeps complete atoms in the worker's sample arrays until
materialisation packs numeric cells or retains structured values. Named and
inline atoms share this path; a fixed array atom acquires a leading sample
axis rather than becoming a scalar ensemble of its elements.
IID products preserve complex buffers in both array atoms and table columns;
per-atom evaluation uses logical row slices to retain complex and layout tags.
`fill` repeats logical complex scalar/array values in both planes; `rowstack`
and `colstack` preserve those planes when promoting nested vectors to matrices.
Worker sessions register retained input buffers at `init`/`setEnv`. An
`evaluateN` result borrowing that storage is copied before transfer; owned
outputs retain their zero-copy transfer path.
`worker-errors.ts` carries clone-safe message, stack, code and limitation
metadata through both handler catches, nested requests and viewer rejections.
Hosts can distinguish unsupported routes from invalid models by code.

Nested likelihoods share repeated expressions through boundary substitution and
inlining. Each pass reuses complete expansions outside shadowing scopes.

Explicit likelihood inputs also retain shape and logical matrix views. CLM
feeds one constant tensor per atom as `[N, ...shape]`, so the density worker's
atom slice keeps every intrinsic matrix axis.
Likelihood parameter records use the Value discriminant, so public fields named
`shape` or `data` are not mistaken for tensor storage.

Unary density weights receive the whole consumed variate. Record fields retain
their array and matrix shapes; unconsumed fields belong to the surrounding joint.
Weight classification inlines formal-carrying derived refs before substituting
the scored variate, including inline lambdas with nested reification calls.
This includes explicit measure constructors and their scored components;
stochastic draws, reified laws, and separate callable scopes retain their refs.
Direct density terms in a log weight bind and evaluate their actual score
arguments. Shared points retain one batched density walk; varying points use
the existing per-atom accessors and strict density API.
Scoped `locscale` operands stay in their reification until its inputs bind.
Concrete applications use the affine pushforward lift; row score callbacks
lower to the same pushforward metadata at density evaluation, after binding.

Truncation derivations retain live interval bounds as IR. Sampling evaluates
those bounds per outer atom; density uses the current point and observed record
fields for both membership and the conditional CDF normalizer. Raw truncation
retains each slice's mass, while normalization removes that conditional factor.

Line counts are approximate size hints. Bug-preventing caveats are called out
after the table.

| Module (~lines) | Responsibility · key exports |
|---|---|
| `discrete-product.ts` | Counting-reference product normalizers: exact finite-support sums and infinite-support sums with geometric remainder bounds. Supports the eight scalar discrete families and Normal density weights. Poisson products anchor near their mode. The tail certificate excludes primitive floating-point error; non-convergence never returns a truncated mass. Called by `mat-density` for both fixed products and likelihood parameters. |
| `tokenizer.ts` (~520) | source → Token[]. Tracks paren/bracket depth (implicit line continuation); distinguishes `_` HOLE / `_name_` PLACEHOLDER / identifier at lex time. |
| `parser.ts` (~1200) | Token[] → AST, recursive-descent precedence climbing. `(x)` parens, `(x,y)` tuple, `(x,)` rejected. MixedArgs admitted (analyzer flags ops disallowing it). |
| `ast.ts` (~150) | AST node factories (`type` discriminator + `loc`). `synthLoc` for engine-synthesized nodes. |
| `builtins.ts` (~300) | **Single source of truth** for built-in names (constants, sets, special ops, functions, distributions, measure ops). Drives lower's builtin-vs-user dispatch + analyzer's unknown-name diagnostic. `tuple_get` listed here though engine-internal. |
| `analyzer.ts` (~3500) | AST → `bindings: Map<name, BindingInfo>`. 8 passes: collect names → classify + validate + deps → disintegrate plans → multi-LHS rewrite (`a,b = call` → `tuple_get`) → `computePhases` → `pir.lowerToModule` → `typeinfer.inferTypes` → bin diagnostics onto bindings. `isMeasureExpr` predicate. |
| `binding-type.ts` | Shared RHS producer tags for analyzer statements and lift's synthetic or rewritten bindings; distinct from structural types and phases. |
| `dag.ts` (~800) | `computeSubDAG` / `computeFullDAG` for the cytoscape renderer; materialises reified-callable scopes as "bubbles" with scope-local phase colouring. **Gotcha:** synthetic node IDs use `:` separator (`binding:boundary`); the renderer detects scope-local nodes via `id.indexOf(':')` — fragile to refactor. |
| `disintegrate.ts` (~880) | Structural disintegration of joints → `(kernel, prior)`: `Synthesized` / `Delegate` / `Unsupported`, factored `decompose → partition → admissibility → synthesize` (engine-concepts §8). Hosts `disintegratePlan`. `restrict(M, x)` (spec §06) expands here + in analyzer pass 3 as a pure structural rewrite over disintegrate + bayesupdate + likelihoodof — no new derivation kind. |
| `lower.ts` (~1000) | AST expr → FlatPIR-JSON (pure). `kernelof(x,kw)` → `functionof(lawof(x),kw)`; `fn(holes)` → functionof with `_argN_` placeholders; operators desugar to calls (`BIN_OP_MAP`/`UN_OP_MAP`); ordered-named forms (record/joint/jointchain/cartprod/table) use `fields:[{name,value}]`. IR-JSON shapes: `lit`/`const`/`ref`/`hole`/`call`(builtin or `target`)/`functionof`/`load_module`. |
| `pir.ts` (~250) + `pir-sexpr.ts` (~750) | `LoweredModule` (insertion-ordered `bindings`, `publicSet`, `source`) + `LoweredBinding` (`rhs` PIR-JSON, `originLoc`/`originName`, `inferredType`, `phase`). `walkCalls` post-order visitor (args/kwargs/fields/body). `pir-sexpr` round-trips `.flatpir` ↔ LoweredModule (spec §11). Reified callables use the spec's fixed-arity form (`<output> %specinputs ((name ref)…)` \| `%autoinputs %deferred`); bodies are carried VERBATIM — engine-internal IR is spec-shaped (`%local` is placeholders-only; see "Engine-internal vs. spec FlatPIR"). `kernelof` is desugared to `functionof(lawof(…))` at BOTH ingest points (surface lower + PIR read); JS never emits it. `%meta` EMISSION landed (opt-in `toSexpr(mod, {meta:true})`; the reader parses-and-skips); %meta READER reconstruction, filled `%autoinputs`, and the cross-module `(%ref mod name)` reader resolution pass are TODO. |
| `types.ts` (~1400) | Type constructors (`deferred`/`failed`/`any`/`scalar`/`array(rank,shape,elem)`/`record`/`tuple`/`table(columns,nrows)`/`measure(domain,opts?)`/`funcType`/`kernelType`/`likelihood(inputs?)`/`rngstate`/`tvar`) + `rowRecordType` (a table's row record; a `table`-kind column is a sub-table → nested record field, spec §03) + `unify` (deferred/any unify with anything; failed never unifies; scalar promotion `bool⊂int⊂real→complex`) + `SIGNATURE_FACTORIES` (per-call fresh tvars). `measure.opts` carries optional `{sampleShape,batchShape,eventShape}` + the spec-§11 total-mass class `mass` (`MASS_*` — `normalized`/`finite`/`locallyfinite`/`null`/`unknown`) — all purely additive, ignored by `unify` (domains only). ~185 ops covered; gaps in TODO §07/§17. |
| `shape-contract.ts` (~180) | Single source of truth for structural shape derivation (the shape-contract unification, `flatppl-dev/TODO-flatppl-js.md`): `catShape(parts) → ShapeSpec` — the ONE owner of the cat-shape rule shared by `cat` (§07) / positional `cartprod` (§03) / positional `joint` (§06: all scalars → a vector, all vectors → a concatenated vector, all records → a merged record; mixing → `null`, the caller diagnoses). `typeOfShape(spec) → Type` is the type projection: `typeinfer.catShapeType` = `typeOfShape ∘ catShape`, and `inferJoint` / `inferPushfwd` consume it directly. A dependency-free leaf (only `types.ts`), so it is the NEUTRAL home the materialiser / density layers can import from — they must NOT import typeinfer. The `layoutOfShape` / `consumeOrderOfShape` projections land with their materialiser / density consumers. NB the bare `shapeOf` name is taken by `empirical.shapeOf` (a runtime measure→tag reader) — do not re-use it here. |
| `typeinfer.ts` (~3400) + `fixed-eval.ts` (~250) | Inference over a LoweredModule; sets `inferredType` + per-call `meta.type`. `inferTypes(module)`; `inferExprInScope` (viewer profile-plot). Special-cased ops + `inferReification` (body in extended scope → kernel/func) + call-site `inferUserCall` for direct local/imported reifications + auto-splat detection. Call-site bodies and scoped binding annotations use private copies. Imported contexts preserve dependency-owned fixed shapes and stored refinements. Identifier-bound cuts use scope-specific memoization, while one active-binding guard catches cycles across scopes. Empty early signatures can still await implicit-boundary promotion. **`fixed-eval`**: demand-driven const-eval at shape positions (engine-concepts §17.1) — lazy resolver, shape-observer short-circuit (`length`/`sizeof` read off inferredType), side-table only. Two refinement-domain passes after the type walk (engine-concepts §17.3, in dependency order): **`fillValuesets`** (spec-§11 third `%meta` slot) classifies each node's value set via the `value-set.ts` producer catalogue + a natural-extent fallback; **`fillMasses`** (spec-§11 normalization domain) classifies each measure node's total mass into the `%mass` slot (reading set boundedness through the valueset layer), mirroring flatppl-rust `flatppl-infer`, and raises the spec-§06 `normalize`-of-infinite/null static error (sibling of the numeric `derivations.closedFormLogTotalmass`). Its class memo is keyed on the IR NODE, not on `meta.type`, because unification SHARES one type object between nodes. `superpose` carries the one decidable exception to "generally not normalized" (§06): a mixture whose weights provably sum to one is `normalized`, by decimal-exact literal weights (never an f64 fold) or by the `{e, 1 - e}` complement pair over the SAME node. A shape with no rule answers `deferred` ("not yet inferred", §11), which is distinct from a `unknown` VERDICT — the difference is what the draw gate rejects. **`checkSamplingMass`** and **`checkLawofMass`** require normalized source measures. Improper priors use explicit measure composition, outside draws and reification. An invalid imported callable keeps its Failed type and reports its dependency diagnostic at the application; Deferred is not a replacement for failure. Reification preserves stochastic ancestor mass; conditional kernels cut the trace at explicit boundaries. Scoped mass evaluation reuses the algebra rules with a private memo, so the conditional result cannot reuse or overwrite a closed law's class. Unsupported improper marginal integrals refuse rather than discard a factor. `kchain` and `jointchain` share ONE total-mass rule: evaluated at the whole space a Markov kernel's κ(a, whole) = 1, so the integrand collapses to the constant 1 and ν(whole) = ∫1 dμ = μ(whole) — the base's class carries through both, for any base. (Consistency check: `kchain` is `jointchain` with the intermediate variate marginalized out, and the `pushfwd` rule above is mass-preserving, so differing total masses would contradict it.) §06's "generally intractable" qualifies ν(B) for general B — the density marginal, a function of x — and does NOT bear on total mass; the kchain/jointchain asymmetry is DENSITY-only. Either op answers `deferred` when a component's class is merely not yet inferred — but only when nothing else settles the chain: the tests run settled verdicts FIRST, so a proven non-Markov kernel (or a proven-unnormalized base under an unclassified kernel) is not masked by a `deferred` sibling. `restrict` needs no rule: the analyzer lowers it to `bayesupdate`, already an `unknown` verdict. Applying a kernel carries the callee's OUTPUT class unchanged (§11: a kernel's `%mass` is the output measure's class, uniform over all inputs) — without that arm the application fell through to `deferred` and, since `inferUserCall` hands back the callee's `result` type OBJECT, stamped that `deferred` over the kernel's own class. `joint` carries the product of component mass classes, pointwise for kernels. A kernel component contributes the mass of its returned measure. A further static pass **`checkCrossModuleReification`** (spec §04 "Reification and module scope") flags a `functionof`/`kernelof` that would take a cross-module *parametric* value as an input — reached by the automatic ancestor trace, or named as a boundary that pure-aliases it — by reading the dependency's `phase` (cross-module callables + fixed values stay usable; `lawof` is unrestricted, so it is not checked). **Invariant: typeinfer never changes bytes in the IR.** |
| `orchestrator.ts` (~460) + splits | `buildSampleChain`, `buildDerivations` (→ `{derivations, discrete, bindings, fixedValues}`), `signatureOf`, profile-plot range derivation, scope materialisation. Facade over 5 one-way-dependency modules (below). |
| `ir-shared.ts` | Dependency ROOT: constant folding (`resolveConstant`), IR→value (`resolveIRToValue`, `valueToPlain`), `collectSelfRefs`, set parsing, measure-IR canonicalisation, `isCallableLikeBindingType` (the ONE callable-binding catalogue — fn/functionof/kernelof/bijection/fchain; derivations re-exports it), `resolveCallableAlias` (the ONE AST-level callable-alias-chain resolver, cycle-guarded — shared by `lift.inlineOnce` + `signatureOf` so a call through `g = f` inlines `f` and an aliased callable introspects as `f`; spec §04 "aliasing is just assignment" for the callable layer, which classifies before the IR-level `alias-resolution` runs), and the **static gates** `SAMPLEABLE_DISTRIBUTIONS` / `DISCRETE_DISTRIBUTIONS` / `EVALUABLE_OPS` / `VECTOR_OUTPUT_DISTRIBUTIONS`. |
| `materialiser-shared.ts` (~1200) | Shared materialiser plumbing (one owner): `prepareDensityRefs` / `collectRefArrays` (boundary-feed nets, `_extraRefArrays` overlay), `measureToRefValue`, `tileMeasureAtomMajor` (repeat-axis tiling), `pushFixedEnv`, `resolveFnBody`, `isFunctionLikeBinding` (delegates to `ir-shared.isCallableLikeBindingType`). |
| `lift.ts` | Inline-subexpression lifting (`liftInlineSubexpressions`, `isEvaluable`). Hosts `inlineMvNormalLift` (lift-time MvNormal → `pushfwd(affine, iid)`) and `inlineMetricsumLift` (metricsum → aggregate + metric factors, Form-B; a composed non-Identifier tensor base carrying a lower-variance axis, e.g. `(p1 + p2)[.mu_]`, is hoisted to a `__ms_base_N` binding so the mixed-variance cascade has a name to key on — otherwise the `inv(metric)` contraction is silently dropped and the body reads as a Euclidean one). Also the composite-`rand` succession rewrite (engine-concepts §11): `classifyRandTuple` (the SHARED decompose + leaf-vs-composite gate used by both the index-0 draw classifier and the index-1 successor rewrite, so they can't drift) + `rewriteCompositeRandSucc` (post-pass after IR-cache + alias-resolution: a binding `tuple_get(<rand>,1)` over a COMPOSITE inner → the value-domain `rand_succ` op; leaf state halves stay `tuple_get`/threaded). Rewrites the BINDING IR so every consumer (FixedValues, resolveIRToValue) agrees. `inlineOnce` wraps a **kernelof** application in `lawof(...)` (a kernel application yields a measure = the law of the reified value, not the bare value — mirrors lower's `kernelof(x,kw)→functionof(lawof(x),kw)`; functionof/fn stay unwrapped). A **kernel `joint`** application applies each component with only its own named inputs. Boundary substitutions and absorbed draws stay local to that component. Each closure copy it synthesizes is tagged `closureOf: <origin binding>` — the copy has no `inferredType` (typeinfer ran first), and clm's draw classifier keys on that tag so it never reads an ORDINARY lifted anon as a variate. Also hosts `inlineLocscaleAffineLift` (P3 locscale → affine-registry `pushfwd`, via the `__locscaleAffineLowering` side-channel, mirroring `__mvnormalLowering`) and `tryFuseBroadcastOfBroadcast` (the C5 post-alias-resolution broadcast-of-broadcast IR fusion). |
| `derivations.ts` | Measure-algebra heart: `buildDerivations`, `classifyDerivation`, `MEASURE_OP_CLASSIFIERS`, the unified `expandMeasure(input, ctx, visited)` walker (replaces the former 4-walker maze; two back-compat shims survive). Emits the `Derivation` union kinds (~30, in `engine-types.d.ts`): the structural/algebraic ones (alias / sample / iid / weighted / normalize / superpose / select / jointchain / pushfwd / record / tuple / kernelbroadcast / randsample / evaluate / array) + the multivariate-dist + `poissonprocess` kinds + the density-routed kinds (bayesupdate / logdensityof / totalmass / …). `randsample` (`classifyRandSample`) is the demand-driven composite-`rand` draw via the shared `lift.classifyRandTuple` gate (the index-1 STATE half rides lift's `rewriteCompositeRandSucc` → `rand_succ`, so they can't drift). `buildDerivations` returns `fixedValues` as a `FixedValues` resolver (below). |
| `fixed-values.ts` (~280) | `FixedValues` — demand-driven, memoised, cycle-guarded resolver for fixed-phase VALUES (engine-concepts §17.1); Map-compatible (`.has`/`.get`/`.set`/iterate). Dependency-injected (zero engine imports). Load-bearing: **iterate-forces-all**, **no negative cache**. See "Fixed-phase values" below. |
| `signatures.ts` / `profile-plan.ts` | Callable introspection + profile-plot range/preset derivation for the viewer. |
| `clm.ts` (~650) | **Canonical Lowered Measure** — THE measure-lowering pass (measure-lowering unification, flatppl-dev plan): `lowerMeasure(name\|ir, ctx, opts?) → clm{body, inputs, reduce, mc?}`, the ONE lowering both the sample walker (`matClm`) and the density walker (`mat-density.matScore`) consume, making sampling ≡ density structural. Performs in fixed order: peel + expand (via `expandMeasure`), derived-value inlining to the boundary set (`inlineBoundaryDerivations`) OR the generative `buildMcMarginalForm`, input enumeration with shape/axis descriptors (boundary / shared / fixed / explicit / free). `feedInputs(node, ctx)` is the ONE feeding contract (reference-identity preserving). Phase-6 guarantees (both main-thread, plan critique F): `lowerMeasure` THROWS when a body self-ref is covered by no declared input (⊆ invariant — builtins + callables excluded, they resolve by name); `assertFedCoverage` (called by matScore after the overlay merge) THROWS when a declared boundary the body references (incl. `%local` refs) has no fed column. `opts.boundaries`/`opts.freeInputs` = the viewer kernel/profile explicit-boundary route (spec §04 substitution). |
| `materialiser.ts` (~1980) | Per-binding-name → `EmpiricalMeasure` via `KIND_HANDLERS` (30 entries: measure-algebra kinds + multivariate dists + FlatPDL surface + `poissonprocess`). Pipeline of composable stages (`kindDispatchStage` default; CLM-reroute for jointchain/kchain). `matRandSample` = demand-driven composite-`rand` draw in a child ctx (engine-concepts §11). Bijection-binding contract (`binding.bijection.{registryName, paramIRs}`) → `matPushfwd` / `density.walkPushfwd` (vector-atom base, outerRank=1). **Batch-flatten** (engine-concepts §20.10): the five composite kernel-broadcast executors live in `mat-broadcast.ts`, sharing ONE N-axis layout primitive (`_layoutFlat`/`_spanOf`) — `_execute*PerCell` paths all retired; vector-output draws fold via `_mvNormalFoldOverCells` (§22). **matIid repeat axis** (`ctx.repeatBlock=k`): shared atom-level value draws tile ×k (`tileMeasureAtomMajor`), the measure subtree redraws fresh (§22.4); resampling handlers are block-aware (within-k-block, base case k=1). **iid over a record law held in importance weights** samples its one k-row table by importance resampling: a pool of K·k weighted rows, K doubling until the pool ESS reaches 10·k (`IID_SIR_ESS_PER_ROW`) or the row cap (`IID_SIR_MAX_ROWS`, `ctx.iidSirMaxRows`), then k multinomial picks; the table reports `n_eff` = the pool ESS and `sir = {K, poolRows, ess}`, and a capped pool warns. A weight shared by the whole block (a weighted parameter ancestor) still refuses. Shared plumbing in `materialiser-shared.ts`. |
| `bijection-registry.ts` (~620) | Single point of bijection support. **(a) Named multivariate entries** (engine-concepts §22): per-entry `atomBatchedForward` (sample) / `atomBatchedInverse` + `logDetJ` (density) / shape contract; `affine` done (covers MvNormal/MvStudentT/MvLogNormal), atom-batched `b=[N,D]` / `L=[N,D,D]` via stride-0 reuse; adding a bijection = one entry. **(b) Symbolic scalar inverse + LADJ** (spec §06 case-1; the InverseFunctions + ChangesOfVariables analogue over FlatPIR): `ELEMENTARY_BIJECTIONS` per-op inverse/forward-LADJ rules (exp/log/neg/add/sub/mul/divide/pow-literal, with Fix1/Fix2 free-arg read structurally) + `invertExpr({outputExpr,freeRef,outputValue})→{inverseIR,ladjIR}` (straight-line path inversion; output is value IR → rides the batch-flatten evaluator). `ladjIR` is FORWARD LADJ; `logDetJ = −ladjIR(f⁻¹(y))`. v1 symbolic-only (no numerical fallback). |
| `density.ts` (~2150) + `density-prims.ts` (~1500) | Single density implementation. `logDensityConsumeN(ir, value, refArrays, count, opts)` foundation + 3 wrappers; `OP_HANDLERS` consume/rest table (engine-concepts §4) over 13 measure ops + 8 multivariate kernels (via `walkMultivariate` → `density-prims.builtinLogdensityof`) + `walkPoissonProcess` (ragged point-process: `k·log M − M + Σ shape_logpdf`, per-θ M & shape, the per-point shape logpdf reusing the scalar FlatPDL primitive). `density-prims` is the FlatPDL `builtin_logdensityof` ABI + the four transports; MvNormal density routes through the `affine` registry entry. **`mcmarginal` / `walkMcMarginal`** (engine-concepts §6) is the marginalising-pushforward rule — sibling of `walkPushfwd` for a per-event pushforward bijective in one RETAINED innovation that MARGINALISES a latent; runs SYNC in-worker (`sampler.sampleLeafN` draws M latents, batched `evaluateExprN` for the inverse/LADJ grid, logsumexp); the node is self-contained (the worker supplies retained/marginal/out internally + threads `mcRng`/`mcMarginalizationCount` from `logDensityN`). `iid(mcmarginal, n)` factorises per-event via `walkIid`. Fed by the `mc-recipe` transform (below). Scalar continuous/fixed-Dirac mixtures use a common Lebesgue-plus-atoms reference, masking continuous contributions at atoms after ordinary validity checks; dynamic atoms and general counting mixtures remain unsupported. Also hosts the type-mode `staticConsume` / `staticDensityShapeCheck` (§17). |
| `linear-gaussian.ts` | Analytic Gaussian marginalization within one law. `recogniseGaussianMarginal` proves affine Normal/Dirac ancestry, including constant scalar affine pushforwards, and propagates means and covariances using draw identities within that law. Product components already have separate law scopes. Finite mixtures evaluate conditional Bernoulli and Binomial masses at each parent assignment. CLM expands vector broadcasts into cells before Gaussian reduction. For a reified product with one shared scalar parent, `mat-density.ts` can also integrate the conditional product using the same predictive integral as posterior evidence. `scoreGaussianMarginal` uses canonical Normal/MvNormal density primitives. Tests retain independent analytic oracles. |
| `mc-recipe.ts` (~350) | Pure IR→IR functor-law transform `buildMcMarginalForm(measureIR, bindings, expand)` → `iid(mcmarginal{inverse, ladj, retained, marginal}, n)` \| null. Re-expresses a generative-composite measure tree `broadcast(post, broadcast(transport, iid(Normal,n), a, b))` into the canonical density form: peels deterministic broadcast layers (folds their maps INTO the per-event recipe), reaches the generative kernel layer (`kernel-broadcast-shape.detectGenerativeKernelBinding`), maps broadcast args→kernel params to find the iid-collection latent (marginalised) vs the internal innovation (retained), substitutes each held-constant scalar operand for its kernel param (any other operand returns null), derives the exact inverse+LADJ via `bijection-registry.invertExpr`. Also exports `inlineGenerativeClosure` — the ONE generative-closure inliner, consumed by BOTH eval directions (mat-broadcast's sampling path delegates to it). No materialiser/sampler dependency. |
| `value.ts` (~970) + `value-ops.ts` (~1920) | The shape-tagged `Value` (engine-concepts §2.1): `shape`/`data`/`dtype`/`im`/`t` (Klein-4)/`struct`/`outerRank`. `transpose`/`adjoint`/`conjugate` toggle tag bits (no storage). `struct` bitmask (§2.2). `requireMatrix(v, op)` gates matrix-input ops (refuses nested-vector, spec §03); `promoteNestedToMatrix` is the sanctioned tag-stripper; `densify(v)` the one structured→dense fallback (**correctness never depends on a fast-path existing**). `tableRow(t, i)` is the single source of truth for table row extraction (record over columns; a `__table__` column recurses to a nested record, spec §03) — shared by the sampler's `get(t,i)`/`get(t,all)` and the broadcast row-wise traversal. `value-ops`: shape-aware add/sub/neg/mul (+ batched `mulN`/`addN`), the nested-array↔Value bridge, complex (planar). The structured (diag) det/inv/cholesky/linsolve fast-paths live in `ops-declarations.ts` (dense algorithms in `sampler-linalg.ts`), not here. |
| `worker.ts` (~830) + `worker-entry.ts` (~100) | Message handler over sampler/density; transport shim sniffs Web Worker vs Node. Mostly a stateless math kernel, EXCEPT `mcmcRun`, which reuses a prepared model for the same execution. The lead worker combines chain results or distributes independent scoring batches over message ports. Messages: init/setEnv/setSeed/sample/density/evaluate/sampleN/evaluateN/logDensityN/truncateSampleN/profileN/mcmcRun/dispose (transferable-aware). Per-call `msg.env` precedence differs across endpoints (session-wins for sample/density/evaluate; per-call-wins for truncateSampleN/profileN — TODO reconcile). `sampleN` static path and per-i path both fold onto the single batched leaf math (`makeBulkSampler`): the per-i branch dispatches on `hasRandNFn` — the randNFn family (Normal/LogNormal/Uniform/Exp) takes `makeBulkSampler`'s `perI` mode (per-atom param columns, one batched draw, atom-major for repeat>1); non-randNFn dists + non-interval Uniform return `{unhandled:true}` and fall back to `makeParametricSampler` (per-draw factory built once). *One endpoint, not one algorithm*; the variable-length truncate-rejection loops stay on the scalar samplers. |
| `sampler.ts` (~2800) + splits | Single-point deterministic evaluator (`evaluateExpr`/`evaluateCall`), `ARITH_OPS`, worker entry points (`rand`/`makeSampler`/`makeParametricSampler`/`density`). **Hosts the measure walker** `walk` (engine-concepts §11) — the per-draw value-position sampling primitive for `rand(M, state)` / `builtin_sample`. Leaf base case → the **single batched leaf endpoint** `sampleLeafN` (scalar = batch-of-1, so `rand(<leaf>, state)` ≡ `rand(iid(<leaf>, 1), state)[0]`); composite (joint / record / iid-of-composite / weighted / lawof) recurses via `MEASURE_OP_WALKERS`. Sample-side only — scoring is `density.ts`. Also dispatches the value-domain `rand_succ(state)` op (the COMPOSITE-`rand` successor — split lane 1 via the shared `rng.randSplitLanes`; counter-reset fresh state; engine-concepts §11), inline like `rand`/`rngstate` (not ARITH_OPS). Split: `sampler-registry` (REGISTRY + custom Ctors + PRNG bridge), `sampler-complex` (ESM leaf), `sampler-linalg` (ESM leaf — nested-array + Value-native LU/Cholesky/etc.), `sampler-aggregate` (CJS — `AGGREGATE_PATTERNS` + broadcast-reduce default), `sampler-eval-batched` (CJS — `evaluateExprN` + `ARITH_OPS_N` + complex-batched). ESM=pure-leaf, CJS=needs require()-back-to-sampler cycle (lazy, non-memoised). |
| `ops.ts` (~1210) + `ops-declarations.ts` (~2350) | Unified op-declaration registry + atom-batched dispatcher (engine-concepts §18). 21 ops across fixed-rank / rank-polymorphic / variadic / higher-order kinds; 14 batched fast-paths (incl. cross/inv/lower_cholesky/det/logabsdet/diagmat/row_gram/col_gram/linsolve). Fixed-rank fast paths can decline with `null`. The shared per-atom path preserves both complex planes and packs diagonal cells densely. **Shape-pattern variants** (`OpVariant` with `argPatterns` + `wrappingOp` + specificity scoring): ~63 broadcasted primitives (the full scalar-primitive closure incl. comparisons / logic / link fns / complex accessors), 11 `mul` direct variants, and 3 atom-aware mul variants (rank-2×rank-1 gemv; rank-2×rank-2 batched matmul, real + complex) register as variants; `dispatch`/`dispatchVariant`/`dispatchTyped`(ArgInfo value+measure). |
| `dissolver.ts` (~2250) | Broadcast/aggregate dissolution term-rewriter (engine-concepts §20; JS specifics below). `dissolveBindings` runs in `buildDerivations` after lift; rewrites `.ir` in place. Phases 1–6 + shape-fold + fusion (a)/(b) MVPs + `propagateAxisStack` (authoritative for the iid / kernel_broadcast / aggregate axes it records; consumed by `axis-stack.ts` → matIid repeat axis + mat-broadcast K). |
| `aggregate-patterns.ts` (~220) + `aggregate-shape.ts` (~250) | P5 shared structural classifier: `classifyMatmulBody` (kinds `matmul` / `matvec` / `outer` / `dot`) + the leaf axis-get recognisers — ONE owner of the aggregate body pairing, consumed by BOTH `dissolver._tryDissolveAggregate` (IR rewrite) and `sampler-aggregate.AGGREGATE_PATTERNS` (runtime specialisers: matmul-family, matvec, outer-product, dot-product, batched-matmul, pure-axis-reduction; first-match-wins, gated by the `aggregate` toggle, equivalence-tested against the broadcast-reduce default). `aggregate-shape` infers aggregate output shapes for typeinfer. |
| `composite-body-recognizers.ts` (~400) | Kernel-broadcast body-shape recognition (engine-concepts §21): ordered recognizers → tagged-union `CompositeBody` (`iid` / `nested_broadcast` / `jointchain` / `joint` / `generative`, registered most-specific first — only generative-last is load-bearing). The kind→executor mapping is an if-chain in `mat-broadcast.ts`; the near-miss diagnostic lives in `kernel-broadcast-shape.ts`. |
| `kernel-broadcast-handlers.ts` (~240) | Per-`distOp` closed-form fast-path registry for kernel broadcasts (the analytic per-distribution handlers behind the recognizer dispatch). |
| `kernel-broadcast-shape.ts` (~1400) | The kernel-broadcast SHAPE analysis behind the recognizers: `detectJointKernelBinding` / `detectNestedBroadcastKernelBinding` / `detectGenerativeKernelBinding` (the generative-pushforward recognizer + near-miss arm consumed by `mc-recipe`). Largest single recognizer module. |
| `broadcast-shape.ts` (~365) | VALUE-level broadcast shape: `classifyNestedJSArray` (outer-rank of a raw nested array, engine-concepts §2.1) + the outer-axis slot descriptors the value-broadcast loop consumes. `tryStackBroadcastCells` stacks per-cell results into one Value: it `densify`-s a structured cell first (value.ts's stated consumer contract), carries `im`/`dtype` for complex cells, and REFUSES — returning the per-cell list — for a `t`-tagged cell (§03 keeps a transposed vector distinct, and a `t` on the stacked rank-2 Value would mean matrix transpose instead), for mixed real/complex cells, and for a cell whose buffer is shorter than its own shape. Distinct from `kernel-broadcast-shape.ts` (measure/kernel shapes). |
| `collection-domain-heads.ts` (~250) | The 53 §07 heads across six §07 tables whose Domains cell admits only collections, each with its table and its cell as §07 writes it, plus §04's ten `aggregate`-eligible reductions and `NESTED_CELL_HEADS` (the four whose cell must itself be a collection: `rowstack`/`colstack`/`joinblocks`/`blockdiagmat`). §03 defines no rank-0 array, so a scalar is out of these heads' §07 domain — plainly, and under a broadcast, which §04 hands one ELEMENT. THREE consumers, each keeping its own half: `typeinfer._refuseBareCollectionDomainCall` (the domain on the BARE call, sited before the op switch in `inferCall` for the reason the §04 splat is — many of these heads have a dedicated typing path and only some reach `inferGenericCall`), `typeinfer.inferBroadcast` (the same domain at a broadcast CELL, which additionally enforces `NESTED_CELL_HEADS`) and `dissolver` (refuses to discard the wrapper even when inference is bypassed). The bare gate is what covers a head DEEPER in a compound body — `fn(sum(_) + 1.0)` never resolves to `sum` in `broadcastHeadOpName`, and the body is inferred per cell with each param bound to its cell type, so the bare gate fires on the inner call. Only the FIRST argument's domain drives the refusal. Carve-outs `min`/`max` and `cat` admit a scalar and are deliberately absent; the head set mirrors `flatppl-rust`'s `COLLECTION_DOMAIN_HEADS`. |
| `alias-resolution.ts` (~220) | Post-lower IR pass canonicalising references through alias bindings (`x = mod.y` / re-bindings → canonical ref form, once — LLVM `@alias`-like; engine-concepts §19, spec §04). A named pipeline stage, not an internal helper (lift's `rewriteCompositeRandSucc` runs after it). |
| `module-resolve.ts` (~70) | **One owner** of spec §04 `load_module` path math: `resolveModulePath(importer, rel)` (`/`-separator, `.`/`..` collapse, relative-to-importer-dir, absolute importer/relpath preserved). Dependency-free leaf, shared by the engine bundle compiler AND the host resolvers (web `fetch`, VS Code `workspace.fs`) so they agree on "the same file". Also URL-aware via `isUrl` (an absolute http(s) dep used verbatim; a relative dep inside a URL module resolved against the importer URL), so a URL dep keys identically for the walk and the compiler. |
| `url-cache.ts` (~345, **Node-only**) | **Remote file caching** (spec §04 #sec:url-cache): `fetchToCache(url, opts)` resolves an http(s) source to its cached bytes, fetching on a miss after a per-URL trust gate. Per-OS cache dir (+ `FLATPPL_CACHEDIR`), shared with flatppl-rust `crates/fileaccess`. Layout `v1/objects/<kk>/<key>.<ext>` + `<key>_meta.json` and `v1/trust/<kk>/<key>` (`O_EXCL`), SHA-256 URL keys + full trailing ext, atomic temp+fsync+rename (metadata before object), `FLATPPL_CACHE_OFFLINE` / `FLATPPL_TRUST`, `force` re-fetch (update). Redirects are followed by hand (`redirect: 'manual'`, at most 10 redirects) with the trust gate on every hop. **Privacy, as in rust:** new directories `0700` and files `0600` whatever the umask; every cache directory is checked from the root down (owned by the effective user, no group or other write, no symlink below the root; a symlink root must belong to the user or root) and a permissive one is refused, not repaired; the POSIX checks are skipped on Windows. A URL with userinfo is refused at every hop and redacted in messages. NOT in the browser bundle (never imported by `index.ts`); vendored into the extension as `lib/url-cache.cjs`, consumed by the VS Code host's `readSource`. `isUrl` is re-exported from `module-resolve`. |
| `module-link.ts` (~190) | **Module linking** (spec §04/§11 internal flattening): `linkModules(primary, modules)` → one combined Program AST that splices every transitively-loaded module under namespaced names (`m$x`), rewrites refs (`mod.x` → the loaded binding) and rewires load-time substitutions to importer-value aliases. The caller re-analyzes it (`processSource` → `result.linkedBindings`) so the unchanged by-name materialiser handles cross-module materialisation — the classic linker model (cf. `alias-resolution`). Cycle-guarded; standard-module access inside a loaded module preserved. |
| `mat-broadcast.ts` (~2200), `mat-density.ts` (~1140), `mat-multivariate.ts` (~570), `mat-transformations.ts` (~460) | Materialiser splits: kernel-broadcast composite executors + batch-flatten folds (mat-broadcast); density-routed kinds matScore (the ONE CLM density consumer) / matBayesupdate / matLogdensityof / matLikelihoodDensity / matJointLikelihoodDensity / matBroadcastLogdensity / matTotalmass, plus the `resolveNormalizeMasses` / `resolveTruncateNormalizers` / `resolveProductNormalizers` passes (mat-density); the 7 surviving multivariate handlers (mat-multivariate — MvNormal is now a lift-time `pushfwd(affine, iid)` lowering, matMvNormal a refusal channel); pushfwd / truncate (mat-transformations). |
| `perf-config.ts` (~150) | **Optimization toggles & dual-mode testing** (engine-concepts §15): registry of default-true toggles (`aggregate`, `disintegrate.delegate`); `getOptimization(key)` gates each specialised dispatch against its general/reference path; `test/_perf-helpers.ts` `inBothModes(name, key, fn)` runs equivalence tests under both settings. Adding a specialised path = one toggle + a dual-mode test. |
| `sampler-eval-compile.ts` (~180) | Fused-loop codegen fast path for `evaluateExprN` (pure accelerator; bit-identical to the `_evalN` interpreter, which stays the source of truth; `FLATPPL_NO_EVALN_COMPILE=1` kill switch). |
| `sampler-profile-compile.ts` (~520) | **Single-point** compiler for a profile body, driven by `worker.profileN` mode `'function'` — the DIFFERENT component from `sampler-eval-compile` (that one serves the per-atom BATCHED `evaluateExprN`, which a function-mode profile never enters). `compileProfileBody(ir)` closure-converts the tree once per sweep and memoises repeated pure subtrees per point; anything it does not specialise becomes an opaque closure over the interpreter's own `evaluateCall`, so it never bails whole-tree. Results must match `evaluateExpr` bit for bit. A point and environment can share pure scalar, complex, dense vector and Value results. Each read gets a fresh wrapper around any shared storage. Field projections share one eager record producer. Aggregate bodies re-enter through `env.__bodyEval` (`sampler-aggregate`) and share the sweep's memo slots. |
| `ext-linalg.ts` (~690) | `ext-linear-algebra` std-module content (lu / svd / eigen / qr / kron / matexp / lstsq / rank …), registered via `standard-modules.ts`. |
| `relabel-prior.ts` | Adapts relabelled constructor priors to one vector factor for non-IS inference. Restores public fields and diagnostics while preserving the joint chart, weights, and evidence. |
| `ir-walk.ts` (~430) + `axis-stack.ts` (~170) | One declarative IR child-position enumeration (`forEachIRChild`, incl. `.bijection` descent) + scoped walkers (`walkIRScoped` / `mapIRScoped`, identifier-bound-param shadowing, one rewrite per node and lexical scope); axis-stack readers for the dissolver's authoritative outer-axis annotations. |
| `ragged.ts` (~190) | ONE owner of the ragged-per-atom value kind (engine-concepts §2.3) — the `VectorOfArrays`/CSR flat-`data` + `offsets` + `kernelShape` form, sibling of the uniform Value. `ragged`/`raggedFromArrays` (construct + frame validation), `raggedElem` (atom *i* → uniform Value view, the boundary handoff), `raggedMapFlat` (length-preserving elementwise reuses the flat path, offsets carried), `raggedSegmentReduce` (ragged→uniform `[N]`), `raggedMerge` (union n parts per atom — the superposition union), `raggedSameStructure`, `raggedToNested`. Dependency-free leaf. Foundation for `PoissonProcess` (sampling/density/viewer landed; see `mat-poisson.ts`). |
| `mat-poisson.ts` (~330) | `PoissonProcess` (spec §08, ragged §2.3). Core: `assemblePoissonRagged` (counts + pooled points → ragged), `poissonProcessLogDensity` (per-MC-atom self-density). Orchestration: `matPoissonProcess` (KIND_HANDLERS `poissonprocess`). General intensity = a SUPERPOSITION `superpose(weighted(w_i, s_i), …)` (single `weighted(M,s)` = one-component case); by the superposition theorem each component samples like the single case (counts `Poisson(w_i)` + pooled `sampleN(s_i,Σk)` partitioned by counts, à la matBinnedPoissonProcess) and `raggedMerge` unions them. `parseIntensityComponents` (pure, shared with the density walker) parses inline `superpose` / by-name `superpose→select` / `weighted` / `logweighted` / bare. Atom-independent weights & shape params (per-atom-sampled = follow-up). Density walker `walkPoissonProcess` (`Σ logsumexp_c(log w_c + s_c_logpdf) − Σ w_c`) lives in `density.ts`. |
| `value-set.ts` (~230) | ONE owner for the §03 value-set vocabulary (spec §11 third `%meta` slot; engine-concepts §17.3), mirroring flatppl-rust `core::ty::ValueSet`: the representation (atom strings + tagged `interval`/`stdsimplex`/`cartpow`), `naturalOf(type)` (natural extent), `isBounded`/`subsetOf` (conservative lattice), `setExprValueset` (the shared set-expression reader, also feeding the mass pass's boundedness), `literalValueset`/`constValueset`, and the `%meta` renderer. Dependency-free leaf — consumed by typeinfer (`fillValuesets`) + pir-sexpr. |
| `empirical.ts` (~700) | Weighted empirical measure utilities (log-space, ESS, resample). Null-uniform-weight protocol (null = uniform, no alloc); `logSumExp` max-subtraction; `totalLogMass` = 0 for null. |
| `histogram.ts` (~350) | Freedman-Diaconis / integer-atom binning, weighted histogram + quantile + plot range. |
| `rng.ts` (~740) | Pure Philox-4x32-10 counter-PRNG (`(key,counter)→4-tuple`, no sequential state — reproducible, parallel, cross-impl parity). 32×32→64 via 16-bit decomposition (no BigInt on the hot path). |
| `dataload.ts` (~260) | `load_data` format dispatch, JSON / CSV / WSV parsers and schema selection (pure, no I/O; host fetches bytes). |
| `data-formats.ts` (~560) | Arrow IPC (primitive and dictionary columns, LZ4 buffers, no Arrow library) and Safetensors readers, leaves typed for §03 inclusion. |
| `standard-modules.ts` (~550) | Std-module registry (spec §09): `_registerBuiltinStandardModules` auto-registers polynomials / particle-physics / ext-linear-algebra at load; typeinfer (`resolveStandardModuleRef`) + sampler (`_evaluateStandardModuleCall`, incl. higher-order std-module callables) dispatch are wired. Module lookup matches the name and a compatible version (§04). `reference-support.ts` resolves native Lebesgue support geometry, volume, and charts. Reference density is zero in log space inside support and negative infinity outside. Dynamic bounds resolve at each scored point. Fixed bounded intervals and boxes retain their weighted sampling paths. |
| `special-functions.ts` + `bessel-real-order.ts` + `incomplete-gamma.ts` + `incomplete-beta.ts` | Scalar special-function kernels: direct complementary/log gamma and beta tails, beta/logbeta, scaled/log Bessel values, and normal log CDF. Gamma and beta probability transforms share the same tail kernels. Public domain checks live in `special-functions.ts`; internal probability-transform endpoint handling remains in the shared kernels. |
| `standard-pyhf.ts` | `pyhf-helpers` module. Reuses particle-physics interpolation and evaluates yield sums/products directly with Real arithmetic and empty-axis identities. Ordinary dispatch and broadcast retain argument binding and outer axes; model sample/bin extents must match exactly. |
| `standard-splines.ts`, `spline-numeric.ts` | `splines` module: thin-plate coordinates/penalty; linear, natural cubic and PCHIP interpolation; full-knot B-spline bases, derivatives, definite integrals and L2 derivative Gram matrices. The numeric leaf uses Cox-de Boor recurrence and spanwise exact Gauss-Legendre quadrature. Module dispatch handles arguments and outer broadcasts. |
| `optimizer/` (~1.1k, 5 files) | **"Find maximum" optimizer** (plot-pane feature; flatppl-dev TODO §"Plot optimizer + adaptive IS"). Pure, dependency-injected: maximises an injected async `evalCloud` (a batch of original-space points → fitness) over a model's free inputs from the pivot → a `ModeFit` (mode + **Laplace covariance** + diagnostics). `cmaes` (full (µ/µ_w,λ)-CMA-ES, rank-µ+rank-one+CSA), `coords` (value-set↔normalised-z transforms; interval box-clamped, posreals log), `polish` (FD gradient + parallel line search + FD-Hessian → `Σ=(−H)⁻¹`), `linalg` (symmetric Jacobi eigensolver), `optimize` (coords→optimizer→polish→ModeFit; **modular optimizer registry** + multi-start). Reachable as `FlatPPLEngine.optimizer`; the Laplace Σ is the reusable artefact for the future adaptive-IS proposal. Closed-form targets only for now (marginalised K×M + array inputs deferred). Wired to the viewer by `viewer/optimize-plot.ts` (the candidate cloud → `evaluateN` / `logDensityN` over the CLM-lowered objective). |
| `engine-types.d.ts` | Cross-file type declarations (`Value`, `IRNode` union, `DerivationKind`, `EmpiricalMeasure`, `BindingInfo`, …). Re-exported as `@flatppl/engine/engine-types`. |
| `mixed-posterior.ts` | Sums small joint counting supports, draws conditional states and proposes integer moves on larger supports. |
| `mixed-gradient.ts` | Prepares one WASM query per finite state and combines the scores and gradients in a common continuous chart. |
| `mcmc-driver.ts` (~90) | Ensemble MCMC driver. `runMcmc` holds unconstrained walker positions and delegates each move to `kernel.step`. `gaussianNoise` provides Gaussian proposals. |
| `inspection.ts` | The Inspect worker compiles the exact score and terms. It keeps joint draws and weights separate from the reference and fixed coordinates. Reference fits use `fitMode`. Profiles vary only the remaining free coordinates. |
| `point-fit.ts`, `fit-mode.ts` | The worker fits a WASM likelihood or posterior in model coordinates. Projected L-BFGS and Fisher scoring share bounds and a line search. The negative Hessian of the log score supplies the observed information. With `contourProfiles`, the worker also profiles each selected axis separately. The cross shows 1σ endpoints. The side curves extend to 4σ or a bound. |
| `minuit-fit.ts` | Minuit minimizes the negative log score with the same bounds and fixed parameters. The portable [Minuit package](../minuit/) handles the numerical search and uncertainty calculations. Each profile grid point uses the selected Minuit optimizer with both axes fixed. The worker converts likelihood levels to rises in the objective for MINOS and joint contours. |
| `fit-marginal.ts`, `fit-inla.ts` | Profile intervals and joint contours share a likelihood-ratio endpoint search. A profile grid refits each coordinate pair once and returns the change in −2 log score from the grid maximum. Nested Laplace integrates one coordinate including the nuisance volume. INLA weights hyperparameter configurations by their conditional Laplace mass and chart volume. Joint draws use the conditional precision factor. Fixed Poisson Fisher reuses the MAP information and updates the field center once per point. |
| `gradient-inference.ts` | Compiles the numeric query from Rust, runs each logical chain in its seeded stream, and computes diagnostics in model coordinates. For the optional Poisson Fisher metric, one worker differences the rates and residual gradient at the first explicit initial position or the free-coordinate origin. The workers share the resulting Cholesky factor. |
| `numeric-program.ts` | Compiles fixed-shape inference queries into numeric loops over private scratch storage. Slots can share storage across complete binding blocks with disjoint lifetimes. Each lexical scope shares repeated expressions. Branches stay lazy. Terminal scans keep the final carry. Strided views retain explicit array layouts, and broadcasts preserve nested cells. The compiler fuses nested pointwise broadcasts on the same grid and uses binary search for sorted thresholds. It checks fitted thresholds at each evaluation and counts matches directly if they are unordered. Masked vector sums accumulate in update order. Column sums read contiguous rows in accumulation order. The `maximum` and `logsumexp` reductions read strided inputs directly. Both softmax operations share the ordinary normalization kernel and write to private scratch. Scalar and density primitives use the ordinary helpers. Complex intermediates use separate real and imaginary buffers. Direct projections can skip the unused component. Standard modules share their registered kernels with the evaluator when the compiler knows the result shape. Tuple outputs can pair a value with its derivative. Whole-query eligibility and CSP checks select the evaluator (`evaluate.numericPrograms`). Returned gradients own their storage. |
| `fisher.ts` | Rust supplies the likelihood response, its Jacobian products and the weights in standard Normal prior coordinates. JS evaluates NegativeBinomial2 dispersion information once per metric. ContinuedPoisson uses Poisson curvature at the mean and retains the fractional count in the score. With weighted Jacobian A, NUTS and MGVI factor I + AᵀA. MGVI can also use conjugate gradients. |
| `mgvi.ts`, `lbfgs.ts` | [MGVI](https://arxiv.org/abs/1901.11033) fixes paired residuals during each mean update and recomputes the Fisher metric at the final mean. The optional L-BFGS metric starts from Pathfinder in free coordinates and updates its covariance with gradient differences from each fixed batch. The full score includes the prior and chart Jacobian. |
| `geovi.ts` | [geoVI](https://arxiv.org/abs/2105.10470) inverts signed Gaussian excitations separately using finite observation coordinates and the Jacobian products at the center and trial point. |
| `variational-importance.ts` | Scores independent Gaussian proposals in the target chart, computes weight diagnostics and resamples whole points. For geoVI the proposal uses the final center and metric. |
| `sampler-whitening.ts` | Factors covariance matrices, maps draws to the original coordinates and transforms gradients for dense metrics and SVGD. |
| [`balls.ts`](balls.ts) | BaLLS proposes directions on an ellipsoid using one centre gradient. Above 32 free coordinates, automatic warmup can learn a low-rank correction and link balls into a path. Each chain ranks its automatic starts after a short L-BFGS search from each point. A supplied start bypasses ranking. Each turn uses the sphere flow from `mclmc.ts` and contributes a Jacobian to the path weights. Both kernels select one unweighted state by a Metropolized Gibbs update. [Tests](test/balls.test.ts) check stationarity and mixing on correlated targets. |
| [`balls-scales.ts`](balls-scales.ts) | When curvature saturates the usual path budget, BaLLS can resample a scale jointly with its coefficients. Products in the value graph suggest disjoint blocks. A Metropolis step checks the full score with the chart and proposal corrections. The final covariance window compares path lengths by expected squared movement per gradient and freezes the choice for sampling. |
| `gradient-mcmc.ts`, `pathfinder.ts` | MALA uses one leapfrog step. NUTS and MCLMC share integrator coefficients. NUTS and MALA adapt diagonal or dense inverse mass during warmup and accept fixed metrics or a separate Pathfinder fit per chain. Poisson Fisher NUTS uses a fixed linear change of coordinates and adapts the step size. Automatic starts add independent Gaussian offsets of standard deviation 0.5 in the new coordinates. Single-path Pathfinder fits a Gaussian along an L-BFGS path. |
| `mcmc-density.ts` (~630) | SYNCHRONOUS posterior-numerator scorer for the MCMC inner loop: `buildLogPi(ctx, d) → {logPi, priorOf, likOf}` + `logPiBatch`/`logPriorLikBatch`; setup follows only dependencies of the expanded prior and bound likelihoods. For mixed batches, a refused row has a NaN placeholder and a zero-based entry in `refusals` containing the scalar error. A true zero density remains −Infinity. Samplers pass an explicit rejection policy so a failed point cannot silently change the target. It pre-resolves the prior IR + θ-dependent `normalize` masses (`normalize-mass.totalMassExpr`). Feeds θ from the sample point (never `getMeasure(name)`), avoiding the IS-path boundary-conflation class. |
| `model-view.ts` (~480) | Flat-unconstrained `ModelView` for the MCMC backends: `buildModelView`/`buildModelViewFromCtx` (θ-vector ↔ per-latent constrained values via `transforms.ts`) + `priorLogpdf` (local closed-form prior densities, mirrors density-prims, independent of the density walker). Scalar charts use the nearest interior double when a proposal rounds to a finite bound. Direct constrained scores keep the supplied coordinates. Constrained output width can differ from sampler dimension. Complex latents use interleaved real and imaginary coordinates in row-major order, with their original shape restored for scoring and posterior samples. |
| `model-spec.ts` (~600) | `buildPosteriorSpec(d, ctx) → {latents, logLikelihood}` and `enumerateLatents` for the MCMC posterior path: walks effective prior dependencies after disintegration, excluding conditioned observations, and measure derivations for latent support and shape. `tilt(M, B)` follows the reference measure `B`. Superpositions retain a common chart, positional joints concatenate component charts, and scalar kernels repeat their chart over the broadcast axes. |
| `mh-kernel.ts` (~140) | Adaptive Metropolis (Haario 2001): whole-vector block proposal, warmup empirical covariance via Cholesky (re-estimated every 25 sweeps), scalar step adapted to the target accept rate. |
| `mh-sample.ts` (~20) | Back-compat facade: MH via the shared driver + independent-walker kernel, returning the historical `{drawsByName, chains, acceptRate}` shape. |
| `emcee-kernel.ts` (~50) | Affine-invariant emcee stretch move (Goodman-Weare 2010): half-ensemble updates against the frozen complement (`z ~ g(z)`, accept factor `z^(d−1)`); no warmup adaptation. Owns the automatic `max(4, 2*dim+2)` walker count used by the driver; explicit counts must be even and at least `max(4, 2*dim)`, with `dim` the unconstrained dimension. |
| `demcz-kernel.ts` | Differential-evolution MCMC with a growing archive of past states. Owns the automatic `max(8, 2*dim)` walker count, using the unconstrained dimension. Null walkers selects automatic sizing even when `chains` is set; absent walkers retains the chains alias. Explicit counts remain valid from four, including odd counts. |
| `elliptical-slice-kernel.ts` (~170) | Elliptical slice sampling (Murray 2010) — tuning-free; ellipse against a Gaussian reference (EXACT when the unconstrained prior is Gaussian, moment-fitted `N(μ,Σ)` otherwise), angle-bracket shrinkage. |
| `amis-sample.ts` | EAMIS adaptive IS backend (El-Laham et al. 2019), extended with an ESS-controlled prior-to-posterior bridge for proposal fitting. Final importance weights always score the full posterior against the temporal mixture. Numerical covariance regularization permits sharp posteriors; Gaussian KL controls the reduced-mixture switch after the bridge. A single Gaussian still cannot resolve general funnels or separated modes. |
| `smc-sample.ts` (~220) | Adaptive-tempered waste-free SMC backend (Dau & Chopin 2022): CESS-bisection temperature ladder, population-covariance Metropolis moves; reports evidence (`logZ`). Output resampled to `sampleCount` atoms. |
| `viewer/src/worker.ts` — sampler worker POOL | Playground and Desktop set `inferenceOpts.retainDraws` to keep sampler order, counts and proposal weights for portable analyses. Free workers claim independent chains. Chain IDs fix the seed and result order. A population shares adaptation and weights across score batches. Only explicit replicas run separate populations and pass through `poolMeasures`. Dense MGVI and geoVI fits can split Fisher and gradient work. Prior draws and generated columns can borrow idle workers for independent batches. |
| `composite-prior.ts` (~50) | `recognizeCompositeIidDraw` — density-side recogniser for a draw whose measure is a kernel-broadcast over a user function returning an iid block (per-draw prior scored per cell, matching the forward sampler). |
| `diagnostics.ts` (~130) | MCMC convergence diagnostics: `splitRHat` (split-chain between/within R̂, Gelman) + `essBulk` (a valid Geyer-variant). ESS starts with direct lag sums, then uses zero-padded FFT autocovariances for long chains requiring more than 64 lags. Subnormal/nonfinite variance stays direct. Per-vector-coordinate keys are 0-indexed (see the render-table join caveat). |
| `transforms.ts` (~250) | Constrained↔unconstrained bijections + log-Jacobians for the MCMC samplers: scalar `transformFor`, stick-breaking `simplexTransform`, cumulative-exp `orderedTransform`, coordinate `zerosumTransform`, and paired-coordinate `complexTransform`. ModelView uses each block's Jacobian relative to the set's reference measure. |
| `limitations.ts` (~55) | `ENGINE_LIMITATION` / `engineLimitation(construct, route, detail)` / `isEngineLimitation` — the single structured marker separating "this engine does not implement the route yet" from "your model is invalid". Set as `err.code`, in the same style as `CLM_SUBSET_VIOLATION`; hosts and conformance harnesses match the CODE, never the message text. Model errors keep their own codes (`CLM_SINGULAR_JOINT`, `IID_REIFIED_EXTERNAL_OVERLAP`, …) and must NOT use this one. Also raised by `matTotalmass` when a measure's `logTotalmass` is `null` (uncertified — unknown, never the 0 log-mass default), by the two logweight-quadrature limits in `mat-density`, and by the `superpose`/`broadcast` guards that need a certified component mass to build sample weights. |
| `materialiser-shared.ts` mass helpers | `massOf(m)` / `addMass(a, b)` — the ONLY sanctioned way to read one measure's `logTotalmass` while deriving another's. `null` means UNCERTIFIED, and `null + x` is `x` in JavaScript, so a raw `+` silently invents a mass. `massOf` separates absent (0) from null (unknown); `addMass` keeps a sum unknown once any term is. A reader that needs a number for SAMPLING must refuse instead (`_superposeComponentWeights`, the broadcast cell-mass guard). |
| `normalize-mass.ts` | `totalMassExpr(measureIR)` builds symbolic mass expressions for supported measure algebra. Callable weights require integration. `assertFixedMassFallback` refuses unresolved parameter-dependent density normalizers after supported mass builders decline, raising the `ENGINE_LIMITATION` error (`limitations.ts`) — §06 defines the θ-dependent normalizer, so this is an unimplemented route, not an invalid model. Both density paths share this scope-aware guard. Fixed scalar leaf normalizers use the same deterministic quadrature in `mat-density` and `mcmc-density`; logweights use a finite scale before exponentiation. |
| `crn-normalize.ts` + `box-mass.ts` | Per-parameter finite-box normalizers, shared by sampling and both density routes. Supports exact moving windows, exponential-affine weights in log space, and tensor Gauss-Legendre integration after proving polynomial degree ≤9 per axis. At most three axes. Other latent weights, unrepresentable quadrature coordinates, and oversized expressions refuse before inference. Polynomial exactness is in real arithmetic; runtime nonfinite normalizers refuse. No sampled normalizing constant. |
| `leaf-params.ts` (~65) | `leafParamIRs(ir)` — binds a distribution leaf's call arguments to its DECLARED parameter names (§04 calling convention, §08 positional order): keyword by name, then alias, then positional by declared index, over the sampler REGISTRY's accepted set. ONE owner for the rule, shared by `mat-density.asScalarFactor` and `normalize-mass`; a mass recogniser that reads `kwargs` directly declines the positional spelling and silently routes that model elsewhere. Binding only — no folding, no point evaluation. |
| `generated-quantities.ts` | Project named numeric scalars and arrays through fitted inputs. Scratch opts into Boolean projections at a fixed draw boundary. Explicit record outputs of `kchain(P, K)` share conditional draws from the retained atoms of P. |
| `posterior-predictive.ts` | `conditionKernel` binds the fitted inputs in a local materialisation context. `buildPosteriorPredictive` matches replicated arrays to row-major observations and restores posterior weights. |
| `kernel-broadcast-axes.ts` (~75) | Pure §04 broadcast-axis resolver `resolveBroadcastAxes` (+ `coordToOffset`/`cellToCoord`) — ONE source of truth shared by the mat-broadcast executor and density's `walkBroadcast` (agree-by-construction axis alignment); sizes-only, dependency-free leaf. |
| `variants.ts` (~85) | Surface-syntax registry (spec §05): ONE canonical variant (`.flatppl`); `variantForPath` + `resolveVariant` (retired FlatPPY/FlatPPJ ids throw — forward-compat seam). |

Worker `sampleN` and `truncateSampleN` bind whole parameter atoms, including
vector and matrix values, through `value._sliceRow`. View materialization happens
once per parameter column; IID replicates share that atom's parameter values.

The batched scalar compiler also handles dot calls that forward each input
in order. Shaped and complex cells retain their ordinary broadcast semantics.
The numeric compiler fuses single-use pointwise bindings on the same grid,
including a final sum in index order. Shared arrays remain materialized.
When packing fixed arrays, it appends the inner cell rank to the outer
levels from `Value` so broadcasts pass whole vectors and matrix blocks.
Fixed selector arrays with proven bounds skip per-element checks in gathers
and scatters. All other selectors retain their runtime diagnostics.
Solves and inverses use triangular substitution for a whole Cholesky factor
or its transpose. Subviews and nonfinite computations use the ordinary solver.
Density broadcasts prepare shared scalar parameters within each evaluation.
Normal scores can share a scale across varying means. A sum of Normal scores
with fixed observations accumulates directly in row-major order, including
when the scale varies. If subtraction overflows, the registry scales both
operands separately.
Numeric Bernoulli and Binomial cells call the registry formulas directly
for valid parameters and finite observations. Other cells use the full
registry checks, including the infinite-observation rule.
Only fixed binomial counts and trial sizes allow reuse of the log coefficients.

Ordinary broadcasts and scans reuse the single-point compiler too. Plans follow
body-IR lifetime through weak caches. Each cell or scan step starts a new
generation, and each invocation clears cached values and environments, including
on error. Empty scans do not compile or evaluate their bodies.
Structural children re-enter through `__bodyEval`. Mutable higher-order loops
keep an interpreter boundary at entry. Scans install their own plan; `reduce`
and `filter` stay interpreted. None borrows an enclosing loop's memo.

**Local performance reuse.** `density.iidLeaf` batches direct scalar IID
density leaves, resolving parameters once per atom while preserving observation
sum order and consume/rest semantics. Composite footprints keep the general
walker. `matSuperpose` reuses caller-owned cumulative/index buffers within one
materialisation, without changing weights or RNG draws. Callable-head validation
deduplicates shared IR nodes within each query, never across binding edits.
Scalar composite IID leaves also avoid repeated suffix copies while retaining
the general per-observation walker. Composite kernel broadcasts reuse a private
per-atom environment, except when compiled memoization requires fresh per-cell
identity. Compiled callback broadcasts inherit their captured query environment
with private parameter slots; legacy density callbacks retain a visible-binding
snapshot. `evaluate.recordBodies` compiles record construction and field access
in reusable bodies, including scan steps; field access shares the interpreter's
value operation. Ordinary `ifelse` evaluates only the selected branch in the
interpreter and single-point compiler. Broadcast conditions select per element.
`aggregate.profileShape` reuses structural axis scans within a
compiled inference evaluator or synchronous batch/sweep, keyed by its fresh
`__aggregateShapeScope`. Runtime lengths still resolve at each invocation;
standalone evaluation and independent evaluators/batches/edits rescan structure.

`density.scalarJoint` compiles positional scalar-leaf joint arguments once per
IR and uses one private environment per atom. Conditional scores keep their
original addition order, memo generations advance per leaf, and cleanup runs
on errors too. Other joint shapes retain the general walker. This removes the
growing overlay and suffix copies from `markovchain` and `kscan` scoring.
Their sampler reuses stable step IR across transitions, including a kscan index
whose internal name excludes captured inputs, so batched compiler plans survive.

`density.scalarMixture` resolves component parameters and scalar weights once
per atom for selector-free mixtures of one scalar distribution family. Fixed
scalar expressions fold without a binding environment. Runtime values clear
after each call. An IID observation plate reuses the resolved components, while
a mixture of IID components retains one shared choice. Other shapes, callable
weights and mixed references retain the general walker.

`density.sharedParameters` uses each distribution's existing logpdf factory
once per atom for IID leaves and scalar mixture components. Families without a
factory and logarithmic tilt corrections retain their ordinary scorer. Normal
broadcast plates also share scalar or singleton scale terms while means vary.
No prepared parameter values survive a scoring call.

`density.fixedLikelihood` reduces scalar IID Normal, Gamma, Beta, small-count
Poisson, fixed-trial Binomial and Exponential likelihoods to sufficient statistics.
Rank-1 constructor broadcasts also reduce when all parameters are shared scalars,
singletons or fixed homogeneous vectors; fixed expressions and splat proofs cache
once, while runtime vectors retain ordinary scoring.
`buildLogPi` creates one private observation snapshot per scorer; summaries belong
only to its storage regions, including typed subviews. Public `logDensityN` keeps
caller observations live. Mixtures of IID components prepare the same region's
reducers once while retaining one shared component choice; each reducer receives
fresh parameters and preserves the fixed-trial check. Runtime parameters resolve
on every call, Gamma/Beta boundaries
and Poisson counts >=64 fall back, and logarithmic tilt scorers retain their own
formulas. Custom density pipeline stages receive a disposable copy with reductions
disabled, preserving hooks without exposing the retained snapshot.

Fixed Bernoulli, Binomial and Poisson vector plates can also group identical
predictor rows and observations. `fixed-predictor-rows.ts` proves row equality
through scalar broadcasts, fixed designs and fixed gather indices. Compact
rows use the original cell density with multiplicities, which preserves
normalizing constants and support limits. Live shapes and fixed references
are checked on each call. `BernoulliLogitGLM` uses the same fixed-design
proof and scores the grouped rows with its native logit formula.

`density.glmAggregateParameters` compiles indexed reductions in live coefficient
vectors for prepared single-point GLMs. Each score resolves fresh bindings and
clears the program memo when evaluation ends.

`density.binomialCoefficients` memoizes at most 1,024 resolved `(n, k)` pairs per
Binomial IR and coefficient formula. Scalar, broadcast, IID and mixture scoring
share the memo without retaining environments. Changed inputs miss the cache;
once full, new pairs compute without insertion. Logarithmic tilt coefficients retain
their existing formula separately, while parameter preparation still applies.

`mcmc.scalarEnv` shares the batch scorer's dependency check: when both density
terms reference only draws and fixed values, scalar scoring skips unused derived
bindings too. Composite priors and required derived values keep the full environment.
`derivedEvaluator` prepares the fixed inputs and ordered expressions once per
scorer. The prior transform resolves just the transitive inputs of each latent
after its parents have values.

**`EmpiricalMeasure` shape** (engine-concepts §2 universal value): `samples`
(per-atom scalar view) · optional `value` (shape-`[N,…dims]` batched Value) ·
`logWeights` (null ⇒ uniform) · `logTotalmass` (0 ⇒ probability) · `n_eff` ·
optional `fields` (record) / `elems` (tuple) / `dims`. Composite measures
recurse via `ctx.getMeasure(name)`; the CALLER memoises (the viewer's
`engine-facade.ts` `getMeasure` caches per name in the per-`Ctx` `measureCache`).

**Draw identity** (§04). Each product or IID occurrence of a reified law copies
its absorbed draws, including untyped lifted expressions. Dependence within one
law stays intact. Free constructor parameters stay in the parent context, even
when another component absorbs a draw with the same source name. Affine
lowerings retain their original constructor so copies preserve these scopes.

Reified callables replace boundary nodes before tracing ancestors. An explicit
boundary must replace every remaining elementof leaf; free draws must be cut
or absorbed by a law. Fixed ancestors remain available. Callables have fixed
phase, while applications can remain stochastic. lawof and kernelof accept
value nodes, including draws, rather than measure or kernel objects.

Products, solves and selectors can change rank. Inference defers an
unknown rank until the call supplies argument types. An unresolved selector
retains rank bounds so sums with no possible common shape fail early.
A callback keeps its
definition and module so the same checks apply through a function parameter.
A reification can reuse a binding's clean inferred type while each enclosing
boundary keeps its declared type. Specializations own their annotations.
The variate of a pushforward supplies the map's argument type. A likelihood
retains generic kernel bodies with its input list, so the fields of a point
or prior variate specialize each kernel by name. Errors specific to one
application refuse that use and its dependents. Other uses stay independent.

weighted, logweighted, pushfwd, filter, reduce, scan, markovchain and kscan
append one optional final parameter object to each callback invocation. It
remains whole, as does the variate: array coordinates never unpack implicitly.
Type inference specializes the callback in a temporary scope. Lift specializes
the surface callbacks before the existing evaluation, density and sampling
paths; collection operators also accept p in their evaluator frame. Annotated
pushfwd maps pass p to the forward map, inverse, and callable log-volume.
Sequence callbacks hold record parameters whole; they do not apply broadcast's
record-operand restriction to those parameters.

**Ragged-per-atom value (engine-concepts §2.3; `PoissonProcess`).** A
`PoissonProcess` atom is a variable-length point set, so the uniform `[N,…]`
Value doesn't hold; `ragged.ts` owns the flat-`data`+`offsets`+`kernelShape`
`VectorOfArrays` kind (representation + composition rationale: §2.3). JS-specific
realisation: an EmpiricalMeasure carries it as a `shape:'ragged'` variant —
`empirical.raggedMeasure` sets `.ragged`, aliases `.samples` to the pooled
points, `dims=kernelShape`, keeps the ragged value OUT of `.value` (disjoint
kinds). NB `raggedMeasure` sets no `n_eff`, and `empirical.measureAtomCount`
lacks a ragged branch — a weighted ragged measure is mis-counted (TODO).
Sampling/density (`matPoissonProcess`/`walkPoissonProcess`) + scope are in the
`mat-poisson.ts` table row + TODO §08.

**Deterministic-evaluation authority.** There is exactly ONE deterministic
evaluator: `sampler.evaluateExpr` / `evaluateExprN`. Everything routes through
it; `orchestrator.resolveIRToValue` is a thin adapter (static fast paths for
lit/neg/vector/record/ref, delegates everything else). **Invariant: do not grow
a parallel mini-interpreter** — when the evaluator misses an op, implement it in
`evaluateCall`, not in a caller. A fixed-phase binding that hits the residual
throw is surfaced loudly by `buildDerivations`' fixed-phase-dead-end diagnostic.

**Materialiser authority — one set of measure-op handlers (Smell A, engine-
concepts §7).** Measure-algebra ops have ONE realisation: the by-name
`KIND_HANDLERS`. The IR-direct walker `materialiseMeasureIR` (viewer
`materialiseConcreteMeasure` + `matClm` bodies) does NOT re-implement them — a
thin per-op bridge (`_bridgeDerivation` + `_bridgeToHandler`) installs an inline
sub-measure as a synthetic binding and DELEGATES to the canonical handler (the
former IR-direct `materialiseSelectIR` is **gone**). Stays IR-native (the by-name
handlers can't express these): the **dependent-threaded** joint/record walk and
the §21 generative / scalar pushforward, plus the iid-of-LEAF `sampleN repeat=k`
fast path. The full collapse `materialiseMeasure ≡ materialiseMeasureIR(expand
Measure)` is deferred (TODO "Smell A residue").

The bridge registers its root as well as its children, so normalization can
recover the complete mass expression at each captured parameter. Scalar
weighted callback densities reuse `normalize-mass.logTotalMassExpr`; affine
pushforwards preserve base mass. Scalar factors stay in log space, including
captured logweights. Sampling refuses a nonfinite pooled log mass.

For `logdensityof(L, point)` inside a kernel, `clm.nestedLikelihoodScore`
expands each likelihood term before substituting the caller’s fields by
public name. The sampler evaluates the resulting score at the current atom.
For a standalone score, `matLikelihoodAtPoint` checks the point’s dependencies.
Stochastic points use `matEvaluate` and inherit the draws’ weights. Fixed
points retain the normalizer handling in `mat-density.ts`.

Positive-count Poisson and NegativeBinomial restrictions to `interval(1, inf)`
use `log(1 - P(0))` from `normalize-mass`, evaluated with `expm1` for small
masses. Direct densities, likelihoods and pointwise callbacks share this rule
and reject nonfinite or zero normalization mass. Other discrete restrictions
retain their existing capability checks.

## Cross-file invariants

Numeric distribution entry points unwrap real rank-zero `Value` parameters
before calling scalar routines. Array and table parameters retain their shape.

Boundary inlining expands deterministic literal records and vectors through
their fields to the declared inputs. It preserves draw references and measure
constructors so shared stochastic identity survives density and profile lowering.
Completed acyclic value bindings share one expansion per boundary scope. Cyclic
expansions remain stack-dependent and are not cached.

The closure walk in `lift.ts` and the value expansion in `materialiser-shared.ts`
stop at each nested callable's own inputs (§04). The same binding can depend on
the caller outside a function and on its argument inside.

Selectors use the kernel's input bindings before renaming (§04). The density
walk selects the supplied branch per point, including in batches. A hidden
selector keeps its marginal weights even when another kernel takes a prior
field with that name. For a comparison with one private draw that does
not enter either branch, CLM computes the branch masses by finite enumeration
or by solving an affine comparison and evaluating the two half-line masses
with the same scalar interval rule as bin integration. For counts, the
original comparison decides the boundary atom because solving for the
cut can change rounding. An observed parent supplies its value directly.

Scans (§04 Reductions) type accumulator and input elements independently.
Intermediate states preserve records and vectors rather than coercing them to numbers.

These lists must agree across files; drift produces silent runtime failures.
The cleanly-checkable ones ARE enforced by `test/invariants.test.ts`
(distribution ↔ REGISTRY both ways, discrete flag, EVALUABLE_OPS ↔ ARITH_OPS,
BIN_OP_MAP/UN_OP_MAP signatures, REGISTRY params ↔ types kwargs, sampleable/
discrete ⊆ `builtins.DISTRIBUTIONS`, and — blocks 9a–9c — the classifier-kind →
materialiser `KIND_HANDLERS` coverage edge) — a failing test names the mirror to
update. The OTHER `MEASURE_OP_*` edges (`MEASURE_OP_CLASSIFIERS`, the measure
walker's `MEASURE_OP_WALKERS` in `sampler.ts`, density `OP_HANDLERS`) key by
OP-NAME not derivation kind, so a clean cross-table equivalence is false — those
stay watched by hand. The unified `ops.ts` declaration model (engine-concepts
§18) collapses much of this drift surface for declared ops.

### Adding a new built-in distribution (`Foo`)

| File | What to add |
|---|---|
| `builtins.ts` | `'Foo'` in `DISTRIBUTIONS` (+ keep `MEASURE_PRODUCING` in sync) |
| `types.ts` | `Foo: () => realDistKwargs({...})` in `SIGNATURE_FACTORIES` |
| `ir-shared.ts` | `'Foo'` in `SAMPLEABLE_DISTRIBUTIONS` (+ `DISCRETE_DISTRIBUTIONS` if discrete) |
| `sampler-registry.ts` | `Foo: {params, aliases, discrete, Ctor, randFn[, randNFn], logpdfFn[, logpdfOffset]}` in `REGISTRY` + stdlib `require`s (re-exported via `sampler.ts`) |
| `density-prims.ts` | per-kernel logpdf + `MV_DENSITY_FNS` entry (multivariate only) |
| `density.ts` | `OP_HANDLERS[Foo] = walkMultivariate` (multivariate only) |
| `materialiser.ts` | `KIND_HANDLERS[Foo] = matFoo` + handler (multivariate only) |
| `test/sampler.test.ts` & friends | regression tests |

The `types.ts` kwargs MUST equal the `sampler.REGISTRY[Foo].params` (and match
the spec) — `test/invariants.test.ts` enforces this, and blocks 9b/9c there
catch a classifier kind whose `KIND_HANDLERS` handler was forgotten (fails at
test time, not first materialisation). A *multivariate / array-atom* dist is
typed not with `realDistKwargs` (that's scalar `measure(REAL)`) but with a
measure-typed result over the atom's array/matrix domain — see the
`MvNormal`/`Dirichlet` factories in `SIGNATURE_FACTORIES` — so `%mass` + inner-arg
`%meta` ride. (Under the §22 doctrine a new multivariate dist preferably lands as
a lift-time lowering to its `pushfwd`-of-iid decomposition + one bijection-registry
entry, not a new `matFoo`.)

### Adding a new evaluable built-in function (`bar`)

| File | What to add |
|---|---|
| `builtins.ts` | `'bar'` in `BUILTIN_FUNCTIONS` |
| `types.ts` | signature in `SIGNATURE_FACTORIES` |
| `ir-shared.ts` | `'bar'` in `EVALUABLE_OPS` |
| `sampler.ts` | `bar` in `ARITH_OPS` (single-point) + `ARITH_OPS_N` (batched) if numeric |
| `test/sampler.test.ts` | regression |

`EVALUABLE_OPS` and `ARITH_OPS` must contain the same op names (enforced both
ways by `invariants.test.ts`, modulo documented `vector`/`cat` exemptions).

### Adding a new measure-algebra op (`baz`)

| File | What to add |
|---|---|
| `builtins.ts` | `'baz'` in `MEASURE_OPS`; possibly `MEASURE_PRODUCING` |
| `types.ts` | signature (+ `special: 'baz'` if structurally unusual) |
| `typeinfer.ts` | special-case handler in `inferCall` if `special` set |
| `lower.ts` | `'baz'` in `FIELD_FORMS` if it has ordered named entries |
| `derivations.ts` | `classifyBaz` + `MEASURE_OP_CLASSIFIERS` entry + `_expandByName` arm |
| `sampler.ts` | walker + `MEASURE_OP_WALKERS` (sampling — the in-module measure walker) |
| `density.ts` | walker + `OP_HANDLERS` (scoring) |
| `materialiser.ts` | handler + `KIND_HANDLERS` |
| `disintegrate.ts` | dispatch entry if it can appear in a joint-measure RHS |
| `test/measure-algebra.test.ts` + `closed-form-measure-algebra.test.ts` | regression |

### Catalog source-of-truth → mirror

| Catalog | Source of truth | Mirrored in |
|---|---|---|
| Built-in name set | `builtins.ALL_KNOWN` | lower's user-vs-builtin dispatch |
| Sampleable dists | `sampler.REGISTRY` + `mat*` handlers | `ir-shared.SAMPLEABLE_DISTRIBUTIONS` |
| Discrete dists | (subset) | `ir-shared.DISCRETE_DISTRIBUTIONS` |
| Evaluable fns | `sampler.ARITH_OPS`/`ARITH_OPS_N` | `ir-shared.EVALUABLE_OPS`, typeinfer handlers |
| Type signatures | `types.SIGNATURE_FACTORIES` | (only place) |
| Measure-producing ops | `builtins.MEASURE_PRODUCING` | `analyzer.isMeasureExpr`, `typeinfer.isMeasure` |
| Derivation kinds | `engine-types.d.ts` `Derivation` union (pinned by invariants 9a–9c) | `materialiser.KIND_HANDLERS`; classifier emissions; `expandMeasure`'s `_expandByName` subset. NB the `DerivationKind` string union is currently missing `poissonprocess` (TODO) |
| FlatPDL primitive surface | `density-prims.ts` | `sampler.ts` (`builtin_sample`); spec §07 |

## Engine-internal vs. spec FlatPIR

Engine extensions (allowed; not in the spec): `tuple_get` (multi-LHS
projection, in `SPECIAL_OPERATIONS`); `get_field` (from `obj.field` — the spec's
only access op is `get`; emitted so typeinfer dispatches on the literal name;
convertible back); `%mlhs:line:col` synthetic bindings (`%` can't collide with
user names; `synthetic: true`); `paramSources` on reified callables (Identifier
vs Placeholder boundary kwarg — feeds the §11 input-entry refs + viewer plot
ranges); `numType` on lit nodes (`1` integer vs `1.0` real);
`originLoc`/`originName` on LoweredBindings (diagnostics/DAG back-refs).

One deliberate divergence from the *syntactic image* of a source (still
valid spec FlatPIR):

- **`kernelof` never exists internally.** Both ingest points apply the
  §04 lowering rule `kernelof(x, kw) ≡ functionof(lawof(x), kw)` —
  `lower._lowerReification` for surface FlatPPL, `pir-sexpr`'s
  `readReificationTail` for `.flatpir` (rust-emitted FlatPIR contains
  `kernelof`). Consequence: JS-exported FlatPIR for a kernelof-authored
  source is the `functionof∘lawof` image. Preserving `kernelof` would
  touch every `op === 'functionof'` consumer for no engine benefit; a
  syntax-preserving round-tripping tool is flatppl-rust's role.

**Reified-body namespaces are spec-shaped** (spec §11): `%local` is the
placeholder namespace ONLY (`_x_`-class formals — lambda / fn-hole params
and identifier boundary kwargs that name no module node, which lower
treats as formals per the §04 lambda rule); body refs to identifier-form
boundary inputs that designate REAL nodes are plain `self`/module refs.
The cut lives in the entry list (`params`/`paramKwargs`/`paramSources`),
and the §04 input substitution is applied by boundary-aware consumers:
`ir-walk`'s `identifierBoundParams` + `walkIRScoped`/`mapIRScoped` give
collectors and rewriters nesting-aware shadowing (a body ref naming an
identifier-bound param is the callable's INPUT, not an outer-scope dep);
application/substitution sites accept the self-form param ref alongside
`%local` (the param list disambiguates from captures). The boundary-feed
nets back this end-to-end (audit §3 — a feed gap is loud, never a silent
re-materialisation of the like-named module binding): feeders declare
`ctx._boundaryNames`, and `collectRefArrays`/`prepareDensityRefs` THROW if
a declared boundary ref reaches getMeasure uncovered (Phase 4); on the
lowering itself, `clm.lowerMeasure` THROWS when a body self-ref is covered
by no declared input (the ⊆ invariant), and `clm.assertFedCoverage` —
called by `matScore` after its overlay merge, main-thread because the
worker cannot distinguish a shared ref from an unfed boundary — THROWS
when a declared boundary the body references has no fed column (Phase 6).
`pir-sexpr` consequently carries bodies VERBATIM (no serialization-
boundary namespace translation).

Callable self-containment inlines parametric vector values even while they
carry provisional tuple derivations before pruning. Stochastic tuples stay refs.

Positional `joint` components that materialise to records are merged at the
materialiser boundary, preserving each component's coupled atoms and weight
lineage. This includes conditional record components produced by `jointchain`.

## Phase analysis

Per spec §04: `'fixed'` / `'parametric'` / `'stochastic'` by ancestor
analysis (`analyzer.computePhases`, memoised + cycle-guarded). Standard rule:
max of deps' phases (`stochastic > parametric > fixed`). Special: `draw`
self → stochastic; `elementof` → parametric; `external` → fixed; `lawof`/`rand`
absorb stochasticity (via `absorbedPhaseOf`, collapsing stochastic to the
underlying phase — spec §sec:lawof; `rand(M, state)` owns the threaded draw); `functionof`/`kernelof`/`fn` → fixed
(per-call body phase via `computePhasesForScope` for DAG colouring).
Degenerate-Dirac sharpening: `draw(Dirac(value=e))` / `draw(lawof(e))` →
phase(e). Inline draws (`s = 2 * draw(m)`) caught by `rhsContainsInlineDraw`
(doesn't recurse into reification bodies — different scope).

## Fixed-phase values: `fixedValues` (demand-driven, `fixed-values.ts`)

Per spec §04, fixed-phase bindings are compile-time-determinate. Their value
resolution is **demand-driven** (engine-concepts §17.1): `buildDerivations`
returns `fixedValues` as a **`FixedValues`** instance (`fixed-values.ts`) — a
lazy, memoised, cycle-guarded resolver, NOT an eagerly-populated map. A binding's
value is computed only when first asked for, then cached. This matters whenever a
fixed value isn't a per-atom `Float64Array` slice: compile-time-known-length
numeric arrays (`rand(iid(Normal,10), rstate)` → length 10, not `N`),
records/tuples, opaque values (rngstate). The per-binding evaluation logic (walk
self-refs, recursing measure subtrees via `expandMeasure`; skip measure-typed
refs; resolve value-context refs via `this._resolve`; `evaluateExpr`,
catch→UNRESOLVED) is `FixedValues._compute` — moved verbatim from the former
eager `while (progress)` sweep.

MvNormal lowering exposes its synthesized Cholesky factor as a fixed value
when post-lift phase analysis proves the covariance fixed. Parameter-dependent
and locally scoped factors retain their inline evaluation.

**Map-compatible** (`.has`/`.get`/`.set` + iteration) so the ~100 consumers that
read it as a `Map` are untouched. `.has(name)`/`.get(name)` resolve on demand
(compute + cache). **iterate-forces-all**: `size`/`forEach`/`keys`/`values`/
`entries`/`[Symbol.iterator]` force-resolve every fixed-phase binding then
delegate to the cache (iteration means "all fixed values" — can't be lazy; keeps
test harnesses that mirror the old bulk push green). **No negative cache**: an
UNRESOLVED outcome (cycle / evaluator throw / unresolvable dep) is not remembered
— recomputed on next demand (preserves the old fixpoint's retry).

**Who demands (and the one bounded eager site).** `resolveConstant` pulls iid
counts and fixed truncation bounds during pass-2 classification (only their subgraphs). **Cascade-prune**
(`derivationRefsValid.resolvable`) answers by PHASE for derivation-having
bindings (no resolve — the laziness win for a never-displayed `B = expensive(A)`)
and only force-resolves an *underived* fixed binding to confirm it has a value
(faithful prune of a dead-end's dependents). The **fixed-phase dead-end
diagnostic** force-resolves underived fixed-phase non-object bindings — the one
intentional bounded eager site (a bare such binding is still resolved at build
time, same as before; full zero-eval needs a reachability gate — TODO §06).
Materialisation demands a fixed value via `collectRefArrays`/`prepareDensityRefs`
→ `pushFixedEnv` (per-materialisation, `setEnv merge:true`); the fixed-phase
short-circuit (`fixedPhaseStage`) synthesises the measure for a fixed-phase
target plotted directly.

**Viewer** (no longer bulk-pushes the map): per `rebuildDerivations` it sends one
`setEnv {merge:false}` carrying only `__moduleRegistry` — the stale-env RESET
(always fires). Each materialisation pushes its own fixed refs on demand;
`render-profile` pushes the profile body's fixed self-refs (`setEnv merge:true`)
before `profileN`. is-fixed-phase SIGNALS read `binding.phase === 'fixed'`
(`render-kernel`, `overrides`); `plot-plan` keeps `fixedValues.has` (value-
presence — distinguishes opaque rngstate). `collectRefArrays` drops fixed-phase
refs from refArrays (session env owns them); opaque values aren't plottable
(`buildPlotPlan` returns null for `rngstate`).

## Type inference details

Per spec §11. `typeinfer.ts` operates on a LoweredModule; mutates
`inferredType` + writes `meta.type`. Unresolved types remain partial; proven
errors produce `failed(reason)` and cascade via "failed never unifies."
Built-in signatures use type variables, freshly keyed per `signatureOf` call;
numeric inference defers unbound variables until call-site specialization.
Direct reification calls specialize their definition-time result with concrete
arguments. `min`/`max` retain integer results for integer inputs.
`minimum` and `maximum` retain integers on nonempty reductions, including
table columns and contracted axes. An empty reduction returns a real infinity.
When the reduction size is unknown, the result stays real to cover both cases. `cummin` and
`cummax` preserve the vector type even for empty inputs. Auto-splatting (a
single positional record arg whose fields ⊆ callee inputs) routes through the
kwarg path.

## Diagnostics

`{ severity: 'error'|'warning', message, loc: {start,end} }`
(0-based). Flow: tokenizer → parser → analyzer → typeinfer; `processSource`
concatenates. Analyzer pass 8 bins each diagnostic onto its binding
(`binding.diagnostics`) so the DAG view answers "does this binding have an
error?" without re-walking. Linked inference qualifies only diagnostic locations
with the binding name. Equal source positions in separate module instances
stay distinct without copying locations on every expression.

## Test layout

`packages/engine/test/` (~277 files): per-module unit tests; distributions
(`multivariate-distributions`, `multivariate-density`, `builtin-logdensityof`,
`builtin-sample-transport`, `hierarchical-multivariate-density`); measure
algebra (`measure-algebra`, `closed-form-measure-algebra`,
`broadcast-semantics`, `kernel-broadcast`, `jointchain-first-class`); type
inference (incl. `-conformance-property`); linear algebra; cross-cutting
(`invariants`, `equivalence`, `phases`, `spec-patterns`,
`spec-vec-of-vec-not-matrix`); `integration.test.ts` against `.flatppl`
fixtures copied from **flatppl-examples** into `test/fixtures/` (no auto-sync —
refresh copies when originals change). Run: `npm --workspace=@flatppl/engine run
test`.

## Where to look for X

| Concern | Start here |
|---|---|
| "Why is this name unknown?" | `builtins.ts`; `analyzer.ts` (undefined-name warning) |
| "Why does this expr have type X?" | `typeinfer.ts` (`inferCall`); `types.ts`; `fixed-eval.ts` (shape positions) |
| "What phase is this binding?" | `analyzer.ts` `computePhases` |
| "Why is the chain unsupported?" | `orchestrator.ts` `classifyForChain` |
| "Why no derivation for this binding?" | `derivations.ts` `buildDerivations` + classifiers |
| "Canonical measure IR for this binding?" | `derivations.ts` `expandMeasure(name, {derivations, bindings})` |
| "How is this distribution sampled?" | `sampler.ts` REGISTRY; multivariate: `materialiser.ts` `mat*` |
| "How is its density computed?" | `density.ts` `OP_HANDLERS`; `density-prims.ts` per-kernel math |
| "How is this measure-algebra op handled?" | `derivations.ts` classifier + `_expandByName`; `materialiser.KIND_HANDLERS`; `density.OP_HANDLERS`; `sampler.ts` `MEASURE_OP_WALKERS` (the measure walker) |
| "Why does the DAG render this way?" | `dag.ts` |
| "Why did disintegrate produce this Plan?" | `disintegrate.ts` (`disintegratePlan`) |
| "Why is the RNG result this number?" | `rng.ts` (Philox); `sampler.ts` PRNG adapter |
| "How are refs in a measure body resolved?" | `materialiser.ts` `prepareDensityRefs`; `sampler.ts` `evaluateExprN` |
| "Empirical measure / Value shape?" | `engine-types.d.ts`; engine-concepts §2 / §2.1–2.2 |

## Known issues and gaps

Full list + priorities in `flatppl-dev/TODO-flatppl-js.md` (the checkable source
of truth — no status duplication here). Shortlist: multi-file `load_module`
end-to-end LANDED (compile / typeinfer / materialise-via-linking + web & VS Code
host wiring + DAG navigation; see "Multi-file models" above) — `load_data`
end-to-end still pending; standard modules (registry + typeinfer/sampler dispatch
wired; three modules registered and essentially content-complete — polynomials /
particle-physics / ext-linear-algebra; semver / loose-compat matching + small
per-module tails pending); `PoissonProcess`
(ragged MVP landed — general intensity / d-dim points / per-atom-sampled shapes
are follow-ups); multivariate transports beyond
MvNormal (Dirichlet stick-breaking etc.); some newer stdlib fns still type as
`deferred()`; `packages/viewer/src/main.ts` (~72 KB) is the next decomposition
target (the monolithic `viewer.js` is now ~32 split modules).

## Measure-algebra scar zones

A 2026-06 conformance sweep found ~17 divergences in the measure algebra, all
one failure: the density path resolved a reified-kernel boundary by
re-materialising **the module binding of the same name** (`getMeasure(name)`)
instead of feeding it the atoms the spec lowering mandates. That coincidence held
only for the canonical `bayesupdate(L, lawof(draws))` idiom, which is what the
suite covered — green suite, wrong algebra off-idiom. The fix was structural, not
per-operator: `clm.ts` makes one lowering serve both walkers, so sampling ≡
density by construction (see the `clm.ts` module row). Every individual finding is
closed, with its commit, a code comment naming it, and a regression test; `git
log` is the record. What survives as standing knowledge:

- **Off-idiom shapes are where this class hides.** A prior that is not the law of
  the like-named draws, a free `elementof` boundary, a kernel parameter reached
  through a derived binding, a record-/multi-leaf variate, a reused named factor,
  a non-closed-form normalizer. `test/sampling-density-agreement.test.ts` keeps one
  fixture per shape and is the standing net: for a closed measure,
  `logdensityof(M, x)` must match the empirical log-density of `M`'s own sample
  histogram. Add a fixture there before trusting a new measure shape.
- **Each draw or product component uses a law independently.** Lifting copies
  the absorbed graph after applying kernel inputs. Inner laws stay shared
  as measures. A posterior uses a closed marginal when available and can
  keep the law's private ancestors as latent draws otherwise. `lawof((a = x, b = x))` preserves dependence
  within its argument. `test/joint-coordinate.test.ts` checks sample covariance;
  `test/joint-shared-ancestor-density.test.ts` checks analytic scores and refusals.
- **Conditional mixture masses stay in log space.** `normalize-mass.ts`
  recursively combines superposition log masses with `logsumexp`, so a finite
  common logweight cancels even when its exponential is not representable.
  `crn-normalize.ts` uses the same interval integrals for Uniform and Lebesgue
  bases, including log weights and fixed polynomials times an exponential
  of an affine function. A Normal cut uses log probabilities in the tails.
- **Posterior evidence is demand-driven.** Sampling follows aliases and
  normalization through `materialiser-shared.ts` with the selected sampler.
  Only an explicit mass or normalized density query needs the evidence.
  A normalizer inside a likelihood still depends on the parameter point.
- **Repeated draws share one parameter point.** `materialiser-shared.ts` repeats
  each parameter row, including its record fields, across its iid observations.
  `normalize-mass.ts` checks the weight on the support at the current point.
  Before drawing, `checkSamplingWeights` also looks for negative weights
  over a scalar parameter interval and the base interval. Kernel inputs
  use their actual prior fields. Scalar cuts, polynomial extrema and ray
  signs can expose invalid intervals missed by all draws. Inconclusive
  cases retain the point checks. Polynomial sign checks and quadrature
  keep computed endpoint expressions through cancellation. Decimal
  arithmetic preserves the exponents in products of roots. Reducing
  polynomial powers by the defining relation of each root distinguishes
  a true negative interval from a rounded endpoint.
  `leaf-mass-quad.ts` uses moments for low-degree polynomials and exponential
  tilts. It integrates fixed terms once and applies their coefficients at
  each point. For moving terms it splits the integral at the peak or
  transition. The integration coordinate follows the base law. Each
  transform maps the moving cut into that coordinate. For a remote
  logistic transition, `leafNormalization` removes the same log scale
  from the weight and its integral before rounding. Sampling and scoring
  share that pair. The unnormalized law keeps the full mass.
  Scalar quadrature locates cuts on the original weight. It evaluates
  differences within each panel using the point score's log expression.
  Finite halves retain the rounding residual of each quadrature node.
  Registry entries with `logpdfOffset` apply it after centring the variate
  or measuring its distance from a support boundary.
  Where the density and weight are finite at a cut, the integrator
  refines through the gap to a nearby pole before extrapolating.
  For a subnormal panel probability it scales the combined log density
  and log weight before exponentiation. The estimated peak sets the log
  scale even when it lies next to a cut. It replaces the panel centre
  only if both new halves retain a distinct interior point after rounding.
  When a finite panel cannot hold three ordered quartiles and the base
  density is flat within quadrature tolerance, integrate the translated
  log weight in units of the panel width and retain its log mass.
- **A bare stochastic weight (`weighted(theta, m)`) is NOT statically rejected, by
  decision.** A blanket reject is spec-illegal: §10's HEP example writes
  `weighted(mu_sig * efficiency, …)` with a stochastic factor, and the
  `normal-mixture` / `zero-inflated-binomial` fixtures rely on it. A correct check
  would have to be reification-scope-aware — whether the weight is stochastic *in
  the scope where the measure is reified*. Do not re-open without new evidence.
- **`pushfwd` onto a lower-dimensional manifold is an unruled spec question,** not
  an engine bug. The engine emits the ambient reading; the tangent-Gram (√n) and
  affine-scoped readings are defensible too.
  `flatppl-testsuite/src/flatppl_testsuite/sweep/space.py` holds the case out with
  all three numbers. It retires when `flatppl-design` §06 rules, not when an engine
  changes.

## Broadcast / aggregate dissolution (JS-engine specifics)

For broadcast scores, a kernel reifying a direct draw uses the same per-cell
measure walker as a measure-valued lambda. Lifted constructors keep the
kernel inputs symbolic until the walker binds each cell. A hidden draw
inside the reified law still requires marginalisation.

Kernel broadcasts traverse tables by row in sampling and density, preserving
vector fields and nested records. A sole table passed to a kernel that cannot
accept one positional input lowers to named column operands in `lift.ts`.

Zero-axis `locscale` broadcasts over a scalar-variate measure lower in lift to
the ordinary scalar affine `pushfwd`, retaining live scalar shift/scale inputs.
The measure operand is held constant (§04); a measure's variate axes never
become broadcast axes. Scalar shifts over non-scalar variates are diagnosed.
Collection shift/scale operands lower to a scalar measure callback. Both named
and synthesized `locscale` callbacks use the measure-algebra broadcast executor,
which binds each cell before constructing shared affine pushforward IR for
density and sampling. Each cell redraws its base; captured value draws stay shared.

Scalar affine broadcasts over numeric vector laws use the `diagonal_affine`
registry entry, with scalar or per-atom coefficients and no dense matrices.
The map stays outside the base law to preserve captured-node identity.
Counting-reference maps preserve point mass; their inverse candidates must
map back to the queried atom before the base mass is scored.
Continuous maps use the reference's free dimension, including the `n-1`
coordinates of simplex and zero-sum laws.

Cross-engine architecture in engine-concepts §20; JS notes here. The dissolver
runs in `buildDerivations` **immediately after `liftInlineSubexpressions`** (each
binding has cached lifted `.ir` + `inferredType`), rewriting `.ir` in place when
a dissolution applies; non-dissolvable broadcasts keep their IR and ride the
`_broadcastApply` cold path.

```
parse → analyze (incl. typeinfer) → lower → lift → DISSOLVE → derivations → materialiser
```

**Pattern + soundness.** Matches `broadcast(<head>, args…)` where `<head>` is an
inline `functionof` or a `self`-ref to one (Phase 4 inlining); `_substituteBody`
walks the body replacing `%local _argN_` refs with broadcast args. Each call
node must be in `DISSOLVE_AT_ANY_RANK_OPS` (value-ops handles elementwise at any
rank: add/sub/neg + declared fixed-rank linalg where `ops.dispatch`
auto-batches) or `DISSOLVE_SCALAR_ONLY_OPS` (mul/div/pow, scalar unaries,
comparisons, logic) AND all outer broadcast args scalar-typed. Outer args must
resolve to IDENTICAL inferred types + matching phase (the lazy `_resolveExprType`
handles binding refs + inline calls); mixed-shape / mixed-phase stay cold.
Iterates to a fixed point so `(a .* b) .+ c` dissolves end-to-end.

**Third gate: §07 collection-domain heads** (`collection-domain-heads.ts`). A
head whose §07 Domains cell admits only collections — the 53 in that table,
26 of which are in `DISSOLVE_AT_ANY_RANK_OPS` — dissolves only where
`_collectionHeadSlicesPerCell` proves the whole-value call applies it PER OUTER
SLICE. The proof is two facts about every argument: exactly ONE outer axis, and
a FLAT cell (`_flatArrayRank`) of exactly the op's `argRanks` entry, on a
`fixed-rank` declaration — the one shape `ops.dispatch` atom-batches and slices
per leading axis. It is deliberately NOT a nesting-depth sum: a sum cannot tell
"one loop axis over rank-k cells" from a genuine flat rank-(k+1) array, and the
second has SCALAR cells. That holds for `cross`/`self_outer`/`diagmat`/`det`/…
over a nested operand, and fails for a flat operand at any rank, for more than
one outer axis, for a nested cell (§03: not a matrix), for every undeclared head
(`cumsum`, `sum`, `diag`, `conv` — legacy whole-value `ARITH_OPS`) and for the
`rank-polymorphic` `transpose`/`adjoint`. So no wrapper is discarded even when
inference is bypassed or left `deferred` — the gate is independent of
`typeinfer.inferBroadcast`, not a duplicate of it. A collection-domain head
DEEPER in a compound body always refuses. Fusion (a) likewise refuses a
broadcast-over arg whose cell is itself an array, since `_wrapVectorLeaves`
would treat the emitted `get(arg, .atom)` as a finished scalar leaf.

**Shape-fold** (`_foldShapeCall`, engine-concepts §20.10): folds
`lengthof`/`sizeof`/`indicesof`/`indicesof0` into literal IR when the input shape
is statically known (cap 4096; `%dynamic` / `%local` refuse) — the prerequisite
for fusion (a). **Fusion (a)** (`_tryDissolveBroadcastReduction`):
`broadcast(<head>, args)` whose body is `R(<plain elementwise>)` for R ∈
{sum,mean,prod} → `aggregate(R, [.atom], <body>)` (conservative MVP gates).
**Nested aggregate fusion** preserves §04's lexical axis scopes. It lifts only
scalar inner sum/mean reductions with the same reducer, through multiplication
or unary +/- only. Inner axes must differ from outer output axes and every
sibling operand's axes, including outer reduction axes. Retained inner axes,
container construction, indexing, addition and nonlinear calls block lifting.
**Fusion (b)** (`_tryDissolveKernelBroadcast`): `broadcast(<user-kernel ref>,
args)` with body `functionof(lawof(<BuiltinDist>(kw)), …)` →
`broadcast(<BuiltinDist>, mapped_kwargs)`, letting `matKernelBroadcast` take its
per-atom path. Scalar constructors retain their callback when a parameter has
its own axes (such as Categorical's probability vector), or its expression is
not safe to evaluate over the whole broadcast array. Those callbacks reuse the
scalar measure executor and density walker, binding each row before evaluating
the constructor. **`propagateAxisStack`** annotates measure-op IR with outer-axis
`{source, size}` entries (iid / broadcast / kernel_broadcast / aggregate),
outer-to-inner; the atom axis is deliberately excluded (engine-internal). It is
**authoritative** (via `axis-stack.ts`) for the literal-size axes it records:
the matIid repeat axis and mat-broadcast's K trust it, the runtime shape-sniff
remaining only for symbolic ('%dynamic' / ref-name) sizes. It **descends into
kernel-broadcast bodies** (`_kernelBodyInnerStack`: kernel head ref → `functionof`
body → unwrap `lawof` → recurse), so a kernel-broadcast binding carries the full
parallel-axis ladder — `[kernel_broadcast K_outer, broadcast K_inner]` (nested)
or `[kernel_broadcast K, iid D]` (iid-composite) — the static K_inner the Phase 8
nested/joint/jointchain de-nesting folds consume (§22.4). Composites whose
variate shape isn't a single inner's (superpose / select / joint) carry no
stack by design.

**Runtime fast-path.** For broadcasts the dissolver leaves (or that the user
writes as `broadcasted(op)(args)`), `_maybeFastBroadcasted` recognises the
`broadcast(<scalar op>, args)` shape, coerces args to Values (incl. flat
all-scalar JS arrays), gates on the spec-§04 collection rule — same rank
among rank ≥ 1 inputs, per-axis sizes equal-or-1 — and dispatches through
value-ops' `*Elem` primitives (flat row-major or stride-0-strided for
singleton axes; no per-cell `evaluateExpr` reentry). The equal-or-1 rule has
ONE owner, `value-ops._broadcastOutShape`, shared by the gate and every
elementwise impl (binop factory, complex binop, ifelseElem, complexElem).
The cold path keeps what it alone can express: nested-vector (Ref-wrap)
args, outerRank-tagged vec-of-vec Values (per-cell sees the inner vector
WHOLE — the gate bails on `outerRank < rank` so §04 outer-axis semantics
can't be silently elementwise-dispatched), tables, multi-op bodies, and all
incompatible-shape diagnostics. Spec-`mul` matrix semantics are preserved —
the fast path intercepts only `broadcast(...)` IRs, not direct `mul(A,B)`.
**Constants stay rank-0** (`fixedValueToMeasure` carries the rank-0 Value at
`m.value`; the length-N `.samples` buffer is transitional for legacy consumers);
arithmetic broadcasts rank-0 × rank-N via stride-0 reads. The Klein-4 + struct
tags stay runtime-internal markers behind the IR contract (free transpose via
tag flip; structured-storage exploitation; op-boundary handoffs materialise to
contiguous form). Remaining phases + the cold-path audit are in the TODO.

### Direct weighted superposition

`ksuperpose(K, weights, parameters...)` uses ordinary broadcast outer axes,
including singleton expansion of weights. `broadcast-bind.ts` resolves mixed
positional/named parameter inputs; vector and matrix cells stay nested arrays.
`ksuperpose-expand.ts` lowers known shapes to ordinary weighted superpose
components, while `ksuperpose-runtime.ts` resolves fixed dynamic shapes at
build time and synthesizes the same derivations. Both preserve weight
expressions for evaluation at each parameter point. The existing superpose
paths own density, total mass and component sampling.
