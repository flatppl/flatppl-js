# AGENTS.md — orientation for AI coding agents

You're working in **`flatppl-js`**, the JavaScript reference implementation of
**FlatPPL** (the Flat Portable Probabilistic Language). This file is your
entry-point map. Keep it tight; depth lives in linked documents.

## Read the language spec first

Almost every non-trivial task in this repo requires the FlatPPL language
specification. **Read it before making semantic changes.** The spec lives in the
sibling repo **flatppl-design**; resolve in this order:

1. **A directory accessible in your current session** — your AI tool's
   mechanism for session-wide directory access (workspace folders,
   additional-directory grants, or equivalent). If `flatppl-design` is mounted,
   use it from there. The user often edits the spec alongside the engine, so a
   local copy may be ahead of the published version.
2. **Filesystem sibling** — `../flatppl-design/docs/` from this repo, when both
   are checked out under one parent.
3. **GitHub** — https://github.com/flatppl/flatppl-design — fetch read-only as a
   last resort.

The spec docs are numbered: start with `02-overview.md`, then dip into
`03-value-types.md`, `04-design.md`, `05-syntax.md`, `06-measure-algebra.md`,
`07-functions.md`, `08-distributions.md`, `11-flatpir.md`. For something specific,
the file numbers tell you where to go.

## Repo layout

This is an npm workspace monorepo with four packages:

```
flatppl-js/
├── AGENTS.md                            ← you are here
├── packages/
│   ├── engine/                          ← parser, analyzer, IR, orchestrator, sampler
│   │   ├── ARCHITECTURE.md              ← READ THIS before non-trivial engine work
│   │   └── *.ts                         ← ~65 top-level modules, ~60 KLOC
│   ├── viewer/                          ← browser-side DAG + plot + math rendering
│   │   └── src/                         ← ~30 TS modules, ~10 KLOC; panels.ts is the
│   │                                      graph/plots/math split rule, render-math.ts
│   │                                      + math-view.ts the math pane (fed by the
│   │                                      flatppl-rust wasm API's render_math)
│   ├── vscode-extension/                ← thin VS Code wrapper
│   │   ├── extension.ts                 ← extension host
│   │   ├── src/visualPanel.ts           ← webview panel singleton
│   │   ├── src/lspClient.ts             ← LSP language-client lifecycle (spawns the
│   │   │                                  bundled `flatppl-lsp` binary over stdio);
│   │   │                                  esbuild-bundled (inlines vscode-languageclient)
│   │   │                                  into src/lspClient.js
│   │   └── src/lspHelpers.ts            ← pure helpers: host→triple resolution, binary
│   │                                      resolution, catalogue reading, serial-queue /
│   │                                      debounce utilities; type-stripped to
│   │                                      src/lspHelpers.js; unit-tested directly
│   └── web/                             ← standalone gallery shell for static hosts
│       ├── src/                         ← page entry, app, resolver, router,
│       │                                  manifest loader, syntax highlighter, footer
│       ├── demo/                        ← in-package demo .flatppl programs
│       ├── build-site.mts               ← renders a deployment's site overlay (legal
│       │                                  notice etc. → dist/*.html + footer links;
│       │                                  FLATPPL_SITE_DIR; format in its header)
│       └── provision-wasm-api.mts       ← the flatppl-rust wasm API artifact (Convert
│                                          command + math pane), shared by the web and
│                                          extension builds
├── deploy/live.flatppl.org/site/        ← the public deploy's overlay content (legal
│                                          notice); deployment-specific, NOT package
│                                          content — pages.yml points the build at it
└── package.json                         ← workspace root
```

**Engine is the bulk of the work.** Sources are TypeScript throughout; `.js`
siblings of the extension sources are git-ignored build artifacts. Viewer is
~24 ES modules (`main.ts` is the orchestrating entry, ~1.6 KLOC) bundled to a
single IIFE at build time; vscode-extension is a thin wrapper around the
engine + viewer; web is a gallery shell built on top of viewer for non-VS-Code
hosts (GitHub Pages, docs sites, web app deploys). The viewer and web hosts
are independent surfaces —
viewer's `embed-test.html` is for embedding only the DAG/plot panes inside a
larger page; `packages/web` adds the file tree, source pane, hash routing, and
manifest-driven model discovery on top.

The viewer opens **Overview** for multiple sample fields, a distribution for
one field and **Scatter** for paired observations. Each plot opens in **Single**.
Overview checkboxes select the columns for **Marginals** and **Table**, and
the ordered pair for **Scatter**. **Swap X/Y** preserves per-quantity bounds.
Each Compare card selects a posterior from its saved source when several exist.
A branch keeps its source and inputs. Duplicate copies its settings without draws.
Source edits apply to that branch alone and clear its draws on success.
Sample pending runs one fit at a time. Each sampler keeps its parallel workers.
Open in editor creates an unsaved copy. Select all follows the quantity filter.
Compare shows every vector component. Auto takes the median across fits of
each weighted quantile (Q0.5, or Q0.25 and Q0.75 for Between). Each component
retains its own manual limits. Differences subtracts summaries for the chosen
pair using unrounded values, with probability changes in percentage points.
Map quantity defines a shared name, unit and FlatPPL expression per model ID.
Compare evaluates each expression on retained draws with the original weights.
It keeps the definitions in the comparison and in portable `view.mappings`.
Plots and Compare share distributions, statistics and draggable thresholds.
The regular views share quantiles and contour masses through
`plot-levels.ts`. `plot-axes.ts` maps display coordinates and keeps bounds in
model units. `prior-sampling.ts` isolates prior draws from importance
sampling and appends independent batches. **Prior predictive** and
**Posterior predictive** request replicated observations on demand.
Generated includes numeric arrays and explicit posterior kernel outputs.
Overview scales vector violin heights per component. Narrow violins use
separate labelled axes unless the user selects a shared scale or sets bounds.
Wide count vectors can start on a shared symmetric log scale. Single
offers both binned histograms and exact mass for dense integer data.

The viewer's **Intervals by index** mode overlays sampled and fixed vectors.
`render-record.ts` finds the available curves and resolves selected values lazily.
`render-intervals.ts` draws the curves on a shared one-based index axis.

## Engine pipeline (one-paragraph version)

`tokenizer → parser → analyzer → pir.lowerToModule → typeinfer → orchestrator
→ worker (sampler / density / empirical / histogram / rng)`. The engine's
`processSource(src)` runs tokenize → parse → analyze (lowering and type
inference run *inside* `analyze`) and returns
`{ ast, bindings, loweredModule, symbols, diagnostics, variant, bundle }`;
the orchestrator runs on demand, not in `processSource`. The worker runs in a
separate thread (Web Worker in browser, `worker_threads` in Node) and is
addressed via postMessage; `engine/index.ts` deliberately does **not** re-export
`sampler`/`worker` because they pull in ~1 MB of stdlib distribution code.

Full diagram, per-file responsibilities, IR shapes, and "where to look for X"
table: see [`packages/engine/ARCHITECTURE.md`](packages/engine/ARCHITECTURE.md).

## Critical conventions

These are the things that catch out first-time contributors. Read each one.

- **Read [`flatppl-dev/CONVENTIONS.md`](../flatppl-dev/CONVENTIONS.md)** —
  ecosystem-wide invariants and conventions every contributor should know
  (version state, examples-and-test-fixtures pattern, no-AI-model-identification
  policy). Resolves the same way as `flatppl-design`: workspace folder /
  filesystem sibling / GitHub. Apply unconditionally; the items below are
  flatppl-js-specific additions.

- **FlatPPL is a different language from JavaScript.** It uses JS/Python-compatible
  syntax for cheap parsing, but the semantics are entirely separate. Don't import
  JS reasoning for FlatPPL constructs (no mutation, no loops, no implicit
  elementwise ops, no truthiness coercion).

- **FlatPPL is 1-indexed; this engine stores 0-indexed.** The engine uses
  0-based JS internally for performance; translate at FlatPPL
  `get`/indexing/decomposition boundaries and at display labels (`obs[1]`,
  not `obs[0]`). Other engines (Julia, …) may store 1-indexed natively;
  the spec is 1-indexed regardless.

- **Idiomatic JavaScript (TypeScript-typed), prototype/closure-based.** The
  codebase is intentionally not class-OO. Type representations are
  `{kind, ...}` plain objects with a
  discriminator. State lives in closures or `Map`s, not class instances. Two
  classes exist (`FlatPPLPanel`, the VS Code panel singleton in
  `vscode-extension/src/visualPanel.ts`; `FixedValues`, the demand-driven
  fixed-value resolver in `engine/fixed-values.ts`); both are well-justified.
  Don't introduce more without a reason.

- **Generous code comments.** This codebase deliberately overrides the "minimal
  comments" default. Every non-trivial function has a JSDoc block citing the
  spec section it implements; module headers explain what the file does and does
  not do. When you add code, write comments that explain *why*, not *what* —
  future AI agents (and humans) will thank you.

- **Cross-file invariants: several catalogs must agree across files** (built-in
  name lists, sampleable distribution lists, evaluable op lists); drift produces
  silent runtime failures. The cleanly-checkable ones ARE enforced by
  `packages/engine/test/invariants.test.ts` — a failing test names the mirror
  catalog to update. The `MEASURE_OP_*` catalogs are intentionally hand-watched
  (no clean equivalence holds). See "Cross-file invariants" in
  `packages/engine/ARCHITECTURE.md` before adding distributions, built-in
  functions, or measure-algebra ops.

- **Vectors of vectors are NOT matrices (spec §03).** A bare nested
  literal `[[1, 2], [3, 4]]` is a vector-of-vectors, semantically
  distinct from a 2x2 matrix; only `rowstack(...)` (rows = inner
  vectors) or `colstack(...)` (columns = inner vectors) commits a
  layout interpretation. FlatPPL is row/column-major-agnostic — the
  engine uses flat row-major Float64Array storage as its INTERNAL
  convention (the ArrayOfSimilarArrays-style "vec-of-equal-sized-
  vecs backed by flat n-d storage", cf. Julia ArraysOfArrays.jl), but
  the SEMANTIC distinction is enforced end-to-end:
    - `value.ts` Values carry an optional `outerRank` tag; user
      nested literals get it set via `asValue`; matrix-input ops
      refuse it via `valueLib.requireMatrix(v, opName)`.
    - Typeinfer signature unification rejects vec-of-vec input to
      matrix-input ops; `argError` appends a `rowstack(...)` hint.
    - Aggregate body indexing `A[.i, .j]` stays SPEC-LEGAL on
      vec-of-vec (spec §04 sec:aggregate: `A[.i, .j] ≡ A[.i][.j]`);
      the runtime row-major convention makes the numerical result
      equivalent.
    - When you write a fixture or test that uses a matrix, wrap it
      with `rowstack(...)` explicitly. New fixtures that bypass this
      will fail at typeinfer with the §03 diagnostic.
    - See `test/spec-vec-of-vec-not-matrix.test.ts` for the 29
      pinned invariants.

- **Fixed-phase bindings flow through `fixedValues`, not refArrays.**
  `buildDerivations(...).fixedValues` is a demand-driven, memoised,
  cycle-guarded `FixedValues` resolver (`engine/fixed-values.ts`,
  Map-compatible) — a binding's value is computed on first demand, not
  eagerly. Materialisation pushes the fixed refs each evaluation needs to
  the worker session env via `pushFixedEnv` (per-materialisation `setEnv`
  merge, `materialiser-shared.ts`); evaluators layer session env underneath
  refArrays. When you touch the chain / derivation / refArrays machinery,
  remember that fixed-phase refs are env-resolved, not slice-indexed — see
  ARCHITECTURE.md's "Fixed-phase values: `fixedValues` (demand-driven,
  `fixed-values.ts`)" section.

- **Three bundle deployments.** The engine+viewer bundles are deployed in
  THREE places: `packages/viewer/vendor/` (standalone embed),
  `packages/vscode-extension/lib/` (extension webview), and
  `packages/web/dist/vendor/` (web gallery). Engine and viewer changes that
  affect runtime behaviour require rebuilding **all** of them — `npm run build`
  from the workspace root does that (workspace builds + `build:vendor`).
  `npm run build:vendor` alone only refreshes the extension's `lib/` (it is
  an alias for `npm run --workspace=packages/vscode-extension build:vendor`).
  Don't assume the user is testing one host — rebuild all.

  **The flatppl-rust wasm API rides along.** `flatppl_wasm_api.js` +
  `flatppl_wasm_api_bg.wasm` (crate `crates/wasm-api` in the sibling
  flatppl-rust: pyhf/HS3 → FlatPPL `convert`, and `render_math` behind the
  viewer's math pane) are provisioned into `packages/web/dist/vendor/` and
  `packages/vscode-extension/lib/` by the shared
  `packages/web/provision-wasm-api.mts`: a CI-staged `FLATPPL_WASM_DIR`, else
  a `wasm-pack` build from the sibling (`FLATPPL_RUST_DIR` overrides its
  location). Same no-magic stance as the LSP: the wasm toolchain is a build
  prerequisite, never installed by the build; `FLATPPL_CONVERT=off` drops the
  artifact deterministically (no Convert command, math pane reports itself
  unavailable). The hosts hand the viewer the glue URL as
  `__FLATPPL_CONFIG__.wasmApiUrl` (the web build writes it into
  `build-flags.js`, the webview only when the file exists); the viewer
  imports it lazily on the pane's first use. After a flatppl-rust change that
  touches `mathdoc`/`wasm-api`, rebuild both hosts.

  The math pane requests `document: true` from `render_math`. Rust supplies
  the same article and scoped CSS as its standalone HTML export, including
  data grids and the full notation legend. Binding metadata still drives
  focus and source navigation. Older artifacts retain the per-binding view.
  Math starts off beside Graph and Plots in both hosts.

  **The same artifact exports whole documents (`export_math`).** The
  gallery's source-file tools menu ("Export math as HTML / Markdown /
  LaTeX / Typst", `app.ts` `toolsForFile`) saves `<stem>.<ext>` into the
  user area (`file-types.mts` `DOCUMENT_EXTENSIONS`; the HTML gets a
  sandboxed-iframe surface, the two sources a compile hint); the VS Code
  commands "FlatPPL: Export math as HTML / LaTeX / Typst" write beside the
  source and open the result, running the wasm IN THE EXTENSION HOST from
  `lib/flatppl_wasm_api.cjs` (build-vendor's CommonJS wrap of the glue) —
  no webview file plumbing. The format catalogue, the request and the
  file-name rule live once, in `viewer/src/math-view.ts` (exposed as
  `FlatPPLViewer.mathExport` for the gallery and bundled to
  `lib/math-view.cjs` for the extension's `src/mathExport.ts`).

  **LSP provisioning (`build-vendor.mts`).** As part of `build:vendor`,
  `packages/vscode-extension/build-vendor.mts` puts a `flatppl-lsp` binary into
  `packages/vscode-extension/bin/`, choosing a source by precedence (decision
  logic in the pure module `build-lsp-source.mts`): (1) `FLATPPL_LSP_BIN_DIR` —
  copy every `flatppl-lsp-*` found there (CI stages the five per-target binaries
  this way); (2) `FLATPPL_LSP_LOCAL=/path/to/flatppl-lsp` — copy that prebuilt
  host binary; (3) a sibling `flatppl-rust` checkout (`FLATPPL_RUST_DIR`, else
  `../../../flatppl-rust`) — `cargo build --release -p flatppl-lsp`; (4) no
  sibling but `cargo` on PATH — shallow-clone `flatppl-rust@main` to a temp dir,
  build, copy the host binary, delete the clone. There is **no
  prebuilt-download fallback** — `cargo` is a REQUIRED part of the build
  toolchain; without it (and with no staged/local prebuilt) the route is `none`
  and the build errors out actionably. Routes 2–4 produce the host triple only;
  CI (route 1) bundles all five into one universal vsix. The binary is copied
  *into* `bin/`, so the vsix is self-contained — the sibling/clone may be
  deleted afterward.

- **Webview escape traps in `vscode-extension/src/visualPanel.ts`.** The
  webview HTML lives inside the outer template literal returned by
  `_getHtml()`. The bulk of inline JS is now gone (viewer loaded as a
  separate script), but `${nonce}` / `${...Uri}` interpolations and any
  small inline content remain at risk. Two specific failure modes:

  1. **Backticks anywhere inside the template literal.** A JSDoc-style
     reference like `` `prior2` `` closes the outer template literal
     mid-document. Use apostrophes or plain text in any prose inside
     `_getHtml`'s template.
  2. **Backslash escapes in inner string literals** (if you ever add
     inline JS back). `essLabel.title = 'foo\nbar';` looks like a
     string with `\n`, but the outer template literal interprets `\n`
     as a real newline first, leaving an unterminated string in the
     rendered HTML. Write `\\n` in source for a literal `\n` in the
     rendered JS, or avoid multi-line strings entirely.

  **Detection:** `npm run --workspace=packages/vscode-extension typecheck`
  (tsc) catches case (1) on the `.ts` source, as does
  `node --check src/visualPanel.js` on the transpiled artifact after a
  `build:vendor` (`node --check` does not accept `.ts` directly). Neither
  catches case (2) — that breakage manifests only in the rendered HTML the
  webview iframe parses.

  Failure signature is webviews that go silently empty with
  `Uncaught SyntaxError: Invalid or unexpected token` in the iframe,
  with line numbers pointing at innocuous-looking comment lines. Easy
  to lose hours debugging — beware.

- **Test fixtures are at `packages/engine/test/fixtures/`.** Per the
  examples-and-test-fixtures convention in `flatppl-dev/CONVENTIONS.md`,
  fixtures here are *copies* of the upstream `.flatppl` files in the
  sibling `flatppl-examples` repo. When upstream changes, refresh the
  copy and mention the upstream commit in the engine commit message.

- **One commit per significant step.** The user prefers focused per-topic commits
  as steps finish (matching the existing git history). Don't accumulate multiple
  themes into one big commit. Don't commit unless the user asks.

## Build and test

```sh
# from repo root
npm install                          # first time only

npm test                             # run all workspace test suites
                                     # (~190 test files, all under
                                     #  packages/engine/test/)

# rebuild ALL deployed bundles after engine or viewer changes:
npm run build                        # viewer vendor/ + web dist/ + extension lib/

# narrower rebuilds when only one host matters:
npm run --workspace=packages/viewer build   # packages/viewer/vendor/
npm run --workspace=packages/web build      # packages/web/dist/
npm run build:vendor                        # extension lib/ ONLY
npm run watch:vendor                        # extension lib/ watch mode

# run a single test file:
node --test packages/engine/test/orchestrator.test.ts
```

CI on this repo is GitHub Actions; see `.github/workflows/`.

The user runs the VS Code extension via the standard "Launch Extension" debug
profile or by installing the built `.vsix`. The viewer can also be served
standalone (`npm run --workspace=packages/viewer serve` → http://localhost:8000/),
and the web gallery host has its own dev server
(`npm run --workspace=packages/web build && npm run --workspace=packages/web serve`
→ http://localhost:8001/). The two web servers target different concerns —
viewer is the DAG/plot viewer in isolation; `packages/web` is the full
gallery shell with file search, source editing, and source ↔ DAG navigation.
`web/src/layout.ts` owns independent Files visibility and Source/Visualization
toggles that always retain at least one content pane. At 900px, Files uses a drawer
and two visible content panes stack vertically. `app.ts` retains per-file drafts
until explicit Save or Discard. `user-store.ts` keeps failed saves distinct from
durable entries for Retry, Revert, and unload warnings. `formula.ts` previews local
tables from Files, uploads or pasted text in Playground and Desktop. The Files
picker reads the selected path through the resolver with current drafts.
The Rust Wasm API selects training rows and generates the model, prepared data
and recipe. Each save uses a new local folder.
`viewer/src/inspect.ts` opens the current model or a frozen Compare branch.
`engine/inspection.ts` runs its score query on a disposable worker. It keeps
the original draws and weights separate from the reference point. Inspect
shares the prior controls with Plots and uses its own sampling cache.
A manual value, point or posterior summary chosen for one coordinate
stays fixed during a profile. Joint MLE and MAP fits run on request.
The Rust query supplies the exact terms before sufficient-statistic optimization.
Only the Inspect worker stops when its automatic scan exceeds the time budget.
Profile fits and importance estimates require explicit actions.
`viewer/src/inspect-change.ts` edits a copy and appends the checked source
and inputs through Compare's existing branch loader.
`web/src/analysis.ts` handles `.flatpplrun.zip` exchange
with `flatppl.runs`. Both hosts use `viewer/src/run-folder.ts` to collect
inputs and original draw columns. The model ID determines the archive paths.
Portable analyses, saved notebooks and CLI caches use the compressed
SafeTensors blocks in `web/src/notebook/draw-tensors.ts`. Preserve the
last draw axis and keep the version 1 Arrow reader. Desktop run folders
still use `draws.arrow`. Opening a prior setup waits for Sample.
Only Desktop run folders use `state.json`.
The notebook's File → Attach run and `flatpplnb --attach` share the
posterior, input and shape checks in `web/src/notebook/files.ts`. Attached
draws keep the producer's settings separately from the notebook recipe.
`build-files.mts` publishes the ordered
`flatppl-examples/collections.json` roots and their support assets. `app.ts`
indexes the manifest once for nested folders, persistent expansion, and global
search. Restart the build after changing sibling collections. CI deploys
`packages/web/dist/` to GitHub Pages on push to main (see
`.github/workflows/pages.yml` — needs the one-time repo setting Pages →
Source: GitHub Actions before its first run takes effect).

## Known issues

A point-in-time architectural review (May 2026) flagged a number of bugs and
gaps. Most of the small consistency bugs have since been fixed; the remaining
items below are larger structural work or open feature gaps.

- **Type signatures cover ~185 ops** (`types.ts` `SIGNATURE_FACTORIES`), plus
  typeinfer special-case handlers — the array-construction shape rules
  (`fill`/`zeros`/`ones`/`eye`/`cartpow`/`cartprod`/`stdsimplex`) have landed.
  Still falling through to `deferred()` silently: the multivariate
  distributions (`MvNormal`, `Wishart`, `Dirichlet`, `Multinomial`, …) and a
  handful of measure-algebra / structural ops (`kernelof`, `disintegrate`,
  `restrict`, `relabel`, …). If you add a new distribution or built-in, also
  add its signature in `types.ts`.
  The signature slot and the `%mass` slot (`typeinfer.ts` `fillMasses`) are
  separate and this list is only about the former; the four ops above are
  NOT one group at the mass layer — each was measured per op with a
  WELL-FORMED call (a malformed call's own argument error, or a destructure
  that silently drops one of `disintegrate`'s two return values, gives
  `kind: 'deferred'` for a reason that has nothing to do with the op's real
  classification — that trap caught `restrict` once already in an earlier
  draft of this clause). `MvNormal`, `Wishart`, `Dirichlet`, and `Multinomial`
  now carry `mass = %normalized` — they were fixed at the mass layer without
  gaining a `types.ts` signature, so they still belong in the list above.
  `kernelof` is the one op here whose overall type genuinely never reaches
  `kind: 'measure'`: it types as `kind: 'kernel'` with
  `result.mass = %normalized`, and the `lawof`/draw gate short-circuits on
  kind (a kernel is not a measure), not on a missing type. `relabel` DOES
  reach `kind: 'measure'`; over a named base it has no mass rule of its own,
  so it carries `mass = %deferred` and passes the `lawof`/draw gate for the
  ordinary mass-layer reason (§11: "not yet inferred" is not a proven
  non-probability measure). `restrict`, called well-formed
  (`restrict(jj, record(a = 0.5))`, zero own diagnostics), also reaches
  `kind: 'measure'` and carries `mass = %unknown` — both gates REFUSE it at
  the mass layer ("total mass is %unknown"), which is neither "fully
  deferred" nor a passing case. `disintegrate`, called well-formed (a
  TWO-VALUE destructure, `fk, pr = disintegrate(target, joint_model)`), gives
  a `kind: 'kernel'` forward half and a `kind: 'measure'` prior half whose
  mass is computed by the ordinary joint/record composition rule — e.g.
  `%normalized` when every underlying stochastic node is — not universally
  `%deferred`. A single-target destructure (`m = disintegrate(...)`, silently
  discarding the forward kernel) is what produces `kind: 'deferred'` with
  zero diagnostics; that is the malformed-call artifact, not `disintegrate`'s
  own classification.
- **`orchestrator.ts` was split** into five facade modules (`ir-shared`,
  `lift`, `derivations`, `signatures`, `profile-plan`); the core is now a
  thin facade (~550 lines). See the "Module map" in `ARCHITECTURE.md` for
  what lives where and the one-way dependency order. **The viewer
  decomposition landed** — `viewer/src/` is ~24 modules; the largest
  remaining file is `main.ts` (~1 600 lines), the next decomposition target.
- **The planning document `flatppl-dev/TODO-flatppl-js.md`** (in the
  sibling `flatppl-dev` repo, resolved the same way as `flatppl-design`)
  tracks the remaining work toward complete spec coverage. `flatppl-dev`
  is the cross-repo development infrastructure for the FlatPPL ecosystem
  — TODO files today, and any future shared AI context, working
  agreements, or engineering meta-docs as the ecosystem grows. **Check
  it before starting feature work** — the TODO file lists what's open,
  what's in progress, and what's blocked. Workflow conventions live in
  `flatppl-dev/AGENTS.md`; in short:
    - Pull `flatppl-dev` at session start.
    - Mark items `[in-progress: <handle>]` when you start them so others
      don't pick them up too.
    - Remove or check off items when you commit the engine change that
      closes them; commit the TODO update either in the same session or
      as a separate commit in `flatppl-dev`.

If you spot a new bug or gap during a task, surface it in the commit message
or, when it's larger than a one-liner, add it to `TODO-flatppl-js.md`.

**The orientation docs are living documents.** When you make a non-trivial
change — new feature, new invariant, fixing one of the known issues, a
structural refactor — update the affected sections of `AGENTS.md` and/or
`packages/engine/ARCHITECTURE.md` in the same or a follow-up commit. Stale
orientation docs teach future cold-session AI agents to expect things that
aren't there.

## Style and process

- **Don't fix things you weren't asked to fix.** Drive-by fixes break focused
  commits and complicate review. If you spot a related bug, mention it; don't
  silently include it.
- **Don't run destructive git commands without asking.** No force-push, no
  `--no-verify`, no `git reset --hard` unless the user explicitly approves.
- **Don't commit unless asked.** When asked, follow the commit conventions in
  this repo's history (one topic per commit; descriptive subject; reference
  the spec section if relevant).
- **Trust but verify the spec.** The spec is the source of truth for
  semantics; the engine is one implementation among several planned across
  language ecosystems (Rust, Julia, Python, …). When you find an
  engine/spec mismatch, the engine is usually the side that's wrong.
- **Per-file headers are the intended primary documentation.** Read them. They
  explain *why* each file exists, what it does NOT do, and how it relates to
  neighbours. After reading the spec, the per-file headers are the next layer
  of context.
