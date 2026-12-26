# `@flatppl/web`

Standalone web host for the FlatPPL viewer.

Use **Find models** or **Ctrl/Cmd+K** to search model names and paths. All
example models appear together under **Examples**. The welcome action opens
linear regression. On phones and narrow
windows, **Files** opens a drawer and **Source** / **Visualization** switch
the main pane. Wide windows also offer **Split**. Drag a divider or focus it
and use the arrow keys.

Edits stay in this tab when you switch files. **Save** stores a copy in this
browser. **Export** downloads the current source, including unsaved edits.
If saving fails, the draft stays in memory with **Retry** and **Download**
actions. Unsaved drafts do not survive closing or reloading the tab.

Use **ƒx** in **Files** to create a model from a formula. **Choose from Files**
uses an example or one of your files, including unsaved edits. You can also
upload CSV, TSV, WSV, JSON, JSON Lines or Arrow IPC, or paste a table.
For JSON, try `statistics/data/schools.json`, which has one array per column.
Check the names and types, then enter a formula such as `estimate ~ standard_error`.
The preview shows the API defaults and any rows that need your approval to omit.

Each generation saves `model.flatppl`, `data.json` and `recipe.json` in a new
folder. Open the recipe and choose a table to generate another model. The
prepared data and recipe can contain private values. Check them before sharing.

**Share** creates a link and, when it fits, a downloadable QR code. Built-in
examples and matching local copies use readable `#/files/examples/model.flatppl`
links. After a change to the model or any input, the link includes the source,
imports, and data in the URL fragment. The playground never uploads these files
or stores shares on a server.

Choose **Convert HS³ or pyhf…** to convert a local JSON file directly. You can
also paste a workspace into a new file and choose **Tools → Convert to FlatPPL**.
Conversion runs in the browser. The editor displays large JSON files as plain text.

HS³ 0.3 opens as a workspace. **Save** keeps `main.flatppl`, its observations
in `data/` and any HistFactory templates in `templates/` (JSON or Safetensors).

Open a `.flatppl.zip` through **Upload** or drag it into **Files**. It opens as an
unsaved preview. **Save** keeps the whole bundle under one browser folder. An
identical saved bundle is reused. **Tools → Download bundle** includes imports,
data, and current edits. Use a ZIP when a link or QR code is too large. See
[bundle format and limits](bundles.md).

**Save** an edited example to keep its imports and data in the browser.
Right-click a file or folder to duplicate it with its current edits.
**Duplicate folder** includes files hidden by search. **Download folder**
exports a ZIP. Use **Copy relative path** for a reference from the open model.

Right-click a local folder to create a file or subfolder. Press F2 to rename
a file or folder. Renaming updates the corresponding `load_module` and
`load_data` paths within the copy. **Delete file** leaves other files in place.
**Delete folder** includes all its contents, even when search hides some files.
Press Delete or Command–Delete to remove the focused local file or folder.

Use the arrow keys to browse files and folders. Press Enter to open a file.
The buttons beside search reveal the active file and collapse all folders.
Hover over **Export math** or press the right arrow to choose HTML, Markdown,
LaTeX, or Typst.

The **Graph**, **Plots**, and **Math** toggles choose visible panels. A lone panel
fills the Visualization pane. **Fit** fits the graph without enlarging small
graphs beyond normal scale. Theme changes update existing charts without
drawing new samples.

The row below the panels shows the selection. **Details** reveals clipped
text, the inferred type and available help. **Spec** opens the reference.

Plots select the first four variables by default. Use **Variates** to select
any number. Correlation grids shrink to fit the plot pane, with compact axes.
If content overflows, drag with the mouse to pan, or use touch scrolling and
the scrollbars.

## Embed the playground

Open a model in the [playground](https://live.flatppl.org/). Choose **Share → Embed**.
Select the view, theme, title and height. Check the preview and included files.
Choose **Copy embed** and paste the HTML into the article.

This example lets readers edit the regression notebook. The second link works on sites that strip iframes.

```html
<iframe
  title="Bayesian linear regression"
  src="https://live.flatppl.org/?embed=notebook&amp;edit=1#/files/demo/regression-notebook.flatppl?target=Pi_post"
  width="100%" height="600" loading="lazy">
</iframe>
<a href="https://live.flatppl.org/#/files/demo/regression-notebook.flatppl?target=Pi_post">
  Open the regression model in FlatPPL
</a>
```

| Option | Effect |
| --- | --- |
| `embed=notebook` or `embed=source` | Show the equations or the source editor. |
| `embed=math`, `embed=graph` or `embed=plots` | Show one viewer panel. Plots lets readers choose a quantity. |
| `embed=split` | Show Source beside Plots. Choose `panel=math` or `panel=graph` for another panel. Narrow frames use tabs. |
| `embed=full` | Include the model files, editor, notebook and viewer. |
| `edit=1` | Allow edits in an editor when the deployment permits them. The default is read-only. |
| `theme=auto`, `light` or `dark` | Follow the system theme by default or choose a fixed theme. |

Keep the display options before `#`. For a shared bundle, use the complete
`#share=…` fragment from **Share**. For example, edit the regression data and
copy the new embed. The HTML now contains the model, imports and data.
**Readers can copy every included file, even in read-only mode.**

Shared bundles show the source first. Select **Run preview** to resolve imports
and open the chosen view. Posterior sampling still requires **Sample**.
Each frame keeps its edits in memory. Reloading restores the original example.
**Open in Playground** transfers the current model, inputs and selected binding to
a new tab. Draws and plot settings stay in the frame.

## Scratch expressions

Open **Scratch** beside the draws in **Plots** or **Notebook**. Use **Insert…**
to choose a name. Enter a FlatPPL expression and press **Enter**.
Each pane evaluates the expression on its own draws and preserves their weights.
Scratch never starts a sampler.

For example, sample `Pi_post` in `hierarchical-logistic.flatppl`. Try
`p[5] > 0.8` for the estimated probability or `a[1] - a[3]` for the
distribution of the difference. Use **Add to model…** to keep an expression
as a named binding. Expressions that need a temporary draw name stay in Scratch.

## Notebook files

In **Notebook**, use **+ Cell** to add FlatPPL code, Markdown, Typst,
plots or tables. **File → Arrange cells…** changes the reading order
without reordering the model source.

For example, open `hierarchical-logistic.flatppl` and try these steps.

1. Add a FlatPPL code cell with `contrast = a[1] - a[3]`.
2. Sample `Pi_post` and select `contrast` under **Generated quantities**.
3. Add a plot and a table for `contrast` from the same run. Both use the
   same draws. Select **Beside previous view** to show them side by side.
4. Add a Markdown or Typst cell with
   `For {{G}} groups the mean contrast is {{Pi_post.contrast.mean}}.`
   References update with the values. You can also use `sd`, `median` or a
   percentile such as `q95`. Unavailable values appear as `[missing]`.

To try another prior, choose **+ Cell → Variant…**, name it `narrow`,
then click the equation for `b` and enter `b ~ Normal(0.0, 0.1)`. This
change applies only to `narrow`. Switch back to `baseline` to see the
original draws. Added cells and variants stay in the notebook.
Refer to a variant run by name, as in `{{narrow/Pi_post.contrast.mean}}`.

The tab keeps notebook drafts when you switch files. After adding cells
or configuring a run, press **Ctrl+S** or **⌘S** in Notebook to choose a
download format. Saving in Source saves the model file alone. Rename
is unavailable when it cannot update all notebook references.

For a top-level input such as `reading = external(reals)`, choose **Inputs**.
Enter a JSON value or load a JSON object such as `{"reading":8}`. Inputs
apply across variants. Select **Save as default in this notebook** to
include them when saving. Changing a value never starts a sampler.

Use **File → Attach run…** to select a `.flatpplrun` from the
[notebook CLI](../notebook/README.md#attach-a-run) or a single posterior
with draws from **Analysis**. The posterior and its inputs must match
the active variant. The notebook keeps your sampler controls, replaces
the displayed draws and computes generated quantities on those rows.
Choose **Save with results** to keep them in the notebook ZIP.

| File action | Contents |
|---|---|
| Save notebook | One JSON `.flatnb` with the model, cells, layout, variants and run settings |
| Save linked notebook | A `.flatnb` that uses a separate `.flatppl` with the same base name |
| Save with results | A `.flatnb.zip` with the notebook, model, imports, data and saved posterior draws in compressed SafeTensors blocks |

Use **File → Open notebook…** or drop the file on **Files**. Select a
linked notebook and its model together. Use a ZIP for models that load
other files. The playground opens an unsaved copy without sampling.
Editing a generated quantity recomputes it on the existing draws.
Changing the posterior marks its results stale. Sample again before
including those results in a ZIP. A saved run from another numerical
build or runtime keeps its original provenance and shows a warning.
You can also [check, run and export notebooks from the command line](../notebook/README.md).

## Portable analyses

Open a `.flatpplrun` or `.flatpplrun.zip` with **Analysis → Open analysis…** or drop it on
**Files**. A single fit opens in Plots. Use **Inspect** to examine the saved
draws. A comparison opens with its own quantities, quantiles and cutoffs.
**Add analyses to Compare…** keeps the current branches.

To try a second sampler, choose **Add to compare** on the open posterior.
Open **Compare** and choose **… → Duplicate** on the branch. Choose a sampler
on the new branch and click **Sample**. The first fit keeps its original draws.
Choose **Analysis → Download comparison with draws** to save both.
Pending branches keep their setup. Opening a saved prior keeps its draws.
For a prior setup, press **Sample** to draw with the saved settings.

**Download setup without draws** omits the results. Both downloads include
the source, imports, data and supplied supporting files. Check them before sharing.
The ZIP records results and optional provenance. A new fit can differ even with
the same seed. The browser
reads the ZIP locally and decompresses draw blocks as needed.
Earlier Arrow runs and notebooks still open.
Keep the ZIP to reopen the analysis after closing or reloading the tab.

See [analysis files and limits](bundles.md#portable-analyses).

## Inspect a quantity

Choose **Inspect** in the viewer, on a single plot or from a Compare branch.
Each draw supplies a complete parameter set. Inspect starts with the
draw nearest the selected quantity's weighted median. Change the draw
number or click the strip to update every value marked **Draw**.
The strip shows the original sample, including its weights.

With no fit or starting point, Inspect tries 48 seeded draws from a proper
prior. **Continue** resumes work beyond the automatic time limit.
Set **Draws** and choose a seed under **Prior**. **Sample** replaces the
prior draws. **+ Add** extends them. **Sample posterior** opens the
sampler in Plots or Compare. Return to Inspect to use the retained draws.

Choose a model preset under **Reference**, enter values by hand or use
**Fit MLE** or **Fit MAP**. Both fits optimise the whole model. Select a
fit beside one parameter to use only that estimate. **Save point** keeps
a copy in the current model's reference list for this session.

For example, select `alpha` and set `beta` to **Posterior Q0.75**.
The scan varies `alpha` while `beta` stays at its posterior upper quartile.
**Run profile** refits the remaining free parameters at each grid point.
Manual values and chosen summaries stay fixed. Gaps mark failed fits.

The curves show changes in log density from the reference. **Grid points**
sets the resolution. The grid includes the reference when it falls inside
the range. Select an input to vary for a generated quantity. On a monotone
grid, **Transform density** includes the local change of variables under
the prior.

Expand a term or switch to **Observations** to rank contributions to the
fixed scan. A joint score can keep several observations in one row. Pin a
row to see its source. For `model.flatppl`, the optional file
`model.analysis.json` can name terms and define overlapping filters.
Use binding names and one-based row numbers.

```json
{"labels":{"y":"Response"},"groups":{"Near":[{"binding":"y","rows":[1,2]}]}}
```

Choose **Test a change** to edit a copy of the source and its text inputs.
**Refit in Compare** keeps the original and opens a new branch. Select a
sampler and click **Sample**. With retained posterior draws, **Estimate**
uses importance weights. Check the weight ESS, largest weight and empirical
overlap. These checks cannot detect regions missing from the original draws.

## About FlatPPL

FlatPPL is a minimal, inference-agnostic stochastic language for specifying
probabilistic models.

## Local development

```sh
# from the flatppl-js workspace root, first time only (or after a repo clean):
npm install

# then in this package:
cd packages/web
npm run dev     # one-command dev mode (recommended) — http://localhost:8001/
```

`npm run dev` runs `build.mts --watch` and `serve.mts` together in a
single foreground process (one Ctrl+C tears both down):

- **Engine / sampler-worker / CodeMirror / viewer** bundles all
  re-build via esbuild whenever any of their source modules change
  (`packages/engine/**` for the first three, `packages/viewer/src/**`
  for the viewer).
- **The browser auto-reloads** on any change under `dist/`: `serve.mts`
  exposes an SSE channel at `/__livereload`, injects a tiny
  `EventSource` listener into served HTML, and pushes a `reload` event
  on every `fs.watch` notification from `dist/` (debounced 80 ms). No
  manual refresh required — edit source, save, the page reloads.

Pin a port if 8001 is taken: `PORT=8002 npm run dev`.

The underlying scripts are still available individually if you'd
rather run them in separate terminals:

- `npm run build` — one-shot build of `dist/` (vendor + page sources + demo).
- `npm run watch` — esbuild watch on engine, sampler-worker,
  CodeMirror, and viewer bundles.
- `npm run serve` — static server on http://localhost:8001/ with
  the SSE live-reload channel.

Live-reload is a local-dev-only feature; the SSE channel and the
injected listener script are added by `serve.mts` at request time and
are not present in deployed builds.

## Loading and offline use

The production build combines the host scripts in page order. The file tree,
editor and viewer controls appear with the welcome screen or the initial
document. Module resolution and model analysis can continue in the panes.
ZIP support loads on demand. The viewer loads ECharts and Cytoscape
when it draws its first plot or graph
(`__FLATPPL_CONFIG__.libraries`, see `packages/viewer/src/libraries.ts`).

`npm run build` (not `watch`) also renames each page script and
stylesheet to `<name>.<hash>.<ext>` and writes `dist/sw.js`
(`build-cache.mts`). After the panes appear, the service worker caches
`dist/` in the background, excluding the convert and math wasm. It serves the hashed files cache-first and everything
else network-first, so a deploy shows on the next load and the playground
works offline after one visit. `serve.mts` keeps the worker out of its
pages and removes one left on its origin.

The site overlay's `url` (`deploy/live.flatppl.org/site/site.json`) adds
the canonical and social metadata, `robots.txt`, `sitemap.xml` and
`404.html`.

## Demo and example content

Demo content is composed of `web/demo` and
[flatppl-examples](https://github.com/flatppl/flatppl-examples).

The **Cheatsheets** collection uses the FlatPPL files in
`../flatppl-resources/cheatsheets/examples` (`FLATPPL_LEARN_DIR`). Learn links
to these models as `#/files/learn/<file>.flatppl?target=<binding>`.

Graph selections and editor hovers use the Spec's `build/definitions.json`
from the sibling `flatppl-design` checkout (`FLATPPL_SPEC_DEFINITIONS`).
The public build uses the published file. Both inputs are optional for local builds.

## Visual theme (flatppl-theme)

The page shell, tokens and brand assets come from
[flatppl-theme](https://github.com/flatppl/flatppl-theme), provisioned
into the git-ignored `vendor/flatppl-theme/` on every build
(`scripts/fetch-theme.mts`), in this order:

1. `FLATPPL_THEME_DIR`, else a sibling `../flatppl-theme` checkout: its
   source files are copied as they are, **unverified** (the build says
   so). Edit `tokens.css` there, then run the build again (or restart
   `npm run dev`; nothing watches the checkout). `FLATPPL_THEME_NO_SIBLING=1`
   ignores a sibling, so the release path can be tested; an explicit
   `FLATPPL_THEME_DIR` still wins.
2. Otherwise the pinned release (`THEME_PIN` in `fetch-theme.mts`,
   `FLATPPL_THEME_REF` overrides it for a candidate): the release archive
   is downloaded from GitHub and verified against its own manifest. A
   verified copy already in place is reused. This is what CI does.

Adopting a new theme release is a one-line bump of `THEME_PIN`.
`npm run verify:theme` provisions and reports the state of the copy.

## Syntax highlighting (flatppl-grammars)

The editor's lexical highlighting comes from the canonical TextMate
grammar in [flatppl-grammars](https://github.com/flatppl/flatppl-grammars)
(its `textmate/flatppl.tmLanguage.json` plus the optional CodeMirror
module `codemirror/textmate-highlight.ts`), vendored at build time. The
build resolves the grammar source in this order:

1. `GRAMMARS_DIR` env var (CI checks out flatppl-grammars and points this
   at it for deterministic, offline builds);
2. a sibling `../flatppl-grammars` clone (the natural local-dev layout);
3. otherwise the pinned `main` tarball is fetched from GitHub.

The `flatppl.tmLanguage.json` is required; the CodeMirror module is
optional — if absent, the build writes a no-op stub and the editor
degrades to plain text plus the engine's binding overlay. Same
sibling-first / tarball-fallback pattern as the flatppl-examples sync.

## License

[MIT](LICENSE)
