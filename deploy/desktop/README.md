# FlatPPL desktop

FlatPPL desktop packages the Playground with Electron for macOS and Linux.
The editor, examples, plots and JavaScript samplers run locally. Remote imports
still need network access. The app uses the Playground's Rust WebAssembly module
for tasks such as rendering mathematics. No Python environment is required.

## Installation

[Build the app from source](#build) to create a disk image or a Linux archive.

On macOS, open the disk image and drag **FlatPPL** to **Applications**.
The local build uses an ad hoc signature and lacks Apple notarization.
macOS can block copies downloaded from the internet.

On Linux, extract the archive to a permanent folder. Run `./FlatPPL`
from that folder. Run `./install-desktop` there to add the application to
your menu and register the `.flatppl` file type for your account.
This optional step writes to the user data directory. Repeat it if the folder moves.
Use a desktop with GTK 3 and support for Chromium's sandbox.

## Projects

Choose **Open folder** to work on a model and its inputs together. You can
also drop a file or folder into **Files**. Open a shared parent folder if
a model references files above its own directory. Right-click a folder
to show it in the file manager, copy its full path or close it.

**Save** writes to the open file. If another tool changes it, FlatPPL reloads
clean files and keeps unsaved edits. Use **Save As** to keep both versions.
For a model with dependencies, choose a new folder for the source and its inputs.
Use **Import** through the upload icon for ZIP bundles and app-local copies.

Open a project from a terminal on macOS with

```sh
open -a FlatPPL "/path/to/project"
```

On Linux, pass the path to the executable.

```sh
./FlatPPL "/path/to/project"
```

## Comparisons

Choose **Add to compare**, select quantities and sample each model.
Choose **Save comparison** to keep the sources, inputs, sampler choices,
draws and plot settings in this app's local profile. Saved comparisons
can include private data. Open or delete them through **Saved comparisons**
on the welcome screen or in **Compare**. Opening one replaces the current
comparison and leaves the source editor alone.

Choose **Inspect** to scan a quantity and see which observations constrain
it. **Test a change** edits a copy of the model and its text inputs.
**Refit in Compare** adds a branch without starting a fit. Project files
stay intact. See [Inspect a quantity](../../packages/web/README.md#inspect-a-quantity)
for profiles, analysis files and importance estimates.

## Portable analyses

Use **Analysis → Open analysis…** to view a Python fit or a saved comparison.
**Analysis → Add analyses to Compare…** adds fits to an open comparison.
**Download comparison with draws** writes a single `.flatpplrun.zip` for
[Playground](../../packages/web/README.md#portable-analyses) or Python.
A portable comparison keeps pending branches alongside completed fits.
The ZIP contains the model inputs and supporting files even when you omit the draws.
Use **Save run** to keep a local copy in the run library.

## Run folders

Sample a prior or posterior in **Plots**, or finish sampling every model
in **Compare**. Choose **Save run** and enter a new folder name.
The app adds `.flatpplrun`. It never replaces an existing run folder.

Each model has its own directory, starting at `M1`. The `model` directory
contains a portable copy of the source, imported modules and data.
Each `draws.arrow` is an Apache Arrow IPC stream with one row per sampler
draw, in sampler order. The app skips the extra resampling step used for
display. It keeps repeated chain states and the sampler's own
particle updates. Weighted runs include `__log_weight` and normalized
`__weight`. The draw number `__draw` starts at one within each chain.
Runs with chain information include `__chain`. See `run.json` for the
actual column names if a model uses one of these names.

The app reads the table, `state.json` and any supporting `values-*.bin`
arrays to restore shapes, diagnostics and settings. It can still open
older runs with the samples they saved. It checks each
member against the SHA-256 list in `run.json`. Keep the whole folder
together. Use **Save As** to edit a copy. Run folders can contain private
data.

Choose **Run library** to search the runs you saved or opened on this
computer. Use **Open run folder** to import a moved folder into the list.
**Forget** removes the entry and leaves its files on disk.
**Add to compare** adds saved posterior draws to the current comparison.

## Git history

Open a local project and select a model. Choose **Git history** and select
the working copy, commits or both. **Add revision** accepts a local branch,
tag or commit. FlatPPL reads the model and its inputs at the same commit
and leaves the index and working tree alone. Historical runs require Git
and locally available inputs inside the project. Open the common parent
folder to include dependencies in sibling folders.

Use **Show changes** in Compare to inspect binding, sampler, module and data
changes. JSON arrays use one-based indices. Large or binary files show the
first differing byte. The table shows up to 50 input changes. Saved models
from a selected commit keep its full Git identifier.

## Run analysis

Select one or more run folders in **Run library** and choose **Analyze**.
Prior and posterior runs can share this view. Each model keeps its own
weights. Select sampled or generated quantities, or choose **New contrast**
to combine two quantities within each row of a single run.

- **Summary** reports the mean, standard deviation, custom quantiles,
  shortest single interval and threshold probability. A condition filters
  rows and shows the retained probability mass.
- **Relationships** shows a weighted correlation or covariance matrix for
  each run. **Diagnostics** uses the original, unfiltered sampler results.
  Use **Export CSV** for the current table.
- **Figure** draws one panel per selected quantity. Choose KDE, histogram,
  ECDF or intervals. Set the page size in millimetres, type size in points,
  axis bounds, reference lines, panel labels and legend. Export vector PDF
  or SVG, or choose PNG at 300 or 600 dpi.

**Save layout** stores one editable figure layout for the selected runs in
the local app profile. Select the same runs in the same order and choose
**Load layout** to reuse it. This includes the selection, contrasts,
conditions and figure settings. The saved run folders stay unchanged.

## Build

Use Node.js 24 or later. Run the following commands at the repository root.
The desktop package has a separate lockfile. The [web build](../../packages/web)
provides the examples, theme and WebAssembly assets. Use the same environment
as the Playground build to include the full example collection.

```sh
npm ci
npm ci --prefix deploy/desktop
npm run build -w packages/web
npm start --prefix deploy/desktop
```

Build the DMG on an Apple Silicon Mac with the Apple command line tools.
Linux supports x64 and ARM64. Choose one target. Each command rebuilds
the web assets.

```sh
npm run build --prefix deploy/desktop -- darwin arm64
npm run build --prefix deploy/desktop -- linux x64
npm run build --prefix deploy/desktop -- linux arm64
```

Packages and SHA-256 files appear in `deploy/desktop/dist/`.
Run the ordinary workspace and desktop checks with

```sh
npm run typecheck
npm test
npm test --prefix deploy/desktop
```
