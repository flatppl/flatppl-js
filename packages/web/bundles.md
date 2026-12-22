# Portable bundles and sharing

A FlatPPL bundle is a ZIP containing `main.flatppl`. It can also contain modules,
data, and other files. A single enclosing directory is accepted. For example:

```text
model.flatppl.zip
├── main.flatppl
├── modules/prior.flatppl
└── data/observations.json
```

Inside `main.flatppl`, load these files by relative path:

```flatppl
prior = load_module("modules/prior.flatppl")
observations = load_data("data/observations.json", cartpow(reals, 2))
```

Imports and data stay inside their bundle. Missing members do not fall through
to the network. Nested ZIPs retain separate roots. Symbolic links must remain
inside the root. Entry names cannot be absolute or contain `..` segments.
Relative imports such as `modules/../data/observations.json` are valid within the root.

Use **Tools → Download with dependencies** to collect a model's reachable imports and data.
Export adjusts import paths without changing the original files. Missing
dependencies make export fail. Undeclared external input values are not captured.
Opening an existing ZIP preserves all its files, including binary data.
A standalone model downloads as one `.flatppl` file. A ZIP containing only a
regular `main.flatppl` also opens as one file, without a bundle folder.

**Duplicate folder** creates an editable local folder. Each file has its own
save, rename, and delete actions. **Share** includes the selected model, its
imports, and its data. It omits unrelated files in the folder.

A published example uses a short gallery link. A local copy can use the same
link when the model and all its inputs match the published files byte for byte.
Otherwise the URL fragment holds a compressed snapshot, including unsaved edits.
The browser keeps that fragment while navigating members. Reloading restores
the snapshot. Save or download later edits before closing the tab.

Opening a link never saves a user file. Standalone shares open as
`shared-model.flatppl`; the link format does not retain the original filename.
Save asks for a filename or, for a bundle, a folder name. Archives use IndexedDB
even when shown as one file, retaining their import limits and confinement.
A storage failure leaves the preview available for
download. Existing loose files remain accessible. Two bundles count as equal
only when their member paths, contents, and link metadata match.
For an opened ZIP, **Delete bundle** or **Discard** removes the entire archive
after confirmation.

Snapshot links open a source preview. The playground asks before it expands
more than 8 MiB. **Run preview** enables analysis, imports, plots and other
document views. ZIP imports stay closed until then. Inspect unfamiliar files
first. Running a model can use substantial time and memory. A snapshot saved
before Run still opens as a preview after a reload.
The Share dialog lists every file in the exported snapshot. Mounted bundles
include unused members too.

A QR code encodes either the gallery link or the compressed snapshot.
Snapshot codes use decimal digits, medium error correction and up to version 40.
The browser exports an SVG suitable for print. If a snapshot exceeds the QR
limit, copy the link or download the ZIP. [Share-link format](share-links.md) describes
the encoding.

## Portable analyses

A `.flatpplrun.zip` contains `run.json`, a model directory per entry
(`M1/model/`, `M2/model/`, …) and optionally one Arrow IPC stream per fit
(`M1/draws.arrow`, …). The first message gives the schema. Each model
resolves its own inputs. The manifest
uses `format: "flatppl-analysis"` and `version: 1`. Its `sha256` map covers
all members except the manifest. The checks detect changes to file contents.

Each `models` entry has a unique positive integer `id`. Its files live
under `M<id>/`, independent of list order. Colours belong to `view.slots`.
The entry names the source file, target, producer and sampler. The `role`
is `prior` or `posterior`. With `auto` the viewer checks the model binding.
A missing `result` means the model awaits sampling. A comparison can contain
both saved fits and pending models.

The optional `provenance` object describes the engine, inference package,
runtime and any author-supplied references to the original project.
Repository, revision, entry point and lockfile references are informational.
The viewer never fetches or runs them. Saved draws preserve the result.
A new fit can differ across runtimes even with the same seed.

`result.rows` counts the Arrow rows. A draw occupies one row.
The manifest names the columns in `result.layout` and `result.metadata`.
The layout maps record fields and tuple elements to float64 columns.
Tensor components follow row-major order. Complex values have separate real
and imaginary columns. Draw and optional chain identifiers use int32.
Per-draw statistics occupy columns listed in `metadata.stats`, with int32
for booleans and float64 for numbers. Summary diagnostics stay in JSON.
Seeds outside the safe JSON integer range use decimal strings. The portable
draw format accepts integers from −(2⁵³ − 1) through 2⁵³ − 1.
Weighted samples carry log weights and normalized weights. The `view` object
holds plot or comparison settings. Use `flatppl.runs.load` to read the ZIP
in Python. Desktop also supports its own run folders with native viewer state.

## Limits

The browser accepts STORE and Deflate ZIPs. Defaults limit a compressed archive
to 64 MiB, one member to 128 MiB, total expanded data to 256 MiB, 10,000 entries,
and eight nested archives. Decoders check actual output sizes and CRCs.
Paths and symbolic-link targets have a 65,535-byte limit, matching ZIP's filename field.

FlatPPL places no length limit on [share links](share-links.md). Self-contained
links allow 8 MiB of expanded content automatically. With approval, the budget
increases to the size of that snapshot, up to 48 MiB. A single file can use
the full budget. Imported ZIPs count towards the same budget.
Archives fetched from a URL retain limits of 8 MiB total and 2 MiB per member.
Both allow 1 MiB extra for ZIP headers, 256 entries, four nesting levels,
1,024 bytes per path and 32 folder components.
Local ZIP uploads retain the general limits above. Both STORE and Deflate work.
The Math view limits data conversion to 8 MiB before constructing its JSON request.

Document images require consent before loading, including images in Markdown
hovers and the Math view. Image approval lasts for the current page session.
HTML opens in a sandbox with network loads blocked. **Load external resources**
allows its images, styles, fonts, media, and frames to contact servers, including
redirect destinations. Scripts and access to playground storage stay blocked.

You can host a ZIP yourself and open its URL through a `#model=` link. The host
must allow browser access through CORS. Otherwise download the ZIP and open it
locally. The playground provides no storage service, proxy, or short-link service.
