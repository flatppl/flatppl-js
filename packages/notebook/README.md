# FlatPPL notebooks

Create a notebook in the [playground](../web/README.md#notebook-files)
and use `flatpplnb` to check it, sample posterior draws or export a report.

A `.flatnb` is a version 1 JSON document. It stores cells, reading order,
model variants and run settings. With `"source": null` a code cell holds
the base model. Omit `source` to pair `study.flatnb` with `study.flatppl`,
or set it to a relative model path. A `.flatnb.zip` bundles the notebook,
model, imports, data and any saved posterior draws in compressed SafeTensors
blocks. The cache and portable runs use the [same layout](../web/bundles.md#portable-analyses).
Earlier notebooks and runs with Arrow draws still open.

## Build

Use Node.js 24 or later. From the repository root, run `npm ci`. The build
reads the theme from `vendor/flatppl-theme` and the graph-enabled FlatPPL
WASM API from `packages/engine/wasm`. To use other locations, set
`FLATPPL_THEME_DIR` to the directory containing `assets/logo.svg` and
`FLATPPL_WASM_DIR` to the directory containing `flatppl_wasm_api.js` and
`flatppl_wasm_api_bg.wasm`. Use absolute paths. The API must export
`graph_hash` and `input_digest`.

```sh
npm run build:cli --workspace=@flatppl/notebook
nb=packages/notebook/dist/flatpplnb.cjs
node "$nb" --help
```

With Bun on your path, `npm run standalone --workspace=@flatppl/notebook`
also builds a standalone executable in `packages/notebook/dist`.

## Check, run and export

For a notebook with a run named `Pi_post`, check the model and inspect the
run status before sampling. Use the same settings and inputs for export.

```sh
node "$nb" check study.flatnb --json
node "$nb" run study.flatnb --run Pi_post --dry-run
node "$nb" run study.flatnb --run Pi_post --sample
node "$nb" export study.flatnb --require-results --format pdf -o study.pdf
node "$nb" export study.flatnb --format typst -o study.typ
```

For example, use `{"sampler":"is","settings":{"draws":800,"seed":827}}`
in `settings.json`. For a model with an external scalar `x`, put
`{"x":3.5}` in `inputs.json`. Override individual values with `--set` or
`--input`.

```sh
node "$nb" run study.flatnb --run Pi_post --sample --settings settings.json --inputs inputs.json
node "$nb" export study.flatnb --settings settings.json --inputs inputs.json --require-results -o fit.pdf
```

Only `run --sample` starts a sampler. It refreshes missing or stale results
and reuses matching cached draws or saved results. Add `--resample` to
force fresh draws. Use `--require-results` to fail on missing or stale
runs and `--strict` to fail on any warning.

Changing the sampler starts with that sampler's defaults. Both saved
recipes and overrides must use the selected sampler's option names.
An input preset may cover several variants. An explicit `--input` must
match an external input in at least one selected variant.

The local cache keeps the latest draws per notebook path and run ID,
up to 1 GiB. Reuse depends on the target graph, inputs, sampler settings,
build and runtime. Generated quantities can be recomputed from cached
draws. Use `--cache-dir DIR` to change the cache location. To keep a run
outside the cache, select one run and add `--output fit.flatpplrun`.

## Attach a run

Copy the run from the sampling host and select it for one command.

```sh
node "$nb" check study.flatnb --attach Pi_post=fit.flatpplrun --require-results
node "$nb" export study.flatnb --attach Pi_post=fit.flatpplrun --require-results -o study.pdf
```

Repeat `--attach NAME=FILE` for several runs. Omit `NAME=` when you select
one run. The CLI matches the archived posterior and its inputs against
the selected variant. It computes the notebook's generated quantities
on the original rows. It leaves the sampler settings and cache unchanged.
Use `--json` to see the sampling host's settings, seed and build.
An explicit attachment takes priority over local results. Otherwise the CLI
uses matching cached draws before the snapshot in a notebook ZIP.

A ZIP can carry saved draws across runtimes. The CLI warns if their
numerical build or runtime differs from its own. Use `--resample` with
`run --sample` to replace them in the local cache. The ZIP stays intact.
The CLI leaves the notebook unchanged and refuses to overwrite output files.
