# FlatPPL — Visual Studio Code Extension

VS Code support for [FlatPPL](https://github.com/flatppl/flatppl-design), the
Flat Portable Probabilistic Language.

> Note: This extension is in early development and may be unstable. It is not
> yet published to the VS Code Marketplace; install nightly builds via the
> command below.

## About FlatPPL

FlatPPL is a minimal, inference-agnostic stochastic language for specifying
probabilistic models.

## Features

Work in progress. Currently:

- Syntax highlighting for `.flatppl` files (and FlatPPL fenced blocks in Markdown)
- Diagnostics, hover, go-to-definition, document symbols, rename
- Interactive ancestor-DAG visualization with reification scopes,
  per-distribution coloring, and tether annotations
- A math pane (toggle "Math" in the visualization) rendering the model as
  mathematical notation, one row per binding, linked back to the source
- Commands "FlatPPL: Export math as HTML / LaTeX / Typst" writing the
  model's mathematics as a document next to the source (the HTML is
  viewable as is; LaTeX needs LuaLaTeX or XeLaTeX with unicode-math,
  Typst the `typst` compiler)
- Command "FlatPPL: Convert HS3 / pyhf to FlatPPL" importing a statistical
  workspace as FlatPPL source

## Notebooks

Use **Open as FlatPPL Notebook** on a `.flatppl` file to open the model and
its notebook side by side. The command creates a matching `.flatnb` if needed.
Click an equation to edit the linked source. Save the changes with Ctrl+S or
Cmd+S. Layout, Markdown, Typst, variants and run settings live in the notebook.
A standalone `.flatnb` keeps the model in the same file.

Choose a sampler and press **Sample** on a posterior. **Load cached…** lets
you preview one trace or load all matching draws. Sampling, the `flatpplnb`
cache and PDF compilation run on the workspace host, including over Remote SSH.
Opening a notebook never starts posterior sampling.

Use **File → Attach run…** to read a saved `.flatpplrun`. **Save with results**
packs the model, data and draws into a `.flatnb.zip`. Opening a ZIP works on
a copy. Save a new ZIP to keep edits. **Export** saves the visible notebook
as PDF, Typst or a LaTeX archive. Use **Typeset** for an inline Typst preview.

## Portable bundles

**FlatPPL: Open Bundle** opens a `.zip` containing `main.flatppl`, its imports,
and data. Members remain read-only. Opening writes no extracted files.
**Browse Bundle Files** opens source and data members for inspection.

**Export Bundle** packages the active module and its dependencies, including
unsaved source and data edits. **Extract Bundle** creates a new working-copy
folder. It refuses existing folders and archives with symbolic links, because
VS Code's filesystem API cannot preserve links. ZIP loading works without the
optional Rust converter artifact.

## Share links

The extension makes and opens the playground's share links, in the same
format ([share-links.md](../web/share-links.md)). A link carries the whole
bundle, so nothing is uploaded.

- **FlatPPL: Copy Share Link** puts a link to the active model on the
  clipboard. A model in an opened bundle shares the whole bundle and opens at
  that member. Any other model is packed as **Export Bundle** packs it. The
  link also opens the binding that the visualizer shows.
- **FlatPPL: Show Share QR Code** shows the same link as a QR code, which you
  can save as SVG or PNG.
- **FlatPPL: Open Share Link** opens a pasted link, QR code link or token as a
  read-only bundle, at its member and binding. It accepts only links that
  carry the bundle. It refuses example and gallery links, which name a model
  on the website. Opening needs no network access, and the visualizer runs
  only when you start it. Bundles keep module paths relative, so a shared
  model that loads a module by URL does not resolve. Opening it shows the
  source and names the member that loads the URL.

Before it hands out a link, the extension opens it under the playground's
limits. A model that would not open gets no link, and the message names the
limit or the missing dependency. The setting `flatppl.shareBaseUrl` sets the
playground URL in front of the token (default `https://live.flatppl.org/`).

## Remote sources

An `http` or `https` source of `load_module` or `load_data` is fetched into an
on-disk cache that the `flatppl` CLI shares. The cache lives in
`~/Library/Caches/flatppl` on macOS, `$XDG_CACHE_HOME/flatppl` or
`~/.cache/flatppl` on Linux, and `%LOCALAPPDATA%\flatppl` on Windows.
`FLATPPL_CACHEDIR` overrides it. Each URL needs your approval once.
**FlatPPL: Download Dependencies** fetches the active module's missing remote
sources, and **FlatPPL: Update Dependencies** fetches all of them again.

### Cache permissions

The cache must be private to you, as the Rust CLI already requires. New
directories are `0700` and new files `0600`, whatever the umask. Every cache
directory must belong to you and must not be writable by group or others, and
no directory below the root may be a symbolic link. A URL with userinfo
(`user:password@host`) is refused.

A cache that an older release created needs attention:

- **A umask-002 cache is refused.** Its `0775` directories give
  `FlatPPL cache: cache directory "…" is writable by other users`.
- **Old trust markers and object metadata may hold credentials.** A trust
  marker and an object's `_meta.json` store the URL, and older releases
  accepted URLs with userinfo.
- **Old objects are `0644`.** Other users can read them, and the new release
  does not change existing files.

Delete the cache directory and run **FlatPPL: Download Dependencies** again.
This fixes all three. Running `chmod -R go-rwx` on the cache directory fixes
only the permissions. If the cache ever fetched a URL with userinfo, delete it.

## Converting HS3 and pyhf workspaces

**FlatPPL: Convert HS3 / pyhf to FlatPPL** imports an HS3 (HEP Statistics
Serialization Standard) or pyhf JSON workspace and opens the resulting
FlatPPL source in a new untitled editor beside it. Nothing is written to
disk: review the model, then save it where you want it.

The input is the active editor when it holds JSON (unsaved edits included),
and a file picker otherwise — so the command works with no editor open. The
importer is chosen by the file name: `*.hs3.json` / `*.hs3` read as HS3,
`*.pyhf.json` / `*.pyhf` read as pyhf, the same rule the web playground
uses. A plain `*.json` names neither schema, so the command asks which one
to use rather than guessing.

An importer error — an unsupported modifier, a malformed document — is
reported with the importer's own diagnostic, which names the construct at
fault.

The conversion is flatppl-rust's `flatppl-wasm-api`, bundled into the
extension and run in the extension host. No external binary and no network
access are involved. A build made without that artifact (`FLATPPL_CONVERT=off`,
or no flatppl-rust source to build it from — see
[When to re-run `build:vendor`](#when-to-re-run-buildvendor)) reports
"converter not shipped in this build" instead. Unlike the math-export
commands, this one stays visible in the palette so the reason is
discoverable.

## Language server

The extension bundles a `flatppl-lsp` language server that starts automatically
for any `.flatppl` file. No separate install is needed — a per-platform binary
ships inside the extension.

### What it provides

- **Diagnostics** — type errors and undefined-variable reports as you type
- **Hover** — inferred type of any expression or binding on cursor
- **Completion** — distribution names, built-in functions, and in-scope bindings
- **Go-to-definition** — jumps to the definition site, including across
  `load_module` imports into other files
- **Document and workspace symbols** — outline view and workspace-wide symbol
  search
- **Inlay type hints** — inferred types shown inline next to bindings

### Settings

`flatppl.server.path`
: Absolute path to a `flatppl-lsp` binary to use **instead of** the bundled
  one. Useful when you want to test a local build, for example
  `target/release/flatppl-lsp` from a `cargo build --release -p flatppl-lsp`
  run. Leave empty to use the bundled binary.

`flatppl.catalogues.path`
: Absolute path to a directory of external standard-module catalogue files
  (`*.ron`). Every `*.ron` file there is loaded and supplied to the server so
  that third-party modules' distribution signatures resolve correctly in
  diagnostics, hover, and completion. Leave empty to use the built-in catalogue
  only.

  Changing either setting restarts the server. When a catalogue directory is
  configured, `*.ron` files in that directory are watched and trigger a live
  reload when edited (debounced to avoid redundant restarts). The watcher
  targets the configured `flatppl.catalogues.path` directly, so it works even
  when that directory is outside the open workspace.

`flatppl.diagnostics.exclude`
: Directory names pruned from the server's workspace scan, so `.flatppl`
  files under them never get diagnostics published in the Problems panel —
  useful for fixture/test corpora that are deliberately invalid models, not
  user errors. Matches a directory by its exact name at any depth (e.g.
  `fixtures` matches `packages/engine/test/fixtures`). Defaults to
  `["fixtures"]`. `node_modules` is always pruned regardless of this setting.
  Changing it restarts the server.

### Other editors

`flatppl-lsp` is a standalone LSP binary. Per-platform builds are published as
raw assets on the `flatppl-rust` nightly GitHub release, named
`flatppl-lsp-<target-triple>` (e.g. `flatppl-lsp-x86_64-unknown-linux-musl`,
`flatppl-lsp-aarch64-apple-darwin`, `flatppl-lsp-x86_64-pc-windows-msvc.exe`).
Download the binary for your platform, place it on your `PATH`, and configure
your editor as shown below.

#### Helix

In `~/.config/helix/languages.toml`:

```toml
[language-server.flatppl-lsp]
command = "flatppl-lsp"

[[language]]
name = "flatppl"
scope = "source.flatppl"
file-types = ["flatppl"]
language-servers = ["flatppl-lsp"]
```

#### Neovim

Using `vim.lsp.start` (e.g. in `~/.config/nvim/ftplugin/flatppl.lua` or your
LSP config):

```lua
vim.lsp.start({
  name = 'flatppl-lsp',
  cmd = { 'flatppl-lsp' },
  root_dir = vim.fs.dirname(vim.fs.find({ '.git' }, { upward = true })[1]),
})
```

#### Emacs (eglot)

```elisp
(add-to-list 'eglot-server-programs '(flatppl-mode . ("flatppl-lsp")))
```

#### External catalogues and diagnostics exclusions in non-VSCode editors

Pass catalogues and workspace-scan exclusions via the LSP
`initializationOptions`, an object of the form:

```json
{ "catalogues": ["<ron source string>", ...], "diagnosticsExclude": ["fixtures"] }
```

Each `catalogues` entry is the full text of a catalogue `.ron` file.
`diagnosticsExclude` is a list of directory names pruned from the server's
workspace scan (`node_modules` is always pruned regardless); the server
defaults to `["fixtures"]` when this key is omitted. VS Code sends both
automatically from `flatppl.catalogues.path` and `flatppl.diagnostics.exclude`;
other editors must supply them manually in their LSP client configuration.

## Installation

### Nightly build

One command — it detects your platform, detects which VS Code-compatible
editor CLIs you have (`code`, `code-insiders`, `cursor`, `codium`,
`windsurf`), and installs into them:

```sh
curl -fsSL https://github.com/flatppl/flatppl-js/releases/download/nightly/install.sh | sh
```

Run in a terminal, it shows an interactive checklist — detected CLIs start
checked, undetected ones show as unavailable:

```
Select install targets (toggle by number, enter to confirm):
  1 [x] code
  2 [ ] code-insiders (not found)
  3 [x] cursor
  4 [ ] codium (not found)
  5 [ ] windsurf (not found)
>
```

Enter a number to toggle it, or blank to confirm and install. Piped straight
into `sh` (no terminal attached to stdin) it skips the prompt and installs
into every detected CLI. It tries every selected target, reports an error
per target that fails or is missing, and exits 0 if at least one succeeded.

Non-interactive flags for scripts and CI:

```sh
install.sh --all                       # every detected CLI, no prompt
install.sh --target code --target cursor  # only these, no prompt
```

Windows (PowerShell), with the same `-Target`/`-All` flags:

```powershell
irm https://github.com/flatppl/flatppl-js/releases/download/nightly/install.ps1 | iex
```

Requires at least one supported editor CLI on your PATH. On an unsupported platform,
build `flatppl-lsp` from source and set the `flatppl.server.path` setting.

## Development

This package is part of the [`flatppl-js`](https://github.com/flatppl/flatppl-js)
npm workspace monorepo and shares the engine, build script, and grammars
with sibling packages. See the [repo-level README](../../README.md) for the
overall layout.

### Local development (VS Code Desktop)

```sh
git clone https://github.com/flatppl/flatppl-js
cd flatppl-js
npm install
npm run build:vendor
ln -s "$(realpath packages/vscode-extension)" ~/.vscode/extensions/flatppl.flatppl
```

### Remote development (VS Code Remote-SSH)

On the remote host:

```sh
git clone https://github.com/flatppl/flatppl-js
cd flatppl-js
npm install
npm run build:vendor
ln -s "$(realpath packages/vscode-extension)" ~/.vscode-server/extensions/flatppl.flatppl
```

The symlink name *must* be `flatppl.flatppl` (matching `publisher.name` from
[`package.json`](package.json)).

### When to re-run `build:vendor`

- After changes anywhere under [`packages/engine/`](../engine) (the engine
  is bundled into `lib/engine.min.js` for the FlatPPL visualization)
- After dependency changes in any `package.json`
- After grammar changes in
  [`flatppl-grammars`](https://github.com/flatppl/flatppl-grammars)
- After changes to the `flatppl-rust` LSP (when using a sibling checkout — the
  binary is rebuilt from it on the next `build:vendor`)

For active engine development, `npm run watch:vendor` rebuilds the engine
bundle on save (sub-second). Reload the VS Code window after each rebuild.

### Where the LSP binary comes from

`build-vendor.mts` provisions `flatppl-lsp` into `bin/` by precedence:

1. `FLATPPL_LSP_BIN_DIR` — copy every `flatppl-lsp-*` found there (CI stages the
   five per-target binaries this way).
2. `FLATPPL_LSP_LOCAL=/path/to/flatppl-lsp` — use that exact prebuilt host
   binary.
3. A sibling `flatppl-rust` checkout (`FLATPPL_RUST_DIR`, else
   `../../../flatppl-rust`) — `cargo build --release -p flatppl-lsp` and use the
   host-triple result.
4. No sibling, `cargo` on PATH — shallow-clone `flatppl-rust@main` to a temp
   dir, build, copy the host binary into `bin/`, delete the clone.

There is **no prebuilt-download fallback** (too magical — you build what you
run): **`cargo` is a required part of the build toolchain.** Without it — and
with no staged/local prebuilt (routes 1–2) — the build stops with an actionable
error (install Rust via rustup, or supply `FLATPPL_LSP_BIN_DIR` /
`FLATPPL_LSP_LOCAL`).

Routes 2–4 produce the host triple only. The binary is copied into `bin/`, so a
local vsix keeps working after the sibling/clone is deleted. CI builds all five
triples from source (one universal vsix) and stages them via route 1.

### Fast grammar iteration

Clone `flatppl-grammars` as a sibling of `flatppl-js`:

```
some/workdir/
├── flatppl-grammars
└── flatppl-js
```

The build script auto-detects the sibling clone and copies grammar files
from there on every `npm run build:vendor`. Without a sibling, it fetches
the pinned ref from GitHub.

### Reloading

After code changes, use VS Code's "Developer: Reload Window" command.

## License

[MIT](LICENSE)
