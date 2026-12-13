// Pick an LSP binary using the host and the available build tools.
export function hostTripleForNode(platform: string, arch: string) {
  const exe = platform === 'win32' ? '.exe' : '';
  if (platform === 'darwin' && arch === 'arm64') return { triple: 'aarch64-apple-darwin', exe };
  if (platform === 'darwin' && arch === 'x64')   return { triple: 'x86_64-apple-darwin', exe };
  if (platform === 'linux'  && arch === 'x64')   return { triple: 'x86_64-unknown-linux-musl', exe };
  if (platform === 'linux'  && arch === 'arm64') return { triple: 'aarch64-unknown-linux-musl', exe };
  if (platform === 'win32'  && arch === 'x64')   return { triple: 'x86_64-pc-windows-msvc', exe };
  return null;
}

// Decide where the host LSP binary comes from, by precedence. Pure: callers
// pass already-probed signals (env strings, existsSync result, cargo probe).
//
// A staged (`bin-dir`, CI) or `local` prebuilt wins and needs no toolchain.
// Otherwise the binary is BUILT FROM SOURCE — `sibling` if flatppl-rust is
// checked out next door, else a throwaway `clone` of main — and both require
// cargo, a REQUIRED part of the flatppl-js build toolchain. There is no
// prebuilt-binary download fallback (too magical: you build what you run), so
// without cargo and without a prebuilt the route is `none` and the caller
// stops with an actionable error.
type LspSource = { route: 'bin-dir'; dir: string } | { route: 'local'; path: string }
  | { route: 'sibling' | 'clone' | 'none' };

export function chooseLspSource({ binDir, localBin, siblingExists, cargoAvailable }: {
  binDir?: string; localBin?: string; siblingExists?: boolean; cargoAvailable?: boolean;
} = {}): LspSource {
  if (binDir)   return { route: 'bin-dir', dir: binDir };
  if (localBin) return { route: 'local', path: localBin };
  if (!cargoAvailable) return { route: 'none' };
  return { route: siblingExists ? 'sibling' : 'clone' };
}
