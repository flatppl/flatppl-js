// These imports are resolved by the standalone and Node bundles in build.mts.
declare module 'flatppl-api' {
  export default function init(options: { module_or_path: Uint8Array }): Promise<unknown>;
  export function render_math(request: string): string;
  export function graph_hash(request: string): string;
  export function input_digest(bytes: Uint8Array): string;
}
declare module 'flatppl-wasm' {
  const bytes: Uint8Array;
  export default bytes;
}
declare module 'zstd-wasm' {
  const bytes: Uint8Array;
  export default bytes;
}
declare module 'typst-wasm' {
  const bytes: Uint8Array;
  export default bytes;
}
declare module 'fonts/*' {
  const bytes: Uint8Array;
  export default bytes;
}
declare module '*.typ' {
  const source: string;
  export default source;
}
