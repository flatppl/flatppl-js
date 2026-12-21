// A dedicated worker runs the browser compiler. It only receives the in-memory Typst document.
import init, { TypstCompilerBuilder } from '@myriaddreamin/typst-ts-web-compiler';
import { loadZstd } from '../../../share/src/zstd.ts';

declare const PDF_ASSETS: string[];
async function asset(url: string, cache?: Cache | CacheStorage) {
  const hit = await cache?.match(url).catch(() => undefined);
  if (hit) return new Uint8Array(await hit.arrayBuffer());
  const r = await fetch(url);
  if (!r.ok) throw Error('Could not load the PDF compiler. Retry online or download the Typst file.');
  if (cache && 'put' in cache) await cache.put(url, r.clone()).catch(() => {});
  return new Uint8Array(await r.arrayBuffer());
}

async function start(controlled: boolean) {
  // The site service worker saves network responses. Use our own cache in the dev preview.
  const cache = controlled ? self.caches : await self.caches?.open('flatppl-notebook-pdf').catch(() => undefined);
  const [wasm, raw, ...faces] = await Promise.all([
    asset('zstd.wasm'),
    ...PDF_ASSETS.map((url: string) => asset(url, cache)),
  ]);
  const zstd = await loadZstd(wasm, 64 * 1024 * 1024);
  const unpack = (data: Uint8Array) => zstd.decompress(data, new Uint8Array(), 32 * 1024 * 1024);
  await init({ module_or_path: unpack(raw) });
  const builder = new TypstCompilerBuilder();
  builder.set_dummy_access_model();
  for (const font of faces) await builder.add_raw_font(unpack(font));
  return builder.build();
}

let compiler: Awaited<ReturnType<typeof start>>;
self.onmessage = async ({ data: { source, controlled } }) => {
  try {
    compiler ??= await start(controlled);
    compiler.add_source('/notebook.typ', source);
    const { result, diagnostics } = compiler.compile('/notebook.typ', undefined, 'pdf', 1);
    if (!result)
      throw Error(
        diagnostics?.find((d: any) => d.severity === 'error')?.message || 'Could not typeset this notebook.'
      );
    self.postMessage({ pdf: result }, { transfer: [result.buffer] });
  } catch (error: any) {
    self.postMessage({ error: error.message || 'PDF export failed.' });
  }
};
