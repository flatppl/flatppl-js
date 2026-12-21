// The PDF compiler and fonts are fetched only by the export worker. Compress
// them here so a static host needs no special content-encoding configuration.
import { copyFile, mkdir, readFile, writeFile } from 'node:fs/promises';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { constants, zstdCompressSync } from 'node:zlib';
import { contentHash } from './build-cache.mts';

export async function buildNotebookAssets(dist: string) {
  const logo = await readFile(join(dist, 'theme/assets/logo.svg'), 'utf8');
  const template = await readFile(new URL('./src/notebook/notebook-paper.typ', import.meta.url), 'utf8');
  await writeFile(join(dist, 'notebook-paper.typ'), '#let mark = ' + JSON.stringify(logo) + '\n' + template);
  const pkg = dirname(fileURLToPath(import.meta.resolve('@myriaddreamin/typst-ts-web-compiler')));
  const fonts = dirname(fileURLToPath(import.meta.resolve('@typst-wasm/fonts/LibertinusSerif-Regular.otf')));
  const dir = 'vendor/typst';
  await mkdir(join(dist, dir), { recursive: true });
  await copyFile(join(fonts, '../NOTICE'), join(dist, dir, 'NOTICE'));
  // The compiler and Arrow both ship under the Apache 2.0 licence.
  await copyFile(
    join(dirname(fileURLToPath(import.meta.resolve('apache-arrow'))), 'LICENSE.txt'),
    join(dist, dir, 'LICENSE.txt')
  );

  const files = [
    join(pkg, 'typst_ts_web_compiler_bg.wasm'),
    ...[
      'LibertinusSerif-Regular.otf',
      'LibertinusSerif-Bold.otf',
      'LibertinusSerif-Italic.otf',
      'NewCMMath-Regular.otf',
      'DejaVuSansMono.ttf',
    ].map((name) => join(fonts, name)),
  ];
  const assets: string[] = [];
  for (const file of files) {
    // Match the single-segment, checksum-free frames accepted by the share decoder.
    const data = zstdCompressSync(await readFile(file), {
      params: {
        [constants.ZSTD_c_compressionLevel]: 19,
        [constants.ZSTD_c_windowLog]: 25,
        [constants.ZSTD_c_checksumFlag]: 0,
      },
    });
    const path = dir + '/' + contentHash(data) + '.zst';
    await writeFile(join(dist, path), data);
    assets.push(path);
  }
  return assets;
}
