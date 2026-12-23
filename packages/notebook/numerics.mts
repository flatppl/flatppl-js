// Identify the numerical code before packaging it for the web or the CLI.
// A new release label or theme does not change a run's numerical inputs.
import { createHash } from 'node:crypto';
import { readFile, readdir } from 'node:fs/promises';
import { join } from 'node:path';

export async function numericalBuild(root: string, wasm: string) {
  const digest = createHash('sha256');
  const add = async (name: string, path = join(root, name)) => {
    const bytes = await readFile(path);
    digest.update(JSON.stringify([name, bytes.length])).update(bytes);
  };
  for (const dir of ['packages/engine', 'packages/engine/optimizer', 'packages/minuit/src']) {
    for (const name of (await readdir(join(root, dir))).sort()) {
      if (name.endsWith('.ts') && !name.endsWith('.d.ts')) await add(dir + '/' + name);
    }
  }
  for (const name of ['engine-facade', 'worker', 'generated-quantities'])
    await add('packages/viewer/src/' + name + '.ts');
  const { packages } = JSON.parse(await readFile(join(root, 'package-lock.json'), 'utf8'));
  for (const name of Object.keys(packages).sort()) {
    if (name.includes('node_modules/@stdlib/'))
      digest.update(JSON.stringify([name, packages[name].integrity ?? packages[name].version]));
  }
  await add('flatppl_wasm_api_bg.wasm', wasm);
  return digest.digest('hex');
}
