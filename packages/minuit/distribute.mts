// SPDX-License-Identifier: LGPL-2.1-or-later
import { cp } from 'node:fs/promises';
import { join } from 'node:path';

/** Ship the matching library source, licence and rebuild instructions with each worker. */
export async function copyMinuitSource(dir: string) {
  for (const name of ['src', 'LICENSE', 'NOTICE', 'README.md', 'package.json']) {
    await cp(new URL(name, import.meta.url), join(dir, 'minuit', name), { recursive: true });
  }
}
