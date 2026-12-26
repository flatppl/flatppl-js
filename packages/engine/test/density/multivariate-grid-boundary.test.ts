'use strict';
// §04 grid axes surround a §08 vector event. Only the multivariate
// density path can score those cells.
const { test } = require('node:test');
const assert = require('node:assert/strict');
const densityPrims = require('../../density-prims.ts');
const { processSource, orchestrator, materialiser } = require('../..');
const { createWorkerHandler } = require('../../worker.ts');

// ---------------------------------------------------------------------------
// 1. The loud backstop, pinned directly.
//
// `builtinLogdensityofPositional` (blp) is what the scalar grid path calls
// per cell. A multivariate kernel is not a univariate REGISTRY entry, so blp
// throws rather than scoring a scalar slice of a vector variate. This is the
// guard that makes the out-of-scope case loud; if a future refactor of the
// grid path drops it, the path could silently mis-score — this test catches
// that.
// ---------------------------------------------------------------------------
test('blp guard: positional logdensityof of a multivariate kernel throws loud', () => {
  assert.equal(densityPrims.isMultivariateKernel('Dirichlet'), true);
  assert.equal(densityPrims.isMultivariateKernel('MvNormal'), true);
  assert.throws(
    () => densityPrims.builtinLogdensityofPositional('Dirichlet', [1.0, 1.0, 1.0], 0.2),
    /univariate|record form|multivariate/i,
    'Dirichlet (vector-output) must not be scored via the scalar positional path',
  );
  assert.throws(
    () => densityPrims.builtinLogdensityofPositional('MvNormal', [0.0, 0.0], 0.1),
    /univariate|record form|multivariate/i,
    'MvNormal (vector-output) must not be scored via the scalar positional path',
  );
});

// ---------------------------------------------------------------------------
// 2. End-to-end scoring uses the full vector in each cell.
const SEED = 0xFEED;

function materialise(src: string, target: string, N: number): Promise<any> {
  const proc = processSource(src);
  const built = orchestrator.buildDerivations(proc.bindings);
  const w = createWorkerHandler();
  w.handle({ type: 'init', seed: SEED });
  const cache = new Map();
  const ctx: any = {
    derivations: built.derivations,
    bindings: built.bindings,
    fixedValues: built.fixedValues || new Map(),
    sampleCount: N,
    rootSeed: SEED,
    rootKey: SEED,
    marginalizationCount: 32,
    moduleRegistry: proc.loweredModule && proc.loweredModule.moduleRegistry,
    getMeasure: (n: string) => {
      if (cache.has(n)) return cache.get(n);
      const m = materialiser.materialiseMeasure(n, ctx);
      cache.set(n, m);
      return m;
    },
    sendWorker: (m: any) => {
      const r = w.handle(m);
      return r && r.type === 'error'
        ? Promise.reject(new Error(r.message))
        : Promise.resolve(r);
    },
  };
  return ctx.getMeasure(target);
}

test('broadcast boundary: Dirichlet scores a whole simplex point per grid cell', async () => {
  const src = [
    'alphas = [[1.0, 1.0, 1.0], [2.0, 2.0, 2.0]]',
    '__score__ = logdensityof(Dirichlet.(alpha = alphas), [[0.2, 0.3, 0.5], [0.1, 0.4, 0.5]])',
  ].join('\n');
  const m = await materialise(src, '__score__', 1);
  // Dirichlet(1,1,1) has density 2 and Dirichlet(2,2,2) has density 5! xyz.
  const expected = Math.log(2 * 120 * 0.1 * 0.4 * 0.5);
  assert.ok(Math.abs(m.value.data[0] / expected - 1) <= 4 * Number.EPSILON);
});
