/// <reference types="node" />
import type { ComparisonCuts } from './comparison-stats';
import type { Model } from './comparison';
import { registerHooks } from 'node:module';
import { describe, test } from 'node:test';
import assert from 'node:assert/strict';

registerHooks({
  resolve(specifier, context, nextResolve) {
    if (specifier.endsWith('.js') && context.parentURL?.includes('/packages/viewer/src/')) {
      return nextResolve(specifier.slice(0, -3) + '.ts', context);
    }
    return nextResolve(specifier, context);
  },
});

describe('posterior comparisons', async () => {
  const { installViewerEnv } = await import('./test-viewer-env.js');
  const { sampleSeries, resolveCuts, setManual, useAuto, isAuto, summarize, prob, autoBandwidth, kde, densityBins } = await import('./comparison-stats.js');

  test('input diffs follow imported data across run roots and preserve fitted settings', async () => {
    const {inputDiff, samplerDiff} = await import('./comparison-inputs.js');
    function row(root:string, counts:number[], seed:number) {
      const path = root+'/model.flatppl', mod = root+'/obs.flatppl', data = root+'/in.json';
      return {path, name:'post', fitted:{seed,backend:'is', sampleCount:43},
        menu:{SAMPLE_COUNT:1000, inferenceOpts:{seed:0}},
        opts:{bundle:{
          sources:{[mod]:'obs = load_data("in.json")'},
          files:{[data]:new TextEncoder().encode(JSON.stringify({counts}))},
          resolutions:{
            [path]:{modules:{'obs.flatppl':mod}, data:{}},
            [mod]:{modules:{}, data:{'in.json':data}},
          },
        }}} as unknown as Model;
    }
    const a = row('disk/abc',[2,7,9],42);
    const b = row('run/def/M1/model',[2,8,9],43);
    assert.deepEqual(inputDiff([a,b]).changes, [
      {key:'Data · obs.flatppl → in.json.counts[2]',text:['7','8']},
    ]);
    assert.deepEqual(samplerDiff([a,b]), [{key:'Sampler · seed',text:['42','43']}]);
    assert.deepEqual(inputDiff([a,a]).changes, []);
    assert.equal(inputDiff([a,row('other',[1,2,3],0)],1).truncated,true);
  });

  function series(values: number[], logWeights?: number[]) {
    return summarize({ samples: Float64Array.from(values), logWeights }, 'x').cols.get('x')!;
  }

  test('custom quantiles interpolate ordered draws and Between includes ties in either order', () => {
    const x = series([8, 2, 0, 4, 2]);
    assert.deepEqual([0, 0.125, 0.5, 0.875, 1].map(x.q), [0, 1, 2, 6, 8]);
    assert.equal(prob(x, { op: '<', cut: 2, high: 2 }), 0.2);
    assert.equal(prob(x, { op: '>', cut: 2, high: 2 }), 0.4);
    for (const [cut, high] of [
      [2, 4],
      [4, 2],
      [2, 2],
    ]) {
      const expected = high === cut ? 0.4 : 0.6;
      assert.ok(Math.abs(prob(x, { op: 'between', cut, high }) - expected) < 1e-12);
    }
  });

  test('density, CDF and quantiles retain weights after sorting', (t) => {
    const env = installViewerEnv();
    t.after(() => env.restore());
    const x = series([10, 0, 5, -1], [0, Math.log(2), 0, -Infinity]);
    assert.equal(x.mean, 3.75);
    assert.deepEqual([0, 0.5, 0.6, 1].map(x.q), [0, 0, 5, 10]);
    assert.equal(x.below(5), 0.5);
    assert.equal(x.below(5, true), 0.75);
    assert.deepEqual(
      [...densityBins(x, 0, 10, 5)],
      [
        [0, 0.25],
        [2, 0.125],
        [4, 0.125],
      ],
    );
    assert.throws(() => series([1, 2], [0]), /lengths differ/);
  });

  test('Auto weights models equally, including weighted fits, in either completion order', () => {
    const a = series([0, 2, 4, 6, 8]);
    const b = sampleSeries(Float64Array.of(1, 9), Float64Array.of(1, 3), 'b');
    for (const pair of [[a, b], [b, a]]) {
      const cfg = { op: '>' } as ComparisonCuts;
      resolveCuts(cfg, [pair[0]]);
      assert.equal(cfg.cut, pair[0] === a ? 4 : 9);
      resolveCuts(cfg, pair);
      assert.equal(cfg.cut, 6.5);
      assert.ok(Math.abs(prob(b, cfg) - prob(a, cfg) - 0.55) < 1e-12);
      cfg.op = 'between';
      resolveCuts(cfg, pair);
      assert.deepEqual([cfg.cut, cfg.high], [1.5, 7.5]);
      resolveCuts(cfg, [b]);
      assert.deepEqual([cfg.cut, cfg.high], [1, 9]);
    }
  });

  test('a component retains its exact single cutoff and its two fixed bounds separately', () => {
    const live = [series([0, 2, 4, 6, 8])];
    const cfg = { op: '>' } as ComparisonCuts;
    resolveCuts(cfg, live);
    cfg.cut = 1.234567890123456;
    setManual(cfg);
    cfg.op = 'between';
    resolveCuts(cfg, live);
    assert.ok(isAuto(cfg));
    cfg.high = 7;
    setManual(cfg);
    resolveCuts(cfg, [series([99])]);
    assert.deepEqual([cfg.cut, cfg.high], [2, 7]);
    useAuto(cfg);
    resolveCuts(cfg, live);
    assert.deepEqual([cfg.cut, cfg.high], [2, 6]);
    cfg.op = '<';
    resolveCuts(cfg, live);
    assert.equal(cfg.cut, 1.234567890123456);
  });

  test('an older save keeps the displayed probability until Auto is chosen', () => {
    const cfg: ComparisonCuts = { op: 'between', cut: 0, high: 1.25 };
    const live = [series([2, 4, 6])];
    resolveCuts(cfg, live);
    assert.deepEqual([cfg.cut, cfg.high], [0, 1.25]);
    useAuto(cfg);
    resolveCuts(cfg, live);
    assert.deepEqual([cfg.cut, cfg.high], [3, 5]);
  });

  test('a point mass has no smooth density, regular density scales with the units of the model', () => {
    assert.equal(kde(series([1, 1, 1]), 0, 2), null);
    const x = series([1, 2, 3, 5, 5]);
    const y = series([0.01, 0.02, 0.03, 0.05, 0.05]);
    assert.ok(Math.abs(autoBandwidth(x, 0, 6) / autoBandwidth(y, 0, 0.06) - 100) < 1e-9);
    const curve = kde(x, 0, 6)!;
    assert.deepEqual([curve[0][0], curve[curve.length - 1][0]], [1, 5]);
    const area = curve.slice(1).reduce((sum, [v, h], i) => sum + ((v - curve[i][0]) * (h + curve[i][1])) / 2, 0);
    assert.ok(Math.abs(area - 1) < 1e-10);
  });

  test('vector components retain their one-based labels and their own draws', () => {
    const samples = Float64Array.of(1, 4, 2, 6, 3, 8);
    const { cols } = summarize({ fields: { v: { shape: 'array', dims: [2], samples } } }, 'posterior');
    assert.deepEqual([...cols.keys()], ['v[1]', 'v[2]']);
    assert.deepEqual(
      [...cols.values()].map((s) => s.q(0.5)),
      [2, 6],
    );
  });

  const { inventory, sampleShape, typedShape, modelDiff } = await import('./comparison-fields.js');
  test('two models retain common scalars but exclude missing or reshaped quantities', () => {
    const scalar = { kind: 'scalar', prim: 'real' };
    const schema = typedShape({
      kind: 'record',
      fields: {
        rate: scalar,
        firstOnly: scalar,
        z: { kind: 'array', shape: [2, 3] },
      },
    });
    const other = sampleShape({ fields: { rate: {}, z: { dims: [6] } } }, 'B');
    const rows = [
      { letter: 'M1', schema, declarations: [{ name: 'prior', text: 'prior = 1' }] },
      { letter: 'M2', schema: other, declarations: [{ name: 'prior', text: 'prior = 2' }] },
    ] as Model[];
    const { items } = inventory(rows);
    assert.deepEqual(
      items.filter((f) => !f.problem).map((f) => f.key),
      ['rate'],
    );
    assert.equal(items.find((f) => f.key === 'firstOnly')?.problem, 'Missing in M2');
    assert.match(items.find((f) => f.key === 'z')!.problem, /2 × 3.*6/);
    assert.deepEqual(modelDiff(rows), [{ key: 'prior', text: ['prior = 1', 'prior = 2'] }]);
  });
});
