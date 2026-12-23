import { test } from 'node:test';
import assert from 'node:assert/strict';
import { mergeSettings } from '../src/settings.ts';

test('sampler overrides include optional controls and preserve saved viewer defaults', () => {
  const defaults = { draws: 2000, smcParticles: 4800, walkers: null };
  const saved = { ...defaults, draws: 20, integrator: 'leapfrog' };
  assert.deepEqual(mergeSettings('nuts', defaults, saved, { integrator: 'yoshida' }), {
    ...saved, backend: 'nuts', integrator: 'yoshida',
  });
  for (const [method, options] of [
    ['smc', { smcResampling: 'residual' }],
    ['mgvi', { mgviMetric: 'lbfgs', importance: true }],
    ['elliptical-slice-sampler', { essCovariance: [1, 2] }],
  ] as const) {
    assert.deepEqual(mergeSettings(method, {}, {}, options), { ...options, backend: method });
  }
});

test('unknown or inapplicable sampler options fail in both recipes and overrides', () => {
  assert.throws(() => mergeSettings('is', { draws: 50000 }, { drwas: 800 }, {}), /drwas/);
  assert.throws(() => mergeSettings('nuts', { smcParticles: 4800 }, {}, { smcParticles: 4800 }), /smcParticles/);
  assert.throws(() => mergeSettings('mala', {}, { integrator: 'yoshida' }, {}), /integrator/);
});
