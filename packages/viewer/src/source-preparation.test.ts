// @ts-nocheck — browser entry points with controlled asynchronous preparation.
import { registerHooks } from 'node:module';
import { test } from 'node:test';
import assert from 'node:assert/strict';

registerHooks({
  resolve(specifier, context, nextResolve) {
    if (specifier.endsWith('.js') && context.parentURL?.includes('/packages/viewer/src/')) {
      return nextResolve(specifier.slice(0, -3) + '.ts', context);
    }
    return nextResolve(specifier, context);
  },
});

const { installViewerEnv } = await import('./test-viewer-env.ts');
const { InProcessWorker, settle } = await import('./test-worker.ts');
const { mount } = await import('./main.ts');

test('mount preparation reuses pending work for navigation and ignores superseded sources', async () => {
  const env = installViewerEnv();
  const calls = [];
  globalThis.FlatPPLEngine = { ...env.engine, prepareSource(source, opts) {
    let resolve;
    const pending = new Promise(done => { resolve = done; });
    calls.push({ source, resolve: () => resolve({ ...env.engine.processSource(source, opts),
      execution: { source, opts } }) });
    return pending;
  } };
  env.dom.document.body.innerHTML = '<div id="surface-root"></div>';
  const targets = [];
  const view = mount(env.dom.document.getElementById('surface-root'), {
    host: { setTarget: target => targets.push(target) }, panels: ['graph'],
  });
  try {
    view.update('x = 1\ny = 2', 'x', { path: '/first.flatppl' });
    view.update('x = 1\ny = 2', 'y', {});
    assert.equal(calls.length, 1, 'target-only navigation shares preparation');
    calls[0].resolve();
    await settle();
    assert.equal(targets.at(-1), 'y');
    view.update('x = 3', 'x', {});
    const supersededLint = view.sourceDiagnosticsFor('x = 3', { path: '/first.flatppl' });
    view.update('y = 4', 'y', { path: '/next.flatppl' });
    calls[2].resolve();
    await settle();
    calls[1].resolve();
    assert.equal(await supersededLint, null);
    await settle();
    assert.deepEqual(env.graphs[0].nodes().map(node => node.id()), ['y']);
    assert.equal(targets.at(-1), 'y');
    view.update('z = 5', 'z', {});
    view.dispose();
    calls[3].resolve();
    await settle();
    assert.equal(env.dom.document.getElementById('surface-root').innerHTML, '');
  } finally {
    view.dispose();
    env.restore();
  }
});

test('preparation diagnostics report the original call and prevent sampling', async () => {
  const env = installViewerEnv();
  const source = 'x ~ Normal(0, 1)\ng = gradient(x, x)\nm = load_module("helper.flatppl")\n% Orphan doc';
  const opts = { path: '/main.flatppl', bundleSources: { '/helper.flatppl': 'y = 1' } };
  globalThis.FlatPPLEngine = { ...env.engine, prepareSource(source, opts) {
    const result = env.engine.processSource(source, opts);
    result.originalDiagnostics = [...result.diagnostics];
    result.diagnostics.push({ severity: 'error', message: 'Could not expand derivative',
      path: source.endsWith('\n') ? '/helper.flatppl' : '/main.flatppl',
      loc: { start: { line: 1, col: 4 } } });
    return Promise.resolve({ ...result, execution: { source, opts } });
  } };
  env.dom.document.body.innerHTML = '<div id="surface-root"></div>';
  const opened = [];
  const view = mount(env.dom.document.getElementById('surface-root'), {
    host: { openModule: path => opened.push(path) }, panels: ['plot'], defaultPlotEnabled: true,
  });
  try {
    const start = InProcessWorker.posted.length;
    view.update(source, 'x', opts);
    const lint = await view.sourceDiagnosticsFor(source, { ...opts, bundleSources: { ...opts.bundleSources } });
    assert.ok(lint.some(d => d.severity === 'warning' && /not attached/.test(d.message)));
    assert.ok(lint.every(d => d.message !== 'Could not expand derivative'));
    assert.equal(await view.sourceDiagnosticsFor(source, { ...opts, bundleSources: { '/helper.flatppl': 'y = 2' } }), null);
    assert.equal(await view.sourceDiagnosticsFor(source, { ...opts, path: '/other.flatppl' }), null);
    await settle();
    const plot = JSON.stringify(env.dom.serialize(env.dom.document.getElementById('plot-content')));
    assert.match(plot, /Could not expand derivative/);
    assert.match(plot, /Line 2, column 5/);
    assert.deepEqual(InProcessWorker.posted.slice(start).filter(type => type !== 'init' && type !== 'setEnv'), []);
    view.update(source + '\n', 'x', {});
    await settle();
    const content = env.dom.document.getElementById('plot-content');
    assert.match(JSON.stringify(env.dom.serialize(content)), /\/helper.flatppl/);
    content.querySelectorAll('button').find(button => button.textContent === 'Open module').click();
    assert.deepEqual(opened, ['/helper.flatppl']);
  } finally {
    view.dispose();
    env.restore();
  }
});

test('ordinary plots optimise on first evaluation and reprepare changed imports', async () => {
  const env = installViewerEnv();
  const glue = `export default function init() {}
    export function optimise_source(json) {
      const request = JSON.parse(json);
      const lib = request.sources['/helper.flatppl'];
      return lib === 'center = 1'
        ? JSON.stringify({source: request.source, sources: {'/helper.flatppl': 'center = 4'}})
        : 'null';
    }`;
  env.dom.window.__FLATPPL_CONFIG__.wasmApiUrl = 'data:text/javascript,' + encodeURIComponent(glue);
  env.dom.document.body.innerHTML = '<div id="surface-root"></div>';
  const view = mount(env.dom.document.getElementById('surface-root'), { panels: ['graph', 'plot'] });
  const source = 'm = load_module("helper.flatppl")\nx ~ Dirac(m.center)\ny ~ Dirac(m.center + 1)';
  const opts = { path: '/main.flatppl', bundleSources: { '/helper.flatppl': 'center = 1' } };
  const start = InProcessWorker.posted.length;
  const requests = () => InProcessWorker.posted.slice(start).filter(type => type === 'optimiseSource').length;
  try {
    view.update(source, null, opts);
    await settle();
    assert.equal(requests(), 0, 'opening the model does not optimise it');
    env.graphs[0].getElementById('m.center').emit('tap');
    await settle();
    assert.ok(view.exportMeasures('m$center').entries[0][1].samples.every(x => x === 4));
    view.select('x');
    await settle();
    assert.ok(view.exportMeasures('x').entries[0][1].samples.every(x => x === 4));
    view.select('y');
    await settle();
    assert.ok(view.exportMeasures('y').entries[0][1].samples.every(x => x === 5));
    assert.equal(requests(), 1);
    assert.deepEqual(await view.sourceDiagnosticsFor(source, opts), []);

    view.update(source, null, { ...opts, bundleSources: { '/helper.flatppl': 'center = 2' } });
    await settle();
    assert.ok(view.exportMeasures('y').entries[0][1].samples.every(x => x === 3));
    assert.equal(requests(), 2, 'the edited import gets one new attempt even without a rewrite');
  } finally {
    view.dispose();
    env.restore();
  }
});
