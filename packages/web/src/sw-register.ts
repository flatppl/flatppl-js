// @flatppl/web — registers the offline service worker (sw.ts).
//
// Only one-shot builds emit sw.js and set __FLATPPL_CONFIG__.serviceWorker.
// The live-reload dev server marks its pages, because a worker there would
// serve stale files between rebuilds. Registration starts once the
// editor, file tree and viewer controls are visible.

(function (globalScope: any) {
  'use strict';
  const cfg = globalScope.__FLATPPL_CONFIG__ || {};
  if (cfg.embed || globalScope.FlatPPLDesktop || !cfg.serviceWorker || !('serviceWorker' in navigator)) return;
  globalScope.addEventListener('flatppl-ready', function () {
    if (globalScope.__FLATPPL_LIVE_RELOAD__) return;
    navigator.serviceWorker.register('sw.js').catch(function (err) {
      console.warn('FlatPPL: offline support is unavailable:', err && err.message || err);
    });
  });
})(window);
