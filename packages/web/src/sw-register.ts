// @flatppl/web — registers the offline service worker (sw.ts).
//
// Only one-shot builds emit sw.js and set __FLATPPL_CONFIG__.serviceWorker.
// The live-reload dev server marks its pages, because a worker there would
// serve stale files between rebuilds. Registration waits for the load
// event so the precache does not compete with the page's own requests.

(function (globalScope: any) {
  'use strict';
  const cfg = globalScope.__FLATPPL_CONFIG__ || {};
  if (!cfg.serviceWorker || !('serviceWorker' in navigator)) return;
  globalScope.addEventListener('load', function () {
    if (globalScope.__FLATPPL_LIVE_RELOAD__) return;
    navigator.serviceWorker.register('sw.js').catch(function (err) {
      console.warn('FlatPPL: offline support is unavailable:', err && err.message || err);
    });
  });
})(window);
