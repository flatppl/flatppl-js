// @flatppl/web — offline service worker.
//
// build.mts prepends SW_MANIFEST (see build-cache.mts) and writes the
// result to dist/sw.js; watch builds emit no worker. Content-hashed files
// never change under their name, so they are served cache-first. Every
// other file (pages, models, data, wasm) goes network-first with
// revalidation, so the next load after a deploy gets the new page, and
// the new page names the new hashed files; this worker does not know them
// and fetches them like any other file. The cache serves when the network
// fails.
//
// A new worker waits until no page of the old version is open. Only then
// does it activate and delete the old cache, so an open page keeps every
// file of its own version, including libraries it has not loaded yet.

declare const SW_MANIFEST: { version: string; precache: string[]; immutable: string[] };

(function (sw: any) {
  'use strict';

  const PREFIX = 'flatppl-';
  const CACHE = PREFIX + SW_MANIFEST.version;
  const scope = new URL(sw.registration.scope);
  const immutable = new Set(SW_MANIFEST.immutable.map((p) => new URL(p, scope).pathname));

  sw.addEventListener('install', (event: any) => {
    event.waitUntil((async () => {
      const cache = await caches.open(CACHE);
      // Let the first model and interactive requests use the connection
      // while the offline copy fills. Still install the entire manifest.
      const pending = SW_MANIFEST.precache.values();
      const precache = async (path: string) => {
        const url = new URL(path, scope).href;
        if (immutable.has(new URL(url).pathname)) {
          // An earlier version may hold the same hashed file.
          const held = await caches.match(url);
          if (held) return cache.put(url, held);
          return cache.add(new Request(url, {priority:'low'}));
        }
        return cache.add(new Request(url, { cache: 'no-cache', priority:'low' }));
      };
      await Promise.all(Array.from({length:4}, async () => {
        for (const path of pending) await precache(path);
      }));
    })());
  });

  sw.addEventListener('activate', (event: any) => {
    event.waitUntil((async () => {
      for (const key of await caches.keys()) {
        if (key.startsWith(PREFIX) && key !== CACHE) await caches.delete(key);
      }
    })());
  });

  async function cacheFirst(request: Request): Promise<Response> {
    const cache = await caches.open(CACHE);
    const hit = await cache.match(request);
    if (hit) return hit;
    const response = await fetch(request);
    if (response.ok) await cache.put(request, response.clone());
    return response;
  }

  async function networkFirst(request: Request, navigate: boolean): Promise<Response> {
    const cache = await caches.open(CACHE);
    try {
      // Revalidate: the host's max-age would otherwise hold back a deploy.
      const response = await fetch(request, { cache: 'no-cache' });
      if (response.ok) await cache.put(request, response.clone());
      return response;
    } catch (err) {
      const hit = await cache.match(request, { ignoreSearch: navigate });
      if (hit) return hit;
      const missing = navigate && await cache.match(new URL('404.html', scope).href);
      if (missing) return missing;
      throw err;
    }
  }

  sw.addEventListener('fetch', (event: any) => {
    const request: Request = event.request;
    if (request.method !== 'GET') return;
    const url = new URL(request.url);
    if (url.origin !== scope.origin) return;
    event.respondWith(immutable.has(url.pathname)
      ? cacheFirst(request)
      : networkFirst(request, request.mode === 'navigate'));
  });
})(self);
