// @flatppl/viewer — on-demand chart and graph libraries.
//
// A host either loads ECharts and Cytoscape (with its extensions) before
// the viewer, as the VS Code webview does, or lists their script URLs in
// __FLATPPL_CONFIG__.libraries. The web playground does the latter so the
// page paints without them; the viewer loads a group when it first draws
// a plot or a graph.

export type LibraryGroup = 'graph' | 'plot';

const pending = new Map<LibraryGroup, Promise<void>>();

function present(group: LibraryGroup): boolean {
  return group === 'graph' ? typeof cytoscape !== 'undefined' : typeof echarts !== 'undefined';
}

/** True when the group's globals exist and no load of it is in flight. */
export function libraryReady(group: LibraryGroup): boolean {
  return !pending.has(group) && present(group);
}

function loadScript(src: string): Promise<void> {
  return new Promise((resolve, reject) => {
    const script = document.createElement('script');
    script.src = src;
    // Dynamic scripts default to async; the Cytoscape extensions register
    // against the global the previous script defines.
    script.async = false;
    script.onload = () => resolve();
    script.onerror = () => reject(new Error('Could not load ' + src));
    document.head.appendChild(script);
  });
}

/** Load the group's scripts in order. Concurrent callers share one load;
 *  a failed load is forgotten so a later call retries. */
export function loadLibrary(group: LibraryGroup): Promise<void> {
  const inFlight = pending.get(group);
  if (inFlight) return inFlight;
  if (present(group)) return Promise.resolve();
  const urls = window.__FLATPPL_CONFIG__?.libraries?.[group];
  if (!Array.isArray(urls) || urls.length === 0) {
    return Promise.reject(new Error('The ' + group + ' library is not available.'));
  }
  const load = Promise.all(urls.map(loadScript)).then(() => { pending.delete(group); },
    (err) => { pending.delete(group); throw err; });
  pending.set(group, load);
  return load;
}
