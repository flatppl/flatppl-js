// Keep the bootstrap external so the page CSP can forbid inline scripts.
window.__FLATPPL_CONFIG__ = {
  // Both hosts export the original sampler rows, including proposal weights.
  retainDraws: true,
  samplerWorkerUrl: new URL('vendor/sampler-worker.min.js', document.baseURI).href,
  // Editing starts disabled. The gallery remembers the user's chosen mode.
  // Embedding hosts can set false to keep the gallery read-only.
  allowEdit: window.__FLATPPL_CONFIG__?.allowEdit ?? true,
};

// Only index.html delegates its product shell to this bootstrap. Detached
// panes load the same config but manage their own theme and query string.
(function () {
  const shell = document.currentScript?.getAttribute('data-shell');
  if (!shell) return;
  const params = new URLSearchParams(location.search);
  const requested = params.get('embed');
  if (requested === null || window.FlatPPLDesktop) {
    const script = document.createElement('script');
    script.src = shell;
    document.head.append(script);
    return;
  }

  const config = window.__FLATPPL_CONFIG__!;
  const views = ['notebook', 'source', 'math', 'graph', 'plots', 'split', 'full'] as const;
  const preset = views.find(view => view === requested);
  const view = preset ?? 'notebook';
  const panel = view === 'split' ? params.get('panel') : view;
  const theme = params.get('theme');
  const edit = config.allowEdit === true && params.get('edit') === '1'
    && (preset === 'notebook' || preset === 'source' || preset === 'split' || preset === 'full');
  config.allowEdit = edit;
  config.embed = {
    view, edit,
    panel: panel === 'math' || panel === 'graph' ? panel : 'plots',
    theme: theme === 'light' || theme === 'dark' ? theme : 'auto',
    error: preset ? undefined : 'Unknown embed preset. Choose ' + views.join(', ') + '.',
  };

  // The shared shell restores a site preference. Frames instead follow the
  // author or the system, without reading or updating that preference.
  const root = document.documentElement;
  root.dataset.embed = view;
  if (theme === 'light' || theme === 'dark') root.dataset.theme = theme;
  else {
    const media = matchMedia('(prefers-color-scheme: dark)');
    const apply = () => { root.dataset.theme = media.matches ? 'dark' : 'light'; };
    apply();
    media.addEventListener('change', apply);
  }
})();
