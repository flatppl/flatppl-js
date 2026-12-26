// The author previews the same URL readers will open. The share dialog owns
// the iframe, so closing the dialog also destroys the preview and its edits.

/** Only a single selected viewer panel has an exact preset. */
function currentView() {
  const pane = document.getElementById('app')?.dataset.mainPane;
  const notebook = document.querySelector('.nb-modes [data-mode=notebook][aria-pressed=true]');
  if (pane === 'source') return { view: notebook ? 'notebook' : 'source' };
  const panels = ['plot', 'graph', 'math'].filter(id =>
    document.querySelector('#' + id + '-toggle[aria-pressed=true]:not(.detached)'));
  if (panels.length === 1) {
    const panel = panels[0] === 'plot' ? 'plots' : panels[0];
    if (pane === 'viewer') return { view: panel };
    if (pane === 'split' && !notebook) return { view: 'split', panel };
  }
  return { view: 'notebook' };
}

function attribute(value: string) {
  return value.replaceAll('&', '&amp;').replaceAll('"', '&quot;').replaceAll('<', '&lt;').replaceAll('>', '&gt;');
}

/** Mount only after selecting Embed. The link already carries the frozen
 * member, binding and inputs. Display options belong before the fragment. */
export function mount(dialog: HTMLDialogElement, link: string, name: string) {
  const editor = document.createElement('div');
  editor.className = 'embed-editor';
  editor.innerHTML = `
    <div class="embed-settings">
      <label>View
        <select id="embed-view">
          <option value="notebook">Notebook</option><option value="source">Source</option>
          <option value="math">Math</option><option value="graph">Graph</option>
          <option value="plots">Plots</option><option value="split">Split</option>
          <option value="full">Full</option>
        </select>
      </label>
      <label>Theme
        <select id="embed-theme">
          <option value="auto">Auto</option><option value="light">Light</option><option value="dark">Dark</option>
        </select>
      </label>
      <label>Panel
        <select id="embed-panel">
          <option value="plots">Plots</option><option value="math">Math</option><option value="graph">Graph</option>
        </select>
      </label>
      <label class="embed-edit"><input id="embed-edit" type="checkbox">Allow editing</label>
      <label class="embed-title">Title<input id="embed-title" type="text"></label>
      <label>Height (px)<input id="embed-height" type="number" min="1" value="600" required></label>
      <label class="embed-code">Embed HTML<textarea id="embed-html" rows="6" readonly></textarea></label>
      <p>The page HTML gives readers access to all shared inputs. They can copy the model and data even in read-only mode.</p>
      <button class="fp-btn fp-btn--primary">Copy embed</button>
      <span role="status"></span>
    </div>
    <div class="embed-preview">Live preview</div>`;
  const view = editor.querySelector<HTMLSelectElement>('#embed-view')!;
  const panel = editor.querySelector<HTMLSelectElement>('#embed-panel')!;
  const theme = editor.querySelector<HTMLSelectElement>('#embed-theme')!;
  const edit = editor.querySelector<HTMLInputElement>('#embed-edit')!;
  const title = editor.querySelector<HTMLInputElement>('#embed-title')!;
  const height = editor.querySelector<HTMLInputElement>('#embed-height')!;
  const html = editor.querySelector('textarea')!;
  const preview = editor.querySelector('.embed-preview')!;
  const copy = editor.querySelector('button')!;
  const message = editor.querySelector('[role=status]')!;
  const current = currentView();
  view.value = current.view;
  panel.value = current.panel ?? 'plots';
  title.value = name;
  edit.disabled = !window.__FLATPPL_CONFIG__?.allowEdit;

  let frame: HTMLIFrameElement | undefined;
  function update() {
    const editable = ['notebook', 'source', 'split', 'full'].includes(view.value);
    panel.parentElement!.hidden = view.value !== 'split';
    edit.parentElement!.hidden = !editable;
    const url = new URL(link);
    const params = url.searchParams;
    params.set('embed', view.value);
    if (view.value === 'split') params.set('panel', panel.value);
    if (editable) params.set('edit', edit.checked && !edit.disabled ? '1' : '0');
    params.set('theme', theme.value);
    const label = title.value.trim() ? title.value : name;
    message.textContent = '';
    copy.disabled = !height.validity.valid;
    if (copy.disabled) {
      message.textContent = 'Enter a positive whole number for height.';
      html.value = '';
      return;
    }
    const pixels = height.valueAsNumber.toString();
    html.value = `<iframe\n  title="${attribute(label)}"\n  src="${attribute(url.href)}"\n  width="100%" height="${pixels}" loading="lazy">\n</iframe>`;
    // Replacing a preview avoids adding entries to the author's Back history.
    // A title or height change can keep the live notebook and its edits.
    if (!frame || frame.src !== url.href) {
      frame?.remove();
      frame = document.createElement('iframe');
      frame.src = url.href;
      preview.append(frame);
    }
    frame.title = label;
    frame.height = pixels;
  }
  editor.addEventListener('input', update);
  copy.onclick = async () => {
    try {
      await navigator.clipboard.writeText(html.value);
      message.textContent = 'Embed copied.';
    } catch {
      html.focus();
      html.select();
      message.textContent = 'Copy the selected HTML.';
    }
  };
  dialog.querySelector('.share-actions')!.before(editor);
  update();
}
