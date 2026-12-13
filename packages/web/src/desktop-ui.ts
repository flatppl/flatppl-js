// Loaded by the desktop host only. All labels, filenames and commit messages
// come from the user's project. Render them as text, never as markup.
const desktop = window.FlatPPLDesktop;

function chooser(title: string, placeholder: string) {
  const dialog = document.createElement('dialog');
  dialog.className = 'share-dialog run-library';
  dialog.innerHTML = `<header><h2></h2><button class="fp-btn" aria-label="Close">Close</button></header>
    <input type="search" class="fp-input" autofocus>
    <div class="run-list"></div>
    <p role="status"></p><footer class="share-actions"></footer>`;
  dialog.querySelector('h2')!.textContent = title;
  dialog.querySelector('button')!.onclick = () => dialog.close();
  const search = dialog.querySelector('input')!;
  search.placeholder = placeholder;
  search.setAttribute('aria-label', placeholder);
  const list = dialog.querySelector<HTMLElement>('.run-list')!;
  const status = dialog.querySelector('p')!;
  const footer = dialog.querySelector('footer')!;
  const selected = new Set<string>();
  let analyze: HTMLButtonElement | undefined;
  const prior = new Set<string>();
  const add = action(footer, 'Add to compare', async () => {});
  add.classList.add('fp-btn--primary');
  add.disabled = true;
  function selection() {
    add.disabled = !selected.size || [...selected].some(id => prior.has(id));
    add.title = add.disabled && selected.size ? 'Use Analyze for prior draws.' : '';
    if (analyze) analyze.disabled = !selected.size;
    add.textContent = 'Add to compare' + (selected.size ? ' (' + selected.size + ')' : '');
  }
  function refresh() {
    selection();
    const query = search.value.toLowerCase().trim().split(/\s+/);
    let count = 0;
    for (const row of list.querySelectorAll<HTMLElement>('.run-row')) {
      row.hidden = !query.every(q => row.dataset.search!.includes(q));
      if (!row.hidden) count++;
    }
    status.textContent = count ? '' : list.childElementCount ? 'No matching results.' : 'No saved runs yet. Open a run folder or save a sample.';
  }
  search.oninput = refresh;
  function action(parent: HTMLElement, label: string, fn: () => Promise<any>) {
    const button = document.createElement('button');
    button.className = 'fp-btn';
    button.type = 'button';
    button.textContent = label;
    button.onclick = () => { void execute(button, fn); };
    parent.append(button);
    return button;
  }
  async function execute(button: HTMLButtonElement, fn: () => Promise<any>) {
    button.disabled = true;
    status.textContent = 'Loading…';
    try {
      await fn();
      refresh();
    } catch (e: any) {
      status.textContent = String(e.message || e).replace(/^Error invoking remote method '[^']+': Error: /, '');
    } finally {
      button.disabled = false;
      selection();
    }
  }
  function entry(id: string, label: string, detail: string, index = '', comparable = true) {
    const row = document.createElement('div');
    row.className = 'run-row';
    row.dataset.search = [label, detail, index].join(' ').toLowerCase();
    const text = document.createElement('label');
    const check = document.createElement('input');
    check.type = 'checkbox';
    if (!comparable) prior.add(id);
    check.setAttribute('aria-label', label);
    check.onchange = () => {
      if (check.checked) selected.add(id);
      else selected.delete(id);
      refresh();
    };
    const lines = document.createElement('span');
    const head = document.createElement('strong');
    head.textContent = label;
    const sub = document.createElement('small');
    sub.textContent = detail;
    lines.append(head, sub);
    text.append(check, lines);
    row.append(text);
    list.append(row);
    row.draggable = comparable;
    row.ondragstart = e => {
      e.dataTransfer?.setData('application/x-flatppl-run', id);
      check.checked = true;
      selected.add(id);
      refresh();
    };
    return row;
  }
  function accept(fn: (ids: string[]) => Promise<void>) {
    add.onclick = () => { void execute(add, async () => { await fn([...selected]); dialog.close(); }); };
    add.ondragover = e => { if (e.dataTransfer?.types.includes('application/x-flatppl-run')) e.preventDefault(); };
    add.ondrop = e => { e.preventDefault(); add.click(); };
  }
  function analysis(fn: (ids: string[]) => Promise<void>) {
    analyze = action(footer, 'Analyze', async () => { await fn([...selected]); dialog.close(); });
    analyze.classList.add('fp-btn--primary');
    add.classList.remove('fp-btn--primary');
    footer.prepend(analyze);
  }
  dialog.onclose = () => dialog.remove();
  document.body.append(dialog);
  dialog.showModal();
  return {dialog, search, entry, analysis, action, accept, selected, status, refresh, footer};
}

export async function runs(open: (run: any) => Promise<void>, compare: (runs: any[]) => Promise<void>, analyze: (runs: any[], ids: string[]) => Promise<void>) {
  const records = await desktop.listRuns();
  const ui = chooser('Run library', 'Search project, quantity, input, sampler or commit');
  ui.action(ui.footer, 'Open run folder…', async () => {
    const record = await desktop.openRun();
    if (record) { await open(record); ui.dialog.close(); }
  });
  for (const {id, name, summary} of records) {
    const models = summary.models;
    const detail = models.map((m: any) =>
      [m.project, m.file, m.target, m.method, m.draws ? m.draws.toLocaleString('en-US') + ' draws' : '', m.commit?.slice(0, 9)].filter(Boolean).join(' · ')).join('\n');
    const row = ui.entry(id, name, new Date(summary.createdAt).toLocaleDateString() + ' · ' + detail,
      JSON.stringify(models), !models.some((m: any) => m.method === 'Prior'));
    ui.action(row, 'Open', async () => { await open(await desktop.openRun(id)); ui.dialog.close(); });
    ui.action(row, desktop.revealLabel, () => desktop.showRun(id));
    const remove = ui.action(row, 'Forget', async () => {
      await desktop.forgetRun(id);
      ui.selected.delete(id);
      row.remove();
    });
    remove.title = 'Remove this entry from the library. Keep the folder on disk.';
  }
  const read = (ids: string[]) => Promise.all(ids.map(id => desktop.openRun(id)));
  ui.analysis(async ids => analyze(await read(ids), ids));
  ui.accept(async ids => compare(await read(ids)));
  ui.refresh();
}

export async function history(path: string, compare: (refs: string[]) => Promise<void>) {
  const ui = chooser('Git history · ' + path.split('/').pop(), 'Search commits, tags, branches or dates');
  ui.entry('working', 'Working copy', 'Current model and inputs, including unsaved edits');
  const more = ui.action(ui.footer, 'Earlier commits', load);
  let offset = 0;
  async function load() {
    const page = await desktop.history(path, offset);
    for (const c of page.commits) {
      ui.entry(c.sha, c.subject || '(no subject)', [c.sha.slice(0, 9), c.date, c.refs].filter(Boolean).join(' · '), c.sha);
    }
    more.hidden = !page.more;
    offset += page.commits.length;
    ui.refresh();
  }
  ui.action(ui.footer, 'Add revision…', async () => {
    const ref = (await desktop.promptName('Commit, tag or branch', 'HEAD'))?.trim();
    if (!ref) return;
    await compare([await desktop.revision(path, ref)]);
    ui.dialog.close();
  });
  ui.accept(compare);
  more.disabled = true;
  try {
    await load();
    ui.status.textContent = 'Repository history includes input changes. Select revisions to compare without checking them out.';
  } catch (e: any) {
    ui.status.textContent = e.message.replace(/^Error invoking remote method '[^']+': Error: /, '');
    more.hidden = true;
  } finally { more.disabled = false; }
}
