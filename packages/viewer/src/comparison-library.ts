// The desktop profile keeps typed draws, Maps and model inputs as structured
// clones. Never persist workers, compiled functions or DOM controls.
async function access<T>(mode: IDBTransactionMode, request: (store: IDBObjectStore) => IDBRequest<T>) {
  const db = await new Promise<IDBDatabase>((resolve, reject) => {
    const open = indexedDB.open('flatppl-comparisons', 1);
    open.onupgradeneeded = () => open.result.createObjectStore('comparisons');
    open.onsuccess = () => resolve(open.result);
    open.onerror = () => reject(open.error);
  });
  try {
    return await new Promise<T>((resolve, reject) => {
      const tx = db.transaction('comparisons', mode);
      const result = request(tx.objectStore('comparisons'));
      tx.oncomplete = () => resolve(result.result);
      tx.onabort = () => reject(tx.error || new Error('Could not access saved comparisons.'));
    });
  } finally {
    db.close();
  }
}

export async function saveComparison(name: string, snapshot: unknown) {
  const exists = await access('readonly', store => store.count(name));
  if (exists && !window.confirm('Replace the saved comparison “' + name + '”?')) return false;
  await access('readwrite', store => store.put(snapshot, name));
  return true;
}

export async function openComparison<T>(replace: boolean): Promise<{ name: string; data: T } | undefined> {
  const names = await access('readonly', store => store.getAllKeys());
  if (!names.length) throw new Error('No saved comparisons yet. Add a model and choose Save comparison.');
  const dialog = document.createElement('dialog');
  dialog.className = 'share-dialog';
  dialog.innerHTML = `<form method="dialog">
    <h2>Saved comparisons</h2>
    <select aria-label="Comparison" class="fp-input" style="width:100%" size="6"></select>
    ${replace ? '<p>Opening a comparison replaces the models and draws in this pane.</p>' : ''}
    <div class="share-actions">
      <button class="fp-btn fp-btn--primary" value="open">Open</button>
      <button class="fp-btn" value="cancel">Cancel</button>
      <button class="fp-btn" value="delete" style="margin-left:auto">Delete…</button>
    </div></form>`;
  const select = dialog.querySelector('select')!;
  for (const name of names) select.add(new Option(String(name)));
  select.selectedIndex = 0;
  document.body.append(dialog);
  try {
    while (select.options.length) {
      dialog.returnValue = '';
      dialog.showModal();
      await new Promise(resolve => dialog.addEventListener('close', resolve, { once: true }));
      const name = select.value;
      if (dialog.returnValue === 'open') {
        return { name, data: await access('readonly', store => store.get(name)) };
      }
      if (dialog.returnValue !== 'delete') return;
      if (window.confirm('Delete the saved comparison “' + name + '” and its draws?')) {
        await access('readwrite', store => store.delete(name));
        select.remove(select.selectedIndex);
        select.selectedIndex = 0;
      }
    }
  } finally {
    dialog.remove();
  }
}
