// The section list: a button in the notebook bar and a popup of headings.
// It stays out of the page flow, so the equations keep their full width.
import type { Cell } from './notation.js';

// Two sections fit on one screen. A list pays off from three.
const MIN_SECTIONS = 3;

interface Host {
  doc: HTMLElement;
  actions: HTMLElement;
  row(id: string): HTMLElement | null;
  level(cell: Cell): number;
  place(el: HTMLElement, rect: DOMRect): void;
  /** Make a section visible. Return false to stay in place. */
  open(id: string): boolean;
}

export function outline({ doc, actions, row, level, place, open }: Host) {
  const button = document.createElement('button');
  button.type = 'button';
  button.className = 'nb-command nb-sections-button';
  button.textContent = 'Sections ▾';
  button.hidden = true;
  button.setAttribute('aria-expanded', 'false');
  button.setAttribute('aria-controls', 'nb-sections');
  actions.prepend(button);
  const list = document.createElement('nav');
  list.id = 'nb-sections';
  list.className = 'nb-ui nb-popup nb-sections';
  list.setAttribute('aria-label', 'Notebook sections');
  list.hidden = true;
  document.body.append(list);

  let ids: string[] = [],
    shown = '',
    // A short last section cannot reach the top. Keep the reader's choice as
    // the current section until the page scrolls again.
    chosen = { id: '', top: -1 },
    frame = 0;
  const entries = () => [...list.querySelectorAll<HTMLButtonElement>('button')];

  function current() {
    if (chosen.id && Math.abs(doc.scrollTop - chosen.top) < 2) return chosen.id;
    const line = doc.getBoundingClientRect().top + 60;
    let found = '';
    for (const id of ids) {
      const el = row(id);
      if (!el || el.hidden) continue;
      if (el.getBoundingClientRect().top > line) break;
      found = id;
    }
    return found;
  }
  function mark() {
    const id = button.hidden ? '' : current();
    for (const el of entries()) {
      if (el.value === id) el.setAttribute('aria-current', 'location');
      else el.removeAttribute('aria-current');
    }
  }
  function close(refocus = false) {
    if (list.hidden) return false;
    list.hidden = true;
    button.setAttribute('aria-expanded', 'false');
    if (refocus) button.focus();
    return true;
  }
  function update(cells: Cell[]) {
    // Level 1 is the title of the model.
    const sections = cells.filter((c) => level(c) > 1);
    ids = sections.length < MIN_SECTIONS ? [] : sections.map((c) => c.id);
    button.hidden = !ids.length;
    if (!ids.length) {
      close();
      shown = '';
      list.replaceChildren();
      return;
    }
    const key = JSON.stringify(sections.map((c) => [c.id, c.html]));
    if (key !== shown) {
      shown = key;
      const top = Math.min(...sections.map(level));
      list.replaceChildren(
        ...sections.map((c) => {
          const page = document.createElement('template');
          page.innerHTML = c.html!;
          const heading = page.content.querySelector('h1,h2,h3,h4,h5,h6')!;
          // A link inside a button is not reachable. Keep its text.
          for (const a of heading.querySelectorAll('a')) a.replaceWith(...a.childNodes);
          const el = document.createElement('button');
          el.type = 'button';
          el.value = c.id;
          el.style.paddingInlineStart = 9 + 12 * (level(c) - top) + 'px';
          const label = document.createElement('span');
          label.append(...heading.childNodes);
          el.append(label);
          return el;
        })
      );
    }
    mark();
  }
  function visit(id: string) {
    if (!open(id)) return;
    close();
    const el = row(id);
    if (!el) return;
    el.querySelector<HTMLElement>('.nb-face')?.focus({ preventScroll: true });
    el.scrollIntoView({ block: 'start' });
    chosen = { id, top: doc.scrollTop };
    mark();
  }
  button.addEventListener('click', () => {
    if (close()) return;
    place(list, button.getBoundingClientRect());
    button.setAttribute('aria-expanded', 'true');
    mark();
    const start = list.querySelector<HTMLElement>('[aria-current]') || entries()[0];
    start.focus();
  });
  list.addEventListener('click', (e) => {
    const target = (e.target as Element).closest('button');
    if (target) visit(target.value);
  });
  list.addEventListener('keydown', (e) => {
    const all = entries(),
      at = all.indexOf(document.activeElement as HTMLButtonElement);
    const next = { ArrowDown: at + 1, ArrowUp: at - 1, Home: 0, End: all.length - 1 }[e.key];
    if (next === undefined) return;
    e.preventDefault();
    all[Math.max(0, Math.min(all.length - 1, next))].focus();
  });
  list.addEventListener('focusout', (e) => {
    // The button closes the list itself. A null target is a press on the page
    // or a change of window.
    if (e.relatedTarget && e.relatedTarget !== button && !list.contains(e.relatedTarget as Node)) close();
  });
  document.addEventListener(
    'pointerdown',
    (e) => {
      if (!list.contains(e.target as Node) && !button.contains(e.target as Node)) close();
    },
    true
  );
  doc.addEventListener('scroll', () => {
    cancelAnimationFrame(frame);
    frame = requestAnimationFrame(mark);
  });
  return { update, close };
}
