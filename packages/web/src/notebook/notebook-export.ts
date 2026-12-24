import * as nbNotation from './notation.js';
import * as nbResults from './results.js';
const { esc } = nbNotation;
function clean(root: HTMLElement) {
  root
    .querySelectorAll(
      '[hidden],button,.nb-ui,.nb-picker,.nb-param,.nb-actions,.nb-viewbar,.nb-generated,.nb-settings,.nb-wait,.nb-old-count,select,input,.nb-pin,.nb-inline'
    )
    .forEach((el: any) => el.remove());
  root.querySelectorAll('[id]').forEach((n: any) => n.removeAttribute('id'));
  return root;
}
function copyResult(output: any, entry: any) {
  if (!output || !entry) return;
  const clone = clean(output.cloneNode(true)),
    body = clone.querySelector('.nb-res');
  if (!body) return;
  const { used: q, spec, p, sample } = entry;
  const parts = [];
  if (q) {
    if (q.mode === 'plane' || q.mode === 'slice')
      parts.push(spec.fields[q.axis].label + ' ∈ [' + q.from + ', ' + q.to + ']');
    if (q.mode === 'plane') parts.push(spec.fields[q.other].label + ' ∈ [' + q.bottom + ', ' + q.top + ']');
    q.params.forEach((v: any, i: number) => {
      if (
        v !== '' &&
        !(i === q.axis && ['plane', 'slice'].includes(q.mode)) &&
        !(i === q.other && q.mode === 'plane')
      )
        parts.push(spec.fields[i].label + ' = ' + v);
    });
    if (q.log && q.mode === 'point') parts.push('Log likelihood');
  }
  if (sample && p.view === 'draw') parts.push('Draw ' + p.draw);
  if (parts.length)
    body.insertAdjacentHTML('afterbegin', '<div class="nb-label">' + esc(parts.join(' · ')) + '</div>');
  if (!body.textContent.trim() && !body.querySelector('svg,math')) return;
  if (entry.job || entry.pending)
    body.insertAdjacentHTML('beforeend', '<span class="nb-label">Run in progress</span>');
  return clone;
}
const q = (x: any) => JSON.stringify(String(x));
const compact = (node: any) => node.textContent.replace(/\s+/g, ' ').trim();
function mathNode(node: Element): string {
  if (!node) return '';
  const kids = Array.from(node.children, mathNode);
  const tok = compact(node);
  if (kids.length === 3 && node.children[1]?.localName === 'mtable' && node.firstElementChild!.textContent === '[')
    return kids[1].replace('delim: #none', 'delim: "["');
  if (node.localName === 'mrow' && kids[0] === '\\(' && kids.at(-1) === '\\)') return 'lr(' + kids.join(' ') + ')';
  if (['math', 'mrow', 'mtd', 'mtr', 'mstyle'].includes(node.localName)) return kids.filter(Boolean).join(' ');
  if (tok === '∫' && node.localName === 'mo') return 'integral';
  if (node.localName === 'msub' && kids[0] === 'integral') return 'integral_(' + kids[1] + ')';
  if (node.localName === 'mo' && ['+', '−', '=', '∼'].includes(tok)) return tok;
  if (node.localName === 'mi' && node.getAttribute('mathvariant') === 'normal') return 'upright(' + q(tok) + ')';
  if (node.localName === 'mtable')
    return (
      'mat(delim: #none, ' +
      Array.from(node.children, (r) => Array.from(r.children, mathNode).join(',')).join('; ') +
      ')'
    );
  if (node.localName === 'msub') return 'attach(' + kids[0] + ',br:' + kids[1] + ')';
  if (node.localName === 'msup') return 'attach(' + kids[0] + ',tr:' + kids[1] + ')';
  if (node.localName === 'mfrac') return 'frac(' + kids.join(',') + ')';
  if (node.localName === 'msqrt') return 'sqrt(' + kids.join(' ') + ')';
  if (node.localName === 'mo' && ['(', ')', '[', ']', ',', '|'].includes(tok)) return '\\' + tok;
  if (!tok) return '';
  if (node.localName === 'mo' && /^[\u2061\u2062]$/.test(tok)) return '';
  if (node.localName === 'mn' && /^[−-]?[\d.]+$/.test(tok)) return tok;
  return /^\p{L}$/u.test(tok) ? tok : q(tok);
}
// Interpolate the sampled colour grid. Keep contours, ticks and labels as vectors.
function planeImage(svg: any) {
  const tiles = [...svg.querySelectorAll('rect')].filter((n) => +n.getAttribute('x') < 500);
  const size = Math.sqrt(tiles.length);
  if (size < 2 || !Number.isInteger(size)) return;
  const source = document.createElement('canvas'),
    layer = document.createElement('canvas');
  source.width = source.height = size;
  const pixels = source.getContext('2d')!;
  tiles.forEach((rect, i) => {
    pixels.fillStyle = rect.getAttribute('fill');
    pixels.fillRect(Math.floor(i / size), size - 1 - (i % size), 1, 1);
    rect.remove();
  });
  layer.width = size * 32;
  layer.height = size * 20;
  layer.getContext('2d')!.drawImage(source, 0, 0, layer.width, layer.height);
  const img = document.createElementNS(svg.namespaceURI, 'image');
  const dx = 400 / (size - 1),
    dy = 224 / (size - 1);
  for (const [k, v] of Object.entries({
    x: 76 - dx / 2,
    y: 23 - dy / 2,
    width: 400 + dx,
    height: 224 + dy,
    preserveAspectRatio: 'none',
    href: layer.toDataURL(),
  }))
    img.setAttribute(k, String(v));
  svg.prepend(img);
  const ylabel = svg.querySelector('text[y="12"]');
  if (ylabel) {
    ylabel.setAttribute('transform', 'translate(0 135) rotate(-90)');
    ylabel.setAttribute('x', '0');
    ylabel.setAttribute('y', '0');
    ylabel.setAttribute('text-anchor', 'middle');
  }
  svg.setAttribute('viewBox', '-20 1 645 302');
}
function svgImage(svg: any) {
  const s = svg.cloneNode(true),
    hist = s.classList.contains('nb-hist'),
    plane = svg.closest('.nb-plane');
  s.querySelectorAll('title,rect[fill="transparent"]').forEach((el: any) => el.remove());
  s.setAttribute('xmlns', 'http://www.w3.org/2000/svg');
  s.setAttribute('font-family', 'Noto Sans, Helvetica Neue, Arial, Libertinus Serif');
  s.setAttribute('viewBox', hist ? '-5 0 238 78' : plane ? '-13 -7 639 306' : '-28 0 630 217');
  for (const n of s.querySelectorAll('path,polyline,rect,text')) {
    if (n.tagName === 'path' && !n.classList.contains('nb-trace-line')) {
      n.setAttribute('stroke', plane ? 'white' : hist ? '#6a8781' : '#cbdad4');
      n.setAttribute('stroke-width', plane ? '1.35' : '1');
      n.setAttribute('fill', 'none');
    } else if (n.classList.contains('nb-trace-line')) {
      n.setAttribute('fill', 'none');
      n.setAttribute('stroke', '#0d715f');
      n.setAttribute('stroke-width', '2.8');
    } else if (n.tagName === 'text') {
      n.setAttribute('fill', '#254842');
      n.setAttribute('font-size', hist ? '18' : '15');
      n.textContent = n.textContent
        .replace(/\[(\d+)\]/g, (_: any, v: any) => [...v].map((c) => '₀₁₂₃₄₅₆₇₈₉'[c]).join(''))
        .replace(/-(?=\d)/g, '−');
      if (hist) {
        n.setAttribute('y', '69');
        n.setAttribute('text-anchor', 'middle');
      }
    } else if (hist) n.setAttribute('fill', '#16806c');
    else if (plane) {
      const t = (235 - Number(n.getAttribute('fill').match(/\d+/)[0])) / 214;
      n.setAttribute('fill', 'rgb(' + [233 - 224 * t, 245 - 149 * t, 238 - 154 * t].map(Math.round).join(',') + ')');
    }
  }
  if (plane) planeImage(s);
  if (hist) {
    const ticks = [...s.querySelectorAll('text')];
    let edge = -5;
    for (const tick of ticks) {
      const half = tick.textContent.length * 5,
        x = Math.min(231 - half, Math.max(half - 4, +tick.getAttribute('x')));
      if (x - half < edge) {
        tick.previousElementSibling.remove();
        tick.remove();
      } else {
        tick.setAttribute('x', x);
        edge = x + half + 4;
      }
    }
  }
  return s.outerHTML;
}
function table(t: HTMLTableElement) {
  const rows = [...t.rows].map((r) =>
    Array.from(r.cells, (td) => {
      const svg = td.querySelector('svg'),
        symbol = td.querySelector('math');
      return svg
        ? { svg: svgImage(svg) }
        : symbol
          ? { math: mathNode(symbol), symbols: [symbol] }
          : { text: compact(td) };
    })
  );
  if (!t.tHead && t.classList.contains('nb-draw-data')) rows.unshift([{ text: 'Quantity' }, { text: 'Value' }]);
  return { kind: 'table', rows };
}
function results(root: Element) {
  if (root.matches('.nb-annotation')) return [{ kind: 'note', text: compact(root) }];
  const out = [];
  const curve = root.querySelector('.nb-curve'),
    dims = root.querySelector('.nb-dim');
  const which =
    '.nb-pin-head,.nb-label,.nb-stathead,.nb-stale,.nb-flag,.nb-problems,.nb-warning,table,.nb-curve,.nb-formula,math,code';
  for (const n of root.querySelectorAll(which)) {
    if (n.parentElement?.closest(which) || !compact(n)) continue;
    if (n.matches('table')) out.push(table(n));
    else if (n.matches('.nb-curve')) {
      const name = compact(n.querySelector('strong'));
      const args = root.querySelector('.nb-label')?.textContent.split(' · ').join('\n') || '';
      out.push({ kind: 'figure', name, args, plane: n.matches('.nb-plane'), svg: svgImage(n.querySelector('svg')) });
    } else if (n.matches('.nb-stathead')) {
      const diag = root.querySelector('.nb-diagnostics');
      out.push({ kind: 'sample', name: compact(n.firstElementChild), info: diag ? compact(diag) : '' });
      if (n.querySelector('.nb-stale')) out.push({ kind: 'warning', text: 'Stale' });
    } else if (n.matches('math,.nb-formula')) {
      const symbols = n.matches('math') ? [n] : [...n.querySelectorAll('math')];
      const math = symbols.map(mathNode).join(' ');
      const label =
        dims && compact(dims).includes('×')
          ? compact(dims) + ' matrix'
          : dims
            ? compact(dims)
            : n.closest('.nb-substitution')
              ? 'Expanded expression'
              : n.closest('.nb-expanded')
                ? ''
                : 'Result';
      out.push({ kind: 'math', math, label, symbols });
    } else if (!curve || !n.matches('.nb-label')) {
      out.push({
        kind: n.matches('.nb-stale,.nb-flag,.nb-warning') ? 'warning' : 'note',
        text: n.matches('code') && dims ? compact(dims) + ' · ' + compact(n) : compact(n),
      });
    }
  }
  return out;
}

function snapshot(env: any, strip: any) {
  const rows = [];
  if (!strip.hidden) {
    const ctx = strip.cloneNode(true);
    ctx.querySelectorAll('button').forEach((n: any) => n.remove());
    for (const n of ctx.querySelectorAll('input')) n.replaceWith(n.value);
    rows.push({ kind: 'note', text: Array.from(ctx.children, compact).join(' · ') });
  }
  for (const row of env.article.querySelectorAll('.nb-cell:not([hidden]), .nb-cell[data-setup=closed]')) {
    if (row.dataset.extra) {
      const body = row.querySelector('.nb-extra-body');
      const kind = row.dataset.extra;
      const warning = body.querySelector('.nb-stale,.nb-warning,.nb-wait')?.textContent;
      if (kind === 'typst') rows.push({ kind, text: body.dataset.source, warning });
      else if (kind === 'markdown') rows.push({ kind: 'prose', text: body.dataset.source, warning });
      else rows.push({ kind: 'view', output: results(clean(body.cloneNode(true))), warning });
      continue;
    }
    const c = env.model.byName.get(row.dataset.cell);
    if (!c) continue;
    const face = clean(row.querySelector('.nb-face').cloneNode(true));
    if (c.type === 'doc') {
      for (const n of face.querySelector('.nb-prose')?.children || []) {
        if (!compact(n)) continue;
        rows.push({
          kind: n.matches('h1') ? 'title' : n.matches('h2,h3,h4,h5,h6') ? 'section' : 'prose',
          text: compact(n),
        });
      }
      continue;
    }
    const label = face.querySelector('.nb-comment');
    const math = c.math?.typst;
    const output = [...face.querySelectorAll('.nb-annotation')].flatMap(results);
    const grid = row.querySelector(':scope > .fp-data');
    if (grid) {
      const t = grid.querySelector('table').cloneNode(true) as HTMLTableElement;
      const body = t.tBodies[0];
      if (!grid.classList.contains('fp-data-all') && body.rows.length > 3) {
        output.push({ kind: 'note', text: 'First 3 of ' + body.rows.length + ' rows' });
        for (const tr of [...body.rows].slice(3)) tr.remove();
      }
      output.push(table(t));
    }
    for (const n of row.querySelectorAll(':scope>.nb-expanded,:scope>.nb-snapshot')) {
      const clone = n.cloneNode(true);
      clone.classList.remove('nb-ui');
      output.push(...results(clean(clone)));
    }
    const result = copyResult(row.querySelector('.nb-output'), nbResults.visible.get(row.dataset.cell));
    if (result) output.push(...results(result));
    rows.push({
      kind: 'cell',
      label: [face.querySelector<HTMLElement>('.nb-line')?.dataset.range, label && compact(label)]
        .filter(Boolean)
        .join(' · '),
      math,
      tex: c.math?.tex,
      raw: math ? undefined : c.raw,
      output,
    });
  }
  const key = (env.model.rust.notation || []).filter(
    (n: any) => n.name.startsWith('alias:') || n.name.startsWith('@') || n.name === 'Mix' || n.name === 'iid'
  );
  if (key.length) {
    rows.push({ kind: 'section', text: 'Notation' });
    for (const n of key) {
      const note = document.createElement('template');
      note.innerHTML = n.note;
      rows.push({ kind: 'cell', label: note.content.textContent, math: n.typst, tex: n.tex, output: [] });
    }
  }
  return { file: env.model.path.split('/').pop(), rows };
}
function download(url: string, name: string) {
  const link = document.createElement('a');
  link.download = name;
  link.href = url;
  link.click();
  setTimeout(() => URL.revokeObjectURL(url), 30000);
}
function preview(url: string, name: string) {
  const dialog = document.createElement('dialog');
  dialog.className = 'nb-paper';
  dialog.setAttribute('aria-label', 'PDF preview');
  dialog.innerHTML =
    '<header><strong>' +
    esc(name) +
    '</strong><a>Download PDF</a><button type="button" aria-label="Close preview">×</button></header><iframe title="Notebook PDF"></iframe>';
  const link = dialog.querySelector('a')!;
  link.download = name;
  link.href = url;
  dialog.querySelector('button')!.onclick = () => dialog.close();
  dialog.querySelector('iframe')!.src = url + '#navpanes=0';
  dialog.onclose = () => {
    dialog.remove();
    URL.revokeObjectURL(url);
  };
  document.body.append(dialog);
  dialog.showModal();
}
let worker: Worker | null, template: string;
let queue: Promise<unknown> = Promise.resolve();
function compile(source: string) {
  const job = queue.then(() => compileOne(source));
  queue = job.catch(() => {});
  return job;
}
function compileOne(source: string) {
  return new Promise<Uint8Array<ArrayBuffer>>((resolve, reject) => {
    worker ??= new Worker('./notebook-worker.js', { type: 'module' });
    const fail = (msg: any) => {
      worker?.terminate();
      worker = null;
      reject(Error(msg));
    };
    worker.onerror = () => fail('The PDF compiler could not start. Retry online or download the Typst file.');
    worker.onmessage = ({ data }: any) => (data.error ? fail(data.error) : resolve(data.pdf));
    worker.postMessage({ source, controlled: !!navigator.serviceWorker?.controller });
  });
}
export async function previewTypst(text: string, body: HTMLElement) {
  const source = '#set page(width: 154mm, height: auto, margin: 4mm)\n' + text;
  body.textContent = 'Typesetting…';
  try {
    const render = window.__FLATPPL_CONFIG__?.renderTypst;
    if (render) {
      const svg = await render(source);
      if (!body.isConnected) return;
      // Use an image, keeping typeset content outside the editor's DOM.
      const image = new Image();
      image.alt = text;
      image.src = URL.createObjectURL(new Blob([svg], { type: 'image/svg+xml' }));
      try {
        await image.decode();
        body.replaceChildren(image);
      } finally { URL.revokeObjectURL(image.src); }
      return;
    }
    const pdf = await compile(source);
    if (!body.isConnected) return;
    const url = URL.createObjectURL(new Blob([pdf], { type: 'application/pdf' }));
    const frame = document.createElement('iframe');
    frame.title = 'Typeset cell';
    frame.src = url + '#toolbar=0&navpanes=0&view=FitH';
    frame.onload = () => URL.revokeObjectURL(url);
    body.replaceChildren(frame);
  } catch (error: any) {
    body.textContent = error.message;
  }
}
async function exportVisible(cmd: string, env: any, strip: any) {
  const book = snapshot(env, strip);
  if (env.host.saveExport) return env.host.saveExport(book, cmd);
  const name = book.file.replace(/\.flatppl$/, '');
  if (cmd === 'tex-zip') {
    const { latexArchive } = await import(new URL('notebook-latex.js', document.baseURI).href);
    const bytes = await latexArchive(book, compile);
    return download(URL.createObjectURL(new Blob([bytes], { type: 'application/zip' })), name + '-latex.zip');
  }
  const { paper } = await import(new URL('notebook-paper.js', document.baseURI).href);
  if (!template) {
    const response = await fetch('./notebook-paper.typ');
    if (!response.ok) throw Error('The Typst template is unavailable.');
    template = await response.text();
  }
  const source = paper(book, template);
  if (cmd === 'typ')
    return download(URL.createObjectURL(new Blob([source], { type: 'text/plain;charset=utf-8' })), name + '.typ');
  const pdf = await compile(source);
  const url = URL.createObjectURL(new Blob([pdf], { type: 'application/pdf' }));
  if (cmd === 'preview-pdf') preview(url, name + '.pdf');
  else download(url, name + '.pdf');
}
export { copyResult, exportVisible };
export const pdfReady = () => !!worker;
