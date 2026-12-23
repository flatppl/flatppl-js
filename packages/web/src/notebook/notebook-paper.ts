// Both downloads use this layout. Only notebook math gets math syntax.
const quote = (s: any) => JSON.stringify(String(s).replace(/[\x00-\x08\x0b\x0c\x0e-\x1f]/g, ''));
const serial = (n: any) => String(n).padStart(2, '0');
function math(s: any) {
  const tokens = String(s).replace(/"(?:\\.|[^"\\])*"|\\[^\n]|#none\b/g, '');
  if (/["$#\\]|\/\/|\/\*/.test(tokens)) return 'raw(' + quote(s) + ')';
  return '$' + s + '$';
}
function formula(row: any) {
  const f = String(row.math);
  // Keep a marked relation such as attach(∼, t: "iid") intact. An
  // equality inside its right-hand sum belongs to the lower limit.
  const op = f.match(/^([^=∼∈]+? [=∼∈]) (.+)$/);
  const parts = op ? math(op[1]) + ', rhs: ' + math(op[2]) : math(f);
  return '#formula(' + quote(row.label) + ', ' + parts + (row.output.length ? ', keep: true' : '') + ')';
}

export function heading(h: string) {
  if (/^Q0?\.\d+$/.test(h)) return +(+h.slice(1) * 100).toPrecision(10) + '%';
  return (
    new Map([
      ['variate', 'Parameter'],
      ['mean', 'Mean'],
      ['std', 'SD'],
      ['ess', 'ESS'],
      ['median', 'Median'],
      ['mcse', 'MCSE'],
      ['histogram', 'Distribution'],
    ]).get(h) || h
  );
}
function cell(c: any) {
  if (c.svg) return 'image(bytes(' + quote(c.svg) + '), format: "svg", width: 100%)';
  if (c.math) return 'fit(' + math(c.math) + ')';
  return 'fit(' + quote(c.text) + ')';
}
function table(rows: any) {
  if (!rows.length || !rows[0].length) return '';
  const titles = rows[0].map((c: any) => (c.math ? c : heading(String(c.text))));
  // Repeat the parameter name in each group of a wide table.
  const chunks = [];
  for (let start = 1; start < Math.max(2, titles.length); start += 9) {
    const select = (r: any) => [r[0], ...r.slice(start, start + 9)];
    const headers = select(titles);
    const widths = headers.map((h, i) =>
      h === 'Distribution' ? (headers.length > 7 ? '32mm' : '43mm') : i === 0 ? '1.65fr' : '1fr'
    );
    const cells = rows.slice(1).map((r: any) => '  ' + select(r).map(cell).join(', '));
    chunks.push(
      '#results((' +
        widths.join(', ') +
        ',), (' +
        headers.map((h) => (typeof h === 'string' ? quote(h) : cell(h))).join(', ') +
        ',),\n' +
        cells.join(',\n') +
        '\n)'
    );
  }
  return chunks.join('\n\n');
}

const indexLabel = (s: any) =>
  String(s)
    .replace(/\[(\d+)\]/g, (_, n) => [...n].map((c) => '₀₁₂₃₄₅₆₇₈₉'[c]).join(''))
    .replace(/-(?=\d)/g, '−');
function prose(s: any) {
  // Keep the plain text literal. Restore inline code and emphasis in model notes.
  const parts = String(s).split(/(\x60[^\x60]+\x60|\*\*[^*]+\*\*|\*[^*]+\*)/g);
  return (
    '#prose(' +
    parts
      .map((p, i) =>
        i % 2 === 0 ? quote(p) : p.startsWith('**') ? 'strong(' + quote(p.slice(2, -2)) + ')'
          : (p[0] === '*' ? 'emph' : 'raw') + '(' + quote(p.slice(1, -1)) + ')'
      )
      .join(' + ') +
    ')'
  );
}
export function paper({ file, rows }: any, layout: string) {
  const title =
    rows.find((r: any) => r.kind === 'title')?.text ||
    String(file)
      .replace(/\.flatppl$/, '')
      .replace(/[-_]/g, ' ');
  const out = ['#let model-title = ' + quote(title), '#let model-file = ' + quote(file), layout];
  let section = 0,
    figure = 0;
  if (!rows.some((r: any) => r.kind === 'title')) out.push('#title(model-title)');
  for (const row of rows) {
    if (row.warning) out.push('// ' + String(row.warning).replace(/[\r\n]/g, ' '), '#note(' + quote(row.warning) + ')');
    if (row.kind === 'typst') out.push('#[\n' + row.text + '\n]');
    else if (row.kind === 'title') out.push('#title(' + quote(row.text) + ')');
    else if (row.kind === 'section') out.push('#section(' + quote(serial(++section)) + ', ' + quote(row.text) + ')');
    else if (row.kind === 'prose') {
      const blocks = row.text.split(/^#{1,6}[ \t]+(.+)$/gm);
      blocks.forEach((text: string, i: number) => {
        if (i % 2) out.push('#section(' + quote(serial(++section)) + ', ' + quote(text) + ')');
        else if (text.trim()) out.push(prose(text.trim()));
      });
    }
    else if (row.kind === 'note') out.push('#note(' + quote(row.text) + ')');
    else if (row.kind === 'cell' || row.kind === 'view') {
      if (row.kind === 'cell') out.push(row.math ? formula(row) : '#raw(' + quote(row.raw) + ', block: true)');
      for (const b of row.output) {
        if (b.kind === 'figure')
          out.push(
            '#figure(' +
              quote(serial(++figure)) +
              ', ' +
              quote(b.name) +
              ', ' +
              quote(indexLabel(b.args)) +
              ', ' +
              quote(b.svg) +
              (b.plane ? ', plane: true' : '') +
              ')'
          );
        else if (b.kind === 'sample') out.push('#sample(' + quote(b.name) + ', ' + quote(b.info) + ')');
        else if (b.kind === 'math') out.push('#value(' + quote(b.label) + ', ' + math(b.math) + ')');
        else if (b.kind === 'table') out.push(table(b.rows));
        else if (b.kind === 'warning') out.push('#warning(' + quote(b.text) + ')');
        else out.push('#note(' + quote(indexLabel(b.text)) + ')');
      }
    }
  }
  return out.join('\n\n') + '\n';
}
