import { heading } from './notebook-paper.js';

const preamble = String.raw`% FlatPPL notebook. Compile main.tex with the figures directory alongside it.
\documentclass[11pt,a4paper]{article}
\usepackage[margin=20mm,top=25mm,bottom=24mm,headheight=15pt]{geometry}
\usepackage{amsmath,amssymb,graphicx,booktabs,longtable,xcolor,fancyhdr}
\definecolor{pine}{HTML}{12614F}
\definecolor{ink}{HTML}{162B2A}
\definecolor{slate}{HTML}{445E5B}
\pagestyle{fancy}\fancyhf{}
\fancyhead[L]{\sffamily\bfseries\color{pine}FlatPPL}
\fancyhead[R]{\sffamily\footnotesize\color{pine}NOTEBOOK}
\fancyfoot[R]{\sffamily\small\color{pine}\thepage}
\renewcommand{\headrule}{\color{pine}\hrule width\headwidth height .6pt}
\renewcommand{\footrulewidth}{.35pt}
\setlength{\parindent}{0pt}
\setlength{\parskip}{5pt}
\setcounter{MaxMatrixCols}{100}
\raggedbottom
\newsavebox{\equationbox}
\newcommand{\modelrow}[2]{%
  \par\smallskip\noindent
  \sbox{\equationbox}{$\displaystyle #2$}%
  \ifdim\wd\equationbox>.72\linewidth
    \if\relax\detokenize{#1}\relax\else{\sffamily\small\color{slate}#1}\par\nobreak\fi
    \ifdim\wd\equationbox>\linewidth
      \resizebox{\linewidth}{!}{\usebox{\equationbox}}%
    \else\usebox{\equationbox}\fi
  \else
    \parbox[c]{.26\linewidth}{\raggedright\sffamily\small\color{slate}\strut #1}%
    \hspace{.015\linewidth}\usebox{\equationbox}%
  \fi\par}
\newcommand{\modelnote}[1]{\par{\sffamily\small\color{slate}#1}\par}
\newcommand{\modeltitle}[1]{\par{\LARGE\bfseries #1\par}\medskip}
\newcommand{\modelhead}[1]{\section*{\color{pine}#1}}
\newcommand{\mathsfit}[1]{\mathit{#1}}
\setlength{\tabcolsep}{2.4pt}
\renewcommand{\arraystretch}{1.35}
\begin{document}
\color{ink}`;

const letters = 'αβγδεζηθικλμνξοπρςστυφχψωΓΔΘΛΞΠΣΥΦΨΩ';
const greek =
  'alpha beta gamma delta varepsilon zeta eta theta iota kappa lambda mu nu xi o pi rho varsigma sigma tau upsilon varphi chi psi omega Gamma Delta Theta Lambda Xi Pi Sigma Upsilon Phi Psi Omega'.split(
    ' '
  );
const tokens: Record<string, string> = {
  '−': '-',
  '∼': '\\sim',
  '𝒩': '\\mathcal{N}',
  ℒ: '\\mathcal{L}',
  '𝘈': 'A',
  '𝟏': '\\mathbf{1}',
  '∫': '\\int',
  '×': '\\times',
  '⋅': '\\cdot',
  '·': '\\cdot',
  '∈': '\\in',
  '∞': '\\infty',
  '≤': '\\leq',
  '≥': '\\geq',
  '≠': '\\ne',
  '→': '\\to',
  '↦': '\\mapsto',
  ℝ: '\\mathbb{R}',
  ℤ: '\\mathbb{Z}',
  ℕ: '\\mathbb{N}',
  ℂ: '\\mathbb{C}',
  '…': '\\ldots',
  '⋮': '\\vdots',
  '⋱': '\\ddots',
  '⋯': '\\cdots',
  ϕ: '\\phi',
  ϵ: '\\epsilon',
  ϑ: '\\vartheta',
  '∏': '\\prod',
  '∑': '\\sum',
  '±': '\\pm',
  '∅': '\\emptyset',
};
for (const [i, c] of [...letters].entries()) tokens[c] = greek[i] === 'o' ? 'o' : '\\' + greek[i];
const special: Record<string, string> = {
  '\\': '\\textbackslash{}',
  '~': '\\textasciitilde{}',
  '^': '\\textasciicircum{}',
};
function text(s: string) {
  // Flattened prose can contain the same invisible MathML operators as equations.
  return String(s).replace(/[\u2061\u2062]/g, '').replace(/R̂|./gu, (c) => {
    if (c === 'R̂') return '$\\hat{R}$';
    if (tokens[c]) return '$' + tokens[c] + '$';
    if (special[c]) return special[c];
    return '#$%&_{}'.includes(c) ? '\\' + c : c;
  });
}
function math(s: string) {
  return [...s]
    .map((c) => (tokens[c] ? tokens[c] + ' ' : c))
    .join('')
    .trim();
}

// The Rust renderer supplies ordinary equations. Convert only displayed overrides and results.
function render(n: Element): string {
  const k = [...n.children].map(render),
    t = (n.textContent || '').trim();
  switch (n.localName) {
    case 'math':
    case 'mrow':
    case 'mstyle':
    case 'mtd':
      return k.join(' ');
    case 'mtr':
      return k.join(' & ');
    case 'mtable':
      return '\\begin{matrix}' + k.join(' \\\\ ') + '\\end{matrix}';
    case 'msub':
      return '{' + k[0] + '}_{' + k[1] + '}';
    case 'msup':
      return '{' + k[0] + '}^{' + k[1] + '}';
    case 'msubsup':
      return '{' + k[0] + '}_{' + k[1] + '}^{' + k[2] + '}';
    case 'mfrac':
      return '\\frac{' + k[0] + '}{' + k[1] + '}';
    case 'msqrt':
      return '\\sqrt{' + k.join(' ') + '}';
    case 'mspace':
      return '\\,';
    case 'mo':
      if (t === '\u2061' || t === '\u2062') return '';
      if (t === '(' || t === '[') return '\\left' + t;
      if (t === ')' || t === ']') return '\\right' + t;
      if (t === '|') return '\\mid';
      break;
    case 'mi':
      if (n.getAttribute('mathvariant') === 'normal' || (t.length > 1 && /^[\w ]+$/.test(t)))
        return '\\mathrm{' + math(t).replaceAll('_', '\\_') + '}';
  }
  if (tokens[t]) return tokens[t];
  return /^[\p{L}\d +.−,=<>:/-]+$/u.test(t) ? math(t) : t ? '\\text{' + text(t) + '}' : '';
}
const equation = (row: any) => (row.symbols ? row.symbols.map(render).join(' ') : math(row.tex));

async function png(svg: string) {
  const url = URL.createObjectURL(new Blob([svg], { type: 'image/svg+xml' }));
  try {
    const img = new Image();
    img.src = url;
    await img.decode();
    const [, , width, height] = svg
      .match(/viewBox="([^"]+)"/)![1]
      .split(' ')
      .map(Number);
    const canvas = document.createElement('canvas');
    canvas.width = width * 3;
    canvas.height = height * 3;
    canvas.getContext('2d')!.drawImage(img, 0, 0, canvas.width, canvas.height);
    const blob = await new Promise<Blob | null>((resolve) => canvas.toBlob(resolve, 'image/png'));
    if (!blob) throw Error('Could not render a figure for LaTeX.');
    return new Uint8Array(await blob.arrayBuffer());
  } finally {
    URL.revokeObjectURL(url);
  }
}

export async function latexArchive(book: any, typeset: (source: string) => Promise<Uint8Array>) {
  const files = Object.create(null),
    out = [preamble];
  let serial = 0;
  async function image(svg: string, width: any) {
    const path = 'figures/plot-' + String(++serial).padStart(3, '0') + '.png';
    files[path] = await png(svg);
    return '\\includegraphics[width=' + width + ']{' + path + '}';
  }
  async function table(rows: any) {
    if (!rows.length) return;
    const cols = rows[0].map((c: any) => (c.math ? c : heading(String(c.text))));
    for (let start = 1; start < Math.max(2, cols.length); start += 9) {
      const select = (r: any) => [r[0], ...r.slice(start, start + 9)];
      const headers = select(cols);
      const n = headers.length;
      const head =
        headers
          .map((h) => (typeof h === 'string' ? '\\textbf{' + text(h) + '}' : '$' + equation(h) + '$'))
          .join(' & ') + ' \\\\';
      out.push(
        '\\begingroup\\sffamily' + (n > 7 ? '\\scriptsize' : '\\footnotesize'),
        '\\begin{longtable}{@{\\extracolsep{\\fill}}l' + 'r'.repeat(n - 1) + '@{}}',
        '\\toprule',
        head,
        '\\midrule\\endhead',
        '\\bottomrule\\endfoot'
      );
      for (const row of rows.slice(1)) {
        const fields = [];
        for (const c of select(row)) {
          if (c.svg) fields.push('\\raisebox{-.4\\height}{' + (await image(c.svg, n > 7 ? '30mm' : '40mm')) + '}');
          else if (c.math) fields.push('$' + equation(c) + '$');
          else fields.push(text(c.text));
        }
        out.push(fields.join(' & ') + ' \\\\');
      }
      out.push('\\end{longtable}\\endgroup');
    }
  }
  out.push('\\fancyfoot[L]{\\sffamily\\footnotesize\\color{slate}' + text(book.file) + '}');
  if (!book.rows.some((r: any) => r.kind === 'title'))
    out.push('\\modeltitle{' + text(book.file.replace(/\.flatppl$/, '').replace(/[-_]/g, ' ')) + '}');
  for (const row of book.rows) {
    if (row.warning) out.push('\\modelnote{' + text(row.warning) + '}');
    if (row.kind === 'typst') {
      // Keep arbitrary Typst markup as a typeset figure, never raw TeX.
      const path = 'figures/cell-' + String(++serial).padStart(3, '0') + '.pdf';
      files[path] = await typeset('#set page(width: 170mm, height: auto, margin: 0mm)\n' + row.text);
      out.push('\\includegraphics[width=\\linewidth]{' + path + '}\\par');
    }
    else if (row.kind === 'title') out.push('\\modeltitle{' + text(row.text) + '}');
    else if (row.kind === 'section') out.push('\\modelhead{' + text(row.text) + '}');
    else if (row.kind === 'note') out.push('\\modelnote{' + text(row.text) + '}');
    else if (row.kind === 'prose') out.push(text(row.text) + '\\par');
    else if (row.kind === 'cell' || row.kind === 'view') {
      if (row.kind === 'cell') out.push(
        row.tex || row.symbols
          ? '\\modelrow{' + text(row.label) + '}{' + equation(row) + '}'
          : '\\texttt{' + text(row.raw) + '}\\par'
      );
      for (const b of row.output) {
        if (b.kind === 'math') out.push('{\\color{pine}\\modelrow{' + text(b.label) + '}{' + equation(b) + '}}');
        else if (b.kind === 'table') await table(b.rows);
        else if (b.kind === 'figure')
          out.push(
            '\\begin{minipage}{\\linewidth}',
            '\\textbf{' +
              text(b.name) +
              '}\\quad{\\small ' +
              text(b.args.split('\n').join(' · ')) +
              '}\\par\\medskip',
            '\\centering ' + (await image(b.svg, b.plane ? '.9\\linewidth' : '.83\\linewidth')),
            '\\end{minipage}'
          );
        else if (b.kind === 'sample')
          out.push(
            '\\par{\\sffamily\\small\\color{pine}\\textbf{' +
              text(b.name) +
              '}\\hfill ' +
              text(b.info) +
              '}\\par\\nobreak'
          );
        else out.push('\\modelnote{' + text(b.text) + '}');
      }
    }
    out.push('');
  }
  out.push('\\end{document}', '');
  files['main.tex'] = new TextEncoder().encode(out.join('\n'));
  return window.FlatPPLEngine.writeArchive(files, { compression: 'deflate' });
}
