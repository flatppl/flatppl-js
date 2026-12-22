// @flatppl/viewer — doc-comment rendering for hover tooltips.
//
// FlatPPL doc-comments (% / %%%) carry a `markup` tag (`md` for
// CommonMark+math, `typ` for Typst); the parser surfaces them on
// each binding as `{ markup, lines }`. This module turns that into
// HTML for the DAG-view tooltip (and is reused by the VS Code
// extension's hover provider on the Node side — see
// packages/vscode-extension/extension.ts).
//
// Renderer choices:
//   - Markdown skeleton: `marked` (CommonMark + GFM, ~37 KB minified).
//   - Math:              `temml` (LaTeX → MathML, ~57 KB minified, no
//                        fonts required — modern browsers ship MathML
//                        Core).
//   - Typst:             no client-side renderer ships; we surface
//                        the literal source inside <pre>. The VS Code
//                        hover handles `typ` separately via a
//                        ```typst fenced code block (Tinymist
//                        highlights when installed).
//
// The math grammar is the Pandoc convention: `$inline$` and
// `$$display$$`. Math tokens are added via a marked extension so
// they survive the CommonMark pipeline without being chewed up as
// emphasis (`*x*`) or being HTML-escaped before Temml sees them.

import { Marked, type MarkedExtension } from 'marked';
import * as temmlNs from 'temml';

// Temml's CJS export shape is `{ default: { renderToString, ... } }`
// under esbuild's bundle; the ESM default is the renderer namespace
// itself. Normalize so we always call the same object.
const temml: { __renderToMathMLTree: (tex: string, opts?: any) => any } =
  (temmlNs as any).default ?? (temmlNs as any);

/** Estimated advance width, in em, of a rendered MathML node. */
function symbolWidth(node: any): number {
  if (typeof node.text === 'string') {
    let width = 0;
    for (const ch of node.text) {
      if (/[\u200b-\u200f\u2060-\u2064]/.test(ch)) continue;
      width += /[a-zα-ω]/.test(ch) ? 0.56 : /\d/.test(ch) ? 0.5 : 0.92;
    }
    return width;
  }
  const parts: number[] = (node.children || []).map(symbolWidth);
  const [base = 0, ...scripts] = parts;
  switch (node.type) {
    case 'mover': case 'munder': case 'munderover': return base;
    case 'mfrac': return Math.max(...parts);
    case 'msub': case 'msup': return base + 0.7 * scripts[0];
    case 'msubsup': return base + 0.7 * Math.max(...scripts);
    default: return parts.reduce((a, b) => a + b, 0);
  }
}

/** Temml scales a wide accent by a `tml-tilde-N` or `tml-hat-N` class, because
 *  Chromium does not stretch it. Temml 0.14.1 measures the source text of the
 *  base, so `\Lambda` counts as seven characters and takes the widest class.
 *  Choose the class from the rendered symbols, with Temml's own thresholds. */
function fitWideAccents(node: any): void {
  for (const child of node.children || []) fitWideAccents(child);
  if (node.type !== 'mover' && node.type !== 'munder') return;
  const [base, accent] = node.children;
  const at = (accent?.classes || []).findIndex((c: string) => /^tml-(?:tilde|hat)-\d$/.test(c));
  if (at < 0) return;
  const width = symbolWidth(base);
  const step = width <= 1 ? 1 : width < 1.6 ? 2 : width < 2.5 ? 3 : 4;
  const kind = accent.classes[at].slice(0, -1);
  // The natural tilde already covers one symbol, so Temml has no `tilde-1`.
  if (step === 1 && kind === 'tml-tilde-') accent.classes.splice(at, 1);
  else accent.classes[at] = kind + step;
}

function renderTexSafe(tex: string, displayMode: boolean): string {
  try {
    const tree = temml.__renderToMathMLTree(tex, { displayMode, throwOnError: false, trust: false });
    fitWideAccents(tree);
    return tree.toMarkup();
  } catch (err) {
    // Temml's `throwOnError: false` already swallows parse errors and
    // returns an inline error node; this catch covers anything else
    // (loader failure, malformed Unicode) so a single bad doc-comment
    // doesn't blank the whole tooltip.
    return '<span class="tml-error">' + escapeHtml(tex) + '</span>';
  }
}

function escapeHtml(s: string): string {
  return s.replace(/[&<>"']/g, (c) => {
    switch (c) {
      case '&': return '&amp;';
      case '<': return '&lt;';
      case '>': return '&gt;';
      case '"': return '&quot;';
      default:  return '&#39;';
    }
  });
}

// `marked` extension wiring math at the tokenizer level. Display
// math (`$$…$$`) is a block token so it can span lines; inline math
// is an inline token. Both render via Temml at the renderer step.
function mathExtension(): MarkedExtension {
  return {
    extensions: [
      {
        name: 'mathBlock',
        level: 'block',
        start(src: string) {
          const i = src.indexOf('$$');
          return i < 0 ? undefined : i;
        },
        tokenizer(src: string) {
          const m = /^\$\$([\s\S]+?)\$\$/.exec(src);
          if (!m) return undefined;
          return {
            type: 'mathBlock',
            raw: m[0],
            text: m[1].trim(),
          } as any;
        },
        renderer(token: any) {
          return renderTexSafe(token.text, /* displayMode */ true);
        },
      },
      {
        name: 'mathInline',
        level: 'inline',
        start(src: string) {
          const i = src.indexOf('$');
          return i < 0 ? undefined : i;
        },
        tokenizer(src: string) {
          // Reject `$$` (handled by the block tokenizer) and require
          // a non-empty body that doesn't span newlines — keeps the
          // delimiter tight so a single stray `$` in prose doesn't
          // eat the rest of a paragraph.
          if (src.startsWith('$$')) return undefined;
          const m = /^\$([^$\n]+?)\$/.exec(src);
          if (!m) return undefined;
          return {
            type: 'mathInline',
            raw: m[0],
            text: m[1],
          } as any;
        },
        renderer(token: any) {
          return renderTexSafe(token.text, /* displayMode */ false);
        },
      },
    ],
  };
}

// Documents can come from uploads, URL-loaded models, or doc comments. Keep
// their renderer local, escape raw HTML, and allow only web/mail destinations.
// Marked's default URL renderer escapes attributes but does not reject scripts.
const marked = new Marked();

function safeDestination(href: string, image: boolean): boolean {
  // An HTML entity before the first path/query/fragment delimiter could hide
  // a scheme character or colon. Refuse that ambiguous prefix. Entities in
  // ordinary path/query text retain Marked's normal CommonMark rendering.
  if (href.split(/[/?#]/, 1)[0].includes('&')) return false;
  try {
    const protocol = new URL(href, 'https://flatppl.invalid/').protocol;
    return protocol === 'http:' || protocol === 'https:'
      || (!image && protocol === 'mailto:');
  } catch (_) {
    return false;
  }
}

/** Web hosts can require consent before a document assigns an image URL.
 *  Node exports and hosts with their own resource policy retain their renderer. */
function documentImageUrl(href: string): string | null {
  if (!safeDestination(href, true)) return null;
  const approve = typeof window !== 'undefined' && window.__FLATPPL_CONFIG__?.approveDocumentImage;
  if (!approve) return href;
  const url = new URL(href, document.baseURI).href;
  return approve(url) ? url : null;
}

/** Rust math articles carry Markdown images too. A template is inert: inspect
 *  its images before inserting any of them in the live document. */
export function documentHtml(html: string): string {
  if (!html.includes('<img') || typeof window === 'undefined' || !window.__FLATPPL_CONFIG__?.approveDocumentImage) return html;
  const template = document.createElement('template');
  template.innerHTML = html;
  for (const image of template.content.querySelectorAll('img')) {
    const url = documentImageUrl(image.getAttribute('src') || '');
    image.removeAttribute('srcset');
    if (url) image.setAttribute('src', url);
    else image.replaceWith(document.createTextNode(image.alt));
  }
  return template.innerHTML;
}

let _mathWired = false;
function ensureMarkedConfigured() {
  if (_mathWired) return;
  marked.use(mathExtension());
  marked.use({ renderer: {
    html({ text }) { return escapeHtml(text); },
    // A ```math fence is display math (GitHub's convention; what the Rust
    // Markdown export writes for every equation). Other fences keep marked's
    // default rendering.
    code(token: any) {
      if (token.lang === 'math') return renderTexSafe(token.text, /* displayMode */ true);
      return false;
    },
    link(token) {
      if (safeDestination(token.href, false)) return false;
      return this.parser.parseInline(token.tokens);
    },
    image(token) {
      if (safeDestination(token.href, true)) return false;
      const text = token.tokens
        ? this.parser.parseInline(token.tokens, this.parser.textRenderer) : token.text;
      return escapeHtml(text);
    },
  } });
  // Multi-line doc-comments rarely intend hard line breaks; treat the
  // collected `lines` array as standard CommonMark paragraphs.
  marked.setOptions({ gfm: true, breaks: false });
  _mathWired = true;
}

export interface DocComment {
  markup: string;
  lines: string[];
}

/** Render a doc-comment to an HTML fragment. Returns null when there
 *  is no content to show. */
export function renderDoc(doc: DocComment | null | undefined): string | null {
  if (!doc || !doc.lines || doc.lines.length === 0) return null;
  ensureMarkedConfigured();
  const text = doc.lines.join('\n');
  if (doc.markup === 'md') {
    return documentHtml(marked.parse(text, { async: false }) as string);
  }
  if (doc.markup === 'typ') {
    // No client-side Typst renderer. Show the source verbatim — same
    // fallback the VS Code hover uses when Tinymist isn't installed.
    return '<pre class="tooltip-typst-src">' + escapeHtml(text) + '</pre>';
  }
  // Unknown markup tag — should already have errored at parse time,
  // but if a custom tag slips through we still want something visible.
  return '<pre>' + escapeHtml(text) + '</pre>';
}

/** Render just a single math expression (used by the VS Code hover
 *  provider when embedding MathML into a MarkdownString that already
 *  handles the surrounding Markdown skeleton). */
export function renderMath(tex: string, displayMode: boolean): string {
  return renderTexSafe(tex, displayMode);
}
