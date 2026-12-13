// @flatppl/web — deploy-specific site overlay.
//
// A deployment of the gallery (live.flatppl.org, or somebody else's host)
// has to carry its own legal notice and similar pages, and those differ
// per deployment. They therefore live OUTSIDE this package — the public
// deploy's are in deploy/live.flatppl.org/site/ at the repo root — in an
// overlay directory that the build renders:
//
//   <siteDir>/site.json        — manifest: ordered list of pages
//   <siteDir>/<page>.md        — one Markdown source per page
//
//   site.json:
//     { "url": "https://example.org/",
//       "pages": [ { "title": "Legal Notice", "source": "legal-notice.md" }, … ] }
//
// With a `url`, the build also writes the playground's canonical and
// social metadata, robots.txt, sitemap.xml and 404.html.
//
// Each page renders to dist/<basename>.html (a standalone page sharing
// the gallery's look via page.css), and the ordered page list becomes
// deployment-specific additions or replacements for the shared footer.
// build.mts bakes them into build-flags.js as
// __FLATPPL_CONFIG__.footerLinks, which footer.ts applies at boot. So a
// reuser has two knobs, both outside the shell:
//
//   - FLATPPL_SITE_DIR=<dir> npm run build   — their own overlay
//     (pages + footer); unset, the build ships neither;
//   - or, when embedding the shell in a page of their own, set
//     __FLATPPL_CONFIG__.footerLinks in their bootstrap to point the
//     footer at pages they host elsewhere.
//
// An overlay without site.json yields no pages and no footer overrides;
// the shared theme footer remains visible.
//
// Markdown is rendered with `marked` — the same renderer the viewer uses
// for doc comments — so the pages can be kept as prose, adapted from the
// homepage's notices without a hand conversion to HTML.

import { readFile, writeFile } from 'node:fs/promises';
import { existsSync } from 'node:fs';
import { join } from 'node:path';
import { marked } from 'marked';
import { insertThemeShell, type Link } from './theme-shell.mts';

/** Read <siteDir>/site.json. A missing overlay or manifest is not an
    error — it is the "no site pages" configuration. */
export async function loadSiteConfig(siteDir: string) {
  const manifest = join(siteDir, 'site.json');
  if (!existsSync(manifest)) return { pages: [], url: null };
  const cfg = JSON.parse(await readFile(manifest, 'utf8'));
  return { pages: Array.isArray(cfg.pages) ? cfg.pages : [], url: siteUrlFromConfig(cfg) };
}

/** The deployment's public URL (`"url"` in site.json), normalized to end
    in `/`. Search metadata, robots.txt, sitemap.xml and 404.html need an
    absolute URL, so a deployment without one ships none of them. */
export function siteUrlFromConfig(cfg: { url?: string | null }) {
  if (cfg.url == null) return null;
  let url;
  try { url = new URL(cfg.url); } catch { url = null; }
  if (!url || !/^https?:$/.test(url.protocol) || url.search || url.hash) {
    throw new Error(`site.json: url must be an absolute http(s) URL without query or fragment: ${cfg.url}`);
  }
  if (!url.pathname.endsWith('/')) url.pathname += '/';
  return url.href;
}

const SITE_META_MARKER = '<!-- flatppl-site:meta -->';

/** Replace the playground's metadata marker with the tags that need the
    deployment's URL. The image ships with the shared theme. */
export function insertSiteMeta(html: string, url: string | null) {
  if (!html.includes(SITE_META_MARKER)) throw new Error('site metadata marker is missing from the host template');
  const tags = url ? [
    `<link rel="canonical" href="${escapeHtml(url)}">`,
    `<meta property="og:url" content="${escapeHtml(url)}">`,
    `<meta property="og:image" content="${escapeHtml(url)}theme/assets/og-image.png">`,
    '<meta property="og:image:width" content="1200">',
    '<meta property="og:image:height" content="630">',
    '<meta name="twitter:card" content="summary_large_image">',
  ].join('\n  ') : '';
  return html.replace(SITE_META_MARKER, tags);
}

export function renderRobots(url: string) {
  return `User-agent: *\nAllow: /\n\nSitemap: ${url}sitemap.xml\n`;
}

/** The playground is one page; its models live in the URL fragment. */
export function renderSitemap(url: string) {
  return '<?xml version="1.0" encoding="UTF-8"?>\n'
    + '<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">\n'
    + `  <url><loc>${escapeHtml(url)}</loc></url>\n`
    + '</urlset>\n';
}

/** The product links of the shared header, by its data-fp-nav key. */
export function headerNavLinks(headerHtml: string) {
  const links: Record<string, Link> = {};
  for (const m of headerHtml.matchAll(/<a href="([^"]+)" data-fp-nav="([a-z]+)"[^>]*>([^<]+)<\/a>/g)) {
    links[m[2]] = { href: m[1], label: m[3].trim() };
  }
  return links;
}

/** Validate the manifest's page entries and derive each page's output
    file. Pages are flat: `source` is a bare basename inside the overlay
    and the output is that basename with `.html`, so the footer link is
    a plain relative URL that works under any base path. */
export function sitePagesFromConfig(cfg: { pages?: { title?: string; source?: string }[] }) {
  return (cfg.pages || []).map((page, i) => {
    if (typeof page.title !== 'string' || !page.title.trim()) {
      throw new Error(`site.json: page #${i + 1} has no title`);
    }
    if (typeof page.source !== 'string' || !page.source.trim()) {
      throw new Error(`site.json: page "${page.title}" has no source`);
    }
    if (page.source.includes('/') || page.source.includes('\\')) {
      throw new Error(`site.json: page "${page.title}": source must be a basename inside the site directory`);
    }
    const stem = page.source.replace(/\.(md|markdown)$/i, '');
    return { title: page.title, source: page.source, out: stem + '.html' };
  });
}

export function escapeHtml(s: string) {
  return String(s)
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;');
}

/** The standalone page template. Same chrome as the gallery — a header
    bar whose title links back to the gallery, then the rendered content
    in a capped text column, then the same footer as the gallery. Styled
    by page.css (NOT style.css: the shell's html/body overflow:hidden
    would stop a long notice from scrolling). */
export function renderSitePage({ title, bodyHtml, base = '' }: { title: string; bodyHtml: string; base?: string }) {
  const t = escapeHtml(title);
  const b = escapeHtml(base);
  return `<!DOCTYPE html>
<!-- Generated by build-site.mts from the site overlay. Do not edit. -->
<html lang="en" data-fp-active="play">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>${t} — FlatPPL</title>
  <script src="${b}theme/shell.js"></script>
  <link rel="icon" href="${b}theme/assets/favicon.ico" sizes="any">
  <link rel="icon" type="image/png" sizes="32x32" href="${b}theme/assets/favicon-32x32.png">
  <link rel="icon" type="image/svg+xml" href="${b}theme/assets/favicon.svg">
  <link rel="apple-touch-icon" href="${b}theme/assets/apple-touch-icon.png">
  <link rel="manifest" href="${b}theme/assets/site.webmanifest">
  <link rel="stylesheet" href="${b}theme/tokens.css">
  <link rel="stylesheet" href="${b}theme/components.css">
  <link rel="stylesheet" href="${b}theme/shell.css">
  <link rel="stylesheet" href="${b}page.css">
</head>
<body>
  <!-- flatppl-theme:header -->
  <main id="page-main" class="fp-prose">
    <h1>${t}</h1>
${bodyHtml}
  </main>
  <!-- flatppl-theme:footer -->
</body>
</html>
`;
}

/** Render every page of the overlay at <siteDir> into <distDir> and
    return the footer links `[{ label, href }]` in manifest order. */
export async function buildSite({ siteDir, distDir, themeDir }: { siteDir: string; distDir: string; themeDir: string }) {
  const cfg = await loadSiteConfig(siteDir);
  const pages = sitePagesFromConfig(cfg);
  const footerLinks = pages.map((p) => ({ label: p.title, href: p.out }));
  if (cfg.url) await writeUrlFiles({ url: cfg.url, distDir, themeDir, footerLinks });
  for (const page of pages) {
    const src = join(siteDir, page.source);
    if (!existsSync(src)) {
      throw new Error(`site.json: page "${page.title}": ${src} not found`);
    }
    const md = await readFile(src, 'utf8');
    const bodyHtml = await marked.parse(md);
    const html = renderSitePage({ title: page.title, bodyHtml });
    await writeFile(join(distDir, page.out), await insertThemeShell(html, {
      themeDir,
      mainTarget: 'page-main',
      footerLinks,
    }));
  }
  return footerLinks;
}

/** robots.txt, sitemap.xml and 404.html. The host serves 404.html at any
    missing path, so its links are rooted at the deployment's path. */
async function writeUrlFiles({ url, distDir, themeDir, footerLinks }: {
  url: string; distDir: string; themeDir: string; footerLinks: Link[];
}) {
  await writeFile(join(distDir, 'robots.txt'), renderRobots(url));
  await writeFile(join(distDir, 'sitemap.xml'), renderSitemap(url));
  const base = new URL(url).pathname;
  const nav = headerNavLinks(await readFile(join(themeDir, 'header.html'), 'utf8'));
  const links = ['site', 'spec', 'learn'].filter((k) => nav[k]).map((k) => nav[k]);
  links.push({ href: base, label: nav.play ? nav.play.label : 'Playground' });
  const bodyHtml = '    <p>There is no page at this address.</p>\n    <ul>\n'
    + links.map((l) => `      <li><a href="${escapeHtml(l.href)}">${escapeHtml(l.label)}</a></li>\n`).join('')
    + '    </ul>';
  const html = renderSitePage({ title: 'Page not found', bodyHtml, base });
  await writeFile(join(distDir, '404.html'), await insertThemeShell(html, {
    themeDir,
    mainTarget: 'page-main',
    footerLinks: footerLinks.map((l) => ({ label: l.label, href: base + l.href })),
  }));
}
