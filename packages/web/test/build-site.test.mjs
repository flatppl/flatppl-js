// Tests for the deploy-specific site overlay (build-site.mjs): the pages
// listed in site/site.json become standalone HTML pages in dist/ plus the
// gallery's footer links. The overlay is what lets another deployment of
// @flatppl/web carry its own legal notice — so the contract (manifest →
// pages + links, escaping, absence handling) is pinned here.

import { test } from 'node:test';
import assert from 'node:assert/strict';
import { mkdtemp, writeFile, mkdir, rm } from 'node:fs/promises';
import { join } from 'node:path';
import { tmpdir } from 'node:os';
import { fileURLToPath } from 'node:url';
import {
  sitePagesFromConfig,
  renderSitePage,
  loadSiteConfig,
  buildSite,
  siteUrlFromConfig,
  insertSiteMeta,
  headerNavLinks,
} from '../build-site.mjs';

const themeDir = fileURLToPath(new URL('../../../vendor/flatppl-theme/', import.meta.url));

test('sitePagesFromConfig derives the output file and footer link per page', () => {
  const pages = sitePagesFromConfig({
    pages: [
      { title: 'Legal Notice', source: 'legal-notice.md' },
      { title: 'Privacy Policy', source: 'privacy-policy.md' },
    ],
  });
  assert.deepEqual(pages.map((p) => p.out), ['legal-notice.html', 'privacy-policy.html']);
  assert.deepEqual(pages.map((p) => ({ label: p.title, href: p.out })), [
    { label: 'Legal Notice', href: 'legal-notice.html' },
    { label: 'Privacy Policy', href: 'privacy-policy.html' },
  ]);
});

test('sitePagesFromConfig rejects a page without title or source', () => {
  assert.throws(() => sitePagesFromConfig({ pages: [{ title: 'x' }] }), /source/);
  assert.throws(() => sitePagesFromConfig({ pages: [{ source: 'x.md' }] }), /title/);
  assert.throws(() => sitePagesFromConfig({ pages: [{ title: 'x', source: 'sub/x.md' }] }), /basename/);
});

test('renderSitePage escapes the title and leaves shared-shell insertion points', () => {
  const html = renderSitePage({
    title: 'A <b>title</b> & more',
    bodyHtml: '<p>body</p>',
  });
  assert.match(html, /<title>A &lt;b&gt;title&lt;\/b&gt; &amp; more/);
  assert.match(html, /<h1>A &lt;b&gt;title&lt;\/b&gt; &amp; more<\/h1>/);
  assert.ok(html.includes('<p>body</p>'));
  assert.match(html, /flatppl-theme:header/);
  assert.match(html, /flatppl-theme:footer/);
  // Standalone pages use page.css rather than the viewport-pinned app CSS.
  assert.match(html, /href="page\.css"/);
  assert.ok(!html.includes('style.css'));
});

test('loadSiteConfig returns no pages when the overlay has no manifest', async () => {
  const dir = await mkdtemp(join(tmpdir(), 'flatppl-site-'));
  try {
    assert.deepEqual(await loadSiteConfig(dir), { pages: [], url: null });
    assert.deepEqual(await loadSiteConfig(join(dir, 'does-not-exist')), { pages: [], url: null });
  } finally {
    await rm(dir, { recursive: true, force: true });
  }
});

test('buildSite renders every manifest page to dist/ and returns the footer links', async () => {
  const dir = await mkdtemp(join(tmpdir(), 'flatppl-site-'));
  const siteDir = join(dir, 'site');
  const distDir = join(dir, 'dist');
  try {
    await mkdir(siteDir);
    await mkdir(distDir);
    await writeFile(join(siteDir, 'site.json'), JSON.stringify({
      pages: [{ title: 'Legal Notice', source: 'legal-notice.md' }],
    }));
    await writeFile(join(siteDir, 'legal-notice.md'),
      '## Provider\n\nThe provider is [X](https://example.org).\n');
    const links = await buildSite({ siteDir, distDir, themeDir });
    assert.deepEqual(links, [{ label: 'Legal Notice', href: 'legal-notice.html' }]);
    const { readFile } = await import('node:fs/promises');
    const html = await readFile(join(distDir, 'legal-notice.html'), 'utf8');
    assert.match(html, /<h2[^>]*>Provider<\/h2>/);
    assert.match(html, /<a href="https:\/\/example\.org">X<\/a>/);
    assert.match(html, /<h1>Legal Notice<\/h1>/);
    assert.match(html, /data-fp-nav="play"/);
    assert.match(html, /class="fp-shell-footer"/);
    assert.match(html, /href="legal-notice\.html">Legal Notice<\/a>/);
    assert.match(html, /theme\/assets\/favicon\.ico/);
  } finally {
    await rm(dir, { recursive: true, force: true });
  }
});

test('buildSite with an empty overlay yields no links and writes nothing', async () => {
  const dir = await mkdtemp(join(tmpdir(), 'flatppl-site-'));
  const distDir = join(dir, 'dist');
  try {
    await mkdir(distDir);
    const links = await buildSite({ siteDir: join(dir, 'missing'), distDir, themeDir });
    assert.deepEqual(links, []);
    const { readdir } = await import('node:fs/promises');
    assert.deepEqual(await readdir(distDir), []);
  } finally {
    await rm(dir, { recursive: true, force: true });
  }
});

test('siteUrlFromConfig normalizes the deployment URL and rejects a relative one', () => {
  assert.equal(siteUrlFromConfig({}), null);
  assert.equal(siteUrlFromConfig({ url: 'https://live.example.org' }), 'https://live.example.org/');
  assert.equal(siteUrlFromConfig({ url: 'https://example.org/play' }), 'https://example.org/play/');
  assert.throws(() => siteUrlFromConfig({ url: '/play/' }), /absolute/);
  assert.throws(() => siteUrlFromConfig({ url: 'https://example.org/?x=1' }), /query/);
});

test('insertSiteMeta adds URL-bound metadata only with a deployment URL', () => {
  const page = '<head>\n  <!-- flatppl-site:meta -->\n</head>';
  const html = insertSiteMeta(page, 'https://live.example.org/');
  assert.match(html, /<link rel="canonical" href="https:\/\/live\.example\.org\/">/);
  assert.match(html, /<meta property="og:url" content="https:\/\/live\.example\.org\/">/);
  assert.match(html, /<meta property="og:image" content="https:\/\/live\.example\.org\/theme\/assets\/og-image\.png">/);
  assert.match(html, /<meta name="twitter:card" content="summary_large_image">/);
  assert.equal(insertSiteMeta(page, null), '<head>\n  \n</head>');
  assert.throws(() => insertSiteMeta('<head></head>', null), /marker/);
});

test('headerNavLinks reads the product links of the shared header', async () => {
  const { readFile } = await import('node:fs/promises');
  const nav = headerNavLinks(await readFile(join(themeDir, 'header.html'), 'utf8'));
  assert.equal(nav.site.label, 'Site');
  assert.equal(nav.spec.label, 'Spec');
  assert.equal(nav.play.label, 'Playground');
});

test('buildSite with a URL writes robots.txt, sitemap.xml and a rooted 404 page', async () => {
  const dir = await mkdtemp(join(tmpdir(), 'flatppl-site-'));
  const siteDir = join(dir, 'site');
  const distDir = join(dir, 'dist');
  try {
    await mkdir(siteDir);
    await mkdir(distDir);
    await writeFile(join(siteDir, 'site.json'), JSON.stringify({
      url: 'https://example.org/play/',
      pages: [{ title: 'Legal Notice', source: 'legal-notice.md' }],
    }));
    await writeFile(join(siteDir, 'legal-notice.md'), 'Text.\n');
    await buildSite({ siteDir, distDir, themeDir });
    const { readFile } = await import('node:fs/promises');
    assert.equal(await readFile(join(distDir, 'robots.txt'), 'utf8'),
      'User-agent: *\nAllow: /\n\nSitemap: https://example.org/play/sitemap.xml\n');
    assert.match(await readFile(join(distDir, 'sitemap.xml'), 'utf8'),
      /<loc>https:\/\/example\.org\/play\/<\/loc>/);
    const notFound = await readFile(join(distDir, '404.html'), 'utf8');
    // The host serves 404.html at any depth, so every local URL is rooted.
    assert.match(notFound, /<link rel="stylesheet" href="\/play\/theme\/tokens\.css">/);
    assert.match(notFound, /<script src="\/play\/theme\/shell\.js">/);
    assert.match(notFound, /<a href="\/play\/legal-notice\.html">Legal Notice<\/a>/);
    assert.match(notFound, /<li><a href="\/play\/">Playground<\/a><\/li>/);
    assert.match(notFound, /<li><a href="https:\/\/spec\.flatppl\.org\/">Spec<\/a><\/li>/);
    assert.match(notFound, /class="fp-shell-header"/);
    assert.doesNotMatch(notFound, /(?:src|href)="(?!\/|https:|#)/);
  } finally {
    await rm(dir, { recursive: true, force: true });
  }
});
