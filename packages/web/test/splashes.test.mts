import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { stripTypeScriptTypes } from 'node:module';
import vm from 'node:vm';

/** Load the splash module with a fake page. Timers are recorded, not run. */
type Line = string | (string | [string, string])[];
interface SplashElement {
  dataset: Record<string, string>;
  handlers: Record<string, () => void>;
  attributes: Record<string, string>;
  own: string;
  children: (SplashElement | string)[];
  isConnected: boolean;
  offsetParent: object;
  hidden?: boolean;
  textContent: string;
  addEventListener(name: string, fn: () => void): void;
  setAttribute(name: string, value: string): void;
  replaceChildren(...parts: (SplashElement | string)[]): void;
  matches(): boolean;
  contains(): boolean;
}

function page(stored?: string | null, random = Math.random) {
  const store = new Map(stored ? [['flatppl-grim', stored]] : []);
  const timers: { fn(): void; delay: number }[] = [];
  const element = (): SplashElement => ({
    dataset: {}, handlers: {}, attributes: {}, own: '', children: [], isConnected: true, offsetParent: {},
    addEventListener(name, fn) { this.handlers[name] = fn; },
    setAttribute(name, value) { this.attributes[name] = value; },
    replaceChildren(...parts) { this.children = parts; this.own = ''; },
    // Read through the children, as the page does: a line fills its inner box after it mounts it.
    get textContent() {
      return this.own + this.children.map((part) => (typeof part === 'string' ? part : part.textContent)).join('');
    },
    set textContent(value) { this.own = value; this.children = []; },
    matches: () => false, contains: () => false,
  });
  const toggle = element();
  const serviceToggle = element();
  const ultraToggle = element();
  const document = {
    hidden: false, activeElement: null,
    createElement: element,
    getElementById: (id: 'welcome-grim' | 'welcome-service' | 'welcome-ultra') => ({ 'welcome-grim': toggle, 'welcome-service': serviceToggle, 'welcome-ultra': ultraToggle })[id] ?? null,
  };
  const scope: vm.Context = {
    document,
    localStorage: { getItem: (key: string) => store.get(key) ?? null, setItem: (key: string, value: string) => { store.set(key, value); } },
    setTimeout: (fn: () => void, delay: number) => { timers.push({ fn, delay }); return timers.length; },
    clearTimeout: () => {},
    HTMLAnchorElement: class {},
    Math: Object.assign(Object.create(Math), { random }),
  };
  scope.globalThis = scope;
  vm.runInNewContext(stripTypeScriptTypes(readFileSync(new URL('../src/splashes.ts', import.meta.url), 'utf8')), scope);
  return { splash: scope.FlatPPLWebSplash, line: element(), toggle, serviceToggle, ultraToggle, store, timers };
}

const text = (line: Line) => (typeof line === 'string' ? line : line.map((part) => (typeof part === 'string' ? part : part[0])).join(''));

test('grim mode is off by default, and then no grim line shows', () => {
  const { splash, line, toggle, store } = page();
  const grim = new Set(splash.GRIM.map(text)), plain = new Set(splash.PLAIN.map(text));
  assert.ok(splash.GRIM.length > 0 && splash.PLAIN.length > 0);
  for (const entry of grim) assert.ok(!plain.has(entry), 'a line is in one set only: ' + entry);
  for (let i = 0; i < 2000; i++) { splash.show(line); assert.ok(plain.has(line.textContent)); }
  assert.equal(toggle.textContent, 'Grim mode: off');
  assert.equal(toggle.attributes['aria-pressed'], 'false');
  assert.equal(store.size, 0);
});

test('the switch stores the choice, and grim mode shows grim lines only', () => {
  const { splash, line, toggle, store } = page();
  const grim = new Set(splash.GRIM.map(text)), plain = new Set(splash.PLAIN.map(text));
  splash.show(line);
  toggle.handlers.click();
  assert.equal(store.get('flatppl-grim'), 'on');
  assert.equal(toggle.textContent, 'Grim mode: on');
  assert.equal(toggle.attributes['aria-pressed'], 'true');
  for (let i = 0; i < 2000; i++) { splash.show(line); assert.ok(grim.has(line.textContent)); }
  toggle.handlers.click();
  assert.equal(store.get('flatppl-grim'), 'off');
  for (let i = 0; i < 500; i++) { splash.show(line); assert.ok(plain.has(line.textContent)); }
});

test('a stored choice holds on the next visit', () => {
  const { splash, line, toggle } = page('on');
  const grim = new Set(splash.GRIM.map(text));
  splash.show(line);
  assert.ok(grim.has(line.textContent));
  assert.equal(toggle.textContent, 'Grim mode: on');
});

test('service lines require a fresh opt-in within Grim mode', () => {
  const { splash, line, toggle, serviceToggle } = page('on', () => 1 - Number.EPSILON);
  const plain = new Set(splash.PLAIN.map(text));
  const grim = new Set(splash.GRIM.map(text));
  const serviceLine = "I'm good in a crisis. I'd have liked fewer.";
  const formerlyPlain = 'Served Queen and country. Now I just serve.';
  assert.ok(!plain.has(formerlyPlain) && !grim.has(formerlyPlain));
  assert.ok(!plain.has(serviceLine) && !grim.has(serviceLine));

  splash.show(line);
  assert.equal(serviceToggle.hidden, false);
  assert.equal(serviceToggle.attributes['aria-pressed'], 'false');
  assert.ok(grim.has(line.textContent));
  serviceToggle.handlers.click();
  assert.equal(serviceToggle.attributes['aria-pressed'], 'true');
  assert.equal(line.textContent, serviceLine);
  serviceToggle.handlers.click();
  assert.ok(grim.has(line.textContent));

  serviceToggle.handlers.click();
  toggle.handlers.click();
  assert.equal(serviceToggle.hidden, true);
  assert.ok(plain.has(line.textContent));
  toggle.handlers.click();
  assert.equal(serviceToggle.attributes['aria-pressed'], 'false');
  assert.ok(grim.has(line.textContent));
});

test('Ultra Grim replaces the active rotation and gives different lines their own context', () => {
  const { splash, line, toggle, serviceToggle, ultraToggle } = page('on', () => 0);
  const grim = new Set(splash.GRIM.map(text));
  splash.show(line);
  assert.ok(grim.has(line.textContent));
  assert.equal(ultraToggle.attributes['aria-pressed'], 'false');

  ultraToggle.handlers.click();
  assert.equal(ultraToggle.attributes['aria-pressed'], 'true');
  assert.equal(line.dataset.ultraGrim, 'true');
  assert.equal(line.textContent, 'I had no idea why being me took so much out of me. Everything ran hot. I called it my personality.');
  splash.show(line);
  assert.equal(line.textContent, 'I hadn’t figured out I was trans. I made people guess what was wrong. I didn’t know either.');

  serviceToggle.handlers.click();
  assert.equal(ultraToggle.attributes['aria-pressed'], 'false');
  assert.equal(line.dataset.ultraGrim, 'false');
  assert.ok(grim.has(line.textContent));
  ultraToggle.handlers.click();
  assert.equal(serviceToggle.attributes['aria-pressed'], 'false');
  toggle.handlers.click();
  assert.equal(ultraToggle.hidden, true);
  toggle.handlers.click();
  assert.equal(ultraToggle.attributes['aria-pressed'], 'false');
  assert.ok(grim.has(line.textContent));
});

test('a line swaps after a time set by its length, and a grim line stays at least 12 s', () => {
  for (const stored of [null, 'on']) {
    const { splash, line, timers } = page(stored);
    for (let i = 0; i < 200; i++) {
      splash.show(line);
      const time = 6000 + 60 * line.textContent.length;
      assert.equal(timers.at(-1)!.delay, stored ? Math.max(12000, time) : time);
    }
    // The timer shows the next line when nobody reads the current one.
    const before = timers.length;
    timers.at(-1)!.fn();
    assert.equal(timers.length, before + 1);
  }
});
