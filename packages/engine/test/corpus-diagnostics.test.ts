'use strict';

// =====================================================================
// corpus-diagnostics.test.ts — every fixture analyses without errors
// =====================================================================
//
// The rest of the fixture suite asserts SHAPES: a derivation kind, an
// atom shape, a density number. None of it reads `diagnostics`, so a
// fixture can acquire a static error and stay green indefinitely — which
// is how five models came to draw from an unnormalized measure (spec §04)
// without any test noticing, and it took a hand-run sweep to find them.
//
// This closes that: `processSource` over every `test/fixtures/*.flatppl`,
// asserting the exact set of error-severity messages. Clean is the
// default; the exceptions below are pinned WITH their messages, so a
// known-bad fixture cannot quietly acquire a NEW error either.
//
// When a fixture legitimately changes, update its entry (or delete it, if
// the fix made it clean). When a fixture starts erroring, the model or the
// engine is wrong — do not add it here to silence the test.

const { test } = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');

const { processSource } = require('../index.ts');

const FIXTURES = path.join(__dirname, 'fixtures');

// filename → the sorted unique error messages it is KNOWN to produce.
// The upstream auxiliary-draw example uses ContinuedPoisson, a density-only
// law (§09). Integration also checks the legal variant with Poisson.
const KNOWN_ERRORS: Record<string, string[]> = {
  'flatppl-uncorrelated_background-draws-auxm.flatppl': [
    "draw requires a probability measure, but this argument's total mass is %unknown (spec §04). "
      + 'Wrap it in normalize(...) to state that intent — draw never normalizes its argument',
  ],
};

function errorMessagesOf(file: string): string[] {
  const src = fs.readFileSync(path.join(FIXTURES, file), 'utf8');
  const { diagnostics } = processSource(src);
  const messages: string[] = (diagnostics || [])
    .filter((d: any) => d.severity === 'error')
    .map((d: any) => String(d.message));
  return [...new Set(messages)].sort();
}

const FIXTURE_FILES = fs.readdirSync(FIXTURES)
  .filter((f: string) => f.endsWith('.flatppl')).sort();

test('the fixture corpus is non-empty (the walk itself must not silently pass)', () => {
  assert.ok(FIXTURE_FILES.length >= 30,
    `expected the fixture corpus, found ${FIXTURE_FILES.length} .flatppl files`);
});

for (const file of FIXTURE_FILES) {
  const expected = KNOWN_ERRORS[file] || [];
  const label = expected.length
    ? `${file} produces only its ${expected.length} known error(s)`
    : `${file} analyses with no error diagnostics`;
  test(label, () => {
    assert.deepEqual(errorMessagesOf(file), expected);
  });
}

// Spec §11 "Reified callables" admits two spellings for a boundary input: a
// ref into the ancestor subgraph, or a placeholder within the reified output.
// A bare unbound name is neither, and the analyzer refuses it (§04 "Name
// resolution"). Pin that no fixture spells one.
test('no fixture spells a kernel boundary input as a bare unbound name', () => {
  const offenders: string[] = [];
  for (const file of FIXTURE_FILES) {
    const src = fs.readFileSync(path.join(FIXTURES, file), 'utf8');
    const { diagnostics } = processSource(src);
    for (const d of diagnostics || []) {
      if (/boundary input `\w+` must be a module binding/.test(String(d.message))) {
        offenders.push(`${file}: ${d.message}`);
      }
    }
  }
  assert.deepEqual(offenders, []);
});

test('every KNOWN_ERRORS entry names a fixture that still exists', () => {
  for (const file of Object.keys(KNOWN_ERRORS)) {
    assert.ok(FIXTURE_FILES.includes(file),
      `KNOWN_ERRORS names ${file}, which is not in test/fixtures/ — drop the entry`);
  }
});
