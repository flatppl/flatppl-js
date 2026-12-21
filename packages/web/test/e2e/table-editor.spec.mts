import { expect, test, type Page } from '@playwright/test';
import { tableFromArrays, tableFromIPC, tableToIPC } from 'apache-arrow';

const example = 'index.html?table=observations#/files/demo/table-editor.flatppl';
const drawer = (page: Page) => page.locator('#table-drawer');
const cell = (page: Page, row: number, col: number) =>
  drawer(page).locator('td[data-r="' + row + '"][data-c="' + col + '"]');
const code = (page: Page) => drawer(page).locator('#te-code');
const action = (page: Page, key: string) => drawer(page).locator('[data-action="' + key + '"]');

async function edit(page: Page, row: number, col: number, value: string) {
  await cell(page, row, col).click();
  await code(page).fill(value);
  await code(page).press('Enter');
}
async function upload(page: Page, name: string, buffer: Buffer) {
  const wait = page.waitForEvent('filechooser');
  await action(page, 'open').click();
  await (await wait).setFiles({ name, buffer, mimeType: 'application/octet-stream' });
  await expect(drawer(page).locator('.te-path')).toHaveText(name);
}

test('the source and grid share vector edits and undo, including syntax errors after reload', async ({ page }) => {
  await page.goto(example);
  await expect(cell(page, 0, 2)).toHaveText('1.5');
  await edit(page, 0, 1, '4.0');
  await expect(cell(page, 0, 2)).toHaveText('5');
  await action(page, 'undo').click();
  await expect(cell(page, 0, 1)).toHaveText('1.2');
  await edit(page, 0, 2, '2.0 .* reading');
  await expect(cell(page, 1, 2)).toHaveText('2.8');
  await edit(page, 0, 1, '1+');
  await expect(drawer(page).locator('.te-message')).toContainText('Unexpected');
  await page.reload();
  await cell(page, 0, 1).click();
  await expect(code(page)).toHaveValue('1+');
  await edit(page, 0, 1, '3.0');
  await expect(cell(page, 0, 2)).toHaveText('6');
  await expect(page.locator('#source-editor .cm-content')).toContainText('reading = [3.0, 1.4, 2.8');
  await cell(page, 5, 3).click();
  await expect(code(page)).toHaveValue('gain / 10.0');
});

test('one-based slice coordinates change only the selected entry', async ({ page }) => {
  await page.goto(example);
  await drawer(page).locator('#te-sheet').selectOption('runs');
  await expect(cell(page, 1, 1)).toHaveText('7.0');
  await drawer(page).locator('input[data-fixed]').fill('2');
  await drawer(page).locator('input[data-fixed]').press('Tab');
  await expect(cell(page, 1, 1)).toHaveText('8.0');
  await edit(page, 1, 1, '11.0');
  await expect(page.locator('#source-editor .cm-content')).toContainText('[7.0, 11.0]');
  await drawer(page).locator('#te-sheet').selectOption('C');
  await edit(page, 0, 1, '0.8');
  await expect(page.locator('#source-editor .cm-content')).toContainText('[[1.0, 0.8], [0.15, 2.0]]');
});

test('file drafts distinguish nulls and empty strings, and reject incompatible exports', async ({ page }) => {
  await page.goto(example);
  await upload(page, 'obs.csv', Buffer.from('x,label\r\n1,"one, two"\r\n2,NA\r\n3,""\r\n'));
  await expect(cell(page, 1, 1)).toHaveText('NA');
  await expect(cell(page, 2, 1)).toHaveText('""');
  await edit(page, 0, 0, 'oops');
  await expect(action(page, 'download')).toBeDisabled();
  await page.reload();
  await expect(cell(page, 0, 0)).toHaveText('oops');
  await edit(page, 0, 0, '4');
  await expect(action(page, 'download')).toBeEnabled();
  await action(page, 'save').click();
  await expect(drawer(page).locator('.te-message')).toContainText('Saved');
  const raw = await page.evaluate(async () =>
    new TextDecoder().decode(await window.FlatPPLWebResolver.readBytes('user/obs/obs.csv'))
  );
  expect(raw).toBe('x,label\r\n4,"one, two"\r\n2,NA\r\n3,""\r\n');
});

test('Arrow IPC files and streams retain integer precision and nulls', async ({ page }) => {
  await page.goto(example);
  for (const kind of ['file', 'stream'] as const) {
    const table = tableFromArrays({
      x: BigInt64Array.from([9007199254740999n, 2n]),
      y: [null, 3],
      label: ['pear', 'peach'],
    });
    const bytes = tableToIPC(table, kind);
    await upload(page, kind + '.arrow', Buffer.from(bytes));
    await edit(page, 1, 0, '321');
    await action(page, 'save').click();
    await expect(drawer(page).locator('.te-message')).toContainText('Saved');
    const data = await page.evaluate(
      async (key) =>
        Array.from(await window.FlatPPLWebResolver.readBytes('user/' + key + '/' + key + '.arrow')) as number[],
      kind
    );
    expect(data.slice(0, 6)).toEqual([...bytes.slice(0, 6)]);
    const result = tableFromIPC(Uint8Array.from(data));
    expect(result.getChild('x')?.get(0)).toBe(9007199254740999n);
    expect(result.getChild('x')?.get(1)).toBe(321n);
    expect(result.getChild('y')?.get(0)).toBeNull();
    expect(result.getChild('label')?.get(1)).toBe('peach');
  }
});

test('row drafts, view sorting, source sorting and undo stay distinct', async ({ page }) => {
  await page.goto(example);
  const source = page.locator('#source-editor .cm-content');
  await action(page, 'insert').click();
  await edit(page, 1, 0, '11');
  await edit(page, 1, 1, '4.0');
  await expect(source).toContainText('time = [0, 1, 2');
  await edit(page, 1, 3, '0.5');
  await expect(source).toContainText('time = [0, 11, 1, 2');
  await expect(cell(page, 1, 4)).toHaveText('4.5');
  await action(page, 'undo').click();
  await expect(cell(page, 1, 1)).toHaveText('1.4');
  await drawer(page).locator('[data-sort="1"]').click();
  await expect(cell(page, 2, 1)).toHaveText('2.5');
  await expect(source).toContainText('time = [0, 1, 2');
  await action(page, 'sort').click();
  await expect(source).toContainText('time = [0, 1, 3, 2');
  await action(page, 'undo').click();
  await expect(cell(page, 2, 1)).toHaveText('2.8');
});

test('same-cell conflicts give an explicit choice after a source revision', async ({ page }) => {
  let value = '1.0';
  await page.route('**/demo/table-editor.flatppl', (route) =>
    route.fulfill({ body: 'x = [' + value + ', 2.0]\ny = 2.0 .* x' })
  );
  await page.goto(example);
  await edit(page, 0, 0, '3.0');
  value = '4.0';
  await page.reload();
  await expect(drawer(page).locator('.te-conflict')).toContainText('x[1]');
  await action(page, 'keep-draft').click();
  await expect(cell(page, 0, 1)).toHaveText('6');
});

test('New creates a table binding and Column edits that binding', async ({ page }) => {
  await page.goto(example);
  const d = drawer(page);
  await expect(d.locator('#te-sheet')).toHaveValue('observations');
  await action(page, 'new').click();
  await expect(d.locator('#te-kind')).toHaveValue('table');
  await d.getByLabel('Table name').fill('trials');
  await d.getByLabel('Column name').fill('age');
  await d.locator('#te-values').fill('[10, 20, 30]');
  await action(page, 'create-new').click();
  await expect(d.locator('#te-sheet')).toHaveValue('trials');
  await action(page, 'columns').click();
  await action(page, 'add').click();
  await d.getByLabel('Column name').fill('score');
  await d.locator('#te-values').fill('1.5, 2.5, 3.5');
  await action(page, 'create-add').click();
  await edit(page, 1, 1, '4.0');
  const source = page.locator('#source-editor .cm-content');
  await expect(source).toContainText('trials = table( age = [10, 20, 30], score = [1.5, 4.0, 3.5], )', { useInnerText: true });
  await action(page, 'undo').click();
  await expect(cell(page, 1, 1)).toHaveText('2.5');
  await action(page, 'close').click();
  await page.getByTitle('Edit trials as table').click();
  await expect(d.locator('#te-sheet')).toHaveValue('trials');
  await expect(cell(page, 2, 1)).toHaveText('3.5');
});

test('record-backed and nested tables edit the owning literal', async ({ page }) => {
  await page.route('**/demo/table-editor.flatppl', (route) =>
    route.fulfill({
      body: 'r = record(a = [1, 2], b = [3, 4])\nobservations = table(r)\nt = table(x = [1, 2], sub = table(i = [5, 6]))',
    })
  );
  await page.goto(example);
  await edit(page, 0, 1, '7');
  const source = page.locator('#source-editor .cm-content');
  await expect(source).toContainText('r = record(a = [1, 2], b = [7, 4])');
  await drawer(page).locator('#te-sheet').selectOption('t');
  await expect(drawer(page).locator('thead')).toContainText('sub.i');
  await edit(page, 1, 1, '8');
  await expect(source).toContainText('sub = table(i = [5, 8])');
});
