import { expect, test } from '@playwright/test';

test('Details opens above the selection and closes at the same pointer position', async ({ page }) => {
  await page.goto('index.html#/files/examples/linear-regression.flatppl?target=sigma');
  const info = page.locator('#info');
  const toggle = info.getByRole('button', { name: 'Details', exact: true });
  const details = info.locator('#binding-details');
  await expect(info.locator('.name')).toHaveText('sigma');
  await expect(toggle).toHaveAttribute('aria-pressed', 'false');
  await page.evaluate(() => document.fonts.ready);
  const before = (await toggle.boundingBox())!;
  await toggle.click();
  await expect(toggle).toHaveAttribute('aria-pressed', 'true');
  await expect(details).toBeVisible();
  await expect(details).not.toHaveText('');
  expect((await details.boundingBox())!.y).toBeLessThan(before.y);
  expect(await toggle.boundingBox()).toEqual(before);
  await page.mouse.click(before.x + before.width / 2, before.y + before.height / 2);
  await expect(details).toBeHidden();
  await toggle.press('Space');
  await expect(details).toBeVisible();
  await page.keyboard.press('Escape');
  await expect(details).toBeHidden();
  await expect(toggle).toBeFocused();
});
