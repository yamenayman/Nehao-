import { test, expect } from '@playwright/test';

test('extract page renders and returns entities', async ({ page }) => {
  await page.goto('http://localhost:3000/extract');

  await expect(page.locator('h1')).toContainText('Extract');
  await expect(page.locator('textarea')).toBeVisible();

  await page.locator('textarea').fill('Add fresh ginger and sesame oil to the wok.');
  await page.locator('button').click();

  await expect(page.locator('[data-testid="entity-span"]').first()).toBeVisible({ timeout: 15000 });
});
