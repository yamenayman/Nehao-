import { test, expect } from '@playwright/test';

test('kg page renders and returns rows', async ({ page }) => {
  await page.goto('http://localhost:3000/kg');

  await expect(page.locator('h1')).toContainText('Knowledge Graph');
  await expect(page.locator('input')).toBeVisible();

  await page.locator('input').fill('Find Sichuan recipes');
  await page.locator('button').click();

  await expect(page.locator('[data-testid="kg-row"]').first()).toBeVisible({ timeout: 15000 });
});
