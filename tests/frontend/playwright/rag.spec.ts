import { test, expect } from '@playwright/test';

test('rag page renders cited answer', async ({ page }) => {
  await page.goto('http://localhost:3000/rag');

  await expect(page.locator('h1')).toContainText('RAG');
  await expect(page.locator('input')).toBeVisible();

  await page.locator('input').fill('How do I prep ginger for stir-fry?');
  await page.locator('button').click();

  await expect(page.locator('[data-testid="rag-answer"]')).toBeVisible({ timeout: 30000 });
  await expect(page.locator('[data-testid="citation-marker"]').first()).toBeVisible({ timeout: 30000 });
});
