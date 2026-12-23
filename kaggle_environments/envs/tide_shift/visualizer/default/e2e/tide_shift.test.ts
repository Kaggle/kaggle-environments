import { expect, test } from '@playwright/test';

test.describe('Tide Shift Visualizer', () => {
  test.beforeEach(async ({ page }) => {
    await page.goto('/');
  });

  test('renders the game board and header', async ({ page }) => {
    await expect(page.locator('.renderer-container')).toBeVisible();
    await expect(page.locator('.renderer-container canvas')).toBeVisible();
    await expect(page.locator('.player-card')).toHaveCount(2);
  });

  test('displays mid-game state when scrubbed', async ({ page }) => {
    const slider = page.locator('input[type="range"]');
    await slider.waitFor({ state: 'visible' });
    const maxValue = await slider.getAttribute('max');
    const midStep = Math.floor(parseInt(maxValue || '0', 10) / 2);
    await slider.fill(String(midStep));
    await page.waitForTimeout(200);
    await expect(page.locator('.tide-countdown')).toContainText(/Tide Shift: \d+ steps? to go/);
  });

  test('displays terminal status at final step', async ({ page }) => {
    const slider = page.locator('input[type="range"]');
    await slider.waitFor({ state: 'visible' });
    const maxValue = await slider.getAttribute('max');
    await slider.fill(maxValue || '0');
    await page.waitForTimeout(200);
    await expect(page.locator('.status-container')).toContainText(/Winner|Draw|wins|errors/i);
  });
});
