import { defineConfig, devices } from '@playwright/test';

export default defineConfig({
  testDir: './e2e',
  workers: 1, // GPU API accepts one request at a time.
  use: { baseURL: process.env.GEMSTONE_E2E_URL ?? 'http://127.0.0.1:8000', channel: 'msedge' },
  projects: [
    { name: 'desktop', use: { viewport: { width: 1440, height: 900 } } },
    { name: 'mobile', use: { ...devices['iPhone 13'], defaultBrowserType: 'chromium' } },
  ],
  outputDir: '../.local-run/e2e',
});
