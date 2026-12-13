import { defineConfig } from '@playwright/test';

export default defineConfig({
  testDir: './tests',
  workers: 1,
  timeout: 100_000,
  use: {
    baseURL: process.env.CONTEXTPILOT_E2E_URL || 'http://127.0.0.1:5173',
    channel: process.env.CONTEXTPILOT_E2E_BROWSER || 'msedge',
    screenshot: 'only-on-failure',
    trace: 'retain-on-failure',
  },
});
