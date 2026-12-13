import path from 'node:path';
import { expect, test } from '@playwright/test';
import type { Page } from '@playwright/test';
import type { Comparison } from '../src/api';

const samples = path.resolve('..', 'data', 'samples');
const query = "What is the total Q1 2025 East ledger revenue in USD? Also report the ledger accounting basis and the separate quarterly revenue chart's Q4 value.";

async function prepare(page: Page) {
  await page.goto('/#playground');
  await page.getByLabel('Query', {exact:true}).fill(query);
  await page.getByLabel('Upload evidence files').setInputFiles([
    path.join(samples, 'application_notes.txt'),
    path.join(samples, 'images', 'revenue.png'),
    path.join(samples, 'images', 'unrelated.png'),
    path.join(samples, 'application_ledger.csv'),
  ]);
  await expect(page.getByText('4 attached')).toBeVisible();
  await page.getByLabel('Image caption').first().fill('Quarterly revenue chart');
  await page.getByLabel('Image caption').last().fill('Orange circle on a blue background');
  await page.getByText('Preview submitted table').click();
  await expect(page.getByText('250.25', {exact:true})).toBeVisible();
  await page.getByLabel('Table name').fill('east_ledger');
  await page.getByLabel('Deterministic aggregate').selectOption('sum');
  await page.getByLabel('Measure column').selectOption('revenue');
  await page.getByLabel('Filter column').selectOption('date');
  await page.getByLabel('Filter operator').selectOption('quarter');
  await page.getByLabel('Filter value').fill('2025 Q1');
  await page.getByLabel('Maximum images').fill('1');
}

test('optimizes uploaded text, images and CSV, displays the trace and exports analytics', async ({page}) => {
  await prepare(page);
  await page.getByRole('button', {name:'Optimize context'}).click();
  await expect(page.getByRole('link', {name:'Explore result'})).toBeVisible({timeout:80_000});
  await page.getByRole('link', {name:'Explore result'}).click();
  await expect(page.getByRole('heading', {name:'Optimization Explorer'})).toBeVisible();
  await expect(page.getByText('1234.57', {exact:false}).first()).toBeVisible();
  await expect(page.getByText('Filters applied: date quarter 2025 Q1').first()).toBeVisible();
  await expect(page.getByRole('heading', {name:'Image evidence'})).toBeVisible();
  await page.getByRole('navigation').getByRole('link', {name:'Analytics'}).click();
  await expect(page.getByRole('heading', {name:'Estimated context tokens'})).toBeVisible();
  const exported = page.waitForEvent('download');
  await page.getByRole('button', {name:'Export analytics'}).click();
  expect((await exported).suggestedFilename()).toBe('contextpilot-analytics.json');
});

test('opens the benchmark report and exports CSV on a mobile viewport', async ({page}) => {
  await page.setViewportSize({width:390, height:844});
  await page.goto('/');
  await expect(page.getByRole('heading', {name:'ContextPilot'})).toBeVisible();
  await page.getByRole('button', {name:'Open navigation'}).click();
  await page.getByRole('link', {name:'Benchmarks', exact:true}).click();
  await expect(page.getByRole('heading', {name:'Strategy comparison'})).toBeVisible();
  await expect(page.getByText('Synthetic data')).toBeVisible();
  const exported = page.waitForEvent('download');
  await page.getByRole('link', {name:'CSV', exact:true}).click();
  expect((await exported).suggestedFilename()).toBe('adaptive_fast.csv');
});

test('generates and compares an actual local Ollama answer', async ({page}) => {
  test.skip(process.env.CONTEXTPILOT_E2E_LIVE !== '1', 'Opt in to local model generation with CONTEXTPILOT_E2E_LIVE=1.');
  test.setTimeout(730_000);
  await prepare(page);
  await expect(page.getByText('LLM online', {exact:true})).toBeVisible({timeout:20_000});
  await page.getByRole('button', {name:'Optimize & generate'}).click();
  await expect(page.getByRole('link', {name:'Explore result'})).toBeVisible({timeout:310_000});
  await expect(page.locator('.mini-answer')).toContainText(/1,?234\.57/);
  await page.getByRole('button', {name:'Compare baseline'}).click();
  await expect(page.getByRole('button', {name:'Cancel comparison'})).toBeVisible();
  await expect(page.getByRole('button', {name:'Compare baseline'})).toBeEnabled({timeout:630_000});
  await page.getByRole('navigation').getByRole('link', {name:'Analytics'}).click();
  await expect(page.getByRole('heading', {name:'Baseline comparison'})).toBeVisible();
  await expect(page.getByRole('heading', {name:'Raw answer'})).toBeVisible();
  await expect(page.getByRole('heading', {name:'Optimized answer'})).toBeVisible();
  const exported = page.waitForEvent('download');
  await page.getByRole('button', {name:'Export analytics'}).click();
  const download = await exported;
  const stream = await download.createReadStream();
  const chunks: Buffer[] = [];
  for await (const chunk of stream) chunks.push(Buffer.from(chunk));
  const comparison = JSON.parse(Buffer.concat(chunks).toString('utf8')) as Comparison;
  expect(comparison.baseline.generation.error).toBeUndefined();
  expect(comparison.optimized.generation?.error).toBeUndefined();
  expect(comparison.baseline.generation.input_tokens).toBeGreaterThan(0);
  expect(comparison.optimized.generation?.input_tokens).toBeGreaterThan(0);
  expect(comparison.optimized.generation?.answer).toMatch(/1,?234\.57/);
  console.log('Live comparison prompt tokens:', comparison.baseline.generation.input_tokens, 'raw,',
    comparison.optimized.generation?.input_tokens, 'optimized');
});
