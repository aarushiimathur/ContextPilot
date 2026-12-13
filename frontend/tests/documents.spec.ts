import { execFileSync } from 'node:child_process';
import path from 'node:path';
import { test, expect } from '@playwright/test';
import type { Page } from '@playwright/test';
import type { Comparison } from '../src/api';

const workspace = path.resolve('..');
const samples = path.join(workspace, 'data', 'optimized_images', 'document_samples');
const report = path.join(samples, 'meridian_report.pdf');
const memo = path.join(samples, 'meridian_memo.docx');

test.beforeAll(() => {
  execFileSync(process.env.CONTEXTPILOT_E2E_PYTHON || 'python', [
    path.join(workspace, 'tests', 'document_fixtures.py'), samples,
  ], {cwd: workspace});
});

async function playground(page: Page, files: string[]) {
  await page.goto('/#playground');
  await page.getByLabel('Upload evidence files').setInputFiles(files);
  await expect(page.getByText(files.length + ' attached')).toBeVisible({timeout: 70000});
}

async function optimize(page: Page) {
  await page.getByRole('button', {name: 'Optimize context'}).click();
  await expect(page.getByRole('link', {name: 'Explore result'})).toBeVisible({timeout: 80000});
  await page.getByRole('link', {name: 'Explore result'}).click();
}

test('optimizes a PDF and displays page provenance', async ({page}) => {
  await playground(page, [report]);
  await expect(page.getByText('Extracted', {exact:true})).toBeVisible();
  await page.getByText('Preview extracted text').click();
  await expect(page.getByText('The PDF records the project codename as Meridian.', {exact:false})).toBeVisible();
  await page.getByLabel('Query', {exact:true}).fill('What is the project codename in the PDF?');
  await optimize(page);
  await expect(page.getByRole('heading', {name:'Optimization Explorer'})).toBeVisible();
  await expect(page.getByText('meridian_report.pdf · Page 1', {exact:false}).first()).toBeVisible();
});

test('queries a Word document and aggregates its extracted table', async ({page}) => {
  await playground(page, [memo]);
  await page.getByText('Extracted table 1', {exact:true}).click();
  await expect(page.getByText('10.25', {exact:true})).toBeVisible();
  await page.getByLabel('Deterministic aggregate').selectOption('sum');
  await page.getByLabel('Measure column').selectOption('Revenue');
  await page.getByLabel('Query', {exact:true}).fill('What is the total revenue in the Word memo table?');
  await optimize(page);
  await expect(page.getByText(/30\.6/).first()).toBeVisible();
  await expect(page.getByText(/meridian_memo.docx.*Table 1/).first()).toBeVisible();
});

test('combines PDF, Word, standalone images and CSV through analytics', async ({page}) => {
  test.setTimeout(730000);
  await playground(page, [report, memo, path.join(workspace, 'data/samples/images/revenue.png'),
    path.join(workspace, 'data/samples/application_ledger.csv')]);
  await page.getByLabel('Query', {exact:true}).fill('What project codename does the PDF report record?');
  await page.getByLabel('Maximum images').fill('1');
  await optimize(page);
  await expect(page.getByText('meridian_report.pdf · Page 1', {exact:false}).first()).toBeVisible();
  await expect(page.getByRole('heading', {name:'Image evidence'})).toBeVisible();
  await expect(page.getByRole('heading', {name:'Table evidence'})).toBeVisible();
  await page.getByRole('navigation').getByRole('link', {name:'Query Playground'}).click();

  if (process.env.CONTEXTPILOT_E2E_LIVE !== '1') return;
  await expect(page.getByText('LLM online', {exact:true})).toBeVisible();
  const generated = page.waitForResponse(response => response.url().endsWith('/api/v1/generate'), {timeout: 310000});
  await page.getByRole('button', {name:'Optimize & generate'}).click();
  expect((await (await generated).json()).generation.answer).toMatch(/Meridian/i);
  await page.getByRole('button', {name:'Compare baseline'}).click();
  await expect(page.getByRole('button', {name:'Cancel comparison'})).toBeVisible();
  await expect(page.getByRole('button', {name:'Compare baseline'})).toBeEnabled({timeout: 630000});
  await page.getByRole('navigation').getByRole('link', {name:'Analytics'}).click();
  await expect(page.getByRole('heading', {name:'Baseline comparison'})).toBeVisible();
  const exported = page.waitForEvent('download');
  await page.getByRole('button', {name:'Export analytics'}).click();
  const stream = await (await exported).createReadStream();
  const chunks: Buffer[] = [];
  for await (const chunk of stream) chunks.push(Buffer.from(chunk));
  const comparison = JSON.parse(Buffer.concat(chunks).toString('utf8')) as Comparison;
  expect(comparison.baseline.generation.input_tokens).toBeGreaterThan(0);
  expect(comparison.optimized.generation?.input_tokens).toBeGreaterThan(0);
  expect(comparison.optimized.generation?.answer).toMatch(/Meridian/i);
  console.log('Document comparison prompt tokens:', comparison.baseline.generation.input_tokens, 'raw,',
    comparison.optimized.generation?.input_tokens, 'optimized');
});
