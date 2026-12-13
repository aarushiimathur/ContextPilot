import { execFileSync } from 'node:child_process';
import { mkdtempSync, rmSync, rmdirSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { resolve } from 'node:path';
import { chromium, expect } from '../frontend/node_modules/@playwright/test/index.mjs';

const root = process.cwd();
const fixtures = mkdtempSync(resolve(tmpdir(), 'contextpilot-streamlit-'));
const python = process.env.CONTEXTPILOT_E2E_PYTHON || 'python';
const scanned = process.env.CP_STREAMLIT_E2E_SCANNED === '1';
const live = process.env.CP_STREAMLIT_E2E_LIVE === '1';
const url = process.env.CP_STREAMLIT_TEST_URL || 'http://127.0.0.1:8501';
const query = 'What project codename does the PDF report record?';
let browser;

try {
  execFileSync(python, ['tests/document_fixtures.py', fixtures], {cwd: root});
  if (scanned) {
    execFileSync(python, ['-c',
      'import sys; sys.path.insert(0,"tests"); from document_fixtures import pdf; pdf(sys.argv[1], scanned=True)',
      resolve(fixtures, 'scan.pdf')], {cwd: root});
  }
  browser = await chromium.launch({channel: process.env.CONTEXTPILOT_E2E_BROWSER || 'msedge'});
  const page = await browser.newPage();
  page.setDefaultTimeout(90000);

  async function navigate(name) {
    await page.getByTestId('stSidebar').getByText(name, {exact:true}).click();
    await expect(page.getByRole('heading', {name, exact:true})).toBeVisible({timeout:90000});
  }

  async function choose(label, value) {
    const group = page.getByRole('radiogroup', {name:label, exact:true});
    await group.getByText(value, {exact:true}).click();
    await expect(group.getByRole('radio', {name:value, exact:true})).toBeChecked();
  }

  async function run(button, completion) {
    const start = performance.now();
    await page.getByRole('button', {name:button, exact:true}).click();
    await expect(page.getByText(completion, {exact:true})).toBeVisible({timeout:590000});
    console.log(button + ' elapsed seconds:', ((performance.now() - start) / 1000).toFixed(2));
  }

  async function download(label, filename) {
    const pending = page.waitForEvent('download');
    await page.frameLocator('iframe[srcdoc*="' + label + '"]').getByRole('link', {name:label}).click();
    const file = await pending;
    expect(file.suggestedFilename()).toBe(filename);
    const stream = await file.createReadStream();
    const chunks = [];
    for await (const chunk of stream) chunks.push(Buffer.from(chunk));
    return Buffer.concat(chunks).toString('utf8');
  }

  await page.goto(url);
  await navigate('Query Playground');
  const input = page.getByLabel('Query', {exact:true});
  await input.fill(query);
  await input.press('Tab');
  await page.locator('input[type=file]').setInputFiles([
    resolve(fixtures, 'meridian_report.pdf'), resolve(fixtures, 'meridian_memo.docx'),
    resolve(root, 'data/samples/images/revenue.png'), resolve(root, 'data/samples/application_ledger.csv'),
    ...(scanned ? [resolve(fixtures, 'scan.pdf')] : []),
  ]);
  await expect(page.getByText(/Attached: .*meridian_report.pdf/)).toBeVisible();
  await page.getByRole('button', {name:'Inspect uploads', exact:true}).click();
  await expect(page.getByRole('heading', {name:'Upload previews'})).toBeVisible({timeout:90000});
  if (scanned) {
    await page.getByTestId('stExpander').getByText('scan.pdf', {exact:true}).click();
    await expect(page.getByText(/ALDER 482/).first()).toBeVisible();
  }
  await page.getByText(/Table plan · meridian_memo.docx/).click();
  const plan = page.getByTestId('stExpander').filter({hasText:/Table plan · meridian_memo.docx/});
  await plan.getByRole('radiogroup', {name:'Aggregate', exact:true}).getByText('sum', {exact:true}).click();
  await expect(plan.getByRole('radio', {name:'sum', exact:true})).toBeChecked();
  await choose('Optimization profile', 'fixed');
  await run('Optimize context', 'Optimization complete');
  await navigate('Optimization Explorer');
  await expect(page.getByText('Strategy: Fixed', {exact:true})).toBeVisible();
  await page.getByRole('tab', {name:'Optimized context'}).click();
  await expect(page.getByText(/30.6/).first()).toBeVisible();

  await navigate('Query Playground');
  await choose('Optimization profile', 'automatic');
  await run('Optimize context', 'Optimization complete');
  await navigate('Optimization Explorer');
  await page.getByRole('tab', {name:'Evidence', exact:true}).click();
  await expect(page.getByText(/Retained text · Chunk/).first()).toBeVisible();
  await navigate('Analytics Dashboard');
  expect(await download('Export analytics CSV', 'contextpilot-analytics.csv')).toContain('Context tokens');
  const optimized = JSON.parse(await download('Export result JSON', 'contextpilot-result.json'));
  expect(optimized.original_context).toContain('Meridian');
  await navigate('Benchmark Dashboard');
  await expect(page.getByRole('heading', {name:'Adaptive ablations'})).toBeVisible();
  console.log('Mixed uploads, fixed and adaptive optimization, 30.6 aggregate, evidence, exports and saved benchmarks verified.');

  if (live) {
    await navigate('Settings');
    await choose('Language model provider', 'Local Ollama');
    await page.getByRole('button', {name:'Save settings'}).click();
    await navigate('Query Playground');
    await run('Optimize & generate', 'Generation complete');
    await expect(page.getByRole('heading', {name:'Model answer'})).toBeVisible();
    await expect(page.getByTestId('stText').getByText(/\bMeridian\b/i).filter({
      hasNotText: /^Attached:/,
    }).last()).toBeVisible();
    await run('Compare baseline', 'Comparison complete');
    await navigate('Analytics Dashboard');
    const result = JSON.parse(await download('Export result JSON', 'contextpilot-result.json'));
    expect(result.baseline.generation.input_tokens).toBeGreaterThan(0);
    expect(result.optimized.generation.input_tokens).toBeGreaterThan(0);
    expect(result.optimized.generation.answer).toMatch(/Meridian/i);
    console.log('Ollama prompt tokens:', result.baseline.generation.input_tokens, 'raw,',
      result.optimized.generation.input_tokens, 'optimized');
  }

  const isolated = await browser.newPage();
  await isolated.goto(url);
  await isolated.getByTestId('stSidebar').getByText('Analytics Dashboard', {exact:true}).click();
  await expect(isolated.getByText('Run an optimization in Query Playground.')).toBeVisible();
  console.log('Independent browser session has no results.');
} finally {
  await browser?.close();
  for (const name of ['meridian_report.pdf', 'meridian_memo.docx', 'scan.pdf']) {
    rmSync(resolve(fixtures, name), {force:true});
  }
  rmdirSync(fixtures);
}
