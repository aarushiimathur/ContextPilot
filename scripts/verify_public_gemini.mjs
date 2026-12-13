import { chromium, expect } from '../frontend/node_modules/@playwright/test/index.mjs';

const url = process.env.CP_STREAMLIT_TEST_URL || 'http://127.0.0.1:8501';
const browser = await chromium.launch({channel: process.env.CONTEXTPILOT_E2E_BROWSER || 'msedge'});
const page = await browser.newPage();

try {
  page.setDefaultTimeout(30000);
  await page.goto(url);
  const workspace = page.getByTestId('stSidebar');
  await workspace.getByText('Settings', {exact:true}).click({timeout:90000});
  await expect(page.getByRole('radio', {name:'Hosted Gemini', exact:true})).toBeChecked();
  await workspace.getByText('Query Playground', {exact:true}).click();
  await page.getByRole('button', {name:'Load sample', exact:true}).click();
  const context = page.getByRole('textbox', {name:/Raw text/});
  await expect(context).not.toHaveValue('');
  const consent = page.getByRole('checkbox', {name:/Allow Google Gemini/});
  const actions = [
    page.getByRole('button', {name:'Optimize & generate', exact:true}),
    page.getByRole('button', {name:'Compare baseline', exact:true}),
  ];
  await expect(consent).not.toBeChecked();
  for (const action of actions) await expect(action).toBeEnabled();
  await actions[0].click();
  await expect(page.getByText('Check the consent box before sending evidence to Gemini.', {exact:true})).toBeVisible();
  await page.getByText(/Allow Google Gemini to receive this evidence/).click();
  await expect(consent).toBeChecked();
  for (const action of actions) {
    await expect(action).toBeEnabled({timeout:30000});
    await action.click({trial:true});
  }
  await context.fill('Alex approved the revised plan.');
  await context.press('Tab');
  await expect(consent).not.toBeChecked();
  await actions[1].click();
  await expect(page.getByText('Check the consent box before sending evidence to Gemini.', {exact:true})).toBeVisible();
  console.log('Password-free mode selected Gemini. Both buttons were clickable, and consent blocked submission before approval and after an evidence edit. No provider calls were made.');
} catch (error) {
  console.error((await page.locator('body').ariaSnapshot()).slice(-8000));
  throw error;
} finally {
  await browser.close();
}
