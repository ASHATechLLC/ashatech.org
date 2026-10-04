/**
 * Drives the real interface in a browser: uploads stems through the file
 * input, runs a master, and checks the result panel reports sane numbers.
 *
 *   node tools/e2e/ui.mjs [--shots <dir>]
 */
import { mkdtempSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { chromium } from 'playwright';
import { createStaticServer } from '../serve.mjs';
import { makeStems } from './make-stems.mjs';

const argv = process.argv.slice(2);
const shotDir = argv.includes('--shots') ? argv[argv.indexOf('--shots') + 1] : null;

const PORT = 8234;
const server = createStaticServer();
await new Promise((r) => server.listen(PORT, r));

const stemDir = mkdtempSync(join(tmpdir(), 'asha-stems-'));
const files = makeStems(stemDir, 10);
console.log(`generated ${files.length} stems in ${stemDir}`);

const browser = await chromium.launch({
  executablePath: process.env.CHROMIUM_PATH || '/opt/pw-browsers/chromium-1194/chrome-linux/chrome',
  args: ['--no-sandbox', '--enable-features=WebMachineLearningNeuralNetwork',
    '--autoplay-policy=no-user-gesture-required'],
});
const page = await browser.newPage({ viewport: { width: 1280, height: 1000 } });
const problems = [];
page.on('console', (msg) => {
  if (msg.type() === 'error') problems.push(`console: ${msg.text()}`);
});
page.on('pageerror', (err) => problems.push(`pageerror: ${String(err)}`));
page.on('response', (res) => {
  if (res.status() >= 400) problems.push(`HTTP ${res.status()} ${res.url()}`);
});

let failures = 0;
const check = (name, ok, detail) => {
  console.log(`  ${ok ? 'PASS' : 'FAIL'}  ${name}${detail ? ` — ${detail}` : ''}`);
  if (!ok) failures++;
};

await page.goto(`http://localhost:${PORT}/apps/master/index.html`);
await page.waitForFunction('window.__ashaMaster !== undefined', { timeout: 20000 });

check('title', (await page.title()).includes('Asha Master'));
await page.waitForFunction(
  () => !document.getElementById('backend-label').textContent.includes('detecting'),
  { timeout: 20000 },
);
const backend = await page.textContent('#backend-label');
console.log(`  backend badge: "${backend}"`);
check('backend reported', backend.length > 0 && !backend.includes('detecting'));

check('run disabled with no stems', await page.isDisabled('#run'));

// Upload through the real input element.
await page.setInputFiles('#file-input', files);
await page.waitForSelector('#stem-list tbody tr', { timeout: 30000 });
const rows = await page.locator('#stem-list tbody tr').count();
check('all stems listed', rows === files.length, `${rows} rows`);
const summary = await page.textContent('#stem-summary');
console.log(`  ${summary.trim()}`);
check('run enabled after upload', !(await page.isDisabled('#run')));

if (shotDir) await page.screenshot({ path: join(shotDir, 'app-loaded.png'), fullPage: true });

// Master it.
await page.click('#run');
await page.waitForSelector('#results:not([hidden])', { timeout: 180000 });
await page.waitForFunction(
  () => document.getElementById('progress').hidden === true,
  { timeout: 180000 },
);

const metricText = await page.textContent('#metrics');
const metrics = await page.locator('.metric').count();
check('metrics rendered', metrics >= 6, `${metrics} tiles`);

const result = await page.evaluate(() => {
  const r = window.__ashaMaster.state.result;
  return {
    lufs: r.postLoudness.integrated,
    truePeak: r.master.truePeak.max,
    targetLufs: r.target.lufs,
    ceiling: r.target.ceiling,
    converged: r.master.converged,
    automation: r.decision.automation.length,
    backend: r.decision.backend.device,
    inferenceMs: r.decision.inferenceMs,
    eq: r.decision.global.eq,
    duration: r.master.buffer.duration,
  };
});
console.log(`  result: ${result.lufs.toFixed(2)} LUFS / ${result.truePeak.toFixed(2)} dBTP`
  + ` · ${result.automation} automation rows · inference ${result.inferenceMs.toFixed(1)}ms`);
console.log(`  EQ: ${result.eq.map((v) => v.toFixed(1)).join(', ')} dB`);

check('loudness on target', Math.abs(result.lufs - result.targetLufs) <= 0.5,
  `${result.lufs.toFixed(2)} vs ${result.targetLufs}`);
check('ceiling respected', result.truePeak <= result.ceiling + 0.05,
  `${result.truePeak.toFixed(2)} <= ${result.ceiling}`);
check('converged', result.converged);

// Charts must actually have drawn something.
const chartInk = await page.evaluate(() => {
  const out = {};
  for (const id of ['chart-spectrum', 'chart-eq', 'chart-loudness']) {
    const c = document.getElementById(id);
    const ctx = c.getContext('2d');
    const data = ctx.getImageData(0, 0, c.width, c.height).data;
    let lit = 0;
    for (let i = 3; i < data.length; i += 4) if (data[i] > 8) lit++;
    out[id] = { pixels: lit, width: c.width, height: c.height };
  }
  return out;
});
for (const [id, info] of Object.entries(chartInk)) {
  check(`${id} drawn`, info.pixels > 500, `${info.pixels} lit pixels at ${info.width}x${info.height}`);
}

// Decisions and diagnostics content.
const decisions = await page.textContent('#decisions');
check('decisions explained', decisions.includes('target curve') && decisions.length > 400,
  `${decisions.length} chars`);
const diagnostics = await page.textContent('#diagnostics');
check('diagnostics listed', diagnostics.includes('inference') || diagnostics.includes('compute'),
  `${diagnostics.length} chars`);

// A/B player.
await page.click('.ab-btn[data-version="before"]');
const beforeActive = await page.getAttribute('.ab-btn[data-version="before"]', 'class');
check('A/B switches version', beforeActive.includes('is-active'));
await page.click('#play');
await page.waitForTimeout(600);
const playing = await page.evaluate(() => window.__ashaMaster.player.playing);
check('playback starts', playing === true);
await page.click('#play');

// Export.
const downloadPromise = page.waitForEvent('download', { timeout: 30000 });
await page.click('#download');
const download = await downloadPromise;
const name = download.suggestedFilename();
console.log(`  download: ${name}`);
check('wav download offered', /\.wav$/.test(name) && name.includes('48k'), name);

// Changing the target must invalidate the stale result.
await page.click('.target-card:has-text("Club")');
const resultsHidden = await page.getAttribute('#results', 'hidden');
check('result invalidated when target changes', resultsHidden !== null);

if (shotDir) {
  await page.click('#run');
  await page.waitForSelector('#results:not([hidden])', { timeout: 180000 });
  await page.waitForFunction(() => document.getElementById('progress').hidden === true, { timeout: 180000 });
  await page.screenshot({ path: join(shotDir, 'app-result.png'), fullPage: true });
}

if (problems.length) {
  console.log(`\nBrowser problems:\n${problems.map((p) => `  ${p}`).join('\n')}`);
  failures += problems.length;
}

await browser.close();
server.close();
console.log(failures === 0 ? '\nUI checks passed.' : `\n${failures} UI check(s) failed.`);
process.exit(failures === 0 ? 0 : 1);
