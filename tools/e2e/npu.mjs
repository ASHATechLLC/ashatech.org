/**
 * Exercises the WebNN execution path against a mock implementation, so the
 * graph construction, weight layout, batching and fallback behaviour are
 * tested even on a machine with no neural accelerator.
 *
 *   node tools/e2e/npu.mjs
 */
import { chromium } from 'playwright';
import { createStaticServer } from '../serve.mjs';

const PORT = 8235;
const server = createStaticServer();
await new Promise((r) => server.listen(PORT, r));

const browser = await chromium.launch({
  executablePath: process.env.CHROMIUM_PATH || '/opt/pw-browsers/chromium-1194/chrome-linux/chrome',
  args: ['--no-sandbox'],
});

let failures = 0;
const check = (name, ok, detail) => {
  console.log(`  ${ok ? 'PASS' : 'FAIL'}  ${name}${detail ? ` — ${detail}` : ''}`);
  if (!ok) failures++;
};

/** Run one scenario in a fresh page with the mock configured. */
async function scenario(label, mockConfig, body) {
  console.log(`\n=== ${label} ===`);
  const page = await browser.newPage();
  const errors = [];
  page.on('pageerror', (e) => errors.push(String(e)));
  await page.addInitScript(`window.__webnnMock = ${JSON.stringify(mockConfig)};`);
  await page.addInitScript({ path: new URL('./webnn-mock.js', import.meta.url).pathname });
  await page.goto(`http://localhost:${PORT}/tools/e2e/nn-harness.html`);
  await page.waitForFunction('window.nnReady === true', { timeout: 20000 });
  const result = await page.evaluate(() => window.runNn());
  await body(result, page);
  if (errors.length) {
    console.log(`  page errors: ${errors.join(' | ')}`);
    failures += errors.length;
  }
  await page.close();
}

await scenario('NPU available, compute() API', { devices: ['npu'], mode: 'compute' }, (r) => {
  console.log(`  device=${r.device} style=${r.style} verification=${r.verification?.toExponential(2)}`);
  console.log(`  contexts requested: ${r.calls.contexts.join(', ')} · graphs built: ${r.calls.builds}`);
  check('selected the NPU', r.device === 'npu');
  check('used compute() path', r.style === 'compute');
  check('asked for npu first', r.calls.contexts[0] === 'npu');
  // Two graphs per runner (batched + single); the harness makes two runners,
  // its own and the profiler's.
  check('builds a graph per batch size', r.calls.builds % 2 === 0 && r.calls.builds >= 2,
    `${r.calls.builds} builds`);
  check('matches JS reference (single row)', r.singleMaxDiff < 1e-5, r.singleMaxDiff.toExponential(2));
  check('matches JS reference (batch of 300)', r.batchMaxDiff < 1e-5, r.batchMaxDiff.toExponential(2));
  check('tail rows correct past chunk size', r.tailMaxDiff < 1e-5, r.tailMaxDiff.toExponential(2));
  check('profiler reports npu', r.profileDevice === 'npu', r.profileDevice);
  check('automation rows produced', r.automationRows > 0, `${r.automationRows}`);
});

await scenario('NPU available, dispatch()/MLTensor API', { devices: ['npu'], mode: 'dispatch' }, (r) => {
  console.log(`  device=${r.device} style=${r.style} dispatches=${r.calls.dispatches}`);
  check('selected the NPU', r.device === 'npu');
  check('used dispatch() path', r.style === 'dispatch');
  check('matches JS reference (batch)', r.batchMaxDiff < 1e-5, r.batchMaxDiff.toExponential(2));
  check('dispatched more than once for a large batch', r.calls.dispatches > 2, `${r.calls.dispatches}`);
});

await scenario('no NPU, GPU present', { devices: ['gpu'], mode: 'compute' }, (r) => {
  console.log(`  device=${r.device}, contexts tried: ${r.calls.contexts.join(', ')}`);
  check('falls back to GPU', r.device === 'gpu');
  check('tried npu before gpu', r.calls.contexts[0] === 'npu' && r.calls.contexts.includes('gpu'));
  check('still numerically correct', r.batchMaxDiff < 1e-5);
});

await scenario('no WebNN devices at all', { devices: [], mode: 'compute' }, (r) => {
  console.log(`  device=${r.device}, notes: ${(r.notes || []).join(' | ')}`);
  check('falls back to JavaScript', r.device === 'javascript');
  check('still produces decisions', r.automationRows > 0, `${r.automationRows}`);
});

await scenario('accelerator returns wrong numbers', { devices: ['npu'], mode: 'compute', corrupt: true }, (r) => {
  console.log(`  device=${r.device}, notes: ${(r.notes || []).join(' | ')}`);
  check('rejects a miscomputing accelerator', r.device === 'javascript');
  check('explains why', (r.notes || []).some((n) => /mismatch/i.test(n)), (r.notes || []).join('|'));
});

await browser.close();
server.close();
console.log(failures === 0 ? '\nWebNN path checks passed.' : `\n${failures} WebNN check(s) failed.`);
process.exit(failures === 0 ? 0 : 1);
