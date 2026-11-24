#!/usr/bin/env node
// Reproduce the Phase H browser end-to-end capture with no dependencies beyond node >= 22
// (built-in WebSocket) and a Chromium binary. Drives the real UI over CDP: load sample -> run on
// the NPU -> assert the table and canvas populated -> save a screenshot.
//
//   node ui_smoke.mjs --url http://192.168.1.151:8090/ --out docs/phase_h_ui_detect.png
//   CHROME=/path/to/chrome node ui_smoke.mjs
//
// This exists because a single `--screenshot` fires before the capability fetch resolves, so it
// cannot show a populated page, let alone a completed inference.

import { spawn } from 'node:child_process';
import { writeFileSync, mkdtempSync, existsSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import net from 'node:net';

const arg = (k, d) => { const i = process.argv.indexOf(k); return i > 0 ? process.argv[i + 1] : d; };
const URL_ = arg('--url', 'http://192.168.1.151:8090/');
const OUT = arg('--out', 'docs/phase_h_ui_detect.png');
const TIMEOUT = Number(arg('--timeout', '60000'));

function findChrome() {
  if (process.env.CHROME && existsSync(process.env.CHROME)) return process.env.CHROME;
  const cands = [`${process.env.HOME}/.cache/ms-playwright/chromium-1255/chrome-linux64/chrome`,
    '/usr/bin/chromium', '/usr/bin/chromium-browser', '/usr/bin/google-chrome'];
  for (const c of cands) if (existsSync(c)) return c;
  throw new Error('no Chromium found; set CHROME=/path/to/chrome');
}

const freePort = () => new Promise((res, rej) => {
  const s = net.createServer();
  s.on('error', rej);
  s.listen(0, '127.0.0.1', () => { const p = s.address().port; s.close(() => res(p)); });
});

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

async function targets(port) {
  const r = await fetch(`http://127.0.0.1:${port}/json/list`);
  return r.json();
}

class CDP {
  constructor(ws) { this.ws = ws; this.id = 0; this.pending = new Map(); this.errors = [];
    ws.addEventListener('message', (ev) => {
      const m = JSON.parse(ev.data);
      if (m.id && this.pending.has(m.id)) {
        const { res, rej } = this.pending.get(m.id); this.pending.delete(m.id);
        m.error ? rej(new Error(JSON.stringify(m.error))) : res(m.result);
      } else if (m.method === 'Runtime.exceptionThrown') {
        this.errors.push(m.params.exceptionDetails?.exception?.description || 'page exception');
      } else if (m.method === 'Runtime.consoleAPICalled' && m.params.type === 'error') {
        const t = (m.params.args || []).map((a) => a.value ?? a.description ?? '').join(' ');
        if (!t.includes('favicon')) this.errors.push(t);
      }
    });
  }
  send(method, params = {}) {
    const id = ++this.id;
    return new Promise((res, rej) => {
      this.pending.set(id, { res, rej });
      this.ws.send(JSON.stringify({ id, method, params }));
    });
  }
  async eval(expr) {
    const r = await this.send('Runtime.evaluate',
      { expression: expr, returnByValue: true, awaitPromise: true });
    if (r.exceptionDetails) throw new Error(r.exceptionDetails.exception?.description || 'eval failed');
    return r.result.value;
  }
}

async function waitFor(cdp, expr, label, deadline) {
  for (;;) {
    if (await cdp.eval(expr)) return;
    if (Date.now() > deadline) throw new Error(`timeout waiting for ${label}`);
    await sleep(200);
  }
}

const fails = [];
const check = (name, ok, detail = '') => {
  console.log(`  ${ok ? 'PASS' : 'FAIL'}  ${name}${detail ? '  ' + detail : ''}`);
  if (!ok) fails.push(name);
};

const profile = mkdtempSync(join(tmpdir(), 'yolo-ui-'));
const port = await freePort();
const chrome = spawn(findChrome(), [
  '--headless=new', `--remote-debugging-port=${port}`, `--user-data-dir=${profile}`,
  '--no-sandbox', '--disable-gpu', '--disable-dev-shm-usage', '--window-size=1280,1050',
  '--hide-scrollbars', URL_,
], { stdio: ['ignore', 'ignore', 'pipe'] });
let stderr = '';
chrome.stderr.on('data', (d) => { stderr += d; });

const deadline = Date.now() + TIMEOUT;
let ws, cdp;
try {
  let page;
  for (;;) {
    try {
      const ts = await targets(port);
      page = ts.find((t) => t.type === 'page' && t.webSocketDebuggerUrl);
    } catch { /* not up yet */ }
    if (page) break;
    if (Date.now() > deadline) throw new Error(`chromium never exposed a page: ${stderr.slice(-500)}`);
    await sleep(200);
  }
  ws = new WebSocket(page.webSocketDebuggerUrl);
  await new Promise((res, rej) => {
    ws.addEventListener('open', res, { once: true });
    ws.addEventListener('error', rej, { once: true });
  });
  cdp = new CDP(ws);
  await cdp.send('Runtime.enable');
  await cdp.send('Page.enable');
  await cdp.send('Emulation.setDeviceMetricsOverride',
    { width: 1280, height: 1050, deviceScaleFactor: 1, mobile: false });

  console.log(`ui smoke: ${URL_}`);
  await waitFor(cdp, `document.getElementById('caps').textContent.includes('READY')`,
    'capabilities', deadline);
  const caps = await cdp.eval(`document.getElementById('caps').textContent`);
  check('capability banner populated', /READY/.test(caps) && !/NOT READY/.test(caps), caps.trim());

  await cdp.eval(`document.getElementById('sample').click()`);
  await waitFor(cdp, `!document.getElementById('run').disabled`, 'sample loaded', deadline);
  const dims = await cdp.eval(`[document.getElementById('cv').width, document.getElementById('cv').height]`);
  check('canvas sized to the original image', dims[0] > 0 && dims[1] > 0, `${dims[0]}x${dims[1]}`);

  await cdp.eval(`document.getElementById('run').click()`);
  await waitFor(cdp, `document.getElementById('status').textContent.startsWith('done')`,
    'inference', deadline);
  const rows = await cdp.eval(
    `[...document.querySelectorAll('#dets tbody tr')].map(r => [...r.cells].map(c => c.textContent))`);
  check('detection table populated', rows.length > 0, `${rows.length} rows`);
  check('class names resolved (not raw indices)',
    rows.every((r) => /^[a-z ]+$/.test(r[1])), rows.map((r) => r[1]).join(', '));
  const timing = await cdp.eval(`document.getElementById('timing').textContent`);
  check('timing panel reports NPU trunk + CPU head',
    /NPU die/.test(timing) && /CPU/.test(timing), timing.trim());
  // A canvas that was never drawn to is uniformly transparent; prove pixels were written.
  const painted = await cdp.eval(`(() => {
    const c = document.getElementById('cv');
    const d = c.getContext('2d').getImageData(0, 0, c.width, c.height).data;
    let n = 0; for (let i = 3; i < d.length; i += 4) if (d[i] > 0) n++;
    return n;
  })()`);
  check('canvas actually painted', painted > 1000, `${painted} opaque pixels`);
  check('no page errors', cdp.errors.length === 0, cdp.errors.join(' | '));

  const shot = await cdp.send('Page.captureScreenshot', { format: 'png' });
  writeFileSync(OUT, Buffer.from(shot.data, 'base64'));
  console.log(`  [out] ${OUT}`);
  console.log(`  rows: ${JSON.stringify(rows)}`);

  // Segment pass, only if the board advertises it.
  const tasks = await cdp.eval(`fetch('/v1/models').then(r=>r.json()).then(j=>j.tasks)`);
  if (tasks.includes('segment')) {
    console.log('segment pass:');
    await cdp.eval(`(() => {
      const el = document.querySelector('input[name=task][value=segment]');
      el.checked = true; el.dispatchEvent(new Event('change'));
    })()`);
    check('segment radio enabled', await cdp.eval(
      `!document.querySelector('input[name=task][value=segment]').disabled`));
    check('mask opacity control shown', await cdp.eval(`!document.getElementById('maskRow').hidden`));
    await cdp.eval(`document.getElementById('run').click()`);
    await waitFor(cdp, `document.getElementById('status').textContent.includes('masks')`,
      'segmentation', deadline);
    const st = await cdp.eval(`document.getElementById('status').textContent`);
    check('segment run reports masks', /done — \d+ detections, \d+ masks/.test(st), st);
    const t2 = await cdp.eval(`document.getElementById('timing').textContent`);
    check('timing names the CPU proto', /proto CPU/.test(t2), t2.trim());
    // Counting opaque pixels proves nothing here -- the photo is opaque everywhere. Toggle the
    // opacity slider and require the canvas to actually change, which only happens if masks drew.
    const changed = await cdp.eval(`(() => {
      const c = document.getElementById('cv'), g = c.getContext('2d');
      const op = document.getElementById('opacity');
      const grab = () => g.getImageData(0,0,c.width,c.height).data;
      op.value = '0'; op.dispatchEvent(new Event('input'));
      const a = grab();
      op.value = '0.45'; op.dispatchEvent(new Event('input'));
      const b = grab();
      let n = 0;
      for (let i = 0; i < a.length; i += 4)
        if (a[i] !== b[i] || a[i+1] !== b[i+1] || a[i+2] !== b[i+2]) n++;
      return n;
    })()`);
    check('mask overlay changes the canvas', changed > 1000, `${changed} pixels recoloured`);
    const segOut = OUT.replace(/\.png$/, '_segment.png');
    const shot2 = await cdp.send('Page.captureScreenshot', { format: 'png' });
    writeFileSync(segOut, Buffer.from(shot2.data, 'base64'));
    console.log(`  [out] ${segOut}`);
  } else {
    console.log('segment pass skipped: board does not advertise the task');
  }
  check('no page errors (both passes)', cdp.errors.length === 0, cdp.errors.join(' | '));
} catch (e) {
  fails.push(String(e.message || e));
  console.error('ERROR:', e.message || e);
} finally {
  try { ws?.close(); } catch { /* already gone */ }
  chrome.kill('SIGTERM');
  await sleep(500);
  try { rmSync(profile, { recursive: true, force: true }); } catch { /* best effort */ }
}
console.log(fails.length ? `\nFAILURES: ${fails.join(', ')}` : '\nALL PASS');
process.exit(fails.length ? 1 : 0);
