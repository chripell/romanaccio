'use strict';
// Zero-build test bench. No frameworks, no CDN, no build step -- it must run from the board's
// own filesystem with no network access.

const COCO = ['person','bicycle','car','motorcycle','airplane','bus','train','truck','boat',
'traffic light','fire hydrant','stop sign','parking meter','bench','bird','cat','dog','horse',
'sheep','cow','elephant','bear','zebra','giraffe','backpack','umbrella','handbag','tie',
'suitcase','frisbee','skis','snowboard','sports ball','kite','baseball bat','baseball glove',
'skateboard','surfboard','tennis racket','bottle','wine glass','cup','fork','knife','spoon',
'bowl','banana','apple','sandwich','orange','broccoli','carrot','hot dog','pizza','donut',
'cake','chair','couch','potted plant','bed','dining table','toilet','tv','laptop','mouse',
'remote','keyboard','cell phone','microwave','oven','toaster','sink','refrigerator','book',
'clock','vase','scissors','teddy bear','hair drier','toothbrush'];

const $ = (id) => document.getElementById(id);
const cv = $('cv'), ctx = cv.getContext('2d');
let img = null, file = null, ready = false, lastDets = [];

function hue(i) { return `hsl(${(i * 47) % 360} 85% 60%)`; }

async function loadCaps() {
  try {
    const c = await (await fetch('/v1/models')).json();
    ready = !!c.ready;
    const bits = [`<span class="${ready ? 'ok' : 'bad'}">${ready ? 'READY' : 'NOT READY'}</span>`,
      `img ${c.img}`, `die ${c.die}`, `head: ${c.head_device}`,
      `${(c.loadables || []).length} loadables`];
    if ((c.missing_loadables || []).length) bits.push(`missing: ${c.missing_loadables.join(', ')}`);
    if (!c.head_weights) bits.push('head weights missing');
    $('caps').innerHTML = bits.join(' · ');
  } catch (e) {
    $('caps').innerHTML = `<span class="bad">cannot reach /v1/models: ${e}</span>`;
  }
  syncRun();
}

function syncRun() { $('run').disabled = !(ready && file); }

function setFile(f) {
  if (!f) return;
  file = f;
  const url = URL.createObjectURL(f);
  const im = new Image();
  im.onload = () => {
    img = im;
    cv.width = im.naturalWidth; cv.height = im.naturalHeight;
    lastDets = []; draw();
    $('status').textContent = `${f.name} — ${im.naturalWidth}×${im.naturalHeight}`;
    $('status').className = 'status';
    syncRun();
  };
  im.onerror = () => { $('status').textContent = 'cannot decode that file in the browser'; };
  im.src = url;
}

function draw() {
  if (!img) return;
  ctx.clearRect(0, 0, cv.width, cv.height);
  ctx.drawImage(img, 0, 0);
  const s = Math.max(1, cv.width / 700);
  ctx.lineWidth = 2 * s;
  ctx.font = `${12 * s}px ui-monospace, monospace`;
  ctx.textBaseline = 'top';
  lastDets.forEach((d, i) => {
    const [x, y, w, h] = d.bbox, col = hue(d.category_id);
    ctx.strokeStyle = col;
    ctx.strokeRect(x, y, w, h);
    const label = `${COCO[d.category_id] || d.category_id} ${d.score.toFixed(2)}`;
    const tw = ctx.measureText(label).width + 6 * s;
    const ty = Math.max(0, y - 15 * s);
    ctx.fillStyle = col;
    ctx.fillRect(x, ty, tw, 15 * s);
    ctx.fillStyle = '#0b0e12';
    ctx.fillText(label, x + 3 * s, ty + 2 * s);
  });
}

function table(dets) {
  const tb = $('dets').querySelector('tbody');
  tb.innerHTML = '';
  dets.forEach((d, i) => {
    const [x, y, w, h] = d.bbox;
    const tr = document.createElement('tr');
    [i + 1, COCO[d.category_id] || d.category_id, d.score.toFixed(3),
     x.toFixed(1), y.toFixed(1), w.toFixed(1), h.toFixed(1)].forEach((v, k) => {
      const td = document.createElement('td');
      td.textContent = v;
      if (k === 1) td.style.color = hue(d.category_id);
      tr.appendChild(td);
    });
    tb.appendChild(tr);
  });
}

async function run() {
  if (!file) return;
  $('run').disabled = true;
  $('status').className = 'status';
  $('status').textContent = 'running on the NPU…';
  const fd = new FormData();
  fd.append('file', file);
  fd.append('conf', $('conf').value);
  fd.append('iou', $('iou').value);
  const t0 = performance.now();
  try {
    const r = await fetch('/v1/detect', { method: 'POST', body: fd });
    const j = await r.json();
    $('raw').textContent = JSON.stringify(j, null, 2);
    if (!r.ok) {
      $('status').className = 'status err';
      $('status').textContent = `HTTP ${r.status}: ${j.error || 'failed'}\n` +
        (j.stderr || j.stdout || '');
      return;
    }
    lastDets = j.detections;
    draw(); table(lastDets);
    const wall = performance.now() - t0;
    $('timing').innerHTML = `board pipeline <b>${j.ms} ms</b> · round trip ` +
      `<b>${wall.toFixed(0)} ms</b> · <b>${j.n}</b> detections · ` +
      `trunk <b>NPU die ${$('caps').textContent.match(/die (\d)/)?.[1] ?? '?'}</b> · head <b>CPU</b>`;
    $('status').textContent = `done — ${j.n} detections`;
  } catch (e) {
    $('status').className = 'status err';
    $('status').textContent = String(e);
  } finally {
    syncRun();
  }
}

async function loadSample() {
  const msg = $('samplemsg');
  try {
    const { samples } = await (await fetch('/v1/samples')).json();
    if (!samples || !samples.length) { msg.textContent = 'no samples on the board'; return; }
    const name = samples[0];
    const r = await fetch('/v1/samples/' + encodeURIComponent(name));
    if (!r.ok) { msg.textContent = `sample fetch failed: ${r.status}`; return; }
    setFile(new File([await r.blob()], name, { type: r.headers.get('content-type') || 'image/jpeg' }));
    msg.textContent = name;
  } catch (e) { msg.textContent = String(e); }
}

$('sample').addEventListener('click', loadSample);
$('file').addEventListener('change', (e) => setFile(e.target.files[0]));
$('run').addEventListener('click', run);
['conf', 'iou'].forEach((k) => {
  $(k).addEventListener('input', () => { $(k + 'v').textContent = $(k).value; });
});
const drop = $('drop');
['dragenter', 'dragover'].forEach((ev) => drop.addEventListener(ev, (e) => {
  e.preventDefault(); drop.classList.add('hot');
}));
['dragleave', 'drop'].forEach((ev) => drop.addEventListener(ev, (e) => {
  e.preventDefault(); drop.classList.remove('hot');
}));
drop.addEventListener('drop', (e) => setFile(e.dataTransfer.files[0]));
loadCaps();
