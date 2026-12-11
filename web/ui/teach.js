// Teach page: webcam/video -> MediaPipe hand -> demonstrations on a virtual table -> learned skill (CR.teach)
// -> the simulated G1 executes the skill in the physics sim. Core logic lives in web/core/teach.js.
import { FilesetResolver, HandLandmarker } from '../../node_modules/@mediapipe/tasks-vision/vision_bundle.mjs';

const T = CR.teach, W = CR.world;
const MP = '../node_modules/@mediapipe/tasks-vision/wasm';
const MODEL = 'assets/models/hand_landmarker.task';
const CLOSE_AT = 0.35, OPEN_AT = 0.55, PICK_RADIUS = 0.08; // same thresholds the learner uses
const DT = 1 / W.SIM_HZ, MAX_STEPS_PER_FRAME = 8, EVAL_EPISODES = 50, EVAL_SEED = 9100;
const HEX = { red: '#ff6b5e', blue: '#5f9dff', yellow: '#f2cf5b' };
const BONES = [[0, 1], [1, 2], [2, 3], [3, 4], [0, 5], [5, 6], [6, 7], [7, 8], [5, 9], [9, 10], [10, 11], [11, 12], [9, 13], [13, 14], [14, 15], [15, 16], [13, 17], [17, 18], [18, 19], [19, 20], [0, 17]];

const $ = (id) => document.getElementById(id);
const video = $('video'), overlay = $('overlay'), g2 = overlay.getContext('2d');
const H = T.defaultTableH();
const TB = W.TABLE;
// table plane -> image (inverse of the default image -> table map)
const Hinv = T.homography([{ x: TB.minX, y: TB.maxZ }, { x: TB.maxX, y: TB.maxZ }, { x: TB.maxX, y: TB.minZ }, { x: TB.minX, y: TB.minZ }], [{ x: 0, y: 0 }, { x: 1, y: 0 }, { x: 1, y: 1 }, { x: 0, y: 1 }]);

const state = {
  landmarker: null, stream: null, mirror: false, lastTime: -1,
  seed: 5001, scene: null, held: null, closed: false,
  recording: null, demos: [], skill: null,
  viewer: null, ep: null, acc: 0, last: 0,
};

// ---- virtual demonstration scene (what you see drawn over the camera) ----
function newScene(seed) {
  const world = W.makeWorld(seed);
  state.scene = { seed, world, cubes: world.cubes.map((c) => ({ color: c.color, x: c.pos.x, z: c.pos.z, sorted: false })) };
  state.held = null;
  if (!video.videoWidth) drawIdle();
}

// Before a camera or video starts, still show the virtual table so you can see the layout.
function drawIdle() {
  overlay.width = 640;
  overlay.height = 480;
  g2.clearRect(0, 0, overlay.width, overlay.height);
  drawScene();
}

const toImg = (x, z) => { const p = T.applyH(Hinv, { x, y: z }); return [p.x * overlay.width, p.y * overlay.height]; };

function quad(cx, cz, half, fill, stroke) {
  const pts = [[-1, -1], [1, -1], [1, 1], [-1, 1]].map(([a, b]) => toImg(cx + a * half, cz + b * half));
  g2.beginPath();
  pts.forEach(([x, y], i) => (i ? g2.lineTo(x, y) : g2.moveTo(x, y)));
  g2.closePath();
  if (fill) { g2.fillStyle = fill; g2.fill(); }
  if (stroke) { g2.strokeStyle = stroke; g2.lineWidth = 3; g2.stroke(); }
}

function drawScene() {
  const sc = state.scene;
  for (const bin of sc.world.bins) quad(bin.x, bin.z, W.BIN.inner + W.BIN.wall, 'rgba(255,255,255,0.06)', HEX[bin.color]);
  for (const c of sc.cubes) quad(c.x, c.z, W.CUBE / 2, c.sorted ? HEX[c.color] + '66' : HEX[c.color], state.held === c ? '#ffffff' : null);
}

function drawHand(lm, sample) {
  const w = overlay.width, h = overlay.height;
  g2.strokeStyle = state.closed ? '#b8f56c' : '#5ee6e6';
  g2.lineWidth = 3;
  for (const [a, b] of BONES) { g2.beginPath(); g2.moveTo(lm[a].x * w, lm[a].y * h); g2.lineTo(lm[b].x * w, lm[b].y * h); g2.stroke(); }
  const [gx, gy] = toImg(sample.x, sample.z);
  g2.fillStyle = state.closed ? '#b8f56c' : '#ffffff';
  g2.beginPath(); g2.arc(gx, gy, state.closed ? 12 : 8, 0, 7); g2.fill();
}

// Live feedback only (grab/carry/drop the virtual cube); the learner re-segments the raw samples itself.
function feedback(sample) {
  if (!state.closed && sample.pinch < CLOSE_AT) state.closed = true;
  else if (state.closed && sample.pinch > OPEN_AT) state.closed = false;
  const sc = state.scene;
  if (state.closed && !state.held) {
    const near = sc.cubes.filter((c) => !c.sorted).map((c) => [c, Math.hypot(c.x - sample.x, c.z - sample.z)]).sort((a, b) => a[1] - b[1])[0];
    if (near && near[1] < PICK_RADIUS) state.held = near[0];
  } else if (state.closed && state.held) {
    Object.assign(state.held, { x: sample.x, z: sample.z });
  } else if (!state.closed && state.held) {
    const bin = sc.world.bins.find((b) => b.color === state.held.color);
    state.held.sorted = Math.abs(state.held.x - bin.x) < W.BIN.inner && Math.abs(state.held.z - bin.z) < W.BIN.inner;
    state.held = null;
  }
  $('handState').textContent = `hand: ${state.closed ? 'PINCH (grab)' : 'open'} · pinch ${sample.pinch.toFixed(2)}${state.recording ? ' · recording' : ''}`;
}

function onFrame(result, t) {
  overlay.width = video.videoWidth || 640;
  overlay.height = video.videoHeight || 480;
  g2.clearRect(0, 0, overlay.width, overlay.height);
  if (!state.scene) return;
  drawScene();
  const raw = result.landmarks[0];
  if (!raw) { $('handState').textContent = 'hand: not visible'; return; }
  const lm = state.mirror ? raw.map((p) => ({ x: 1 - p.x, y: p.y })) : raw; // selfie view: move right, cube moves right
  const sample = T.handSample(lm, H, t);
  feedback(sample);
  drawHand(lm, sample);
  if (state.recording) state.recording.samples.push(sample);
}

function trackLoop() {
  if (state.landmarker && video.readyState >= 2 && video.currentTime !== state.lastTime) {
    state.lastTime = video.currentTime;
    onFrame(state.landmarker.detectForVideo(video, performance.now()), video.currentTime);
  }
  requestAnimationFrame(trackLoop);
}

// ---- sources ----
async function useWebcam() {
  try {
    state.stream = await navigator.mediaDevices.getUserMedia({ video: { width: 640, height: 480 } });
  } catch (err) {
    return setStatus('Webcam unavailable: ' + err.message);
  }
  video.removeAttribute('src');
  video.srcObject = state.stream;
  setMirror(true);
  await video.play();
  $('record').disabled = false;
  setStatus('Webcam on. Pinch over a cube, carry it into the bin of the same colour, open your hand. Then press Record.');
}

function useFile(file) {
  if (state.stream) state.stream.getTracks().forEach((t) => t.stop());
  state.stream = null;
  video.srcObject = null;
  video.src = URL.createObjectURL(file);
  video.loop = false;
  setMirror(false);
  video.play().catch(() => {});
  $('record').disabled = false;
  setStatus('Video loaded: ' + file.name + '. Press Record, then play it through.');
}

function setMirror(on) {
  state.mirror = on;
  video.classList.toggle('mirror', on);
}

// ---- demonstrations ----
function toggleRecord() {
  if (!state.recording) {
    newScene(state.seed);
    state.recording = { seed: state.seed, samples: [] };
    $('record').textContent = '■ Stop & save demo';
    $('record').classList.add('rec');
    return;
  }
  const rec = state.recording;
  state.recording = null;
  $('record').textContent = '● Record demo';
  $('record').classList.remove('rec');
  addDemo(rec);
  state.seed += 1;
  newScene(state.seed);
}

function addDemo(rec) {
  const world = W.makeWorld(rec.seed), demo = T.segmentDemo(rec.samples);
  const tasks = T.demoToTasks(demo, world);
  state.demos.push({ seed: rec.seed, samples: rec.samples, demo, world, tasks });
  const li = document.createElement('li');
  li.textContent = `layout ${rec.seed}: ${rec.samples.length} frames, ${tasks.length} task(s)${tasks.length ? ' — ' + tasks.map((t) => t.color).join(', ') : ' (no complete pick → place found)'}`;
  $('demos').append(li);
  refreshCounts();
}

function refreshCounts() {
  const n = state.demos.length, tasks = state.demos.reduce((a, d) => a + d.tasks.length, 0);
  $('m-demos').textContent = `${n} / ${tasks}`;
  $('train').disabled = tasks === 0;
  $('saveDemos').disabled = $('clearDemos').disabled = n === 0;
}

function saveJson(obj, name) {
  const a = Object.assign(document.createElement('a'), { href: URL.createObjectURL(new Blob([JSON.stringify(obj)], { type: 'application/json' })), download: name });
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 1000);
}

async function loadDemos(file) {
  try {
    const data = JSON.parse(await file.text());
    if (data.schema !== 'code-red/demos@1' || !Array.isArray(data.demos)) throw new Error('not a CODE RED demos file');
    for (const d of data.demos) addDemo({ seed: d.seed, samples: d.samples });
    setStatus(`Loaded ${data.demos.length} demo(s).`);
  } catch (err) {
    setStatus('Could not load demos: ' + err.message);
  }
}

// ---- train + run ----
function train() {
  try {
    state.skill = T.learnSkill(state.demos.map((d) => ({ demo: d.demo, world: d.world })));
  } catch (err) {
    return setStatus(err.message);
  }
  const s = state.skill;
  $('m-speed').textContent = `${s.speed.mean.toFixed(2)} m/s`;
  drawShape(s.shape.profile);
  $('run').disabled = $('evaluate').disabled = $('saveSkill').disabled = false;
  setStatus(`Skill learned from ${s.n_demos} demo(s), ${s.n_tasks} task(s). Release offset ${(100 * s.release.dx).toFixed(1)} / ${(100 * s.release.dz).toFixed(1)} cm. Now run it on the robot.`);
}

function drawShape(profile) {
  const c = $('shape'), g = c.getContext('2d'), w = c.width, h = c.height, mid = h / 2;
  g.clearRect(0, 0, w, h);
  g.strokeStyle = '#2c3a38'; g.beginPath(); g.moveTo(0, mid); g.lineTo(w, mid); g.stroke();
  g.strokeStyle = '#b8f56c'; g.lineWidth = 2; g.beginPath();
  profile.forEach((v, i) => { const x = (i / (profile.length - 1)) * w, y = mid - v * h * 2; i ? g.lineTo(x, y) : g.moveTo(x, y); });
  g.stroke();
  g.fillStyle = '#8fa19c'; g.font = '12px ui-monospace, monospace';
  g.fillText('learned carry path: sideways bend along pick → place (your demos, averaged)', 8, 14);
}

function runSkill() {
  const seed = EVAL_SEED + Math.floor(Math.random() * 1000);
  state.ep = CR.runner.createEpisode(seed, { policy: T.createSkillPolicy(state.skill) });
  state.acc = 0;
  setStatus(`Running your skill on layout ${seed} in the physics simulation…`);
}

function evaluate() {
  setStatus(`Evaluating on ${EVAL_EPISODES} new layouts (physics sim)…`);
  setTimeout(() => {
    const r = T.evaluateSkill(state.skill, EVAL_EPISODES, EVAL_SEED);
    const base = CR.runner.runBatch(EVAL_EPISODES, EVAL_SEED).summary;
    $('m-skill').textContent = `${Math.round(100 * r.successRate)}%`;
    $('m-base').textContent = `${Math.round(100 * base.successRate)}%`;
    const fails = Object.entries(r.failures).map(([k, v]) => `${k} ×${v}`).join(', ') || 'none';
    setStatus(`Your skill: ${Math.round(100 * r.successRate)}% of ${EVAL_EPISODES} layouts sorted completely (mean ${r.meanTime.toFixed(1)} s, failures: ${fails}). Scripted baseline: ${Math.round(100 * base.successRate)}%.`);
  }, 30);
}

function simLoop(now) {
  requestAnimationFrame(simLoop);
  const dt = Math.min(0.1, (now - (state.last || now)) / 1000);
  state.last = now;
  const ep = state.ep;
  if (ep && !ep.done) {
    state.acc += dt;
    for (let n = 0; state.acc >= DT && !ep.done && n < MAX_STEPS_PER_FRAME; n++) { CR.runner.stepEpisode(ep); state.acc -= DT; }
    if (ep.done) setStatus(ep.success ? `Done: your skill sorted every cube in ${ep.world.t.toFixed(1)} s.` : `Episode failed: ${ep.failure}.`);
  }
  if (state.viewer && ep) state.viewer.sync(ep);
  if (state.viewer) state.viewer.render();
}

const setStatus = (msg) => ($('status').textContent = msg);

function bind() {
  $('webcam').onclick = useWebcam;
  $('file').onchange = (e) => e.target.files[0] && useFile(e.target.files[0]);
  $('record').onclick = toggleRecord;
  $('layout').onclick = () => { state.seed += 1; newScene(state.seed); };
  $('saveDemos').onclick = () => saveJson({ schema: 'code-red/demos@1', demos: state.demos.map((d) => ({ seed: d.seed, samples: d.samples })) }, 'demos.json');
  $('loadDemos').onchange = (e) => e.target.files[0] && loadDemos(e.target.files[0]);
  $('clearDemos').onclick = () => { state.demos = []; $('demos').innerHTML = ''; refreshCounts(); };
  $('train').onclick = train;
  $('run').onclick = runSkill;
  $('evaluate').onclick = evaluate;
  $('saveSkill').onclick = () => saveJson(state.skill, 'taught-skill.json');
}

async function boot() {
  bind();
  newScene(state.seed);
  try {
    state.viewer = await CR.viewer.init($('sim'));
  } catch (err) {
    setStatus('3D view unavailable: ' + err.message);
  }
  requestAnimationFrame(simLoop);
  try {
    const fileset = await FilesetResolver.forVisionTasks(MP);
    state.landmarker = await HandLandmarker.createFromOptions(fileset, { baseOptions: { modelAssetPath: MODEL, delegate: 'CPU' }, runningMode: 'VIDEO', numHands: 1 });
  } catch (err) {
    return setStatus('Could not load the hand model: ' + err.message);
  }
  trackLoop();
}

boot();
