// Body + hand mocap page: plays a real video (sample, file or webcam) and runs two MediaPipe models on
// each frame (CPU): Pose Landmarker (33 body keypoints) and Hand Landmarker (21 per hand). It draws the
// 2D keypoints on the frame and a live 3D skeleton: body in metres around the hips, hands attached at the wrists.
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { FilesetResolver, HandLandmarker, PoseLandmarker } from '../../node_modules/@mediapipe/tasks-vision/vision_bundle.mjs';

const MP = '../node_modules/@mediapipe/tasks-vision/wasm';
const HAND_MODEL = 'assets/models/hand_landmarker.task';
const POSE_MODEL = 'assets/models/pose_landmarker_full.task';
const HAND_BONES = [[0, 1], [1, 2], [2, 3], [3, 4], [0, 5], [5, 6], [6, 7], [7, 8], [5, 9], [9, 10], [10, 11], [11, 12], [9, 13], [13, 14], [14, 15], [15, 16], [13, 17], [17, 18], [18, 19], [19, 20], [0, 17]];
const BODY_BONES = [[11, 12], [11, 13], [13, 15], [12, 14], [14, 16], [11, 23], [12, 24], [23, 24], [23, 25], [25, 27], [24, 26], [26, 28], [27, 29], [29, 31], [27, 31], [28, 30], [30, 32], [28, 32], [0, 1], [1, 2], [2, 3], [3, 7], [0, 4], [4, 5], [5, 6], [6, 8], [9, 10]];
const WRIST = { 15: 'left', 16: 'right' }; // pose indices of the two wrists
const MIN_VIS = 0.5; // pose keypoints less visible than this are hidden (e.g. legs out of frame)
const HAND_COLOR = { Left: 0x5ee6e6, Right: 0xb8f56c }, BODY_COLOR = 0xffb35c;
const CREDITS = {
  'assets/videos/body-squat.webm': 'Video: "Squat - exercise demonstration video", Wikimedia Commons, CC BY 3.0.',
  'assets/videos/body-shoulder-press.webm': 'Video: "Shoulder press - exercise demonstration video", Wikimedia Commons, CC BY 3.0.',
  'assets/videos/body-deadlift.webm': 'Video: "Deadlift - exercise demonstration video", Wikimedia Commons, CC BY 3.0.',
  'assets/videos/sign-alphabet-ghana.webm': 'Video: "Alphabets - Ghanaian Sign Language", Wikimedia Commons, CC0.',
  'assets/videos/hand-wave.webm': 'Video: "HandWaveExample", Wikimedia Commons, CC BY-SA 4.0.',
  'assets/videos/nsl-my-dear-friend.webm': 'Video: "My dear friend" in Nigerian Sign Language, Wikimedia Commons, CC BY-SA 4.0.',
  'assets/videos/nsl-yes-i-am-a-woman.webm': 'Video: "Yes, I am a woman" in Nigerian Sign Language, Wikimedia Commons, CC BY-SA 4.0.',
  'assets/videos/nsl-tomorrow-tuesday.webm': 'Video: "Tomorrow will be Tuesday" in Nigerian Sign Language, Wikimedia Commons, CC BY-SA 4.0.',
};

const $ = (id) => document.getElementById(id);
const video = $('video'), overlay = $('overlay'), ctx2d = overlay.getContext('2d');
const track = { source: '', frames: [], seen: 0, tracked: 0, lastTime: -1 };
let handLm = null, poseLm = null, stream = null;

async function loadModels() {
  const fileset = await FilesetResolver.forVisionTasks(MP);
  [handLm, poseLm] = await Promise.all([
    HandLandmarker.createFromOptions(fileset, { baseOptions: { modelAssetPath: HAND_MODEL, delegate: 'CPU' }, runningMode: 'VIDEO', numHands: 2 }),
    PoseLandmarker.createFromOptions(fileset, { baseOptions: { modelAssetPath: POSE_MODEL, delegate: 'CPU' }, runningMode: 'VIDEO', numPoses: 1 }),
  ]);
  $('s-status').textContent = 'ready';
}

// ---- 3D view ----
function makeScene() {
  const host = $('view3d');
  const renderer = new THREE.WebGLRenderer({ antialias: true });
  renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
  host.append(renderer.domElement);
  const scene = new THREE.Scene();
  scene.background = new THREE.Color(0x07090a);
  const camera = new THREE.PerspectiveCamera(40, 16 / 10, 0.01, 20);
  camera.position.set(0.9, 0.2, 2.6);
  const controls = new OrbitControls(camera, renderer.domElement);
  controls.target.set(0, -0.05, 0);
  controls.enableDamping = true;
  const grid = new THREE.GridHelper(3, 30, 0x2c3a38, 0x1a2322);
  scene.add(new THREE.HemisphereLight(0xffffff, 0x223333, 2.2), grid);
  const resize = () => {
    const w = host.clientWidth, h = host.clientHeight;
    renderer.setSize(w, h, false);
    camera.aspect = w / h;
    camera.updateProjectionMatrix();
  };
  resize();
  addEventListener('resize', resize);
  return { scene, grid, render: () => { controls.update(); renderer.render(scene, camera); } };
}

function makeSkeleton(scene, n, bones, radius, color) {
  const group = new THREE.Group();
  const mat = new THREE.MeshStandardMaterial({ color, roughness: 0.4 });
  const joints = Array.from({ length: n }, () => { const m = new THREE.Mesh(new THREE.SphereGeometry(radius, 12, 8), mat); group.add(m); return m; });
  const geo = new THREE.BufferGeometry().setAttribute('position', new THREE.BufferAttribute(new Float32Array(bones.length * 6), 3));
  const lines = new THREE.LineSegments(geo, new THREE.LineBasicMaterial({ color }));
  group.add(lines);
  group.visible = false;
  scene.add(group);
  return { group, joints, lines, mat, bones };
}

// MediaPipe world coords: x right, y down, z away from the camera -> three.js: y up, z toward the viewer.
const toV3 = (p) => new THREE.Vector3(p.x, -p.y, -p.z);

function poseSkeleton(sk, pts, shown, color) {
  pts.forEach((p, i) => { sk.joints[i].position.copy(p); sk.joints[i].visible = shown[i]; });
  const arr = sk.lines.geometry.attributes.position.array;
  sk.bones.forEach(([a, b], k) => {
    const on = shown[a] && shown[b];
    (on ? pts[a] : pts[0]).toArray(arr, k * 6);
    (on ? pts[b] : pts[0]).toArray(arr, k * 6 + 3); // hidden bone collapses to a point
  });
  sk.lines.geometry.attributes.position.needsUpdate = true;
  if (color !== undefined) { sk.mat.color.setHex(color); sk.lines.material.color.setHex(color); }
  sk.group.visible = true;
}

// Each detected hand goes to the nearer pose wrist (in the image); its 3D points are moved onto that wrist.
function attachHands(pose, hands) {
  return hands.landmarks.map((lm, k) => {
    const side = hands.handedness[k][0].categoryName;
    let at = null;
    if (pose) {
      const idx = Object.keys(WRIST).map(Number).sort((a, b) => dist2(pose.image[a], lm[0]) - dist2(pose.image[b], lm[0]))[0];
      at = toV3(pose.world[idx]);
    }
    const w = hands.worldLandmarks[k], origin = toV3(w[0]);
    const offset = at || new THREE.Vector3((lm[0].x - 0.5) * 1.2, 0, 0); // no body: place by image position
    return { side, score: hands.handedness[k][0].score, image: lm, world: w, pts: w.map((p) => toV3(p).sub(origin).add(offset)) };
  });
}
const dist2 = (a, b) => (a.x - b.x) ** 2 + (a.y - b.y) ** 2;

// ---- 2D overlay ----
function draw2d(points, bones, color, shown) {
  const w = overlay.width, h = overlay.height;
  ctx2d.strokeStyle = ctx2d.fillStyle = '#' + color.toString(16).padStart(6, '0');
  for (const [a, b] of bones) {
    if (shown && !(shown[a] && shown[b])) continue;
    ctx2d.beginPath(); ctx2d.moveTo(points[a].x * w, points[a].y * h); ctx2d.lineTo(points[b].x * w, points[b].y * h); ctx2d.stroke();
  }
  points.forEach((p, i) => { if (shown && !shown[i]) return; ctx2d.beginPath(); ctx2d.arc(p.x * w, p.y * h, ctx2d.lineWidth * 1.5, 0, 7); ctx2d.fill(); });
}

function drawOverlay(pose, hands) {
  overlay.width = video.videoWidth || 1;
  overlay.height = video.videoHeight || 1;
  ctx2d.clearRect(0, 0, overlay.width, overlay.height);
  ctx2d.lineWidth = Math.max(2, overlay.width / 400);
  if (pose) draw2d(pose.image, BODY_BONES, BODY_COLOR, pose.shown);
  for (const hd of hands) draw2d(hd.image, HAND_BONES, HAND_COLOR[hd.side] || 0xffffff);
}

// ---- per-frame ----
function readPose(result) {
  const image = result.landmarks[0];
  if (!image) return null;
  const shown = image.map((p) => (p.visibility ?? 1) >= MIN_VIS);
  return { image, world: result.worldLandmarks[0], shown };
}

function update3d(view, body, handSks, pose, hands) {
  if (pose) {
    poseSkeleton(body, pose.world.map(toV3), pose.shown);
    const feet = [27, 28, 29, 30, 31, 32].filter((i) => pose.shown[i]).map((i) => -pose.world[i].y);
    if (feet.length) view.grid.position.y = Math.min(...feet) - 0.02; // floor under the visible feet
  } else body.group.visible = false;
  handSks.forEach((sk, k) => (hands[k] ? poseSkeleton(sk, hands[k].pts, hands[k].pts.map(() => true), HAND_COLOR[hands[k].side]) : (sk.group.visible = false)));
}

function record(pose, hands, t) {
  const r4 = (v) => +v.toFixed(4);
  const body = pose && {
    image: pose.image.map((p) => ({ x: r4(p.x), y: r4(p.y), v: r4(p.visibility ?? 1) })),
    world: pose.world.map((p) => ({ x: r4(p.x), y: r4(p.y), z: r4(p.z) })),
  };
  const handsOut = hands.map((h) => ({ side: h.side, score: r4(h.score), image: h.image.map((p) => ({ x: r4(p.x), y: r4(p.y) })), world_at_wrist: h.pts.map((p) => ({ x: r4(p.x), y: r4(-p.y), z: r4(-p.z) })) }));
  track.frames.push({ t: r4(t), body, hands: handsOut });
  track.seen += 1;
  if (body || handsOut.length) track.tracked += 1;
}

function updateStats(pose, hands, ms) {
  $('s-hands').textContent = `${pose ? 'yes' : 'no'} / ${hands.length}`;
  $('s-tracked').textContent = `${Math.round((100 * track.tracked) / Math.max(1, track.seen))}%`;
  $('s-ms').textContent = `${ms.toFixed(0)} ms`;
  const d = (a, b) => Math.hypot(a.x - b.x, a.y - b.y, a.z - b.z) * 100;
  $('s-span').textContent = pose
    ? `shoulder width ${d(pose.world[11], pose.world[12]).toFixed(0)} cm · upper arm ${d(pose.world[12], pose.world[14]).toFixed(0)} cm · thigh ${d(pose.world[24], pose.world[26]).toFixed(0)} cm (typical adult: ~38 / ~30 / ~45 cm)`
    : 'no body in this frame';
  $('export').disabled = track.frames.length === 0;
}

function startLoop(view, body, handSks) {
  const step = () => {
    if (handLm && poseLm && video.readyState >= 2 && video.currentTime !== track.lastTime) {
      track.lastTime = video.currentTime;
      const t0 = performance.now();
      const pose = readPose(poseLm.detectForVideo(video, t0));
      const hands = attachHands(pose, handLm.detectForVideo(video, t0));
      const ms = performance.now() - t0;
      update3d(view, body, handSks, pose, hands);
      drawOverlay(pose, hands);
      record(pose, hands, video.currentTime);
      updateStats(pose, hands, ms);
    }
    view.render();
    requestAnimationFrame(step);
  };
  requestAnimationFrame(step);
}

// ---- sources ----
function resetTrack(source) {
  Object.assign(track, { source, frames: [], seen: 0, tracked: 0, lastTime: -1 });
  $('export').disabled = true;
}

function stopWebcam() {
  if (stream) stream.getTracks().forEach((t) => t.stop());
  stream = null;
  video.srcObject = null;
}

function playUrl(url, label, credit) {
  stopWebcam();
  resetTrack(label);
  video.src = url;
  video.loop = true;
  $('credit').textContent = credit || '';
  video.play().catch(() => {});
}

async function useWebcam() {
  try {
    stream = await navigator.mediaDevices.getUserMedia({ video: { width: 640, height: 480 } });
  } catch (err) {
    $('s-status').textContent = 'no webcam';
    $('credit').textContent = 'Webcam unavailable: ' + err.message;
    return;
  }
  video.removeAttribute('src');
  resetTrack('webcam');
  video.srcObject = stream;
  $('credit').textContent = 'Live webcam (nothing is recorded or uploaded; Export saves only the keypoints). Step back so your whole body is in view.';
  video.play();
}

function exportTrack() {
  const meta = { source: track.source, models: ['MediaPipe Pose Landmarker full v1', 'MediaPipe Hand Landmarker v1'], units: { image: 'normalised 0..1', body_world: 'metres, origin between the hips', hands: 'metres, attached at the body wrist' } };
  const blob = new Blob([JSON.stringify({ ...meta, frames: track.frames })], { type: 'application/json' });
  const a = Object.assign(document.createElement('a'), { href: URL.createObjectURL(blob), download: 'body-track-3d.json' });
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 1000);
}

function bind() {
  $('sample').onchange = (e) => playUrl(e.target.value, e.target.value, CREDITS[e.target.value]);
  $('file').onchange = (e) => {
    const f = e.target.files[0];
    if (f) playUrl(URL.createObjectURL(f), f.name, 'Your video: ' + f.name);
  };
  $('webcam').onclick = useWebcam;
  $('export').onclick = exportTrack;
}

async function boot() {
  const view = makeScene();
  const body = makeSkeleton(view.scene, 33, BODY_BONES, 0.02, BODY_COLOR);
  const handSks = [0, 1].map(() => makeSkeleton(view.scene, 21, HAND_BONES, 0.007, 0xffffff));
  bind();
  startLoop(view, body, handSks);
  try {
    await loadModels();
  } catch (err) {
    $('s-status').textContent = 'model failed';
    $('credit').textContent = 'Could not load the tracking models: ' + err.message;
    return;
  }
  const first = $('sample').value;
  playUrl(first, first, CREDITS[first]);
}

boot();
