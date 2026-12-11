// Hand mocap page: plays a real video (sample, file or webcam), runs MediaPipe Hand Landmarker on each
// frame (CPU), draws the 2D keypoints on the frame and the 3D "world" keypoints as a live skeleton.
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { FilesetResolver, HandLandmarker } from '../../node_modules/@mediapipe/tasks-vision/vision_bundle.mjs';

const MP = '../node_modules/@mediapipe/tasks-vision/wasm';
const MODEL = 'assets/models/hand_landmarker.task';
const BONES = [[0, 1], [1, 2], [2, 3], [3, 4], [0, 5], [5, 6], [6, 7], [7, 8], [5, 9], [9, 10], [10, 11], [11, 12], [9, 13], [13, 14], [14, 15], [15, 16], [13, 17], [17, 18], [18, 19], [19, 20], [0, 17]];
const COLOR = { Left: 0x5ee6e6, Right: 0xb8f56c }; // MediaPipe's handedness label, as seen by the camera
const HAND_SPREAD = 0.6; // m across the 3D view for a hand at the frame edge (approximate; world points are hand-relative)
const CREDITS = {
  'assets/videos/sign-alphabet-ghana.webm': 'Video: "Alphabets - Ghanaian Sign Language", Wikimedia Commons, CC0.',
  'assets/videos/hand-wave.webm': 'Video: "HandWaveExample", Wikimedia Commons, CC BY-SA 4.0.',
  'assets/videos/nsl-my-dear-friend.webm': 'Video: "My dear friend" in Nigerian Sign Language, Wikimedia Commons, CC BY-SA 4.0.',
  'assets/videos/nsl-yes-i-am-a-woman.webm': 'Video: "Yes, I am a woman" in Nigerian Sign Language, Wikimedia Commons, CC BY-SA 4.0.',
  'assets/videos/nsl-tomorrow-tuesday.webm': 'Video: "Tomorrow will be Tuesday" in Nigerian Sign Language, Wikimedia Commons, CC BY-SA 4.0.',
};

const $ = (id) => document.getElementById(id);
const video = $('video'), overlay = $('overlay'), ctx2d = overlay.getContext('2d');
const track = { source: '', frames: [], seen: 0, tracked: 0, lastTime: -1 };
let landmarker = null, stream = null;

async function loadModel() {
  const fileset = await FilesetResolver.forVisionTasks(MP);
  landmarker = await HandLandmarker.createFromOptions(fileset, {
    baseOptions: { modelAssetPath: MODEL, delegate: 'CPU' }, runningMode: 'VIDEO', numHands: 2,
  });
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
  const camera = new THREE.PerspectiveCamera(40, 16 / 10, 0.01, 10);
  camera.position.set(0, 0.02, 0.42);
  const controls = new OrbitControls(camera, renderer.domElement);
  controls.enableDamping = true;
  const grid = new THREE.GridHelper(1.2, 24, 0x2c3a38, 0x1a2322);
  grid.position.y = -0.15;
  scene.add(new THREE.HemisphereLight(0xffffff, 0x223333, 2.2), grid);
  const resize = () => {
    const w = host.clientWidth, h = host.clientHeight;
    renderer.setSize(w, h, false);
    camera.aspect = w / h;
    camera.updateProjectionMatrix();
  };
  resize();
  addEventListener('resize', resize);
  return { scene, render: () => { controls.update(); renderer.render(scene, camera); } };
}

function makeHand(scene) {
  const group = new THREE.Group();
  const mat = new THREE.MeshStandardMaterial({ color: 0xffffff, roughness: 0.4 });
  const joints = Array.from({ length: 21 }, (_, i) => {
    const m = new THREE.Mesh(new THREE.SphereGeometry(i === 0 ? 0.008 : 0.006, 12, 8), mat);
    group.add(m);
    return m;
  });
  const lineGeo = new THREE.BufferGeometry().setAttribute('position', new THREE.BufferAttribute(new Float32Array(BONES.length * 6), 3));
  const lines = new THREE.LineSegments(lineGeo, new THREE.LineBasicMaterial({ color: 0xffffff }));
  group.add(lines);
  group.visible = false;
  scene.add(group);
  return { group, joints, lines, mat };
}

// MediaPipe world coords: x right, y down, z away from the camera -> three.js: y up, z toward the viewer.
function poseHand(hand, world, image, side) {
  const offsetX = (image[0].x - 0.5) * HAND_SPREAD;
  const pts = world.map((p) => new THREE.Vector3(p.x + offsetX, -p.y, -p.z));
  pts.forEach((p, i) => hand.joints[i].position.copy(p));
  const arr = hand.lines.geometry.attributes.position.array;
  BONES.forEach(([a, b], k) => { pts[a].toArray(arr, k * 6); pts[b].toArray(arr, k * 6 + 3); });
  hand.lines.geometry.attributes.position.needsUpdate = true;
  hand.mat.color.setHex(COLOR[side] || 0xffffff);
  hand.lines.material.color.setHex(COLOR[side] || 0xffffff);
  hand.group.visible = true;
}

// ---- 2D overlay ----
function drawOverlay(result) {
  const w = (overlay.width = video.videoWidth || 1), h = (overlay.height = video.videoHeight || 1);
  ctx2d.clearRect(0, 0, w, h);
  ctx2d.lineWidth = Math.max(2, w / 400);
  result.landmarks.forEach((lm, k) => {
    const side = result.handedness[k][0].categoryName;
    ctx2d.strokeStyle = ctx2d.fillStyle = '#' + (COLOR[side] || 0xffffff).toString(16).padStart(6, '0');
    for (const [a, b] of BONES) {
      ctx2d.beginPath();
      ctx2d.moveTo(lm[a].x * w, lm[a].y * h);
      ctx2d.lineTo(lm[b].x * w, lm[b].y * h);
      ctx2d.stroke();
    }
    for (const p of lm) { ctx2d.beginPath(); ctx2d.arc(p.x * w, p.y * h, ctx2d.lineWidth * 1.6, 0, 7); ctx2d.fill(); }
  });
}

function record(result, t) {
  const hands = result.landmarks.map((lm, k) => ({
    side: result.handedness[k][0].categoryName,
    score: +result.handedness[k][0].score.toFixed(3),
    image: lm.map((p) => ({ x: +p.x.toFixed(4), y: +p.y.toFixed(4) })),
    world: result.worldLandmarks[k].map((p) => ({ x: +p.x.toFixed(4), y: +p.y.toFixed(4), z: +p.z.toFixed(4) })),
  }));
  track.frames.push({ t: +t.toFixed(3), hands });
  track.seen += 1;
  if (hands.length) track.tracked += 1;
}

function updateStats(result, ms) {
  $('s-hands').textContent = result.landmarks.length;
  $('s-tracked').textContent = `${Math.round((100 * track.tracked) / Math.max(1, track.seen))}%`;
  $('s-ms').textContent = `${ms.toFixed(0)} ms`;
  const w = result.worldLandmarks[0];
  $('s-span').textContent = w ? `hand 1: wrist → middle fingertip ${(100 * Math.hypot(w[0].x - w[12].x, w[0].y - w[12].y, w[0].z - w[12].z)).toFixed(1)} cm (adult hands are ~17–20 cm)` : 'no hand in this frame';
  $('export').disabled = track.frames.length === 0;
}

// ---- frame loop ----
function startLoop(view, hands) {
  const step = () => {
    if (landmarker && video.readyState >= 2 && video.currentTime !== track.lastTime) {
      track.lastTime = video.currentTime;
      const t0 = performance.now();
      const result = landmarker.detectForVideo(video, t0);
      const ms = performance.now() - t0;
      hands.forEach((hd, k) => (result.landmarks[k] ? poseHand(hd, result.worldLandmarks[k], result.landmarks[k], result.handedness[k][0].categoryName) : (hd.group.visible = false)));
      drawOverlay(result);
      record(result, video.currentTime);
      updateStats(result, ms);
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
  $('credit').textContent = 'Live webcam (nothing is recorded or uploaded; Export saves only the keypoints).';
  video.play();
}

function exportTrack() {
  const blob = new Blob([JSON.stringify({ source: track.source, model: 'MediaPipe Hand Landmarker float16 v1', units: { image: 'normalised 0..1', world: 'metres, hand-relative' }, frames: track.frames })], { type: 'application/json' });
  const a = Object.assign(document.createElement('a'), { href: URL.createObjectURL(blob), download: 'hand-track-3d.json' });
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
  const hands = [makeHand(view.scene), makeHand(view.scene)];
  bind();
  startLoop(view, hands);
  try {
    await loadModel();
  } catch (err) {
    $('s-status').textContent = 'model failed';
    $('credit').textContent = 'Could not load the hand model: ' + err.message;
    return;
  }
  const first = $('sample').value;
  playUrl(first, first, CREDITS[first]);
}

boot();
