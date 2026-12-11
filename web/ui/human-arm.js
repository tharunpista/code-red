// Human arm page: webcam -> MediaPipe Pose (shoulders, elbows, wrists) + Hand (pinch) -> CR.teleop retargeting
// -> teleop policy -> the normal physics episode with the G1. The runner queue is cleared every sim step,
// so the robot always chases your latest arm pose (one 60 Hz step of control lag).
import { FilesetResolver, HandLandmarker, PoseLandmarker } from '../../node_modules/@mediapipe/tasks-vision/vision_bundle.mjs';

const TP = CR.teleop, RN = CR.runner, W = CR.world, R = CR.robot;
const MP = '../node_modules/@mediapipe/tasks-vision/wasm';
const DT = 1 / W.SIM_HZ, MAX_STEPS_PER_FRAME = 8, CALIBRATE_S = 3, TELEOP_MAX_TIME = 1e6;
const ARM_BONES = [[11, 12], [11, 13], [13, 15], [12, 14], [14, 16], [11, 23], [12, 24], [23, 24]];
const MIN_VIS = 0.5;

const $ = (id) => document.getElementById(id);
const video = $('video'), overlay = $('overlay'), g2 = overlay.getContext('2d');
const state = {
  poseLm: null, handLm: null, lastTime: -1, world: null, image: null,
  calib: null, policy: null, ep: null, seed: 7001, viewer: null, acc: 0, last: 0,
  target: { left: null, right: null }, closed: { left: false, right: false },
};

const setStatus = (msg) => ($('status').textContent = msg);

function newEpisode() {
  state.policy = TP.createTeleopPolicy();
  state.ep = RN.createEpisode(state.seed, { policy: state.policy, maxTime: TELEOP_MAX_TIME });
  state.target = { left: null, right: null };
  state.closed = { left: false, right: false };
  state.acc = 0;
}

// ---- tracking ----
const pinchOf = (lm) => Math.hypot(lm[4].x - lm[8].x, lm[4].y - lm[8].y) / Math.max(1e-6, Math.hypot(lm[0].x - lm[9].x, lm[0].y - lm[9].y));

// Each detected hand belongs to the nearer pose wrist in the image (15 = person's left, 16 = right).
function pinches(image, hands) {
  const out = { left: null, right: null };
  hands.landmarks.forEach((lm) => {
    const d = (i) => Math.hypot(image[i].x - lm[0].x, image[i].y - lm[0].y);
    out[d(15) < d(16) ? 'left' : 'right'] = pinchOf(lm);
  });
  return out;
}

function drive(world, image, hands) {
  const p = pinches(image, hands);
  for (const side of R.ARMS) {
    state.closed[side] = TP.gripFrom(p[side], state.closed[side]);
    const raw = state.calib && TP.retargetArm(world, state.calib, side);
    if (raw) state.target[side] = TP.smooth(state.target[side], raw);
    state.policy.set(side, state.target[side], state.closed[side] ? 1 : 0);
  }
  $('m-left').textContent = state.calib ? (state.closed.left ? 'CLOSED' : 'open') : '—';
  $('m-right').textContent = state.calib ? (state.closed.right ? 'CLOSED' : 'open') : '—';
}

function drawPose(image) {
  overlay.width = video.videoWidth || 640;
  overlay.height = video.videoHeight || 480;
  g2.clearRect(0, 0, overlay.width, overlay.height);
  if (!image) return;
  const w = overlay.width, h = overlay.height, vis = (i) => (image[i].visibility ?? 1) >= MIN_VIS;
  g2.lineWidth = 4;
  for (const [a, b] of ARM_BONES) {
    if (!vis(a) || !vis(b)) continue;
    g2.strokeStyle = a === 11 || a === 13 || b === 15 ? '#5ee6e6' : '#b8f56c'; // person's left = cyan, right = lime
    g2.beginPath(); g2.moveTo(image[a].x * w, image[a].y * h); g2.lineTo(image[b].x * w, image[b].y * h); g2.stroke();
  }
  for (const i of [11, 12, 13, 14, 15, 16]) if (vis(i)) { g2.fillStyle = '#ffffff'; g2.beginPath(); g2.arc(image[i].x * w, image[i].y * h, 7, 0, 7); g2.fill(); }
}

function trackLoop() {
  if (state.poseLm && video.readyState >= 2 && video.currentTime !== state.lastTime) {
    state.lastTime = video.currentTime;
    const now = performance.now();
    const pose = state.poseLm.detectForVideo(video, now), hands = state.handLm.detectForVideo(video, now);
    state.image = pose.landmarks[0] || null;
    state.world = pose.worldLandmarks[0] || null;
    drawPose(state.image);
    $('m-track').textContent = state.world ? 'body' : 'no body';
    if (state.world) drive(state.world, state.image, hands);
  }
  requestAnimationFrame(trackLoop);
}

// ---- simulation ----
function simLoop(now) {
  requestAnimationFrame(simLoop);
  const dt = Math.min(0.1, (now - (state.last || now)) / 1000);
  state.last = now;
  const ep = state.ep;
  if (ep && !ep.done) {
    state.acc += dt;
    for (let n = 0; state.acc >= DT && !ep.done && n < MAX_STEPS_PER_FRAME; n++) {
      ep.queue = []; // re-read the operator's latest target every step
      RN.stepEpisode(ep);
      state.acc -= DT;
    }
    const sorted = ep.world.cubes.filter((c) => W.cubeInBin(ep.world, c)).length;
    $('m-sorted').textContent = `${sorted} / ${ep.world.cubes.length}`;
    if (ep.done) setStatus(ep.success ? 'All cubes sorted with your own arms! Press New layout to go again.' : `Episode ended: ${ep.failure}. Press New layout.`);
  }
  if (state.viewer && ep) state.viewer.sync(ep);
  if (state.viewer) state.viewer.render();
}

// ---- controls ----
async function useWebcam() {
  let stream;
  try {
    stream = await navigator.mediaDevices.getUserMedia({ video: { width: 640, height: 480 } });
  } catch (err) {
    return setStatus('Webcam unavailable: ' + err.message);
  }
  video.srcObject = stream;
  await video.play();
  $('calibrate').disabled = false;
  setStatus('Webcam on. Get your shoulders, elbows and hands in view, then press Calibrate.');
}

function calibrate() {
  let left = CALIBRATE_S;
  $('calibrate').disabled = true;
  setStatus('Hold both forearms forward, hands at chest height…');
  const tick = () => {
    $('countdown').textContent = left > 0 ? String(left) : '';
    if (left-- > 0) return setTimeout(tick, 1000);
    $('calibrate').disabled = false;
    try {
      state.calib = TP.calibrate(state.world || []);
      state.target = { left: null, right: null };
      setStatus('Calibrated. Move your hands: the robot follows. Pinch to grab, open to release.');
    } catch (err) {
      setStatus(err.message.replace('calibrate: ', 'Calibration failed: ') + '. Make sure both arms are in view and try again.');
    }
  };
  tick();
}

function bind() {
  $('webcam').onclick = useWebcam;
  $('calibrate').onclick = calibrate;
  $('layout').onclick = () => { state.seed += 1; newEpisode(); setStatus(state.calib ? 'New layout. Go!' : 'New layout. Calibrate first.'); };
}

async function boot() {
  bind();
  newEpisode();
  try {
    state.viewer = await CR.viewer.init($('sim'), { camera: [0.38, 1.9, -0.5], target: [0, 0.76, 0.32] }); // above and behind the robot's shoulder
  } catch (err) {
    setStatus('3D view unavailable: ' + err.message);
  }
  requestAnimationFrame(simLoop);
  try {
    const fileset = await FilesetResolver.forVisionTasks(MP);
    [state.poseLm, state.handLm] = await Promise.all([
      PoseLandmarker.createFromOptions(fileset, { baseOptions: { modelAssetPath: 'assets/models/pose_landmarker_full.task', delegate: 'CPU' }, runningMode: 'VIDEO', numPoses: 1 }),
      HandLandmarker.createFromOptions(fileset, { baseOptions: { modelAssetPath: 'assets/models/hand_landmarker.task', delegate: 'CPU' }, runningMode: 'VIDEO', numHands: 2 }),
    ]);
  } catch (err) {
    return setStatus('Could not load the tracking models: ' + err.message);
  }
  trackLoop();
}

boot();
