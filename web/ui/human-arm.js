// Human arm page: webcam -> MediaPipe Pose (shoulders, elbows, wrists) + Hand (pinch) -> CR.teleop retargeting
// -> teleop policy -> the normal physics episode with the G1. The runner queue is cleared every sim step,
// so the robot always chases your latest arm pose (one 60 Hz step of control lag).
import { openCamera, cameraError } from './camera.js';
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
  calib: TP.defaultCalib(), policy: null, ep: null, seed: 7001, viewer: null, acc: 0, last: 0,
  target: { left: null, right: null }, closed: { left: false, right: false },
  pinched: { left: false, right: false, table: false }, spaceGrip: false, tablePoint: null, restartAt: 0,
};

CR.humanArm = state; // read-only handle so a test harness can check what the page is tracking

const setStatus = (msg) => ($('status').textContent = msg);

function newEpisode() {
  state.policy = TP.createTeleopPolicy();
  state.ep = RN.createEpisode(state.seed, { policy: state.policy, maxTime: TELEOP_MAX_TIME });
  state.target = { left: null, right: null };
  state.closed = { left: false, right: false };
  state.spaceGrip = false;
  state.tablePoint = null;
  state.restartAt = 0;
  state.acc = 0;
}

// ---- tracking ----
const pinchOf = (lm) => Math.hypot(lm[4].x - lm[8].x, lm[4].y - lm[8].y) / Math.max(1e-6, Math.hypot(lm[0].x - lm[9].x, lm[0].y - lm[9].y));

// Which arm drives each robot arm this frame: the hand detector when the hand is visible (accurate even when the
// camera sees only head, shoulders and hands), else the full pose arm if it is inside the picture, else rest.
function drive(world, image, hands) {
  const byHand = TP.assignHands(image, hands.landmarks), size = { w: video.videoWidth || 640, h: video.videoHeight || 480 };
  state.source = {};
  if ($('mode').value === 'table') {
    // one hand (your right if both are up) moves the robot hand over the table; the last point is kept if it drops out
    const side = byHand.right ? 'right' : byHand.left ? 'left' : null, p = side && TP.tableTarget(image, byHand[side], size);
    if (p) state.tablePoint = TP.smooth(state.tablePoint, p);
    if (side) state.pinched.table = TP.gripFrom(pinchOf(byHand[side]), state.pinched.table);
    state.source.table = p ? `your ${side} hand` : null;
    state.ep.armHint = null;
    $('m-left').textContent = state.source.table ? 'table control' : 'hand not in view';
    $('m-right').textContent = state.source.table || '—';
    return;
  }
  for (const side of R.ARMS) {
    const hand = byHand[side];
    state.pinched[side] = TP.gripFrom(hand ? pinchOf(hand) : null, state.pinched[side]);
    const seen = TP.armVisible(image, side);
    if (seen) state.calib = TP.refineLength(state.calib, world, side);
    const fromHand = hand && TP.handTarget(image, hand, side, size, state.calib);
    state.source[side] = fromHand ? 'hand' : seen ? 'arm' : null;
    const raw = fromHand || (seen ? TP.retargetArm(world, state.calib, side) : TP.restTarget(side));
    if (raw) state.target[side] = TP.smooth(state.target[side], raw);
    const hint = seen && TP.armHint(world, side), prev = state.ep.armHint && state.ep.armHint[side];
    // a hidden arm drops its hint, so the G1 render relaxes to its normal posture
    state.ep.armHint = { ...state.ep.armHint, [side]: hint ? (prev ? { upper: TP.smooth(prev.upper, hint.upper), fore: TP.smooth(prev.fore, hint.fore) } : hint) : null };
  }
  const label = (side) => (!state.source[side] ? 'not in view' : `following ${state.source[side]}${state.closed[side] ? ' · CLOSED' : ''}`);
  $('m-left').textContent = label('left');
  $('m-right').textContent = label('right');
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
// Every sim step: grab assist on = the hand is guided onto a nearby cube / over its bin and grips by itself;
// off = your pinch (or Space) closes the hand.
function commandArms(ep) {
  const assist = $('assist').checked;
  if ($('mode').value === 'table') {
    const ee = Object.fromEntries(R.ARMS.map((a) => [a, R.fk(a, ep.robot.q[a]).ee]));
    const cmd = TP.tableCommand(state.tablePoint, ep.world, ee, state.closed, assist);
    for (const side of R.ARMS) {
      const manual = !assist && side === cmd.active && (state.pinched.table || state.spaceGrip);
      state.closed[side] = assist ? cmd[side].grip === 1 : manual;
      state.policy.set(side, cmd[side].target, state.closed[side] ? 1 : 0);
    }
    return;
  }
  for (const side of R.ARMS) {
    const user = state.target[side];
    if (!user) continue;
    if (assist) {
      const out = TP.assistArm(side, user, R.fk(side, ep.robot.q[side]).ee, ep.world, state.closed[side]);
      state.closed[side] = out.grip === 1;
      state.policy.set(side, out.target, out.grip);
    } else {
      state.closed[side] = state.pinched[side] || state.spaceGrip;
      state.policy.set(side, user, state.closed[side] ? 1 : 0);
    }
  }
}

function simLoop(now) {
  requestAnimationFrame(simLoop);
  const dt = Math.min(0.1, (now - (state.last || now)) / 1000);
  state.last = now;
  const ep = state.ep;
  if (ep && !ep.done) {
    state.acc += dt;
    for (let n = 0; state.acc >= DT && !ep.done && n < MAX_STEPS_PER_FRAME; n++) {
      commandArms(ep);
      ep.queue = []; // re-read the operator's latest target every step
      RN.stepEpisode(ep);
      state.acc -= DT;
    }
    const sorted = ep.world.cubes.filter((c) => W.cubeInBin(ep.world, c)).length;
    $('m-sorted').textContent = `${sorted} / ${ep.world.cubes.length}`;
    if (ep.done) {
      setStatus(ep.success ? 'All cubes sorted! A new layout starts in 3 s.' : `Episode ended (${ep.failure}). A new layout starts in 3 s.`);
      state.restartAt = now + 3000;
    }
  } else if (ep && ep.done && state.restartAt && now >= state.restartAt) {
    state.restartAt = 0;
    state.seed += 1;
    newEpisode();
    setStatus('New layout. Go!');
  }
  if (state.viewer && ep) state.viewer.sync(ep);
  if (state.viewer) state.viewer.render();
}

// ---- controls ----
async function useWebcam() {
  let cam;
  try {
    cam = await openCamera();
  } catch (err) {
    return setStatus(cameraError(err));
  }
  video.srcObject = cam.stream;
  await video.play();
  $('calibrate').disabled = false;
  setStatus(`Webcam on (${cam.label}). Move your arms: the robot copies them. Sit back so your elbows and hands are in the picture. Calibrate (optional) measures your arm length.`);
}

function calibrate() {
  let left = CALIBRATE_S;
  $('calibrate').disabled = true;
  setStatus('Hold still with both arms in view (shoulders, elbows, wrists)…');
  const tick = () => {
    $('countdown').textContent = left > 0 ? String(left) : '';
    if (left-- > 0) return setTimeout(tick, 1000);
    $('calibrate').disabled = false;
    try {
      state.calib = TP.calibrate(state.world || []);
      state.target = { left: null, right: null };
      setStatus('Calibrated. The robot arm copies where your hand is relative to your shoulder: reach forward and down to the cubes. Pinch to grab, open to release.');
    } catch (err) {
      setStatus(err.message.replace('calibrate: ', 'Calibration failed: ') + '. Make sure both arms are in view and try again.');
    }
  };
  tick();
}

function bind() {
  window.addEventListener('keydown', (e) => {
    if (e.code !== 'Space' || e.target.closest('button, input')) return;
    e.preventDefault();
    state.spaceGrip = !state.spaceGrip;
  });
  $('webcam').onclick = useWebcam;
  $('calibrate').onclick = calibrate;
  $('layout').onclick = () => { state.seed += 1; newEpisode(); setStatus('New layout. Go!'); };
}

async function boot() {
  bind();
  newEpisode();
  try {
    state.viewer = await CR.viewer.init($('sim'), { camera: [0, 1.75, -0.95], target: [0, 0.95, 0.3] }); // straight behind the robot: its left/right match your mirrored webcam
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
