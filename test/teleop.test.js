'use strict';
const test = require('node:test');
const assert = require('node:assert');
for (const f of ['world', 'robot', 'fake-groot', 'runner', 'teleop']) require(`../web/core/${f}.js`);
const { teleop: TP, robot: R, world: W, runner: RN } = globalThis.CR;

// A person facing the camera: their left shoulder appears at image right (+x), arms bent in front.
function pose(over = {}) {
  const w = Array.from({ length: 33 }, () => ({ x: 0, y: 0, z: 0 }));
  Object.assign(w, {
    11: { x: 0.18, y: -0.45, z: 0 }, 13: { x: 0.22, y: -0.2, z: -0.1 }, 15: { x: 0.2, y: -0.15, z: -0.35 },
    12: { x: -0.18, y: -0.45, z: 0 }, 14: { x: -0.22, y: -0.2, z: -0.1 }, 16: { x: -0.2, y: -0.15, z: -0.35 },
  });
  for (const [k, v] of Object.entries(over)) w[k] = { ...w[k], ...v };
  return w;
}

test('teleop: the robot arm points the same way as yours, whatever pose you calibrated in', () => {
  // regression: the old relative mapping glued the calibration pose to a fixed ready pose, so the robot
  // arm pointed away from the operator's arm whenever they were not in exactly that pose
  const calib = TP.calibrate(pose({ 15: { x: 0.45, y: -0.45, z: 0 } })); // calibrated with the arm out sideways
  const w = pose(), t = TP.retargetArm(w, calib, 'left'), s = R.SHOULDER.left;
  const human = { x: w[15].x - w[11].x, y: -(w[15].y - w[11].y), z: -(w[15].z - w[11].z) };
  const robot = { x: t.x - s.x, y: t.y - s.y, z: t.z - s.z };
  const cos = (human.x * robot.x + human.y * robot.y + human.z * robot.z) / Math.hypot(human.x, human.y, human.z) / Math.hypot(robot.x, robot.y, robot.z);
  assert.ok(cos > 0.999, `direction cos ${cos}`);
  assert.ok(R.ik('left', t).reachable, 'target is reachable');
});

test('teleop: wrist toward the camera = robot hand forward, up = up, to the person\'s left = robot left', () => {
  const calib = TP.calibrate(pose()), base = TP.retargetArm(pose(), calib, 'left');
  const fwd = TP.retargetArm(pose({ 15: { z: -0.45 } }), calib, 'left');
  const up = TP.retargetArm(pose({ 15: { y: -0.25 } }), calib, 'left');
  const left = TP.retargetArm(pose({ 15: { x: 0.28 } }), calib, 'left');
  assert.ok(fwd.z > base.z + 0.03, 'forward');
  assert.ok(up.y > base.y + 0.05, 'up');
  assert.ok(left.x > base.x + 0.05, 'left');
});

test('teleop: targets stay reachable and never go below a cube centre over the table', () => {
  const low = TP.clampTarget('left', { x: 0.1, y: 0.5, z: 0.25 });
  assert.ok(low.y >= W.TABLE.top + W.CUBE / 2 - 0.0101, `y ${low.y}`);
  const far = TP.clampTarget('right', { x: -1, y: 0.9, z: 1 });
  const s = R.SHOULDER.right;
  assert.ok(Math.hypot(far.x - s.x, far.y - s.y, far.z - s.z) <= TP.REACH + 1e-9);
});

test('teleop: pinch grip has hysteresis and keeps state when the hand is not visible', () => {
  assert.equal(TP.gripFrom(0.2, false), true);
  assert.equal(TP.gripFrom(0.45, true), true);
  assert.equal(TP.gripFrom(0.7, true), false);
  assert.equal(TP.gripFrom(null, true), true);
});

test('teleop: an operator driving the hand picks a cube and drops it in its bin in the physics sim', () => {
  const policy = TP.createTeleopPolicy();
  const ep = RN.createEpisode(1847, { policy, maxTime: 60 });
  const cube = ep.world.cubes.find((c) => c.color === 'red'), bin = ep.world.bins.find((b) => b.color === 'red');
  const arm = R.nearestArm(cube.pos), hover = 0.88, drop = 0.85;
  const waypoints = [
    [{ x: cube.pos.x, y: hover, z: cube.pos.z }, 0], [{ ...cube.pos }, 0], [{ ...cube.pos }, 1],
    [{ x: cube.pos.x, y: hover, z: cube.pos.z }, 1], [{ x: bin.x, y: hover, z: bin.z }, 1], [{ x: bin.x, y: drop, z: bin.z }, 1],
    [{ x: bin.x, y: drop, z: bin.z }, 0], [{ x: bin.x, y: hover, z: bin.z }, 0],
  ];
  let pos = { ...policy.targets[arm].pos };
  for (const [goal, grip] of waypoints) {
    for (let i = 0; i < 90 && !ep.done; i++) { // 1.5 s per waypoint at <= 0.3 m/s, like a careful operator
      const d = Math.hypot(goal.x - pos.x, goal.y - pos.y, goal.z - pos.z), step = Math.min(1, 0.005 / Math.max(d, 1e-9));
      pos = { x: pos.x + (goal.x - pos.x) * step, y: pos.y + (goal.y - pos.y) * step, z: pos.z + (goal.z - pos.z) * step };
      policy.set(arm, pos, grip);
      ep.queue = [];
      RN.stepEpisode(ep);
    }
  }
  for (let i = 0; i < 120 && !ep.done; i++) { ep.queue = []; RN.stepEpisode(ep); }
  const types = ep.events.map((e) => `${e.type}:${e.color}`);
  assert.ok(types.includes('grasp:red'), types.join(' '));
  assert.ok(types.includes('place:red'), types.join(' '));
  assert.ok(W.cubeInBin(ep.world, cube));
});

// Close webcam: shoulders at the bottom of a 640x480 frame, hands from Hand Landmarker (normalised image coords).
function closeView() {
  const image = Array.from({ length: 33 }, () => ({ x: 0.5, y: 0.5, visibility: 0.99 }));
  image[11] = { x: 0.62, y: 0.85, visibility: 0.99 }; // person's left shoulder: image right (unmirrored)
  image[12] = { x: 0.38, y: 0.85, visibility: 0.99 };
  return image;
}
// A 21-point hand whose wrist is at (x, y) with the given palm length in normalised x units.
function handAt(x, y, palm) {
  const lm = Array.from({ length: 21 }, () => ({ x, y }));
  lm[0] = { x, y }; lm[9] = { x, y: y - palm * (640 / 480) }; lm[5] = { x: x - palm * 0.4, y: y - palm * (640 / 480) }; lm[17] = { x: x + palm * 0.4, y: y - palm * (640 / 480) };
  return lm;
}
const SIZE = { w: 640, h: 480 };

test('teleop hand mode: hand up = robot hand up, hand out = robot hand out, bigger (closer) hand = forward', () => {
  const im = closeView(), calib = TP.defaultCalib();
  const base = TP.handTarget(im, handAt(0.7, 0.7, 0.06), 'left', SIZE, calib);
  const up = TP.handTarget(im, handAt(0.7, 0.4, 0.06), 'left', SIZE, calib);
  const out = TP.handTarget(im, handAt(0.85, 0.7, 0.06), 'left', SIZE, calib);
  const near = TP.handTarget(im, handAt(0.7, 0.7, 0.08), 'left', SIZE, calib);
  assert.ok(up.y > base.y + 0.05, `up ${up.y} vs ${base.y}`);
  assert.ok(out.x > base.x + 0.03, `out ${out.x} vs ${base.x}`);
  assert.ok(near.z > base.z + 0.03, `forward ${near.z} vs ${base.z}`);
});

test('teleop hand mode: hands are assigned by body side, and out-of-frame pose wrists do not count', () => {
  const im = closeView();
  const hands = TP.assignHands(im, [handAt(0.3, 0.6, 0.06), handAt(0.75, 0.6, 0.06)]);
  assert.equal(hands.left[0].x, 0.75);
  assert.equal(hands.right[0].x, 0.3);
  im[13] = { x: 0.7, y: 1.2, visibility: 0.98 }; im[15] = { x: 0.7, y: 1.4, visibility: 0.98 }; // guessed below the frame
  assert.equal(TP.armVisible(im, 'left'), false);
});

// A sloppy webcam operator: aims 4 cm off the cube and 6 cm off the bin, never pinches.
function sloppyRun(useAssist) {
  const policy = TP.createTeleopPolicy();
  const ep = RN.createEpisode(1847, { policy, maxTime: 60 });
  const cube = ep.world.cubes.find((c) => c.color === 'red'), bin = ep.world.bins.find((b) => b.color === 'red');
  const arm = R.nearestArm(cube.pos);
  const legs = [{ x: cube.pos.x + 0.04, y: 0.8, z: cube.pos.z - 0.03 }, { x: cube.pos.x + 0.04, y: 0.8, z: cube.pos.z - 0.03 }, { x: bin.x - 0.06, y: 0.82, z: bin.z + 0.02 }, { x: bin.x - 0.06, y: 0.82, z: bin.z + 0.02 }];
  let pos = { ...policy.targets[arm].pos }, grip = 0;
  for (const goal of legs) {
    for (let i = 0; i < 150 && !ep.done; i++) {
      const d = Math.hypot(goal.x - pos.x, goal.y - pos.y, goal.z - pos.z), step = Math.min(1, 0.006 / Math.max(d, 1e-9));
      pos = { x: pos.x + (goal.x - pos.x) * step, y: pos.y + (goal.y - pos.y) * step, z: pos.z + (goal.z - pos.z) * step };
      const ee = R.fk(arm, ep.robot.q[arm]).ee;
      const out = useAssist ? TP.assistArm(arm, pos, ee, ep.world, grip === 1) : { target: pos, grip: 0 };
      grip = out.grip;
      policy.set(arm, out.target, out.grip);
      ep.queue = [];
      RN.stepEpisode(ep);
    }
  }
  for (let i = 0; i < 120 && !ep.done; i++) { ep.queue = []; RN.stepEpisode(ep); }
  return { ep, cube };
}

test('grab assist: a sloppy operator (4 cm off the cube, 6 cm off the bin, no pinch) still sorts the cube', () => {
  const { ep, cube } = sloppyRun(true);
  const types = ep.events.map((e) => `${e.type}:${e.color}`);
  assert.ok(types.includes('grasp:red'), types.join(' '));
  assert.ok(W.cubeInBin(ep.world, cube), types.join(' '));
});

test('grab assist off: the same sloppy operator does not get the cube', () => {
  const { ep, cube } = sloppyRun(false);
  assert.ok(!W.cubeInBin(ep.world, cube));
});

// Table control end to end: a webcam operator whose hand lands ±2% of the frame off where it should be sorts all
// three cubes using only hand position (no pinch, no depth): table mapping + arm choice + grab assist in physics.
test('table control + grab assist: a jittery operator sorts all three cubes', () => {
  const im = closeView(), size = { w: 640, h: 480 }, M = TP.TABLE_MAP;
  const sw = Math.hypot((im[11].x - im[12].x) * size.w, 0), mid = { x: (im[11].x + im[12].x) / 2 * size.w, y: im[11].y * size.h };
  // inverse of tableTarget: where to hold the hand (normalised image coords) to aim at table point p
  const handFor = (p) => ({ x: (mid.x + (p.x / M.x) * sw) / size.w, y: (mid.y - ((p.z - M.z0) / M.z) * sw) / size.h });
  const policy = TP.createTeleopPolicy(), ep = RN.createEpisode(1847, { policy, maxTime: 120 });
  let rng = 7;
  const noise = () => ((rng = (rng * 16807) % 2147483647) / 2147483647 - 0.5) * 0.04;
  const closing = { left: false, right: false };
  let h = handFor({ x: 0, z: 0.25 });
  const order = ['red', 'blue', 'yellow'];
  for (const color of order) {
    const cube = ep.world.cubes.find((c) => c.color === color), bin = ep.world.bins.find((b) => b.color === color);
    for (const goal of [() => cube.pos, () => bin]) {
      for (let i = 0; i < 400 && !ep.done && !(goal() === bin ? W.cubeInBin(ep.world, cube) : cube.heldBy); i++) {
        const g = handFor(goal());
        h = { x: h.x + Math.sign(g.x - h.x) * Math.min(Math.abs(g.x - h.x), 0.004), y: h.y + Math.sign(g.y - h.y) * Math.min(Math.abs(g.y - h.y), 0.004) };
        const point = TP.tableTarget(im, handAt(h.x + noise(), h.y + noise(), 0.06), size);
        const ee = Object.fromEntries(R.ARMS.map((a) => [a, R.fk(a, ep.robot.q[a]).ee]));
        const cmd = TP.tableCommand(point, ep.world, ee, closing);
        for (const a of R.ARMS) { closing[a] = cmd[a].grip === 1; policy.set(a, cmd[a].target, cmd[a].grip); }
        ep.queue = [];
        RN.stepEpisode(ep);
      }
    }
    for (let i = 0; i < 90 && !ep.done; i++) { ep.queue = []; RN.stepEpisode(ep); } // let it settle in the bin
  }
  const sorted = ep.world.cubes.filter((c) => W.cubeInBin(ep.world, c)).map((c) => c.color);
  assert.deepEqual(sorted.sort(), ['blue', 'red', 'yellow'], ep.events.map((e) => `${e.type}:${e.color || ''}`).join(' '));
});
