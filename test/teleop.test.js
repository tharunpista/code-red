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

test('teleop: calibrated pose maps to the robot ready pose', () => {
  const calib = TP.calibrate(pose());
  const t = TP.retargetArm(pose(), calib, 'left');
  for (const k of ['x', 'y', 'z']) assert.ok(Math.abs(t[k] - TP.READY.left[k]) < 1e-9, k);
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
