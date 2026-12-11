// Physical realism of the robot and its grasp: servo dynamics, compliant friction-limited grasp, hand collider,
// finger alignment, and that the task still gets done. Run from the code-red folder: node --test
const test = require('node:test');
const assert = require('node:assert/strict');
for (const f of ['world', 'robot', 'fake-groot', 'runner', 'interact']) require(`../web/core/${f}.js`);
const CR = globalThis.CR;
const RB = CR.robot, W = CR.world;
const DT = 1 / W.SIM_HZ;
const ZERO = { perceptionNoise: 0, calibrationBias: 0, policyResidual: 0 };
const D = CR.runner.DEFAULTS;
const STRESS = { perceptionNoise: D.perceptionNoise * 3, calibrationBias: D.calibrationBias * 3, policyResidual: D.policyResidual * 3 };
const stepUntil = (ep, pred, limit = 4000) => { for (let i = 0; i < limit && !ep.done && !pred(ep); i++) CR.runner.stepEpisode(ep); };
const hasEvent = (ep, type) => ep.events.some((e) => e.type === type);

// A scripted policy: every control step returns the same joint/grip goals, which the test can change.
function scripted(ep, goal) {
  ep.policy = {
    getAction: () => ({ action: Array.from({ length: 16 }, () => RB.toAction43(goal.q, goal.grip)), meta: { latencyMs: 0 } }),
  };
  ep.queue = [];
}
const homeGoal = () => ({ q: { left: RB.homeQ('left'), right: RB.homeQ('right') }, grip: { left: 0, right: 0 } });
const settleFor = (ep, steps) => { for (let i = 0; i < steps; i++) CR.runner.stepEpisode(ep); };

// ---- 1. servo dynamics ----
function stepResponse(lim, size, n = 240) {
  let q = 0, qd = 0, peak = 0, maxJump = 0, peakQd = 0;
  const qds = [];
  for (let i = 0; i < n; i++) {
    const s = RB.servoStep(q, qd, size, DT, lim);
    maxJump = Math.max(maxJump, Math.abs(s.qd - qd));
    [q, qd] = [s.q, s.qd];
    peak = Math.max(peak, q);
    peakQd = Math.max(peakQd, qd);
    qds.push(qd);
  }
  return { q, qd, peak, maxJump, peakQd, qds };
}

for (const [name, lim, sizes] of [['joint', RB.JOINT_SERVO, [0.02, 0.2, 0.5, 1.0, 2.0]], ['grip', RB.GRIP_SERVO, [0.1, 0.5, 1.0]]]) {
  test(`servo (${name}): a step target ramps velocity up and down, no jumps, overshoot < 2%, settles`, () => {
    for (const size of sizes) {
      const r = stepResponse(lim, size);
      assert.ok(r.maxJump <= 2 * lim.acc * DT + 1e-9, `${name} ${size}: velocity jump ${r.maxJump}`);
      assert.ok(r.peak <= size * 1.02, `${name} ${size}: overshoot ${(r.peak / size - 1) * 100}%`);
      assert.ok(Math.abs(r.q - size) < 1e-4 * Math.max(1, size) && Math.abs(r.qd) < 1e-3, `${name} ${size}: settled at ${r.q}, ${r.qd}`);
      assert.ok(r.peakQd <= lim.vel + 1e-9);
      const i = r.qds.indexOf(r.peakQd);
      assert.ok(r.qds[r.qds.length - 1] < 0.01 * r.peakQd, 'velocity falls back to rest');
      if (size >= 0.5) assert.ok(r.qds[0] < r.peakQd && i > 0 && i < 100, 'velocity rises to a peak, then falls');
    }
  });
}

test('servo: the robot arm and the planner share one servo, and an arm can start moving from rest smoothly', () => {
  const robot = RB.makeRobot(), q0 = robot.q.left.slice();
  assert.deepEqual(robot.qd.left, [0, 0, 0]);
  robot.target.left = q0.map((v) => v + 0.5);
  const im = { q: { left: robot.q.left.slice() }, qd: { left: [0, 0, 0] }, grip: { left: 0 }, gripVel: { left: 0 } };
  for (let i = 0; i < 30; i++) {
    RB.stepRobot(robot, DT);
    RB.servoArm(im, 'left', robot.target.left, 0, DT);
  }
  assert.deepEqual(im.q.left, robot.q.left, 'planner rollout == plant');
  assert.ok(Math.abs(robot.qd.left[0]) < RB.MAX_JOINT_ACC * DT * 1.01, 'first step cannot exceed the acceleration limit');
});

// ---- 2. compliant, friction-limited grasp ----
test('grasp hold: in steady transport the cube lags the grip point < 5 mm and sags < 3 mm', () => {
  const ep = CR.runner.createEpisode(1847, ZERO);
  let lag = 0, sag = 0, samples = 0, prev = null;
  while (!ep.done) {
    CR.runner.stepEpisode(ep);
    const c = ep.world.cubes.find((x) => RB.ARMS.includes(x.heldBy));
    if (!c || !ep.grasps[c.color].lifted || ep.robot.grip[c.heldBy] < 0.95) { prev = null; continue; }
    const hand = ep.world.hands.find((h) => h.arm === c.heldBy).vel, o = c.grip.offset, ee = RB.fk(c.heldBy, ep.robot.q[c.heldBy]).ee;
    const accel = prev ? Math.hypot(...hand.map((v, i) => (v - prev[i]) / DT)) : Infinity;
    prev = hand.slice();
    if (accel > 1) continue; // steady state: the hand is not accelerating
    samples += 1;
    lag = Math.max(lag, Math.hypot(c.pos.x - ee.x - o.x, c.pos.z - ee.z - o.z));
    sag = Math.max(sag, ee.y + o.y - c.pos.y);
  }
  assert.ok(samples > 20, `steady samples ${samples}`);
  assert.ok(lag < 0.005, `lag ${lag * 1000} mm`);
  assert.ok(sag < 0.003 && sag > 0, `sag ${sag * 1000} mm`);
});

test('held cube: a twisted orientation springs back while the cube stays held', () => {
  const ep = CR.runner.createEpisode(1847, ZERO);
  stepUntil(ep, (e) => hasEvent(e, 'lift'));
  const cube = ep.world.cubes.find((c) => c.heldBy);
  assert.ok(cube.grip && cube.grip.strength > 0.9 && cube.heldBy);
  cube.spin = [3, 0, 0]; // knock its orientation: the angular spring must pull it back, not let it spin freely
  settleFor(ep, 30);
  assert.ok(Math.abs(cube.rot.w) > 0.99 && cube.heldBy, `rot ${JSON.stringify(cube.rot)}`);
});

test('a huge commanded acceleration makes the cube slip and logs a slip (not a release)', () => {
  const ep = CR.runner.createEpisode(1847, ZERO);
  stepUntil(ep, (e) => hasEvent(e, 'lift'));
  const arm = ep.world.cubes.find((c) => c.heldBy).heldBy, color = ep.events.find((e) => e.type === 'grasp').color;
  const goal = homeGoal();
  scripted(ep, goal);
  goal.grip[arm] = 1;
  const ee = RB.fk(arm, ep.robot.q[arm]).ee;
  goal.q[arm] = RB.ik(arm, { x: ee.x, y: ee.y + 0.12, z: ee.z }).q; // a step command 12 cm up: the arm accelerates at its limit
  for (let i = 0; i < 120 && !hasEvent(ep, 'slip'); i++) CR.runner.stepEpisode(ep);
  assert.ok(hasEvent(ep, 'slip'), 'no slip when the hand lifts at the arm acceleration limit');
  const cube = ep.world.cubes.find((c) => c.color === color);
  assert.equal(cube.heldBy, null);
  assert.ok(ep.pendingRelease.has(cube));
  assert.ok(!hasEvent(ep, 'release'), 'a slip is not a deliberate release');
});

test('after a forced grip loss (grip target jerked 3 cm) the stock policy re-grasps and finishes', () => {
  const ep = CR.runner.createEpisode(1847, ZERO);
  stepUntil(ep, (e) => hasEvent(e, 'lift'));
  const held = ep.world.cubes.find((c) => c.heldBy);
  held.grip.offset = { ...held.grip.offset, x: held.grip.offset.x + 0.03 }; // jerk the target away: a 3 cm disturbance
  stepUntil(ep, () => false, 12000);
  assert.ok(hasEvent(ep, 'slip'));
  assert.equal(ep.success, true, String(ep.failure));
});

test('bumpGrasp releases the cube with an impulse and logs a bump', () => {
  const ep = CR.runner.createEpisode(1847, ZERO);
  stepUntil(ep, (e) => hasEvent(e, 'grasp'));
  const cube = ep.world.cubes.find((c) => c.heldBy);
  assert.equal(CR.interact.bumpGrasp(ep), true);
  assert.equal(cube.heldBy, null);
  assert.equal(cube.grip, null);
  assert.ok(ep.events.some((e) => e.type === 'disturbance' && e.kind === 'bump'));
  assert.ok(cube.vel[1] > 0.3, 'the bump pops it upward');
});

// ---- 3. the hand collides with free cubes ----
test('hand collider pushes a resting free cube sideways; the cube is not held', () => {
  const w = W.makeWorld(1), cube = w.cubes[0];
  const start = { x: cube.pos.x - 0.12, y: cube.pos.y - CR.grasp.HAND.up, z: cube.pos.z };
  const vel = [0.4, 0, 0], x0 = cube.pos.x;
  for (let i = 0; i < 40; i++) {
    w.hands = [{ arm: 'left', pos: { x: start.x + vel[0] * i * DT, y: start.y, z: start.z }, vel }];
    W.stepWorld(w, DT);
  }
  assert.ok(cube.pos.x - x0 > 0.05, `pushed ${cube.pos.x - x0} m`);
  assert.equal(cube.heldBy, null);
  assert.ok(Math.abs(cube.pos.y - (W.TABLE.top + W.CUBE / 2)) < 0.003, 'it slides on the table, it is not launched');
});

test('hand collider leaves a cube alone when the palm passes over it', () => {
  const w = W.makeWorld(1), cube = w.cubes[0], p0 = { ...cube.pos };
  for (let i = 0; i < 60; i++) {
    w.hands = [{ arm: 'left', pos: { x: p0.x - 0.1 + 0.4 * i * DT, y: p0.y, z: p0.z }, vel: [0.4, 0, 0] }]; // grasp point at cube height
    W.stepWorld(w, DT);
  }
  assert.ok(Math.hypot(cube.pos.x - p0.x, cube.pos.z - p0.z) < 0.001, 'palm is 3.3 cm above the grasp point, so it clears a cube top');
});

// ---- 4. alignment ----
function closeOver(offset, seedWorld = 1847) {
  const ep = CR.runner.createEpisode(seedWorld, ZERO), arm = 'left';
  const cube = ep.world.cubes[0], goal = homeGoal();
  scripted(ep, goal);
  const at = (dy) => RB.ik(arm, { x: cube.pos.x + offset.x, y: cube.pos.y + dy + (offset.y || 0), z: cube.pos.z + offset.z }).q;
  goal.q[arm] = at(0.1);
  settleFor(ep, 150);
  goal.q[arm] = at(0);
  settleFor(ep, 60);
  goal.grip[arm] = 1;
  settleFor(ep, 60);
  return ep;
}

test('alignment: closing 3 cm off-centre is a miss, centred is a grasp', () => {
  const off = closeOver({ x: 0.03, z: 0 }), onCentre = closeOver({ x: 0, z: 0 });
  assert.ok(hasEvent(off, 'miss') && !hasEvent(off, 'grasp'));
  assert.ok(off.world.cubes.every((c) => !c.heldBy));
  assert.ok(hasEvent(onCentre, 'grasp') && !hasEvent(onCentre, 'miss'));
  const inside = closeOver({ x: 0.01, z: 0.005 });
  assert.ok(hasEvent(inside, 'grasp'), 'within the finger gap still grasps');
});

test('alignment: a cube too high or low in the hand is a miss too', () => {
  assert.ok(hasEvent(closeOver({ x: 0, z: 0, y: 0.035 }), 'miss'));
});

// ---- 5. determinism and task performance ----
test('same seed gives identical events under stress noise', () => {
  const run = () => {
    const ep = CR.runner.createEpisode(1850, STRESS);
    stepUntil(ep, () => false, 12000);
    return ep.events;
  };
  assert.deepEqual(run(), run());
});

test('task performance over 100 episodes from seed 1847: nominal >= 98%, zero noise 100%, stress >= 80%', () => {
  const nominal = CR.runner.runBatch(100, 1847).summary, zero = CR.runner.runBatch(100, 1847, ZERO).summary;
  const stress = CR.runner.runBatch(100, 1847, STRESS).summary;
  assert.ok(nominal.successRate >= 0.98, `nominal ${nominal.successRate}`);
  assert.equal(zero.successRate, 1);
  assert.ok(stress.successRate >= 0.8, `stress ${stress.successRate}`);
});

test('bump recovery sweep: the robot recovers from a bump 15 steps after the first grasp in >= 97% of 60 seeds', () => {
  let ok = 0;
  for (let s = 1847; s < 1907; s++) {
    const ep = CR.runner.createEpisode(s);
    stepUntil(ep, (e) => hasEvent(e, 'grasp'));
    settleFor(ep, 15);
    CR.interact.bumpGrasp(ep);
    stepUntil(ep, () => false, 12000);
    if (ep.success) ok += 1;
  }
  assert.ok(ok >= 58, `${ok}/60`);
});

test('recorded dataset rows are the policy\'s own 20 Hz actions, not the blended setpoints', () => {
  const ep = CR.runner.createEpisode(1847, { record: true });
  const actions = [], round = (v) => +v.toFixed(5);
  while (ep.rows.length < 30) {
    const calls = ep.policyCalls;
    CR.runner.stepEpisode(ep);
    if (ep.policyCalls !== calls) actions.push(...ep.lastCall.action.slice(0, CR.groot.EXEC_STEPS));
  }
  ep.rows.forEach((row, i) => assert.deepEqual(row.action, actions[i].map(round)));
});
