// Run from the code-red folder: node --test   (Node 18+, no dependencies)
const test = require('node:test');
const assert = require('node:assert/strict');
for (const f of ['world', 'robot', 'fake-groot', 'runner']) require(`../web/core/${f}.js`);
const CR = globalThis.CR;
const ZERO = { perceptionNoise: 0, calibrationBias: 0, policyResidual: 0 };
const STRESS = { perceptionNoise: 0.018, calibrationBias: 0.015, policyResidual: 0.012 };
const strip = (r) => ({ ...r, meanLatencyMs: 0 }); // latency is wall-clock, not part of determinism

test('same seed replays identically', () => {
  assert.deepEqual(strip(CR.runner.runEpisode(1900)), strip(CR.runner.runEpisode(1900)));
});

test('IK reaches every spawn/bin point within 1 mm and FK agrees', () => {
  const S = CR.world.SPAWN, top = CR.world.TABLE.top, cases = [];
  // any arm may pick any cube (the arm is chosen by the cube's bin), so both arms must reach every spawn corner
  for (const x of [S.minX, 0, S.maxX]) for (const z of [S.minZ, S.maxZ]) for (const y of [top + 0.025, CR.groot.H.hover]) for (const arm of CR.robot.ARMS) cases.push([arm, { x, y, z }]);
  for (const x of CR.world.BIN.xs) cases.push([x > 0.01 ? 'left' : 'right', { x, y: CR.groot.H.hover, z: CR.world.BIN.z }]);
  for (const [arm, p] of cases) {
    const { q, err } = CR.robot.ik(arm, p);
    assert.ok(err < 1e-3, `${arm} cannot reach ${JSON.stringify(p)} (err ${err})`);
    const ee = CR.robot.fk(arm, q).ee;
    assert.ok(Math.hypot(ee.x - p.x, ee.y - p.y, ee.z - p.z) < 1e-3);
  }
});

test('43-D action round-trips through the layout', () => {
  const q = { left: [0.1, -0.2, -1.1], right: [-0.3, 0.4, -0.9] }, grip = { left: 0.25, right: 1 };
  const a = CR.robot.toAction43(q, grip);
  assert.equal(a.length, 43);
  assert.deepEqual(CR.robot.fromAction43(a), { q, grip });
});

test('policy returns a 16x43 chunk and a K+1 step denoise trace', () => {
  const ep = CR.runner.createEpisode(1847);
  const res = ep.policy.getAction(CR.runner.observe(ep));
  assert.equal(res.action.length, CR.groot.ACTION_HORIZON);
  assert.ok(res.action.every((row) => row.length === 43));
  assert.equal(res.meta.trace.length, CR.groot.DENOISE_STEPS + 1);
  assert.deepEqual(res.meta.trace.at(-1), res.action);
  assert.equal(res['action.right_arm'][0].length, 7);
  assert.equal(ep.policy.get_action, ep.policy.getAction);
});

test('language parser keeps mention order and falls back to all colours', () => {
  assert.deepEqual(CR.groot.parseInstruction('yellow first, then RED'), ['yellow', 'red']);
  assert.deepEqual(CR.groot.parseInstruction('tidy the table'), ['red', 'blue', 'yellow']);
});

test('instruction order drives pick order and scope', () => {
  const r = CR.runner.runEpisode(1847, { ...ZERO, instruction: 'put the yellow one first, then blue' });
  assert.deepEqual(r.events.filter((e) => e.type === 'grasp').map((e) => e.color), ['yellow', 'blue']);
  assert.deepEqual(Object.keys(r.perObject).sort(), ['blue', 'yellow']);
  assert.equal(r.success, true);
});

test('zero noise: pipeline solves every episode with no misses', () => {
  const { summary } = CR.runner.runBatch(30, 1847, ZERO);
  assert.equal(summary.successRate, 1);
  assert.equal(summary.meanGraspMisses, 0);
});

test('stress noise: failures emerge from state, not a hardcoded number', () => {
  const { summary, episodes } = CR.runner.runBatch(40, 1847, STRESS);
  assert.ok(summary.successRate > 0.2 && summary.successRate < 0.95, `rate ${summary.successRate}`);
  for (const e of episodes) assert.equal(e.success, Object.values(e.perObject).every(Boolean));
});

test('a cube dropped on the bin rim is not counted as placed', () => {
  const w = CR.world.makeWorld(1);
  const bin = w.bins[0];
  const cube = w.cubes.find((c) => c.color === bin.color);
  cube.pos = { x: bin.x + CR.world.BIN.inner + 0.01, y: 1.0, z: bin.z };
  cube.resting = false;
  for (let i = 0; i < 120; i++) CR.world.stepWorld(w, 1 / 60);
  assert.ok(cube.resting);
  assert.equal(CR.world.cubeInBin(w, cube), false);
});

test('physics: a cube dropped into its bin settles flat on the bin floor', () => {
  const W = CR.world, w = W.makeWorld(1), bin = w.bins[0];
  const cube = w.cubes.find((c) => c.color === bin.color);
  cube.pos = { x: bin.x, y: 0.88, z: bin.z };
  cube.resting = false;
  for (let i = 0; i < 300 && !cube.resting; i++) W.stepWorld(w, 1 / 60);
  assert.ok(cube.resting);
  assert.ok(Math.abs(cube.pos.y - (W.TABLE.top + W.BIN.floor + W.CUBE / 2)) < 0.002, `y ${cube.pos.y}`);
  assert.equal(W.cubeInBin(w, cube), true);
});

test('physics: a spinning, tilted cube tumbles and comes to rest on a face', () => {
  const W = CR.world, w = W.makeWorld(2), cube = w.cubes[0];
  const m = Math.hypot(0.3, 0.1, 0.2, 0.93);
  Object.assign(cube, { pos: { x: 0, y: 0.95, z: 0.2 }, rot: { x: 0.3 / m, y: 0.1 / m, z: 0.2 / m, w: 0.93 / m }, spin: [2, 0, 1], resting: false });
  for (let i = 0; i < 600 && !cube.resting; i++) W.stepWorld(w, 1 / 60);
  assert.ok(cube.resting);
  assert.ok(Math.abs(cube.pos.y - (W.TABLE.top + W.CUBE / 2)) < 0.002, `y ${cube.pos.y}`);
  const r = cube.rot, upY = [2 * (r.x * r.y - r.w * r.z), 1 - 2 * (r.x * r.x + r.z * r.z), 2 * (r.y * r.z + r.w * r.x)];
  assert.ok(Math.max(...upY.map(Math.abs)) > 0.99, 'one cube axis is vertical');
});

test('physics episodes replay exactly from the seed', () => {
  const o = { perceptionNoise: 0.009, calibrationBias: 0.0045, policyResidual: 0.0036 };
  const a = CR.runner.runEpisode(1850, o), b = CR.runner.runEpisode(1850, o);
  assert.deepEqual(a.events, b.events);
});

test('manifest carries disclaimer, settings and summary', () => {
  const batch = CR.runner.runBatch(2, 1847);
  const m = CR.runner.manifest(batch, 1847);
  assert.match(m.policy.disclaimer, /Not NVIDIA GR00T/);
  assert.match(m.simulator, /Not Isaac Sim/);
  assert.equal(m.episodes.length, 2);
  assert.equal(m.settings.graspTol, CR.runner.DEFAULTS.graspTol);
});
