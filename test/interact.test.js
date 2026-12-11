// Live-interaction disturbances: the robot must recover from state, not from a script.
const test = require('node:test');
const assert = require('node:assert/strict');
for (const f of ['world', 'robot', 'fake-groot', 'runner', 'interact']) require(`../web/core/${f}.js`);
const CR = globalThis.CR;
const { createEpisode, stepEpisode } = CR.runner;
const SEED = 1847;

const stepUntil = (ep, pred, limit = 4000) => {
  for (let i = 0; i < limit && !ep.done && !pred(ep); i++) stepEpisode(ep);
};
const finish = (ep) => stepUntil(ep, () => false, 12000);
const hasGrasp = (ep) => ep.events.some((e) => e.type === 'grasp');
const types = (ep) => ep.events.map((e) => e.type + (e.kind ? ':' + e.kind : ''));

test('bump the first grasp: disturbance is logged, the cube is re-grasped, episode succeeds', () => {
  const ep = createEpisode(SEED);
  stepUntil(ep, hasGrasp);
  const grasp = ep.events.find((e) => e.type === 'grasp');
  assert.equal(CR.interact.bumpGrasp(ep), true);
  finish(ep);
  assert.equal(ep.success, true, String(ep.failure));
  const di = ep.events.findIndex((e) => e.type === 'disturbance');
  assert.equal(ep.events[di].kind, 'bump');
  assert.ok(ep.events.slice(di).some((e) => e.type === 'grasp' && e.color === grasp.color), 're-grasp after bump');
});

test('bumpGrasp returns false when nothing is held', () => {
  const ep = createEpisode(SEED);
  assert.equal(CR.interact.bumpGrasp(ep), false);
  assert.ok(!ep.events.some((e) => e.type === 'disturbance'));
});

test('throw a sorted cube back after success: episode continues and succeeds again', () => {
  const ep = createEpisode(SEED);
  finish(ep);
  assert.equal(ep.success, true);
  const color = CR.world.COLORS.find((c) => CR.world.cubeInBin(ep.world, ep.world.cubes.find((x) => x.color === c)));
  const before = ep.events.length;
  assert.equal(CR.interact.throwBack(ep, color), true);
  assert.equal(ep.done, false);
  finish(ep);
  assert.equal(ep.success, true, String(ep.failure));
  const cube = ep.world.cubes.find((c) => c.color === color);
  assert.ok(CR.world.cubeInBin(ep.world, cube));
  assert.ok(ep.events.slice(before).some((e) => e.type === 'grasp' && e.color === color));
});

test('throwBack returns false when no cube is sorted', () => {
  assert.equal(CR.interact.throwBack(createEpisode(SEED)), false);
});

function dragScenario() {
  const ep = createEpisode(SEED);
  stepUntil(ep, (e) => e.events.some((v) => v.type === 'place'));
  const cube = ep.world.cubes.find((c) => !CR.world.cubeInBin(ep.world, c) && !c.heldBy);
  const from = { ...cube.pos };
  const to = { x: -from.x * 0.5 + 0.02, z: 0.3 };
  for (let i = 1; i <= 30; i++) {
    CR.interact.moveCube(ep, cube.color, { x: from.x + ((to.x - from.x) * i) / 30, z: from.z + ((to.z - from.z) * i) / 30 });
    stepEpisode(ep);
  }
  assert.equal(cube.heldBy, 'user');
  assert.equal(CR.interact.dropCube(ep, cube.color), true);
  finish(ep);
  return { ep, cube };
}

test('drag a not-yet-sorted cube to a new spot: robot still finishes', () => {
  const { ep, cube } = dragScenario();
  assert.equal(ep.success, true, String(ep.failure));
  assert.ok(ep.events.some((e) => e.type === 'disturbance' && e.kind === 'drag' && e.color === cube.color));
});

test('robot never grasps a user-held cube, and moveCube refuses a robot-held one', () => {
  const ep = createEpisode(SEED);
  stepUntil(ep, hasGrasp);
  const held = ep.world.cubes.find((c) => c.heldBy && c.heldBy !== 'user');
  const arm = held.heldBy;
  assert.equal(CR.interact.moveCube(ep, held.color, { x: 0, z: 0.3 }), false);
  assert.equal(held.heldBy, arm);
  const other = ep.world.cubes.find((c) => c !== held && !c.heldBy);
  assert.equal(CR.interact.moveCube(ep, other.color, { x: 0.3, z: 0.4 }), true);
  for (let i = 0; i < 600 && !ep.done; i++) {
    CR.interact.moveCube(ep, other.color, { x: 0.3, z: 0.4 });
    stepEpisode(ep);
    assert.equal(other.heldBy, 'user');
  }
  assert.ok(!ep.events.some((e) => e.type === 'grasp' && e.color === other.color));
});

test('same seed + same disturbance schedule gives identical event logs', () => {
  const run = () => {
    const ep = createEpisode(SEED);
    stepUntil(ep, hasGrasp);
    CR.interact.bumpGrasp(ep);
    finish(ep);
    CR.interact.throwBack(ep);
    finish(ep);
    return ep.events;
  };
  assert.deepEqual(run(), run());
  assert.ok(types({ events: run() }).includes('disturbance:throwBack'));
});
