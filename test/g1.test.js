// Unitree G1 model checks: vendored URDF loads, stance stands on the floor, the sim's control
// abstraction matches G1 geometry, and the real 7-DoF arms reach every pick/place target.
const test = require('node:test');
const assert = require('node:assert/strict');
for (const f of ['world', 'robot', 'fake-groot']) require(`../web/core/${f}.js`);
require('../web/assets/g1/g1-model.js');
require('../web/core/g1.js');
const CR = globalThis.CR, G = CR.g1, W = CR.world;

test('G1 model: 58 link meshes incl. 5-finger Inspire hands, no vendor logo, feet on the floor', () => {
  const links = Object.values(CR.G1_MODEL.urdf.links).filter(Boolean);
  assert.equal(links.length, 58);
  for (const f of ['thumb', 'index', 'middle', 'ring', 'pinky']) for (const P of ['L', 'R']) assert.ok(CR.G1_MODEL.urdf.links[`${P}_${f}_proximal`], `${P} ${f}`);
  assert.equal(CR.G1_MODEL.urdf.links.logo_link, null);
  const pelvisY = G.model().pelvisY;
  assert.ok(pelvisY > 0.7 && pelvisY < 0.8, `pelvis height ${pelvisY}`);
});

test('sim shoulders match the G1 shoulder joints within 1 mm, left arm at +x', () => {
  for (const arm of CR.robot.ARMS) {
    const g = G.shoulder(arm), s = CR.robot.SHOULDER[arm];
    assert.ok(Math.hypot(g.x - s.x, g.y - s.y, g.z - s.z) < 1e-3, arm);
  }
  assert.ok(CR.robot.SHOULDER.left.x > 0);
});

test('G1 arms put the Inspire-hand grasp point on every pick and place target within 3 mm', () => {
  const S = W.SPAWN, top = W.TABLE.top, cases = [];
  for (const arm of CR.robot.ARMS) for (const x of [S.minX, 0, S.maxX]) for (const z of [S.minZ, S.maxZ]) for (const y of [top + 0.025, CR.groot.H.hover]) cases.push([arm, { x, y, z }]);
  for (const x of W.BIN.xs) cases.push([x > 0.01 ? 'left' : 'right', { x, y: CR.groot.H.drop, z: W.BIN.z }]);
  for (const [arm, p] of cases) {
    const { err } = G.solveArm(arm, p, null, 80);
    assert.ok(err < 3e-3, `${arm} ${JSON.stringify(p)} err ${err}`);
  }
});

test('Inspire fingers curl with grip and coupled joints follow their mimic multipliers', () => {
  const open = G.handQ('left', 0), closed = G.handQ('left', 1);
  assert.equal(open.L_index_proximal_joint, 0);
  assert.ok(closed.L_index_proximal_joint > 0.9 && closed.L_pinky_proximal_joint > 0.9);
  const tip = (q) => { const T = G.fk({ ...G.stanceQ(), ...q }); return G.apply(T.L_index_intermediate, [0, 0, 0]); };
  const palm = (q) => G.apply(G.fk({ ...G.stanceQ(), ...q }).L_hand_base_link, [-0.05, -0.11, 0]);
  const d = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]);
  assert.ok(d(tip(closed), palm(closed)) < d(tip(open), palm(open)), 'closing moves the fingertips toward the palm');
});

test('g1: an arm hint moves the whole arm (elbow out sideways) while the hand stays on target', () => {
  const G = globalThis.CR.g1, target = { x: 0.25, y: 0.95, z: 0.25 }, side = 'left';
  const elbowOf = (q) => { const t = G.fk({ ...G.stanceQ(), ...q })[`${side}_elbow_link`]; return { x: t[3], y: t[7], z: t[11] }; };
  const plain = G.solveArm(side, target, null, 80);
  const hinted = G.solveArm(side, target, null, 80, 2e-3, { upper: { x: 1, y: -0.3, z: 0.1 }, fore: { x: 0, y: -0.2, z: 1 } });
  assert.ok(hinted.err < 4e-3, `hand error ${hinted.err}`);
  assert.ok(elbowOf(hinted.q).x > elbowOf(plain.q).x + 0.05, 'elbow follows the operator out to the side');
});
