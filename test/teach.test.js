// Teach-by-demonstration core. Run from the code-red folder: node --test
const test = require('node:test');
const assert = require('node:assert/strict');
for (const f of ['world', 'robot', 'fake-groot', 'runner', 'teach']) require(`../web/core/${f}.js`);
const CR = globalThis.CR;
const T = CR.teach;
const { TABLE } = CR.world;
const FPS = 30;
const STRESS = { perceptionNoise: 0.012, calibrationBias: 0.01, policyResidual: 0.008 };

const CORNERS = {
  img: [{ x: 0, y: 0 }, { x: 1, y: 0 }, { x: 1, y: 1 }, { x: 0, y: 1 }],
  table: [{ x: TABLE.minX, y: TABLE.maxZ }, { x: TABLE.maxX, y: TABLE.maxZ }, { x: TABLE.maxX, y: TABLE.minZ }, { x: TABLE.minX, y: TABLE.minZ }],
};
const toImage = T.homography ? () => T.homography(CORNERS.table, CORNERS.img) : null;

// 21 MediaPipe-like landmarks around an image centre; tips 4 and 8 straddle the centre. pinch = d(4,8)/d(0,9).
function landmarks(c, pinch, r) {
  const palm = 0.1, n = () => r.gauss() * 0.0008;
  const pts = [];
  for (let i = 0; i < 21; i++) pts.push({ x: c.x + (i % 5 - 2) * 0.012, y: c.y - 0.05 + Math.floor(i / 5) * 0.02 });
  pts[0] = { x: c.x, y: c.y + palm / 2 };
  pts[9] = { x: c.x, y: c.y - palm / 2 };
  pts[4] = { x: c.x - pinch * palm / 2, y: c.y };
  pts[8] = { x: c.x + pinch * palm / 2, y: c.y };
  return pts.map((p) => ({ x: p.x + n(), y: p.y + n(), z: 0 }));
}

// Dense point list of the carry path from A to B, bulging to one side (side = +1 left of travel).
function arc(A, B, bulge, side) {
  const dx = B.x - A.x, dz = B.z - A.z, L = Math.hypot(dx, dz), pts = [];
  for (let i = 0; i <= 400; i++) {
    const s = i / 400, d = side * bulge * L * Math.sin(Math.PI * s);
    pts.push({ x: A.x + dx * s - (dz / L) * d, z: A.z + dz * s + (dx / L) * d });
  }
  return pts;
}

// Constant-speed resample of a polyline: returns [{x,z}] every 1/FPS seconds.
function resample(pts, v) {
  const out = [pts[0]], step = v / FPS;
  let acc = 0, next = step;
  for (let i = 1; i < pts.length; i++) {
    const seg = Math.hypot(pts[i].x - pts[i - 1].x, pts[i].z - pts[i - 1].z);
    while (acc + seg >= next) {
      const k = (next - acc) / seg;
      out.push({ x: pts[i - 1].x + (pts[i].x - pts[i - 1].x) * k, z: pts[i - 1].z + (pts[i].z - pts[i - 1].z) * k });
      next += step;
    }
    acc += seg;
  }
  out.push(pts[pts.length - 1]);
  return out;
}

// Scripted multi-task demo as landmark frames -> handSample list. Returns samples (and the carry arc length).
function scriptDemo(world, colors, { speed = 0.3, side = 1, bulge = 0.25, seed = 7, flicker = null } = {}) {
  const r = CR.world.rng(seed), inv = toImage(), frames = [];
  const push = (p, pinch) => frames.push({ p, pinch });
  let pos = { x: 0, z: 0.5 }, carry = 0;
  for (const color of colors) {
    const cube = world.cubes.find((c) => c.color === color).pos, bin = CR.world.binFor(world, color);
    const target = { x: cube.x, z: cube.z };
    for (const p of resample([pos, target], 0.6)) push(p, 0.8);
    for (let i = 0; i < 9; i++) push(target, 0.2); // pinch dwell
    const path = resample(arc(target, bin, bulge, side), speed);
    carry += path.length / FPS;
    for (const p of path) push(p, 0.2);
    for (let i = 0; i < 4; i++) push({ x: bin.x, z: bin.z }, 0.2);
    for (let i = 0; i < 9; i++) push({ x: bin.x, z: bin.z }, 0.8);
    pos = { x: bin.x, z: bin.z };
  }
  if (flicker) for (let i = flicker.at; i < flicker.at + flicker.n; i++) frames[i].pinch = flicker.to;
  const H = T.defaultTableH();
  return frames.map((f, i) => {
    const img = T.applyH(inv, { x: f.p.x, y: f.p.z });
    return T.handSample(landmarks(img, f.pinch, r), H, i / FPS);
  });
}

const ORDER = ['red', 'blue', 'yellow'];

test('homography maps the 4 source corners onto the destinations within 1e-9', () => {
  const H = T.homography(CORNERS.img, CORNERS.table);
  CORNERS.img.forEach((p, i) => {
    const q = T.applyH(H, p);
    assert.ok(Math.abs(q.x - CORNERS.table[i].x) < 1e-9 && Math.abs(q.y - CORNERS.table[i].y) < 1e-9);
  });
});

test('homography of a skewed quad round-trips an interior point through its inverse', () => {
  const src = [{ x: 0.1, y: 0.2 }, { x: 0.9, y: 0.1 }, { x: 0.8, y: 0.9 }, { x: 0.2, y: 0.7 }];
  const dst = CORNERS.table;
  const p = { x: 0.45, y: 0.5 }, back = T.applyH(T.homography(dst, src), T.applyH(T.homography(src, dst), p));
  assert.ok(Math.hypot(back.x - p.x, back.y - p.y) < 1e-9);
});

test('homography rejects degenerate point sets', () => {
  const line = [0, 1, 2, 3].map((i) => ({ x: i, y: i }));
  assert.throws(() => T.homography(line, CORNERS.table), /degenerate/);
  assert.throws(() => T.homography(CORNERS.img.slice(0, 3), CORNERS.table), /4/);
});

test('defaultTableH puts the image top far from the robot and the left edge at minX', () => {
  const H = T.defaultTableH();
  assert.deepEqual([T.applyH(H, { x: 0, y: 0 }).x, T.applyH(H, { x: 0, y: 0 }).y].map((v) => +v.toFixed(9)), [TABLE.minX, TABLE.maxZ]);
  assert.ok(Math.abs(T.applyH(H, { x: 1, y: 1 }).y - TABLE.minZ) < 1e-9);
});

test('handSample takes the thumb/index midpoint and a scale-free pinch ratio', () => {
  const c = { x: 0.5, y: 0.5 }, r = CR.world.rng(1);
  const s = T.handSample(landmarks(c, 0.2, r), T.defaultTableH(), 1.5);
  assert.equal(s.t, 1.5);
  assert.ok(Math.abs(s.x) < 0.01 && Math.abs(s.z - (TABLE.minZ + TABLE.maxZ) / 2) < 0.01);
  assert.ok(Math.abs(s.pinch - 0.2) < 0.05);
  const big = landmarks(c, 0.2, CR.world.rng(1)).map((p) => ({ ...p, x: c.x + (p.x - c.x) * 2, y: c.y + (p.y - c.y) * 2 }));
  assert.ok(Math.abs(T.handSample(big, T.defaultTableH(), 0).pinch - s.pinch) < 0.03);
  assert.throws(() => T.handSample([], T.defaultTableH(), 0), /21/);
});

test('a scripted pick-carry-place demo segments into exactly one grasp and one release', () => {
  const world = CR.world.makeWorld(11);
  const demo = T.segmentDemo(scriptDemo(world, ['red']));
  assert.deepEqual(demo.events.map((e) => e.type), ['grasp', 'release']);
  const cube = world.cubes.find((c) => c.color === 'red').pos, bin = CR.world.binFor(world, 'red');
  assert.ok(Math.hypot(demo.events[0].x - cube.x, demo.events[0].z - cube.z) < 0.03);
  assert.ok(Math.hypot(demo.events[1].x - bin.x, demo.events[1].z - bin.z) < 0.03);
  assert.ok(demo.path.some((p) => p.held) && !demo.path[0].held);
});

test('a 0.1 s pinch flicker (closing while open, or opening while held) creates no event', () => {
  const world = CR.world.makeWorld(11);
  const base = scriptDemo(world, ['red']);
  const closeBlip = T.segmentDemo(scriptDemo(world, ['red'], { flicker: { at: 3, n: 3, to: 0.2 } }));
  const openBlip = T.segmentDemo(scriptDemo(world, ['red'], { flicker: { at: 20, n: 3, to: 0.8 } }));
  assert.equal(closeBlip.events.length, 2);
  assert.equal(openBlip.events.length, 2);
  assert.deepEqual(T.segmentDemo(base).events.map((e) => e.type), ['grasp', 'release']);
  assert.deepEqual(T.segmentDemo([]).events, []);
});

test('demoToTasks maps grasp to the nearest cube colour and release to the nearest bin', () => {
  const world = CR.world.makeWorld(12);
  const tasks = T.demoToTasks(T.segmentDemo(scriptDemo(world, ['blue'])), world);
  assert.equal(tasks.length, 1);
  assert.equal(tasks[0].color, 'blue');
  assert.equal(tasks[0].bin.color, 'blue');
  assert.ok(tasks[0].path.length > 5 && tasks[0].duration > 0.5);
});

test('demoToTasks skips a grasp with no cube within 8 cm', () => {
  const world = CR.world.makeWorld(12);
  const samples = scriptDemo(world, ['blue']);
  const far = samples.map((s) => ({ ...s, z: s.z + 0.2 }));
  assert.equal(T.demoToTasks(T.segmentDemo(far), world).length, 0);
});

function learn(opts) {
  return T.learnSkill([21, 22, 23].map((seed) => {
    const world = CR.world.makeWorld(seed);
    return { demo: T.segmentDemo(scriptDemo(world, ORDER, { seed, ...opts })), world };
  }));
}

test('learnSkill recovers arc side, speed and colour order from 3 demos on different layouts', () => {
  const skill = learn({ speed: 0.3, side: 1 });
  assert.equal(skill.n_demos, 3);
  assert.equal(skill.n_tasks, 9);
  assert.equal(skill.shape.profile.length, 16);
  const mid = skill.shape.profile.slice(4, 12);
  assert.ok(mid.every((v) => v > 0.05), `profile ${mid}`);
  assert.ok(Math.abs(skill.speed.mean - 0.3) / 0.3 < 0.2, `speed ${skill.speed.mean}`);
  ORDER.forEach((c, k) => assert.equal(skill.order.counts[c][k], 3));
  assert.ok(Math.abs(skill.release.dx) <= 0.03 && Math.abs(skill.release.dz) <= 0.03);
  assert.ok(skill.speed.std >= 0 && skill.shape.std.length === 16);
  assert.deepEqual(JSON.parse(JSON.stringify(skill)), skill);
  assert.ok(learn({ speed: 0.3, side: -1 }).shape.profile.slice(4, 12).every((v) => v < -0.05));
});

test('learnSkill throws a clear error when no task is usable', () => {
  assert.throws(() => T.learnSkill([]), /no usable/i);
  const world = CR.world.makeWorld(1);
  assert.throws(() => T.learnSkill([{ demo: { events: [], path: [] }, world }]), /no usable/i);
});

test('skill policy returns a 16x43 chunk with the fake-groot interface', () => {
  const policy = T.createSkillPolicy(learn({}));
  const ep = CR.runner.createEpisode(1847, { policy });
  const res = policy.getAction(CR.runner.observe(ep));
  assert.equal(res.action.length, 16);
  assert.equal(res.action[0].length, 43);
  assert.equal(res['action.left_arm'].length, 16);
  assert.ok(ORDER.includes(res.meta.task.color) && ['left', 'right'].includes(res.meta.task.arm));
  assert.equal(typeof res.meta.phase, 'string');
  assert.equal(res.meta.trace[0].length, 16);
  assert.equal(typeof res.meta.latencyMs, 'number');
  assert.equal(typeof policy.get_action, 'function');
});

test('skill policy sorts >= 80% of 20 seeded episodes in physics, nominal and stress, deterministically', () => {
  const skill = learn({});
  const a = T.evaluateSkill(skill, 20, 1847, {});
  const b = T.evaluateSkill(skill, 20, 1847, {});
  assert.deepEqual(a, b);
  assert.ok(a.successRate >= 0.8, JSON.stringify(a));
  assert.ok(T.evaluateSkill(skill, 20, 1847, STRESS).objectSuccess >= 0.8);
  assert.deepEqual(Object.keys(a).sort(), ['failures', 'meanTime', 'objectSuccess', 'successRate']);
});

test('skill policy recovers from a live disturbance', () => {
  require('../web/core/interact.js');
  const ep = CR.runner.createEpisode(1850, { policy: T.createSkillPolicy(learn({})) });
  let bumped = false;
  while (!ep.done) {
    CR.runner.stepEpisode(ep);
    if (!bumped && ep.events.some((e) => e.type === 'grasp')) bumped = CR.interact.bumpGrasp(ep);
  }
  assert.ok(bumped);
  assert.ok(ep.success, ep.failure);
});

test('runner: options.policy is used, and omitting it replays the mock policy identically', () => {
  const strip = (r) => ({ ...r, meanLatencyMs: 0 });
  assert.deepEqual(strip(CR.runner.runEpisode(1900)), strip(CR.runner.runEpisode(1900, {})));
  let calls = 0;
  const stub = { getAction: (obs) => { calls++; return CR.groot.createPolicy({ seed: 1 }).getAction(obs); } };
  CR.runner.runEpisode(1900, { policy: stub, maxTime: 1 });
  assert.ok(calls > 0);
});
