// Teach by demonstration: hand landmarks -> table-plane samples -> grasp/release events -> tasks -> a learned
// skill (speed, path shape, release offset, colour order) -> a policy with the same interface as fake-groot.
// Classic script: attaches to globalThis.CR in the browser, module.exports in Node. No browser APIs.
(function () {
  const CR = (globalThis.CR = globalThis.CR || {});
  if (typeof module !== 'undefined') for (const f of ['world', 'robot', 'fake-groot', 'runner']) require(`./${f}.js`);
  const W = () => CR.world, R = () => CR.robot, G = () => CR.groot;

  const SEG = { closeAt: 0.35, openAt: 0.55, minHold: 0.25, smooth: 5 };
  const K = 16; // path-shape samples
  const PICK_RADIUS = 0.08, MIN_LINE = 0.03, MAX_OFFSET = 0.03, MOVING = 0.05; // m, m, m, m/s
  const SPEED_RANGE = [0.1, 0.5]; // robot transport speed bounds (m/s)
  const LOOKAHEAD = 0.06; // m ahead on the learned path
  const clamp = (v, lo, hi) => Math.min(hi, Math.max(lo, v));
  const mean = (a) => (a.length ? a.reduce((s, v) => s + v, 0) / a.length : 0);
  const std = (a) => { const m = mean(a); return Math.sqrt(mean(a.map((v) => (v - m) ** 2))); };
  const dist = (a, b) => Math.hypot(a.x - b.x, a.z - b.z);

  // ---- homography (DLT, h33 = 1) ----
  function solve(A, b) {
    const n = b.length, M = A.map((row, i) => [...row, b[i]]);
    for (let c = 0; c < n; c++) {
      let p = c;
      for (let r = c + 1; r < n; r++) if (Math.abs(M[r][c]) > Math.abs(M[p][c])) p = r;
      if (Math.abs(M[p][c]) < 1e-12) throw new Error('homography: degenerate point set (collinear corners)');
      [M[c], M[p]] = [M[p], M[c]];
      for (let r = 0; r < n; r++) {
        if (r === c) continue;
        const f = M[r][c] / M[c][c];
        for (let k = c; k <= n; k++) M[r][k] -= f * M[c][k];
      }
    }
    return M.map((row, i) => row[n] / row[i]);
  }

  function homography(src, dst) {
    if (!Array.isArray(src) || !Array.isArray(dst) || src.length !== 4 || dst.length !== 4) throw new Error('homography needs exactly 4 source and 4 destination points');
    const A = [], b = [];
    for (let i = 0; i < 4; i++) {
      const { x, y } = src[i], { x: u, y: v } = dst[i];
      A.push([x, y, 1, 0, 0, 0, -u * x, -u * y]); b.push(u);
      A.push([0, 0, 0, x, y, 1, -v * x, -v * y]); b.push(v);
    }
    const h = solve(A, b);
    return [[h[0], h[1], h[2]], [h[3], h[4], h[5]], [h[6], h[7], 1]];
  }

  function applyH(H, p) {
    const w = H[2][0] * p.x + H[2][1] * p.y + H[2][2];
    return { x: (H[0][0] * p.x + H[0][1] * p.y + H[0][2]) / w, y: (H[1][0] * p.x + H[1][1] * p.y + H[1][2]) / w };
  }

  function defaultTableH() {
    const T = W().TABLE;
    return homography(
      [{ x: 0, y: 0 }, { x: 1, y: 0 }, { x: 1, y: 1 }, { x: 0, y: 1 }],
      [{ x: T.minX, y: T.maxZ }, { x: T.maxX, y: T.maxZ }, { x: T.maxX, y: T.minZ }, { x: T.minX, y: T.minZ }],
    );
  }

  // ---- hand -> samples -> events ----
  function handSample(landmarks, H, t) {
    if (!landmarks || landmarks.length < 21) throw new Error('handSample needs 21 MediaPipe hand landmarks');
    const d = (a, b) => Math.hypot(a.x - b.x, a.y - b.y), l = landmarks;
    const g = applyH(H || defaultTableH(), { x: (l[4].x + l[8].x) / 2, y: (l[4].y + l[8].y) / 2 });
    const palm = d(l[0], l[9]);
    return { t, x: g.x, z: g.y, pinch: palm > 1e-9 ? d(l[4], l[8]) / palm : Infinity };
  }

  function smoothXZ(samples, w) {
    const h = Math.floor(w / 2);
    return samples.map((s, i) => {
      const win = samples.slice(Math.max(0, i - h), i + h + 1);
      return { t: s.t, x: mean(win.map((p) => p.x)), z: mean(win.map((p) => p.z)) };
    });
  }

  // Flip runs of `val` shorter than minHold; with `interior`, runs touching either end of the data are kept.
  function flipShort(state, t, val, minHold, interior) {
    const out = state.slice();
    for (let i = 0, j; i < out.length; i = j + 1) {
      j = i;
      while (j + 1 < out.length && out[j + 1] === out[i]) j++;
      const edge = i === 0 || j === out.length - 1;
      if (out[i] === val && (t[Math.min(j + 1, out.length - 1)] - t[i]) < minHold && !(interior && edge)) for (let k = i; k <= j; k++) out[k] = !val;
    }
    return out;
  }

  function segmentDemo(samples, opts = {}) {
    if (!samples || !samples.length) return { events: [], path: [] };
    const o = { ...SEG, ...opts }, t = samples.map((s) => s.t), sm = smoothXZ(samples, o.smooth);
    let closed = samples[0].pinch < o.closeAt;
    const raw = samples.map((s) => { if (closed ? s.pinch > o.openAt : s.pinch < o.closeAt) closed = !closed; return closed; });
    const held = flipShort(flipShort(raw, t, false, o.minHold, true), t, true, o.minHold, false);
    const events = [];
    held.forEach((h, i) => {
      const prev = i > 0 && held[i - 1];
      if (h && !prev) events.push({ type: 'grasp', t: t[i], x: sm[i].x, z: sm[i].z });
      if (!h && prev) events.push({ type: 'release', t: t[i], x: sm[i - 1].x, z: sm[i - 1].z });
    });
    return { events, path: sm.map((p, i) => ({ ...p, held: held[i] })) };
  }

  // ---- demo -> tasks ----
  function demoToTasks(demo, world) {
    const tasks = [], used = new Set(), ev = demo.events;
    ev.forEach((g, i) => {
      if (g.type !== 'grasp') return;
      const r = ev[i + 1];
      if (!r || r.type !== 'release') return;
      let cube = null, best = PICK_RADIUS;
      for (const c of world.cubes) {
        const d = dist(g, { x: c.pos.x, z: c.pos.z });
        if (!used.has(c) && !W().cubeInBin(world, c) && d <= best) [cube, best] = [c, d];
      }
      if (!cube) return;
      used.add(cube);
      const bin = world.bins.reduce((a, b) => (dist(r, b) < dist(r, a) ? b : a));
      const path = demo.path.filter((p) => p.t >= g.t && p.t <= r.t).map(({ t, x, z }) => ({ t, x, z }));
      tasks.push({ color: cube.color, pick: { x: g.x, z: g.z }, place: { x: r.x, z: r.z }, bin: { ...bin }, path, duration: r.t - g.t });
    });
    return tasks;
  }

  // ---- learning ----
  // Speed over the cruising part of the held path: dwell at pick/release and the smoothing ramps are excluded.
  function transportSpeed(path) {
    const steps = [];
    for (let i = 1; i < path.length; i++) {
      const dt = path[i].t - path[i - 1].t;
      if (dt > 0) steps.push({ dt, d: dist(path[i], path[i - 1]) });
    }
    const moving = steps.filter((s) => s.d / s.dt > MOVING).map((s) => s.d / s.dt).sort((a, b) => a - b);
    if (!moving.length) return 0;
    const cruise = steps.filter((s) => s.d / s.dt > Math.max(MOVING, 0.5 * moving[Math.floor(moving.length / 2)]));
    return cruise.reduce((a, s) => a + s.d, 0) / cruise.reduce((a, s) => a + s.dt, 0);
  }

  // K samples at equal arc-length fractions: signed perpendicular deviation (left of travel > 0) / chord length.
  function shapeProfile(task) {
    const A = task.pick, B = task.place, L = dist(A, B);
    if (L < MIN_LINE || task.path.length < 2) return null;
    const cum = [0];
    task.path.forEach((p, i) => i && cum.push(cum[i - 1] + dist(p, task.path[i - 1])));
    if (cum[cum.length - 1] < 1e-6) return null;
    const dev = (p) => ((B.x - A.x) * (p.z - A.z) - (B.z - A.z) * (p.x - A.x)) / (L * L);
    const out = [];
    for (let k = 0, j = 1; k < K; k++) {
      const target = (k / (K - 1)) * cum[cum.length - 1];
      while (j < cum.length - 1 && cum[j] < target) j++;
      const f = cum[j] > cum[j - 1] ? clamp((target - cum[j - 1]) / (cum[j] - cum[j - 1]), 0, 1) : 0;
      const a = task.path[j - 1], b = task.path[j];
      out.push(dev({ x: a.x + (b.x - a.x) * f, z: a.z + (b.z - a.z) * f }));
    }
    return out;
  }

  const columnStat = (rows, f) => Array.from({ length: K }, (_, k) => f(rows.map((r) => r[k])));

  function learnSkill(demosWithWorlds) {
    const demos = (demosWithWorlds || []).map(({ demo, world }) => demoToTasks(demo, world));
    const tasks = demos.flat();
    if (!tasks.length) throw new Error('learnSkill: no usable pick-and-place tasks in the demonstrations');
    const speeds = tasks.map((t) => transportSpeed(t.path)).filter((v) => v > 0);
    const shapes = tasks.map(shapeProfile).filter(Boolean);
    const off = tasks.map((t) => ({ x: clamp(t.place.x - t.bin.x, -MAX_OFFSET, MAX_OFFSET), z: clamp(t.place.z - t.bin.z, -MAX_OFFSET, MAX_OFFSET) }));
    const counts = Object.fromEntries(W().COLORS.map((c) => [c, W().COLORS.map(() => 0)]));
    for (const d of demos) d.forEach((t, rank) => { if (rank < W().COLORS.length) counts[t.color][rank]++; });
    return {
      schema: 'code-red/taught-skill@1',
      n_demos: demos.filter((d) => d.length).length, n_tasks: tasks.length,
      speed: { mean: mean(speeds), std: std(speeds) },
      shape: { k: K, profile: columnStat(shapes, mean), std: columnStat(shapes, std) },
      release: { dx: mean(off.map((o) => o.x)), dz: mean(off.map((o) => o.z)), std: { x: std(off.map((o) => o.x)), z: std(off.map((o) => o.z)) } },
      order: { counts },
    };
  }

  // ---- policy ----
  const H = () => G().H;
  const TOL = { xz: 0.012, coarse: 0.04, y: 0.012, near: 0.035 };
  const CART_SPEED = 0.35;
  const d3 = (a, b) => Math.hypot(a.x - b.x, a.y - b.y, a.z - b.z);
  const inBin = (p, bin) => Math.abs(p.x - bin.x) < 0.05 && Math.abs(p.z - bin.z) < 0.05 && p.y < H().drop - 0.005;

  function stepToward(from, to, maxStep) {
    const d = d3(from, to);
    if (d <= maxStep) return to;
    const k = maxStep / d;
    return { x: from.x + (to.x - from.x) * k, y: from.y + (to.y - from.y) * k, z: from.z + (to.z - from.z) * k };
  }

  // Above the goal at hover height, then straight down (same approach the expert uses).
  function approach(ee, goal, goalY) {
    const off = dist(ee, goal), high = ee.y > H().hover - 0.05;
    if (off > TOL.coarse) return high ? { pos: { x: goal.x, y: H().hover, z: goal.z }, phase: 'approach' } : { pos: { x: ee.x, y: H().hover, z: ee.z }, phase: 'lift' };
    if (off > TOL.xz && high) return { pos: { x: goal.x, y: H().hover, z: goal.z }, phase: 'align' };
    return { pos: { x: goal.x, y: goalY, z: goal.z }, phase: 'descend', arrived: Math.abs(ee.y - goalY) < TOL.y && off < TOL.xz * 1.5 };
  }

  // Profile at fraction s, with the straight chord between its endpoints removed so the path lands on the bin.
  function deviationAt(profile, s) {
    const f = clamp(s, 0, 1) * (profile.length - 1), i = Math.min(profile.length - 2, Math.floor(f)), u = f - i;
    const at = (v) => profile[i] * (1 - u) + profile[i + 1] * u - (profile[0] * (1 - v) + profile[profile.length - 1] * v);
    return at(clamp(s, 0, 1));
  }

  // Next point on the learned carry path, at hover height so the hand clears the bin walls.
  function carryTarget(ee, origin, place, profile) {
    const dx = place.x - origin.x, dz = place.z - origin.z, L = Math.hypot(dx, dz);
    if (L < 1e-6) return { x: place.x, y: H().hover, z: place.z };
    const s = clamp(((ee.x - origin.x) * dx + (ee.z - origin.z) * dz) / (L * L), 0, 1), s2 = Math.min(1, s + LOOKAHEAD / L);
    const dev = deviationAt(profile, s2) * L;
    return { x: origin.x + dx * s2 - (dz / L) * dev, y: H().hover, z: origin.z + dz * s2 + (dx / L) * dev };
  }

  function expert(ee, grip, held, cube, place, c) {
    if (held) {
      const a = approach(ee, place, H().drop);
      if (a.arrived) return { pos: a.pos, grip: 0, phase: 'release' };
      if (grip < 0.95) return { pos: ee, grip: 1, phase: 'grasp' };
      if (dist(ee, place) > TOL.coarse) {
        if (ee.y < H().hover - 0.05) return { pos: { x: ee.x, y: H().hover, z: ee.z }, grip: 1, phase: 'lift' };
        return { pos: carryTarget(ee, c.origin || ee, place, c.profile), grip: 1, phase: 'transport', speed: c.speed };
      }
      return { pos: a.pos, grip: 1, phase: a.phase === 'descend' ? 'lower' : 'transport' };
    }
    if (grip > 0.5 && !(cube && d3(ee, cube) < TOL.near)) return { pos: { x: ee.x, y: H().hover, z: ee.z }, grip: 0, phase: 'retreat' }; // missed grasp: reopen and retry
    if (grip > 0.5) return { pos: ee, grip: 1, phase: 'grasp' };
    const a = approach(ee, cube, cube.y);
    return { pos: a.pos, grip: a.arrived ? 1 : 0, phase: a.phase };
  }

  const armFor = (color, cube, mem) => (mem && mem.latched === color && mem.arm ? mem.arm : R().nearestArm(cube)); // latched, else nearer hand

  // Learned preference: counts[color][k] = times this colour was picked k-th. Ties go to the cube nearest the last bin.
  function pickTask(im, bins, skill, mem) {
    for (const arm of R().ARMS) if (im.held[arm]) return { color: im.held[arm], arm };
    const open = W().COLORS.filter((c) => im.cubes[c] && bins[c] && !inBin(im.cubes[c], bins[c]));
    if (!open.length) return null;
    const pick = (color) => ({ color, arm: armFor(color, im.cubes[color], mem) });
    if (open.includes(mem.latched)) return pick(mem.latched);
    const rank = Object.keys(im.cubes).length - open.length, ref = mem.ref || { x: 0, z: 0 };
    const score = (c) => (skill.order.counts[c] || [])[rank] || 0;
    return pick(open.reduce((a, c) => (score(c) > score(a) || (score(c) === score(a) && dist(ref, im.cubes[c]) < dist(ref, im.cubes[a])) ? c : a)));
  }

  function imagineStep(im, task, bins, ctx, dt) {
    const rb = R();
    let phase = 'done';
    for (const arm of rb.ARMS) {
      const ee = rb.fk(arm, im.q[arm]).ee;
      let cmd = { pos: rb.fk(arm, rb.homeQ(arm)).ee, grip: 0 };
      if (task && task.arm === arm) {
        const b = bins[task.color], place = { x: b.x + ctx.dx, z: b.z + ctx.dz };
        cmd = expert(ee, im.grip[arm], im.held[arm], im.cubes[task.color], place, ctx);
        phase = cmd.phase;
      }
      const goal = rb.ik(arm, stepToward(ee, cmd.pos, (cmd.speed || CART_SPEED) * dt)).q;
      rb.servoArm(im, arm, goal, cmd.grip, dt); // same servo as the plant
      updateHold(im, arm, task, bins);
    }
    return phase;
  }

  function updateHold(im, arm, task, bins) {
    const ee = R().fk(arm, im.q[arm]).ee, color = im.held[arm];
    if (color) {
      if (im.grip[arm] >= 0.5) im.cubes[color] = { ...ee };
      else { im.held[arm] = null; im.cubes[color] = { x: bins[color].x, y: 0.785, z: bins[color].z }; }
      return;
    }
    const c = task && task.arm === arm ? im.cubes[task.color] : null;
    if (c && im.grip[arm] >= 0.8 && d3(ee, c) < TOL.near) im.held[arm] = task.color;
  }

  function initialImagination(obs, cubes) {
    const im = {
      q: { left: obs['state.left_arm'].slice(), right: obs['state.right_arm'].slice() },
      qd: { left: (obs['state.left_arm_vel'] || [0, 0, 0]).slice(), right: (obs['state.right_arm_vel'] || [0, 0, 0]).slice() },
      grip: { left: obs['state.left_hand'][0], right: obs['state.right_hand'][0] },
      gripVel: { left: (obs['state.left_hand_vel'] || [0])[0], right: (obs['state.right_hand_vel'] || [0])[0] },
      held: { left: null, right: null }, cubes: { ...cubes },
    };
    for (const arm of R().ARMS) {
      const ee = R().fk(arm, im.q[arm]).ee;
      if (im.grip[arm] < 0.5) continue;
      for (const [color, p] of Object.entries(im.cubes)) if (d3(ee, p) < TOL.near * 1.5) im.held[arm] = color;
    }
    return im;
  }

  function validateSkill(s) {
    const ok = s && s.speed && s.shape && Array.isArray(s.shape.profile) && s.shape.profile.length >= 2 && s.release && s.order && s.order.counts;
    if (!ok) throw new Error('createSkillPolicy: not a learned skill (run learnSkill first)');
  }

  function createSkillPolicy(skill) {
    validateSkill(skill);
    const rb = R(), mem = { latched: null, ref: null, origin: null }, perceive = G().createPerception();
    const ctx = { profile: skill.shape.profile, speed: clamp(skill.speed.mean || CART_SPEED, ...SPEED_RANGE), dx: skill.release.dx, dz: skill.release.dz, origin: null };
    const modelCard = {
      name: 'Taught skill policy', disclaimer: 'Skill learned from a human hand demonstration; scripted IK execution, no neural network.',
      controlHz: G().CONTROL_HZ, actionHorizon: G().ACTION_HORIZON, execSteps: G().EXEC_STEPS,
    };
    const plan = W().COLORS.slice().sort((a, b) => meanRank(skill, a) - meanRank(skill, b));

    function getAction(obs) {
      const t0 = (globalThis.performance || Date).now();
      const per = perceive(obs), im = initialImagination(obs, per.cubes);
      const latched = mem.latched;
      if (latched && per.cubes[latched] && inBin(per.cubes[latched], per.bins[latched])) {
        mem.ref = { ...per.bins[latched] };
        mem.latched = null;
      }
      const task = pickTask(im, per.bins, skill, mem);
      if (task) trackOrigin(mem, im, task, per.cubes[task.color]);
      if (task) Object.assign(mem, { latched: task.color, arm: task.arm });
      ctx.origin = mem.origin;
      const action = [];
      let phase = null;
      for (let h = 0; h < G().ACTION_HORIZON; h++) {
        const p = imagineStep(im, pickTask(im, per.bins, skill, mem), per.bins, ctx, 1 / G().CONTROL_HZ); // re-pick: a cube just released is done
        if (h === 0) phase = p;
        action.push(rb.toAction43(im.q, im.grip));
      }
      const latencyMs = (globalThis.performance || Date).now() - t0;
      return { action, ...splitByPart(action), meta: { plan, task, phase, trace: [action], latencyMs } };
    }
    return { getAction, get_action: getAction, modelCard, skill };
  }

  // The carry path starts where the cube was picked; if we first see it already held (re-plan), start from the hand.
  function trackOrigin(mem, im, task, cube) {
    if (im.held[task.arm] !== task.color) mem.origin = { x: cube.x, z: cube.z };
    else if (!mem.origin) mem.origin = R().fk(task.arm, im.q[task.arm]).ee;
  }

  function meanRank(skill, color) {
    const c = skill.order.counts[color] || [], n = c.reduce((a, b) => a + b, 0);
    return n ? c.reduce((a, v, k) => a + v * k, 0) / n : 99;
  }

  function splitByPart(action) {
    const out = {};
    for (const [part, [a, b]] of Object.entries(R().LAYOUT)) out['action.' + part] = action.map((row) => row.slice(a, b));
    return out;
  }

  // One fresh (stateful) policy per episode; noiseOpts are runner options (perceptionNoise, calibrationBias, ...).
  function evaluateSkill(skill, n, seed = 1847, noiseOpts = {}) {
    const episodes = [];
    for (let i = 0; i < n; i++) episodes.push(CR.runner.runEpisode(seed + i, { ...noiseOpts, policy: createSkillPolicy(skill) }));
    const s = CR.runner.summarize(episodes);
    return { successRate: s.successRate, objectSuccess: s.objectSuccessRate, meanTime: s.meanSimTime, failures: s.failures };
  }

  CR.teach = { homography, applyH, defaultTableH, handSample, segmentDemo, demoToTasks, learnSkill, createSkillPolicy, evaluateSkill };
  if (typeof module !== 'undefined') module.exports = CR;
})();
