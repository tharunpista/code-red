// CODE RED episode runner: sim loop wiring world + robot + mock policy, grasp contact, events,
// state-derived success, 100-episode batches and the JSON evidence manifest.
// Contract: Observation2D -> Pose3D -> SkillEvents -> Action43D -> EpisodeResult
(function () {
  const CR = (globalThis.CR = globalThis.CR || {});
  const W = () => CR.world, RB = () => CR.robot, G = () => CR.groot;

  const VERSION = 'code-red-sim/1.0.0';
  const DEFAULT_INSTRUCTION = 'Sort the red, blue and yellow cubes into their matching bins.';
  const DEFAULTS = {
    instruction: DEFAULT_INSTRUCTION,
    perceptionNoise: 0.006, // per-query detection noise, metres (std)
    calibrationBias: 0.005, // per-episode camera extrinsic error, metres (std)
    policyResidual: 0.004, // mock "model error" on arm joints, radians (std)
    graspTol: 0.022, // gripper centre must be this close to the cube centre to attach
    maxTime: 30, // seconds of sim time
  };
  // The cube must sit between the fingers to be gripped: closer than this horizontally and vertically (m) to the
  // grasp point. Fingers span ~5 cm, so 1.6 cm of slack each way leaves the cube clear of both; a 3 cm miss pinches air.
  const CLOSED = 0.8; // finger closure at which the fingers have met the cube
  const ALIGN = { xz: 0.016, y: 0.008 }; // y: no higher than the 8 mm cube-top-to-palm clearance, so a grasped cube never starts inside the palm box
  const HAND_NOISE = 1; // the hand grasp point is detected like a cube: same camera, same noise model
  const CAMERA = { x: 0, y: 1.21, z: 0.05, tilt: 1.13, f: 420, cx: 320, cy: 240 }; // G1 head camera; tilt: radians looking down from +z

  // Pinhole projection from the head camera (robot faces +z, its left is +x); gives Observation2D pixels.
  function project(p) {
    const dx = p.x - CAMERA.x, dy = p.y - CAMERA.y, dz = p.z - CAMERA.z;
    const s = Math.sin(CAMERA.tilt), c = Math.cos(CAMERA.tilt);
    const depth = -dy * s + dz * c; // along forward (0, -sin, cos)
    const up = dy * c + dz * s; // along camera up (0, cos, sin)
    return [CAMERA.cx + (CAMERA.f * dx) / depth, CAMERA.cy - (CAMERA.f * up) / depth];
  }

  // options.layout = { cubes: {color: {x, z}}, bins: [colour per slot] } replays a reconstructed scene.
  // options.theta = post-trained policy params; options.record = keep per-control-step state/action rows.
  function applyLayout(world, layout) {
    if (!layout) return world;
    if (layout.bins) world.bins = layout.bins.map((color, i) => ({ color, x: W().BIN.xs[i], z: W().BIN.z }));
    for (const c of world.cubes) {
      const p = layout.cubes && layout.cubes[c.color];
      if (p) c.pos = { x: p.x, y: W().TABLE.top + W().CUBE / 2, z: p.z };
    }
    return world;
  }

  function createEpisode(seed, options = {}) {
    const opts = { ...DEFAULTS, ...options };
    const perception = W().rng((seed ^ 0xa5a5a5) >>> 0); // separate streams: world / perception / policy
    const bias = { x: perception.gauss() * opts.calibrationBias, z: perception.gauss() * opts.calibrationBias };
    return {
      seed, opts, bias, perception,
      world: applyLayout(W().makeWorld(seed), opts.layout),
      robot: RB().makeRobot(),
      policy: opts.policy || G().createPolicy({ seed: (seed ^ 0x5bd1e995) >>> 0, residual: opts.policyResidual, theta: opts.theta || null }),
      rows: [], scene: [],
      plan: G().parseInstruction(opts.instruction),
      queue: [], events: [], latencies: [], policyCalls: 0, lastCall: null,
      prevGrip: { left: 0, right: 0 }, grasps: {}, pendingRelease: new Set(),
      done: false, success: false, failure: null,
    };
  }

  function observe(ep) {
    const n = ep.opts.perceptionNoise, r = ep.perception;
    const noisy = (p, k) => ({ x: p.x + ep.bias.x + r.gauss() * n * k, y: p.y + r.gauss() * n * 0.5 * k, z: p.z + ep.bias.z + r.gauss() * n * k });
    const detections = [];
    for (const c of ep.world.cubes) {
      if (c.heldBy === 'user') continue; // a cube in the user's hand is not a pick target
      const pose3d = noisy(c.pos, 1);
      detections.push({ kind: 'cube', color: c.color, uv: project(pose3d), pose3d });
    }
    for (const b of ep.world.bins) {
      const pose3d = noisy({ x: b.x, y: W().TABLE.top + W().BIN.height, z: b.z }, 0.3);
      detections.push({ kind: 'bin', color: b.color, uv: project(pose3d), pose3d });
    }
    const rb = ep.robot;
    const hands = Object.fromEntries(RB().ARMS.map((arm) => [arm, noisy(RB().fk(arm, rb.q[arm]).ee, HAND_NOISE)])); // own hands in the head camera
    return {
      'video.ego_view': { detections }, 'detection.hands': hands,
      'state.left_arm': rb.q.left.slice(), 'state.right_arm': rb.q.right.slice(),
      'state.left_arm_vel': rb.qd.left.slice(), 'state.right_arm_vel': rb.qd.right.slice(),
      'state.left_hand': [rb.grip.left], 'state.right_hand': [rb.grip.right],
      'state.left_hand_vel': [rb.gripVel.left], 'state.right_hand_vel': [rb.gripVel.right],
      'annotation.human.task_description': ep.opts.instruction,
    };
  }

  const log = (ep, type, color, arm, extra) => ep.events.push({ t: +ep.world.t.toFixed(3), type, color, arm, ...extra });

  // Grasp point position and velocity of each hand over one control step (finite difference of the forward kinematics).
  function handMotion(ep, before, dt) {
    const out = {};
    for (const arm of RB().ARMS) {
      const pos = RB().fk(arm, ep.robot.q[arm]).ee, p0 = before[arm];
      out[arm] = { pos, vel: [(pos.x - p0.x) / dt, (pos.y - p0.y) / dt, (pos.z - p0.z) / dt] };
    }
    return out;
  }

  function updateGrasp(ep, motion) {
    for (const arm of RB().ARMS) {
      const g = ep.robot.grip[arm], prev = ep.prevGrip[arm];
      const held = ep.world.cubes.find((c) => c.heldBy === arm);
      if (!held && prev < CLOSED && g >= CLOSED) tryAttach(ep, arm, motion[arm].pos);
      if (held && g < 0.5) {
        CR.grasp.letGo(held); // back to a free body; it keeps its velocity and tumbles from there
        ep.pendingRelease.add(held);
        log(ep, 'release', held.color, arm);
      }
      ep.prevGrip[arm] = g;
    }
  }

  const offsetFrom = (c, ee) => ({ x: c.pos.x - ee.x, y: c.pos.y - ee.y, z: c.pos.z - ee.z });

  // Closing fingers only take a cube that is between them (ALIGN) and within graspTol; otherwise the grasp is a miss.
  function tryAttach(ep, arm, ee) {
    let best = null, bestD = ep.opts.graspTol, nearest = null;
    for (const c of ep.world.cubes) {
      if (c.heldBy) continue;
      const o = offsetFrom(c, ee), d = Math.hypot(o.x, o.y, o.z);
      if (!nearest || d < nearest.d) nearest = { d, xz: Math.hypot(o.x, o.z), y: o.y };
      if (d < bestD && Math.hypot(o.x, o.z) < ALIGN.xz && Math.abs(o.y) < ALIGN.y) [best, bestD] = [c, d];
    }
    if (!best) return log(ep, 'miss', null, arm, nearest ? { xz: +nearest.xz.toFixed(4), y: +nearest.y.toFixed(4) } : {});
    best.heldBy = arm;
    best.resting = false;
    best.calm = 0;
    // held where the fingers closed, no snap; the orientation it had is the one the grip springs back to
    best.grip = { offset: offsetFrom(best, ee), rot: { ...best.rot }, target: { ...best.pos }, vel: [0, 0, 0], strength: ep.robot.grip[arm] };
    ep.grasps[best.color] = { x: best.pos.x, z: best.pos.z, lifted: false, moved: false };
    log(ep, 'grasp', best.color, arm, { err: +bestD.toFixed(4) });
  }

  const robotHeld = (ep) => ep.world.cubes.filter((c) => RB().ARMS.includes(c.heldBy));

  const back = (p, v, dt) => ({ x: p.x - v[0] * dt, y: p.y - v[1] * dt, z: p.z - v[2] * dt }); // where p was one step ago

  // Tell physics where each hand is (palm collider) and where it holds its cube: both as the position at the start
  // of the step plus a velocity, so the substeps follow the hand smoothly.
  function driveGrips(ep, motion, dt) {
    for (const c of robotHeld(ep)) {
      const { pos, vel } = motion[c.heldBy], o = c.grip.offset;
      c.grip = { ...c.grip, vel, strength: ep.robot.grip[c.heldBy], target: back({ x: pos.x + o.x, y: pos.y + o.y, z: pos.z + o.z }, vel, dt) };
    }
    ep.world.hands = RB().ARMS.map((arm) => ({ arm, pos: back(motion[arm].pos, motion[arm].vel, dt), vel: motion[arm].vel }));
  }

  // After physics: a cube that the capped grip force could not keep up with has slipped out of the fingers.
  function checkSlip(ep, motion) {
    for (const c of robotHeld(ep)) {
      const ee = motion[c.heldBy].pos, o = c.grip.offset;
      if (ep.robot.grip[c.heldBy] < CLOSED) continue; // fingers opening: that is a release (logged by updateGrasp), not a slip
      if (Math.hypot(c.pos.x - ee.x - o.x, c.pos.y - ee.y - o.y, c.pos.z - ee.z - o.z) <= CR.grasp.SLIP_DIST) continue;
      const arm = c.heldBy;
      CR.grasp.letGo(c);
      ep.pendingRelease.add(c);
      log(ep, 'slip', c.color, arm);
    }
  }

  function trackHeld(ep) {
    for (const c of robotHeld(ep)) {
      const g = ep.grasps[c.color];
      if (!g.lifted && c.pos.y > W().TABLE.top + 0.1) {
        g.lifted = true;
        log(ep, 'lift', c.color, c.heldBy);
      }
      if (!g.moved && Math.hypot(c.pos.x - g.x, c.pos.z - g.z) > 0.05) {
        g.moved = true;
        log(ep, 'transport', c.color, c.heldBy);
      }
    }
  }

  function settle(ep) {
    for (const c of [...ep.pendingRelease]) {
      if (!c.resting) continue;
      ep.pendingRelease.delete(c);
      log(ep, W().cubeInBin(ep.world, c) ? 'place' : 'drop', c.color, null);
    }
  }

  function checkDone(ep) {
    const targets = ep.world.cubes.filter((c) => ep.plan.includes(c.color));
    if (targets.every((c) => W().cubeInBin(ep.world, c))) return finish(ep, true, null);
    if (ep.world.cubes.some((c) => c.resting && c.pos.y < W().TABLE.top - 0.1)) return finish(ep, false, 'cube fell off table');
    if (ep.world.t >= ep.opts.maxTime) finish(ep, false, 'timeout');
  }

  function finish(ep, success, failure) {
    ep.done = true;
    ep.success = success;
    ep.failure = failure;
    log(ep, success ? 'success' : 'failure', null, null, failure ? { reason: failure } : {});
  }

  // Action chunks are 20 Hz waypoints; the controller blends linearly to each one over its `hold` sim steps (a
  // held setpoint would hand the servo a velocity jerk every 50 ms). The first waypoint is reached from the current state.
  function interpolate(rows, hold) {
    const out = [];
    rows.forEach((row, k) => {
      const prev = k ? rows[k - 1] : row;
      for (let i = 1; i <= hold; i++) out.push({ waypoint: row, setpoint: row.map((v, j) => prev[j] + ((v - prev[j]) * i) / hold) });
    });
    return out;
  }

  // One fixed 60 Hz sim step. Re-queries the policy whenever the executed chunk prefix runs out.
  function stepEpisode(ep) {
    if (ep.done) return;
    const hold = Math.round(W().SIM_HZ / G().CONTROL_HZ);
    if (ep.queue.length === 0) {
      ep.lastObs = observe(ep);
      const res = ep.policy.getAction(ep.lastObs);
      ep.lastCall = res;
      ep.policyCalls += 1;
      ep.latencies.push(res.meta.latencyMs);
      ep.queue = interpolate(res.action.slice(0, G().EXEC_STEPS), hold);
    }
    const { waypoint, setpoint } = ep.queue.shift();
    if (ep.opts.record && ep.world.step % hold === 0) recordRow(ep, waypoint); // the dataset keeps the policy's own 20 Hz action
    const { q, grip } = RB().fromAction43(setpoint);
    ep.robot.target = q;
    ep.robot.gripTarget = grip;
    const dt = 1 / W().SIM_HZ;
    const before = Object.fromEntries(RB().ARMS.map((arm) => [arm, RB().fk(arm, ep.robot.q[arm]).ee]));
    RB().stepRobot(ep.robot, dt);
    const motion = handMotion(ep, before, dt);
    updateGrasp(ep, motion);
    driveGrips(ep, motion, dt);
    W().stepWorld(ep.world, dt);
    checkSlip(ep, motion);
    trackHeld(ep);
    settle(ep);
    checkDone(ep);
  }

  // LeRobot-v2-style frame row: observation.state = [left q(3), right q(3), left grip, right grip].
  function recordRow(ep, action) {
    const r = ep.robot, round = (v) => +v.toFixed(5);
    ep.rows.push({
      frame_index: ep.rows.length, timestamp: round(ep.world.t),
      'observation.state': [...r.q.left, ...r.q.right, r.grip.left, r.grip.right].map(round),
      action: action.map(round),
    });
    // object poses per row, kept apart from rows so the LeRobot row schema stays unchanged
    ep.scene.push(Object.fromEntries(ep.world.cubes.map((c) => [c.color, [c.pos.x, c.pos.y, c.pos.z].map(round)])));
  }

  function result(ep) {
    const perObject = {};
    for (const c of ep.world.cubes) if (ep.plan.includes(c.color)) perObject[c.color] = W().cubeInBin(ep.world, c);
    const lat = ep.latencies;
    return {
      seed: ep.seed, success: ep.success, failure: ep.failure, plan: ep.plan, perObject,
      simTime: +ep.world.t.toFixed(3), steps: ep.world.step, policyCalls: ep.policyCalls,
      grasps: ep.events.filter((e) => e.type === 'grasp').length, misses: ep.events.filter((e) => e.type === 'miss').length,
      meanLatencyMs: lat.length ? +(lat.reduce((a, b) => a + b, 0) / lat.length).toFixed(3) : 0,
      events: ep.events,
      ...(ep.opts.record ? { rows: ep.rows, scene: ep.scene } : {}),
    };
  }

  function runEpisode(seed, options) {
    const ep = createEpisode(seed, options);
    while (!ep.done) stepEpisode(ep);
    return result(ep);
  }

  function summarize(episodes) {
    const n = episodes.length || 1, mean = (f) => +(episodes.reduce((a, e) => a + f(e), 0) / n).toFixed(3);
    const objs = episodes.flatMap((e) => Object.values(e.perObject));
    const failures = {};
    const placed = objs.filter(Boolean).length;
    for (const e of episodes) if (e.failure) failures[e.failure] = (failures[e.failure] || 0) + 1;
    return {
      episodes: episodes.length, successRate: mean((e) => (e.success ? 1 : 0)),
      objectSuccessRate: +(placed / (objs.length || 1)).toFixed(3), cubesPlaced: placed, cubeOpportunities: objs.length,
      fullSuccesses: episodes.filter((e) => e.success).length, meanDrops: mean((e) => e.events.filter((v) => v.type === 'drop').length),
      meanSimTime: mean((e) => e.simTime), meanPolicyCalls: mean((e) => e.policyCalls),
      meanGraspMisses: mean((e) => e.misses), meanLatencyMs: mean((e) => e.meanLatencyMs), failures,
    };
  }

  function runBatch(n = 100, seedBase = 1847, options) {
    const episodes = [];
    for (let i = 0; i < n; i++) episodes.push(runEpisode(seedBase + i, options));
    return { episodes, summary: summarize(episodes) };
  }

  function manifest(batch, seedBase, options = {}) {
    return {
      schema: 'code-red/sim-manifest@1', version: VERSION, generatedAt: new Date().toISOString(),
      simulator: 'CODE RED kinematic table-top sim (browser/Node). Not Isaac Sim, not a physics engine.',
      policy: G().MODEL_CARD, contract: 'Observation2D -> Pose3D -> SkillEvents -> Action43D -> EpisodeResult',
      action43Layout: RB().LAYOUT, seedBase, settings: { ...DEFAULTS, ...options },
      summary: batch.summary, episodes: batch.episodes,
    };
  }

  CR.runner = { VERSION, DEFAULTS, ALIGN, DEFAULT_INSTRUCTION, project, applyLayout, createEpisode, observe, stepEpisode, result, runEpisode, runBatch, summarize, manifest };
  if (typeof module !== 'undefined') module.exports = CR;
})();
