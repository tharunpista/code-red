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
      rows: [],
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
    return {
      'video.ego_view': { detections },
      'state.left_arm': rb.q.left.slice(), 'state.right_arm': rb.q.right.slice(),
      'state.left_hand': [rb.grip.left], 'state.right_hand': [rb.grip.right],
      'annotation.human.task_description': ep.opts.instruction,
    };
  }

  const log = (ep, type, color, arm, extra) => ep.events.push({ t: +ep.world.t.toFixed(3), type, color, arm, ...extra });

  function updateGrasp(ep) {
    for (const arm of RB().ARMS) {
      const g = ep.robot.grip[arm], prev = ep.prevGrip[arm];
      const ee = RB().fk(arm, ep.robot.q[arm]).ee;
      const held = ep.world.cubes.find((c) => c.heldBy === arm);
      if (!held && prev < 0.8 && g >= 0.8) tryAttach(ep, arm, ee);
      if (held && g < 0.5) {
        held.heldBy = null; // back to a dynamic body; it keeps the hand's velocity and tumbles from there
        held.resting = false;
        held.calm = 0;
        ep.pendingRelease.add(held);
        log(ep, 'release', held.color, arm);
      }
      ep.prevGrip[arm] = g;
    }
  }

  function tryAttach(ep, arm, ee) {
    let best = null, bestD = ep.opts.graspTol;
    for (const c of ep.world.cubes) {
      const d = Math.hypot(c.pos.x - ee.x, c.pos.y - ee.y, c.pos.z - ee.z);
      if (!c.heldBy && d < bestD) [best, bestD] = [c, d];
    }
    if (!best) return log(ep, 'miss', null, arm);
    best.heldBy = arm;
    best.grip = { x: best.pos.x - ee.x, y: best.pos.y - ee.y, z: best.pos.z - ee.z }; // held where the fingers closed, no snap
    ep.grasps[best.color] = { x: best.pos.x, z: best.pos.z, lifted: false, moved: false };
    log(ep, 'grasp', best.color, arm, { err: +bestD.toFixed(4) });
  }

  function trackHeld(ep) {
    for (const c of ep.world.cubes) {
      if (!RB().ARMS.includes(c.heldBy)) continue; // free, or held by the user (kinematic, placed by core/interact.js)
      const ee = RB().fk(c.heldBy, ep.robot.q[c.heldBy]).ee, k = W().SIM_HZ, o = c.grip;
      const next = { x: ee.x + o.x, y: ee.y + o.y, z: ee.z + o.z };
      c.vel = [(next.x - c.pos.x) * k, (next.y - c.pos.y) * k, (next.z - c.pos.z) * k]; // kinematic: pushes what it touches
      c.pos = next;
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
      for (const row of res.action.slice(0, G().EXEC_STEPS)) for (let i = 0; i < hold; i++) ep.queue.push(row);
    }
    const row = ep.queue.shift();
    if (ep.opts.record && ep.world.step % hold === 0) recordRow(ep, row);
    const { q, grip } = RB().fromAction43(row);
    ep.robot.target = q;
    ep.robot.gripTarget = grip;
    const dt = 1 / W().SIM_HZ;
    RB().stepRobot(ep.robot, dt);
    updateGrasp(ep);
    trackHeld(ep);
    W().stepWorld(ep.world, dt);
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
      ...(ep.opts.record ? { rows: ep.rows } : {}),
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

  CR.runner = { VERSION, DEFAULTS, DEFAULT_INSTRUCTION, project, applyLayout, createEpisode, observe, stepEpisode, result, runEpisode, runBatch, summarize, manifest };
  if (typeof module !== 'undefined') module.exports = CR;
})();
