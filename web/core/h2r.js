// H2R-SORT pipeline (mirrors the team deck): reconstruct -> object-relative targets -> IK retarget ->
// four quality gates with reason codes -> sim replay -> LeRobot-v2-style episodes -> mock post-training
// -> matched evaluation (human-derived vs scripted control vs shuffled-clip negative control).
// Everything here is SYNTHETIC / MOCK: not Isaac Sim, not GR00T fine-tuning.
(function () {
  const CR = (globalThis.CR = globalThis.CR || {});
  const W = () => CR.world, RB = () => CR.robot, L = () => CR.lift3d, D = () => CR.demo, RN = () => CR.runner;

  const REASON = { LOW_CONFIDENCE: 'LOW_CONFIDENCE', OCCLUSION: 'OCCLUSION', IK_FAIL: 'IK_FAIL', COLLISION: 'COLLISION', DROP: 'DROP', OBJECT_DRIFT: 'OBJECT_DRIFT', INVALID_SCHEMA: 'INVALID_SCHEMA' };
  const GATE = { maxFiducialRmsPx: 3, minFiducialCoverage: 0.8, minRestCoverage: 0.8, ikResidual: 1e-3, handNear: 0.12, binMargin: 0.03 };
  const TASK = 'Sort the red, blue and yellow cubes into their matching bins.';
  const PLANNER_ORDER = ['red', 'blue', 'yellow']; // scripted-control target order
  const EVAL = { seedBase: 9000, n: 30 }; // disjoint from demo layout seeds (5000-5009)
  const ZERO_NOISE = { perceptionNoise: 0, calibrationBias: 0, policyResidual: 0 };

  const planePts = () => D().FIDUCIALS.map((f) => [f.x, f.z]);
  const intrinsics = (w, h, f) => ({ f, cx: w / 2, cy: h / 2 });

  // Perception for a synthetic clip: render every frame, detect, reconstruct, read bin colours.
  function processClip(clip) {
    const frames = clip.gt.map((_, k) => D().renderFrame(clip, k));
    const recon = processFrames(frames, { fps: clip.fps, intr: intrinsics(D().IMG.w, D().IMG.h, D().IMG.f) });
    return { clip, recon };
  }

  // Shared by synthetic clips and uploaded video. opts: { fps, intr, manualCorners?, planePts? }
  function processFrames(frames, opts) {
    const dets = frames.map((img) => L().detect(img));
    const recon = L().reconstruct(dets, { planePts: opts.planePts || planePts(), intr: opts.intr, fps: opts.fps, manualCorners: opts.manualCorners });
    if (recon.ok) recon.bins = L().detectBins(frames[0], recon.cal);
    recon.dets = dets;
    return recon;
  }

  const slotOf = (p) => W().BIN.xs.findIndex((x) => Math.abs(p.x - x) < W().BIN.inner + GATE.binMargin && Math.abs(p.z - W().BIN.z) < W().BIN.inner + GATE.binMargin);

  function gatePerception(recon) {
    const reasons = new Set();
    if (!recon.ok) return { pass: false, reasons: [REASON.LOW_CONFIDENCE] };
    if (recon.calibration.maxFiducialRmsPx > GATE.maxFiducialRmsPx) reasons.add(REASON.LOW_CONFIDENCE);
    if (recon.calibration.fiducialCoverage < GATE.minFiducialCoverage) reasons.add(REASON.LOW_CONFIDENCE); // markers hidden too often
    if (!recon.bins || recon.bins.some((b) => !b)) reasons.add(REASON.LOW_CONFIDENCE);
    for (const [color, c] of Object.entries(recon.cubes)) {
      if (!c.rest0 || c.graspFrame == null) reasons.add(REASON.LOW_CONFIDENCE);
      else {
        if (c.restCoverage < GATE.minRestCoverage) reasons.add(REASON.OCCLUSION);
        const near = recon.hand.slice(Math.max(0, c.graspFrame - 3), c.graspFrame + 4).filter(Boolean).some((h) => Math.hypot(h.x - c.rest0.x, h.z - c.rest0.z) < GATE.handNear);
        if (!near) reasons.add(REASON.OBJECT_DRIFT); // cube moved with no hand nearby
        const slot = slotOf(c.final);
        if (slot < 0 || (recon.bins && recon.bins[slot] !== color)) reasons.add(REASON.DROP);
      }
    }
    const restCoverage = Math.min(...Object.values(recon.cubes).map((c) => c.restCoverage ?? 0));
    return { pass: reasons.size === 0, reasons: [...reasons], reprojRmsePx: recon.calibration.reprojRmsePx, maxFiducialRmsPx: recon.calibration.maxFiducialRmsPx, restCoverage: +restCoverage.toFixed(3) };
  }

  // Object-relative task-space targets (cube-first). Hand path kept as secondary timing evidence.
  function targetsFrom(recon, order) {
    const top = W().TABLE.top, half = W().CUBE / 2;
    return order.map((color) => {
      const c = recon.cubes[color], slot = recon.bins.indexOf(color);
      return {
        color, pick: { x: +c.rest0.x.toFixed(4), y: top + half, z: +c.rest0.z.toFixed(4) },
        place: { x: W().BIN.xs[slot], y: top + W().BIN.floor + half, z: W().BIN.z },
        graspFrame: c.graspFrame, releaseFrame: c.releaseFrame,
        tGrasp: recon.timestamps[c.graspFrame], tRelease: recon.timestamps[c.releaseFrame],
      };
    });
  }

  function gateRetarget(targets) {
    let maxResidual = 0;
    const arms = targets.map((t) => {
      const arm = RB().nearestArm(t.pick); // same rule as the robot policy: the hand nearer the cube
      for (const p of [t.pick, { ...t.pick, y: 0.95 }, { x: t.place.x, y: 0.9, z: t.place.z }]) maxResidual = Math.max(maxResidual, RB().ik(arm, p).err);
      return arm;
    });
    return { pass: maxResidual < GATE.ikResidual, reasons: maxResidual < GATE.ikResidual ? [] : [REASON.IK_FAIL], arms, maxResidual: +maxResidual.toExponential(2) };
  }

  // Physics gate: replay the targets in the sim (zero noise, base policy told the order) and record rows.
  function replay(layoutSeed, targets, bins) {
    const cubes = {};
    for (const t of targets) cubes[t.color] = { x: t.pick.x, z: t.pick.z };
    const res = RN().runEpisode(layoutSeed, { ...ZERO_NOISE, layout: { cubes, bins }, instruction: targets.map((t) => t.color).join(', then ') + ' into matching bins', record: true });
    const drops = res.events.filter((e) => e.type === 'drop').length;
    const pass = res.success && drops === 0;
    return { gate: { pass, reasons: pass ? [] : [REASON.DROP], simTime: res.simTime, drops, note: 'no collision model: COLLISION cannot fire' }, result: res };
  }

  function gateIntegrity(recon, rows) {
    const mono = (xs) => xs.every((v, i) => i === 0 || v > xs[i - 1]);
    const finite = rows.every((r) => [...r['observation.state'], ...r.action, r.timestamp].every(Number.isFinite));
    const shaped = rows.every((r) => r['observation.state'].length === 8 && r.action.length === RB().ACTION_DIM);
    const pass = rows.length > 0 && mono(recon.timestamps) && mono(rows.map((r) => r.timestamp)) && finite && shaped;
    return { pass, reasons: pass ? [] : [REASON.INVALID_SCHEMA] };
  }

  // One candidate episode. source: 'human' (demo order), 'scripted' (planner order), 'shuffled' (another clip's order).
  function buildEpisode(processed, source, orderOverride) {
    const { clip, recon } = processed;
    const gates = { perception: gatePerception(recon) };
    const base = { clip_id: clip.clipId, source, layout_seed: clip.layoutSeed, synthetic: !!clip.synthetic };
    if (!gates.perception.pass) return { ...base, accepted: false, reasons: gates.perception.reasons, gates };
    const order = orderOverride || (source === 'scripted' ? PLANNER_ORDER : recon.order);
    const targets = targetsFrom(recon, order);
    gates.retarget = gateRetarget(targets);
    if (!gates.retarget.pass) return { ...base, accepted: false, reasons: gates.retarget.reasons, gates, targets };
    const rp = replay(clip.layoutSeed, targets, recon.bins);
    gates.physics = rp.gate;
    gates.integrity = gateIntegrity(recon, rp.result.rows);
    const reasons = [...gates.physics.reasons, ...gates.integrity.reasons];
    const lineage = { clip_id: clip.clipId, source_frames: [targets[0].graspFrame, targets[targets.length - 1].releaseFrame], timestamps: [recon.timestamps[0], recon.timestamps[recon.timestamps.length - 1]], calibration: recon.calibration, carry_height_prior_m: L().CARRY_HEIGHT_PRIOR };
    return { ...base, accepted: reasons.length === 0, reasons, gates, targets, order, lineage, events: rp.result.events, rows: rp.result.rows, scene: rp.result.scene };
  }

  function buildDataset(processedList, source) {
    const episodes = processedList.map((p, i) => {
      const other = processedList[(i + 1) % processedList.length].recon;
      const shuffledOrder = source === 'shuffled' && other.ok && other.order.length === 3 ? other.order : null;
      return buildEpisode(p, source, shuffledOrder);
    });
    let idx = 0;
    for (const e of episodes) if (e.accepted) {
      e.episode_index = idx++;
      e.rows = e.rows.map((r) => ({ ...r, episode_index: e.episode_index, task_index: 0 }));
    }
    const accepted = episodes.filter((e) => e.accepted);
    return {
      meta: {
        info: { codebase_version: 'lerobot-v2-style (JSON export, not parquet)', robot_type: 'unitree_g1_29dof_dex3 (fixed base, mock control)', fps: CR.groot.CONTROL_HZ, source, total_episodes: accepted.length, total_frames: accepted.reduce((a, e) => a + e.rows.length, 0), synthetic: true,
          features: { 'observation.state': { dtype: 'float32', shape: [8] }, action: { dtype: 'float32', shape: [RB().ACTION_DIM] }, timestamp: { dtype: 'float32', shape: [1] }, frame_index: { dtype: 'int64', shape: [1] }, episode_index: { dtype: 'int64', shape: [1] } } },
        tasks: [{ task_index: 0, task: TASK }],
        modality: { state: { left_arm: [0, 3], right_arm: [3, 6], left_hand: [6, 7], right_hand: [7, 8] }, action: RB().LAYOUT },
        rejected: episodes.filter((e) => !e.accepted).map((e) => ({ clip_id: e.clip_id, reasons: e.reasons })),
      },
      episodes,
    };
  }

  // Decision points for the order model, object-relative (embodiment-independent): after each placement,
  // which remaining cube came next, featurised by its distance from the bin just used.
  // The first choice has no previous bin, so it is bias-only (d = 0), exactly as the policy decides it.
  function decisions(ep) {
    const out = [];
    for (let j = 0; j < ep.targets.length; j++) {
      const ref = j > 0 ? ep.targets[j - 1].place : null;
      const cands = ep.targets.slice(j).map((tg) => ({ color: tg.color, d: ref ? Math.hypot(ref.x - tg.pick.x, ref.z - tg.pick.z) : 0 }));
      if (cands.length > 1) out.push({ chosen: ep.targets[j].color, cands });
    }
    return out;
  }

  // Mock "post-training": fit theta = { w, b } of a softmax next-cube model by gradient descent on NLL.
  function train(dataset, { steps = 300, lr = 0.3, l2 = 1e-3 } = {}) {
    const data = dataset.episodes.filter((e) => e.accepted).flatMap(decisions);
    const SCALE = 0.1; // distances in decimetres internally for conditioning
    let w = 0;
    const b = { red: 0, blue: 0, yellow: 0 };
    const log = [];
    for (let step = 0; step <= steps; step++) {
      let nll = 0, gw = 0;
      const gb = { red: 0, blue: 0, yellow: 0 };
      for (const { chosen, cands } of data) {
        const s = cands.map((c) => -w * (c.d / SCALE) + b[c.color]), m = Math.max(...s);
        const e = s.map((v) => Math.exp(v - m)), Z = e.reduce((a, v) => a + v, 0), p = e.map((v) => v / Z);
        cands.forEach((c, i) => {
          const y = c.color === chosen ? 1 : 0;
          nll -= y * Math.log(p[i] + 1e-12);
          gw += (y - p[i]) * -(c.d / SCALE);
          gb[c.color] += y - p[i];
        });
      }
      const n = Math.max(1, data.length);
      if (step % 10 === 0) log.push({ step, loss: +(nll / n).toFixed(4), w_per_m: +(w / SCALE).toFixed(3), b: { ...b } });
      if (step === steps) break;
      w += lr * (gw / n - l2 * w);
      for (const c of Object.keys(b)) if (c !== 'red') b[c] += lr * (gb[c] / n - l2 * b[c]); // red fixed at 0 (identifiable)
    }
    return { theta: { w: w / SCALE, b }, log, decisions: data.length, episodes: dataset.meta.info.total_episodes };
  }

  const graspOrder = (r) => r.events.filter((e) => e.type === 'grasp').map((e) => e.color).filter((c, i, a) => a.indexOf(c) === i).join('>');
  function pairedDiff(a, b) {
    const d = a.map((v, i) => v - b[i]), n = d.length, mean = d.reduce((x, y) => x + y, 0) / n;
    const sd = Math.sqrt(d.reduce((x, y) => x + (y - mean) ** 2, 0) / Math.max(1, n - 1));
    const half = (1.96 * sd) / Math.sqrt(n);
    return { mean: +mean.toFixed(4), ci95: [+(mean - half).toFixed(4), +(mean + half).toFixed(4)], n, method: 'paired, normal approximation' };
  }

  // Matched evaluation on held-out seeds. arms: { name: theta|null }.
  function evaluate(arms, noise = {}) {
    const seeds = Array.from({ length: EVAL.n }, (_, i) => EVAL.seedBase + i), out = {};
    for (const [name, theta] of Object.entries(arms)) {
      const eps = seeds.map((s) => RN().runEpisode(s, { ...noise, theta }));
      out[name] = { summary: { ...RN().summarize(eps), falls: 'N/A (fixed base)' }, episodes: eps.map((e) => ({ seed: e.seed, success: e.success, simTime: e.simTime, misses: e.misses, order: graspOrder(e), failure: e.failure })) };
    }
    const base = out.base && out.base.episodes;
    for (const arm of Object.values(out)) if (base) arm.summary.orderChangedVsBase = +(arm.episodes.filter((e, i) => e.order !== base[i].order).length / seeds.length).toFixed(3);
    const cmp = (x, y) => out[x] && out[y] && {
      successPP: pairedDiff(out[x].episodes.map((e) => (e.success ? 100 : 0)), out[y].episodes.map((e) => (e.success ? 100 : 0))),
      simTimeS: pairedDiff(out[x].episodes.map((e) => e.simTime), out[y].episodes.map((e) => e.simTime)),
    };
    return { seeds: [seeds[0], seeds[seeds.length - 1]], arms: out, humanMinusControl: cmp('human', 'scripted'), humanMinusShuffled: cmp('human', 'shuffled') };
  }

  CR.h2r = { REASON, GATE, TASK, PLANNER_ORDER, EVAL, processClip, processFrames, gatePerception, targetsFrom, gateRetarget, buildEpisode, buildDataset, decisions, train, evaluate, intrinsics, planePts };
  if (typeof module !== 'undefined') module.exports = CR;
})();
