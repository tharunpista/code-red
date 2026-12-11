// Human-arm teleoperation: maps a tracked human arm (MediaPipe Pose world landmarks, metres) onto the
// G1's hand targets, and a policy that feeds those targets into the normal physics episode loop.
// Relative mapping: when you press Calibrate, your current wrist positions become the robot's ready pose;
// from then on every wrist movement relative to that pose moves the robot hand, scaled by arm length.
(function () {
  const CR = (globalThis.CR = globalThis.CR || {});
  const R = () => CR.robot, W = () => CR.world;

  const POSE = { left: { shoulder: 11, elbow: 13, wrist: 15 }, right: { shoulder: 12, elbow: 14, wrist: 16 } };
  const ROBOT_ARM = 0.48; // G1 shoulder -> grasp point at full useful reach (m)
  const READY = { left: { x: 0.14, y: 0.88, z: 0.2 }, right: { x: -0.14, y: 0.88, z: 0.2 } }; // robot ready pose
  const REACH = 0.47; // targets are kept inside this distance from the robot shoulder
  const DEPTH_GAIN = 0.7; // single-camera depth is the noisiest axis, so it moves the robot a little less
  const SMOOTH = 0.35; // exponential smoothing of targets per update (0 = frozen, 1 = raw)
  const GRIP = { closeAt: 0.35, openAt: 0.55 }; // pinch hysteresis, same as the Teach view
  const CLEAR = 0.01; // the hand never goes below a cube's centre height + this over the table

  const sub = (a, b) => ({ x: a.x - b.x, y: a.y - b.y, z: a.z - b.z });
  const len = (v) => Math.hypot(v.x, v.y, v.z);

  // MediaPipe world (x to the image right, y down, z away from the camera) for a person facing the camera
  // -> robot frame (x = robot's left, y up, z forward). The person's left is the image right, so x maps
  // straight across; moving a hand toward the camera moves the robot hand forward.
  const toRobotDelta = (d) => ({ x: d.x, y: -d.y, z: -d.z * DEPTH_GAIN });

  function armGeometry(world, side) {
    const j = POSE[side], s = world[j.shoulder], e = world[j.elbow], w = world[j.wrist];
    if (!s || !e || !w) return null;
    return { shoulder: s, elbow: e, wrist: w, length: len(sub(e, s)) + len(sub(w, e)) };
  }

  // Calibration stores each arm's wrist-relative-to-shoulder vector and the person's arm length.
  function calibrate(world) {
    const out = {};
    for (const side of R().ARMS) {
      const g = armGeometry(world, side);
      if (!g || g.length < 0.2) throw new Error(`calibrate: the ${side} arm is not clearly visible`);
      out[side] = { rel: sub(g.wrist, g.shoulder), length: g.length };
    }
    return out;
  }

  // Keep the target reachable and out of the table: inside REACH of the shoulder, and over the table
  // never lower than a cube's centre (so the fingers stay above the tabletop).
  function clampTarget(side, p) {
    const s = R().SHOULDER[side], T = W().TABLE;
    let d = sub(p, s);
    const n = len(d);
    if (n > REACH) d = { x: (d.x * REACH) / n, y: (d.y * REACH) / n, z: (d.z * REACH) / n };
    const q = { x: s.x + d.x, y: s.y + d.y, z: s.z + d.z };
    const overTable = q.z > T.minZ - 0.03 && Math.abs(q.x) < T.maxX;
    if (overTable) q.y = Math.max(q.y, T.top + W().CUBE / 2 - CLEAR);
    return q;
  }

  // One arm's robot hand target from the current pose, relative to the calibration.
  function retargetArm(world, calib, side) {
    const g = armGeometry(world, side), c = calib && calib[side];
    if (!g || !c) return null;
    const scale = ROBOT_ARM / Math.max(0.3, c.length);
    const d = toRobotDelta(sub(sub(g.wrist, g.shoulder), c.rel));
    const r = READY[side];
    return clampTarget(side, { x: r.x + d.x * scale, y: r.y + d.y * scale, z: r.z + d.z * scale });
  }

  function smooth(prev, next) {
    if (!prev) return next;
    return { x: prev.x + SMOOTH * (next.x - prev.x), y: prev.y + SMOOTH * (next.y - prev.y), z: prev.z + SMOOTH * (next.z - prev.z) };
  }

  // Grip from a pinch value (thumb-index gap / hand size) with hysteresis; null pinch keeps the last state.
  function gripFrom(pinch, closed) {
    if (pinch == null) return closed;
    if (!closed && pinch < GRIP.closeAt) return true;
    if (closed && pinch > GRIP.openAt) return false;
    return closed;
  }

  // Teleop "policy": same interface as the mock GR00T policy, but every chunk row is the operator's
  // latest target (no prediction). The page clears the runner's queue each step so lag is one sim step.
  function createTeleopPolicy() {
    const targets = { left: { pos: { ...READY.left }, grip: 0 }, right: { pos: { ...READY.right }, grip: 0 } };
    const q = {};
    function set(side, pos, grip) {
      if (pos) targets[side].pos = pos;
      if (grip != null) targets[side].grip = grip;
    }
    function getAction() {
      const t0 = (globalThis.performance || Date).now();
      for (const side of R().ARMS) q[side] = R().ik(side, targets[side].pos).q;
      const row = R().toAction43(q, { left: targets.left.grip, right: targets.right.grip });
      const action = Array.from({ length: CR.groot.ACTION_HORIZON }, () => row.slice());
      return { action, meta: { plan: [], task: null, phase: 'teleop', trace: [action], latencyMs: (globalThis.performance || Date).now() - t0 } };
    }
    return { getAction, get_action: getAction, set, targets, modelCard: { name: 'human-arm teleoperation', learned: false } };
  }

  CR.teleop = { POSE, READY, REACH, ROBOT_ARM, calibrate, retargetArm, clampTarget, smooth, gripFrom, createTeleopPolicy, armGeometry };
  if (typeof module !== 'undefined') module.exports = CR;
})();
