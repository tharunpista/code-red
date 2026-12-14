// Human-arm teleoperation: maps a tracked human arm (MediaPipe Pose world landmarks, metres) onto the
// G1's hand targets, and a policy that feeds those targets into the normal physics episode loop.
// Absolute mapping: the robot hand goes where your wrist is relative to your shoulder, scaled by arm length,
// so the robot arm points the same way as yours. Calibrate only measures your arm length.
(function () {
  const CR = (globalThis.CR = globalThis.CR || {});
  const R = () => CR.robot, W = () => CR.world;

  const POSE = { left: { shoulder: 11, elbow: 13, wrist: 15 }, right: { shoulder: 12, elbow: 14, wrist: 16 } };
  const ROBOT_ARM = 0.48; // G1 shoulder -> grasp point at full useful reach (m)
  const READY = { left: { x: 0.14, y: 0.88, z: 0.2 }, right: { x: -0.14, y: 0.88, z: 0.2 } }; // robot ready pose
  const REACH = 0.47; // targets are kept inside this distance from the robot shoulder
  const SMOOTH = 0.35; // exponential smoothing of targets per update (0 = frozen, 1 = raw)
  const GRIP = { closeAt: 0.35, openAt: 0.55 }; // pinch hysteresis, same as the Teach view
  const CLEAR = 0.01; // the hand never goes below a cube's centre height + this over the table

  const sub = (a, b) => ({ x: a.x - b.x, y: a.y - b.y, z: a.z - b.z });
  const len = (v) => Math.hypot(v.x, v.y, v.z);

  // MediaPipe world (x to the image right, y down, z away from the camera) for a person facing the camera
  // -> robot frame (x = robot's left, y up, z forward). The person's left is the image right, so x maps
  // straight across; moving a hand toward the camera moves the robot hand forward.
  // Full depth gain: shrinking one axis would bend the arm direction away from yours (smoothing handles the noise).
  const toRobotDelta = (d) => ({ x: d.x, y: -d.y, z: -d.z });

  function armGeometry(world, side) {
    const j = POSE[side], s = world[j.shoulder], e = world[j.elbow], w = world[j.wrist];
    if (!s || !e || !w) return null;
    return { shoulder: s, elbow: e, wrist: w, length: len(sub(e, s)) + len(sub(w, e)) };
  }

  // Works before Calibrate: a typical adult shoulder-to-wrist length, refined live while the arm is in view.
  const TYPICAL_ARM = 0.55; // m
  const defaultCalib = () => ({ left: { length: TYPICAL_ARM }, right: { length: TYPICAL_ARM } });
  const LENGTH_RATE = 0.05; // per tracked frame
  function refineLength(calib, world, side) {
    const g = armGeometry(world, side);
    if (!g || g.length < 0.2 || g.length > 0.9) return calib;
    const c = calib[side];
    return { ...calib, [side]: { ...c, length: c.length + LENGTH_RATE * (g.length - c.length) } };
  }

  // Calibration stores each arm's length (upper arm + forearm); any pose works as long as the arm is in view.
  function calibrate(world) {
    const out = {};
    for (const side of R().ARMS) {
      const g = armGeometry(world, side);
      if (!g || g.length < 0.2) throw new Error(`calibrate: the ${side} arm is not clearly visible`);
      out[side] = { length: g.length };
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

  // One arm's robot hand target: robot shoulder + your shoulder-to-wrist vector, scaled to the G1's arm.
  function retargetArm(world, calib, side) {
    const g = armGeometry(world, side), c = calib && calib[side];
    if (!g || !c) return null;
    const scale = ROBOT_ARM / Math.max(0.3, c.length);
    const d = toRobotDelta(sub(g.wrist, g.shoulder)), s = R().SHOULDER[side];
    return clampTarget(side, { x: s.x + d.x * scale, y: s.y + d.y * scale, z: s.z + d.z * scale });
  }

  // An arm is followed only while its shoulder, elbow and wrist are actually in view (image-landmark visibility).
  // Pose world landmarks still "guess" an arm that is out of frame; driving the robot from that guess makes it
  // do things you are not doing, so a hidden arm relaxes to the robot's rest pose instead.
  const MIN_VISIBILITY = 0.3; // MediaPipe's visibility for a wrist at the bottom of a laptop frame is often 0.3-0.6
  // Pose also reports high visibility for joints it places outside the picture (a body cut off at the chest),
  // so a joint only counts when it is inside the frame too.
  const FRAME_MARGIN = 0.02;
  const inFrame = (p) => p.x > FRAME_MARGIN && p.x < 1 - FRAME_MARGIN && p.y > FRAME_MARGIN && p.y < 1 - FRAME_MARGIN;
  function armVisible(image, side) {
    const j = POSE[side];
    return !!image && [j.shoulder, j.elbow, j.wrist].every((i) => image[i] && (image[i].visibility ?? 1) >= MIN_VISIBILITY && inFrame(image[i]));
  }

  // ---- hand-driven arm (close webcam: head, shoulders and hands in view, elbows often not) ----
  // Pinhole geometry from known sizes: shoulder width gives the shoulders' distance from the camera, the hand's
  // apparent size gives the hand's distance, and the image offset at each distance gives the rest of the 3D vector.
  const SHOULDER_WIDTH = 0.33; // m between MediaPipe's shoulder landmarks (a little inside the true shoulder width)
  const PALM = { length: 0.095, width: 0.075 }; // m: wrist -> middle knuckle, index knuckle -> pinky knuckle
  const FOCAL = 0.75; // focal length / image width, a typical ~67 degree laptop webcam

  const shouldersSeen = (image) => !!image && [11, 12].every((i) => image[i] && (image[i].visibility ?? 1) >= MIN_VISIBILITY && inFrame(image[i]));

  // Each detected hand belongs to the person's side of the body midline (unmirrored image: their left is image right).
  function assignHands(image, hands) {
    const out = { left: null, right: null };
    if (!image || !hands) return out;
    const mid = (image[11].x + image[12].x) / 2;
    for (const lm of hands) {
      const side = lm[0].x > mid ? 'left' : 'right';
      if (!out[side]) out[side] = lm;
    }
    return out;
  }

  // Hand landmarks + pose shoulders (normalised image coords) -> robot hand target. size = { w, h } in pixels.
  function handTarget(image, hand, side, size, calib) {
    if (!shouldersSeen(image) || !hand) return null;
    const px = (p) => ({ x: p.x * size.w, y: p.y * size.h }), d2 = (a, b) => Math.hypot(a.x - b.x, a.y - b.y);
    const f = FOCAL * size.w, c = { x: size.w / 2, y: size.h / 2 };
    const sL = px(image[11]), sR = px(image[12]), shoulderPx = d2(sL, sR);
    const palmPx = Math.max(d2(px(hand[0]), px(hand[9])) / PALM.length, d2(px(hand[5]), px(hand[17])) / PALM.width); // px per metre at the hand
    if (shoulderPx < 10 || palmPx < 1) return null;
    const ds = (f * SHOULDER_WIDTH) / shoulderPx, dh = f / palmPx; // camera -> shoulders, camera -> hand (m)
    const at = (p, depth) => ({ x: ((p.x - c.x) / f) * depth, y: ((p.y - c.y) / f) * depth, z: depth });
    const s = at(side === 'left' ? sL : sR, ds), h = at(px(hand[0]), dh);
    const scale = ROBOT_ARM / Math.max(0.3, (calib && calib[side] && calib[side].length) || TYPICAL_ARM);
    const v = toRobotDelta(sub(h, s)), rs = R().SHOULDER[side];
    return clampTarget(side, { x: rs.x + v.x * scale, y: rs.y + v.y * scale, z: rs.z + v.z * scale });
  }
  const restTarget = (side) => R().fk(side, R().homeQ(side)).ee;

  // ---- grab assist: a webcam operator cannot hit the 1.6 cm / 8 mm grasp window, so near a cube the hand is
  // guided onto it and closes by itself, the held cube is carried above the bin walls, and near its own bin it
  // is guided over the bin and let go. The operator only has to bring the hand roughly there.
  const ASSIST = { pick: 0.1, pickFull: 0.06, place: 0.12, placeFull: 0.08, settle: 0.02, hover: 0.07, closeXZ: 0.012, closeY: 0.006, releaseXZ: 0.015 }; // m
  const lerp = (a, b, w) => a + (b - a) * w;
  const xzDist = (a, b) => Math.hypot(a.x - b.x, a.z - b.z);
  const pull = (d, zone, full) => Math.min(1, Math.max(0, (zone - d) / (zone - full))); // 0 at the zone edge, 1 inside `full`

  // Commanded hand at most LEAD ahead of the real hand: webcam jitter would otherwise yank a held cube faster than
  // the capped grip force can follow (it slips out), or shove a cube while the fingers come down onto it.
  const LEAD = 0.02; // m
  function leash(target, ee) {
    const d = sub(target, ee), n = len(d);
    return n <= LEAD ? target : { x: ee.x + (d.x * LEAD) / n, y: ee.y + (d.y * LEAD) / n, z: ee.z + (d.z * LEAD) / n };
  }

  // user: the operator's target; ee: where the robot hand actually is. Returns { target, grip } for this arm.
  function assistArm(side, user, ee, world, closing = false) {
    const out = assistRaw(side, user, ee, world, closing);
    return { target: leash(out.target, ee), grip: out.grip };
  }
  function assistRaw(side, user, ee, world, closing) {
    const held = world.cubes.find((c) => c.heldBy === side);
    if (held) {
      const carryY = W().TABLE.top + W().BIN.height + W().CUBE + 0.03; // cube bottom clears the bin walls
      const bin = W().binFor(world, held.color), w = pull(xzDist(user, bin), ASSIST.place, ASSIST.placeFull);
      const target = { x: lerp(user.x, bin.x, w), y: Math.max(user.y, carryY), z: lerp(user.z, bin.z, w) };
      const over = w >= 1 && xzDist(ee, bin) < ASSIST.releaseXZ && ee.y < carryY + 0.05;
      return { target, grip: over ? 0 : 1 };
    }
    let cube = null, best = ASSIST.pick;
    for (const c of world.cubes) {
      // a cube that is falling or still settling (e.g. just let go over its bin) is not grabbed again
      if (c.heldBy || !c.resting || W().cubeInBin(world, c)) continue;
      const d = xzDist(user, c.pos);
      if (d < best && user.y < c.pos.y + 0.2) [cube, best] = [c, d];
    }
    if (!cube) return { target: user, grip: 0 };
    const w = pull(best, ASSIST.pick, ASSIST.pickFull), above = cube.pos.y + ASSIST.hover;
    // slide over the cube first, then come straight down onto it, so the palm does not shove it sideways
    const centred = xzDist(ee, cube.pos) < ASSIST.settle;
    const target = { x: lerp(user.x, cube.pos.x, w), y: w >= 1 && centred ? cube.pos.y : Math.max(user.y, lerp(user.y, above, w)), z: lerp(user.z, cube.pos.z, w) };
    const onCube = xzDist(ee, cube.pos) < ASSIST.closeXZ && Math.abs(ee.y - cube.pos.y) < ASSIST.closeY;
    const stillOn = closing && xzDist(ee, cube.pos) < ASSIST.settle; // fingers already closing: keep closing
    return { target, grip: onCube || stillOn ? 1 : 0 };
  }

  // ---- table control: the hand moves the robot hand over the table like a mouse ----
  // Left/right in the picture = left/right on the table; raising the hand = reaching farther across it. Both are
  // measured in shoulder widths, so they don't depend on how far you sit from the camera. Height is left to the
  // grab assist (it hovers, comes down onto a cube and lifts), because single-camera depth is too noisy to aim with.
  const TABLE_MAP = { x: 0.24, z0: 0.27, z: 0.2, maxX: 0.26, minZ: 0.12, maxZ: 0.45, hover: 0.87 };
  function tableTarget(image, hand, size) {
    if (!shouldersSeen(image) || !hand) return null;
    const px = (p) => ({ x: p.x * size.w, y: p.y * size.h });
    const sL = px(image[11]), sR = px(image[12]), sw = Math.hypot(sL.x - sR.x, sL.y - sR.y);
    if (sw < 10) return null;
    const mid = { x: (sL.x + sR.x) / 2, y: (sL.y + sR.y) / 2 }, palm = px(hand[9]);
    const u = (palm.x - mid.x) / sw, v = (mid.y - palm.y) / sw; // unmirrored image: image right = your left = robot +x
    const clampV = (a, lo, hi) => Math.min(hi, Math.max(lo, a));
    return { x: clampV(u * TABLE_MAP.x, -TABLE_MAP.maxX, TABLE_MAP.maxX), y: TABLE_MAP.hover, z: clampV(TABLE_MAP.z0 + v * TABLE_MAP.z, TABLE_MAP.minZ, TABLE_MAP.maxZ) };
  }

  // One table point drives one robot arm: the arm holding a cube keeps it, otherwise the arm nearer the point.
  // ee / closing: per-arm actual hand position and whether that hand is closing. Returns per-arm { target, grip }.
  function tableCommand(point, world, ee, closing, assist = true) {
    const held = world.cubes.find((c) => R().ARMS.includes(c.heldBy));
    const active = held ? held.heldBy : point ? R().nearestArm(point) : null;
    const out = {};
    for (const side of R().ARMS) {
      const user = side === active && point ? point : restTarget(side);
      out[side] = assist ? assistArm(side, user, ee[side], world, closing[side]) : { target: user, grip: 0 };
    }
    return { active, ...out };
  }

  // Whole-arm pose hint for the 7-joint G1 render: your upper-arm and forearm directions in the robot frame.
  function armHint(world, side) {
    const g = armGeometry(world, side);
    if (!g) return null;
    return { upper: toRobotDelta(sub(g.elbow, g.shoulder)), fore: toRobotDelta(sub(g.wrist, g.elbow)) };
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

  CR.teleop = { POSE, READY, REACH, ROBOT_ARM, calibrate, defaultCalib, refineLength, retargetArm, armHint, armVisible, restTarget, assignHands, handTarget, assistArm, ASSIST, tableTarget, tableCommand, TABLE_MAP, clampTarget, smooth, gripFrom, createTeleopPolicy, armGeometry };
  if (typeof module !== 'undefined') module.exports = CR;
})();
