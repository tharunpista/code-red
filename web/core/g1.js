// Unitree G1 kinematics from the vendored URDF (CR.G1_MODEL): forward kinematics for every link,
// a damped-least-squares arm IK (7 joints) that puts the 5-finger Inspire hand's grasp point on a world
// target (fingers forward-down, palm toward the cube), a fixed standing stance, and finger angles from a 0..1 grip.
// World frame: y up, robot faces +z, so URDF x (forward) -> world z, URDF y (robot's left) -> world x.
(function () {
  const CR = (globalThis.CR = globalThis.CR || {});

  const BASE_Z = -0.02; // pelvis origin along the facing direction (m)
  // Stance: slight knee bend, as G1 stands in its own demos; hip + knee + ankle pitch sum to 0 so feet are flat.
  const STANCE = { hip_pitch: -0.25, knee: 0.5, ankle_pitch: -0.25 };
  // Inspire hand base frame: fingers along -y (knuckles at y = -0.137), palm surface on the -x side (thumb side).
  const HAND_LINK = { left: 'L_hand_base_link', right: 'R_hand_base_link' };
  // cube centre in the grasp, sitting toward the pinky side of the palm so the lowest finger clears the table
  // at the finger roots, so the fingers curl around the cube's far face (a power grasp, not a palm press)
  const GRASP_IN_PALM = { left: [-0.05, -0.145, -0.016], right: [-0.05, -0.145, 0.016] };
  // grip = 1 targets (rad) for the 6 actuated joints; distal joints follow through URDF mimic multipliers
  const HAND_CLOSE = { thumb_proximal_yaw: 1.1, thumb_proximal_pitch: 0.45, index_proximal: 1.0, middle_proximal: 1.0, ring_proximal: 1.0, pinky_proximal: 1.0 };
  const THUMB_OPEN_YAW = 0.6; // thumb rests partly opposed, like the Inspire hand's ready pose
  const ARM_JOINTS = ['shoulder_pitch', 'shoulder_roll', 'shoulder_yaw', 'elbow', 'wrist_roll', 'wrist_pitch', 'wrist_yaw'];
  // Side grasp: fingers point forward along the table, tilted down only slightly, so the curled fingers
  // wrap the cube's side faces at its own height instead of stabbing down into the tabletop.
  const PALM_ROLL = 1.0; // downward share of the palm-normal goal (0 = palm vertical)
  const FINGER_TILT = 0.12; // downward component of the finger direction (rise over run)
  // G1 elbow: 0 = forearm at 90 deg to the upper arm, + straightens (~1.57 = straight), - flexes further
  const ELBOW_MAX = 1.35, ELBOW_REST = 0.2; // IK stops short of a locked-straight arm; rest = slightly open bend
  const MAX_STEP = 0.15, DAMPING = 4e-4; // rad per iteration; DLS lambda^2
  const ATTEMPTS = [[0.1, 0.04], [0.1, 0.01], [0.04, 0.003], [0.01, 0], [0.002, 0]]; // [finger-direction, posture] weights
  const FD = 1e-5; // secondary-task weights; finite-difference step (rad)

  // ---- 4x4 row-major matrices ----
  const mul = (a, b) => {
    const o = new Array(16);
    for (let r = 0; r < 4; r++) for (let c = 0; c < 4; c++) o[r * 4 + c] = a[r * 4] * b[c] + a[r * 4 + 1] * b[4 + c] + a[r * 4 + 2] * b[8 + c] + a[r * 4 + 3] * b[12 + c];
    return o;
  };
  function originMat([x, y, z], [r, p, w]) {
    const cr = Math.cos(r), sr = Math.sin(r), cp = Math.cos(p), sp = Math.sin(p), cw = Math.cos(w), sw = Math.sin(w);
    // URDF rpy: R = Rz(yaw) * Ry(pitch) * Rx(roll)
    return [cw * cp, cw * sp * sr - sw * cr, cw * sp * cr + sw * sr, x, sw * cp, sw * sp * sr + cw * cr, sw * sp * cr - cw * sr, y, -sp, cp * sr, cp * cr, z, 0, 0, 0, 1];
  }
  function axisMat([x, y, z], q) {
    const c = Math.cos(q), s = Math.sin(q), t = 1 - c;
    return [t * x * x + c, t * x * y - s * z, t * x * z + s * y, 0, t * x * y + s * z, t * y * y + c, t * y * z - s * x, 0, t * x * z - s * y, t * y * z + s * x, t * z * z + c, 0, 0, 0, 0, 1];
  }
  const apply = (m, [x, y, z]) => [m[0] * x + m[1] * y + m[2] * z + m[3], m[4] * x + m[5] * y + m[6] * z + m[7], m[8] * x + m[9] * y + m[10] * z + m[11]];

  let cache = null;
  function model() {
    if (cache) return cache;
    const M = CR.G1_MODEL;
    if (!M) throw new Error('G1 model not loaded (assets/g1/g1-model.js)');
    const byName = {}, children = {};
    for (const j of M.urdf.joints) {
      byName[j.name] = j;
      (children[j.parent] = children[j.parent] || []).push(j);
      j.origin = originMat(j.xyz, j.rpy);
    }
    for (const l of Object.values(M.urdf.links)) if (l) l.origin = originMat(l.xyz, l.rpy);
    cache = { M, byName, children, pelvisY: 0 };
    cache.pelvisY = standHeight(cache);
    return cache;
  }

  function stanceQ() {
    const q = {};
    for (const side of ['left', 'right']) for (const [k, v] of Object.entries(STANCE)) q[`${side}_${k}_joint`] = v;
    return q;
  }

  // World transform of every link for joint angles q (missing joints = 0).
  function fk(q, pelvisY) {
    const m = model();
    const base = [0, 1, 0, 0, 0, 0, 1, pelvisY === undefined ? m.pelvisY : pelvisY, 1, 0, 0, BASE_Z, 0, 0, 0, 1];
    const out = { pelvis: base };
    const walk = (link) => {
      for (const j of m.children[link] || []) {
        let t = mul(out[link], j.origin);
        if (j.type !== 'fixed') t = mul(t, axisMat(j.axis, j.mimic ? (q[j.mimic] || 0) * j.mimicK : q[j.name] || 0));
        out[j.child] = t;
        walk(j.child);
      }
    };
    walk('pelvis');
    return out;
  }

  // Pelvis height that puts the lowest sole vertex on the floor (y = 0) in the stance pose.
  function standHeight(m) {
    const T = fk(stanceQ(), 0), mesh = m.M.meshes.left_ankle_roll_link, link = m.M.urdf.links.left_ankle_roll_link;
    const bytes = typeof Buffer !== 'undefined' ? Buffer.from(mesh.p, 'base64') : Uint8Array.from(atob(mesh.p), (ch) => ch.charCodeAt(0));
    const p = new Int16Array(bytes.buffer, bytes.byteOffset, bytes.length / 2), L = mul(T.left_ankle_roll_link, link.origin);
    let min = Infinity;
    for (let i = 0; i < p.length; i += 3) min = Math.min(min, apply(L, [p[i] * m.M.unit, p[i + 1] * m.M.unit, p[i + 2] * m.M.unit])[1]);
    return -min;
  }

  const armNames = (side) => ARM_JOINTS.map((n) => `${side}_${n}_joint`);
  const graspPoint = (side, T) => apply(T[HAND_LINK[side]], GRASP_IN_PALM[side]);
  const fingerDir = (side, T) => { const t = T[HAND_LINK[side]]; return [-t[1], -t[5], -t[9]]; }; // base -y axis
  const palmNormal = (side, T) => { const t = T[HAND_LINK[side]]; return [-t[0], -t[4], -t[8]]; }; // base -x axis

  function shoulder(side) {
    const t = fk(stanceQ())[`${side}_shoulder_pitch_link`];
    return { x: t[3], y: t[7], z: t[11] };
  }

  // Arm IK: weighted damped least squares on all 7 joints. Rows: grasp point -> target (metres), finger axis ->
  // fingerGoal direction, and posture (shoulder roll/yaw neutral, elbow near rest). The soft rows are relaxed in
  // ATTEMPTS order only when they would cost reach, so the grasp point always wins.
  // hint (optional, teleop): { upper, fore } unit directions of the operator's upper arm and forearm in the world
  // frame. The elbow is then pulled onto the upper-arm line and the fingers along the forearm, posture rows off.
  function solveArm(side, target, qInit, iters = 40, tol = 2e-3, hint = null) {
    let best = null;
    for (const [wDir, wPose] of ATTEMPTS) {
      const r = solveWeighted(side, target, qInit, iters, wDir, hint ? 0 : wPose, hint);
      if (!best || r.err < best.err) best = r;
      if (best.err < tol) break;
    }
    return best;
  }

  function solveWeighted(side, target, qInit, iters, wDir, wPose, hint) {
    const names = armNames(side), seed = Object.fromEntries(names.map((n) => [n, /elbow/.test(n) ? ELBOW_REST : 0]));
    const q = { ...stanceQ(), ...seed, ...(qInit || {}) };
    const tgt = [target.x, target.y, target.z], fx = hint ? norm([hint.fore.x, hint.fore.y, hint.fore.z]) : fingerGoal(side, tgt);
    const elbowGoal = hint && upperArmGoal(side, hint.upper), wElbow = 5 * wDir;
    const [roll, yaw, elbow] = ['shoulder_roll', 'shoulder_yaw', 'elbow'].map((n) => `${side}_${n}_joint`);
    const rows = () => {
      const T = armFk(side, q), g = graspPoint(side, T), f = fingerDir(side, T), p = palmNormal(side, T);
      // palm faces inboard (toward the body midline) so the fingers wrap the cube from the outside
      const sx = -Math.sign(CR.robot ? CR.robot.SHOULDER[side].x : side === 'left' ? 1 : -1), ir = Math.hypot(1, PALM_ROLL);
      const inward = [sx / ir, -PALM_ROLL / ir, 0]; // palm faces inboard and partly down, so the finger row lies flatter
      const rows = [tgt[0] - g[0], tgt[1] - g[1], tgt[2] - g[2], wDir * (fx[0] - f[0]), wDir * (fx[1] - f[1]), wDir * (fx[2] - f[2]), wDir * (inward[0] - p[0]), wDir * (inward[1] - p[1]), wDir * (inward[2] - p[2]), -wPose * q[roll], -wPose * q[yaw], wPose * (ELBOW_REST - q[elbow])];
      if (elbowGoal) { const e = elbowPos(side, q); rows.push(wElbow * (elbowGoal[0] - e[0]), wElbow * (elbowGoal[1] - e[1]), wElbow * (elbowGoal[2] - e[2])); }
      return rows;
    };
    dls(names, q, iters, rows);
    const g = graspPoint(side, armFk(side, q));
    return { q, err: Math.hypot(tgt[0] - g[0], tgt[1] - g[1], tgt[2] - g[2]) };
  }

  // Fast path for IK: torso is fixed, so only the 7 arm joints + palm need multiplying (same result as fk()).
  const armChains = {};
  function armFk(side, q) {
    let c = armChains[side];
    if (!c) {
      const m = model(), joints = [...armNames(side), `${side === 'left' ? 'L' : 'R'}_base_link_joint`].map((n) => m.byName[n]);
      c = armChains[side] = { torso: fk(stanceQ())[joints[0].parent], joints };
    }
    let t = c.torso;
    for (const j of c.joints) t = j.type === 'fixed' ? mul(t, j.origin) : mul(mul(t, j.origin), axisMat(j.axis, q[j.name] || 0));
    return { [HAND_LINK[side]]: t };
  }

  // Elbow position from the arm chain up to the elbow joint; the goal sits on the operator's upper-arm line at the
  // G1's own upper-arm length from its shoulder.
  function elbowPos(side, q) {
    armFk(side, q); // builds the cached chain
    const c = armChains[side];
    let t = c.torso;
    for (const j of c.joints) { t = mul(mul(t, j.origin), axisMat(j.axis, q[j.name] || 0)); if (/elbow/.test(j.name)) break; }
    return [t[3], t[7], t[11]];
  }
  const UPPER_LEN = {};
  function upperArmGoal(side, dir) {
    const s = SHOULDER_CACHE[side] || (SHOULDER_CACHE[side] = shoulder(side));
    const L = UPPER_LEN[side] || (UPPER_LEN[side] = (() => { const e = elbowPos(side, stanceQ()); return Math.hypot(e[0] - s.x, e[1] - s.y, e[2] - s.z); })());
    const d = norm([dir.x, dir.y, dir.z]);
    return [s.x + d[0] * L, s.y + d[1] * L, s.z + d[2] * L];
  }

  // Fingers point horizontally away from the shoulder (toward the target), tilted slightly down.
  function fingerGoal(side, tgt) {
    const s = SHOULDER_CACHE[side] || (SHOULDER_CACHE[side] = shoulder(side));
    const flat = norm([tgt[0] - s.x, 0, tgt[2] - s.z]);
    return norm([flat[0], -FINGER_TILT, flat[2]]);
  }
  const norm = (v) => { const n = Math.hypot(...v); return v.map((x) => x / n); };
  const SHOULDER_CACHE = {};


  // Damped least squares on joints `names` (mutates q) for the residual rows returned by `rows()`.
  function dls(names, q, iters, rows) {
    // never let the IK lock the elbow straight (singular, and it looks robotic)
    const lim = names.map((n) => { const j = model().byName[n]; return /elbow/.test(n) ? { lower: j.lower, upper: ELBOW_MAX } : j; });
    let r = rows();
    for (let it = 0, moved = Infinity; it < iters && moved > 1e-5; it++) {
      const cols = names.map((n) => { const keep = q[n]; q[n] = keep + FD; const r2 = rows(); q[n] = keep; return r.map((v, k) => (v - r2[k]) / FD); });
      const J = r.map((_, k) => cols.map((c) => c[k]));
      const dq = clampStep(matVec(dampedPinv(J, DAMPING), r), MAX_STEP);
      moved = Math.max(...dq.map(Math.abs));
      names.forEach((n, j) => { q[n] = Math.min(lim[j].upper, Math.max(lim[j].lower, q[n] + dq[j])); });
      r = rows();
    }
  }

  // small steps keep DLS on one solution branch
  const clampStep = (dq, max) => { const m = Math.max(...dq.map(Math.abs)); return m > max ? dq.map((v) => (v * max) / m) : dq; };
  const matVec = (M, v) => M.map((row) => row.reduce((s, a, k) => s + a * v[k], 0));
  // J^T (J J^T + lambda^2 I)^-1 for a rows x 7 Jacobian
  function dampedPinv(J, damping) {
    const A = J.map((ra) => J.map((rb) => ra.reduce((s, v, k) => s + v * rb[k], 0)));
    A.forEach((row, i) => (row[i] += damping));
    const inv = J.map((_, c) => solveLinear(A, J.map((__, r) => (r === c ? 1 : 0))));
    return J[0].map((_, j) => J.map((__, c) => J.reduce((s, row, r) => s + row[j] * inv[c][r], 0)));
  }

  function solveLinear(A, b) {
    const n = b.length, M = A.map((row, i) => [...row, b[i]]);
    for (let c = 0; c < n; c++) {
      let p = c;
      for (let r = c + 1; r < n; r++) if (Math.abs(M[r][c]) > Math.abs(M[p][c])) p = r;
      [M[c], M[p]] = [M[p], M[c]];
      for (let r = 0; r < n; r++) {
        if (r === c) continue;
        const f = M[r][c] / M[c][c];
        for (let k = c; k <= n; k++) M[r][k] -= f * M[c][k];
      }
    }
    return M.map((row, i) => row[n] / row[i]);
  }

  // Inspire finger angles for a 0..1 grip (actuated joints only; mimic joints follow in fk()).
  function handQ(side, grip) {
    const q = {}, P = side === 'left' ? 'L' : 'R';
    for (const [k, close] of Object.entries(HAND_CLOSE)) {
      const j = model().byName[`${P}_${k}_joint`], open = k === 'thumb_proximal_yaw' ? THUMB_OPEN_YAW : 0;
      q[j.name] = Math.min(j.upper, Math.max(j.lower, open + grip * (close - open)));
    }
    return q;
  }

  // Finger chains (links from palm outward); the last link's tip is extrapolated by its own joint offset.
  const FINGERS = { thumb: ['thumb_proximal_base', 'thumb_proximal', 'thumb_intermediate', 'thumb_distal'], index: ['index_proximal', 'index_intermediate'], middle: ['middle_proximal', 'middle_intermediate'], ring: ['ring_proximal', 'ring_intermediate'], pinky: ['pinky_proximal', 'pinky_intermediate'] };
  const FINGER_DRIVE = { thumb: ['thumb_proximal_yaw', 'thumb_proximal_pitch'], index: ['index_proximal'], middle: ['middle_proximal'], ring: ['ring_proximal'], pinky: ['pinky_proximal'] };
  const CONTACT_SKIN = 0.002; // fingertip pad thickness (m)

  function fingerPoints(P, chain, T) {
    const pts = chain.map((l) => apply(T[`${P}_${l}`], [0, 0, 0]));
    const last = model().byName[`${P}_${chain[chain.length - 1]}_joint`];
    pts.push(apply(T[`${P}_${chain[chain.length - 1]}`], last.xyz));
    return pts;
  }

  // Inspire finger angles that curl toward `grip` but stop where each finger meets the held cube
  // (cube: {pos, rot, half}); bisects all five fingers together, one FK per iteration.
  function graspHand(side, q, grip, cube) {
    const P = side === 'left' ? 'L' : 'R', open = handQ(side, 0), shut = handQ(side, grip);
    const lo = {}, hi = {}, h = cube.half + CONTACT_SKIN, r = cube.rot;
    for (const f of Object.keys(FINGERS)) [lo[f], hi[f]] = [0, 1];
    const blend = (s) => {
      const out = {};
      for (const [f, js] of Object.entries(FINGER_DRIVE)) for (const j of js) { const n = `${P}_${j}_joint`; out[n] = open[n] + s[f] * (shut[n] - open[n]); }
      return out;
    };
    const inCube = (p) => {
      const d = [p[0] - cube.pos.x, p[1] - cube.pos.y, p[2] - cube.pos.z], u = [-r.x, -r.y, -r.z];
      const t = cross(u, d).map((v) => 2 * v), l = d.map((v, k) => v + r.w * t[k] + cross(u, t)[k]);
      return l.every((v) => Math.abs(v) < h);
    };
    for (let it = 0; it < 7; it++) {
      const mid = {};
      for (const f of Object.keys(FINGERS)) mid[f] = (lo[f] + hi[f]) / 2;
      const T = fk({ ...q, ...blend(mid) });
      for (const [f, chain] of Object.entries(FINGERS)) {
        if (fingerPoints(P, chain, T).some(inCube)) hi[f] = mid[f]; else lo[f] = mid[f];
      }
    }
    return blend(lo);
  }
  const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];

  CR.g1 = { STANCE, GRASP_IN_PALM, model, stanceQ, fk, solveArm, handQ, graspHand, shoulder, graspPoint, armNames, apply };
  if (typeof module !== 'undefined') module.exports = CR;
})();
