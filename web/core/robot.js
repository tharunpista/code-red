// CODE RED robot: fixed-base Unitree G1 upper body, abstracted for control as two 3-DOF arms
// (shoulder yaw, shoulder pitch, elbow) to the Dex3 grasp point, with analytic IK, joint/velocity limits
// and the 43-D action layout. core/g1.js renders the real 7-DoF G1 arm onto the same grasp point.
// The robot faces +z, so its left arm is at +x.
(function () {
  const CR = (globalThis.CR = globalThis.CR || {});

  const L1 = 0.25; // shoulder to elbow (m), control abstraction
  const L2 = 0.3; // elbow to grasp point (m)
  // G1 shoulder_pitch joint centres in the standing stance (checked against core/g1.js in test/g1.test.js).
  const SHOULDER = { left: { x: 0.1002, y: 1.0643, z: -0.02 }, right: { x: -0.1002, y: 1.0643, z: -0.02 } };
  const LIMITS = { yaw: [-1.6, 1.6], pitch: [-2.4, 1.6], elbow: [0, 2.8] };
  const MAX_JOINT_VEL = 2.2; // rad/s
  const MAX_GRIP_VEL = 5; // fraction/s
  const MAX_JOINT_ACC = 100; // rad/s^2: a G1 arm reaches full speed in ~55 ms
  const MAX_GRIP_ACC = 120; // fraction/s^2
  const SERVO_W = 120, GRIP_W = 100; // rad/s: critically damped PD natural frequency (Kp = w^2, Kd = 2w)
  const SERVO_H = 1 / 240; // s: servo integration step (w*h = 0.33, inside the stable range)
  const REST_EPS = 1e-7; // encoder resolution: an axis this close to its target and stopped is exactly there
  const JOINT_RANGES = [LIMITS.yaw, LIMITS.pitch, LIMITS.elbow]; // q order: yaw, pitch, elbow
  const ARMS = ['left', 'right'];

  // G1 43-DoF action vector: legs 12, waist 3, arms 7+7, dexterous hands 7+7.
  // Arm order inside each 7-block: sh_pitch, sh_roll, sh_yaw, elbow, wr_roll, wr_pitch, wr_yaw.
  const LAYOUT = {
    legs: [0, 12], waist: [12, 15], left_arm: [15, 22], right_arm: [22, 29], left_hand: [29, 36], right_hand: [36, 43],
  };
  const ACTION_DIM = 43;
  const ARM_SLOT = { pitch: 0, yaw: 2, elbow: 3 };

  const clamp = (v, [lo, hi]) => Math.min(hi, Math.max(lo, v));

  function fk(arm, q) {
    const s = SHOULDER[arm];
    const [yaw, pitch, elbow] = q;
    const fx = Math.sin(yaw), fz = Math.cos(yaw);
    const er = L1 * Math.cos(pitch), ey = L1 * Math.sin(pitch);
    const hr = er + L2 * Math.cos(pitch + elbow), hy = ey + L2 * Math.sin(pitch + elbow);
    return {
      shoulder: { ...s },
      elbow: { x: s.x + fx * er, y: s.y + ey, z: s.z + fz * er },
      ee: { x: s.x + fx * hr, y: s.y + hy, z: s.z + fz * hr },
    };
  }

  // Elbow-down analytic IK (humanoid posture: elbow below the shoulder-hand line). Out-of-reach targets are projected onto the workspace and flagged.
  function ik(arm, target) {
    const s = SHOULDER[arm];
    const dx = target.x - s.x, dy = target.y - s.y, dz = target.z - s.z;
    const r = Math.hypot(dx, dz);
    const raw = Math.hypot(r, dy);
    const d = Math.min(L1 + L2 - 1e-4, Math.max(Math.abs(L1 - L2) + 1e-4, raw));
    const c = (d * d - L1 * L1 - L2 * L2) / (2 * L1 * L2);
    const elbow = Math.acos(Math.min(1, Math.max(-1, c)));
    const scale = raw > 1e-9 ? d / raw : 1;
    const pitch = Math.atan2(dy * scale, r * scale) - Math.atan2(L2 * Math.sin(elbow), L1 + L2 * Math.cos(elbow));
    const yaw = r > 1e-6 ? Math.atan2(dx, dz) : 0;
    const q = [clamp(yaw, LIMITS.yaw), clamp(pitch, LIMITS.pitch), clamp(elbow, LIMITS.elbow)];
    const ee = fk(arm, q).ee;
    const err = Math.hypot(ee.x - target.x, ee.y - target.y, ee.z - target.z);
    return { q, err, reachable: err < 1e-3 };
  }

  const HOME_OFFSET = { x: 0.05, y: -0.26, z: 0.07 }; // idle hands rest low by the waist, in front of the table edge (not held up in the air)
  function homeQ(arm) {
    const s = SHOULDER[arm], out = Math.sign(s.x);
    return ik(arm, { x: s.x + out * HOME_OFFSET.x, y: s.y + HOME_OFFSET.y, z: s.z + HOME_OFFSET.z }).q;
  }

  function makeRobot() {
    return {
      q: { left: homeQ('left'), right: homeQ('right') },
      target: { left: homeQ('left'), right: homeQ('right') },
      qd: { left: [0, 0, 0], right: [0, 0, 0] },
      grip: { left: 0, right: 0 },
      gripVel: { left: 0, right: 0 },
      gripTarget: { left: 0, right: 0 },
    };
  }

  const toward = (v, goal, maxStep) => v + Math.max(-maxStep, Math.min(maxStep, goal - v));
  const capAbs = (v, m) => Math.max(-m, Math.min(m, v));
  const JOINT_SERVO = { w: SERVO_W, vel: MAX_JOINT_VEL, acc: MAX_JOINT_ACC };
  const JOINT_LIMS = JOINT_RANGES.map((range) => ({ ...JOINT_SERVO, range }));
  const GRIP_SERVO = { w: GRIP_W, vel: MAX_GRIP_VEL, acc: MAX_GRIP_ACC, range: [0, 1] };

  // One PD servo axis: acc = w^2 (target - q) - 2w qd, clamped to lim.acc, qd clamped to lim.vel, semi-implicit
  // Euler in steps of at most SERVO_H. lim.range is a hard stop. Used by the plant and by every planner's rollout.
  function servoStep(q, qd, target, dt, lim) {
    if (Math.abs(target - q) < REST_EPS && Math.abs(qd) < REST_EPS) return { q: target, qd: 0 };
    const n = Math.max(1, Math.ceil(dt / SERVO_H - 1e-9)), h = dt / n;
    for (let i = 0; i < n; i++) {
      qd = capAbs(qd + capAbs(lim.w * lim.w * (target - q) - 2 * lim.w * qd, lim.acc) * h, lim.vel);
      q += qd * h;
      if (lim.range && (q < lim.range[0] || q > lim.range[1])) { q = clamp(q, lim.range); qd = 0; }
    }
    return { q, qd };
  }

  // Advance one arm of a {q, qd, grip, gripVel} state (the robot or a planner's imagined copy) toward goals.
  function servoArm(state, arm, goalQ, goalGrip, dt) {
    const next = state.q[arm].map((v, i) => servoStep(v, state.qd[arm][i], goalQ[i], dt, JOINT_LIMS[i]));
    state.q[arm] = next.map((s) => s.q);
    state.qd[arm] = next.map((s) => s.qd);
    const g = servoStep(state.grip[arm], state.gripVel[arm], goalGrip, dt, GRIP_SERVO);
    state.grip[arm] = g.q;
    state.gripVel[arm] = g.qd;
  }

  function stepRobot(robot, dt) {
    for (const arm of ARMS) servoArm(robot, arm, robot.target[arm], robot.gripTarget[arm], dt);
  }

  // Pack per-arm joint targets + gripper closure into the 43-D vector. Unused DoF stay at 0 (home).
  function toAction43(q, grip) {
    const a = new Array(ACTION_DIM).fill(0);
    for (const arm of ARMS) {
      const base = LAYOUT[arm + '_arm'][0];
      a[base + ARM_SLOT.yaw] = q[arm][0];
      a[base + ARM_SLOT.pitch] = q[arm][1];
      a[base + ARM_SLOT.elbow] = q[arm][2];
      const [h0, h1] = LAYOUT[arm + '_hand'];
      for (let i = h0; i < h1; i++) a[i] = grip[arm];
    }
    return a;
  }

  function fromAction43(a) {
    const q = {}, grip = {};
    for (const arm of ARMS) {
      const base = LAYOUT[arm + '_arm'][0];
      q[arm] = [a[base + ARM_SLOT.yaw], a[base + ARM_SLOT.pitch], a[base + ARM_SLOT.elbow]];
      const [h0, h1] = LAYOUT[arm + '_hand'];
      let sum = 0;
      for (let i = h0; i < h1; i++) sum += a[i];
      grip[arm] = Math.min(1, Math.max(0, sum / (h1 - h0)));
    }
    return { q, grip };
  }

  // Indices the mock policy actually drives (arms' 3 joints + hand blocks).
  function activeDims() {
    const dims = [];
    for (const arm of ARMS) {
      const base = LAYOUT[arm + '_arm'][0];
      dims.push(base + ARM_SLOT.pitch, base + ARM_SLOT.yaw, base + ARM_SLOT.elbow);
      const [h0, h1] = LAYOUT[arm + '_hand'];
      for (let i = h0; i < h1; i++) dims.push(i);
    }
    return dims;
  }

  // The hand nearer the cube does the pick (both G1 arms reach every bin, so the far bin is never a reason to switch).
  const nearestArm = (p) => ARMS.reduce((best, arm) => (Math.hypot(p.x - SHOULDER[arm].x, p.z - SHOULDER[arm].z) < Math.hypot(p.x - SHOULDER[best].x, p.z - SHOULDER[best].z) ? arm : best));

  CR.robot = {
    nearestArm, L1, L2, SHOULDER, LIMITS, LAYOUT, ACTION_DIM, ARMS, MAX_JOINT_VEL, MAX_GRIP_VEL, MAX_JOINT_ACC, MAX_GRIP_ACC,
    fk, ik, homeQ, makeRobot, stepRobot, servoStep, servoArm, JOINT_SERVO, GRIP_SERVO, toward, toAction43, fromAction43, activeDims,
  };
  if (typeof module !== 'undefined') module.exports = CR;
})();
