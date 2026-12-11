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
      grip: { left: 0, right: 0 },
      gripTarget: { left: 0, right: 0 },
    };
  }

  const toward = (v, goal, maxStep) => v + Math.max(-maxStep, Math.min(maxStep, goal - v));

  // Move joints toward targets under velocity limits (a stand-in for the PD joint controller).
  function stepRobot(robot, dt) {
    for (const arm of ARMS) {
      robot.q[arm] = robot.q[arm].map((v, i) => toward(v, robot.target[arm][i], MAX_JOINT_VEL * dt));
      robot.grip[arm] = toward(robot.grip[arm], robot.gripTarget[arm], MAX_GRIP_VEL * dt);
    }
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

  CR.robot = {
    L1, L2, SHOULDER, LIMITS, LAYOUT, ACTION_DIM, ARMS, MAX_JOINT_VEL, MAX_GRIP_VEL,
    fk, ik, homeQ, makeRobot, stepRobot, toward, toAction43, fromAction43, activeDims,
  };
  if (typeof module !== 'undefined') module.exports = CR;
})();
