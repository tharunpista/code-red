// Rigid-body physics for the cubes. Each cube is a 6-DoF body (position, velocity, orientation, spin)
// under gravity, with sequential-impulse contacts (Coulomb friction, restitution, accumulated impulses)
// against the floor, the table, every bin wall and floor, and the other cubes. A uniform cube's inertia is
// the same about every axis, so the solver needs no inertia tensor. A cube held by the user is kinematic; a cube
// held by a robot hand is a dynamic body on a friction-limited spring (core/physics-grasp.js), and each hand also
// has a kinematic palm collider that pushes free cubes. Calm cubes go to sleep until something hits them.
// Classic script: globalThis.CR in the browser, module.exports in Node. Deterministic: plain float maths.
(function () {
  const CR = (globalThis.CR = globalThis.CR || {});

  const SUBSTEPS = 8, ITERS = 6; // 480 Hz contact steps: a 1.4 m/s cube moves 3 mm, under half a bin wall
  const MASS = 0.08; // kg, a 5 cm hardwood block
  const FRICTION = 0.5, RESTITUTION = 0.3, BOUNCE_MIN = 0.25; // impacts slower than BOUNCE_MIN (m/s) don't bounce
  const SLOP = 0.0005, PUSH = 0.5, MAX_PUSH = 0.25; // allowed overlap (m); Baumgarte fraction and cap (m/s)
  const DAMP_LIN = 0.05, DAMP_ANG = 0.3; // per second (air drag and contact rolling losses)
  const SLEEP_V = 0.02, SLEEP_W = 0.25, SLEEP_STEPS = 15; // calm for 0.25 s at 60 Hz -> resting
  const EDGE_STEP = 0.01; // spacing of sample points along static top edges (m)
  const HAND_WAKE = 0.003; // m: a sleeping (flat, so at most half*sqrt2 wide) cube wakes once a palm is this close to touching it
  const REACH = 1.75; // broadphase margin, in cube half-sizes (covers the half-diagonal, sqrt(3))

  const add = (a, b) => [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
  const sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
  const scale = (a, k) => [a[0] * k, a[1] * k, a[2] * k];
  const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
  const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
  const len = (a) => Math.hypot(a[0], a[1], a[2]);
  const unit = (k, s) => { const v = [0, 0, 0]; v[k] = s; return v; };

  function rotate(q, v) {
    const u = [q.x, q.y, q.z], t = scale(cross(u, v), 2);
    return add(add(v, scale(t, q.w)), cross(u, t));
  }
  const unrotate = (q, v) => rotate({ x: -q.x, y: -q.y, z: -q.z, w: q.w }, v);

  // 8 corners + 12 edge midpoints of a cube with half-size h, in its own frame
  function cubeSamples(h) {
    const out = [];
    for (const x of [-h, 0, h]) for (const y of [-h, 0, h]) for (const z of [-h, 0, h]) {
      if ((x === 0) + (y === 0) + (z === 0) <= 1) out.push([x, y, z]);
    }
    return out;
  }

  // Static box plus sample points along its top edges (so a cube can land on a thin bin rim).
  function boxWithEdges(c, h) {
    const pts = [], top = c[1] + h[1];
    for (const s of [-1, 1]) for (let z = -h[2]; z <= h[2] + 1e-9; z += EDGE_STEP) pts.push([c[0] + s * h[0], top, c[2] + z]);
    for (const s of [-1, 1]) for (let x = -h[0]; x <= h[0] + 1e-9; x += EDGE_STEP) pts.push([c[0] + x, top, c[2] + s * h[2]]);
    return { c, h, edges: pts };
  }

  // Static scene as axis-aligned boxes: floor, table top, and each bin's floor and four walls.
  function statics(world) {
    if (world.statics) return world.statics;
    const W = CR.world, T = W.TABLE, B = W.BIN, outer = B.inner + B.wall;
    const boxes = [{ c: [0, -0.5, 0], h: [5, 0.5, 5], edges: [] }];
    boxes.push(boxWithEdges([(T.minX + T.maxX) / 2, T.top - 0.02, (T.minZ + T.maxZ) / 2], [(T.maxX - T.minX) / 2, 0.02, (T.maxZ - T.minZ) / 2]));
    for (const bin of world.bins) {
      const y = T.top + B.height / 2, off = B.inner + B.wall / 2;
      boxes.push(boxWithEdges([bin.x, T.top + B.floor / 2, bin.z], [outer, B.floor / 2, outer]));
      for (const s of [-1, 1]) {
        boxes.push(boxWithEdges([bin.x + s * off, y, bin.z], [B.wall / 2, B.height / 2, outer]));
        boxes.push(boxWithEdges([bin.x, y, bin.z + s * off], [outer, B.height / 2, B.wall / 2]));
      }
    }
    return (world.statics = boxes);
  }

  // Overlap of local point l with a box of half-sizes h: the shallowest face {pen, axis, sign}, or null.
  function inside(l, h) {
    let best = null;
    for (let k = 0; k < 3; k++) {
      const pen = h[k] - Math.abs(l[k]);
      if (pen <= 0) return null;
      if (!best || pen < best.pen) best = { pen, axis: k, sign: l[k] >= 0 ? 1 : -1 };
    }
    return best;
  }

  const kinematic = (c) => !!c.heldBy && !c.grip; // user-held; a gripped cube is dynamic
  const body = (c) => ({ c, x: [c.pos.x, c.pos.y, c.pos.z], dyn: !kinematic(c) && !c.resting });
  const invMass = (b) => (b && b.dyn ? 1 / MASS : 0);
  const invInertia = (b, half) => (b && b.dyn ? 6 / (MASS * 4 * half * half) : 0); // I = m s^2 / 6
  const velAt = (b, r) => (b ? add(b.c.vel, kinematic(b.c) ? [0, 0, 0] : cross(b.c.spin, r)) : [0, 0, 0]);
  const within = (p, x, d) => { const dx = p[0] - x[0], dy = p[1] - x[1], dz = p[2] - x[2]; return dx * dx + dy * dy + dz * dz < d * d; };
  const near = (p, x, d) => Math.abs(p[0] - x[0]) < d && Math.abs(p[1] - x[1]) < d && Math.abs(p[2] - x[2]) < d;

  function cubeVsStatic(a, box, half, samples, out) {
    for (let k = 0; k < 3; k++) if (Math.abs(a.x[k] - box.c[k]) > box.h[k] + half * REACH) return;
    for (const s of samples) {
      const p = add(a.x, rotate(a.c.rot, s)), hit = inside(sub(p, box.c), box.h);
      if (hit) out.push({ a, b: null, p, n: unit(hit.axis, hit.sign), pen: hit.pen, kv: box.v });
    }
    for (const edge of box.edges) {
      const p = box.rel ? add(box.c, edge) : edge; // a moving box keeps its sample points relative to its centre
      if (!near(p, a.x, half * REACH)) continue;
      const hit = inside(unrotate(a.c.rot, sub(p, a.x)), [half, half, half]);
      if (hit) out.push({ a, b: null, p, n: scale(rotate(a.c.rot, unit(hit.axis, hit.sign)), -1), pen: hit.pen, kv: box.v });
    }
  }

  // Points of `a` inside cube `b` push `a` out along b's face normal (and `b` back, if it is dynamic).
  function cubeVsCube(a, b, half, samples, out) {
    if (!within(a.x, b.x, half * 2 * REACH)) return;
    for (const s of samples) {
      const p = add(a.x, rotate(a.c.rot, s)), hit = inside(unrotate(b.c.rot, sub(p, b.x)), [half, half, half]);
      if (hit) out.push({ a, b, p, n: rotate(b.c.rot, unit(hit.axis, hit.sign)), pen: hit.pen });
    }
  }

  function prepare(ct, half, dt) {
    const { a, b, p, n } = ct;
    ct.ra = sub(p, a.x);
    ct.rb = b ? sub(p, b.x) : [0, 0, 0];
    ct.ia = [invMass(a), invInertia(a, half)];
    ct.ib = [invMass(b), invInertia(b, half)];
    ct.kv = ct.kv || [0, 0, 0]; // velocity of a moving kinematic box (a hand); static boxes have none
    const vn = dot(relVel(ct), n);
    const bounce = vn < -BOUNCE_MIN ? -RESTITUTION * vn : 0;
    ct.target = Math.max(bounce, Math.min(MAX_PUSH, (PUSH / dt) * Math.max(ct.pen - SLOP, 0)));
    ct.jn = 0;
    ct.jt = [0, 0, 0];
  }

  function applyImpulse(ct, J) {
    const { a, b } = ct;
    if (a.dyn) {
      a.c.vel = add(a.c.vel, scale(J, ct.ia[0]));
      a.c.spin = add(a.c.spin, scale(cross(ct.ra, J), ct.ia[1]));
    }
    if (b && b.dyn) {
      b.c.vel = sub(b.c.vel, scale(J, ct.ib[0]));
      b.c.spin = sub(b.c.spin, scale(cross(ct.rb, J), ct.ib[1]));
    }
  }

  const relVel = (ct) => sub(sub(velAt(ct.a, ct.ra), velAt(ct.b, ct.rb)), ct.kv);

  const effMass = (ct, d) => {
    const ca = cross(ct.ra, d), cb = cross(ct.rb, d);
    return ct.ia[0] + ct.ib[0] + ct.ia[1] * dot(ca, ca) + ct.ib[1] * dot(cb, cb);
  };

  // One Gauss-Seidel pass on a contact: non-negative normal impulse, then friction inside the Coulomb cone.
  function solveContact(ct) {
    const n = ct.n, rel = () => relVel(ct);
    const k = effMass(ct, n);
    if (k <= 0) return;
    const jn = Math.max(ct.jn + (ct.target - dot(rel(), n)) / k, 0);
    applyImpulse(ct, scale(n, jn - ct.jn));
    ct.jn = jn;
    const v = rel(), vt = sub(v, scale(n, dot(v, n))), speed = len(vt);
    if (speed < 1e-9) return;
    let jt = sub(ct.jt, scale(vt, 1 / effMass(ct, scale(vt, 1 / speed))));
    const cap = FRICTION * ct.jn, m = len(jt);
    if (m > cap) jt = scale(jt, cap / m);
    applyImpulse(ct, sub(jt, ct.jt));
    ct.jt = jt;
  }

  function contacts(bodies, boxes, half, samples) {
    const out = [];
    for (const a of bodies) if (a.dyn) for (const box of boxes) if (!box.arm || a.c.heldBy !== box.arm) cubeVsStatic(a, box, half, samples, out);
    for (let i = 0; i < bodies.length; i++) for (let j = 0; j < bodies.length; j++) {
      const a = bodies[i], b = bodies[j];
      if (i === j || !a.dyn || (b.dyn && j < i)) continue; // each dynamic pair once; both directions below
      cubeVsCube(a, b, half, samples, out);
      if (b.dyn) cubeVsCube(b, a, half, samples, out);
    }
    return out;
  }

  // A sleeping cube wakes when a moving or held cube, or a hand, comes within touching distance.
  function wakeTouched(bodies, hands, half) {
    for (const a of bodies) {
      if (a.dyn || a.c.heldBy) continue;
      const nearHand = hands.some((hb) => [0, 1, 2].every((k) => Math.abs(a.x[k] - hb.c[k]) < (k === 1 ? half : half * Math.SQRT2) + hb.h[k] + HAND_WAKE));
      if (nearHand || bodies.some((b) => b !== a && (b.dyn || b.c.heldBy) && within(a.x, b.x, half * 2 * REACH))) {
        a.c.resting = false;
        a.c.calm = 0;
        a.dyn = true;
      }
    }
  }

  function integrate(a, dt) {
    const c = a.c;
    c.vel = scale(c.vel, 1 - DAMP_LIN * dt);
    c.spin = scale(c.spin, 1 - DAMP_ANG * dt);
    a.x = add(a.x, scale(c.vel, dt));
    const w = c.spin, q = c.rot, k = 0.5 * dt; // q += 0.5 dt (0, w) * q
    const r = {
      x: q.x + k * (w[0] * q.w + w[1] * q.z - w[2] * q.y),
      y: q.y + k * (w[1] * q.w + w[2] * q.x - w[0] * q.z),
      z: q.z + k * (w[2] * q.w + w[0] * q.y - w[1] * q.x),
      w: q.w - k * (w[0] * q.x + w[1] * q.y + w[2] * q.z),
    };
    const m = Math.hypot(r.x, r.y, r.z, r.w);
    c.rot = { x: r.x / m, y: r.y / m, z: r.z / m, w: r.w / m };
    c.pos = { x: a.x[0], y: a.x[1], z: a.x[2] };
  }

  function updateSleep(c) {
    if (c.heldBy || c.resting) return;
    c.calm = len(c.vel) < SLEEP_V && len(c.spin) < SLEEP_W ? (c.calm || 0) + 1 : 0;
    if (c.calm >= SLEEP_STEPS) {
      c.resting = true;
      c.vel = [0, 0, 0];
      c.spin = [0, 0, 0];
    }
  }

  function ensureBody(c) {
    if (!c.rot) c.rot = { x: 0, y: 0, z: 0, w: 1 };
    if (!c.vel) c.vel = [0, 0, 0];
    if (!c.spin) c.spin = [0, 0, 0];
  }

  let sampleCache = null;

  // Advance every cube by one fixed step dt. A user-held cube must already be placed (with vel) by the caller.
  // A robot-held cube carries c.grip (see physics-grasp.js); world.hands = [{arm, pos, vel}] are the palm colliders.
  function step(world, dt) {
    const half = CR.world.CUBE / 2, samples = (sampleCache = sampleCache && sampleCache.half === half ? sampleCache : { half, pts: cubeSamples(half) }).pts, h = dt / SUBSTEPS, g = CR.world.GRAVITY, G = CR.grasp, boxes = statics(world);
    for (const c of world.cubes) ensureBody(c);
    for (let s = 0; s < SUBSTEPS; s++) {
      const bodies = world.cubes.map(body), hands = G.handBoxes(world.hands, (s + 1) * h);
      wakeTouched(bodies, hands, half);
      if (!bodies.some((b) => b.dyn)) break;
      for (const a of bodies) if (a.dyn) a.c.vel = add(a.c.vel, [0, -g * h, 0]);
      for (const a of bodies) if (a.dyn && a.c.grip) G.applyGrip(a, h, (s + 1) * h);
      const cts = contacts(bodies, hands.length ? boxes.concat(hands) : boxes, half, samples);
      for (const ct of cts) prepare(ct, half, h);
      for (let it = 0; it < ITERS; it++) for (const ct of cts) solveContact(ct);
      for (const a of bodies) if (a.dyn) integrate(a, h);
    }
    for (const c of world.cubes) updateSleep(c);
  }

  const math = { add, sub, scale, cross, len };
  CR.physics = { step, ensureBody, MASS, FRICTION, RESTITUTION, EDGE_STEP, math };
  if (typeof module !== 'undefined') {
    module.exports = CR;
    require('./physics-grasp.js'); // browser pages load it by <script>, after this file
  }
})();
