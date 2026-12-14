// SYNTHETIC human demonstration clips (stand-in for the team's recorded videos).
// A seeded "human" sorts the 3 cubes nearest-first with minimum-jerk hand motion, seen from a
// third-person camera. Ground truth is kept so the 2D->3D pipeline can be scored against it.
// Some clips get deliberate defects (drop, camera bump, occlusion) so the quality gates have work to do.
(function () {
  const CR = (globalThis.CR = globalThis.CR || {});
  const W = () => CR.world, RS = () => CR.raster;

  const FPS = 10;
  const IMG = { w: 320, h: 240, f: 340 };
  const CAMERA = { eye: { x: 0.38, y: 1.42, z: 1.05 }, target: { x: 0, y: 0.75, z: 0.27 } };
  const FIDUCIALS = [{ x: -0.38, z: 0.11 }, { x: 0.38, z: 0.11 }, { x: 0.38, z: 0.45 }, { x: -0.38, z: 0.45 }]; // on the table top
  const HAND_START = { x: 0.05, y: 0.95, z: 0.62 };
  const SHOULDER = { x: 0.2, y: 1.2, z: 0.85 }; // near the camera, so the arm enters from the bottom edge
  const DEFECT_P = { drop: 0.08, bump: 0.07, occlusion: 0.07 };
  const LAYOUTS = 10;
  const LAYOUT_SEED_BASE = 5000; // demo layouts; evaluation uses a disjoint seed range
  const RGB = {
    bg: [18, 22, 22], table: [110, 100, 75], tableSide: [80, 72, 54], fiducial: [230, 40, 220],
    red: [235, 60, 50], blue: [50, 110, 240], yellow: [240, 210, 60],
    binred: [120, 32, 28], binblue: [28, 55, 130], binyellow: [130, 110, 28], binInner: [35, 35, 35],
    skin: [225, 170, 135], sleeve: [60, 70, 90],
  };

  const camera = () => RS().lookAt(CAMERA.eye, CAMERA.target, IMG.f, IMG.w, IMG.h);
  const lerp = (a, b, s) => ({ x: a.x + (b.x - a.x) * s, y: a.y + (b.y - a.y) * s, z: a.z + (b.z - a.z) * s });
  const minJerk = (t) => t * t * t * (10 - 15 * t + 6 * t * t);

  // Build the hand waypoint segments: [from, to, seconds, heldColor, phase].
  function planSegments(world, r, flags) {
    const top = W().TABLE.top, half = W().CUBE / 2, segs = [];
    const jitter = (s) => s * r.range(0.85, 1.15);
    let hand = { ...HAND_START };
    const remaining = world.cubes.map((c) => ({ color: c.color, pos: { ...c.pos } }));
    const dropIndex = flags.drop ? Math.floor(r.next() * 3) : -1;
    const push = (to, sec, held, phase) => {
      segs.push({ from: hand, to, sec: jitter(sec), held, phase });
      hand = to;
    };
    for (let k = 0; remaining.length; k++) {
      remaining.sort((a, b) => Math.hypot(a.pos.x - hand.x, a.pos.z - hand.z) - Math.hypot(b.pos.x - hand.x, b.pos.z - hand.z));
      const cube = remaining.shift();
      const bin = W().binFor(world, cube.color);
      const grasp = { x: cube.pos.x, y: top + half + 0.01, z: cube.pos.z };
      push({ x: grasp.x, y: top + 0.18, z: grasp.z }, 1.0, null, 'reach');
      push(grasp, 0.5, null, 'descend');
      push(grasp, 0.3, null, 'grasp');
      push({ x: grasp.x, y: top + 0.2, z: grasp.z }, 0.5, cube.color, 'lift');
      const above = { x: bin.x, y: top + 0.2, z: bin.z };
      if (k === dropIndex) {
        // fumble sideways, away from the bin row, so the cube lands on open table
        push({ x: grasp.x + (grasp.x > bin.x ? 0.1 : -0.1), y: top + 0.2, z: grasp.z }, 0.5, cube.color, 'transport');
        push(hand, 0.3, null, 'release'); // fumbled: let go over the table
        continue;
      }
      push(above, 1.0, cube.color, 'transport');
      push({ x: bin.x, y: top + 0.11, z: bin.z }, 0.4, cube.color, 'lower');
      push(hand, 0.3, null, 'release');
    }
    push({ ...HAND_START }, 1.0, null, 'retreat');
    return segs;
  }

  // Cube resting height under a released cube (bin floor if inside a bin footprint, else table).
  function restY(world, p) {
    const inBin = world.bins.some((b) => Math.abs(p.x - b.x) < W().BIN.inner && Math.abs(p.z - b.z) < W().BIN.inner);
    return W().TABLE.top + W().CUBE / 2 + (inBin ? W().BIN.floor : 0);
  }

  function simulateTimeline(world, segs) {
    const cubes = {};
    for (const c of world.cubes) cubes[c.color] = { pos: { ...c.pos }, fall: null };
    const gt = [];
    const total = segs.reduce((a, s) => a + s.sec, 0);
    for (let k = 0, t = 0; t <= total; k++, t = k / FPS) {
      let acc = 0, seg = segs[segs.length - 1], u = 1;
      for (const s of segs) {
        if (t < acc + s.sec) {
          seg = s;
          u = (t - acc) / s.sec;
          break;
        }
        acc += s.sec;
      }
      const hand = lerp(seg.from, seg.to, minJerk(Math.min(1, u)));
      for (const [color, c] of Object.entries(cubes)) {
        if (seg.held === color) c.pos = { x: hand.x, y: hand.y - 0.01, z: hand.z };
        else if (c.pos.y > restY(world, c.pos) + 1e-6) c.pos = { ...c.pos, y: Math.max(restY(world, c.pos), c.pos.y - 0.25) }; // falls ~2.5 m/s
      }
      const snap = {};
      for (const [color, c] of Object.entries(cubes)) snap[color] = { ...c.pos };
      gt.push({ t: +t.toFixed(3), hand, cubes: snap, phase: seg.phase, held: seg.held });
    }
    return gt;
  }

  function makeClip(index) {
    const layout = index % LAYOUTS;
    const world = W().makeWorld(LAYOUT_SEED_BASE + layout);
    const r = W().rng((LAYOUT_SEED_BASE * 31 + index * 7919) >>> 0);
    const flags = { drop: r.next() < DEFECT_P.drop, bump: r.next() < DEFECT_P.bump, occlusion: r.next() < DEFECT_P.occlusion };
    const gt = simulateTimeline(world, planSegments(world, r, flags));
    const defects = {
      bumpFrom: flags.bump ? Math.floor(gt.length * r.range(0.3, 0.7)) : null,
      bumpShift: [r.range(5, 9), r.range(3, 6)],
      occlusion: flags.occlusion ? { color: world.cubes[Math.floor(r.next() * 3)].color, from: 0, to: Math.floor(gt.length * 0.6) } : null,
    };
    return {
      clipId: 'clip_' + String(index).padStart(3, '0'), index, layout, layoutSeed: LAYOUT_SEED_BASE + layout, fps: FPS,
      bins: world.bins.map((b) => b.color), initialCubes: world.cubes.map((c) => ({ color: c.color, pos: { ...c.pos } })),
      gt, flags, defects, synthetic: true,
    };
  }

  function drawScene(img, cam, frame, clip, shift) {
    const R = RS(), T = W().TABLE, B = W().BIN, top = T.top;
    const tc = { x: (T.minX + T.maxX) / 2, y: top - 0.02, z: (T.minZ + T.maxZ) / 2 };
    R.fillPoly(img, R.boxHull(cam, tc, (T.maxX - T.minX) / 2, 0.02, (T.maxZ - T.minZ) / 2, shift), RGB.tableSide);
    R.fillPoly(img, [[T.minX, T.minZ], [T.maxX, T.minZ], [T.maxX, T.maxZ], [T.minX, T.maxZ]].map(([x, z]) => cam.project({ x, y: top, z }, shift)), RGB.table);
    FIDUCIALS.forEach((f, i) => {
      const [u, v] = cam.project({ x: f.x, y: top, z: f.z }, shift);
      R.fillCircle(img, u, v, i === 0 ? 6 : 3.5, RGB.fiducial); // fiducial 0 is the larger anchor (like an ArUco id)
    });
    clip.bins.forEach((color, i) => {
      const c = { x: B.xs[i], y: top + B.height / 2, z: B.z }, o = B.inner + B.wall;
      R.fillPoly(img, R.boxHull(cam, c, o, B.height / 2, o, shift), RGB['bin' + color]);
      R.fillPoly(img, [[-1, -1], [1, -1], [1, 1], [-1, 1]].map(([sx, sz]) => cam.project({ x: c.x + sx * B.inner, y: top + B.height, z: c.z + sz * B.inner }, shift)), RGB.binInner);
    });
    const cubes = Object.entries(frame.cubes).sort((a, b) => cam.project(b[1])[2] - cam.project(a[1])[2]);
    for (const [color, p] of cubes) R.fillPoly(img, R.boxHull(cam, p, W().CUBE / 2, W().CUBE / 2, W().CUBE / 2, shift), RGB[color]);
  }

  function drawHuman(img, cam, frame, shift) {
    const R = RS();
    const [hu, hv, hz] = cam.project(frame.hand, shift), [su, sv] = cam.project(SHOULDER, shift);
    const nx = -(sv - hv), ny = su - hu, l = Math.hypot(nx, ny) || 1, wpx = 5;
    R.fillPoly(img, [[hu + (nx / l) * wpx, hv + (ny / l) * wpx], [su + (nx / l) * wpx * 1.6, sv + (ny / l) * wpx * 1.6], [su - (nx / l) * wpx * 1.6, sv - (ny / l) * wpx * 1.6], [hu - (nx / l) * wpx, hv - (ny / l) * wpx]], RGB.sleeve);
    R.fillCircle(img, hu, hv, (IMG.f * 0.035) / hz, RGB.skin);
  }

  // Render frame k of a clip to RGBA. Camera bump and occlusion defects are applied here.
  function renderFrame(clip, k) {
    const cam = camera(), frame = clip.gt[k], d = clip.defects;
    const shift = d.bumpFrom !== null && k >= d.bumpFrom ? d.bumpShift : null;
    const img = RS().makeImage(IMG.w, IMG.h, RGB.bg);
    drawScene(img, cam, frame, clip, shift);
    drawHuman(img, cam, frame, shift);
    if (d.occlusion && k >= d.occlusion.from && k <= d.occlusion.to) {
      const p = clip.initialCubes.find((c) => c.color === d.occlusion.color).pos;
      const [u, v] = cam.project(p, shift);
      RS().fillPoly(img, [[u - 14, v - 12], [u + 14, v - 12], [u + 14, v + 12], [u - 14, v + 12]], RGB.sleeve);
    }
    return img;
  }

  CR.demo = { FPS, IMG, CAMERA, FIDUCIALS, RGB, LAYOUTS, LAYOUT_SEED_BASE, camera, makeClip, renderFrame, drawScene };
  if (typeof module !== 'undefined') module.exports = CR;
})();
