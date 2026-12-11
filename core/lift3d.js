// 2D -> 3D: colour-blob perception, fiducial calibration (homography + pose from known intrinsics),
// lifting pixels onto metric table-frame planes, and cube-first task segmentation.
// Scale ambiguity is resolved by the fiducials' known metric layout. Height is NOT observable from one
// camera: resting cubes are lifted at their known centre height; carried cubes at a stated prior.
(function () {
  const CR = (globalThis.CR = globalThis.CR || {});
  const W = () => CR.world;

  const CLS = { none: 0, fiducial: 1, red: 2, blue: 3, yellow: 4, skin: 5 };
  const CUBE_COLORS = ['red', 'blue', 'yellow'];
  const CARRY_HEIGHT_PRIOR = 0.15; // m above table, assumed for in-hand cubes
  const MIN_BLOB = { cube: 4, skin: 10, fiducial: 3 };
  const MOVE_START = 0.03, SETTLE = 0.02; // m
  const FULL_VIEW = 0.8; // a rest-pose frame must show >= 80% of the cube's largest pre-grasp blob
  const BIG_MOVE = 0.08; // m: more than one cube width, so occlusion-induced centroid shifts never reach it

  function hsv(r, g, b) {
    const max = Math.max(r, g, b), min = Math.min(r, g, b), d = max - min;
    let h = 0;
    if (d) h = max === r ? ((g - b) / d) % 6 : max === g ? (b - r) / d + 2 : (r - g) / d + 4;
    return [(h * 60 + 360) % 360, max ? d / max : 0, max / 255];
  }

  function classify(r, g, b) {
    const max = Math.max(r, g, b);
    if (max < 150 || max - Math.min(r, g, b) < 0.25 * max) return CLS.none; // dark or grey: background/table/bin interior
    const [h, s, v] = hsv(r, g, b);
    if (s > 0.6 && v > 0.6 && h >= 285 && h <= 325) return CLS.fiducial;
    if (s > 0.6 && v > 0.7) {
      if (h < 12 || h > 348) return CLS.red;
      if (h >= 205 && h <= 235) return CLS.blue;
      if (h >= 40 && h <= 60) return CLS.yellow;
    }
    if (s >= 0.25 && s <= 0.5 && v > 0.7 && h >= 10 && h <= 35) return CLS.skin;
    return CLS.none;
  }

  // Connected components (4-neighbour) per class. Returns blobs with pixel count and centroid.
  function blobs(img) {
    const { w, h, data } = img, n = w * h;
    const cls = new Uint8Array(n), seen = new Uint8Array(n), out = [], stack = [];
    for (let i = 0; i < n; i++) cls[i] = classify(data[i * 4], data[i * 4 + 1], data[i * 4 + 2]);
    for (let i = 0; i < n; i++) {
      if (!cls[i] || seen[i]) continue;
      let count = 0, su = 0, sv = 0;
      stack.push(i);
      seen[i] = 1;
      while (stack.length) {
        const j = stack.pop(), x = j % w, y = (j - x) / w;
        count++;
        su += x;
        sv += y;
        for (const k of [x > 0 ? j - 1 : -1, x < w - 1 ? j + 1 : -1, y > 0 ? j - w : -1, y < h - 1 ? j + w : -1]) {
          if (k >= 0 && !seen[k] && cls[k] === cls[i]) {
            seen[k] = 1;
            stack.push(k);
          }
        }
      }
      out.push({ cls: cls[i], n: count, u: su / count, v: sv / count });
    }
    return out;
  }

  function detect(img) {
    const bl = blobs(img), largest = (c, min) => bl.filter((b) => b.cls === c && b.n >= min).sort((a, b) => b.n - a.n)[0];
    const cubes = {};
    for (const color of CUBE_COLORS) {
      const b = largest(CLS[color], MIN_BLOB.cube);
      cubes[color] = b ? [b.u, b.v, b.n] : null;
    }
    const hand = largest(CLS.skin, MIN_BLOB.skin);
    const fiducials = bl.filter((b) => b.cls === CLS.fiducial && b.n >= MIN_BLOB.fiducial).sort((a, b) => b.n - a.n).slice(0, 4).map((b) => [b.u, b.v, b.n]);
    return { fiducials, cubes, hand: hand ? [hand.u, hand.v] : null };
  }

  // Solve A x = b (Gaussian elimination, partial pivoting).
  function solve(A, b) {
    const n = b.length, M = A.map((row, i) => [...row, b[i]]);
    for (let c = 0; c < n; c++) {
      let p = c;
      for (let r = c + 1; r < n; r++) if (Math.abs(M[r][c]) > Math.abs(M[p][c])) p = r;
      [M[c], M[p]] = [M[p], M[c]];
      if (Math.abs(M[c][c]) < 1e-12) return null;
      for (let r = 0; r < n; r++) {
        if (r === c) continue;
        const k = M[r][c] / M[c][c];
        for (let j = c; j <= n; j++) M[r][j] -= k * M[c][j];
      }
    }
    return M.map((row, i) => row[n] / row[i]);
  }

  // Homography plane (X, Z) -> pixel (u, v) from 4+ correspondences (first 4 used, exact DLT).
  function homography(plane, pix) {
    const A = [], b = [];
    for (let i = 0; i < 4; i++) {
      const [X, Z] = plane[i], [u, v] = pix[i];
      A.push([X, Z, 1, 0, 0, 0, -u * X, -u * Z]);
      b.push(u);
      A.push([0, 0, 0, X, Z, 1, -v * X, -v * Z]);
      b.push(v);
    }
    const h = solve(A, b);
    return h ? [...h, 1] : null;
  }

  const applyH = (H, X, Z) => {
    const w = H[6] * X + H[7] * Z + H[8];
    return [(H[0] * X + H[1] * Z + H[2]) / w, (H[3] * X + H[4] * Z + H[5]) / w];
  };

  const V = { dot: (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2], cross: (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]], scale: (a, k) => a.map((x) => x * k), len: (a) => Math.hypot(...a) };

  // Pose of the table plane in camera coords from H and pinhole intrinsics (f, cx, cy).
  function calibrate(planePts, pixPts, intr) {
    const H = homography(planePts, pixPts);
    if (!H) return null;
    const col = (i) => [(H[i] - intr.cx * H[6 + i]) / intr.f, (H[3 + i] - intr.cy * H[6 + i]) / intr.f, H[6 + i]];
    const a1 = col(0), a2 = col(1), a3 = col(2);
    let lam = 2 / (V.len(a1) + V.len(a2));
    if (a3[2] * lam < 0) lam = -lam; // table must be in front of the camera
    const r1 = V.scale(a1, lam), r2 = V.scale(a2, lam), t = V.scale(a3, lam);
    let n = V.cross(r1, r2);
    n = V.scale(n, 1 / V.len(n));
    if (-V.dot(n, t) < 0) n = V.scale(n, -1); // height axis points toward the camera (up)
    const rms = Math.sqrt(planePts.reduce((a, [X, Z], i) => {
      const [u, v] = applyH(H, X, Z);
      return a + (u - pixPts[i][0]) ** 2 + (v - pixPts[i][1]) ** 2;
    }, 0) / planePts.length);
    return { H, r1, r2, n, t, intr, reprojRmsePx: rms };
  }

  // Pixel -> metric table-frame point on the plane at height h above the table top.
  function liftPixel(cal, u, v, h) {
    const { f, cx, cy } = cal.intr, d = [(u - cx) / f, (v - cy) / f, 1];
    const s = (h + V.dot(cal.n, cal.t)) / V.dot(cal.n, d);
    const P = V.scale(d, s), q = [P[0] - cal.t[0], P[1] - cal.t[1], P[2] - cal.t[2]];
    return { x: V.dot(cal.r1, q) / V.dot(cal.r1, cal.r1), y: W().TABLE.top + h, z: V.dot(cal.r2, q) / V.dot(cal.r2, cal.r2) };
  }

  function projectPoint(cal, X, Z, h) {
    const P = [0, 1, 2].map((i) => X * cal.r1[i] + Z * cal.r2[i] + h * cal.n[i] + cal.t[i]);
    return [cal.intr.cx + (cal.intr.f * P[0]) / P[2], cal.intr.cy + (cal.intr.f * P[1]) / P[2]];
  }

  // Fiducial identity: the largest blob is the anchor (plane point 0); the rest follow cyclically.
  // Of the two cyclic directions, the true one makes [r1 r2 n] a reflection (det -1), because the
  // table frame (x, z, up) is left-handed against the right-handed camera frame.
  const det3 = (a, b, c) => V.dot(a, V.cross(b, c));
  function calibrateFiducials(planePts, dets, intr) {
    if (dets.length !== 4) return null;
    const cu = dets.reduce((a, d) => a + d[0], 0) / 4, cv = dets.reduce((a, d) => a + d[1], 0) / 4;
    const cyc = dets.slice().sort((a, b) => Math.atan2(a[1] - cv, a[0] - cu) - Math.atan2(b[1] - cv, b[0] - cu));
    const k = cyc.indexOf(dets.reduce((a, d) => (d[2] > a[2] ? d : a)));
    const fwd = [0, 1, 2, 3].map((i) => cyc[(k + i) % 4]), back = [0, 3, 2, 1].map((i) => cyc[(k + i) % 4]);
    for (const order of [fwd, back]) {
      const cal = calibrate(planePts, order, intr);
      if (cal && det3(cal.r1, cal.r2, cal.n) < 0) return cal;
    }
    return null;
  }

  function fiducialRms(cal, planePts, dets) {
    if (dets.length < 4) return null; // a marker is hidden (e.g. by the arm): frame not measurable
    const err = planePts.map(([X, Z]) => {
      const [u, v] = applyH(cal.H, X, Z);
      return Math.min(...dets.map(([a, b]) => Math.hypot(a - u, b - v)));
    });
    return Math.sqrt(err.reduce((a, e) => a + e * e, 0) / err.length);
  }

  const dxz = (a, b) => Math.hypot(a.x - b.x, a.z - b.z);
  const median = (xs) => xs.slice().sort((a, b) => a - b)[Math.floor(xs.length / 2)];

  // Cube-first segmentation: rest pose, grasp frame (starts moving), release frame (settles), final pose.
  function segmentCube(track) {
    const valid = track.map((p, k) => [p, k]).filter(([p]) => p);
    if (valid.length < 3) return null;
    const first = valid.slice(0, 3).map(([p]) => p);
    const guess = { x: median(first.map((p) => p.x)), z: median(first.map((p) => p.z)) };
    // Cube-first: only a real pick moves the cube further than partial occlusion can shift its centroid.
    const km = valid.findIndex(([p]) => dxz(p, guess) > BIG_MOVE);
    const preAll = (km < 0 ? valid : valid.slice(0, km)).map(([p]) => p);
    const maxArea = Math.max(...preAll.map((p) => p.area || 0));
    const full = preAll.filter((p) => !p.area || p.area >= FULL_VIEW * maxArea); // skip partially occluded frames
    const pre = full.length ? full : preAll;
    const rest0 = { x: median(pre.map((p) => p.x)), z: median(pre.map((p) => p.z)) };
    const restCoverage = km < 0 ? 1 : km / Math.max(1, valid[km][1]);
    if (km < 0) return { rest0, final: rest0, graspFrame: null, releaseFrame: null, restCoverage };
    let si = km;
    while (si > 0 && dxz(valid[si - 1][0], rest0) > MOVE_START) si--; // walk back to the last at-rest frame
    const start = valid[si];
    const final = valid[valid.length - 1][0];
    let releaseFrame = valid[valid.length - 1][1];
    for (let i = valid.length - 1; i >= 0 && valid[i][1] > start[1]; i--) {
      if (dxz(valid[i][0], final) > SETTLE) break;
      releaseFrame = valid[i][1];
    }
    return { rest0, final: { x: final.x, z: final.z }, graspFrame: Math.max(0, start[1] - 1), releaseFrame, restCoverage };
  }

  // Full reconstruction from per-frame detections. planePts: metric fiducial/corner positions.
  function reconstruct(dets, opts) {
    const { planePts, intr, fps } = opts;
    const calFrame = dets.findIndex((d) => d.fiducials.length === 4);
    const cal = opts.manualCorners ? calibrate(planePts, opts.manualCorners, intr) : calFrame >= 0 ? calibrateFiducials(planePts, dets[calFrame].fiducials, intr) : null;
    if (!cal) return { ok: false, reason: 'no calibration (need 4 fiducials or 4 clicked corners)', frames: dets.length };
    const fidRms = opts.manualCorners ? dets.map(() => 0) : dets.map((d) => fiducialRms(cal, planePts, d.fiducials));
    const restH = W().CUBE / 2;
    const cubes = {};
    for (const color of CUBE_COLORS) {
      let track = dets.map((d) => (d.cubes[color] ? { ...liftPixel(cal, d.cubes[color][0], d.cubes[color][1], restH), area: d.cubes[color][2] } : null));
      const seg = segmentCube(track);
      if (seg && seg.graspFrame !== null) {
        // re-lift in-hand frames at the carry-height prior (monocular height is unobservable)
        track = track.map((p, k) => (p && k > seg.graspFrame && k < seg.releaseFrame ? liftPixel(cal, dets[k].cubes[color][0], dets[k].cubes[color][1], CARRY_HEIGHT_PRIOR) : p));
      }
      cubes[color] = { ...(seg || {}), coverage: track.filter(Boolean).length / dets.length, track };
    }
    const hand = dets.map((d) => (d.hand ? liftPixel(cal, d.hand[0], d.hand[1], restH + 0.01) : null));
    const order = CUBE_COLORS.filter((c) => cubes[c].graspFrame != null).sort((a, b) => cubes[a].graspFrame - cubes[b].graspFrame);
    return {
      ok: true, frames: dets.length, fps, timestamps: dets.map((_, k) => +(k / fps).toFixed(3)),
      calibration: { H: cal.H.map((v) => +v.toFixed(6)), reprojRmsePx: +cal.reprojRmsePx.toFixed(3), maxFiducialRmsPx: +Math.max(0, ...fidRms.filter((v) => v !== null)).toFixed(2), fiducialCoverage: +(fidRms.filter((v) => v !== null).length / fidRms.length).toFixed(3), calFrame },
      cal, fidRms, cubes, hand, order,
    };
  }

  // Bin colour per fixed slot: majority hue (any brightness) on each bin's camera-facing wall.
  function detectBins(img, cal) {
    const B = W().BIN, hues = { red: (h) => h < 12 || h > 348, blue: (h) => h >= 205 && h <= 235, yellow: (h) => h >= 40 && h <= 60 };
    return B.xs.map((x) => {
      const [u, v] = projectPoint(cal, x, B.z + B.inner + B.wall / 2, B.height / 2);
      const votes = { red: 0, blue: 0, yellow: 0 };
      for (let dy = -2; dy <= 2; dy++) for (let dx = -2; dx <= 2; dx++) {
        const px = Math.round(u) + dx, py = Math.round(v) + dy;
        if (px < 0 || py < 0 || px >= img.w || py >= img.h) continue;
        const i = (py * img.w + px) * 4, [h, sat] = hsv(img.data[i], img.data[i + 1], img.data[i + 2]);
        if (sat > 0.5) for (const [c, test] of Object.entries(hues)) if (test(h)) votes[c]++;
      }
      const best = Object.entries(votes).sort((a, b) => b[1] - a[1])[0];
      return best[1] > 0 ? best[0] : null;
    });
  }

  CR.lift3d = { detectBins, CLS, CARRY_HEIGHT_PRIOR, classify, blobs, detect, homography, applyH, calibrate, liftPixel, projectPoint, calibrateFiducials, segmentCube, reconstruct };
  if (typeof module !== 'undefined') module.exports = CR;
})();
