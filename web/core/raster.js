// Pinhole look-at camera + a tiny software rasterizer writing RGBA buffers.
// Lets synthetic "human demo" frames be rendered and analysed identically in the browser and in Node.
(function () {
  const CR = (globalThis.CR = globalThis.CR || {});

  const sub = (a, b) => ({ x: a.x - b.x, y: a.y - b.y, z: a.z - b.z });
  const dot = (a, b) => a.x * b.x + a.y * b.y + a.z * b.z;
  const cross = (a, b) => ({ x: a.y * b.z - a.z * b.y, y: a.z * b.x - a.x * b.z, z: a.x * b.y - a.y * b.x });
  const norm = (a) => {
    const l = Math.hypot(a.x, a.y, a.z);
    return { x: a.x / l, y: a.y / l, z: a.z / l };
  };

  // y-up world. Image u grows right, v grows down. shift = optional pixel offset (simulated camera bump).
  function lookAt(eye, target, f, w, h) {
    const fwd = norm(sub(target, eye));
    const right = norm(cross(fwd, { x: 0, y: 1, z: 0 }));
    const up = cross(right, fwd);
    const cam = { eye, fwd, right, up, f, w, h, cx: w / 2, cy: h / 2 };
    cam.project = (p, shift) => {
      const d = sub(p, eye), z = dot(d, fwd);
      const s = shift || [0, 0];
      return [cam.cx + (f * dot(d, right)) / z + s[0], cam.cy - (f * dot(d, up)) / z + s[1], z];
    };
    return cam;
  }

  function makeImage(w, h, rgb) {
    const data = new Uint8ClampedArray(w * h * 4);
    // shortcut: assumes a little-endian host (x86/ARM browsers and Node); a big-endian host would swap channels
    new Uint32Array(data.buffer).fill(((255 << 24) | (rgb[2] << 16) | (rgb[1] << 8) | rgb[0]) >>> 0);
    return { w, h, data };
  }

  function setPx(img, x, y, rgb) {
    if (x < 0 || y < 0 || x >= img.w || y >= img.h) return;
    const i = (y * img.w + x) * 4;
    img.data[i] = rgb[0];
    img.data[i + 1] = rgb[1];
    img.data[i + 2] = rgb[2];
  }

  // Convex polygon fill via per-row edge intersection (polygons here are hulls, so convex).
  function fillPoly(img, pts, rgb) {
    if (pts.length < 3) return;
    const ys = pts.map((p) => p[1]);
    const y0 = Math.max(0, Math.ceil(Math.min(...ys))), y1 = Math.min(img.h - 1, Math.floor(Math.max(...ys)));
    for (let y = y0; y <= y1; y++) {
      let lo = Infinity, hi = -Infinity;
      for (let i = 0; i < pts.length; i++) {
        const [ax, ay] = pts[i], [bx, by] = pts[(i + 1) % pts.length];
        if ((ay <= y && by > y) || (by <= y && ay > y)) {
          const x = ax + ((y - ay) / (by - ay)) * (bx - ax);
          lo = Math.min(lo, x);
          hi = Math.max(hi, x);
        }
      }
      for (let x = Math.max(0, Math.ceil(lo)); x <= Math.min(img.w - 1, Math.floor(hi)); x++) setPx(img, x, y, rgb);
    }
  }

  function fillCircle(img, cx, cy, r, rgb) {
    for (let y = Math.floor(cy - r); y <= Math.ceil(cy + r); y++) {
      for (let x = Math.floor(cx - r); x <= Math.ceil(cx + r); x++) if ((x - cx) ** 2 + (y - cy) ** 2 <= r * r) setPx(img, x, y, rgb);
    }
  }

  // Andrew's monotone chain convex hull of 2D points.
  function hull(points) {
    const p = points.map((q) => [q[0], q[1]]).sort((a, b) => a[0] - b[0] || a[1] - b[1]);
    const turn = (o, a, b) => (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0]);
    const half = (list) => {
      const out = [];
      for (const q of list) {
        while (out.length >= 2 && turn(out[out.length - 2], out[out.length - 1], q) <= 0) out.pop();
        out.push(q);
      }
      out.pop();
      return out;
    };
    return [...half(p), ...half(p.slice().reverse())];
  }

  // Axis-aligned box (centre c, half sizes hx/hy/hz) drawn as the hull of its projected corners.
  function boxHull(cam, c, hx, hy, hz, shift) {
    const corners = [];
    for (const sx of [-1, 1]) for (const sy of [-1, 1]) for (const sz of [-1, 1]) corners.push(cam.project({ x: c.x + sx * hx, y: c.y + sy * hy, z: c.z + sz * hz }, shift));
    return hull(corners);
  }

  CR.raster = { lookAt, makeImage, fillPoly, fillCircle, hull, boxHull, vec: { sub, dot, cross, norm } };
  if (typeof module !== 'undefined') module.exports = CR;
})();
