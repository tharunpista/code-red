// Robot-side camera frames for the exported dataset: the same fixed camera and scene as the human demo
// clips, with the G1's two arms drawn from observation.state (kinematic stick arms, not the mesh).
// One frame per recorded 20 Hz row, so the GR00T video stream lines up with parquet rows.
(function () {
  const CR = (globalThis.CR = globalThis.CR || {});
  const RB = () => CR.robot, D = () => CR.demo, RS = () => CR.raster;
  const ARM_RGB = { upper: [200, 205, 210], fore: [150, 158, 165] };
  const GRIP_RGB = { open: [114, 223, 224], closed: [186, 245, 108] };

  function segment(img, a, b, halfWidth, rgb) {
    const nx = -(b[1] - a[1]), ny = b[0] - a[0], l = Math.hypot(nx, ny) || 1, ox = (nx / l) * halfWidth, oy = (ny / l) * halfWidth;
    RS().fillPoly(img, [[a[0] + ox, a[1] + oy], [b[0] + ox, b[1] + oy], [b[0] - ox, b[1] - oy], [a[0] - ox, a[1] - oy]], rgb);
  }

  // state: [left yaw, pitch, elbow, right yaw, pitch, elbow, left grip, right grip]; cubes: {color: [x, y, z]}
  function renderRobotFrame(bins, state, cubes) {
    const cam = D().camera(), { w, h } = D().IMG;
    const img = RS().makeImage(w, h, D().RGB.bg);
    const frame = { cubes: Object.fromEntries(Object.entries(cubes).map(([c, p]) => [c, { x: p[0], y: p[1], z: p[2] }])) };
    D().drawScene(img, cam, frame, { bins }, null);
    RB().ARMS.forEach((arm, k) => {
      const q = state.slice(3 * k, 3 * k + 3), grip = state[6 + k];
      const { shoulder, elbow, ee } = RB().fk(arm, q);
      const [s, e, g] = [shoulder, elbow, ee].map((p) => cam.project(p));
      segment(img, s, e, 4, ARM_RGB.upper);
      segment(img, e, g, 3, ARM_RGB.fore);
      RS().fillCircle(img, g[0], g[1], 4, grip > 0.5 ? GRIP_RGB.closed : GRIP_RGB.open);
    });
    return img;
  }

  CR.robotView = { renderRobotFrame };
  if (typeof module !== 'undefined') module.exports = CR;
})();
