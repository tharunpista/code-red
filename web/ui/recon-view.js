// 3D view of a 2D->3D reconstruction: recovered camera, lift rays, lifted cube/hand tracks,
// and (for synthetic clips) ground-truth ghosts so the reconstruction error is visible.
(function () {
  const CR = (globalThis.CR = globalThis.CR || {});
  const HEX = { red: 0xff6b5e, blue: 0x5f9dff, yellow: 0xf2cf5b };

  async function init(container) {
    const THREE = await import('three');
    const { OrbitControls } = await import('three/addons/controls/OrbitControls.js');
    const W = CR.world, T = W.TABLE, B = W.BIN;
    const renderer = new THREE.WebGLRenderer({ antialias: true });
    renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
    renderer.setClearColor(0x080b0b);
    container.prepend(renderer.domElement);
    const scene = new THREE.Scene();
    const camera = new THREE.PerspectiveCamera(42, 4 / 3, 0.05, 30);
    camera.position.set(-0.55, 1.2, 1.15);
    const controls = new OrbitControls(camera, renderer.domElement);
    controls.target.set(0, 0.8, 0.28);
    controls.enableDamping = true;
    const sun = new THREE.DirectionalLight(0xe6f2e8, 2.2);
    sun.position.set(1, 4, 3);
    scene.add(sun, new THREE.AmbientLight(0x7a8f84, 1.0));
    const mat = (c, extra) => new THREE.MeshStandardMaterial({ color: c, roughness: 0.7, ...extra });
    const box = (sx, sy, sz, m, parent = scene) => {
      const mesh = new THREE.Mesh(new THREE.BoxGeometry(sx, sy, sz), m);
      parent.add(mesh);
      return mesh;
    };
    box(T.maxX - T.minX, 0.04, T.maxZ - T.minZ, mat(0x4a4637)).position.set(0, T.top - 0.02, (T.minZ + T.maxZ) / 2);
    for (const f of CR.demo.FIDUCIALS) box(0.03, 0.004, 0.03, mat(0xe628dc)).position.set(f.x, T.top + 0.002, f.z);

    let dynamic = [];
    const keep = (o) => {
      scene.add(o);
      dynamic.push(o);
      return o;
    };
    const line = (pts, color, opacity = 1) => keep(new THREE.Line(new THREE.BufferGeometry().setFromPoints(pts.map((p) => new THREE.Vector3(p.x, p.y, p.z))), new THREE.LineBasicMaterial({ color, transparent: opacity < 1, opacity })));
    let cubes = {}, ghosts = {}, rays = {}, hand = null, camPos = null, data = null;

    function clear() {
      for (const o of dynamic) {
        scene.remove(o);
        o.traverse((x) => {
          if (x.geometry) x.geometry.dispose();
          if (x.material) x.material.dispose();
        });
      }
      dynamic = [];
      cubes = {};
      ghosts = {};
      rays = {};
    }

    // Camera centre in the table frame: C = -[r1 r2 n]^T t.
    function cameraCentre(cal) {
      const t = cal.t, neg = [-t[0], -t[1], -t[2]], dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
      return { x: dot(cal.r1, neg) / dot(cal.r1, cal.r1), y: T.top + dot(cal.n, neg), z: dot(cal.r2, neg) / dot(cal.r2, cal.r2) };
    }

    function addBins(bins) {
      bins.forEach((color, i) => {
        const g = keep(new THREE.Group());
        g.position.set(B.xs[i], T.top, B.z);
        const o = B.inner + B.wall, m = mat(color ? HEX[color] : 0x555555, { transparent: true, opacity: 0.55 });
        box(o * 2, B.floor, o * 2, m, g).position.y = B.floor / 2;
        for (const s of [-1, 1]) {
          box(B.wall, B.height, o * 2, m, g).position.set(s * (B.inner + B.wall / 2), B.height / 2, 0);
          box(o * 2, B.height, B.wall, m, g).position.set(0, B.height / 2, s * (B.inner + B.wall / 2));
        }
      });
    }

    // recon from CR.lift3d.reconstruct (+ bins); clip optional (synthetic ground truth).
    function load(recon, clip) {
      clear();
      data = { recon, clip };
      if (!recon || !recon.ok) return;
      addBins(recon.bins || []);
      camPos = cameraCentre(recon.cal);
      const camMesh = keep(new THREE.Mesh(new THREE.ConeGeometry(0.05, 0.1, 4), mat(0x72dfe0)));
      camMesh.position.set(camPos.x, camPos.y, camPos.z);
      for (const [color, c] of Object.entries(recon.cubes)) {
        line(c.track.filter(Boolean), HEX[color], 0.55);
        cubes[color] = keep(new THREE.Mesh(new THREE.BoxGeometry(W.CUBE, W.CUBE, W.CUBE), mat(HEX[color])));
        rays[color] = line([camPos, camPos], HEX[color], 0.35);
        if (clip && clip.gt) ghosts[color] = keep(new THREE.LineSegments(new THREE.EdgesGeometry(new THREE.BoxGeometry(W.CUBE, W.CUBE, W.CUBE)), new THREE.LineBasicMaterial({ color: 0xffffff })));
      }
      line(recon.hand.filter(Boolean), 0xe0aa87, 0.4);
      hand = keep(new THREE.Mesh(new THREE.SphereGeometry(0.03, 14, 10), mat(0xe0aa87)));
    }

    function setFrame(k) {
      if (!data || !data.recon || !data.recon.ok) return;
      const { recon, clip } = data;
      for (const [color, c] of Object.entries(recon.cubes)) {
        const p = c.track[k];
        cubes[color].visible = !!p;
        rays[color].visible = !!p;
        if (p) {
          cubes[color].position.set(p.x, p.y, p.z);
          rays[color].geometry.setFromPoints([new THREE.Vector3(camPos.x, camPos.y, camPos.z), new THREE.Vector3(p.x, p.y, p.z)]);
        }
        if (ghosts[color] && clip.gt[k]) {
          const g = clip.gt[k].cubes[color];
          ghosts[color].position.set(g.x, g.y, g.z);
        }
      }
      const h = recon.hand[k];
      hand.visible = !!h;
      if (h) hand.position.set(h.x, h.y, h.z);
    }

    function resize() {
      const w = container.clientWidth, h = Math.round(w * 0.75);
      renderer.setSize(w, h);
      camera.aspect = w / h;
      camera.updateProjectionMatrix();
    }
    resize();
    addEventListener('resize', resize);
    return {
      load, setFrame, canvas: renderer.domElement,
      render() {
        controls.update();
        renderer.render(scene, camera);
      },
    };
  }

  CR.reconView = { init };
})();
