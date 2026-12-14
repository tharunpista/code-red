// Three.js view of the sim state. Renders only; never changes the episode.
// Classic script; Three.js is pulled in with dynamic import() so the page works from file://.
(function () {
  const CR = (globalThis.CR = globalThis.CR || {});
  // Resolved by the importmap in simulation.html (OrbitControls itself imports bare "three").
  const THREE_URL = 'three';
  const ORBIT_URL = 'three/addons/controls/OrbitControls.js';
  const ROOM_URL = 'three/addons/environments/RoomEnvironment.js';
  const BGU_URL = 'three/addons/utils/BufferGeometryUtils.js';
  const RBOX_URL = 'three/addons/geometries/RoundedBoxGeometry.js';
  const CREASE = Math.PI / 6; // edges sharper than 30 deg keep hard normals, so panel seams stay crisp
  const HEX = { red: 0xff6b5e, blue: 0x5f9dff, yellow: 0xf2cf5b };

  // opts.camera / opts.target: [x, y, z] to override the default view (e.g. over the robot's shoulder).
  async function init(container, opts = {}) {
    const THREE = await import(THREE_URL);
    const { OrbitControls } = await import(ORBIT_URL);
    const { RoomEnvironment } = await import(ROOM_URL);
    const { toCreasedNormals } = await import(BGU_URL);
    const { RoundedBoxGeometry } = await import(RBOX_URL);
    const W = CR.world, RB = CR.robot;

    const renderer = new THREE.WebGLRenderer({ antialias: true });
    renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
    renderer.setClearColor(0x0d1012);
    renderer.toneMapping = THREE.ACESFilmicToneMapping;
    renderer.toneMappingExposure = 0.8;
    renderer.shadowMap.enabled = true;
    renderer.shadowMap.type = THREE.PCFSoftShadowMap;
    container.prepend(renderer.domElement);
    const scene = new THREE.Scene();
    // image-based lighting: soft studio reflections on the painted shell and the glossy visor
    scene.environment = new THREE.PMREMGenerator(renderer).fromScene(new RoomEnvironment(), 0.04).texture;
    scene.environmentIntensity = 0.4;
    scene.fog = new THREE.Fog(0x0d1012, 4, 9);
    const camera = new THREE.PerspectiveCamera(40, 16 / 10, 0.05, 30);
    camera.position.set(...(opts.camera || [0.85, 1.38, 1.3]));
    const controls = new OrbitControls(camera, renderer.domElement);
    controls.target.set(...(opts.target || [0, 0.9, 0.1]));
    controls.enableDamping = true;
    const sun = new THREE.DirectionalLight(0xfff4e8, 2.2);
    sun.position.set(1.5, 3.5, 2.5);
    sun.castShadow = true;
    sun.shadow.mapSize.set(2048, 2048);
    Object.assign(sun.shadow.camera, { left: -1.2, right: 1.2, top: 1.2, bottom: -1.2, near: 0.5, far: 8 });
    sun.shadow.bias = -0.0005;
    const floor = new THREE.Mesh(new THREE.PlaneGeometry(16, 16), new THREE.MeshStandardMaterial({ color: 0x2a2e30, roughness: 0.82, metalness: 0.05 }));
    floor.rotation.x = -Math.PI / 2;
    floor.receiveShadow = true;
    const rim = new THREE.DirectionalLight(0xc9dcff, 1.1); // cool back light separates the silhouette from the floor
    rim.position.set(-1.8, 2.2, -2.5);
    scene.add(sun, rim, floor, new THREE.AmbientLight(0x8090a0, 0.25));

    const mat = (c) => new THREE.MeshPhysicalMaterial({ color: c, roughness: 0.45, clearcoat: 0.3, clearcoatRoughness: 0.4 }); // painted plastic
    const box = (sx, sy, sz, c, parent = scene) => {
      const m = new THREE.Mesh(new THREE.BoxGeometry(sx, sy, sz), mat(c));
      m.castShadow = m.receiveShadow = true;
      parent.add(m);
      return m;
    };
    const T = W.TABLE;
    const top = box(T.maxX - T.minX, 0.04, T.maxZ - T.minZ, 0x6b5a45);
    top.material = new THREE.MeshStandardMaterial({ color: 0x6b5a45, roughness: 0.62 }); // matte wood-tone top
    top.position.set(0, T.top - 0.02, (T.minZ + T.maxZ) / 2);
    const steel = new THREE.MeshStandardMaterial({ color: 0x8a8f94, roughness: 0.35, metalness: 0.9 });
    for (const lx of [T.minX + 0.03, T.maxX - 0.03]) for (const lz of [T.minZ + 0.03, T.maxZ - 0.03]) {
      const leg = new THREE.Mesh(new THREE.CylinderGeometry(0.015, 0.015, T.top - 0.04, 16), steel);
      leg.position.set(lx, (T.top - 0.04) / 2, lz);
      leg.castShadow = true;
      scene.add(leg);
    }

    // Unitree G1 (29 DoF + 5-finger Inspire hands) built from its URDF meshes (assets/g1, BSD-3, Unitree Robotics).
    // Each link mesh is placed from core/g1.js forward kinematics every frame; only arms and fingers move.
    scene.add(new THREE.HemisphereLight(0xdfe8ff, 0x1a1f1d, 0.45));
    const G = CR.g1, GM = CR.G1_MODEL;
    // G1 finish, matched part by part to Unitree's official product photos: satin brushed-aluminium shells
    // (arms, thighs, shins, torso), matte black actuators and structure (pelvis, waist, hip joints, wrist mount,
    // feet), whole Dex hand in matte black (palm and fingers), gloss-black face visor.
    const silver = new THREE.MeshPhysicalMaterial({ color: 0xc6c9d1, roughness: 0.44, metalness: 0.62, clearcoat: 0.2, clearcoatRoughness: 0.55 });
    const black = new THREE.MeshPhysicalMaterial({ color: 0x1b1c1f, roughness: 0.55, metalness: 0.3, clearcoat: 0.1, clearcoatRoughness: 0.6 });
    const handBlack = new THREE.MeshStandardMaterial({ color: 0x17181b, roughness: 0.72, metalness: 0.08 });
    // one hand material per side, so the hand the policy is using can glow (left = L_*, right = R_* links)
    const handMat = { left: handBlack.clone(), right: handBlack.clone() };
    const ACTIVE_GLOW = 0x0c2405; // a faint green tint: marks the active hand without hiding its detail
    const HAND_LINK = /^[LR]_/;
    const BLACK_LINK = /^(pelvis|pelvis_contour_link|waist_yaw_link|waist_roll_link|.*_hip_pitch_link|.*_hip_roll_link|.*_wrist_yaw_link|.*_ankle_roll_link)$/;
    const partMaterial = (link) => (link === 'head_link' ? visor : HAND_LINK.test(link) ? handMat[link[0] === 'L' ? 'left' : 'right'] : BLACK_LINK.test(link) ? black : silver);
    const visor = new THREE.MeshPhysicalMaterial({ color: 0x050607, roughness: 0.08, metalness: 0.2, clearcoat: 1, clearcoatRoughness: 0.03 });
    const b64 = (s) => Uint8Array.from(atob(s), (ch) => ch.charCodeAt(0)).buffer;
    const geoCache = {};
    function geometry(name) {
      if (geoCache[name]) return geoCache[name];
      const raw = new Int16Array(b64(GM.meshes[name].p)), pos = new Float32Array(raw.length);
      for (let i = 0; i < raw.length; i++) pos[i] = raw[i] * GM.unit;
      const g = new THREE.BufferGeometry();
      g.setAttribute('position', new THREE.BufferAttribute(pos, 3));
      g.setIndex(new THREE.BufferAttribute(new Uint16Array(b64(GM.meshes[name].i)), 1));
      return (geoCache[name] = toCreasedNormals(g, CREASE));
    }
    const linkMeshes = [];
    for (const [link, vis] of Object.entries(GM.urdf.links)) {
      if (!vis) continue;
      const mesh = new THREE.Mesh(geometry(vis.mesh), partMaterial(link));
      mesh.matrixAutoUpdate = false;
      mesh.castShadow = mesh.receiveShadow = true;
      scene.add(mesh);
      linkMeshes.push({ link, mesh, origin: G.model().M.urdf.links[link].origin });
    }
    const M4 = new THREE.Matrix4(), O4 = new THREE.Matrix4();
    let armQ = { left: null, right: null };
    function poseG1(q) {
      const T = G.fk(q);
      for (const { link, mesh, origin } of linkMeshes) {
        M4.set(...T[link]);
        O4.set(...origin);
        mesh.matrix.multiplyMatrices(M4, O4);
      }
    }
    poseG1(G.stanceQ());
    const v3 = (p) => new THREE.Vector3(p.x, p.y, p.z);

    let binMeshes = [], cubeMeshes = [], pathLines = [];
    function buildEpisodeMeshes(world) {
      for (const m of [...binMeshes, ...cubeMeshes]) {
        scene.remove(m);
        m.traverse((o) => {
          if (o.geometry) o.geometry.dispose();
          if (o.material) o.material.dispose();
        });
      }
      const B = W.BIN, outer = B.inner + B.wall;
      binMeshes = world.bins.map((bin) => {
        const g = new THREE.Group();
        g.position.set(bin.x, T.top, bin.z);
        box(outer * 2, B.floor, outer * 2, HEX[bin.color], g).position.y = B.floor / 2;
        for (const s of [-1, 1]) {
          box(B.wall, B.height, outer * 2, HEX[bin.color], g).position.set(s * (B.inner + B.wall / 2), B.height / 2, 0);
          box(outer * 2, B.height, B.wall, HEX[bin.color], g).position.set(0, B.height / 2, s * (B.inner + B.wall / 2));
        }
        scene.add(g);
        return g;
      });
      cubeMeshes = world.cubes.map((c) => {
        const m = new THREE.Mesh(new RoundedBoxGeometry(W.CUBE, W.CUBE, W.CUBE, 3, 0.004), mat(HEX[c.color])); // real blocks have eased edges
        m.castShadow = m.receiveShadow = true;
        scene.add(m);
        return m;
      });
    }

    // The real 7-DoF G1 arm follows the sim's grasp point (IK warm-started from the last frame).
    function syncG1(robot, world, hints) {
      const q = G.stanceQ();
      for (const arm of RB.ARMS) {
        const ee = RB.fk(arm, robot.q[arm]).ee;
        // warm-started from the last frame (6 iterations, 4 mm is invisible); the very first frame solves fully
        const sol = G.solveArm(arm, ee, armQ[arm], armQ[arm] ? 6 : 80, 4e-3, hints && hints[arm]);
        armQ[arm] = Object.fromEntries(G.armNames(arm).map((n) => [n, sol.q[n]]));
        Object.assign(q, armQ[arm]);
        const held = world.cubes.find((c) => c.heldBy === arm);
        // a held cube stops each finger where it touches; an empty hand curls freely
        Object.assign(q, held ? G.graspHand(arm, q, robot.grip[arm], { pos: held.pos, rot: held.rot, half: W.CUBE / 2 }) : G.handQ(arm, robot.grip[arm]));
      }
      poseG1(q);
    }

    // Denoise trace: one ghost path of the active hand per flow step (faint noise -> solid action).
    function syncTrace(call) {
      for (const l of pathLines) {
        scene.remove(l);
        l.geometry.dispose();
        l.material.dispose();
      }
      pathLines = [];
      const arm = call && call.meta.task && call.meta.task.arm;
      if (!arm) return;
      call.meta.trace.forEach((chunk, k, all) => {
        if (k < all.length - 1) return; // only the final denoised path; intermediate steps read as debug clutter
        const pts = chunk.map((row) => v3(RB.fk(arm, RB.fromAction43(row).q[arm]).ee));
        const last = k === all.length - 1;
        const material = new THREE.LineBasicMaterial({ color: last ? 0xbaf56c : 0x72dfe0, transparent: true, opacity: 0.35 });
        const line = new THREE.Line(new THREE.BufferGeometry().setFromPoints(pts), material);
        scene.add(line);
        pathLines.push(line);
      });
    }

    let lastWorld = null, lastCall = null;
    function sync(ep) {
      if (ep.world !== lastWorld) {
        lastWorld = ep.world;
        buildEpisodeMeshes(ep.world);
      }
      ep.world.cubes.forEach((c, i) => {
        cubeMeshes[i].position.set(c.pos.x, c.pos.y, c.pos.z);
        if (c.rot) cubeMeshes[i].quaternion.set(c.rot.x, c.rot.y, c.rot.z, c.rot.w); // physics orientation
      });
      syncG1(ep.robot, ep.world, ep.armHint); // armHint: the Human arm view's elbow/forearm directions
      const active = ep.lastCall && ep.lastCall.meta.task && ep.lastCall.meta.task.arm;
      for (const side of ['left', 'right']) handMat[side].emissive.setHex(side === active ? ACTIVE_GLOW : 0x000000);
      if (ep.lastCall !== lastCall) {
        lastCall = ep.lastCall;
        syncTrace(ep.lastCall);
      }
    }

    function resize() {
      const w = container.clientWidth, h = Math.round(w * 0.6);
      renderer.setSize(w, h);
      camera.aspect = w / h;
      camera.updateProjectionMatrix();
    }
    function render() {
      controls.update();
      renderer.render(scene, camera);
    }
    // Pointer picking for drag-and-drop disturbances (indices match world.cubes).
    const ray = new THREE.Raycaster(), ndc = new THREE.Vector2();
    function aim(clientX, clientY) {
      const r = renderer.domElement.getBoundingClientRect();
      ndc.set(((clientX - r.left) / r.width) * 2 - 1, -((clientY - r.top) / r.height) * 2 + 1);
      ray.setFromCamera(ndc, camera);
    }
    function pickCube(clientX, clientY) {
      aim(clientX, clientY);
      const hit = ray.intersectObjects(cubeMeshes, false)[0];
      return hit ? cubeMeshes.indexOf(hit.object) : -1;
    }
    const dragPlane = new THREE.Plane(new THREE.Vector3(0, 1, 0), -(T.top + W.CUBE / 2));
    function tablePoint(clientX, clientY) {
      aim(clientX, clientY);
      const p = ray.ray.intersectPlane(dragPlane, new THREE.Vector3());
      return p ? { x: p.x, z: p.z } : null;
    }
    const setOrbit = (on) => (controls.enabled = !!on);
    resize();
    addEventListener('resize', resize);
    return { sync, render, canvas: renderer.domElement, pickCube, tablePoint, setOrbit };
  }

  CR.viewer = { init };
})();
