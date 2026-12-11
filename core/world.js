// CODE RED world: seeded table-top scene with 3 cubes and 3 bins; cube dynamics live in core/physics.js.
// Classic script: attaches to globalThis.CR in the browser, module.exports in Node.
(function () {
  const CR = (globalThis.CR = globalThis.CR || {});
  if (typeof module !== 'undefined' && !CR.physics) require('./physics.js'); // browser pages load it by <script>

  const SIM_HZ = 60;
  const GRAVITY = 9.81;
  // Scaled to the Unitree G1's reach (shoulder at 1.06 m, ~0.45 m to the grasp point): see core/g1.js.
  const TABLE = { minX: -0.42, maxX: 0.42, minZ: 0.08, maxZ: 0.62, top: 0.75 }; // 19 cm behind the bins, so a cube toppling off a back rim stays on the table
  const CUBE = 0.05; // edge length (m)
  const BIN = { inner: 0.05, wall: 0.008, height: 0.06, floor: 0.008, z: 0.37, xs: [-0.16, 0, 0.16] };
  const COLORS = ['red', 'blue', 'yellow'];
  const SPAWN = { minX: -0.18, maxX: 0.18, minZ: 0.19, maxZ: 0.26, minGap: 0.09 };

  // mulberry32: tiny deterministic PRNG so every episode replays exactly from its seed.
  function rng(seed) {
    let a = seed >>> 0;
    const next = () => {
      a = (a + 0x6d2b79f5) >>> 0;
      let t = a;
      t = Math.imul(t ^ (t >>> 15), t | 1);
      t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
    const gauss = () => {
      const u = Math.max(next(), 1e-12);
      return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * next());
    };
    return { next, gauss, range: (lo, hi) => lo + (hi - lo) * next() };
  }

  function shuffled(list, r) {
    const out = list.slice();
    for (let i = out.length - 1; i > 0; i--) {
      const j = Math.floor(r.next() * (i + 1));
      [out[i], out[j]] = [out[j], out[i]];
    }
    return out;
  }

  function spawnCubes(r) {
    const placed = [];
    for (const color of COLORS) {
      let p;
      do {
        p = { x: r.range(SPAWN.minX, SPAWN.maxX), y: TABLE.top + CUBE / 2, z: r.range(SPAWN.minZ, SPAWN.maxZ) };
      } while (placed.some((q) => Math.hypot(q.pos.x - p.x, q.pos.z - p.z) < SPAWN.minGap));
      placed.push({ color, pos: p, rot: { x: 0, y: 0, z: 0, w: 1 }, vel: [0, 0, 0], spin: [0, 0, 0], heldBy: null, resting: true });
    }
    return placed;
  }

  function makeWorld(seed) {
    const r = rng(seed);
    const binColors = shuffled(COLORS, r);
    const bins = binColors.map((color, i) => ({ color, x: BIN.xs[i], z: BIN.z }));
    return { seed, t: 0, step: 0, cubes: spawnCubes(r), bins };
  }

  const binFor = (world, color) => world.bins.find((b) => b.color === color);
  const inside = (p, bin, half) => Math.abs(p.x - bin.x) < half && Math.abs(p.z - bin.z) < half;

  // Advance cube rigid-body physics one fixed step (core/physics.js). Held cubes are positioned by the caller.
  function stepWorld(world, dt) {
    CR.physics.step(world, dt);
    world.t += dt;
    world.step += 1;
  }

  // Success is read from state: resting, not held, inside its own colour's bin, below the rim.
  function cubeInBin(world, cube) {
    const bin = binFor(world, cube.color);
    return !cube.heldBy && cube.resting && inside(cube.pos, bin, BIN.inner) && cube.pos.y < TABLE.top + BIN.height;
  }

  CR.world = { SIM_HZ, GRAVITY, TABLE, CUBE, BIN, SPAWN, COLORS, rng, makeWorld, stepWorld, binFor, cubeInBin };
  if (typeof module !== 'undefined') module.exports = CR;
})();
