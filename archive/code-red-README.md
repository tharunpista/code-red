# CODE RED — H2R-SORT Synthetic Evidence Package

Open `index.html` in a browser for the connected workflow: upload/select a video, analyze it, generate the simulated 3D scene, transfer the skill, and run the humanoid replay.

Open `recordings.html` for the standalone WebM and JSON evidence recorder.

This is a browser-only emulator. It demonstrates the requested pick-and-place task:

- three colored objects (red, blue, yellow)
- three matching bins
- pick → transport → place → stack sequence
- synchronized 2D observation and pseudo-3D pose views
- interactive Three.js/WebGL scene with orbit camera controls
- simplified human skeleton and G1-inspired articulated humanoid
- synchronized grasp, lift, transport, place and release animation
- 100 deterministic synthetic episodes
- episode table, metrics, event log, and JSON manifest export

The results are not Isaac Sim, GR00T, physics, or robot-training results. They are synthetic software evidence and must be presented to judges as a prototype/emulator. The dashboard labels this explicitly.

## Evidence contract

`Observation2D → Pose3D → SkillEvents → Action43D → EpisodeResult`

The main page uses Three.js from a CDN at runtime; it requires browser network access for the Three.js module. The recorder page uses browser `MediaRecorder` to create local WebM files.
