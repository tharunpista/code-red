# CODE RED — H2R-SORT Simulation

**Run it as a desktop app:** double-click `Start-CodeRed.bat` (it installs dependencies on first run), or run `npm install` once and then `npm start`. The window opens on the simulator; **View → Human-video pipeline** (Ctrl+2) switches views, and Ctrl+1 comes back. The app (Electron, `app/main.js`) serves the project over a private `app://` scheme (pages live in `web/`) and uses the bundled Three.js in `node_modules`, so it runs offline. Double-clicking the HTML files no longer works, because browsers block module imports from `file://`.

The simulator runs a seeded table-top simulation in which a Unitree G1 humanoid (29 DoF + 5-finger Inspire hands, rendered from Unitree's own URDF and meshes) sorts red, blue and yellow cubes into matching bins. A **mock GR00T-N1.6-like policy** drives it. Success rates are computed from simulated state.

- `index.html` is the earlier scripted UI demo. Its motion is animated and its "86%" is hardcoded. Use `simulation.html` for any numbers.
- `recordings.html` is the standalone WebM/JSON recorder from the earlier package.

**The pipeline view is the PS-02 style human-video → robot pipeline.** It follows the team deck (`H2R_SORT_CodeRed_Template_BlockDiagram_Spaced.pptx`). Details are in the section below.

## Human-video pipeline (`pipeline.html`)

The organisers' Track 4 / PS-02 pages ([codered26.xyz](https://www.codered26.xyz/tracks/track-4/problems/ps-2)) link **no demo video and no dataset**. The brief asks teams to record their own 30–60 demos across 10 or more layouts. Until those exist, `web/core/human-demo.js` renders **30 synthetic human demo clips** (10 layouts × 3 takes, 10 fps, 320×240) with ground truth. "SYNTHETIC" is marked on every frame and in every export. You can also upload your own clip.

| Stage | What runs |
|---|---|
| 01 capture | Synthetic clip, or an uploaded video (decoded in the browser at 10 fps; never uploaded anywhere). |
| 02 calibrate | Four magenta fiducials at known metric positions give a homography. The camera pose comes from it plus intrinsics. One larger anchor marker fixes identity, and handedness fixes direction. For real video without markers, click 4 points instead. |
| 03 2D→3D | Colour-blob detection lifts cubes and the hand onto metric table planes. Scale comes from the fiducials. Height is **not observable** from one camera: resting cubes use their known centre height, and carried cubes use a 0.15 m prior. Segmentation is cube-first: a pick is a displacement over 8 cm, and its timing is walked back from there. Bin colours are read from pixels. |
| 04 retarget | Object-relative pick/place targets go to IK, with a residual check. Wrist motion is never copied into joints (the brief forbids it). |
| 05 gates | Perception (fiducial reprojection ≤ 3 px, rest-window coverage ≥ 0.8, hand present at the grasp), drop/wrong bin, IK residual, physics replay in the sim, and integrity (monotonic timestamps, finite values, shapes). Reason codes: `LOW_CONFIDENCE OCCLUSION IK_FAIL DROP OBJECT_DRIFT INVALID_SCHEMA`. `COLLISION` can't fire, because the robot's links have no collision model (cubes and the hand's palm box do; see Physics). |
| 06 package | In the view: LeRobot-v2-*style* JSON: `meta.info`, `tasks`, `modality`, a `rejected` list, and per-episode lineage (clip, frames, calibration) plus 20 Hz rows (`observation.state` 8-D, `action` 43-D). On disk, the real GR00T (parquet) and Isaac Lab (HDF5) formats come from the dataset export below. |
| 07 mock post-train | Gradient descent on NLL fits a softmax next-cube model: `-w·distance(previous bin, cube) + b[colour]`. It's trained three times on matched data: human-derived, scripted control, and shuffled-clip negative control. |
| 08 evaluate | 30 held-out seeds (9000–9029, disjoint from demo layouts 5000–5009). Reports cubes /90, full successes /30, drops, retries, time, falls (N/A, fixed base), and paired 95% CIs in percentage points. |
| 09 execute | The fake GR00T (base or adapted) runs a held-out seed in 3D. |

Measured results (nominal noise):
- **2D→3D:** the 24 clean clips recover rest poses within 1.5 mm; the demonstrated order is recovered in 30/30 clips, defect clips included.
- **Gates:** all 6 injected defects are rejected (camera bump → `LOW_CONFIDENCE`, occluder → `OCCLUSION`, fumbled drop → `DROP`), and all clean clips are accepted.
- **Training:**
  - Human data learns nearest-first (w ≈ 42/m) and changes the pick order on 47% of held-out seeds.
  - The scripted control reproduces the planner exactly.
  - The shuffled control learns nothing (NLL only falls from 0.90 to 0.83).
- **Human − scripted:** 0 pp success (both at ceiling), +0.03 s [−0.15, 0.21] time. That's a null result. With a mock policy it shows the harness works, not that the method works.

**Not a PS-02 submission.** PS-02 scores real Isaac Sim rollouts and a real GR00T N1.5/N1.6 checkpoint with training logs. This prototype shows the pipeline, gates, data contract and evaluation design.

## Robot model (Unitree G1)

GR00T N1.6 is a policy, not a robot. NVIDIA's N1.6 release shows it on the **Unitree G1** (its research page has G1 loco-manipulation demos, and its Isaac Lab-Arena G1 pick-and-place task uses N1.6), so that's the body shown here, with the 5-finger Inspire hands. The G1 is built from Unitree's published description: `g1_29dof_rev_1_0_with_inspire_hand_DFQ.urdf` (saved as `web/assets/g1/g1_inspire.urdf`) and its STL meshes, from `unitreerobotics/unitree_ros` at the commit in `web/assets/g1/SOURCE_COMMIT`, under BSD-3-Clause (full licence in `web/assets/g1/LICENSE`).

- **Meshes:** `node tools/pack-g1.js` packs them into `web/assets/g1/g1-model.js` (vertex clustering at 1 mm, 0.5 mm for the hands: 344k triangles, 4.1 MB) as a plain script. The logo mesh is left out.
- **Kinematics:** `web/core/g1.js` runs URDF forward kinematics, a 7-DoF arm IK with a fingers-forward-down preference and a natural-posture preference, and Inspire finger closing (6 actuated joints per hand; the distal joints follow the URDF mimic couplings). The rendered hand tracks the sim's grasp point within 4 mm, at about 8 ms per frame in Node. The 43-D action layout keeps 7 hand slots per side.
- **World scale:** the table, bins and spawn area are scaled to the G1's real reach (shoulder at 1.06 m, about 0.45 m to the grasp point). The robot faces +z, so its left arm is at +x.
- **What moves:** the legs and waist hold a fixed standing stance (fixed base). Only the arms and hands move. There is no balance and no collision between robot links.
- **Rest pose:** an idle arm rests with its upper arm down and its hand by the waist, in front of the table edge (0.81 m), rather than held up in front of the chest.
- **Look:** crease-aware normals (seams sharper than 30° stay hard), image-based studio lighting with ACES tone mapping, and the URDF's own two-tone scheme as materials (satin covers, titanium structure, dark waist and wrist housings, rubberised fingers, gloss-black visor).

## Physics

`web/core/physics.js` is a small rigid-body engine for the cubes, written for this project with no dependency. Each cube has position, velocity, orientation and spin under gravity. Sequential-impulse contacts with Coulomb friction (μ 0.5) and restitution (0.3) act against the floor, the table, every bin floor and wall, and the other cubes. It runs 8 substeps per 60 Hz step and is deterministic, so a seed replays exactly. `web/core/physics-grasp.js` adds the robot-hand side.

- **Free cubes** fall, bounce, tumble, slide and stack. A cube that hits a bin rim can bounce out or land in the next bin; only a cube resting inside its own bin counts.
- **Arm joints** (`robot.js`) are a PD servo with limits, not constant-velocity motion: critically damped (ω 120 rad/s), acceleration capped at 100 rad/s², speed at 2.2 rad/s, semi-implicit integration at 240 Hz. A step command ramps velocity up and down with no overshoot (test bound: under 2%). The gripper has its own servo (ω 100, 120/s², 5/s). The planners in `fake-groot.js` and `teach.js` roll out the same `servoArm`, so their model matches the plant. The runner blends each 20 Hz action waypoint linearly over its three sim steps.
- **Grasp** is compliant and friction-limited, not a weld. A held cube is a dynamic body pulled to the grasp point by a critically damped spring (ω 70 rad/s), with its orientation held by an angular spring toward the one it had at grasp. The spring force is capped at μ·grip force (0.9 × 2.5 N × finger closure, about 28 m/s² of cube acceleration). Gravity acts, so the weight shows as a ~2 mm sag; in steady transport the cube lags the grasp point by under 2 mm. A hard enough acceleration (for example a step command 12 cm upward) pulls the cube out of the fingers: the runner logs a `slip`, the cube falls under physics, and the policy re-grasps it. `bumpGrasp` breaks the grip with an impulse and logs a `bump`. A cube held by the user (drag) stays kinematic.
- **Alignment:** the closing fingers take a cube only if it is between them: under 16 mm horizontally and 20 mm vertically from the grasp point (`ALIGN` in `runner.js`), and still within `graspTol`. Otherwise a `miss` is logged, with the offsets.
- **Hand collider:** each hand has a kinematic 4 × 3 × 4 cm palm box centred 4.8 cm above the grasp point, moving with the hand's velocity. It pushes free cubes it sweeps into. Its underside is 8 mm above a correctly gripped cube's top, so grasping from above never touches it. The fingers themselves have no collider, so a closing hand at cube height does not nudge a cube it misses; the palm does when it sweeps into one.
- **Fingers:** in the 3D view each Inspire finger curls until it touches the held cube, then stops, so fingers never pass through it.
- **Hand choice and grasp shape:** the hand nearer the cube does the pick (both G1 arms reach every bin), latched once chosen so camera noise near the midline can't swap hands mid-reach. The G1 hand grasps from the side: fingers forward and nearly level, palm rolled partly down, the cube seated at the finger roots so the middle, ring and pinky fingers curl around it and stop on its faces. Over 5 checked episodes no finger point goes below the tabletop (lowest 2.5–8 mm above it).
- **Not modelled:** the arm links and fingers don't collide with anything (only the palm box does), the grip force is a single number (no per-finger contact), and the hand has no orientation, so the cube's wobble is its own.

Measured with the same seeds (100 episodes from seed 1847; stress = perception noise, calibration bias and policy residual all 3× default):

| | before (kinematic, welded grasp) | after |
|---|---|---|
| nominal success | 100% | 100% |
| zero noise | 100% | 100% |
| degraded ×2 | 97% | 100% |
| stress ×3 | 74% | 89% |
| taught skill (`evaluateSkill`, nominal) | 100% | 100% |
| mean episode time, nominal | 7.37 s | 7.40 s |
| 100-episode nominal batch, Node | about 1.5–1.7 s | about 2.6–2.9 s |
| bump 15 steps after the first grasp, 200 seeds | 198/200 | 200/200 |

Two perception changes were needed to keep the stress rate up once the grasp needed real alignment (without them stress was 51%). The mock policy now averages a still cube's detections (exponential moving average, restarted when it jumps), and it estimates the camera's extrinsic bias from the robot's own hands: the observation has a `detection.hands` entry (each hand's grasp point seen by the head camera, same noise model and the same bias as the cube detections), and the policy subtracts the mean gap to the hand's known joint-state position. Without this self-calibration, stress success falls to about 51%, so it carries much of the stress result. A grasp needs the cube within 16 mm sideways and 8 mm vertically of the grip point (8 mm is the gap between a cube top and the palm, so a grasped cube never starts inside the palm). `teach.js` also re-picks its target at every imagined step now; before, it could imagine re-grasping a cube it had just released.

## Dataset export (GR00T + Isaac Lab)

This runs the same pipeline on all 30 clips and saves every stage to `data/export/` (gitignored). **View → Dataset export** (Ctrl+6) shows the result. The view replays each clip's human video next to its robot camera, plots raw against processed data and the supervision signal, and shows gate results, file layout and validation.

**In the app:** open View → Dataset export (Ctrl+6) and press **Generate dataset**. It takes about a minute and shows progress, then reloads with the new data. `Start-CodeRed.bat` sets up the Python environment it needs (`tools/groot_export/.venv`) on first run. You can set `CODE_RED_PYTHON` to use another Python that has the packages. The same thing from a terminal:

```
node tools/export-dataset.js                                 # stage 1: pipeline -> data/staging
python tools/groot_export/export.py --overwrite              # stage 2: -> data/export + validation
python -m pytest -q tools/groot_export                       # needs: pip install -r tools/groot_export/requirements.txt
```

| Path | Contents |
|---|---|
| `raw/human_demos/clip_NNN/` | `video.mp4` (the human demo, 10 fps), `ground_truth.parquet` (simulator truth for hand, cubes and phase), `meta.json` (layout, seed, injected defects, `synthetic: true`). |
| `processed/human_demos/clip_NNN/` | `track.parquet` (the 2D→3D hand and cube tracks), `reconstruction.json` (calibration, rest poses, order, bins, targets), `detections.json`. |
| `processed/groot_lerobot/` | LeRobot v2.1 plus `meta/modality.json`, accepted episodes only. 20 Hz parquet: `observation.state` float32[8] and `action` float32[43] (the robot supervision). Video key `observation.images.scene_cam`. `stats.json` is included. Splits: `train` holds layouts 0–7 and `val` holds layouts 8–9, so the held-out layouts don't overlap. `modality.json` declares only the arm and hand action groups, because legs and waist are constant on the fixed base. |
| `processed/isaaclab/dataset.hdf5` | Isaac Lab `HDF5DatasetFileHandler` layout: `format_version=1` (XYZW quaternions), `data/demo_N/{actions, processed_actions, obs/{joint_pos, cube_*_pos}, initial_state, states}`, with `num_samples`, `success`, `seed` and `clip_id` attributes, and `total`/`env_args` on `data`. |
| `validation/` | `gates.json` (every clip's four gates and reason codes). `report.json` (982 checks): a structural diff against NVIDIA's `cube_to_bowl_5` sample (copied in `tools/groot_export/reference/`), lengths, indices and timestamps, video frames per row, recomputed stats, state↔action tracking and joint limits, byte equality between HDF5 and parquet, and confirmation that every injected defect was rejected. |

Limits:
- The robot camera is the pipeline's raster camera with stick arms, not an Isaac Sim render.
- `joint_position` in the HDF5 is the 8-D reduced state, not the G1's full joint list.
- Cube orientation isn't recorded, so it's written as identity.
- No real GR00T loader has been run on the output; the reference diff stands in for one.

## Body mocap (real video → 3D body + hands)

**View → Body mocap** (Ctrl+3) runs two Google MediaPipe models (Apache-2.0) on real video, on the CPU: Pose Landmarker (33 body keypoints, head to feet) and Hand Landmarker (21 keypoints per hand). Sources: 8 downloaded real clips (`web/assets/videos/`: 3 full-body exercise clips, CC BY 3.0, and 5 sign-language/hand clips), any video file you open, or the webcam. It draws the keypoints on the frame and shows a rotatable 3D skeleton: the body in metres around the hips, with each hand attached at the body's wrist. **Export 3D track** saves every frame (body + hands) as JSON. On the squat clip the body was tracked in 100% of frames at ~100 ms per frame (pose + hands together). Distance from the camera isn't measured, and the model guesses limbs that are out of frame. Hands alone were tracked in 78% of frames of the sign-language sample; fast motion, blur and hidden fingers are where it misses. Body keypoints are not yet fed into the robot (the Teach view uses the hand).

## Teach by demonstration (RGB mocap → skill → physics sim)

**View → Teach by demonstration** (Ctrl+4). Start the webcam (or open a video). A virtual table with cubes and bins is drawn over the image. Pinch (thumb to index) over a cube, carry it to the bin of the same colour and open your hand: the cube follows your fingers. **Record** a few demonstrations on different layouts, then **Train**. `web/core/teach.js` segments each demo into grasp/release events (pinch hysteresis), matches them to cubes and bins, and learns a skill: carry speed, the sideways shape of the carry path, the release offset from the bin centre, and your colour order. **Run** executes that skill with the simulated G1 in the physics sim on a new layout; **Evaluate** runs 50 new layouts and compares with the scripted baseline. Demos and the skill can be saved as JSON.

Honest scope: hand tracking is real (MediaPipe). The table mapping is a fixed full-frame mapping, not a calibrated table. Height can't be measured from one camera, so the robot carries at a fixed safe height. The "skill" is a small set of learned parameters, not a neural network. With 3 scripted test demos it sorts 100% of 50 layouts; real webcam demos are untested so far.

## Human arm (move the robot with your own arms)

**View → Human arm** (Ctrl+5). The robot follows as soon as the webcam is on. At a close laptop camera, where only your head, shoulders and hands are in view, each robot arm is driven by **Hand Landmarker**. Its sideways and vertical position comes from where your hand is relative to your shoulder, scaled by your shoulder width. Forward and back come from how big your hand looks compared with your shoulders. Pose places arms that are cut off at the chest badly, even at high confidence, so Pose arm joints count only when they're inside the picture. **Table control** (the default mode; **Mimic arms** is the other): one hand moves the robot hand over the table like a mouse. Left and right in the picture move it across the table, and raising your hand reaches farther. Both are measured in shoulder widths, so your distance from the camera doesn't matter. The arm nearer the point does the work, and the arm holding a cube keeps it. The commanded hand is kept within 2 cm of the real hand, because webcam jitter otherwise shakes a held cube out of the grip. A test sorts all three cubes in the physics sim from a hand position that's ±2% of the frame off, with no pinch. **Grab assist** (on by default): near a cube (within 10 cm, full pull inside 6 cm) the robot hand lines up over it, lowers, closes and lifts by itself. A held cube is carried above the bin walls, and near its own bin (12 cm, full inside 8 cm) the hand moves over the bin and lets go. With grab assist off, pinch or press Space to grip. `test/teleop.test.js` checks that an operator who aims 4 cm off the cube and 6 cm off the bin, and never pinches, sorts the cube with the assist and misses without it. Start the webcam and press **Calibrate**: hold still with both arms in view for 3 seconds (it measures your arm length; any pose works). MediaPipe Pose tracks your shoulders, elbows and wrists, and `web/core/teleop.js` puts the G1's hand where your wrist is relative to your shoulder, scaled by your arm length vs the G1's 0.48 m reach and smoothed, so the robot arm points the way yours does. Your left arm drives the robot's left arm. A pinch (thumb to index, from Hand Landmarker) closes the robot hand. Targets are kept within reach and never below a cube's centre over the table. The robot, grasps and cubes run in the same physics simulation, with one 60 Hz step of control lag. The 3D view is from straight behind the robot so left and right match your mirrored webcam image. An arm is followed only while its shoulder, elbow and wrist are visible to the camera; otherwise the robot arm relaxes to rest (the page shows "not in view"), because MediaPipe guesses arms that are out of frame. With a laptop camera at a desk that usually means sitting back so your elbows and hands are in view.

Tested: `test/teleop.test.js` checks the calibration, direction mapping (toward camera = forward, up = up, your left = robot left), clamping, grip hysteresis, and that an operator driving one hand picks the red cube and drops it in its bin in the physics sim. Checked on real footage: MediaPipe Pose run on the four frontal clips in `web/assets/videos/` (sign language and a hand wave), fed frame by frame through this mapping and the robot IK. With calibration done mid-clip, the robot's shoulder→hand direction matches the person's shoulder→wrist direction at cosine 1.00 median and 0.99 worst case. The earlier relative mapping, which tied the calibration pose to a fixed ready pose, scored 0.75 median and −0.01 worst. The whole arm follows too: your upper-arm and forearm directions are passed to the G1's 7-joint arm solve, so its elbow and wrist copy yours while the hand stays on its target. On the same clips the upper-arm direction match went from 0.77 to 0.96 median (worst 5%: 0.34 to 0.78), and the hand error stayed 0 mm. The physics control arm still uses the 3-joint abstraction, so the elbow pose is visual and doesn't change what the robot can grasp. It assumes you face the camera. Not yet tested with a live person on a webcam.

## Real pick-and-place data (not in git)

`data/costar/` holds a 127 MB subset of the JHU CoSTAR Block Stacking Dataset (CC BY 4.0, see `data/costar/ATTRIBUTION.md`): 12 preview videos and 3 full episodes of a real robot picking and placing red, blue, yellow and green blocks, with RGB + depth frames, camera intrinsics, joint angles, gripper state and object poses. It is real robot data, not human video. `data/` is git-ignored because of its size; re-download from the Internet Archive if needed.

## Live interaction

`web/core/interact.js` lets a judge disturb a running episode in the simulator; the policy re-observes and recovers on its own. Disturbances are seeded (episode seed plus a disturbance counter) and logged as `disturbance` events.

- **Bump the grasp:** knocks the held cube out of the hand with a ~0.5 m/s sideways push, a 0.4 m/s pop and some spin. It never knocks the cube backward, because behind the bins is out of the G1's reach. In a 600-run sweep (200 seeds × 3 bump timings) the robot recovered in 598; the other 2 cubes left the table.
- **Throw a sorted cube back:** tosses a cube from its bin onto a free spot of the spawn area. A finished (successful) episode resumes with 15 s more time and logs a `resume` event. A failed episode can't be revived.
- **Drag a cube:** drag any cube the robot is not holding in the 3D view; it is carried above the bin walls and dropped as a free body when you let go (release speed capped at 0.4 m/s). Dropping it after a success reopens the episode. The policy cannot see or grasp a cube while you hold it.
- **Table depth:** the table now extends 19 cm behind the bins (0.84 × 0.54 m). With the old 5 cm, a cube dropped on a bin's back rim toppled off the table (96 of 676 test drops); now 0 of 676 do.

## What is real and what is mock

| Part | Status |
|---|---|
| World | A real (simple) simulation: a seeded 60 Hz loop, gravity on falling cubes, and support from table, bin floor, bin rim and stacked cubes. |
| Robot | A fixed-base upper body with two 3-DOF arms and grippers. It has analytic IK, joint limits and PD servo dynamics with velocity and acceleration limits. |
| Grasping | A cube is gripped only if it is between the closing fingers (16 mm horizontal, 20 mm vertical, 22 mm overall). It is then held by a friction-limited spring and can slip. Otherwise the event is logged as a `miss`. |
| Success | Read from the final state: each cube must be resting inside its own bin, below the rim. |
| Policy | **Mock.** No neural net, no NVIDIA weights. Only a GR00T-style *interface shape* is imitated (not verified against the real Isaac-GR00T configs). |
| Physics engine / Isaac Sim | **Not used.** Cubes have their own small rigid-body solver (see Physics), and the hand's palm box pushes them, but the arm links don't collide. |

## Mock GR00T (`web/core/fake-groot.js`)

The policy entry point is `policy.get_action(obs)` (alias `getAction`). It returns `action` (16 × 43) plus per-part slices `action.left_arm`, `action.right_hand`, etc. The observation dict uses GR00T-style keys:
- `video.ego_view` holds head-camera detections with Observation2D pixel coordinates and Pose3D positions.
- `state.left_arm`, `state.right_arm`, `state.left_hand` and `state.right_hand` hold joint and gripper state, with `state.*_arm_vel` and `state.*_hand_vel` for their velocities.
- `detection.hands` holds each hand's grasp point as the head camera sees it (noisy and biased like the cubes).
- `annotation.human.task_description` holds the language instruction.

Each call works in two stages:
- **"System 2"**: parses the instruction into an ordered colour plan. Changing the text changes the pick order and which cubes are in scope.
- **"System 1"**: rolls a scripted IK expert forward 16 steps. It then runs 4 flow-matching-style Euler steps from seeded noise toward that reference, plus a small residual error, and returns a **16 × 43 action chunk**.

The sim executes 8 of the 16 actions at 20 Hz, then queries the policy again (receding horizon). Latency is measured, not invented.

43-D action layout (G1-style): legs `0–11`, waist `12–14`, left arm `15–21`, right arm `22–28`, left hand `29–35`, right hand `36–42`. The mock drives shoulder pitch, shoulder yaw, elbow and the hand blocks. Every other DoF is held at home.

## Where failures come from

There are three noise sources, each on its own RNG stream:
- per-query perception noise
- a per-episode camera calibration bias
- policy residual error

The page has presets for these. Measured over 100 episodes from seed 1847:

| preset | task success | grasp misses / ep |
|---|---|---|
| zero | 100% | 0 |
| nominal | 100% | 0.07 (recovered by re-grasping) |
| degraded ×2 | 100% | 1.1 |
| stress ×3 | 89% | 7.0 |

## Evidence contract

`Observation2D → Pose3D → SkillEvents → Action43D → EpisodeResult`

**Export JSON manifest** downloads a file with:
- the seed, the noise and tolerance settings, the 43-D layout and the policy disclaimer
- the summary and every episode with its events

Re-running the same seed and settings reproduces it exactly; only wall-clock latency differs.

## Files

```
Start-CodeRed.bat         double-click launcher (installs on first run, then starts the app)
app/main.js               Electron desktop app: window, menu, app:// file server
web/simulation.html       simulator page
web/pipeline.html         human-video → robot pipeline page
web/core/world.js         scene, RNG, success check
web/core/physics.js       rigid-body cube physics (gravity, friction, restitution, tumbling, stacking)
web/core/robot.js         FK/IK, limits, 43-D action layout
web/core/fake-groot.js    mock policy
web/core/runner.js        episode loop, grasp contact, events, batch, manifest
web/core/interact.js      live disturbances: bump, throw back, drag
web/core/g1.js            Unitree G1 URDF kinematics, 7-DoF arm IK, Inspire 5-finger hands
web/core/raster.js        look-at camera + tiny RGBA rasterizer (same frames in browser and Node)
web/core/human-demo.js    synthetic human demo clips with ground truth and injected defects
web/core/lift3d.js        detection, fiducial calibration, 2D→3D lifting, cube-first segmentation
web/core/h2r.js           gates, retargeting, replay, dataset packaging, mock post-training, evaluation
web/ui/viewer.js          3D view + denoise trace
web/ui/app.js             controls, live loop, batch, exports, WebM recording
web/ui/recon-view.js      3D reconstruction view
web/ui/pipeline.js        pipeline page controller
web/mocap.html            body + hand mocap view (real video → 3D keypoints)
web/ui/mocap.js           MediaPipe pose + hand tracking, 2D overlay, 3D body skeleton, JSON export
web/teach.html            teach-by-demonstration view
web/ui/teach.js           webcam demos on a virtual table, train, run/evaluate in the sim
web/core/teach.js         demo segmentation, task matching, skill learning, skill policy, evaluation
web/human-arm.html        human-arm teleoperation view
web/ui/human-arm.js       webcam pose + pinch -> live G1 arm control in the physics sim
web/core/teleop.js        arm retargeting (calibration, mapping, clamping, grip) and the teleop policy
web/assets/g1/            vendored G1 URDF, meshes, licence; g1-model.js is generated by tools/pack-g1.js
tools/pack-g1.js          mesh packer (node tools/pack-g1.js 1)
docs/archive/             earlier prototypes, kept for reference
test/*.test.js       node --test (run in this folder; no dependencies)
```

Present it as a prototype/emulator. Never present it as Isaac Sim, GR00T or real-robot results.
