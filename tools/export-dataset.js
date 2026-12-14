// Stage 1 of the dataset export: run the real H2R pipeline headless on every demo clip and stage each
// stage's output (raw clip + frames, processed reconstruction, gates, 20 Hz robot rows + robot-camera frames).
// Stage 2 (tools/groot_export/export.py) writes GR00T LeRobot v2.1 parquet/mp4 and Isaac Lab HDF5 from this.
//   node tools/export-dataset.js [stagingDir] [clipCount]
const fs = require('node:fs');
const path = require('node:path');
const zlib = require('node:zlib');
for (const f of ['world', 'robot', 'fake-groot', 'runner', 'raster', 'human-demo', 'lift3d', 'h2r', 'robot-view']) require(`../web/core/${f}.js`);
const CR = globalThis.CR;

const CLIPS = 30; // 10 layouts x 3 takes, as in the pipeline view
const STATE_NAMES = ['left_shoulder_yaw', 'left_shoulder_pitch', 'left_elbow', 'right_shoulder_yaw', 'right_shoulder_pitch', 'right_elbow', 'left_grip', 'right_grip'];

function rgb(frames) {
  const { w, h } = frames[0], out = Buffer.alloc(frames.length * w * h * 3);
  let o = 0;
  for (const img of frames) for (let i = 0; i < img.data.length; i += 4) { out[o++] = img.data[i]; out[o++] = img.data[i + 1]; out[o++] = img.data[i + 2]; }
  return zlib.gzipSync(out);
}

function stageClip(dir, index) {
  const clip = CR.demo.makeClip(index);
  const humanFrames = clip.gt.map((_, k) => CR.demo.renderFrame(clip, k));
  const recon = CR.h2r.processFrames(humanFrames, { fps: clip.fps, intr: CR.h2r.intrinsics(CR.demo.IMG.w, CR.demo.IMG.h, CR.demo.IMG.f) });
  const ep = CR.h2r.buildEpisode({ clip, recon }, 'human');
  fs.mkdirSync(dir, { recursive: true });
  fs.writeFileSync(path.join(dir, 'clip.json'), JSON.stringify(clip));
  fs.writeFileSync(path.join(dir, 'human_frames.rgb.gz'), rgb(humanFrames));
  const { cal, ...processed } = recon; // cal holds the solver's matrices; calibration has the reported numbers
  fs.writeFileSync(path.join(dir, 'processed.json'), JSON.stringify(processed));
  fs.writeFileSync(path.join(dir, 'episode.json'), JSON.stringify(ep));
  if (ep.rows && ep.rows.length) {
    const frames = ep.rows.map((r, k) => CR.robotView.renderRobotFrame(recon.bins, r['observation.state'], ep.scene[k]));
    fs.writeFileSync(path.join(dir, 'robot_frames.rgb.gz'), rgb(frames));
  }
  return { clip_id: clip.clipId, accepted: ep.accepted, reasons: ep.reasons, rows: ep.rows ? ep.rows.length : 0, human_frames: humanFrames.length };
}

function main() {
  const staging = path.resolve(process.argv[2] || path.join(__dirname, '..', 'data', 'staging'));
  const n = Number(process.argv[3] || CLIPS);
  if (!Number.isInteger(n) || n < 1) throw new Error('clipCount must be a positive integer');
  // staging is deleted and rebuilt, so only ever delete a directory this script created
  const MARKER = path.join(staging, '.code_red_staging');
  if (fs.existsSync(staging) && fs.readdirSync(staging).length && !fs.existsSync(MARKER)) {
    throw new Error(`refusing to delete ${staging}: it was not created by export-dataset.js`);
  }
  fs.rmSync(staging, { recursive: true, force: true });
  fs.mkdirSync(staging, { recursive: true });
  fs.writeFileSync(MARKER, '');
  const clips = [];
  for (let i = 0; i < n; i++) {
    clips.push(stageClip(path.join(staging, 'clip_' + String(i).padStart(3, '0')), i));
    process.stdout.write(`\r${i + 1}/${n} clips staged`);
  }
  process.stdout.write('\n');
  const manifest = {
    task: CR.h2r.TASK, control_hz: CR.groot.CONTROL_HZ, demo_fps: CR.demo.FPS, image: { w: CR.demo.IMG.w, h: CR.demo.IMG.h },
    state_names: STATE_NAMES, action_layout: CR.robot.LAYOUT, action_dim: CR.robot.ACTION_DIM, joint_limits: CR.robot.LIMITS,
    robot_type: 'unitree_g1_29dof_inspire (fixed base, mock control)', synthetic: true, clips,
  };
  fs.writeFileSync(path.join(staging, 'manifest.json'), JSON.stringify(manifest, null, 2));
  console.log(`accepted ${clips.filter((c) => c.accepted).length}/${n} -> ${staging}`);
}

if (require.main === module) main();
module.exports = { stageClip, STATE_NAMES };
