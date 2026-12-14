// Dataset export stage 1: the staged files the Python GR00T / Isaac Lab writer depends on.
// Run from the code-red folder: node --test
const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');
const zlib = require('node:zlib');
const { stageClip, STATE_NAMES } = require('../tools/export-dataset.js');
const CR = globalThis.CR;

const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'cr-stage-'));
test.after(() => fs.rmSync(dir, { recursive: true, force: true }));

test('an accepted clip stages raw, processed, episode and one robot frame per 20 Hz row', () => {
  const d = path.join(dir, 'clip_000');
  const summary = stageClip(d, 0);
  assert.equal(summary.accepted, true);
  const ep = JSON.parse(fs.readFileSync(path.join(d, 'episode.json')));
  assert.equal(ep.scene.length, ep.rows.length, 'one cube-pose record per row');
  assert.deepEqual(Object.keys(ep.scene[0]).sort(), ['blue', 'red', 'yellow']);
  assert.equal(ep.rows[0]['observation.state'].length, STATE_NAMES.length);
  const { w, h } = CR.demo.IMG;
  const robot = zlib.gunzipSync(fs.readFileSync(path.join(d, 'robot_frames.rgb.gz')));
  assert.equal(robot.length, ep.rows.length * w * h * 3);
  const human = zlib.gunzipSync(fs.readFileSync(path.join(d, 'human_frames.rgb.gz')));
  assert.equal(human.length, summary.human_frames * w * h * 3);
});

test('a rejected clip still stages raw + processed data but no robot frames', () => {
  const d = path.join(dir, 'clip_014');
  const summary = stageClip(d, 14); // camera bump -> LOW_CONFIDENCE
  assert.equal(summary.accepted, false);
  assert.ok(summary.reasons.includes('LOW_CONFIDENCE'));
  assert.ok(fs.existsSync(path.join(d, 'human_frames.rgb.gz')));
  assert.ok(fs.existsSync(path.join(d, 'processed.json')));
  assert.ok(!fs.existsSync(path.join(d, 'robot_frames.rgb.gz')));
});

test('robot-camera frame draws the arms from observation.state, not a blank image', () => {
  const state = [0.3, -1.6, 1.8, -0.3, -1.6, 1.8, 0, 1];
  const cubes = { red: [0.1, 0.775, 0.3], blue: [-0.1, 0.775, 0.3], yellow: [0, 0.775, 0.25] };
  const a = CR.robotView.renderRobotFrame(['red', 'blue', 'yellow'], state, cubes);
  const b = CR.robotView.renderRobotFrame(['red', 'blue', 'yellow'], state.map((v, i) => (i === 1 ? -1.0 : v)), cubes);
  assert.equal(a.w * a.h * 4, a.data.length);
  assert.notDeepEqual(a.data, b.data, 'moving a joint must change the frame');
});
