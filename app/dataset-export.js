// Runs the two-stage dataset export from inside the app (main process), streaming progress.
// Stage 1 (Node, forked): tools/export-dataset.js -> data/staging. Stage 2 (Python): tools/groot_export/export.py.
const { fork, spawn, spawnSync } = require('child_process');
const fs = require('fs');
const path = require('path');

const DEPS_CHECK = 'import h5py, pyarrow, pandas, numpy, cv2';

function venvPython(root) {
  const venv = path.join(root, 'tools', 'groot_export', '.venv');
  return process.platform === 'win32' ? path.join(venv, 'Scripts', 'python.exe') : path.join(venv, 'bin', 'python');
}

// First Python that can import the exporter's dependencies, or null.
function findPython(root) {
  const candidates = [process.env.CODE_RED_PYTHON, venvPython(root), 'python', 'python3', 'py'].filter(Boolean);
  for (const exe of candidates) {
    if (path.isAbsolute(exe) && !fs.existsSync(exe)) continue;
    const r = spawnSync(exe, ['-c', DEPS_CHECK], { cwd: root, windowsHide: true, timeout: 60000 });
    if (r.status === 0) return exe;
  }
  return null;
}

function stage1(root, clips, onProgress) {
  return new Promise((resolve, reject) => {
    const args = [path.join(root, 'data', 'staging')].concat(clips ? [String(clips)] : []);
    const child = fork(path.join(root, 'tools', 'export-dataset.js'), args, { cwd: root, silent: true });
    let err = '';
    child.stdout.on('data', (b) => {
      const m = String(b).match(/\d+\/\d+ clips staged/g);
      if (m) onProgress({ stage: 'pipeline', text: `Running the pipeline: ${m[m.length - 1]}` });
    });
    child.stderr.on('data', (b) => { err += b; });
    child.on('error', reject);
    child.on('exit', (code) => (code === 0 ? resolve() : reject(new Error(`pipeline stage failed (${code}): ${err.trim().slice(-600)}`))));
  });
}

function stage2(root, python, onProgress) {
  return new Promise((resolve, reject) => {
    const child = spawn(python, [path.join(root, 'tools', 'groot_export', 'export.py'), '--overwrite'], { cwd: root, windowsHide: true });
    let out = '', err = '';
    child.stdout.on('data', (b) => {
      out += b;
      const lines = String(b).trim().split(/\r?\n/);
      onProgress({ stage: 'export', text: 'Writing GR00T + Isaac Lab files: ' + lines[lines.length - 1] });
    });
    child.stderr.on('data', (b) => { err += b; });
    child.on('error', reject);
    // exit 1 = files written but some validation checks failed: still a result worth showing
    child.on('exit', (code) => (code === 0 || code === 1
      ? resolve({ validationPassed: code === 0, log: out.trim().split(/\r?\n/).slice(-5) })
      : reject(new Error(`export stage failed (${code}): ${err.trim().slice(-600)}`))));
  });
}

async function runExport(root, { clips, onProgress = () => {} } = {}) {
  const python = findPython(root);
  if (!python) {
    throw new Error('No Python with numpy, pandas, pyarrow, h5py and opencv was found. Close the app and run '
      + 'Start-CodeRed.bat once (it sets this up), or set CODE_RED_PYTHON to a Python that has them.');
  }
  onProgress({ stage: 'pipeline', text: 'Running the pipeline on the demo clips…' });
  await stage1(root, clips, onProgress);
  const result = await stage2(root, python, onProgress);
  return { ...result, python };
}

module.exports = { runExport, findPython, venvPython };
