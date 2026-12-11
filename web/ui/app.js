// CODE RED simulation page controller: live episode loop, 100-episode batch, exports.
(function () {
  const CR = globalThis.CR;
  const $ = (id) => document.getElementById(id);
  const DT = 1 / CR.world.SIM_HZ;
  const MAX_STEPS_PER_FRAME = 240;
  const BATCH_SIZE = 100;
  const EPISODES_PER_TICK = 4;
  const D = CR.runner.DEFAULTS;
  const scale = (k) => ({ perceptionNoise: D.perceptionNoise * k, calibrationBias: D.calibrationBias * k, policyResidual: D.policyResidual * k });
  const PRESETS = { zero: scale(0), nominal: scale(1), degraded: scale(2), stress: scale(3) };

  const state = { ep: null, running: false, speed: 1, acc: 0, logged: 0, batch: null, viewer: null, recorder: null };

  const options = () => ({ ...PRESETS[$('preset').value], instruction: $('instruction').value.trim() || CR.runner.DEFAULT_INSTRUCTION });
  const seedValue = () => {
    const n = Number.parseInt($('seed').value, 10);
    return Number.isFinite(n) ? n >>> 0 : 1847;
  };

  function download(name, blob) {
    const a = document.createElement('a');
    a.href = URL.createObjectURL(blob);
    a.download = name;
    a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 1000);
  }

  // opts defaults to the current UI settings; batch-row replays pass the batch's own settings.
  function startEpisode(seed, opts = options()) {
    if (state.recorder && state.recorder.state === 'recording') state.recorder.stop();
    state.ep = CR.runner.createEpisode(seed, opts);
    state.running = true;
    state.acc = 0;
    state.logged = 0;
    $('log').replaceChildren();
    state.drag = null;
    $('bump').disabled = $('throwBack').disabled = false;
    $('plan').textContent = state.ep.plan.join(' → ');
    $('outcome').textContent = 'RUNNING';
    $('outcome').className = 'pill';
  }

  function appendEvents(ep) {
    const log = $('log');
    for (; state.logged < ep.events.length; state.logged++) {
      const e = ep.events[state.logged];
      const row = document.createElement('div');
      row.className = 'ev ev-' + e.type;
      row.textContent = `${e.t.toFixed(2)}s  ${e.type.padEnd(9)} ${e.color || ''} ${e.arm ? '(' + e.arm + ')' : ''} ${e.reason || e.kind || ''}`;
      log.append(row);
    }
    log.scrollTop = log.scrollHeight;
  }

  function updateMetrics(ep) {
    const m = ep.lastCall && ep.lastCall.meta;
    $('m-time').textContent = ep.world.t.toFixed(2) + ' s';
    $('m-calls').textContent = ep.policyCalls;
    $('m-lat').textContent = m ? m.latencyMs.toFixed(2) + ' ms' : '—';
    $('m-phase').textContent = m ? m.phase : '—';
    // the default camera faces the robot, so its left hand is on the right of the screen
    $('m-task').textContent = m && m.task ? `${m.task.color} · robot's ${m.task.arm} hand (${m.task.arm === 'left' ? 'right' : 'left'} of screen, glowing)` : '—';
    const placed = ep.world.cubes.filter((c) => ep.plan.includes(c.color) && CR.world.cubeInBin(ep.world, c)).length;
    $('m-placed').textContent = `${placed} / ${ep.plan.length}`;
  }

  // Observation2D: what the mock policy was handed, drawn in head-camera pixel space.
  function drawObservation(ep) {
    const cv = $('obs2d'), g = cv.getContext('2d');
    g.fillStyle = '#0b100f';
    g.fillRect(0, 0, cv.width, cv.height);
    if (!ep.lastObs) return;
    const sx = cv.width / 640, sy = cv.height / 480, css = { red: '#ff6b5e', blue: '#5f9dff', yellow: '#f2cf5b' };
    for (const d of ep.lastObs['video.ego_view'].detections) {
      const [u, v] = d.uv, s = d.kind === 'bin' ? 26 : 12;
      g.strokeStyle = g.fillStyle = css[d.color];
      if (d.kind === 'bin') g.strokeRect(u * sx - s / 2, v * sy - s / 2, s, s);
      else g.fillRect(u * sx - s / 2, v * sy - s / 2, s, s);
      g.font = '10px monospace';
      g.fillText(`${d.kind}:${d.color}`, u * sx + s / 2 + 3, v * sy + 3);
    }
  }

  // Run a disturbance; if it reopened a finished episode, restart the loop and the status pill.
  function disturb(fn) {
    const ep = state.ep;
    if (!ep) return;
    const wasDone = ep.done;
    if (fn(ep) && wasDone && !ep.done) {
      state.running = true;
      state.acc = 0;
      $('outcome').textContent = 'RUNNING';
      $('outcome').className = 'pill';
    }
  }

  function finishEpisode(ep) {
    state.running = false;
    const r = CR.runner.result(ep);
    if (!r.success) $('bump').disabled = $('throwBack').disabled = true; // a failed episode can't be revived
    $('outcome').textContent = r.success ? 'SUCCESS' : 'FAIL · ' + r.failure;
    $('outcome').className = 'pill ' + (r.success ? 'ok' : 'bad');
    state.exportSource = 'episode';
    const rec = state.recorder;
    if (rec) setTimeout(() => rec.state === 'recording' && rec.stop(), 250);
  }

  function frame(now) {
    requestAnimationFrame(frame);
    const ep = state.ep;
    const dt = Math.min(0.1, (now - (state.last || now)) / 1000);
    state.last = now;
    if (ep && state.running) {
      state.acc += dt * state.speed;
      let n = 0;
      while (state.acc >= DT && !ep.done && n++ < MAX_STEPS_PER_FRAME) {
        CR.runner.stepEpisode(ep);
        state.acc -= DT;
      }
      if (ep.done) finishEpisode(ep);
    }
    if (ep) {
      appendEvents(ep);
      updateMetrics(ep);
      drawObservation(ep);
      if (state.viewer) state.viewer.sync(ep);
    }
    if (state.viewer) state.viewer.render();
  }

  function renderBatch(batch) {
    const s = batch.summary;
    $('b-rate').textContent = (s.successRate * 100).toFixed(0) + '%';
    $('b-obj').textContent = (s.objectSuccessRate * 100).toFixed(1) + '%';
    $('b-time').textContent = s.meanSimTime.toFixed(1) + ' s';
    $('b-miss').textContent = s.meanGraspMisses.toFixed(2);
    $('b-lat').textContent = s.meanLatencyMs.toFixed(2) + ' ms';
    $('b-fail').textContent = Object.entries(s.failures).map(([k, v]) => `${k}: ${v}`).join(', ') || 'none';
    const body = $('episodes');
    body.replaceChildren(...batch.episodes.map((e) => {
      const tr = document.createElement('tr');
      const cells = [e.seed, e.success ? 'PASS' : 'FAIL', Object.values(e.perObject).filter(Boolean).length + '/' + Object.keys(e.perObject).length, e.simTime.toFixed(1), e.policyCalls, e.misses, e.failure || ''];
      for (const c of cells) tr.append(Object.assign(document.createElement('td'), { textContent: c }));
      tr.className = e.success ? '' : 'fail';
      tr.title = 'Replay this seed live';
      tr.onclick = () => startEpisode(e.seed, state.batch.opts);
      return tr;
    }));
  }

  function runBatch() {
    const seedBase = seedValue(), opts = options(), episodes = [];
    $('batch').disabled = true;
    const tick = () => {
      for (let i = 0; i < EPISODES_PER_TICK && episodes.length < BATCH_SIZE; i++) episodes.push(CR.runner.runEpisode(seedBase + episodes.length, opts));
      $('b-progress').textContent = `${episodes.length} / ${BATCH_SIZE}`;
      if (episodes.length < BATCH_SIZE) return setTimeout(tick, 0);
      state.batch = { episodes, summary: CR.runner.summarize(episodes), seedBase, opts };
      state.exportSource = 'batch';
      renderBatch(state.batch);
      $('batch').disabled = false;
    };
    tick();
  }

  function exportManifest() {
    let b = state.exportSource === 'batch' ? state.batch : null;
    if (state.exportSource === 'episode' && state.ep && state.ep.done) {
      const r = CR.runner.result(state.ep);
      b = { episodes: [r], summary: CR.runner.summarize([r]), seedBase: r.seed, opts: state.ep.opts };
    }
    if (!b) return;
    const m = CR.runner.manifest(b, b.seedBase, b.opts);
    download(`code-red-manifest-${b.seedBase}.json`, new Blob([JSON.stringify(m, null, 2)], { type: 'application/json' }));
  }

  function recordEpisode() {
    if (!state.viewer || !window.MediaRecorder || state.recorder) return;
    const chunks = [], seed = seedValue();
    let rec;
    try {
      rec = new MediaRecorder(state.viewer.canvas.captureStream(30), { mimeType: 'video/webm' });
    } catch (err) {
      $('record').textContent = 'WebM recording not supported here: ' + err.message;
      return;
    }
    rec.ondataavailable = (e) => e.data.size && chunks.push(e.data);
    rec.onstop = () => {
      state.recorder = null;
      $('record').textContent = 'Record episode (WebM)';
      download(`code-red-episode-${seed}.webm`, new Blob(chunks, { type: 'video/webm' }));
    };
    startEpisode(seed); // before rec.start(): startEpisode stops any active recording
    rec.start();
    state.recorder = rec;
    $('record').textContent = 'Recording… (stops at episode end)';
  }

  // Drag any free cube in the 3D view: pointermove calls moveCube, pointerup drops it.
  function bindDrag() {
    const cv = state.viewer.canvas, v = state.viewer;
    cv.addEventListener('pointerdown', (e) => {
      if (e.button !== 0 || !e.isPrimary) return; // right/middle buttons stay with OrbitControls
      const ep = state.ep, i = ep ? v.pickCube(e.clientX, e.clientY) : -1;
      if (i < 0 || ep.done && !ep.success) return;
      const color = ep.world.cubes[i].color, p = v.tablePoint(e.clientX, e.clientY);
      if (!p || !CR.interact.moveCube(ep, color, p)) return; // robot-held cube: refused, orbit stays on
      state.drag = color;
      v.setOrbit(false);
      e.stopImmediatePropagation(); // OrbitControls never sees a cube grab, so the camera doesn't swing
      cv.setPointerCapture(e.pointerId);
    }, { capture: true });
    cv.addEventListener('pointermove', (e) => {
      const p = state.drag && v.tablePoint(e.clientX, e.clientY);
      if (p) CR.interact.moveCube(state.ep, state.drag, p);
    });
    const end = () => {
      v.setOrbit(true); // always, so orbit can't stay off if an episode restarted mid-drag
      if (!state.drag) return;
      const color = state.drag;
      state.drag = null;
      disturb((ep) => CR.interact.dropCube(ep, color));
    };
    cv.addEventListener('pointerup', end);
    cv.addEventListener('pointercancel', end);
  }

  function bind() {
    $('bump').onclick = () => disturb((ep) => CR.interact.bumpGrasp(ep));
    $('throwBack').onclick = () => disturb((ep) => CR.interact.throwBack(ep));
    $('run').onclick = () => startEpisode(seedValue());
    $('pause').onclick = () => state.ep && !state.ep.done && (state.running = !state.running);
    $('speed').onchange = (e) => (state.speed = Number(e.target.value));
    $('batch').onclick = runBatch;
    $('export').onclick = exportManifest;
    $('record').onclick = recordEpisode;
    $('instruction').value = CR.runner.DEFAULT_INSTRUCTION;
    $('policy-card').textContent = CR.groot.MODEL_CARD.disclaimer;
  }

  async function boot() {
    bind();
    try {
      state.viewer = await CR.viewer.init($('viewport'));
      bindDrag();
    } catch (err) {
      const msg = Object.assign(document.createElement('p'), { textContent: '3D view unavailable (Three.js CDN or WebGL not available). Live sim, batch and exports still work. ' + err.message });
      $('viewport').append(msg);
      $('record').disabled = true;
    }
    startEpisode(seedValue());
    requestAnimationFrame(frame);
  }
  boot();
})();
