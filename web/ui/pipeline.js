// pipeline.html controller: clip playback + 2D overlays, 2D->3D view, gates/dataset, mock training,
// matched evaluation, and the fake GR00T executing on a held-out seed.
(function () {
  const CR = globalThis.CR, H = CR.h2r, D = CR.demo, $ = (id) => document.getElementById(id);
  const N_CLIPS = 30, UPLOAD_FPS = 10, UPLOAD_MAX_S = 30, UPLOAD_W = 320;
  const CSS = { red: '#ff6b5e', blue: '#5f9dff', yellow: '#f2cf5b', skin: '#e0aa87', fid: '#e628dc' };
  const ARM_CSS = { human: '#baf56c', scripted: '#72dfe0', shuffled: '#ff7067' };
  const state = { source: null, k: 0, playing: true, acc: 0, last: 0, processed: new Map(), datasets: null, trained: null, noise: {}, exec: null, recorder: null, clicks: null };
  const views = { recon: null, robot: null };
  const off = document.createElement('canvas');

  function download(name, blob) {
    const a = Object.assign(document.createElement('a'), { href: URL.createObjectURL(blob), download: name });
    a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 1000);
  }

  const processedClip = (i) => {
    if (!state.processed.has(i)) state.processed.set(i, H.processClip(D.makeClip(i)));
    return state.processed.get(i);
  };

  function showSource(src) {
    state.source = src;
    state.clicks = null;
    state.k = 0;
    state.playing = true;
    if (views.recon) views.recon.load(src.recon, src.clip);
    const r = src.recon;
    $('reconInfo').textContent = r.ok ? `fiducial reproj ${r.calibration.reprojRmsePx}px · order ${r.order.join('>')}` : r.reason;
  }

  function loadClip(i) {
    const p = processedClip(i);
    $('clipSel').value = i;
    showSource({ kind: 'synthetic', clip: p.clip, recon: p.recon, frames: p.clip.gt.length, frame: (k) => D.renderFrame(p.clip, k) });
    $('calibHint').textContent = `${p.clip.clipId} · layout ${p.clip.layout} · defects: ${Object.entries(p.clip.flags).filter(([, v]) => v).map(([k]) => k).join(', ') || 'none'}`;
  }

  // ---- 2D panel ----
  function drawOverlay(g, sx, sy, det, src) {
    if (!det) return;
    g.lineWidth = 2;
    for (const [color, c] of Object.entries(det.cubes)) {
      if (!c) continue;
      g.strokeStyle = CSS[color];
      g.strokeRect(c[0] * sx - 9, c[1] * sy - 9, 18, 18);
    }
    g.strokeStyle = CSS.fid;
    for (const f of det.fiducials) g.strokeRect(f[0] * sx - 6, f[1] * sy - 6, 12, 12);
    if (det.hand) {
      g.strokeStyle = CSS.skin;
      g.beginPath();
      g.arc(det.hand[0] * sx, det.hand[1] * sy, 12, 0, 2 * Math.PI);
      g.stroke();
    }
    const phase = src.clip && src.clip.gt[state.k] ? src.clip.gt[state.k].phase : '';
    g.fillStyle = 'rgba(8,11,11,.75)';
    g.fillRect(0, 0, 640, 22);
    g.fillStyle = '#f2d98b';
    g.font = '12px monospace';
    g.fillText(`${src.kind === 'synthetic' ? 'SYNTHETIC DEMO' : 'UPLOADED VIDEO'} · ${src.clip ? src.clip.clipId : src.name} · t=${(state.k / (src.clip ? src.clip.fps : UPLOAD_FPS)).toFixed(1)}s ${phase}`, 8, 15);
  }

  function draw2D() {
    const src = state.source;
    if (!src) return;
    const img = src.frame(state.k), cv = $('cv2d'), g = cv.getContext('2d');
    off.width = img.w;
    off.height = img.h;
    off.getContext('2d').putImageData(new ImageData(img.data, img.w, img.h), 0, 0);
    cv.height = Math.round((640 * img.h) / img.w);
    g.drawImage(off, 0, 0, cv.width, cv.height);
    drawOverlay(g, cv.width / img.w, cv.height / img.h, src.recon.dets && src.recon.dets[state.k], src);
    if (state.clicks) {
      g.fillStyle = CSS.fid;
      state.clicks.forEach(([u, v], i) => g.fillText(String(i + 1), (u * cv.width) / img.w, (v * cv.height) / img.h));
    }
  }

  // ---- uploaded video: extract frames, auto-calibrate from magenta markers, else 4 clicks ----
  async function extractFrames(file) {
    const video = Object.assign(document.createElement('video'), { muted: true, src: URL.createObjectURL(file) });
    await new Promise((ok, fail) => Object.assign(video, { onloadedmetadata: ok, onerror: () => fail(new Error('cannot decode this video')) }));
    const w = UPLOAD_W, h = Math.round((UPLOAD_W * video.videoHeight) / video.videoWidth), c = Object.assign(document.createElement('canvas'), { width: w, height: h }), g = c.getContext('2d');
    const frames = [];
    for (let t = 0; t < Math.min(video.duration, UPLOAD_MAX_S); t += 1 / UPLOAD_FPS) {
      video.currentTime = t;
      await new Promise((ok) => (video.onseeked = ok));
      g.drawImage(video, 0, 0, w, h);
      frames.push({ w, h, data: g.getImageData(0, 0, w, h).data });
      $('calibHint').textContent = `decoding ${frames.length} frames…`;
    }
    URL.revokeObjectURL(video.src);
    return frames;
  }

  async function onUpload(file) {
    try {
      const frames = await extractFrames(file);
      const intr = H.intrinsics(frames[0].w, frames[0].h, 0.8 * frames[0].w); // shortcut: assumed ~65° phone FOV; calibrate intrinsics for real use
      const run = (manualCorners) => H.processFrames(frames, { fps: UPLOAD_FPS, intr, manualCorners });
      const src = { kind: 'upload', name: file.name, frames: frames.length, frame: (k) => frames[k], recon: run(), run };
      showSource(src);
      if (!src.recon.ok) {
        state.clicks = [];
        $('calibHint').textContent = 'No 4 magenta markers found. Click the 4 markers on your table: anchor (far-left), far-right, near-right, near-left (0.76 m × 0.34 m apart).';
      } else $('calibHint').textContent = `${file.name}: ${frames.length} frames, auto-calibrated. Untested on real footage.`;
    } catch (err) {
      $('calibHint').textContent = 'Upload failed: ' + err.message;
    }
  }

  function onCanvasClick(e) {
    if (!state.clicks || !state.source || state.source.kind !== 'upload') return;
    const img = state.source.frame(0), cv = $('cv2d');
    state.clicks.push([(e.offsetX / cv.clientWidth) * img.w, (e.offsetY / cv.clientHeight) * img.h]);
    if (state.clicks.length < 4) return;
    const src = { ...state.source, recon: state.source.run(state.clicks) };
    showSource(src);
    if (!src.recon.ok) state.clicks = []; // let the user click the 4 markers again
    $('calibHint').textContent = src.recon.ok ? 'Calibrated from clicks.' : 'Calibration failed: ' + src.recon.reason + ' (click the 4 markers again)';
  }

  // ---- gates, datasets ----
  function restErrMm(p) {
    if (!p.recon.ok) return '—';
    return Math.max(...p.clip.initialCubes.map((c) => {
      const r = p.recon.cubes[c.color].rest0;
      return r ? Math.hypot(r.x - c.pos.x, r.z - c.pos.z) * 1000 : Infinity;
    })).toFixed(1);
  }

  function renderGates() {
    const eps = state.datasets.human.episodes;
    $('gates').replaceChildren(...eps.map((e, i) => {
      const p = processedClip(i), tr = document.createElement('tr');
      const cells = [e.clip_id, e.accepted ? 'ACCEPT' : 'REJECT', e.reasons.join(', '), p.recon.ok ? p.recon.order.join('>') : '—', restErrMm(p), p.recon.ok ? p.recon.calibration.maxFiducialRmsPx : '—'];
      for (const c of cells) tr.append(Object.assign(document.createElement('td'), { textContent: c }));
      tr.className = e.accepted ? '' : 'rej';
      tr.onclick = () => loadClip(i);
      return tr;
    }));
  }

  function processAll() {
    $('processAll').disabled = true;
    let i = 0;
    const tick = () => {
      processedClip(i++);
      $('progress').textContent = `perception ${i}/${N_CLIPS}`;
      if (i < N_CLIPS) return setTimeout(tick, 0);
      const list = [...Array(N_CLIPS).keys()].map(processedClip);
      state.datasets = { human: H.buildDataset(list, 'human'), scripted: H.buildDataset(list, 'scripted'), shuffled: H.buildDataset(list, 'shuffled') };
      const m = state.datasets.human.meta;
      $('progress').textContent = `${m.info.total_episodes} accepted · ${m.rejected.length} rejected · ${m.info.total_frames} robot frames`;
      renderGates();
      $('processAll').disabled = false;
      $('exportDs').disabled = false;
      $('train').disabled = false;
    };
    tick();
  }

  // ---- training ----
  function drawLoss(results) {
    const cv = $('loss'), g = cv.getContext('2d'), pad = 30;
    g.fillStyle = '#0b100f';
    g.fillRect(0, 0, cv.width, cv.height);
    const maxLoss = Math.max(...Object.values(results).flatMap((r) => r.log.map((l) => l.loss)));
    g.font = '11px monospace';
    Object.entries(results).forEach(([arm, r], j) => {
      g.strokeStyle = g.fillStyle = ARM_CSS[arm];
      g.beginPath();
      r.log.forEach((l, i) => {
        const x = pad + (i / (r.log.length - 1)) * (cv.width - 2 * pad), y = cv.height - pad - (l.loss / maxLoss) * (cv.height - 2 * pad);
        if (i) g.lineTo(x, y);
        else g.moveTo(x, y);
      });
      g.stroke();
      g.fillText(`${arm}: NLL ${r.log[0].loss} → ${r.log.at(-1).loss}`, pad + 4, 16 + j * 14);
    });
    g.fillStyle = '#899690';
    g.fillText('gradient steps →', cv.width - 130, cv.height - 8);
  }

  function train() {
    state.trained = {};
    for (const src of ['human', 'scripted', 'shuffled']) state.trained[src] = H.train(state.datasets[src]);
    drawLoss(state.trained);
    $('theta').textContent = Object.entries(state.trained).map(([k, r]) => `${k.padEnd(9)} w=${r.theta.w.toFixed(1)}/m  b=${JSON.stringify(Object.fromEntries(Object.entries(r.theta.b).map(([c, v]) => [c, +v.toFixed(2)])))}  (${r.decisions} decisions, ${r.episodes} episodes)`).join('\n') + '\nw>0 = prefers the cube nearest the bin just used (nearest-first); b = colour preference.';
    $('evaluate').disabled = false;
  }

  // ---- evaluation ----
  function noiseFor(k) {
    const d = CR.runner.DEFAULTS;
    return { perceptionNoise: d.perceptionNoise * k, calibrationBias: d.calibrationBias * k, policyResidual: d.policyResidual * k };
  }

  function evaluate() {
    $('evaluate').disabled = true;
    $('diffs').textContent = 'running 4 × 30 episodes…';
    setTimeout(() => {
      state.noise = noiseFor(Number($('evalNoise').value));
      const t = state.trained, ev = H.evaluate({ base: null, human: t.human.theta, scripted: t.scripted.theta, shuffled: t.shuffled.theta }, state.noise);
      $('evalBody').replaceChildren(...Object.entries(ev.arms).map(([arm, a]) => {
        const s = a.summary, tr = document.createElement('tr');
        for (const c of [arm, `${s.cubesPlaced}/${s.cubeOpportunities}`, `${s.fullSuccesses}/30`, s.meanDrops, s.meanGraspMisses, s.meanSimTime, s.falls, `${Math.round(s.orderChangedVsBase * 100)}%`]) tr.append(Object.assign(document.createElement('td'), { textContent: c }));
        return tr;
      }));
      const f = (d) => `${d.mean} [${d.ci95.join(', ')}]`;
      $('diffs').textContent = `human − scripted: success ${f(ev.humanMinusControl.successPP)} pp · time ${f(ev.humanMinusControl.simTimeS)} s\nhuman − shuffled: success ${f(ev.humanMinusShuffled.successPP)} pp · time ${f(ev.humanMinusShuffled.simTimeS)} s\n95% CI, paired over seeds ${ev.seeds.join('–')}, normal approximation. Mock policy: the outcome follows from how the mock was built; a harness demo, not evidence.`;
      $('evaluate').disabled = false;
    }, 30);
  }

  // ---- fake GR00T execution ----
  function startExec() {
    const arm = $('execArm').value;
    if (arm !== 'base' && !state.trained) return ($('execStatus').textContent = 'train first (step 07)');
    const theta = arm === 'base' ? null : state.trained[arm].theta;
    state.exec = CR.runner.createEpisode(Number.parseInt($('execSeed').value, 10) >>> 0, { ...state.noise, theta });
  }

  function stepExec(dt) {
    const ep = state.exec;
    if (!ep) return;
    for (let n = Math.round(dt * CR.world.SIM_HZ); n > 0 && !ep.done; n--) CR.runner.stepEpisode(ep);
    const order = ep.events.filter((e) => e.type === 'grasp').map((e) => e.color).filter((c, i, a) => a.indexOf(c) === i).join('>');
    const m = ep.lastCall && ep.lastCall.meta;
    $('execStatus').textContent = ep.done ? `${ep.success ? 'SUCCESS' : 'FAIL ' + ep.failure} · ${ep.world.t.toFixed(1)}s · order ${order}` : `${m ? m.phase : ''} · ${ep.world.t.toFixed(1)}s · order ${order}`;
    if (views.robot) views.robot.sync(ep);
  }

  // ---- side-by-side 2D->3D recording ----
  const compose = Object.assign(document.createElement('canvas'), { width: 1280, height: 480 });
  function composeFrame() {
    const g = compose.getContext('2d');
    g.fillStyle = '#080b0b';
    g.fillRect(0, 0, 1280, 480);
    g.drawImage($('cv2d'), 0, 0, 640, 480 * Math.min(1, $('cv2d').height / 480));
    if (views.recon) g.drawImage(views.recon.canvas, 640, 0, 640, 480);
    g.fillStyle = '#f2d98b';
    g.font = '13px monospace';
    g.fillText('SYNTHETIC · 2D input → 3D reconstruction (CODE RED H2R-SORT prototype)', 650, 470);
  }

  function record() {
    if (state.recorder || !views.recon || !window.MediaRecorder) return;
    let rec;
    try {
      rec = new MediaRecorder(compose.captureStream(20), { mimeType: 'video/webm' });
    } catch (err) {
      $('reconInfo').textContent = 'WebM recording not supported: ' + err.message;
      return;
    }
    const chunks = [], name = state.source.clip ? state.source.clip.clipId : 'upload';
    rec.ondataavailable = (e) => e.data.size && chunks.push(e.data);
    rec.onstop = () => {
      state.recorder = null;
      $('record').textContent = 'Record 2D→3D side-by-side (WebM)';
      download(`h2r-2d-to-3d-${name}.webm`, new Blob(chunks, { type: 'video/webm' }));
    };
    state.k = 0;
    state.playing = true;
    rec.start();
    state.recorder = rec;
    $('record').textContent = 'Recording… (stops at clip end)';
  }

  function frame(now) {
    requestAnimationFrame(frame);
    const dt = Math.min(0.1, (now - (state.last || now)) / 1000);
    state.last = now;
    const src = state.source;
    if (src && state.playing && !state.clicks) {
      state.acc += dt;
      const fps = src.clip ? src.clip.fps : UPLOAD_FPS;
      while (state.acc >= 1 / fps) {
        state.acc -= 1 / fps;
        if (state.k + 1 >= src.frames) {
          if (state.recorder) state.recorder.stop();
          state.k = 0;
        } else state.k++;
      }
    }
    draw2D();
    if (views.recon) {
      views.recon.setFrame(state.k);
      views.recon.render();
    }
    stepExec(dt);
    if (views.robot) views.robot.render();
    if (state.recorder) composeFrame();
  }

  async function boot() {
    $('clipSel').replaceChildren(...[...Array(N_CLIPS).keys()].map((i) => Object.assign(document.createElement('option'), { value: i, textContent: 'clip_' + String(i).padStart(3, '0') })));
    $('clipSel').onchange = (e) => loadClip(Number(e.target.value));
    $('play').onclick = () => (state.playing = !state.playing);
    $('upload').onchange = (e) => e.target.files[0] && onUpload(e.target.files[0]);
    $('cv2d').onclick = onCanvasClick;
    $('processAll').onclick = processAll;
    $('exportDs').onclick = () => download(`h2r-dataset-${$('dsSource').value}.json`, new Blob([JSON.stringify(state.datasets[$('dsSource').value])], { type: 'application/json' }));
    $('train').onclick = train;
    $('evaluate').onclick = evaluate;
    $('exec').onclick = startExec;
    $('record').onclick = record;
    for (const [key, id, init] of [['recon', 'recon3d', () => CR.reconView.init($('recon3d'))], ['robot', 'robot3d', () => CR.viewer.init($('robot3d'))]]) {
      try {
        views[key] = await init();
      } catch (err) {
        $(id).append(Object.assign(document.createElement('p'), { textContent: '3D view unavailable (Three.js CDN or WebGL): ' + err.message }));
      }
    }
    loadClip(0);
    requestAnimationFrame(frame);
  }
  boot();
})();
