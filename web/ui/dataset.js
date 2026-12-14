// Dataset view: reads data/export/viewer.json (written by tools/groot_export/export.py) and replays each clip.
// Frames are re-rendered with the same core code the exporter used, so they match the saved mp4s.
(function () {
  const CR = globalThis.CR;
  const $ = (id) => document.getElementById(id);
  const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
  const COL = { lime: '#baf56c', cyan: '#72dfe0', muted: '#899690', line: '#2b3935', amber: '#f2d98b' };
  const GROUP = { groot: 'GR00T dataset', isaaclab: 'Isaac Lab HDF5', supervision: 'Robot supervision', gates: 'Gate outcomes', raw: 'Raw human demos', processed_human: 'Processed demos' };
  const SLOT = { yaw: 2, pitch: 0, elbow: 3 }; // state (yaw, pitch, elbow) -> 43-D arm block slot
  let V, clip, demoClip, t = 0, dur = 1, playing = false, last = 0;

  fetch('../data/export/viewer.json', { cache: 'no-store' })
    .then((r) => { if (!r.ok) throw new Error(r.status === 404 ? 'not generated yet' : `HTTP ${r.status}`); return r.json(); })
    .then((v) => { V = v; init(); })
    .catch((e) => { $('empty').hidden = false; $('emptyerr').textContent = 'data/export/viewer.json: ' + e.message; });

  // "Generate dataset": runs the export in the app's main process (app/dataset-export.js), then reloads.
  const status = (text, isError) => { $('genstatus').textContent = text; $('genstatus').classList.toggle('err', !!isError); };
  if (!window.codeRed) {
    $('generate').disabled = true;
    status('Open this view in the CODE RED app to generate the dataset.');
  } else {
    window.codeRed.onExportProgress((m) => status(m.text));
    $('generate').addEventListener('click', async () => {
      $('generate').disabled = true;
      playing = false;
      status('Starting…');
      try {
        const r = await window.codeRed.exportDataset();
        status(r.validationPassed ? 'Done: all validation checks passed. Reloading…' : 'Done, but some validation checks failed (see Validation). Reloading…', !r.validationPassed);
        setTimeout(() => location.reload(), 900);
      } catch (e) {
        status(String(e.message || e).replace(/^Error invoking remote method '[^']+': (Error: )?/, ''), true);
        $('generate').disabled = false;
      }
    });
  }

  function joints() {
    const out = [];
    ['left', 'right'].forEach((arm, k) => ['yaw', 'pitch', 'elbow'].forEach((j, sj) => out.push({
      label: `${arm} ${j}`, s: 3 * k + sj, a: V.action_layout[arm + '_arm'][0] + SLOT[j] })));
    out.push({ label: 'left grip', s: 6, a: null }, { label: 'right grip', s: 7, a: null });
    return out;
  }

  function init() {
    $('app').hidden = false;
    const clips = V.clips, acc = clips.filter((c) => c.accepted), v = V.validation;
    $('stats').innerHTML = [
      [clips.length, 'human demo clips saved (raw + processed)'],
      [acc.length, `accepted → GR00T + Isaac (train ${V.info.splits.train}, val ${V.info.splits.val})`],
      [clips.length - acc.length, 'rejected by the gates'],
      [V.info.total_frames, `robot frames at ${V.control_hz} Hz`],
      [`${v.n - v.failed}/${v.n}`, 'validation checks passed'],
    ].map(([b, s]) => `<div class="stat"><b>${esc(b)}</b><span>${esc(s)}</span></div>`).join('');
    $('clips').innerHTML = clips.map((c, i) => `<tr tabindex="0" data-i="${i}"><td>${esc(c.clip_id)}</td><td>${esc(c.layout)}</td>
      <td class="${c.accepted ? 'ok' : 'bad'}">${c.accepted ? 'accepted' : esc(c.reasons.join(', '))}</td>
      <td>${c.accepted ? esc(`ep ${c.episode_index} · ${c.split}`) : '—'}</td></tr>`).join('');
    const pick = (e) => { const tr = e.target.closest('tr'); if (tr) select(+tr.dataset.i); };
    $('clips').addEventListener('click', pick);
    $('clips').addEventListener('keydown', (e) => { if (e.key === 'Enter') pick(e); });
    $('joint').innerHTML = joints().map((j, i) => `<option value="${i}">${esc(j.label)}</option>`).join('');
    $('joint').addEventListener('change', drawCharts);
    $('scrub').addEventListener('input', () => { t = ($('scrub').value / 1000) * dur; playing = false; sync(); });
    $('play').addEventListener('click', () => { playing = !playing; if (t >= dur) t = 0; sync(); });
    $('mod').textContent = JSON.stringify(V.modality, null, 2);
    $('h5').textContent = V.h5.join('\n');
    $('tree').textContent = tree();
    $('vbars').innerHTML = Object.entries(v.groups).map(([k, [ok, n]]) => `<div class="bar"><span>${esc(GROUP[k] || k)}</span><div><i style="width:${(100 * +ok) / +n}%"></i></div><span>${esc(ok)}/${esc(n)}</span></div>`).join('');
    $('vnote').textContent = v.failed ? `${v.failed} failing: ` + v.failures.map((f) => f.name).join(', ')
      : "Every check passed, including the structural diff against NVIDIA's cube_to_bowl_5 sample.";
    select(0);
    requestAnimationFrame(tick);
  }

  function tree() {
    const last = (n, w) => String(n - 1).padStart(w, '0');
    return [
      'data/export/',
      `  raw/human_demos/clip_000 … clip_${last(V.clips.length, 3)}/`,
      '      video.mp4              human demo, 10 fps, 320x240',
      '      ground_truth.parquet   simulator truth: hand, cubes, phase',
      '      meta.json              layout, seed, injected defects, synthetic',
      '  processed/human_demos/clip_*/',
      '      track.parquet          2D->3D hand + cube tracks',
      '      reconstruction.json    calibration, rest poses, order, targets',
      '      detections.json        per-frame 2D detections',
      '  processed/groot_lerobot/   LeRobot v2.1 + modality.json',
      '      meta/  info.json modality.json episodes.jsonl tasks.jsonl stats.json',
      `      data/chunk-000/episode_000000 … ${last(V.info.total_episodes, 6)}.parquet`,
      `      videos/chunk-000/observation.images.scene_cam/*.mp4  (${V.control_hz} fps)`,
      '  processed/isaaclab/dataset.hdf5',
      '  validation/  report.json  gates.json',
    ].join('\n');
  }

  function gateCell(name, x, info) {
    const head = x ? `<b class="${x.pass ? 'ok' : 'bad'}">${name} ${x.pass ? 'pass' : 'fail'}</b>` : `<b>${name} not run</b>`;
    return `<div class="gate">${head}${x ? esc(info(x)) : 'an earlier gate rejected the clip'}</div>`;
  }

  function select(i) {
    clip = V.clips[i];
    demoClip = CR.demo.makeClip(clip.index);
    for (const tr of $('clips').children) tr.classList.toggle('sel', +tr.dataset.i === i);
    dur = Math.max(clip.demo_frames / V.demo_fps, clip.accepted ? clip.state.length / V.control_hz : 0);
    t = 0;
    playing = !matchMedia('(prefers-reduced-motion: reduce)').matches;
    $('title').textContent = `${clip.clip_id} · layout ${clip.layout} · ${clip.accepted ? `episode ${clip.episode_index} (${clip.split})` : 'rejected'}`;
    $('humancap').textContent = `raw/human_demos/${clip.clip_id}/video.mp4 · ${V.demo_fps} fps`;
    $('robotcap').textContent = clip.accepted
      ? `groot_lerobot/videos/…/episode_${String(clip.episode_index).padStart(6, '0')}.mp4 · ${V.control_hz} fps`
      : 'no robot episode: rejected before replay';
    const g = clip.gates;
    $('gates').innerHTML = [
      gateCell('perception', g.perception, (x) => `fiducial RMS ${x.maxFiducialRmsPx} px, rest coverage ${x.restCoverage}${x.reasons.length ? ' · ' + x.reasons.join(', ') : ''}`),
      gateCell('retarget', g.retarget, (x) => `IK residual ${x.maxResidual} m`),
      gateCell('physics', g.physics, (x) => `replay ${x.simTime} s, drops ${x.drops}`),
      gateCell('integrity', g.integrity, (x) => (x.pass ? 'timestamps, shapes, finite' : x.reasons.join(', '))),
    ].join('');
    drawCharts();
  }

  function put(canvas, img) {
    canvas.getContext('2d').putImageData(new ImageData(img.data, img.w, img.h), 0, 0);
  }

  function drawRobot() {
    const rc = $('robot'), ctx = rc.getContext('2d');
    if (clip.accepted) {
      const k = Math.min(clip.state.length - 1, Math.floor(t * V.control_hz));
      put(rc, CR.robotView.renderRobotFrame(clip.bins, clip.state[k], clip.scene[k]));
      return;
    }
    ctx.fillStyle = '#0b100f'; ctx.fillRect(0, 0, rc.width, rc.height);
    ctx.fillStyle = COL.amber; ctx.font = '14px monospace'; ctx.textAlign = 'center';
    ctx.fillText('rejected: ' + clip.reasons.join(', '), rc.width / 2, rc.height / 2);
  }

  function sync() {
    $('scrub').value = Math.round((t / dur) * 1000);
    $('time').textContent = t.toFixed(2) + ' s';
    $('play').textContent = playing ? 'Pause' : 'Play';
    put($('human'), CR.demo.renderFrame(demoClip, Math.min(clip.demo_frames - 1, Math.floor(t * V.demo_fps))));
    drawRobot();
    for (const id of ['chand', 'cjoint']) {
      const svg = $(id), c = svg.querySelector('.cur');
      if (c) { const x = +svg.dataset.l + (t / dur) * +svg.dataset.w; c.setAttribute('x1', x); c.setAttribute('x2', x); }
    }
  }

  function tick(now) {
    if (playing && clip) {
      if (last) t = Math.min(dur, t + Math.min(0.1, (now - last) / 1000));
      if (t >= dur) playing = false;
      if (now - last > 40 || !playing) { last = now; sync(); }
    } else last = 0;
    requestAnimationFrame(tick);
  }

  function chart(svg, series) {
    const w = svg.clientWidth || 600, h = svg.clientHeight || 200, L = 46, R = 8, T = 8, B = 22;
    let lo = Infinity, hi = -Infinity;
    for (const s of series) for (const p of s.pts) if (p) { lo = Math.min(lo, p[1]); hi = Math.max(hi, p[1]); }
    if (!Number.isFinite(lo)) { lo = 0; hi = 1; }
    const pad = (hi - lo) * 0.08 || 0.5; lo -= pad; hi += pad;
    const X = (x) => L + (x / dur) * (w - L - R), Y = (y) => T + ((hi - y) / (hi - lo)) * (h - T - B);
    let out = `<rect x="${L}" y="${T}" width="${w - L - R}" height="${h - T - B}" fill="none" stroke="${COL.line}"/>`;
    for (let k = 0; k <= 3; k++) { const v = lo + ((hi - lo) * k) / 3; out += `<text x="${L - 5}" y="${Y(v) + 4}" text-anchor="end">${v.toFixed(2)}</text>`; }
    for (let s = 0; s <= dur; s += 2) out += `<text x="${X(s)}" y="${h - 5}" text-anchor="middle">${s}s</text>`;
    if (!series.length) out += `<text x="${w / 2}" y="${h / 2}" text-anchor="middle">no robot episode for a rejected clip</text>`;
    for (const s of series) {
      let d = '', pen = false;
      for (const p of s.pts) { if (!p) { pen = false; continue; } d += `${pen ? 'L' : 'M'}${X(p[0]).toFixed(1)},${Y(p[1]).toFixed(1)}`; pen = true; }
      out += `<path d="${d}" fill="none" stroke="${s.color}" stroke-width="${s.width || 2}"/>`;
    }
    out += `<line class="cur" x1="${L}" x2="${L}" y1="${T}" y2="${h - B}" stroke="${COL.amber}" stroke-width="2"/>`;
    svg.innerHTML = out;
    svg.dataset.l = L; svg.dataset.w = w - L - R;
  }

  function drawCharts() {
    if (!clip) return;
    chart($('chand'), [
      { pts: clip.gt_t.map((tt, k) => [tt, clip.gt_hand[k][0]]), color: COL.muted, width: 4 },
      { pts: clip.rec_t.map((tt, k) => (clip.rec_hand[k] ? [tt, clip.rec_hand[k][0]] : null)), color: COL.cyan },
    ]);
    const j = joints()[+$('joint').value], dt = 1 / V.control_hz;
    chart($('cjoint'), clip.accepted ? [
      { pts: clip.state.map((r, k) => [k * dt, r[j.s]]), color: COL.muted, width: 4 },
      ...(j.a === null ? [] : [{ pts: clip.action.map((r, k) => [k * dt, r[j.a]]), color: COL.lime }]),
    ] : []);
    sync();
  }

  const resize = new ResizeObserver(drawCharts);
  resize.observe($('chand'));
})();
