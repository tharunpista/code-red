"""Stage 2 of the dataset export: staged pipeline output -> raw / processed / GR00T / Isaac Lab / validation.

    node tools/export-dataset.js                    # stage 1: run the pipeline, write data/staging
    python tools/groot_export/export.py             # stage 2: write data/export, validate

GR00T layout follows Isaac-GR00T demo_data/cube_to_bowl_5 (LeRobot v2.1 + meta/modality.json);
the HDF5 follows Isaac Lab's HDF5DatasetFileHandler (format_version 1, quaternions XYZW).
"""

import argparse
import gzip
import json
import shutil
import sys
from pathlib import Path

import cv2
import h5py
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2]
MARKER = ".code_red_export"          # only a directory carrying this is ever deleted by --overwrite
VIDEO_NAME = "scene_cam"
VIDEO_KEY = f"observation.images.{VIDEO_NAME}"
CODEC = "mp4v"
CHUNKS = 1000
DATA_PATH = "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet"
VIDEO_PATH = "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4"
VAL_LAYOUTS = {8, 9}                 # held-out layouts: val never shares a table layout with train
COLORS = ["red", "blue", "yellow"]
ARM_JOINTS = ["shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist_roll", "wrist_pitch", "wrist_yaw"]
DECLARED_ACTION = ["left_arm", "right_arm", "left_hand", "right_hand"]  # legs/waist are constant (fixed base)
STATE_GROUPS = {"left_arm": (0, 3), "right_arm": (3, 6), "left_hand": (6, 7), "right_hand": (7, 8)}
QUAT_IDENTITY_XYZW = [0.0, 0.0, 0.0, 1.0]


def _frames(path, h, w):
    return np.frombuffer(gzip.decompress(path.read_bytes()), np.uint8).reshape(-1, h, w, 3)


def _write_mp4(path, frames, fps):
    path.parent.mkdir(parents=True, exist_ok=True)
    h, w = frames.shape[1:3]
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*CODEC), fps, (w, h))
    if not vw.isOpened():
        raise RuntimeError(f"cannot open video writer for {path}")
    try:
        for f in frames:
            vw.write(cv2.cvtColor(f, cv2.COLOR_RGB2BGR))
    finally:
        vw.release()


def action_names(layout):
    names = [""] * max(b for _, b in layout.values())
    for part, (a, b) in layout.items():
        for k in range(a, b):
            j = k - a
            names[k] = f"{part}.{ARM_JOINTS[j]}" if part.endswith("_arm") else f"{part}.{j}"
    return names


def write_raw(out, clip, frames, fps):
    d = out / "raw/human_demos" / clip["clipId"]
    _write_mp4(d / "video.mp4", frames, fps)
    gt = {"timestamp": [g["t"] for g in clip["gt"]], "phase": [g["phase"] for g in clip["gt"]],
          "held": [g["held"] or "" for g in clip["gt"]]}
    for axis in "xyz":
        gt[f"hand_{axis}"] = [g["hand"][axis] for g in clip["gt"]]
        for c in COLORS:
            gt[f"{c}_{axis}"] = [g["cubes"][c][axis] for g in clip["gt"]]
    pd.DataFrame(gt).to_parquet(d / "ground_truth.parquet", index=False)
    meta = {k: v for k, v in clip.items() if k != "gt"}
    meta["note"] = "SYNTHETIC clip rendered by web/core/human-demo.js; ground_truth.parquet is the simulator truth, not a measurement"
    (d / "meta.json").write_text(json.dumps(meta, indent=2))


def write_processed_human(out, clip_id, recon, episode):
    d = out / "processed/human_demos" / clip_id
    d.mkdir(parents=True, exist_ok=True)
    if recon.get("timestamps"):
        track = {"timestamp": recon["timestamps"]}
        for axis in "xyz":
            track[f"hand_{axis}"] = [h[axis] if h else np.nan for h in recon["hand"]]
        for c, cube in recon["cubes"].items():
            for axis in "xyz":
                track[f"{c}_{axis}"] = [p[axis] if p else np.nan for p in cube["track"]]
        pd.DataFrame(track).to_parquet(d / "track.parquet", index=False)
    summary = {k: recon.get(k) for k in ("ok", "fps", "calibration", "order", "bins")}
    summary["cubes"] = {c: {k: v for k, v in cube.items() if k != "track"} for c, cube in recon.get("cubes", {}).items()}
    summary["targets"] = episode.get("targets")
    (d / "reconstruction.json").write_text(json.dumps(summary, indent=2))
    (d / "detections.json").write_text(json.dumps(recon.get("dets", [])))


def _table(rows, episode_index, index_offset):
    n = len(rows)
    vec = pa.list_(pa.float32())
    return pa.table({
        "action": pa.array([np.float32(r["action"]) for r in rows], type=vec),
        "observation.state": pa.array([np.float32(r["observation.state"]) for r in rows], type=vec),
        "timestamp": pa.array(np.float32([r["timestamp"] for r in rows])),
        "frame_index": pa.array(np.arange(n, dtype=np.int64)),
        "episode_index": pa.array(np.full(n, episode_index, np.int64)),
        "index": pa.array(np.arange(index_offset, index_offset + n, dtype=np.int64)),
        "task_index": pa.array(np.zeros(n, np.int64)),
    })


def _stats(x):
    x = np.asarray(x, np.float64).reshape(len(x), -1)
    s = {"mean": x.mean(0), "std": x.std(0), "min": x.min(0), "max": x.max(0),
         "q01": np.quantile(x, 0.01, 0), "q99": np.quantile(x, 0.99, 0)}
    return {k: v.tolist() for k, v in s.items()}


def _info(episodes, man, total_frames):
    h, w, fps = man["image"]["h"], man["image"]["w"], man["control_hz"]
    n_train = sum(not e["val"] for e in episodes)
    scalar = {"dtype": "int64", "shape": [1], "names": None}
    return {
        "codebase_version": "v2.1", "robot_type": man["robot_type"], "total_episodes": len(episodes),
        "total_frames": total_frames, "total_tasks": 1, "chunks_size": CHUNKS, "fps": fps,
        "splits": {"train": f"0:{n_train}", "val": f"{n_train}:{len(episodes)}"},
        "data_path": DATA_PATH, "video_path": VIDEO_PATH,
        "features": {
            "action": {"dtype": "float32", "shape": [man["action_dim"]], "names": action_names(man["action_layout"])},
            "observation.state": {"dtype": "float32", "shape": [len(man["state_names"])], "names": man["state_names"]},
            VIDEO_KEY: {"dtype": "video", "shape": [h, w, 3], "names": ["height", "width", "channels"],
                        "info": {"video.height": h, "video.width": w, "video.codec": CODEC, "video.pix_fmt": "yuv420p",
                                 "video.is_depth_map": False, "video.fps": fps, "video.channels": 3, "has_audio": False}},
            "timestamp": {"dtype": "float32", "shape": [1], "names": None},
            "frame_index": scalar, "episode_index": scalar, "index": scalar, "task_index": scalar,
        },
        "total_chunks": (len(episodes) - 1) // CHUNKS + 1, "total_videos": len(episodes),
    }


def write_groot(ds, episodes, man):
    offset = 0
    for e in episodes:
        i = e["episode_index"]
        p = ds / DATA_PATH.format(episode_chunk=i // CHUNKS, episode_index=i)
        p.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(_table(e["rows"], i, offset), p)
        video = ds / VIDEO_PATH.format(episode_chunk=i // CHUNKS, video_key=VIDEO_KEY, episode_index=i)
        _write_mp4(video, e["frames"], man["control_hz"])
        offset += len(e["rows"])
    span = lambda a, b: {"start": a, "end": b}  # noqa: E731
    modality = {
        "state": {k: span(*v) for k, v in STATE_GROUPS.items()},
        "action": {k: span(*man["action_layout"][k]) for k in DECLARED_ACTION},
        "video": {VIDEO_NAME: {"original_key": VIDEO_KEY}},
        "annotation": {"human.task_description": {"original_key": "task_index"}},
    }
    meta = ds / "meta"
    meta.mkdir(parents=True, exist_ok=True)
    (meta / "info.json").write_text(json.dumps(_info(episodes, man, offset), indent=4))
    (meta / "modality.json").write_text(json.dumps(modality, indent=4))
    (meta / "tasks.jsonl").write_text(json.dumps({"task_index": 0, "task": man["task"]}) + "\n")
    (meta / "episodes.jsonl").write_text("".join(
        json.dumps({"episode_index": e["episode_index"], "tasks": [man["task"]], "length": len(e["rows"])}) + "\n"
        for e in episodes))
    cat = lambda k: np.concatenate([[r[k] for r in e["rows"]] for e in episodes])  # noqa: E731
    stats = {"action": _stats(cat("action")), "observation.state": _stats(cat("observation.state")),
             "timestamp": _stats(cat("timestamp"))}
    (meta / "stats.json").write_text(json.dumps(stats, indent=4))


def _poses(group, joint_pos, cubes):
    t = len(joint_pos)
    robot = group.create_group("articulation/robot")
    robot.create_dataset("root_pose", data=np.tile([0, 0, 0, *QUAT_IDENTITY_XYZW], (t, 1)).astype(np.float32))
    robot.create_dataset("root_velocity", data=np.zeros((t, 6), np.float32))
    robot.create_dataset("joint_position", data=joint_pos)
    robot.create_dataset("joint_velocity", data=np.zeros_like(joint_pos))
    for c, pos in cubes.items():
        obj = group.create_group(f"rigid_object/cube_{c}")
        # shortcut: the runner records cube position only, so orientation is identity; record c.rot to fix
        obj.create_dataset("root_pose", data=np.hstack([pos, np.tile(QUAT_IDENTITY_XYZW, (t, 1))]).astype(np.float32))
        obj.create_dataset("root_velocity", data=np.zeros((t, 6), np.float32))


def write_isaaclab(path, episodes, man):
    path.parent.mkdir(parents=True, exist_ok=True)
    gz = {"compression": "gzip", "compression_opts": 2}
    with h5py.File(path, "w") as f:
        f.attrs["format_version"] = 1
        data = f.create_group("data")
        data.attrs["total"] = 0
        data.attrs["env_args"] = json.dumps({
            "env_name": "CodeRed-H2R-Sort-G1-v0", "type": 2, "fps": man["control_hz"], "task": man["task"],
            "state_names": man["state_names"], "action_layout": man["action_layout"],
            "units": "radians for joints, 0..1 for grips", "source": "synthetic human demos retargeted by code-red",
        })
        for e in episodes:
            g = data.create_group(f"demo_{e['episode_index']}")
            act = np.float32([r["action"] for r in e["rows"]])
            state = np.float32([r["observation.state"] for r in e["rows"]])
            cubes = {c: np.float32([s[c] for s in e["scene"]]) for c in COLORS}
            g.attrs["num_samples"] = len(act)
            g.attrs["success"] = bool(e["gates"]["physics"]["pass"])
            g.attrs["seed"] = int(e["layout_seed"])
            g.attrs["clip_id"] = e["clip_id"]
            g.create_dataset("actions", data=act, **gz)
            g.create_dataset("processed_actions", data=act, **gz)
            obs = g.create_group("obs")
            obs.create_dataset("joint_pos", data=state, **gz)
            for c, pos in cubes.items():
                obs.create_dataset(f"cube_{c}_pos", data=pos, **gz)
            _poses(g.create_group("initial_state"), state[:1], {c: p[:1] for c, p in cubes.items()})
            _poses(g.create_group("states"), state, cubes)
            data.attrs["total"] += len(act)


def _r(x, d=4):
    return None if x is None else round(float(x), d)


def viewer_clip(clip, recon, ep):
    """Compact per-clip record for web/dataset.html (the app re-renders frames from the same core code)."""
    gates = {k: {kk: v for kk, v in g.items() if not isinstance(v, (list, dict)) or kk == "reasons"}
             for k, g in ep["gates"].items()}
    rec = {
        "clip_id": clip["clipId"], "index": clip["index"], "layout": clip["layout"], "accepted": ep["accepted"],
        "reasons": ep["reasons"], "defects": clip["flags"], "gates": gates, "bins": recon.get("bins") or clip["bins"],
        "order": recon.get("order"), "demo_frames": len(clip["gt"]),
        "gt_t": [_r(g["t"], 3) for g in clip["gt"]],
        "gt_hand": [[_r(g["hand"]["x"]), _r(g["hand"]["z"])] for g in clip["gt"]],
        "rec_t": [_r(t, 3) for t in recon.get("timestamps", [])],
        "rec_hand": [[_r(h["x"]), _r(h["z"])] if h else None for h in recon.get("hand", [])],
    }
    if ep["accepted"]:
        rec.update(episode_index=ep["episode_index"], split="val" if ep["val"] else "train",
                   state=[[_r(v) for v in r["observation.state"]] for r in ep["rows"]],
                   action=[[_r(v) for v in r["action"]] for r in ep["rows"]],
                   scene=[{c: [_r(v) for v in p] for c, p in s.items()} for s in ep["scene"]])
    return rec


def _h5_tree(path):
    lines = []
    with h5py.File(path, "r") as f:
        lines.append(f"/  attrs: format_version={f.attrs['format_version']}")
        lines.append(f"data/  attrs: total={f['data'].attrs['total']}, env_args={{...}}")
        g = f["data/demo_0"]
        lines.append("  demo_0/  attrs: " + ", ".join(f"{k}={v}" for k, v in g.attrs.items()))
        g.visititems(lambda name, obj: lines.append("    " + name + (f"  {obj.dtype} {list(obj.shape)}"
                                                                        if isinstance(obj, h5py.Dataset) else "/")))
        lines.append(f"  demo_1/ ... demo_{len(f['data']) - 1}/")
    return lines


def write_viewer(out, man, clips, report):
    ds = out / "processed/groot_lerobot"
    groups = {}
    for chk in report["checks"]:
        g = groups.setdefault(chk["name"].split("/")[0], [0, 0])
        g[0] += chk["ok"]
        g[1] += 1
    view = {
        "task": man["task"], "control_hz": man["control_hz"], "demo_fps": man["demo_fps"], "state_names": man["state_names"],
        "action_layout": man["action_layout"], "info": json.loads((ds / "meta/info.json").read_text()),
        "modality": json.loads((ds / "meta/modality.json").read_text()),
        "h5": _h5_tree(out / "processed/isaaclab/dataset.hdf5"),
        "validation": {"n": report["n_checks"], "failed": report["n_failed"], "groups": groups,
                       "failures": report["failed"][:20]},
        "clips": clips,
    }
    (out / "viewer.json").write_text(json.dumps(view, separators=(",", ":")))


def _prepare(out, overwrite):
    if out.exists() and not out.is_dir():
        raise SystemExit(f"{out} is a file, not a directory")
    if out.exists() and any(out.iterdir()):
        if not overwrite:
            raise SystemExit(f"{out} is not empty; pass --overwrite to replace it")
        if not (out / MARKER).exists():
            raise SystemExit(f"refusing to delete {out}: it was not created by this exporter")
        shutil.rmtree(out)
    out.mkdir(parents=True, exist_ok=True)
    (out / MARKER).touch()


def _load_clip(d, man):
    h, w = man["image"]["h"], man["image"]["w"]
    clip = json.loads((d / "clip.json").read_text())
    recon = json.loads((d / "processed.json").read_text())
    ep = json.loads((d / "episode.json").read_text())
    return clip, recon, ep, _frames(d / "human_frames.rgb.gz", h, w)


def export(staging, out, overwrite=False):
    from validate import validate

    man = json.loads((staging / "manifest.json").read_text())
    _prepare(out, overwrite)
    accepted, gates, loaded = [], [], []
    for c in man["clips"]:
        d = staging / c["clip_id"]
        clip, recon, ep, human_frames = _load_clip(d, man)
        print(f"{len(loaded) + 1}/{len(man['clips'])} clips written", flush=True)  # progress line read by the app
        loaded.append((clip, recon, ep))
        write_raw(out, clip, human_frames, man["demo_fps"])
        write_processed_human(out, c["clip_id"], recon, ep)
        gates.append({"clip_id": c["clip_id"], "layout": clip["layout"], "accepted": ep["accepted"],
                      "reasons": ep["reasons"], "gates": ep["gates"], "defects_injected": clip["flags"]})
        if ep["accepted"]:
            frames = _frames(d / "robot_frames.rgb.gz", man["image"]["h"], man["image"]["w"])
            ep.update(frames=frames, val=clip["layout"] in VAL_LAYOUTS)
            accepted.append(ep)
    if not accepted:
        raise SystemExit("no clip passed the gates; nothing to write to GR00T / Isaac Lab (see raw/ and processed/)")
    accepted.sort(key=lambda e: (e["val"], e["clip_id"]))  # train first so the splits are contiguous ranges
    for i, e in enumerate(accepted):
        e["episode_index"] = i
    write_groot(out / "processed/groot_lerobot", accepted, man)
    write_isaaclab(out / "processed/isaaclab/dataset.hdf5", accepted, man)
    (out / "validation").mkdir(parents=True, exist_ok=True)
    (out / "validation/gates.json").write_text(json.dumps(gates, indent=2))
    report = validate(out, man)
    (out / "validation/report.json").write_text(json.dumps(report, indent=2))
    write_viewer(out, man, [viewer_clip(*x) for x in loaded], report)
    return report


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--staging", default=str(ROOT / "data/staging"))
    p.add_argument("--out", default=str(ROOT / "data/export"))
    p.add_argument("--overwrite", action="store_true")
    a = p.parse_args(argv)
    report = export(Path(a.staging), Path(a.out), a.overwrite)
    print(f"validation: {report['n_checks'] - report['n_failed']}/{report['n_checks']} checks passed")
    for f in report["failed"]:
        print(f"  FAIL {f['name']}: {f['detail']}")
    return 0 if report["passed"] else 1


sys.path.insert(0, str(Path(__file__).resolve().parent))  # lets `python tools/groot_export/export.py` find validate.py

if __name__ == "__main__":
    sys.exit(main())
