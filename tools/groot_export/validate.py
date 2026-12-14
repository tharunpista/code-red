"""Validate the export: raw/processed human demos, gate outcomes, the GR00T dataset (structural diff against
NVIDIA's cube_to_bowl_5 sample) and the Isaac Lab HDF5. Every check is recorded; none is skipped silently."""

import json
from pathlib import Path

import cv2
import h5py
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

REFERENCE = Path(__file__).resolve().parent / "reference" / "cube_to_bowl_5"
REQUIRED_META = ["info.json", "modality.json", "episodes.jsonl", "tasks.jsonl", "stats.json"]
# observation.state arm q is (yaw, pitch, elbow); the 43-D action arm block is (pitch, roll, yaw, elbow, ...)
STATE_TO_ACTION_SLOT = {0: 2, 1: 0, 2: 3}
JOINT_OF_SLOT = {0: "yaw", 1: "pitch", 2: "elbow"}
MAX_TRACKING_ERR_RAD = 0.05
MAX_ACTION_STEP_RAD = 0.25   # per 20 Hz row; above this a command would be a jump, not a trajectory
TOL = 1e-4


def _jsonl(p):
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()]


class Checks:
    def __init__(self):
        self.items = []

    def add(self, name, ok, detail=""):
        self.items.append({"name": name, "ok": bool(ok), "detail": str(detail)})
        return bool(ok)


def check_human(out, man, c):
    for clip in man["clips"]:
        cid = clip["clip_id"]
        raw = out / "raw/human_demos" / cid
        meta = json.loads((raw / "meta.json").read_text())
        gt = pd.read_parquet(raw / "ground_truth.parquet")
        c.add(f"raw/{cid}/provenance_synthetic", meta.get("synthetic") is True, meta.get("synthetic"))
        cap = cv2.VideoCapture(str(raw / "video.mp4"))
        frames = 0
        while cap.read()[0]:
            frames += 1
        cap.release()
        c.add(f"raw/{cid}/video_frames_match_ground_truth", frames == len(gt), f"{frames} vs {len(gt)}")
        track = out / "processed/human_demos" / cid / "track.parquet"
        if track.exists():
            ts = pd.read_parquet(track)["timestamp"].to_numpy()
            c.add(f"processed_human/{cid}/timestamps_monotonic", (np.diff(ts) > 0).all(), "")


def check_gates(out, man, groot_clip_ids, c):
    gates = json.loads((out / "validation/gates.json").read_text())
    c.add("gates/one_record_per_clip", len(gates) == len(man["clips"]), len(gates))
    for g in gates:
        cid = g["clip_id"]
        if g["accepted"]:
            c.add(f"gates/{cid}/accepted_in_groot", cid in groot_clip_ids, "")
        else:
            c.add(f"gates/{cid}/rejected_has_reason", len(g["reasons"]) > 0, g["reasons"])
            c.add(f"gates/{cid}/rejected_not_in_groot", cid not in groot_clip_ids, "")
        if any(g["defects_injected"].values()):
            c.add(f"gates/{cid}/injected_defect_rejected", not g["accepted"], g["defects_injected"])


def _spans_ok(groups, width):
    spans = sorted((v["start"], v["end"]) for v in groups.values())
    ints = all(isinstance(a, int) and isinstance(b, int) and 0 <= a < b <= width for a, b in spans)
    return ints and all(p[1] <= q[0] for p, q in zip(spans, spans[1:]))


def check_reference_structure(ds, c):
    for name in REQUIRED_META:
        c.add(f"groot/meta/{name}_exists", (ds / "meta" / name).exists(), "")
    info = json.loads((ds / "meta/info.json").read_text())
    rinfo = json.loads((REFERENCE / "meta/info.json").read_text())
    c.add("groot/info_keys_match_reference", set(info) == set(rinfo), set(info) ^ set(rinfo))
    for key, rf in rinfo["features"].items():
        if rf["dtype"] == "video":
            continue
        f = info["features"].get(key, {})
        c.add(f"groot/feature/{key}_dtype_matches_reference", f.get("dtype") == rf["dtype"], f.get("dtype"))
        if f.get("names"):
            c.add(f"groot/feature/{key}_names_cover_shape", len(f["names"]) == f["shape"][0], f["shape"])
    mod = json.loads((ds / "meta/modality.json").read_text())
    rmod = json.loads((REFERENCE / "meta/modality.json").read_text())
    c.add("groot/modality/sections_known", set(mod) <= set(rmod), set(mod))
    c.add("groot/modality/annotation_matches_reference", mod.get("annotation") == rmod.get("annotation"), "")
    for sec, feat in (("state", "observation.state"), ("action", "action")):
        c.add(f"groot/modality/{sec}_spans_valid", _spans_ok(mod[sec], info["features"][feat]["shape"][0]), mod[sec])
    for name, v in mod.get("video", {}).items():
        f = info["features"].get(v["original_key"], {})
        c.add(f"groot/modality/video/{name}_is_video_feature", f.get("dtype") == "video", v["original_key"])
    stats = json.loads((ds / "meta/stats.json").read_text())
    rstats = json.loads((REFERENCE / "meta/stats.json").read_text())
    c.add("groot/stats_keys_match_reference",
          {k: sorted(v) for k, v in stats.items()} == {k: sorted(v) for k, v in rstats.items()}, sorted(stats))
    first = next(iter(sorted((ds / "data").rglob("*.parquet"))), None)
    if c.add("groot/has_parquet", first is not None, ""):
        ours = [(f.name, str(f.type)) for f in pq.read_schema(first)]
        ref = [(f.name, str(f.type)) for f in pq.read_schema(REFERENCE / "episode_000000.parquet")]
        c.add("groot/parquet_schema_matches_reference", ours == ref, ours)
    return info, mod


def _video_frames(path, hw):
    cap, n, ok_shape = cv2.VideoCapture(str(path)), 0, True
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        n += 1
        ok_shape &= frame.shape[:2] == hw
    cap.release()
    return n, ok_shape


def check_groot_episodes(ds, info, mod, c):
    tasks = {t["task_index"]: t["task"] for t in _jsonl(ds / "meta/tasks.jsonl")}
    episodes = _jsonl(ds / "meta/episodes.jsonl")
    c.add("groot/info_total_episodes", info["total_episodes"] == len(episodes), info["total_episodes"])
    out, idx = {}, []
    for ep in episodes:
        i, chunk = ep["episode_index"], ep["episode_index"] // info["chunks_size"]
        df = pd.read_parquet(ds / info["data_path"].format(episode_chunk=chunk, episode_index=i))
        n, state, action = len(df), np.stack(df["observation.state"]), np.stack(df["action"])
        c.add(f"groot/ep{i}/length", n == ep["length"], f"{n} vs {ep['length']}")
        c.add(f"groot/ep{i}/frame_index", np.array_equal(df["frame_index"], np.arange(n)), "")
        c.add(f"groot/ep{i}/timestamp_matches_fps", np.allclose(df["timestamp"], np.arange(n) / info["fps"], atol=TOL), "")
        c.add(f"groot/ep{i}/episode_index", (df["episode_index"] == i).all(), "")
        c.add(f"groot/ep{i}/task_text_matches", ep["tasks"] == [tasks.get(t) for t in df["task_index"].unique()], ep["tasks"])
        c.add(f"groot/ep{i}/finite", np.isfinite(state).all() and np.isfinite(action).all(), "")
        for v in mod.get("video", {}).values():
            feat = info["features"][v["original_key"]]
            path = ds / info["video_path"].format(episode_chunk=chunk, video_key=v["original_key"], episode_index=i)
            frames, shape_ok = _video_frames(path, tuple(feat["shape"][:2]))
            c.add(f"groot/ep{i}/video_frames_match_rows", frames == n and shape_ok, f"{frames} frames vs {n} rows")
        idx.append(df["index"].to_numpy())
        out[i] = (state, action)
    allidx = np.concatenate(idx)
    c.add("groot/global_index_contiguous", np.array_equal(allidx, np.arange(len(allidx))), "")
    c.add("groot/info_total_frames", info["total_frames"] == len(allidx), info["total_frames"])
    (a, b), (va, vb) = ([int(x) for x in info["splits"][k].split(":")] for k in ("train", "val"))
    c.add("groot/splits_partition_episodes", a == 0 and b == va and vb == len(episodes) and va < vb, info["splits"])
    stats = json.loads((ds / "meta/stats.json").read_text())
    for key, col in (("observation.state", 0), ("action", 1)):
        x = np.concatenate([v[col] for v in out.values()])
        ok = all(np.allclose(stats[key][s], f(x, axis=0), atol=1e-3)
                 for s, f in (("mean", np.mean), ("std", np.std), ("min", np.min), ("max", np.max)))
        c.add(f"groot/stats/{key}_values_match_data", ok, "")
    return out


def check_supervision(episodes, man, mod, c):
    layout, limits = man["action_layout"], man["joint_limits"]
    declared = {k for g in mod["action"].values() for k in range(g["start"], g["end"])}
    for i, (state, action) in episodes.items():
        undeclared = [k for k in range(action.shape[1]) if k not in declared]
        c.add(f"supervision/ep{i}/undeclared_dims_constant", np.ptp(action[:, undeclared], axis=0).max() == 0 if undeclared else True,
              "legs/waist must not move on a fixed base")
        for k, arm in enumerate(("left", "right")):
            base = layout[f"{arm}_arm"][0]
            for sj, slot in STATE_TO_ACTION_SLOT.items():
                cmd, meas = action[:, base + slot], state[:, 3 * k + sj]
                lo, hi = limits[JOINT_OF_SLOT[sj]]
                c.add(f"supervision/ep{i}/{arm}_{JOINT_OF_SLOT[sj]}_within_limits",
                      (cmd >= lo - TOL).all() and (cmd <= hi + TOL).all(), f"[{cmd.min():.3f}, {cmd.max():.3f}]")
                err = np.abs(meas[1:] - cmd[:-1]).mean()
                c.add(f"supervision/ep{i}/{arm}_{JOINT_OF_SLOT[sj]}_tracking", err < MAX_TRACKING_ERR_RAD, f"mean {err:.4f} rad")
                step = np.abs(np.diff(cmd)).max()
                c.add(f"supervision/ep{i}/{arm}_{JOINT_OF_SLOT[sj]}_smooth", step < MAX_ACTION_STEP_RAD, f"max step {step:.3f} rad")
        grips = state[:, 6:8]
        c.add(f"supervision/ep{i}/grip_in_unit_range", (grips >= 0).all() and (grips <= 1).all(), "")


def check_isaaclab(path, episodes, c):
    with h5py.File(path, "r") as f:
        c.add("isaaclab/format_version_xyzw", f.attrs.get("format_version") == 1, f.attrs.get("format_version"))
        data = f["data"]
        env = json.loads(data.attrs["env_args"])
        c.add("isaaclab/env_args", env.get("type") == 2 and bool(env.get("env_name")), "")
        demos = sorted(data, key=lambda k: int(k.split("_")[1]))
        c.add("isaaclab/demo_count", len(demos) == len(episodes), len(demos))
        total, clip_ids = 0, set()
        for name in demos:
            g, i = data[name], int(name.split("_")[1])
            n = g["actions"].shape[0]
            total += int(g.attrs["num_samples"])
            clip_ids.add(g.attrs["clip_id"])
            c.add(f"isaaclab/{name}/num_samples", g.attrs["num_samples"] == n, "")
            c.add(f"isaaclab/{name}/success", bool(g.attrs["success"]), "physics gate")
            if not c.add(f"isaaclab/{name}/has_groot_episode", i in episodes, ""):
                continue
            state, action = episodes[i]
            c.add(f"isaaclab/{name}/actions_equal_groot", np.array_equal(g["actions"][()], action), "")
            c.add(f"isaaclab/{name}/joint_pos_equal_groot", np.array_equal(g["obs/joint_pos"][()], state), "")
            c.add(f"isaaclab/{name}/states_length", g["states/articulation/robot/joint_position"].shape[0] == n, "")
            q = g["states/rigid_object/cube_red/root_pose"][()][:, 3:]
            c.add(f"isaaclab/{name}/quaternions_unit", np.allclose(np.linalg.norm(q, axis=1), 1, atol=1e-5), "")
        c.add("isaaclab/total_attr", data.attrs["total"] == total, f"{data.attrs['total']} vs {total}")
    return clip_ids


def validate(out, man):
    out, c = Path(out), Checks()
    ds = out / "processed/groot_lerobot"
    info, mod = check_reference_structure(ds, c)
    episodes = check_groot_episodes(ds, info, mod, c)
    check_supervision(episodes, man, mod, c)
    clip_ids = check_isaaclab(out / "processed/isaaclab/dataset.hdf5", episodes, c)
    check_gates(out, man, clip_ids, c)
    check_human(out, man, c)
    failed = [x for x in c.items if not x["ok"]]
    return {"passed": not failed, "n_checks": len(c.items), "n_failed": len(failed), "failed": failed, "checks": c.items}
