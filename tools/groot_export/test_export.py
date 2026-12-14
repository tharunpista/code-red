"""Stage 2 tests. Needs node on PATH (stages 10 clips via tools/export-dataset.js).

    python -m pytest -q tools/groot_export
"""

import json
import subprocess

import h5py
import pytest

from export import ROOT, export
from validate import validate

CLIPS = 10  # one per layout, so the held-out val layouts (8, 9) exist; fewer gives an empty val split


def test_too_few_layouts_fails_the_split_check(tmp_path):
    staging = tmp_path / "staging"
    subprocess.run(["node", str(ROOT / "tools/export-dataset.js"), str(staging), "2"], check=True, cwd=ROOT)
    failed = {c["name"] for c in export(staging, tmp_path / "export")["failed"]}
    assert "groot/splits_partition_episodes" in failed


@pytest.fixture(scope="module")
def exported(tmp_path_factory):
    base = tmp_path_factory.mktemp("cr")
    staging = base / "staging"
    subprocess.run(["node", str(ROOT / "tools/export-dataset.js"), str(staging), str(CLIPS)], check=True, cwd=ROOT)
    out = base / "export"
    return staging, out, export(staging, out)


def test_export_passes_every_validation_check(exported):
    _, _, report = exported
    assert report["passed"], report["failed"]


def test_every_clip_is_saved_raw_and_processed(exported):
    _, out, _ = exported
    for i in range(CLIPS):
        assert (out / f"raw/human_demos/clip_{i:03d}/video.mp4").exists()
        assert (out / f"processed/human_demos/clip_{i:03d}/reconstruction.json").exists()


def test_validator_catches_hdf5_total_mismatch(exported):
    staging, out, _ = exported
    man = json.loads((staging / "manifest.json").read_text())
    path = out / "processed/isaaclab/dataset.hdf5"
    with h5py.File(path, "a") as f:
        f["data"].attrs["total"] += 1
    try:
        assert "isaaclab/total_attr" in {c["name"] for c in validate(out, man)["failed"]}
    finally:
        with h5py.File(path, "a") as f:
            f["data"].attrs["total"] -= 1


def test_overwrite_refuses_a_directory_it_did_not_create(exported, tmp_path):
    staging, _, _ = exported
    (tmp_path / "keep.txt").write_text("not ours")
    with pytest.raises(SystemExit, match="not created by"):
        export(staging, tmp_path, overwrite=True)
    assert (tmp_path / "keep.txt").exists()
