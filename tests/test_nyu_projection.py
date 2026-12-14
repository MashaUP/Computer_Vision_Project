"""CPU tests for the NYU raw depth projection (data/nyu_projection.py, port of the NYU toolbox) and the validation list."""
import numpy as np
import pytest
import torch
from PIL import Image

from data import nyu_projection as P
from data.datasets import DepthPairs, check_list
from data.download import nyu


def _raw(value=1000, hole=None):
    raw = np.full((480, 640), float(value))
    raw[0, 0] = 2047.0                          # the toolbox treats the maximum raw value as sensor noise
    if hole is not None:
        y, x = hole
        raw[y:y + 20, x:x + 20] = 2047.0
    return raw


def test_projection_with_identity_calibration_keeps_pixels_and_metres(monkeypatch):
    monkeypatch.setattr(P, "FX_D", P.FX), monkeypatch.setattr(P, "FY_D", P.FY)
    monkeypatch.setattr(P, "CX_D", P.CX), monkeypatch.setattr(P, "CY_D", P.CY)
    monkeypatch.setattr(P, "DIST_D", (0.0,) * 5)
    monkeypatch.setattr(P, "R", np.eye(3)), monkeypatch.setattr(P, "T", np.zeros(3))
    expected = P.DEPTH_PARAM1 / (P.DEPTH_PARAM2 - 1000)                  # raw 1000 -> 3.798 m
    out = P.project_depth(_raw(hole=(200, 300)))
    inner = out[10:470, 10:630]
    assert inner[(inner > 0)].min() == pytest.approx(expected, abs=1e-6) and inner.max() == pytest.approx(expected, abs=1e-6)
    assert (out[200:220, 300:320] == 0).all()                           # the noisy hole stays 0: no inpainting
    assert (out[250:400, 100:200] > 0).all()                            # valid pixels land on the same pixels


def test_real_calibration_projects_a_plane_onto_the_rgb_view():
    out = P.project_depth(_raw(value=1000))
    expected = P.DEPTH_PARAM1 / (P.DEPTH_PARAM2 - 1000)
    valid = out[60:420, 80:560]                                         # the depth camera sees a bit less than the RGB one
    assert (valid > 0).mean() > 0.9                                     # the sign of R / T of camera_params.m is right
    assert np.median(valid[valid > 0]) == pytest.approx(expected, abs=0.02)
    png = P.depth_png(_raw(value=1000))
    assert png.dtype == np.uint16 and png.shape == (448, 608) and abs(int(np.median(png[100:300, 100:500])) - 3798) <= 25


def test_nearest_depth_and_byte_order(tmp_path):
    files = [tmp_path / f"d-{t}-1.pgm" for t in ("10.00", "10.04", "10.10")]
    assert P.nearest_depth(10.05, files, 0.1) == files[1]
    assert P.nearest_depth(11.0, files, 0.1) is None
    arr = np.full((480, 640), 1000, dtype="<u2")
    (tmp_path / "d.pgm").write_bytes(b"P5\n640 480\n65535\n" + arr.tobytes())
    assert P.read_raw_depth(tmp_path / "d.pgm")[5, 5] == 1000
    (tmp_path / "bad.pgm").write_bytes(b"P5\n640 480\n65535\n" + arr.astype(">u2").tobytes())
    with pytest.raises(ValueError, match="2047"):
        P.read_raw_depth(tmp_path / "bad.pgm")


def test_val_pairs_list_on_a_synthetic_raw_tree(tmp_path, monkeypatch):
    root = tmp_path / "data"
    monkeypatch.setenv("LG_DATA_ROOT", str(root))
    scene = root / "nyu/raw/office_0001a"
    scene.mkdir(parents=True)
    rng = np.random.default_rng(0)
    for i in range(4):
        t = 100.0 + 0.1 * i
        Image.fromarray(rng.integers(0, 255, (480, 640, 3), dtype=np.uint8)).save(scene / f"r-{t:.3f}-{i}.ppm")
        (scene / f"d-{t + 0.01:.3f}-{i}.pgm").write_bytes(b"P5\n640 480\n65535\n" + _raw().astype("<u2").tobytes())
    (root / "splits").mkdir()
    (root / "splits/nyu_raw_val_scenes.txt").write_text("office_0001\n")
    assert nyu.main(["val-pairs", "--stride", "2", "--workers", "1"]) == 0
    lines = (root / "splits/nyu_raw_val_pairs.txt").read_text().split("\n")[:-1]
    assert len(lines) == 2
    rgb_rel, depth_rel = lines[0].split()
    assert rgb_rel.startswith("nyu/rect/office_0001a/r-") and depth_rel.startswith("nyu/rect_depth/office_0001a/r-")
    check_list(root / "splits/nyu_raw_val_pairs.txt", "nyu", "val")        # a validation scene is allowed in a val list
    with pytest.raises(ValueError, match="office_0001"):
        check_list(root / "splits/nyu_raw_val_pairs.txt", "nyu", "train")
    rgb, depth = DepthPairs(root / "splits/nyu_raw_val_pairs.txt", root, (64, 96), 1000.0)[0]
    assert rgb.shape == (3, 64, 96) and depth.shape == (1, 448, 608)
    assert depth.max() == pytest.approx(P.DEPTH_PARAM1 / (P.DEPTH_PARAM2 - 1000), abs=2e-3)     # metres, not mm
    assert (depth == 0).any() and torch.isfinite(depth).all()
