"""CPU tests for BoRe-Depth's stage-1 loss (training/bore_loss.py) and its wiring in the trainer."""
import glob

import numpy as np
import pytest
import torch
from PIL import Image

from sota.loader import BaselineNotAvailable
from training.bore_loss import BoReLoss, boundary_loss, depth_consistency, pd_to_depth, project
from training.scdepth_losses import EdgeguidedNormalRankingLoss, depth_to_normals
from training.trainer import RunConfig, Trainer


def _K(b, h, w):
    return torch.tensor([[[w * 0.8, 0, w * 0.5, 0], [0, h * 0.8, h * 0.5, 0], [0, 0, 1, 0], [0, 0, 0, 1]]]).repeat(b, 1, 1)


def test_geometric_consistency_is_zero_for_the_same_depth_and_identity_pose():
    h, w = 16, 24
    depth = torch.rand(2, 1, h, w) * 5 + 0.5
    K = _K(2, h, w)
    warped, d_interp, d_proj, valid = project(depth, depth, torch.rand(2, 3, h, w), torch.eye(4).repeat(2, 1, 1), K,
                                              torch.linalg.inv(K))
    assert valid.min() == 1
    assert depth_consistency(d_proj, d_interp).abs().max() < 1e-5
    assert depth_consistency(d_proj, d_interp * 2).mean() == pytest.approx(1 / 3, abs=1e-5)   # |1 - 2| / (1 + 2)


def test_normals_of_a_plane_are_constant_and_unit_length():
    h, w = 24, 32
    K = _K(2, h, w)[:, :3, :3]
    ys, xs = torch.meshgrid(torch.arange(h, dtype=torch.float32), torch.arange(w, dtype=torch.float32), indexing="ij")
    depth = (1.0 / (0.25 + 0.002 * xs + 0.001 * ys)).expand(2, 1, h, w).contiguous()   # a plane: 1/Z is linear in the pixel
    n = depth_to_normals(depth, K)
    assert n.shape == (2, 3, h, w) and torch.allclose(n.norm(dim=1), torch.ones(2, h, w), atol=1e-5)
    assert (n - n.mean((2, 3), keepdim=True)).abs().max() < 1e-3                # constant over the plane, border included
    assert (n - depth_to_normals(depth.clone().requires_grad_(True), K)).abs().max() < 1e-5   # deterministic
    flat = depth_to_normals(torch.full((1, 1, h, w), 3.0), K[:1])               # fronto-parallel plane: n = (0, 0, +-1)
    assert flat[:, :2, 2:-2, 2:-2].abs().max() < 1e-5 and flat[:, 2, 2:-2, 2:-2].abs().min() > 0.999


def test_pd_to_depth_recovers_depth_from_scaled_inverse_depth_and_is_positive():
    torch.manual_seed(0)
    depth = torch.rand(2, 1, 20, 30) * 5 + 0.5
    assert torch.allclose(pd_to_depth(3.0 / depth, depth, 0.1, 10.0), depth, rtol=1e-4)
    out = pd_to_depth(torch.randn(2, 1, 20, 30) * 50, depth, 0.1, 10.0)
    assert out.min() >= 0.1 - 1e-6 and out.max() <= 10.0 + 1e-6 and torch.isfinite(out).all()


def test_boundary_loss_does_not_vanish_on_a_flat_prediction():
    # regression: a scale + shift fit to a flat D flattened PD too, and L_bnd went to 0 (lab, 15/12)
    torch.manual_seed(0)
    h, w = 40, 48
    K = _K(2, h, w)
    flat = torch.full((2, 1, h, w), 0.2)
    pd = 1.0 / (torch.rand(2, 1, h, w) * 4 + 1.0)
    target = pd_to_depth(pd, flat, 0.1, 100.0)
    assert (target.amax((1, 2, 3)) / target.amin((1, 2, 3)) > 2).all()
    _, l_normal, _ = boundary_loss(flat, pd, K, torch.rand(2, 3, h, w), EdgeguidedNormalRankingLoss(), 0.1, 100.0)
    assert l_normal.item() > 0.1


def test_boundary_loss_is_zero_for_a_pseudo_depth_equal_up_to_scale():
    torch.manual_seed(0)
    h, w = 40, 48
    K = _K(2, h, w)
    img = torch.rand(2, 3, h, w)
    depth = torch.rand(2, 1, h, w) * 4 + 1.0
    pd = 3.0 / depth                                                  # PD is a scaled inverse depth
    loss, l_normal, l_rank = boundary_loss(depth, pd, K, img, EdgeguidedNormalRankingLoss(), 0.1, 100.0)
    assert loss.item() < 1e-4 and l_normal.item() < 1e-4 and l_rank.item() < 1e-4


def test_boundary_loss_is_bounded_and_finite_on_random_inputs():
    torch.manual_seed(1)
    h, w = 40, 48
    K = _K(2, h, w)
    rank = EdgeguidedNormalRankingLoss()
    for _ in range(3):
        depth = (torch.rand(2, 1, h, w) * 99 + 0.1).requires_grad_(True)
        loss, l_normal, l_rank = boundary_loss(depth, torch.rand(2, 1, h, w), K, torch.rand(2, 3, h, w), rank, 0.1, 100.0)
        assert torch.isfinite(loss) and 0 < l_normal.item() <= 2.0 and 0 <= l_rank.item() <= 1.0 + 1e-6
        assert loss.item() <= 0.1 * 2.0 + 0.1 * 1.0
        loss.backward()
        assert torch.isfinite(depth.grad).all() and depth.grad.abs().sum() > 0


def test_normal_ranking_loss_runs_on_cpu_and_needs_no_gradient_on_the_target():
    torch.manual_seed(2)
    h, w = 32, 40
    K = _K(1, h, w)[:, :3, :3]
    pseudo = torch.rand(1, 1, h, w) * 3 + 1
    img = torch.rand(1, 3, h, w)
    n_in = depth_to_normals((torch.rand(1, 1, h, w) * 3 + 1).requires_grad_(True), K)
    out = EdgeguidedNormalRankingLoss()(pseudo, img, n_in, depth_to_normals(pseudo, K))
    assert out.ndim == 0 and torch.isfinite(out) and out.item() > 0


def test_bore_loss_terms_and_gradients():
    crit = BoReLoss(pose_pretrained=False).train()
    h, w = 32, 48
    K = _K(2, h, w)
    f = [torch.rand(2, 3, h, w) for _ in range(3)]
    depths = tuple((torch.rand(2, 1, h, w) * 5 + 0.5).requires_grad_(True) for _ in range(3))
    out = crit(depths, f[0], f[1], f[2], f[0], f[1], f[2], K, torch.linalg.inv(K), torch.rand(2, 1, h, w))
    assert out["loss"].item() == pytest.approx((out["view"] + out["geo"] + out["bnd"]).item(), rel=1e-5)
    assert out["bnd"].item() == pytest.approx(0.1 * (out["normal_l1"] + out["normal_rank"]).item(), rel=1e-5)
    out["loss"].backward()
    assert all(d.grad is not None and d.grad.abs().sum() > 0 for d in depths)        # prev / next depth via L_geo
    assert any(p.grad is not None for p in crit.pose_net.parameters())


@pytest.fixture
def synthetic_bore(tmp_path, monkeypatch):
    data, runs = tmp_path / "data", tmp_path / "runs"
    (data / "frames").mkdir(parents=True)
    (data / "pseudo_depth/dav2_vitl/frames").mkdir(parents=True)
    rng = np.random.default_rng(1)
    lines = []
    for i in range(4):
        for tag in ("a", "b", "c"):
            Image.fromarray(rng.integers(0, 255, (64, 96, 3), dtype=np.uint8)).save(data / f"frames/{i}_{tag}.png")
        Image.fromarray(rng.integers(0, 65535, (64, 96)).astype(np.uint16)).save(
            data / f"pseudo_depth/dav2_vitl/frames/{i}_b.png")
        lines.append(f"frames/{i}_a.png frames/{i}_b.png frames/{i}_c.png")
    (data / "triplets.txt").write_text("\n".join(lines))
    monkeypatch.setenv("LG_DATA_ROOT", str(data))
    monkeypatch.setenv("LG_RUNS_ROOT", str(runs))
    return data, runs


def _cfg(**kw):
    base = dict(task="finetune", name="bore_ft", model="bore", dataset="kitti", train_list="triplets.txt", init="random",
                bn_recal_batches=1, loss="bore", pose_pretrained=False, image_size=[64, 96], batch_size=2,
                num_workers=0, max_steps_per_epoch=2, device="cpu", epochs=1, optimizer="adamw", weight_decay=0.0,
                scheduler="step", scheduler_step_size=1000, scheduler_gamma=1.0, grad_clip=0, precision="fp32")
    return RunConfig(**{**base, **kw})


def test_loss_bore_two_training_steps(synthetic_bore):
    _, runs = synthetic_bore
    try:
        tr = Trainer(_cfg())
    except BaselineNotAvailable as e:
        pytest.skip(str(e))
    tr.fit()
    assert tr.step == 2 and (runs / "bore_ft/model_epoch001.pt").exists()
    row = open(runs / "bore_ft/metrics.csv").read()
    assert "train_geo" in row and "nan" not in row.lower()


def test_loss_bore_is_refused_on_other_models_and_needs_pseudo_depth(synthetic_bore):
    with pytest.raises(ValueError, match="bore"):
        Trainer(_cfg(model="flexdepth", variant="n", name="x"))
    data, _ = synthetic_bore
    (data / "pseudo_depth/dav2_vitl/frames/0_b.png").unlink()
    with pytest.raises(FileNotFoundError, match="pseudo-depth"):
        try:
            Trainer(_cfg(name="y"))
        except BaselineNotAvailable as e:
            pytest.skip(str(e))


def test_bore_configs_load_and_use_imagenet_normalisation():
    for ds in ("nyu", "kitti"):
        c = RunConfig.from_yaml(f"configs/runs/finetune_bore_{ds}.yaml")
        assert c.loss == "bore" and c.model == "bore" and c.epochs == 100 and c.lr == 1e-4 and c.bn_lists
        assert c.max_steps_per_epoch == 1000 and c.batch_size == (8 if ds == "nyu" else 4) and c.select_best
        assert c.image_size == ([256, 320] if ds == "nyu" else [256, 832])
    try:
        from models.baselines import BoReDepth
        m = BoReDepth()
    except BaselineNotAvailable as e:
        pytest.skip(str(e))
    assert torch.allclose(m.mean.flatten(), torch.tensor([0.485, 0.456, 0.406]))


def test_bore_nyu_two_epochs_with_select_best_on_raw_depth_pairs(synthetic_bore):
    data, runs = synthetic_bore
    (data / "depth").mkdir()
    rng = np.random.default_rng(2)
    lines = []
    for i in range(3):                                      # validation pairs: RGB + uint16 mm depth with holes (0)
        depth = rng.integers(500, 9000, (64, 96)).astype(np.uint16)
        depth[:10] = 0
        Image.fromarray(depth).save(data / f"depth/{i}.png")
        lines.append(f"frames/{i}_a.png depth/{i}.png")
    (data / "val_pairs.txt").write_text("\n".join(lines))
    try:
        tr = Trainer(_cfg(name="bore_nyu", dataset="nyu", epochs=2, val_list="val_pairs.txt", select_best=True))
    except BaselineNotAvailable as e:
        pytest.skip(str(e))
    tr.fit()
    best = int((runs / "bore_nyu/best_epoch.txt").read_text().split()[0])
    assert best in (1, 2) and (runs / "bore_nyu/model.pt").exists()
    assert "val_abs_rel" in (runs / "bore_nyu/metrics.csv").read_text()
