"""CPU tests for the original FlexDepth recipe in our trainer: NAdam / StepLR / grad clip, the 0.1-100 depth range
and stage 2 (teachers, dynamic mask, uncertainty net, resume across both stages)."""
import numpy as np
import pytest
import torch
from PIL import Image

from sota.loader import BaselineNotAvailable
from training.photometric import PhotometricLoss, dynamic_masks, smoothness_loss
from training.trainer import RunConfig, Trainer


@pytest.fixture
def synthetic_triplets(tmp_path, monkeypatch):
    data, runs = tmp_path / "data", tmp_path / "runs"
    (data / "frames").mkdir(parents=True)
    rng = np.random.default_rng(1)
    lines = []
    for i in range(4):
        for tag in ("a", "b", "c"):
            Image.fromarray(rng.integers(0, 255, (64, 96, 3), dtype=np.uint8)).save(data / f"frames/{i}_{tag}.png")
        lines.append(f"frames/{i}_a.png frames/{i}_b.png frames/{i}_c.png")
    (data / "triplets.txt").write_text("\n".join(lines))
    monkeypatch.setenv("LG_DATA_ROOT", str(data))
    monkeypatch.setenv("LG_RUNS_ROOT", str(runs))
    return data, runs


def _cfg(**kw):
    base = dict(
        task="finetune", name="stage2", model="flexdepth", variant="n", dataset="kitti", train_list="triplets.txt",
        init="random", bn_recal_batches=1, loss="photometric", pose_pretrained=False, image_size=[96, 128],
        batch_size=2, num_workers=0, max_steps_per_epoch=2, device="cpu", log_every=1,
        optimizer="nadam", scheduler="step", scheduler_step_size=2, scheduler_gamma=0.1, grad_clip=10.0,
        epochs=3, stage2_epochs=2, stage2_teacher0_epoch=0, var_net=True, dy_mu=True, train_max_depth=100.0,
    )
    return RunConfig(**{**base, **kw})


def _trainer(cfg):
    try:
        return Trainer(cfg)
    except BaselineNotAvailable as e:
        pytest.skip(str(e))


# teachers keep BatchNorm in train mode (as in the original): only their parameters are the loaded ones, not the running stats
def _flat(module):
    return torch.cat([p.detach().flatten().clone() for p in module.parameters()])


def test_dynamic_masks_and_smoothness_weight():
    d0, d1 = [torch.full((1, 1, 4, 4), 0.5)], [torch.full((1, 1, 4, 4), 0.5)]
    d1[0][..., :2] = 0.9                                         # differs on the left half only
    m = dynamic_masks(d0, d1, 0.1)[0]
    assert m[..., :2].sum() == 0 and m[..., 2:].sum() == 8       # 1 = static
    assert dynamic_masks(d0, d1, torch.full((1, 1, 1, 1), 0.5))[0].min() == 1   # a larger (per-sample) mu accepts it

    disp = torch.rand(1, 1, 8, 8) + 0.1
    img = torch.rand(1, 3, 8, 8)
    static, dynamic = torch.ones(1, 1, 8, 8), torch.zeros(1, 1, 8, 8)
    assert smoothness_loss(disp, img, static).item() == pytest.approx(smoothness_loss(disp, img).item())
    assert smoothness_loss(disp, img, dynamic).item() > smoothness_loss(disp, img).item()   # vertical gradient x100


def test_photometric_loss_var_and_masks_gradients():
    crit = PhotometricLoss(pose_pretrained=False).train()
    h, w = 32, 48
    K = torch.tensor([[[w * 0.8, 0, w * 0.5, 0], [0, h * 0.8, h * 0.5, 0], [0, 0, 1, 0], [0, 0, 0, 1]]]).repeat(2, 1, 1)
    f = [torch.rand(2, 3, h, w) for _ in range(3)]
    args = (f[0], f[1], f[2], f[0], f[1], f[2], K, torch.linalg.inv(K))
    depth = [(torch.rand(2, 1, h >> s, w >> s) * 5 + 0.5).requires_grad_(True) for s in range(2)]
    var = [(torch.rand(2, 1, h >> s, w >> s) * 0.5 + 0.2).requires_grad_(True) for s in range(2)]
    masks = [torch.ones(2, 1, h >> s, w >> s) for s in range(2)]
    plain = crit(depth, *args)["loss"].item()
    out = crit(depth, *args, var=var, masks=masks)
    out["loss"].backward()
    assert all(v.grad is not None and v.grad.abs().sum() > 0 for v in var)
    assert all(d.grad is not None and d.grad.abs().sum() > 0 for d in depth)
    assert out["loss"].item() != plain
    zero = crit(depth, *args, masks=[torch.zeros_like(m) for m in masks])   # everything dynamic: no photometric error
    assert zero["reproj"].item() == 0.0
    crit.zero_grad(set_to_none=True)
    crit.pose_net.requires_grad_(False)                                    # frozen pose net: no graph through it
    d = (torch.rand(2, 1, h, w) * 5 + 0.5).requires_grad_(True)
    crit(d, *args)["loss"].backward()
    assert all(p.grad is None for p in crit.pose_net.parameters()) and d.grad is not None


def test_config_validation(synthetic_triplets):
    with pytest.raises(ValueError, match="stage2_epochs"):
        _trainer(_cfg(model="bore", variant=None, train_max_depth=None))
    with pytest.raises(ValueError, match="stage 2"):
        _trainer(_cfg(stage2_epochs=0))
    with pytest.raises(ValueError, match="dy_mu needs var_net"):
        _trainer(_cfg(var_net=False))
    with pytest.raises(ValueError, match="train_max_depth"):
        _trainer(_cfg(loss="silog", stage2_epochs=0, var_net=False, dy_mu=False))
    with pytest.raises(ValueError, match="optimizer"):
        _trainer(_cfg(optimizer="sgd"))


def test_original_recipe_optimizer_range_and_stage_switch(synthetic_triplets):
    _, runs = synthetic_triplets
    tr = _trainer(_cfg())
    assert isinstance(tr.opt, torch.optim.NAdam) and tr.opt.param_groups[0]["weight_decay"] == 0.0
    assert isinstance(tr.sched, torch.optim.lr_scheduler.StepLR)
    assert tr.epochs1 == 3 and tr.epochs == 5 and tr.range_max == 100.0 and tr.cap == 80.0
    assert tr._depth(torch.zeros(1, 1, 4, 4), (4, 4)).max().item() == pytest.approx(100.0, rel=1e-4)  # disparity 0 = range
    enc0 = {k: v.clone() for k, v in tr.model.encoder.state_dict().items()}
    pose0 = _flat(tr.criterion.pose_net)

    tr.epochs = 3                                                # stop after stage 1
    tr.fit()
    assert tr.stage == 1 and tr.stage2 is None
    assert tr.opt.param_groups[0]["lr"] == pytest.approx(1e-5)  # StepLR(2, 0.1) after 3 epochs
    dec_end1 = _flat(tr.model.decoder)
    pose1 = _flat(tr.criterion.pose_net)
    assert not torch.equal(pose0, pose1)                         # the pose net trains in stage 1

    tr.epochs = 4                                                # first epoch of stage 2
    tr.fit()
    assert tr.stage == 2 and tr.epoch == 4
    assert torch.equal(_flat(tr.criterion.pose_net), pose1)      # ... and is frozen in stage 2
    assert tr.opt.param_groups[0]["lr"] == pytest.approx(1e-4 * 0.8)   # ExponentialLR 0.8
    assert len(tr.opt.param_groups) == 1 and all(p.requires_grad for p in tr.params)
    assert not any(id(p) in {id(q) for q in tr.params} for p in tr.model.encoder.parameters())   # encoder frozen
    assert not any(id(p) in {id(q) for q in tr.params} for p in tr.criterion.pose_net.parameters())
    assert not torch.equal(_flat(tr.model.decoder), dec_end1)    # fresh decoder, trained
    for k, v in enc0.items():
        assert torch.equal(tr.model.encoder.state_dict()[k], v), k

    # teachers: "final" = model after stage 1 (3 epochs); "first" = the model after stage-1 epoch stage2_teacher0_epoch
    # (here 0: model_epoch001) in the first stage-2 epoch, then it follows the student
    sd3 = torch.load(runs / "stage2/model_epoch003.pt", weights_only=True)
    sd1 = torch.load(runs / "stage2/model_epoch001.pt", weights_only=True)
    assert all(torch.equal(v, sd3[k]) for k, v in tr.teachers["final"].named_parameters())
    assert all(torch.equal(v, sd1[k]) for k, v in tr.teachers["first"].named_parameters())
    assert any(not torch.equal(v, sd3[k]) for k, v in tr.teachers["first"].named_parameters())
    assert all(not p.requires_grad for p in tr.teachers.parameters())
    assert not tr.teachers["final"].encoder.training and tr.teachers["final"].decoder.freeze == 1

    # var net trains, MuPredictor gets no gradient (the mask comparison is not differentiable): faithful, inert
    var0 = _flat(tr.stage2.var_decoder)
    mu0 = _flat(tr.stage2.mu)
    tr.epochs = 5
    tr.fit()
    assert not torch.equal(_flat(tr.stage2.var_decoder), var0)
    assert torch.equal(_flat(tr.stage2.mu), mu0)
    assert all(p.grad is None for p in tr.stage2.mu.parameters())
    sd4 = torch.load(runs / "stage2/model_epoch004.pt", weights_only=True)
    assert all(torch.equal(v, sd4[k]) for k, v in tr.teachers["first"].named_parameters())   # moved to epoch 4
    rows = (runs / "stage2/metrics.csv").read_text().splitlines()
    assert [r.split(",")[2] for r in rows[1:]] == ["1", "1", "1", "2", "2"]    # the stage column
    assert (runs / "stage2/model.pt").exists()


def test_resume_in_stage2_and_stage_boundary(synthetic_triplets):
    _, runs = synthetic_triplets
    cfg = _cfg(stage2_start_opt_epoch=1)
    tr = _trainer(cfg)
    tr.epochs = 3
    tr.fit()                                                     # last.ckpt written at the boundary, still stage 1
    tr_b = Trainer(cfg)
    assert tr_b.stage == 1 and tr_b.epoch == 3
    tr_b.epochs = 4
    tr_b.fit()                                                   # enters stage 2 after a resume
    assert tr_b.stage == 2

    var_w, dec_w, lr = _flat(tr_b.stage2), _flat(tr_b.model.decoder), tr_b.opt.param_groups[0]["lr"]
    tr2 = Trainer(cfg)                                           # resume in the middle of stage 2
    assert tr2.stage == 2 and tr2.epoch == 4 and tr2.stage2 is not None
    assert torch.equal(_flat(tr2.stage2), var_w) and torch.equal(_flat(tr2.model.decoder), dec_w)
    assert tr2.opt.param_groups[0]["lr"] == pytest.approx(lr)
    assert tr2.opt.state_dict()["state"]                         # NAdam moments restored
    tr2.fit()
    assert tr2.epoch == 5
    # stage2_start_opt_epoch = 1: the moving teacher never follows the student, it stays at stage-1 epoch 0
    sd1 = torch.load(runs / "stage2/model_epoch001.pt", weights_only=True)
    assert all(torch.equal(v, sd1[k]) for k, v in tr2.teachers["first"].named_parameters())
    with pytest.raises(ValueError, match="config differs"):
        Trainer(_cfg(stage2_gamma=0.5))


def test_unfrozen_encoder_is_recreated_in_stage2(synthetic_triplets):
    tr = _trainer(_cfg(freeze_encoder=False, var_net=False, dy_mu=False))
    init = {k: v.clone() for k, v in tr.model.encoder.state_dict().items()}
    tr.epochs = 3
    tr.fit()
    assert any(not torch.equal(tr.model.encoder.state_dict()[k], v) for k, v in init.items() if v.is_floating_point())
    tr._enter_stage2()
    assert all(torch.equal(tr.model.encoder.state_dict()[k], v) for k, v in init.items())   # re-created from its init
    enc_ids = {id(p) for p in tr.model.encoder.parameters()}
    assert enc_ids <= {id(p) for p in tr.params}                                            # and trained at the same lr
    assert tr.stage2 is None and tr.stage == 2
