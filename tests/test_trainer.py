"""End-to-end trainer runs on a tiny synthetic dataset (CPU): pre-training, resume, fine-tuning
with a frozen encoder (random + BatchNorm re-estimation, and LeJEPA init), evaluation."""
import csv

import numpy as np
import pytest
import torch
from PIL import Image

from models.baselines import build_model
from sota.loader import BaselineNotAvailable
from training.losses import silog_loss
from training.trainer import EpochSampler, RunConfig, Trainer, evaluate_run


@pytest.fixture
def roots(tmp_path, monkeypatch):
    data, runs = tmp_path / "data", tmp_path / "runs"
    (data / "rgb").mkdir(parents=True)
    (data / "depth").mkdir()
    rng = np.random.default_rng(0)
    lines = []
    for i in range(8):
        Image.fromarray(rng.integers(0, 255, (96, 128, 3), dtype=np.uint8)).save(data / f"rgb/{i}.png")
        depth_mm = rng.integers(500, 9000, (96, 128)).astype(np.uint16)
        Image.fromarray(depth_mm).save(data / f"depth/{i}.png")
        lines.append(f"rgb/{i}.png depth/{i}.png")
    (data / "pairs.txt").write_text("\n".join(lines))
    (data / "frames.txt").write_text("\n".join(ln.split()[0] for ln in lines))
    monkeypatch.setenv("LG_DATA_ROOT", str(data))
    monkeypatch.setenv("LG_RUNS_ROOT", str(runs))
    return data, runs


def _pretrain_cfg(**kw):
    base = dict(task="pretrain", name="pre", model="meter", variant="xxs", dataset="nyu", recipe="dense",
                train_list="frames.txt", image_size=[128, 192], batch_size=2, num_workers=0, epochs=2,
                warmup_epochs=1, max_steps_per_epoch=2, log_every=1, device="cpu")
    base.update(kw)
    return RunConfig(**base)


def test_pretrain_resume_and_finetune(roots):
    _, runs = roots
    first = Trainer(_pretrain_cfg(epochs=2))
    first.epochs = 1                                              # interrupted after epoch 0
    first.fit()
    tr = Trainer(_pretrain_cfg(epochs=2))                         # same run name and config: resumes
    assert tr.epoch == 1 and tr.step == 2
    tr.fit()
    rows = list(csv.DictReader(open(runs / "pre/metrics.csv")))
    assert [r["epoch"] for r in rows] == ["0", "1"] and rows[-1]["step"] == "4"
    pretrained = torch.load(runs / "pre/encoder.pt", weights_only=True)

    ft = dict(task="finetune", model="meter", variant="xxs", dataset="nyu", train_list="pairs.txt",
              val_list="pairs.txt", image_size=[128, 192], batch_size=2, num_workers=0, epochs=1,
              warmup_epochs=1, max_steps_per_epoch=2, device="cpu", log_every=1)
    Trainer(RunConfig(name="ft_lejepa", init="lejepa", encoder_ckpt=str(runs / "pre/encoder.pt"), **ft)).fit()
    after = torch.load(runs / "ft_lejepa/model.pt", weights_only=True)
    for k, v in pretrained.items():                              # frozen encoder: untouched, BN stats included
        assert torch.equal(after[f"encoder.{k}"], v), k
    row = list(csv.DictReader(open(runs / "ft_lejepa/metrics.csv")))[-1]
    assert float(row["val_abs_rel"]) > 0

    Trainer(RunConfig(name="ft_random", init="random", bn_recal_batches=2, **ft)).fit()
    res = evaluate_run(RunConfig(name="ft_random", init="random", **ft), "pairs.txt")
    assert set(res) == {"none", "median", "scale_shift"} and all(np.isfinite(list(res["median"].values())))
    assert (runs / "ft_random/test_metrics_pairs.json").exists()


@pytest.mark.parametrize("recipe", ["classic", "classic_phase1", "dense_phase1"])
def test_pretrain_recipes_run(roots, recipe):
    model = "flexdepth" if recipe == "classic" else "meter"      # METER needs view sizes divisible by 32
    clip = {"grad_clip": 0.0} if recipe == "classic" else {}     # the classic recipe forbids clipping
    cfg = _pretrain_cfg(name=f"pre_{recipe}", recipe=recipe, model=model, variant=None, epochs=1, **clip)
    try:
        Trainer(cfg).fit()
    except Exception as e:  # noqa: BLE001
        if "submodule" in str(e):
            pytest.skip(str(e))
        raise


def test_resume_refuses_a_different_config(roots):
    first = Trainer(_pretrain_cfg(epochs=2))
    first.epochs = 1
    first.fit()
    with pytest.raises(ValueError, match="lr"):
        Trainer(_pretrain_cfg(epochs=2, lr=1e-3))
    Trainer(_pretrain_cfg(epochs=2, num_workers=1, log_every=7))  # harmless keys may change


def test_resume_in_the_middle_of_an_epoch(roots):
    _, runs = roots
    cfg = _pretrain_cfg(epochs=1, max_steps_per_epoch=4, ckpt_minutes=0)   # checkpoint after every step
    tr, orig, calls = Trainer(cfg), None, []
    orig = tr._loss

    def interrupted(batch):
        if len(calls) == 2:
            raise KeyboardInterrupt
        calls.append(1)
        return orig(batch)

    tr._loss = interrupted
    with pytest.raises(KeyboardInterrupt):
        tr.fit()
    tr2 = Trainer(cfg)
    assert (tr2.epoch, tr2.batch_in_epoch, tr2.step, tr2.n) == (0, 2, 2, 2) and tr2.sums["loss"] > 0
    tr2.fit()
    rows = list(csv.DictReader(open(runs / "pre/metrics.csv")))
    assert len(rows) == 1 and rows[0]["step"] == "4"


def test_finetune_val_every_and_bn_list(roots):
    _, runs = roots
    cfg = RunConfig(task="finetune", name="ft", model="meter", variant="xxs", dataset="nyu", train_list="pairs.txt",
                    val_list="pairs.txt", bn_list="frames.txt", init="random", bn_recal_batches=1, epochs=2,
                    val_every=2, warmup_epochs=1, image_size=[128, 192], batch_size=2, num_workers=0,
                    max_steps_per_epoch=1, device="cpu")
    Trainer(cfg).fit()
    rows = list(csv.DictReader(open(runs / "ft/metrics.csv")))
    assert rows[0]["val_abs_rel"] == "" and float(rows[1]["val_abs_rel"]) > 0     # same columns every epoch


def test_epoch_sampler_resumes_with_the_tail_of_the_permutation():
    s = EpochSampler(10, seed=0)
    s.set(3)
    full = list(s)
    s.set(3, 4)
    assert sorted(full) == list(range(10)) and list(s) == full[4:] and len(s) == 6
    s.set(4)
    assert list(s) != full                                        # another epoch, another order


def test_silog_without_valid_pixel_is_zero_not_nan():
    p = torch.rand(2, 1, 4, 4, requires_grad=True) + 0.1
    loss = silog_loss(p, p.detach(), torch.zeros_like(p, dtype=torch.bool))
    assert loss == 0
    loss.backward()


def test_depth_conversion_uses_the_default_min_depth():
    """FlexDepth at sigmoid 0.5 must give ~0.2 m (min_depth 0.1), not 0.002 m (min_depth 1e-3)."""
    try:
        model = build_model("flexdepth")
    except BaselineNotAvailable as e:
        pytest.skip(str(e))
    tr = Trainer.__new__(Trainer)
    tr.model, tr.cap, tr.range_max = model, 10.0, 10.0
    depth = tr._depth(torch.full((1, 1, 4, 4), 0.5), (4, 4))
    assert depth.min() >= 0.1 and depth.max() <= 10.0


def test_deepest_channels_on_the_model_device():
    """The probe image is created where the parameters are (it crashed on GPU/MPS)."""
    assert build_model("meter").to("meta").deepest_channels() == 160


def test_check_list_rejects_test_and_val_scenes(tmp_path, monkeypatch, capsys):
    from data.datasets import check_list
    monkeypatch.setenv("LG_DATA_ROOT", str(tmp_path))
    (tmp_path / "splits").mkdir()
    lst = tmp_path / "frames.txt"
    lst.write_text("nyu/raw/kitchen_0001a/r-1000.1-1.ppm\nnyu/raw/office_0003/r-1000.2-2.ppm\n")
    check_list(lst, "nyu", "pretrain")                                     # no split files: warns, does not fail
    assert "missing" in capsys.readouterr().out
    (tmp_path / "splits/nyu_test_scenes.txt").write_text("kitchen_0001\n")
    (tmp_path / "splits/nyu_raw_val_scenes.txt").write_text("office_0003\n")
    with pytest.raises(ValueError, match="kitchen_0001"):
        check_list(lst, "nyu", "val")                                      # val role: only the test scenes are banned
    lst.write_text("nyu/raw/office_0003/r-1000.2-2.ppm\n")
    check_list(lst, "nyu", "val")
    with pytest.raises(ValueError, match="office_0003"):
        check_list(lst, "nyu", "train")
    lab = tmp_path / "labeled.txt"                                         # labelled pairs: the scene is the 3rd column
    lab.write_text("nyu/labeled/train/0001_rgb.png nyu/labeled/train/0001_depth.png office_0003a\n")
    with pytest.raises(ValueError, match="office_0003"):
        check_list(lab, "nyu", "train")
    other = tmp_path / "other.txt"
    other.write_text("some/path.png other/depth.png\n")
    check_list(other, "nyu", "train")
    assert "do not name their scene" in capsys.readouterr().out
    check_list(lst, "kitti", "train")                                      # KITTI: not checked yet


# ---------------------------------------------------------------- joint NYU + KITTI pre-training
from data.datasets import JointFrames, random_aspect_crop          # noqa: E402
from training.trainer import BalancedEpochSampler                   # noqa: E402


def test_random_aspect_crop_kitti_to_4_3_and_nyu_unchanged():
    kitti = torch.rand(3, 375, 1242)
    seen = set()
    for _ in range(20):
        c = random_aspect_crop(kitti, 288 / 384)
        assert c.shape == (3, 375, 500)
        # the crop is a contiguous window of the frame: find its left offset
        left = next(x for x in range(1242 - 500 + 1) if torch.equal(kitti[:, :, x:x + 500], c))
        seen.add(left)
    assert len(seen) > 1                                             # random position
    nyu = torch.rand(3, 480, 640)
    assert random_aspect_crop(nyu, 288 / 384) is nyu                 # already 4:3: untouched
    tall = torch.rand(3, 600, 400)
    assert random_aspect_crop(tall, 0.75).shape == (3, 300, 400)


def test_balanced_sampler_half_half_every_batch_and_resume():
    sizes, bs = [10, 4], 4                                           # source 0 = 0..9, source 1 = 10..13
    s = BalancedEpochSampler(sizes, bs, seed=3)
    assert s.n_batches == 5 and s.epoch_len == 20
    flat = list(s)
    batches = [flat[i:i + bs] for i in range(0, len(flat), bs)]
    for b in batches:
        assert sum(i < 10 for i in b) == 2 and sum(i >= 10 for i in b) == 2
    assert sorted(i for i in flat if i < 10) == list(range(10))     # largest source: each frame once
    small = [i for i in flat if i >= 10]
    assert set(small) == set(range(10, 14)) and len(small) == 10    # smaller source cycled
    assert flat == list(BalancedEpochSampler(sizes, bs, seed=3))    # deterministic
    s.set(1)
    assert list(s) != flat                                           # new order every epoch
    s.set(0, start=8)
    assert list(s) == flat[8:] and len(s) == 12                      # resume mid-epoch
    with pytest.raises(ValueError, match="multiple of 2"):
        BalancedEpochSampler(sizes, 3, seed=0)


@pytest.fixture
def joint_roots(roots):
    data, runs = roots
    (data / "kitti").mkdir()
    rng = np.random.default_rng(1)
    lines = []
    for i in range(6):                                               # KITTI-like frames, much wider than 4:3
        Image.fromarray(rng.integers(0, 255, (60, 200, 3), dtype=np.uint8)).save(data / f"kitti/{i}.png")
        lines.append(f"kitti/{i}.png")
    (data / "kitti_frames.txt").write_text("\n".join(lines))
    return data, runs


def test_joint_frames_shapes_and_order(joint_roots):
    data, _ = joint_roots
    ds = JointFrames({"nyu": data / "frames.txt", "kitti": data / "kitti_frames.txt"}, data, (96, 128))
    assert ds.names == ["nyu", "kitti"] and ds.sizes == [8, 6] and len(ds) == 14
    for i in (0, 7, 8, 13):
        assert ds[i].shape == (3, 96, 128)
    with pytest.raises(ValueError, match="at least two"):
        JointFrames({"nyu": data / "frames.txt"}, data, (96, 128))


def test_joint_pretrain_runs_resumes_and_is_refused_for_finetune(joint_roots):
    _, runs = joint_roots
    lists = {"nyu": "frames.txt", "kitti": "kitti_frames.txt"}
    cfg = _pretrain_cfg(name="joint", dataset="joint", train_list="", train_lists=lists, batch_size=4,
                        epochs=2, max_steps_per_epoch=None)
    first = Trainer(cfg)
    assert isinstance(first.sampler, BalancedEpochSampler) and first.sampler.epoch_len == 16  # ceil(8 / 2) = 4 batches x 4
    first.epochs = 1
    first.fit()
    tr = Trainer(cfg)                                                # resumes the joint run
    assert tr.epoch == 1 and tr.step == 4
    tr.fit()
    rows = list(csv.DictReader(open(runs / "joint/metrics.csv")))
    assert [r["epoch"] for r in rows] == ["0", "1"] and rows[-1]["step"] == "8"
    assert (runs / "joint/encoder.pt").exists()

    with pytest.raises(ValueError, match="train_lists"):
        Trainer(_pretrain_cfg(name="joint_bad", dataset="joint", train_list=""))
    with pytest.raises(ValueError, match="multiple of 2"):
        Trainer(_pretrain_cfg(name="joint_odd", dataset="joint", train_list="", train_lists=lists, batch_size=3))
    ft = dict(task="finetune", model="meter", variant="xxs", train_list="pairs.txt", image_size=[128, 192],
              batch_size=2, num_workers=0, epochs=1, device="cpu")
    with pytest.raises(ValueError, match="one dataset"):
        Trainer(RunConfig(name="ft_joint", dataset="joint", **ft))


def test_random_arm_bn_on_the_joint_frames(joint_roots, capsys):
    _, runs = joint_roots
    cfg = RunConfig(task="finetune", name="ft_bn_joint", model="meter", variant="xxs", dataset="nyu",
                    train_list="pairs.txt", init="random", bn_lists={"nyu": "frames.txt", "kitti": "kitti_frames.txt"},
                    bn_image_size=[128, 128], bn_recal_batches=2, epochs=1, warmup_epochs=1, image_size=[128, 192],
                    batch_size=2, num_workers=0, max_steps_per_epoch=1, device="cpu")
    Trainer(cfg).fit()
    assert "re-estimated on 2 batches" in capsys.readouterr().out
    with pytest.raises(ValueError, match="not both"):
        Trainer(RunConfig(**{**cfg.__dict__, "name": "ft_both", "bn_list": "frames.txt"}))


@pytest.mark.parametrize("freeze", [True, False])
def test_finetune_frozen_or_unfrozen_encoder(roots, freeze):
    cfg = RunConfig(task="finetune", name=f"ft_freeze_{freeze}", model="meter", variant="xxs", dataset="nyu",
                    train_list="pairs.txt", bn_list="frames.txt", init="random", bn_recal_batches=1, epochs=1,
                    warmup_epochs=1, image_size=[128, 192], batch_size=2, num_workers=0, max_steps_per_epoch=2,
                    device="cpu", freeze_encoder=freeze)
    tr = Trainer(cfg)
    before = {k: v.clone() for k, v in tr.model.encoder.state_dict().items()}
    n_enc = sum(1 for p in tr.model.encoder.parameters())
    assert len(tr.opt.param_groups) == 1                                     # same lr for encoder and decoder
    assert (len(tr.params) > n_enc) != freeze and tr.model.encoder.training != freeze
    tr.fit()
    changed = any(not torch.equal(before[k], v) for k, v in tr.model.encoder.state_dict().items())
    assert changed != freeze                                                 # weights and BatchNorm stats


# ---------------------------------------------------------------- classic recipe aligned with the official LeJEPA code
from pathlib import Path                                            # noqa: E402

import yaml                                                         # noqa: E402

from training.lejepa import CONFIG_DIR                              # noqa: E402


def _recipe_file(tmp_path, base, name=None, **changes):
    """A recipe derived from configs/lejepa/<base>.yaml, with METER-friendly view sizes and few slices (fast on CPU)."""
    r = yaml.safe_load((CONFIG_DIR / f"{base}.yaml").read_text())
    r.update(global_size=128, local_size=64, num_slices=32, **changes)
    path = tmp_path / f"{name or base}.yaml"
    path.write_text(yaml.safe_dump(r))
    return str(path)


def _record_lrs(tr, stop_after=None):
    """Wrap the loss to record the lr of every step; optionally interrupt the run after ``stop_after`` steps."""
    lrs, orig = [], tr._loss

    def wrapped(batch):
        if stop_after is not None and len(lrs) == stop_after:
            raise KeyboardInterrupt
        lrs.append(tr.opt.param_groups[0]["lr"])
        return orig(batch)

    tr._loss = wrapped
    return lrs


def test_classic_schedule_steps_every_batch_dense_every_epoch(roots, tmp_path):
    # 2 epochs x 2 batches, warm-up 1 epoch: LinearLR from lr / 100, then cosine down to lr / 1000
    tr = Trainer(_pretrain_cfg(name="sched_classic", recipe=_recipe_file(tmp_path, "classic"), grad_clip=0.0))
    assert tr.sched_per_step and tr.bpe == 2
    lrs = _record_lrs(tr)
    tr.fit()
    lr = 5e-4
    assert lrs == pytest.approx([lr / 100, 0.505 * lr, lr, (lr + lr / 1000) / 2])
    tr = Trainer(_pretrain_cfg(name="sched_dense", recipe=_recipe_file(tmp_path, "dense")))
    assert not tr.sched_per_step
    lrs = _record_lrs(tr)
    tr.fit()
    lr = 5e-3
    assert lrs == pytest.approx([lr / 100, lr / 100, lr, lr])           # METER: once per epoch, as before


def test_classic_schedule_survives_a_mid_epoch_resume(roots, tmp_path):
    recipe = _recipe_file(tmp_path, "classic")
    whole = Trainer(_pretrain_cfg(name="whole", recipe=recipe, grad_clip=0.0))
    expected = _record_lrs(whole)
    whole.fit()
    cfg = _pretrain_cfg(name="cut", recipe=recipe, grad_clip=0.0, ckpt_minutes=0)   # checkpoint after every step
    tr = Trainer(cfg)
    before = _record_lrs(tr, stop_after=3)
    with pytest.raises(KeyboardInterrupt):
        tr.fit()
    tr2 = Trainer(cfg)
    assert (tr2.epoch, tr2.batch_in_epoch, tr2.step) == (1, 1, 3)
    after = _record_lrs(tr2)
    tr2.fit()
    assert len(expected) == 4 and before + after == pytest.approx(expected)


def test_classic_refuses_clipping_and_the_trainer_applies_by_model(roots, tmp_path):
    classic = _recipe_file(tmp_path, "classic")
    with pytest.raises(ValueError, match="grad_clip: 0"):
        Trainer(_pretrain_cfg(name="clip", recipe=classic))              # run default: grad_clip 1.0
    with pytest.raises(ValueError, match="scheduler must be cosine"):
        Trainer(_pretrain_cfg(name="steplr", recipe=classic, grad_clip=0.0, scheduler="step"))
    per_model = _recipe_file(tmp_path, "dense", name="per_model", by_model={"meter": {"weight_decay": 0.123}})
    tr = Trainer(_pretrain_cfg(name="wd", recipe=per_model))
    assert tr.recipe.weight_decay == tr.opt.param_groups[0]["weight_decay"] == 0.123


def test_resume_refuses_a_changed_recipe_and_accepts_an_older_checkpoint(roots, tmp_path, capsys):
    _, runs = roots
    recipe = _recipe_file(tmp_path, "dense")
    cfg = _pretrain_cfg(name="rec", recipe=recipe)
    first = Trainer(cfg)
    first.epochs = 1
    first.fit()
    stored = yaml.safe_load((runs / "rec/recipe.yaml").read_text())
    assert (stored["lambd"], stored["num_slices"], stored["sched_interval"]) == (0.02, 32, "epoch")
    r = yaml.safe_load(Path(recipe).read_text())
    Path(recipe).write_text(yaml.safe_dump({**r, "lambd": 0.05}))      # same run config, edited recipe file
    with pytest.raises(ValueError, match="lambd"):
        Trainer(cfg)
    Path(recipe).write_text(yaml.safe_dump(r))
    ckpt = runs / "rec/last.ckpt"                                     # a checkpoint written before recipes were stored
    s = torch.load(ckpt, weights_only=False)
    del s["recipe"]
    torch.save(s, ckpt)
    (runs / "rec/recipe.yaml").unlink()
    tr = Trainer(cfg)
    assert "no stored recipe" in capsys.readouterr().out and (runs / "rec/recipe.yaml").exists()
    tr.fit()
    assert torch.load(ckpt, weights_only=False)["recipe"]["lambd"] == 0.02


# ---------------------------------------------------------------- audit fixes (9/12)
def test_recalibrate_batchnorm_restores_momentum_and_changes_stats():
    from training.trainer import recalibrate_batchnorm
    enc = torch.nn.Sequential(torch.nn.Conv2d(3, 4, 3), torch.nn.BatchNorm2d(4))
    bn = enc[1]
    before = bn.running_mean.clone()
    n = recalibrate_batchnorm(enc, enc, [torch.rand(2, 3, 8, 8) + 2 for _ in range(3)], "cpu")
    assert n == 3 and bn.momentum == 0.1                       # not left at None (cumulative average)
    assert not torch.equal(bn.running_mean, before) and not enc.training


def test_resume_compares_a_missing_config_key_with_its_default(roots):
    _, runs = roots
    first = Trainer(_pretrain_cfg(epochs=2))
    first.epochs = 1
    first.fit()
    ckpt = runs / "pre" / "last.ckpt"
    state = torch.load(ckpt, map_location="cpu", weights_only=False)
    del state["config"]["grad_clip"]                           # a run from before the key existed
    torch.save(state, ckpt)
    default = RunConfig.__dataclass_fields__["grad_clip"].default
    with pytest.raises(ValueError, match="grad_clip"):
        Trainer(_pretrain_cfg(epochs=2, grad_clip=default + 1.0))   # non-default value: refused
    Trainer(_pretrain_cfg(epochs=2, grad_clip=default))             # default value: resumes


def test_evaluate_run_honours_precision_fp32(roots, monkeypatch):
    import training.trainer as T
    _, runs = roots
    seen = {}

    def fake_eval(self, test):
        seen["p"] = self.precision
        return {}
    monkeypatch.setattr(T.Trainer, "evaluate", fake_eval)
    monkeypatch.setattr(T, "precision_for", lambda dev: "fp16-mixed")
    (runs / "ev_prec").mkdir(parents=True)
    torch.save(build_model("meter", "xxs").state_dict(), runs / "ev_prec" / "model.pt")
    cfg = RunConfig(task="finetune", name="ev_prec", model="meter", variant="xxs", dataset="nyu", train_list="pairs.txt",
                    image_size=[128, 192], device="cpu", precision="fp32")
    T.evaluate_run(cfg, "pairs.txt")
    assert seen["p"] == "fp32"
    T.evaluate_run(RunConfig(**{**cfg.__dict__, "precision": "auto"}), "pairs.txt")
    assert seen["p"] == "fp16-mixed"


def test_public_range_flexdepth_kitti_is_100():
    from training.trainer import PUBLIC_RANGE
    assert PUBLIC_RANGE[("flexdepth", "kitti")] == 100.0 and ("flexdepth", "nyu") not in PUBLIC_RANGE


def test_missing_rect_png_is_an_error_once_the_cache_is_in_use(tmp_path):
    from data.datasets import ImageList, frame_path
    raw = "nyu/raw/kitchen_0001/r-1.ppm"
    (tmp_path / "nyu/raw/kitchen_0001").mkdir(parents=True)
    (tmp_path / "list.txt").write_text(raw + "\n")
    assert frame_path(tmp_path, raw, "nyu") == tmp_path / raw          # no cache at all: raw frame
    (tmp_path / "nyu/rect").mkdir()
    with pytest.raises(FileNotFoundError, match="make-png"):
        frame_path(tmp_path, raw, "nyu")
    with pytest.raises(FileNotFoundError, match="1/1 frames"):
        ImageList(tmp_path / "list.txt", tmp_path, (96, 128), dataset="nyu")
    ImageList(tmp_path / "list.txt", tmp_path, (96, 128))               # dataset-less: untouched


def test_lejepa_arm_recalibrates_bn_only_with_bn_lists(joint_roots, capsys):
    data, runs = joint_roots
    enc = runs / "enc.pt"
    runs.mkdir(parents=True, exist_ok=True)
    torch.save(build_model("meter", "xxs").encoder.state_dict(), enc)
    common = dict(task="finetune", model="meter", variant="xxs", dataset="nyu", train_list="pairs.txt", init="lejepa",
                  encoder_ckpt=str(enc), bn_image_size=[128, 128], bn_recal_batches=2, epochs=1, warmup_epochs=1,
                  image_size=[128, 192], batch_size=2, num_workers=0, max_steps_per_epoch=1, device="cpu")
    Trainer(RunConfig(name="lj_bn", bn_lists={"nyu": "frames.txt", "kitti": "kitti_frames.txt"}, **common))
    assert "re-estimated on 2 batches" in capsys.readouterr().out
    Trainer(RunConfig(name="lj_nobn", **common))
    assert "re-estimated" not in capsys.readouterr().out


def test_select_best_keeps_the_epoch_with_the_lowest_val_abs_rel(roots):
    _, runs = roots
    kw = dict(task="finetune", model="meter", variant="xxs", dataset="nyu", train_list="pairs.txt", init="random",
              bn_list="frames.txt", bn_recal_batches=1, epochs=3, warmup_epochs=1, image_size=[128, 192], batch_size=2,
              num_workers=0, max_steps_per_epoch=1, device="cpu")
    with pytest.raises(ValueError, match="select_best needs a val_list"):
        Trainer(RunConfig(name="nobest", select_best=True, **kw))
    Trainer(RunConfig(name="best", val_list="pairs.txt", select_best=True, **kw)).fit()
    rows = list(csv.DictReader(open(runs / "best/metrics.csv")))
    best = min(range(3), key=lambda i: float(rows[i]["val_abs_rel"])) + 1
    assert (runs / "best/best_epoch.txt").read_text().strip() == str(best)
    model_pt = torch.load(runs / "best/model.pt", weights_only=True)
    epoch_pt = torch.load(runs / f"best/model_epoch{best:03d}.pt", weights_only=True)
    assert all(torch.equal(model_pt[k], epoch_pt[k]) for k in model_pt)
