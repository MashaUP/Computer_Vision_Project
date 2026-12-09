import pytest
import torch

from data.views import make_views
from models.baselines import METER
from training.lejepa import CONFIG_DIR, LeJEPALoss, lejepa_step, load_recipe


@pytest.mark.parametrize("variant", ["classic", "dense"])
def test_recipe_and_views(variant, images):
    r = load_recipe(variant)
    g, l = make_views(images, r)
    assert len(g) == r.n_global and len(l) == r.n_local
    assert g[0].shape == (2, 3, r.global_size, r.global_size)
    assert l[0].shape == (2, 3, r.local_size, r.local_size)
    assert all(v.min() >= -1e-6 and v.max() <= 1.0 + 1e-6 for v in g + l)


def test_dense_pairs_share_the_crop(images):
    """With colour augmentation switched off, the two views of each dense crop are identical."""
    r = load_recipe("dense")
    torch.manual_seed(0)
    from data import views as V

    identity = lambda global_view, solarize_p=0.0: (lambda im: im)  # noqa: E731
    orig, V.colour_transform = V.colour_transform, identity
    try:
        g, l = make_views(images, r)
    finally:
        V.colour_transform = orig
    for a, b in zip(g[0::2] + l[0::2], g[1::2] + l[1::2]):
        assert torch.equal(a, b)


@pytest.mark.parametrize("variant", ["classic", "dense"])
def test_lejepa_step_on_meter(variant, images):
    model = METER("xxs").train()
    # METER's MobileViT blocks need view sizes divisible by 32 (phase 1 used 256 / 128 px);
    # fewer slices keep the CPU test fast
    r = load_recipe(variant, num_slices=64, global_size=256, local_size=128)
    crit = LeJEPALoss(model.deepest_channels(), r)
    out = lejepa_step(model.encode, crit, images)
    assert torch.isfinite(out["loss"]) and out["loss"] > 0
    out["loss"].backward()
    grads = [p.grad for p in model.encoder.parameters()]
    assert all(g is not None and torch.isfinite(g).all() for g in grads)


def test_classic_recipe_matches_the_official_optimisation():
    """Official LeJEPA (README, MINIMAL.md): no gradient clipping, schedule stepped every batch, final lr = lr / 1000,
    weight decay 5e-4 for CNN encoders and 5e-2 for transformers (BoRe-Depth's encoder is MPViT)."""
    r = load_recipe("classic")
    assert (r.grad_clip, r.sched_interval, r.eta_min_ratio, r.lr) == (0.0, "step", 1e-3, 5e-4)
    assert r.weight_decay == load_recipe("classic", model="flexdepth").weight_decay == 5e-4
    assert load_recipe("classic", model="zipdepth").weight_decay == 5e-4
    assert load_recipe("classic", model="bore").weight_decay == 5e-2
    assert load_recipe("classic", model="bore", weight_decay=1e-3).weight_decay == 1e-3   # keyword overrides win
    d = load_recipe("dense", model="bore")                    # METER recipe: unchanged, per-epoch schedule
    assert (d.grad_clip, d.sched_interval, d.weight_decay) == (None, "epoch", 5e-2)


def test_by_model_blocks_are_checked(tmp_path):
    base = (CONFIG_DIR / "dense.yaml").read_text()
    bad_model = tmp_path / "bad_model.yaml"
    bad_model.write_text(base + "by_model:\n  flexdpeth: {lr: 1.0e-3}\n")
    with pytest.raises(ValueError, match="flexdpeth"):
        load_recipe(str(bad_model), model="flexdepth")
    bad_key = tmp_path / "bad_key.yaml"
    bad_key.write_text(base + "by_model:\n  bore: {weight_decy: 1.0e-3}\n")
    with pytest.raises(ValueError, match="weight_decy"):
        load_recipe(str(bad_key), model="flexdepth")          # a typo is caught even for another model
    with pytest.raises(ValueError, match="sched_interval"):
        load_recipe("dense", sched_interval="batch")
