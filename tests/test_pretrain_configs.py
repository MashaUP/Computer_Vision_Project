"""The six joint pre-training configs of the protocol (3 encoders x classic / dense): present, resolved as intended,
and identical wherever the comparison needs them to be (data, image size, batch size, seed)."""
import dataclasses
from pathlib import Path

import pytest

from training.lejepa import load_recipe
from training.trainer import RunConfig

RUNS = Path(__file__).resolve().parent.parent / "configs" / "runs"
EXPECTED = sorted((m, v) for m in ("flexdepth", "zipdepth", "bore") for v in ("classic", "dense"))
MAY_DIFFER = {"name", "model", "variant", "recipe", "grad_clip", "grad_checkpoint"}


def _cfg(model, variant):
    return RunConfig.from_yaml(RUNS / f"pretrain_{model}_joint_{variant}.yaml")


def test_exactly_the_six_pretrain_configs():
    found = sorted(tuple(p.stem.removeprefix("pretrain_").split("_joint_")) for p in RUNS.glob("pretrain_*_joint_*.yaml"))
    assert found == EXPECTED


@pytest.mark.parametrize("model,variant", EXPECTED)
def test_pretrain_config_resolves(model, variant):
    cfg = _cfg(model, variant)
    assert (cfg.task, cfg.name, cfg.model, cfg.recipe, cfg.dataset) == (
        "pretrain", f"pretrain_{model}_joint_{variant}", model, variant, "joint")
    assert set(cfg.train_lists) == {"nyu", "kitti"} and cfg.batch_size % 2 == 0
    assert cfg.lr is None and cfg.weight_decay is None and cfg.epochs is None and cfg.warmup_epochs is None  # recipe's
    r = load_recipe(cfg.recipe, dataset=cfg.dataset, model=cfg.model)
    if variant == "classic":
        assert cfg.grad_clip == r.grad_clip == 0 and r.sched_interval == "step"
        assert r.weight_decay == (5e-2 if model == "bore" else 5e-4)
    else:
        assert cfg.grad_clip == 0 and r.grad_clip is None and r.sched_interval == "epoch"


def test_pretrain_configs_differ_only_where_they_must():
    cfgs = {mv: dataclasses.asdict(_cfg(*mv)) for mv in EXPECTED}
    common = [{k: v for k, v in c.items() if k not in MAY_DIFFER} for c in cfgs.values()]
    assert all(c == common[0] for c in common)
