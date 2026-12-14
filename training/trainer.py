"""One trainer for the whole protocol.

* ``task: pretrain``: LeJEPA pre-training of the encoder, classic or dense (any recipe in
  ``configs/lejepa/``). Trains encoder + projector; writes ``encoder.pt``.
* ``task: finetune``: step 3. The encoder is initialised (``random``, ``lejepa`` from a pre-training
  run, or ``public``), **frozen in eval mode**, and only the decoder is trained with the same
  procedure for every arm (``freeze_encoder: false``, ablation: the encoder is trained too, same lr). For ``random`` the BatchNorm statistics are first re-estimated on
  the unlabelled frames of ``bn_list`` (without it, on the RGB column of ``train_list``).
  Step-3 loss (decided 28/11): the original loss of each model, i.e. ``photometric`` for FlexDepth
  and BoRe-Depth (self-supervised, frame triplets) and ``zipdepth`` for ZipDepth (``ZipDepthLoss``
  on Depth Anything V2 pseudo-depth, as in its original training); ``silog`` (ground truth) is a reference.

Common to both: seeding, automatic precision (fp32 on Pascal, fp16 autocast otherwise, never
bf16), AdamW, linear warm-up + cosine schedule, gradient clipping, CSV logging, and
**checkpoint + automatic resume**: ``last.ckpt`` is written atomically at the end
of every epoch and every ``ckpt_minutes``; re-running the same command continues from it (lab
machines restart every three months). The sample order is the same as without the interruption; the
random augmentation after a mid-epoch resume is not. A resume with a different configuration (other
than ``device``, ``num_workers``, ``log_every``, ``ckpt_minutes``) is refused, and so is a pre-training resume
whose recipe (as resolved from ``configs/lejepa/``) changed.

Pre-training takes its schedule from the recipe: warm-up + cosine advanced every batch (``sched_interval: step``,
the official LeJEPA code, recipe ``classic``) or once per epoch (``epoch``, METER and phase 1, recipe ``dense``).
A recipe with ``grad_clip`` set requires that value in the run config (``classic``: 0, no clipping).

Run directory: ``<runs root>/<name>/`` with ``config.yaml``, ``metrics.csv``, ``last.ckpt``, for pre-training
``recipe.yaml`` (the resolved recipe), and for fine-tuning ``model_epoch<NNN>.pt`` after every epoch (1-based)
besides the final ``model.pt`` (the last epoch, or with ``select_best`` the epoch with the lowest validation
abs_rel, named in ``best_epoch.txt``).
"""
from __future__ import annotations

import dataclasses
import math
import os
import random
import shutil
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from torch.utils.data import DataLoader, Dataset, Sampler

from data.datasets import DepthPairs, ImageList, JointFrames, PseudoDepthList, TripletList, check_list
from evaluation.metrics import CAPS, METRICS, MIN_DEPTH, depth_metrics, mean_metrics
from models.baselines import build_model
from models.public_weights import load_public_weights
from sota.loader import load_zipdepth_loss
from training.lejepa import LeJEPALoss, lejepa_step, load_recipe
from training.losses import silog_loss
from training.bore_loss import BoReLoss
from training.photometric import PhotometricLoss, dynamic_masks
from utils import paths
from utils.device import autocast, pick_device, precision_for
from utils.io import append_csv_row, save_json
from utils.seed import seed_worker, set_seed

DEPTH_SCALE = {"nyu": 1000.0, "kitti": 256.0}
RESUME_FREE = {"device", "num_workers", "log_every", "ckpt_minutes"}   # may change between a run and its resume


@dataclass
class RunConfig:
    task: str                              # "pretrain" | "finetune"
    name: str                              # run directory name
    model: str                             # flexdepth | zipdepth | bore | meter
    variant: str | None = None
    dataset: str = "nyu"                   # nyu | kitti | joint (pretrain only: NYU raw + KITTI raw, balanced)
    train_list: str = ""                   # list file (absolute, or relative to the data root)
    train_lists: dict[str, str] | None = None  # dataset 'joint': {nyu: frames list, kitti: frames list}
    val_list: str | None = None
    image_size: list[int] = field(default_factory=lambda: [256, 320])  # (H, W) fed to the network
    crop: list[int] | None = None          # finetune: random crop at full resolution (KITTI: [352, 1216])
    # pretrain
    recipe: str = "classic"
    # finetune
    init: str = "random"                   # random | lejepa | public
    encoder_ckpt: str | None = None        # lejepa: path to encoder.pt of a pre-training run
    loss: str = "silog"                    # photometric (FlexDepth) | bore (BoRe-Depth) | zipdepth (ZipDepth) | silog (ground truth, reference)
    smooth_weight: float = 1e-3            # photometric: edge-aware smoothness weight
    pose_pretrained: bool = True           # photometric: ImageNet ResNet-18 init for PoseNet
    pseudo_teacher: str = "dav2_vitl"      # zipdepth, bore: folder of <data root>/pseudo_depth/ (scripts/make_pseudo_depth.py)
    bn_recal_batches: int = 200
    bn_list: str | None = None             # random init: list of unlabelled frames for BatchNorm (default: train_list)
    bn_lists: dict[str, str] | None = None  # random init (protocol): the joint pre-training frames {nyu: ..., kitti: ...}
    bn_image_size: list[int] | None = None  # with bn_lists: the pre-training image_size (default: image_size)
    freeze_encoder: bool = True            # ablation (30/11): false trains the encoder too, same lr as the decoder
    # optimisation (pretrain: recipe values unless set here)
    epochs: int | None = None
    batch_size: int = 32
    lr: float | None = None
    weight_decay: float | None = None
    warmup_epochs: int | None = None
    eta_min_ratio: float | None = None
    grad_clip: float = 1.0                 # 0 = no clipping (FlexDepth original: 10; LeJEPA classic recipe: must be 0)
    optimizer: str = "adamw"               # adamw | nadam (FlexDepth original; weight_decay then defaults to 0)
    scheduler: str = "cosine"              # cosine (linear warm-up + cosine) | step (StepLR, no warm-up: FlexDepth original)
                                           # | onecycle (OneCycleLR stepped every batch, ZipDepth original: pct 0.05, div 25 / 1000)
    scheduler_step_size: int = 15          # scheduler: step
    scheduler_gamma: float = 0.1           # scheduler: step
    train_max_depth: float | None = None   # photometric, sigmoid-disparity decoder: depth range of the output (FlexDepth KITTI: 100);
                                           # default = the dataset cap; evaluation still uses the cap for the metrics
    # FlexDepth stage 2 (original ``--use_step_2``): fresh decoder, two frozen teachers, dynamic mask, uncertainty net
    stage2_epochs: int = 0                 # 0 = no stage 2; epochs is then the length of stage 1
    stage2_start_opt_epoch: int = 29       # original ``--start_opt_epoch``: the moving teacher follows the student until this epoch
    stage2_teacher0_epoch: int = 2         # the moving teacher starts as the model after this (0-based) stage-1 epoch (original: 2)
    stage2_gamma: float = 0.8              # stage-2 lr: ExponentialLR per epoch
    var_net: bool = False                  # stage 2: uncertainty net (original ``--use_var_net``)
    dy_mu: bool = False                    # stage 2: MuPredictor for the mask threshold (original ``--dy_mu``); needs var_net
    num_workers: int = 4
    seed: int = 0
    deterministic: bool = False
    device: str = "auto"
    precision: str = "auto"                # auto (utils.device: fp32 on Pascal, fp16 autocast otherwise) | fp32
    ckpt_minutes: float = 30.0
    log_every: int = 50
    val_every: int = 1                     # validate every N epochs (and always after the last one)
    select_best: bool = False              # finetune: model.pt = the epoch with the lowest val abs_rel (needs val_list)
    grad_checkpoint: bool = False          # BoRe only: recompute the MPViT stages in backward (fits batch 64, ~30% slower)
    max_steps_per_epoch: int | None = None  # cut every epoch short: pilot runs, or a fixed epoch size (BoRe / SC-DepthV3: 1000 steps)

    @classmethod
    def from_yaml(cls, path: str | Path, overrides: dict | None = None) -> "RunConfig":
        cfg = yaml.safe_load(Path(path).read_text()) or {}
        cfg.update(overrides or {})
        names = {f.name for f in dataclasses.fields(cls)}
        unknown = set(cfg) - names
        if unknown:
            raise ValueError(f"unknown config keys: {sorted(unknown)}")
        return cls(**cfg)


def _config_default(name: str, fallback):
    """Dataclass default of a config key (``fallback`` for the required ones)."""
    f = next(f for f in dataclasses.fields(RunConfig) if f.name == name)
    if f.default is not dataclasses.MISSING:
        return f.default
    return f.default_factory() if f.default_factory is not dataclasses.MISSING else fallback


def parse_overrides(pairs: list[str]) -> dict:
    """``key=value`` strings, values parsed as YAML (``epochs=2``, ``crop=[352,1216]``)."""
    out = {}
    for p in pairs or []:
        k, _, v = p.partition("=")
        out[k] = yaml.safe_load(v)
    return out


class EpochSampler(Sampler):
    """Deterministic permutation per (seed, epoch), started at ``start`` (to resume mid-epoch)."""

    def __init__(self, n: int, seed: int):
        self.n, self.seed, self.epoch, self.start = n, seed, 0, 0

    def set(self, epoch: int, start: int = 0):
        self.epoch, self.start = epoch, start

    def __iter__(self):
        g = torch.Generator().manual_seed(self.seed * 1000 + self.epoch)
        return iter(torch.randperm(self.n, generator=g)[self.start:].tolist())

    def __len__(self):
        return self.n - self.start

    @property
    def epoch_len(self) -> int:
        return self.n


class BalancedEpochSampler(Sampler):
    """Joint pre-training: every batch takes ``batch_size / len(sizes)`` samples from each source.

    Indices refer to a concatenation of the sources (:class:`data.datasets.JointFrames`). An epoch has
    ``ceil(max(sizes) / per_source)`` batches: the largest source is seen once, the smaller ones are reshuffled
    and cycled when they run out, so no dataset prevails. Deterministic per (seed, epoch); ``start`` resumes
    mid-epoch as in :class:`EpochSampler` (batches are consecutive blocks of ``batch_size`` indices).
    """

    def __init__(self, sizes: list[int], batch_size: int, seed: int):
        if batch_size % len(sizes):
            raise ValueError(f"joint pre-training: batch_size {batch_size} must be a multiple of {len(sizes)} "
                             "(same number of frames of each dataset per batch)")
        self.sizes, self.batch_size, self.seed = list(sizes), batch_size, seed
        self.per_source = batch_size // len(sizes)
        self.n_batches = math.ceil(max(sizes) / self.per_source)
        self.offsets = [sum(sizes[:k]) for k in range(len(sizes))]
        self.epoch, self.start = 0, 0

    def set(self, epoch: int, start: int = 0):
        self.epoch, self.start = epoch, start

    def _source_order(self, k: int) -> torch.Tensor:
        need, n = self.n_batches * self.per_source, self.sizes[k]
        g = torch.Generator().manual_seed((self.seed * 1000 + self.epoch) * 16 + k)
        perms = [torch.randperm(n, generator=g) for _ in range(math.ceil(need / n))]
        return torch.cat(perms)[:need] + self.offsets[k]

    def _flat(self) -> list[int]:
        orders = [self._source_order(k) for k in range(len(self.sizes))]
        blocks = [o.view(self.n_batches, self.per_source) for o in orders]
        return torch.cat(blocks, dim=1).reshape(-1).tolist()   # batch b = [source 0 block b, source 1 block b, ...]

    def __iter__(self):
        return iter(self._flat()[self.start:])

    def __len__(self):
        return self.epoch_len - self.start

    @property
    def epoch_len(self) -> int:
        return self.n_batches * self.batch_size


def _resolve(p: str | None) -> Path | None:
    if p is None:
        return None
    p = Path(p)
    return p if p.is_absolute() else paths.data_root() / p


def _schedule(opt, epochs, warmup, eta_min_ratio, lr):
    warm = torch.optim.lr_scheduler.LinearLR(opt, start_factor=0.01, total_iters=max(warmup, 1))
    cos = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs - warmup, 1), eta_min=lr * eta_min_ratio)
    return torch.optim.lr_scheduler.SequentialLR(opt, [warm, cos], milestones=[max(warmup, 1)])


def _save_atomic(obj, path: Path):
    tmp = path.with_suffix(".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def _rng_state():
    return {"torch": torch.get_rng_state(), "numpy": np.random.get_state(), "python": random.getstate(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}


def _set_rng_state(s):
    torch.set_rng_state(s["torch"])
    np.random.set_state(s["numpy"])
    random.setstate(s["python"])
    if s.get("cuda") is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(s["cuda"])


@torch.no_grad()
def recalibrate_batchnorm(encode, encoder: torch.nn.Module, batches, device) -> int:
    """Re-estimate BatchNorm running statistics (cumulative average) without touching any weight."""
    bns = [m for m in encoder.modules() if isinstance(m, torch.nn.modules.batchnorm._BatchNorm)]
    momenta = [m.momentum for m in bns]
    for m in bns:
        m.reset_running_stats()
        m.momentum = None
    encoder.train()
    n = 0
    for x in batches:
        encode(x.to(device))
        n += 1
    encoder.eval()
    for m, mom in zip(bns, momenta):      # momentum None would make later training average all batches ever seen
        m.momentum = mom
    return n


class Trainer:
    def __init__(self, cfg: RunConfig):
        self.cfg = cfg
        self.dir = paths.runs_root() / cfg.name
        self.dir.mkdir(parents=True, exist_ok=True)
        set_seed(cfg.seed, cfg.deterministic)
        self.device = pick_device(cfg.device)
        if cfg.precision not in ("auto", "fp32"):
            raise ValueError(f"precision must be auto or fp32, got {cfg.precision!r}")
        self.precision = "fp32" if cfg.precision == "fp32" else precision_for(self.device)
        self.model = build_model(cfg.model, cfg.variant).to(self.device)
        if cfg.grad_checkpoint:
            if not hasattr(self.model, "enable_grad_checkpointing"):
                raise ValueError(f"grad_checkpoint is only implemented for bore, got {cfg.model!r}")
            self.model.enable_grad_checkpointing()
        self.cap = CAPS.get(cfg.dataset)       # None for the joint pre-training (no depth there)
        self.range_max = cfg.train_max_depth or self.cap   # depth at disparity 0 of a sigmoid decoder (metrics are capped at self.cap)
        self.stage, self.stage2, self.teachers, self._first_n = 1, None, None, None
        if cfg.task == "pretrain":
            self._setup_pretrain()
        elif cfg.task == "finetune":
            self._setup_finetune()
        else:
            raise ValueError(f"unknown task {cfg.task!r}")
        # the sampler comes first: a per-step schedule needs the number of batches per epoch
        self.sampler = (BalancedEpochSampler(self.train_set.sizes, cfg.batch_size, cfg.seed)
                        if isinstance(self.train_set, JointFrames) else EpochSampler(len(self.train_set), cfg.seed))
        self.bpe = self._batches_per_epoch()
        self.opt = self._optimizer(self.params)
        self.sched = self._scheduler(self.opt)
        self.sched_per_step = cfg.scheduler == "onecycle" or (cfg.task == "pretrain" and self.recipe.sched_interval == "step")
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.precision == "fp16-mixed")
        self.epoch, self.batch_in_epoch, self.step = 0, 0, 0
        self.sums, self.n = {}, 0      # running train means of the current epoch
        self.best = None               # select_best: (val abs_rel, epoch 1-based) of the best validated epoch
        self.last_ckpt = self.dir / "last.ckpt"
        if self.last_ckpt.exists():
            self._resume()
        else:
            (self.dir / "config.yaml").write_text(yaml.safe_dump(dataclasses.asdict(cfg), sort_keys=False))
            if cfg.task == "pretrain":
                self._write_recipe()

    # ------------------------------------------------------------------ setup
    def _optimizer(self, params):
        cls = {"adamw": torch.optim.AdamW, "nadam": torch.optim.NAdam}.get(self.cfg.optimizer)
        if cls is None:
            raise ValueError(f"optimizer must be adamw or nadam, got {self.cfg.optimizer!r}")
        return cls(params, lr=self.lr, weight_decay=self.wd)

    def _batches_per_epoch(self) -> int:
        """Batches of a full epoch as :meth:`fit` runs them (the loader drops the last incomplete batch)."""
        n = self.sampler.epoch_len // self.cfg.batch_size
        if self.cfg.max_steps_per_epoch:
            n = min(n, self.cfg.max_steps_per_epoch)
        if n < 1:
            raise ValueError(f"{self.sampler.epoch_len} samples per epoch give no full batch of {self.cfg.batch_size}")
        return n

    def _scheduler(self, opt):
        if self.cfg.scheduler == "step":
            if self.cfg.task == "pretrain":
                raise ValueError("pre-training uses the recipe's linear warm-up + cosine: scheduler must be cosine")
            return torch.optim.lr_scheduler.StepLR(opt, self.cfg.scheduler_step_size, self.cfg.scheduler_gamma)
        if self.cfg.scheduler == "onecycle":    # ZipDepth scripts/train.py: per-step OneCycleLR, max_lr = lr
            if self.cfg.task != "finetune" or self.cfg.stage2_epochs:
                raise ValueError("scheduler onecycle is for fine-tuning without stage 2")
            return torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=self.lr, total_steps=self.epochs1 * self.bpe, pct_start=0.05,
                                                       anneal_strategy="cos", div_factor=25.0, final_div_factor=1000.0)
        if self.cfg.scheduler != "cosine":
            raise ValueError(f"scheduler must be cosine, step or onecycle, got {self.cfg.scheduler!r}")
        if self.cfg.task == "pretrain" and self.recipe.sched_interval == "step":
            # official LeJEPA: warm-up and cosine counted in batches, the lr changes at every step
            return _schedule(opt, self.epochs1 * self.bpe, self.warmup * self.bpe, self.eta_min_ratio, self.lr)
        return _schedule(opt, self.epochs1, self.warmup, self.eta_min_ratio, self.lr)

    def _hp(self, name, default):
        v = getattr(self.cfg, name)
        return default if v is None else v

    def _setup_pretrain(self):
        cfg = self.cfg
        self.recipe = load_recipe(cfg.recipe, dataset=cfg.dataset, model=cfg.model)
        if self.recipe.grad_clip is not None and cfg.grad_clip != self.recipe.grad_clip:
            raise ValueError(f"recipe {cfg.recipe!r} requires grad_clip: {self.recipe.grad_clip:g} in the run config "
                             f"(0 = no gradient clipping), got {cfg.grad_clip:g}")
        self.model.train()
        self.criterion = LeJEPALoss(self.model.deepest_channels(), self.recipe).to(self.device)
        self.params = [p for p in list(self.model.encoder.parameters()) + list(self.criterion.parameters())
                       if p.requires_grad]
        self.lr, self.wd = self._hp("lr", self.recipe.lr), self._hp("weight_decay", self.recipe.weight_decay)
        self.epochs, self.warmup = self._hp("epochs", self.recipe.epochs), self._hp("warmup_epochs", self.recipe.warmup_epochs)
        self.eta_min_ratio = self._hp("eta_min_ratio", self.recipe.eta_min_ratio)
        self.epochs1 = self.epochs
        if cfg.dataset == "joint":
            if not cfg.train_lists:
                raise ValueError("dataset 'joint' needs train_lists: {nyu: <frames list>, kitti: <frames list>}")
            for name, lst in cfg.train_lists.items():
                if name not in DEPTH_SCALE:
                    raise ValueError(f"train_lists: unknown dataset {name!r} (expected nyu / kitti)")
                check_list(_resolve(lst), name, "pretrain")
            self.train_set: Dataset = JointFrames({n: _resolve(lst) for n, lst in cfg.train_lists.items()},
                                                  paths.data_root(), cfg.image_size)
            print("[data] joint pre-training: " + ", ".join(
                f"{n} {k} frames" for n, k in zip(self.train_set.names, self.train_set.sizes)))
        else:
            if cfg.train_lists:
                raise ValueError("train_lists is only for dataset 'joint'; use train_list")
            check_list(_resolve(cfg.train_list), cfg.dataset, "pretrain")
            self.train_set = ImageList(_resolve(cfg.train_list), paths.data_root(), cfg.image_size, dataset=cfg.dataset)
        self.val_set = None

    def _setup_finetune(self):
        cfg = self.cfg
        if cfg.loss not in ("silog", "photometric", "zipdepth", "bore"):
            raise ValueError(f"unknown loss {cfg.loss!r}")
        if cfg.select_best and not cfg.val_list:
            raise ValueError("select_best needs a val_list (the epoch is chosen on validation abs_rel)")
        if cfg.loss == "bore" and cfg.model != "bore":
            raise ValueError(f"loss 'bore' is BoRe-Depth's own stage-1 loss, not for {cfg.model!r}")
        if cfg.loss == "zipdepth" and self.model.output_kind != "relu_inverse_depth":
            raise ValueError(f"loss 'zipdepth' is ZipDepth's own loss (affine-invariant inverse depth), not for {cfg.model!r}")
        if cfg.model == "zipdepth" and cfg.loss == "photometric":
            print("[loss] warning: the protocol trains ZipDepth with its own loss (loss: zipdepth), not photometric")
        if cfg.stage2_epochs:
            if cfg.loss != "photometric" or cfg.model != "flexdepth":
                raise ValueError("stage2_epochs is FlexDepth's second training stage: needs model flexdepth and loss photometric")
        elif cfg.var_net or cfg.dy_mu:
            raise ValueError("var_net / dy_mu belong to stage 2: set stage2_epochs")
        if cfg.dy_mu and not cfg.var_net:
            raise ValueError("dy_mu needs var_net (as in the original, MuPredictor lives with the uncertainty net)")
        if cfg.train_max_depth and (cfg.loss != "photometric" or self.model.output_kind != "sigmoid_disparity"):
            raise ValueError("train_max_depth: only for a sigmoid-disparity decoder (FlexDepth) trained with loss photometric")
        if cfg.dataset not in DEPTH_SCALE or cfg.train_lists:
            raise ValueError(f"fine-tuning runs on one dataset (nyu / kitti), got dataset {cfg.dataset!r}"
                             + (" with train_lists" if cfg.train_lists else ""))
        scale = DEPTH_SCALE[cfg.dataset]
        check_list(_resolve(cfg.train_list), cfg.dataset, "train")
        if cfg.val_list:
            check_list(_resolve(cfg.val_list), cfg.dataset, "val")
        if cfg.loss == "photometric":
            self.train_set = TripletList(_resolve(cfg.train_list), paths.data_root(), cfg.image_size,
                                         cfg.dataset, train=True)
        elif cfg.loss == "bore":
            self.train_set = TripletList(_resolve(cfg.train_list), paths.data_root(), cfg.image_size,
                                         cfg.dataset, train=True, teacher=cfg.pseudo_teacher)
        elif cfg.loss == "zipdepth":
            self.train_set = PseudoDepthList(_resolve(cfg.train_list), paths.data_root(), cfg.image_size,
                                             cfg.dataset, teacher=cfg.pseudo_teacher, train=True)
        else:
            self.train_set = DepthPairs(_resolve(cfg.train_list), paths.data_root(), cfg.image_size, scale,
                                        crop=cfg.crop, train=True)
        self.val_set = (DepthPairs(_resolve(cfg.val_list), paths.data_root(), cfg.image_size, scale)
                        if cfg.val_list else None)
        # an affine-invariant output (ZipDepth loss) has no metric scale: validate after scale-and-shift
        self.val_alignment = "scale_shift" if cfg.loss == "zipdepth" else "median"
        if not (self.dir / "last.ckpt").exists():   # initialisation only for a fresh run
            self._init_encoder()
            if cfg.stage2_epochs and not cfg.freeze_encoder:   # stage 2 re-creates the encoder from this
                torch.save(self.model.encoder.state_dict(), self.dir / "encoder_init.pt")
        if cfg.freeze_encoder:
            self.model.freeze_encoder()
        self.model.train()                           # frozen encoder stays in eval; unfrozen one updates its BatchNorm
        if cfg.loss == "photometric":
            self.criterion = PhotometricLoss(
                smooth_weight=cfg.smooth_weight, pose_pretrained=cfg.pose_pretrained
            ).to(self.device)
            self.params = [p for p in list(self.model.decoder_parameters()) + list(self.criterion.parameters())
                           if p.requires_grad]
        elif cfg.loss == "bore":
            self.criterion = BoReLoss(pose_pretrained=cfg.pose_pretrained, max_depth=self.range_max).to(self.device)
            self.params = [p for p in list(self.model.decoder_parameters()) + list(self.criterion.parameters())
                           if p.requires_grad]
        elif cfg.loss == "zipdepth":
            self.criterion = load_zipdepth_loss()      # alpha_ssi 1, alpha_grad 2, 4 gradient scales (its trainer)
            self.params = [p for p in self.model.decoder_parameters() if p.requires_grad]
        else:
            self.criterion = None
            self.params = [p for p in self.model.decoder_parameters() if p.requires_grad]
        if not cfg.freeze_encoder:                   # one parameter group: encoder and decoder share the lr
            known = {id(p) for p in self.params}
            self.params += [p for p in self.model.encoder.parameters() if id(p) not in known]
        self.lr, self.wd = self._hp("lr", 1e-4), self._hp("weight_decay", 0.0 if cfg.optimizer == "nadam" else 1e-2)
        self.epochs1, self.warmup = self._hp("epochs", 25), self._hp("warmup_epochs", 1)
        self.eta_min_ratio = self._hp("eta_min_ratio", 1e-2)
        if cfg.stage2_epochs and not 0 <= cfg.stage2_teacher0_epoch < self.epochs1:
            raise ValueError(f"stage2_teacher0_epoch {cfg.stage2_teacher0_epoch} must be a stage-1 epoch (< {self.epochs1})")
        self.epochs = self.epochs1 + cfg.stage2_epochs

    def _init_encoder(self):
        cfg = self.cfg
        if cfg.init == "lejepa":
            state = torch.load(cfg.encoder_ckpt, map_location="cpu", weights_only=True)
            self.model.encoder.load_state_dict(state, strict=True)
            if cfg.bn_lists:        # protocol (9/12): both arms re-estimate BatchNorm on the same frames
                self._recalibrate_bn()
        elif cfg.init == "random":
            self._recalibrate_bn()
        elif cfg.init == "public":  # released weights keep their own statistics
            if not cfg.encoder_ckpt:
                raise ValueError("init='public' requires encoder_ckpt")
            load_public_weights(self.model, cfg.encoder_ckpt, encoder_only=True)
        else:
            raise ValueError(f"unknown init {cfg.init!r}")

    def _recalibrate_bn(self):
        cfg = self.cfg
        if cfg.bn_lists:
            # same balanced NYU + KITTI frames (and crop) as the LeJEPA pre-training: the arms differ only in the weights
            if cfg.bn_list:
                raise ValueError("set bn_list or bn_lists, not both")
            for name, lst in cfg.bn_lists.items():
                if name not in DEPTH_SCALE:
                    raise ValueError(f"bn_lists: unknown dataset {name!r} (expected nyu / kitti)")
                check_list(_resolve(lst), name, "bn")
            frames = JointFrames({n: _resolve(lst) for n, lst in cfg.bn_lists.items()}, paths.data_root(),
                                 cfg.bn_image_size or cfg.image_size)
            sampler = BalancedEpochSampler(frames.sizes, cfg.batch_size, cfg.seed)
            loader = DataLoader(frames, batch_size=cfg.batch_size, sampler=sampler, num_workers=cfg.num_workers,
                                worker_init_fn=seed_worker)
        else:
            if cfg.bn_list is None:
                print("[bn] warning: no bn_list, using the RGB frames of train_list (not unlabelled frames)")
            check_list(_resolve(cfg.bn_list or cfg.train_list), cfg.dataset, "bn")
            frames = ImageList(_resolve(cfg.bn_list or cfg.train_list), paths.data_root(), cfg.image_size, dataset=cfg.dataset)
            frames.items = [it[:1] for it in frames.items]
            loader = DataLoader(frames, batch_size=cfg.batch_size, shuffle=True, num_workers=cfg.num_workers,
                                worker_init_fn=seed_worker, generator=torch.Generator().manual_seed(cfg.seed))
        batches = (x for i, x in enumerate(loader) if i < cfg.bn_recal_batches)
        n = recalibrate_batchnorm(self.model.encode, self.model.encoder, batches, self.device)
        print(f"[bn] BatchNorm statistics re-estimated on {n} batches of unlabelled frames")

    # ------------------------------------------------------------------ checkpoints
    def _state(self):
        return {"model": self.model.state_dict(),
                "criterion": self.criterion.state_dict() if self.criterion is not None else None,
                "opt": self.opt.state_dict(), "sched": self.sched.state_dict(), "scaler": self.scaler.state_dict(),
                "stage": self.stage, "stage2": self.stage2.state_dict() if self.stage2 is not None else None,
                "epoch": self.epoch, "batch_in_epoch": self.batch_in_epoch, "step": self.step,
                "sums": self.sums, "n": self.n, "best": self.best,
                "rng": _rng_state(), "config": dataclasses.asdict(self.cfg),
                "recipe": dataclasses.asdict(self.recipe) if self.cfg.task == "pretrain" else None}

    def _write_recipe(self):
        """The recipe as resolved for this run (by_dataset / by_model applied), next to config.yaml."""
        text = f"# resolved from configs/lejepa/ ({self.cfg.recipe}) for model {self.cfg.model}, dataset {self.cfg.dataset}\n"
        (self.dir / "recipe.yaml").write_text(text + yaml.safe_dump(dataclasses.asdict(self.recipe), sort_keys=False))

    def _check_recipe(self, stored: dict | None):
        """A pre-training resume must use the recipe the run started with (the YAML in configs/lejepa/ may have changed)."""
        new = dataclasses.asdict(self.recipe)
        if stored is None:      # checkpoint written before the recipe was stored: nothing to compare with
            print(f"[resume] warning: {self.last_ckpt} has no stored recipe (older code); "
                  f"continuing with recipe {self.cfg.recipe!r} as resolved now")
        else:
            diff = sorted(k for k in new if new[k] != stored.get(k, new[k]))
            if diff:
                raise ValueError(f"{self.last_ckpt}: recipe {self.cfg.recipe!r} differs from the one of the run being "
                                 f"resumed in {diff} (see recipe.yaml in the run directory); use another run name, "
                                 "or delete the run directory to start over")
        if not (self.dir / "recipe.yaml").exists():
            self._write_recipe()

    def _resume(self):
        s = torch.load(self.last_ckpt, map_location="cpu", weights_only=False)
        new = dataclasses.asdict(self.cfg)
        diff = sorted(k for k in new if k not in RESUME_FREE and new[k] != s["config"].get(k, _config_default(k, new[k])))
        if diff:
            raise ValueError(f"{self.last_ckpt}: config differs from the run being resumed in {diff}; "
                             "use another run name, or delete the run directory to start over")
        if self.cfg.task == "pretrain":
            self._check_recipe(s.get("recipe"))
        if s.get("stage", 1) == 2:      # rebuild the stage-2 modules, optimizer and scheduler, then load their states
            self._enter_stage2()
            if s["stage2"] is not None:
                self.stage2.load_state_dict(s["stage2"])
        self.model.load_state_dict(s["model"])
        if s["criterion"] is not None and self.criterion is not None:
            self.criterion.load_state_dict(s["criterion"])
        self.opt.load_state_dict(s["opt"])
        self.sched.load_state_dict(s["sched"])
        self.scaler.load_state_dict(s["scaler"])
        self.epoch, self.batch_in_epoch, self.step = s["epoch"], s["batch_in_epoch"], s["step"]
        self.sums, self.n = s["sums"], s["n"]
        self.best = s.get("best")
        _set_rng_state(s["rng"])
        print(f"[resume] {self.last_ckpt}: epoch {self.epoch}, batch {self.batch_in_epoch}, step {self.step}")

    # ------------------------------------------------------------------ FlexDepth stage 2
    def _enter_stage2(self):
        """Original ``set_step2``: teachers = copies of the stage-1 model; fresh decoder (and encoder re-created from its
        initialisation when it trains); frozen pose net from stage 1; optional uncertainty / mu nets; new optimizer and
        ExponentialLR. The teacher ``final`` is the model after the last stage-1 epoch; ``first`` is set by
        :meth:`_refresh_teachers`."""
        cfg, m = self.cfg, self.model
        self.teachers = torch.nn.ModuleDict({"final": m.as_teacher(1), "first": m.as_teacher(2)}).to(self.device)
        self._load_teacher("final", self.epochs1)
        self._first_n = None
        m.decoder = build_model(cfg.model, cfg.variant).decoder.to(self.device)
        if not cfg.freeze_encoder:
            m.encoder.load_state_dict(torch.load(self.dir / "encoder_init.pt", map_location="cpu", weights_only=True))
        self.criterion.pose_net.requires_grad_(False)       # the stage-1 pose net, frozen
        self.stage2 = m.stage2_nets(cfg.dy_mu, cfg.pose_pretrained).to(self.device) if cfg.var_net else None
        self.params = [p for p in m.decoder_parameters() if p.requires_grad]
        if self.stage2 is not None:
            self.params += list(self.stage2.parameters())
        if not cfg.freeze_encoder:
            self.params += list(m.encoder.parameters())
        self.opt = self._optimizer(self.params)
        self.sched = torch.optim.lr_scheduler.ExponentialLR(self.opt, cfg.stage2_gamma)
        self.stage = 2

    def _load_teacher(self, name: str, n: int):
        """Load ``model_epoch<n>.pt`` (n epochs done, 1-based) into a teacher."""
        sd = torch.load(self.dir / f"model_epoch{n:03d}.pt", map_location="cpu", weights_only=True)
        self.teachers[name].load_state_dict(sd)

    def _refresh_teachers(self):
        """Start of a stage-2 epoch ``e``: the moving teacher is the model after epoch ``e - 1`` while
        ``e1 < e < e1 + stage2_start_opt_epoch`` (original ``run_epoch_step2``), else its last value (the model after
        the stage-1 epoch ``stage2_teacher0_epoch`` before that). Teachers keep BatchNorm in train mode as in the
        original, except a frozen encoder (protocol), which stays in eval."""
        e1, e = self.epochs1, self.epoch
        k = min(e, e1 + self.cfg.stage2_start_opt_epoch - 1)
        n = k if k > e1 else self.cfg.stage2_teacher0_epoch + 1
        if n != self._first_n:
            self._load_teacher("first", n)
            self._first_n = n
        self.teachers.train()
        if self.cfg.freeze_encoder:
            for t in self.teachers.values():
                t.encoder.eval()

    def _encode_frozen(self, rgb: torch.Tensor):
        if any(p.requires_grad for p in self.model.encoder.parameters()):
            return self.model.encode(rgb)
        with torch.no_grad():
            return self.model.encode(rgb)

    # ------------------------------------------------------------------ training
    def _loss(self, batch):
        if self.cfg.task == "pretrain":
            out = lejepa_step(self.model.encode, self.criterion, batch.to(self.device, non_blocking=True))
            return out["loss"], {k: v.item() for k, v in out.items()}
        if self.cfg.loss == "photometric":
            b = {k: v.to(self.device, non_blocking=True) for k, v in batch.items()}
            feats = self._encode_frozen(b["target_aug"])
            hw = b["target_aug"].shape[-2:]
            outs = self.model.decode_scales(feats, hw)
            pred = [self._depth(outs[0], hw).clamp(MIN_DEPTH, self.range_max)]       # finest scale, as in evaluation
            pred += [self.model.to_depth(o.float(), max_depth=self.range_max).clamp(MIN_DEPTH, self.range_max)
                     for o in outs[1:]]
            var = masks = None
            if self.stage == 2:
                with torch.no_grad():                # teachers, mask and mu: no gradient anywhere (as in the original)
                    t1, t0 = self.teachers["final"], self.teachers["first"]
                    d1, f1 = t1.decode_teacher(t1.encode(b["target_aug"]))
                    d0, f0 = t0.decode_teacher(t0.encode(b["target_aug"]))
                    mu = self.stage2.predict_mu(f1, f0) if self.cfg.dy_mu else 0.1
                    masks = dynamic_masks(d0, d1, mu)
                if self.stage2 is not None:
                    var = self.stage2(torch.cat([b["target_aug"], b["prev_aug"], b["next_aug"]], 1))
            res = self.criterion(
                pred, b["prev_aug"], b["target_aug"], b["next_aug"],
                b["prev"], b["target"], b["next"], b["K"], b["inv_K"], var=var, masks=masks,
            )
            return res["loss"], {k: v.item() for k, v in res.items()}
        if self.cfg.loss == "bore":
            b = {k: v.to(self.device, non_blocking=True) for k, v in batch.items()}
            n = b["target_aug"].shape[0]
            hw = b["target_aug"].shape[-2:]
            frames = torch.cat([b["prev_aug"], b["target_aug"], b["next_aug"]])
            out = self.model.decode(self._encode_frozen(frames), hw)       # one pass for the three frames
            depth = self._depth(out, hw).clamp(MIN_DEPTH, self.range_max)
            res = self.criterion(tuple(depth.split(n)), b["prev_aug"], b["target_aug"], b["next_aug"],
                                 b["prev"], b["target"], b["next"], b["K"], b["inv_K"], b["pd"])
            return res["loss"], {k: v.item() for k, v in res.items()}
        if self.cfg.loss == "zipdepth":
            rgb, target = (t.to(self.device, non_blocking=True) for t in batch)
            out = self.model.decode(self._encode_frozen(rgb), rgb.shape[-2:])
            pred = F.interpolate(out.float(), size=target.shape[-2:], mode="bilinear", align_corners=False)
            with torch.autocast(device_type=self.device.type, enabled=False):   # median/MAD in fp32
                loss, parts = self.criterion(pred.float(), target.float())
            return loss, {"loss": loss.item(), **parts}
        rgb, gt = (t.to(self.device, non_blocking=True) for t in batch)
        feats = self._encode_frozen(rgb)
        out = self.model.decode(feats, rgb.shape[-2:])
        pred = self._depth(out, gt.shape[-2:]).clamp(MIN_DEPTH, self.cap)
        valid = (gt > MIN_DEPTH) & (gt < self.cap)
        loss = silog_loss(pred, gt, valid)
        return loss, {"loss": loss.item()}

    def _depth(self, out, hw):
        """Decoder output -> depth in metres at the ground-truth size ``hw``."""
        pred = F.interpolate(out.float(), size=tuple(hw), mode="bilinear", align_corners=False)
        return self.model.to_depth(pred, max_depth=self.range_max)

    def fit(self):
        cfg = self.cfg
        bpe = self.bpe
        print(f"[run] {cfg.name}: {cfg.task} {cfg.model} on {cfg.dataset} | device {self.device} "
              f"precision {self.precision} | {len(self.train_set)} samples, {bpe} batches/epoch, {self.epochs} epochs"
              f" | lr schedule per {'step' if self.sched_per_step else 'epoch'}")
        t_ckpt = time.time()
        while self.epoch < self.epochs:
            if self.stage == 1 and self.epoch >= self.epochs1 and cfg.stage2_epochs:
                self._enter_stage2()
                print(f"[stage 2] epoch {self.epoch}: fresh decoder, teachers from model_epoch{self.epochs1:03d}.pt")
            if self.stage == 2:
                self._refresh_teachers()
            self.sampler.set(self.epoch, self.batch_in_epoch * cfg.batch_size)
            loader = DataLoader(self.train_set, batch_size=cfg.batch_size, sampler=self.sampler,
                                num_workers=cfg.num_workers, pin_memory=self.device.type == "cuda",
                                drop_last=True, worker_init_fn=seed_worker, persistent_workers=False)
            self.model.train()
            t0 = time.time()
            for batch in loader:
                if self.batch_in_epoch >= bpe:
                    break
                with autocast(self.device, self.precision):
                    loss, logs = self._loss(batch)
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"non-finite loss at epoch {self.epoch}, step {self.step}: {logs}")
                self.opt.zero_grad(set_to_none=True)
                self.scaler.scale(loss).backward()
                self.scaler.unscale_(self.opt)
                if cfg.grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(self.params, cfg.grad_clip)
                self.scaler.step(self.opt)
                self.scaler.update()
                if self.sched_per_step:       # onecycle, or a pre-training recipe with sched_interval: step
                    self.sched.step()
                self.step += 1
                self.batch_in_epoch += 1
                self.n += 1
                for k, v in logs.items():
                    self.sums[k] = self.sums.get(k, 0.0) + v
                if self.step % cfg.log_every == 0:
                    print(f"[train] epoch {self.epoch} batch {self.batch_in_epoch}/{bpe} " +
                          " ".join(f"{k} {v:.4f}" for k, v in logs.items()))
                if (time.time() - t_ckpt) / 60 >= cfg.ckpt_minutes:
                    _save_atomic(self._state(), self.last_ckpt)
                    t_ckpt = time.time()
            row = {"epoch": self.epoch, "step": self.step, **({"stage": self.stage} if cfg.stage2_epochs else {}), "lr": self.opt.param_groups[0]["lr"],
                   "seconds": round(time.time() - t0, 1), **{f"train_{k}": v / max(self.n, 1) for k, v in self.sums.items()}}
            if self.val_set is not None:       # same columns every epoch: empty when the epoch is not validated
                run_val = (self.epoch + 1) % cfg.val_every == 0 or self.epoch + 1 == self.epochs
                val = (self.evaluate(self.val_set, (self.val_alignment,))[self.val_alignment] if run_val
                       else dict.fromkeys(METRICS, ""))
                row.update({f"val_{k}": v for k, v in val.items()})
                if run_val and (self.best is None or val["abs_rel"] < self.best[0]):
                    self.best = (float(val["abs_rel"]), self.epoch + 1)
            if not self.sched_per_step:
                self.sched.step()
            self.epoch, self.batch_in_epoch = self.epoch + 1, 0
            self.sums, self.n = {}, 0
            append_csv_row(row, self.dir / "metrics.csv")
            print("[epoch] " + " ".join(f"{k} {v:.4g}" if isinstance(v, float) else f"{k} {v}" for k, v in row.items()))
            if cfg.task == "finetune":         # one model per epoch (the stage-2 teachers read them): written before last.ckpt
                _save_atomic(self.model.state_dict(), self.dir / f"model_epoch{self.epoch:03d}.pt")
            _save_atomic(self._state(), self.last_ckpt)
            t_ckpt = time.time()
        if self.cfg.task == "pretrain":
            torch.save(self.model.encoder.state_dict(), self.dir / "encoder.pt")
        if self.cfg.select_best:       # the paper's choice (BoRe-Depth): the best validated epoch, not the last one
            abs_rel, epoch = self.best
            shutil.copyfile(self.dir / f"model_epoch{epoch:03d}.pt", self.dir / "model.pt")
            (self.dir / "best_epoch.txt").write_text(f"{epoch}\n")
            print(f"[best] epoch {epoch}: val abs_rel {abs_rel:.4f} -> model.pt")
        else:
            torch.save(self.model.state_dict(), self.dir / "model.pt")
        print(f"[done] {self.dir}")
        return self.dir

    # ------------------------------------------------------------------ evaluation
    @torch.no_grad()
    def evaluate(self, dataset: Dataset, alignments=("none", "median", "scale_shift")) -> dict:
        self.model.eval()
        per = {a: [] for a in alignments}
        for i in range(len(dataset)):
            rgb, gt = dataset[i]
            with autocast(self.device, self.precision):
                out = self.model.decode(self.model.encode(rgb[None].to(self.device)), rgb.shape[-2:])
            pred = self._depth(out, gt.shape[-2:])[0, 0].cpu()
            for a in alignments:
                per[a].append(depth_metrics(pred, gt[0], self.cfg.dataset, a))
        self.model.train()
        return {a: mean_metrics(v) for a, v in per.items()}


def evaluate_run(cfg: RunConfig, test_list: str, weights: str | None = None) -> dict:
    """Evaluate a fine-tuned run (``model.pt`` in its run directory, or ``weights``) on a test list."""
    tr = Trainer.__new__(Trainer)
    tr.cfg = cfg
    tr.device = pick_device(cfg.device)
    tr.precision = "fp32" if cfg.precision == "fp32" else precision_for(tr.device)    # as Trainer.__init__
    tr.cap = CAPS[cfg.dataset]
    tr.range_max = cfg.train_max_depth or tr.cap
    tr.model = build_model(cfg.model, cfg.variant).to(tr.device)
    run_dir = paths.runs_root() / cfg.name
    tr.model.load_state_dict(torch.load(weights or run_dir / "model.pt", map_location="cpu", weights_only=True))
    test = DepthPairs(_resolve(test_list), paths.data_root(), cfg.image_size, DEPTH_SCALE[cfg.dataset])
    res = tr.evaluate(test)
    save_json({"test_list": str(test_list), "n": len(test), **res}, run_dir / f"test_metrics_{Path(test_list).stem}.json")
    return res


DEFAULT_EVAL_SIZE = {"nyu": (256, 320), "kitti": (192, 640)}
# depth range of the disparity sigmoid the public weights were trained with, when it is not the metric cap
# (FlexDepth KITTI: --max_depth 100, converted with 100 by its evaluate_depth.py, then capped at 80)
PUBLIC_RANGE = {("flexdepth", "kitti"): 100.0}


def evaluate_public(
    model_name: str,
    dataset: str,
    weights: str | Path,
    test_list: str | Path,
    *,
    variant: str | None = None,
    image_size: tuple[int, int] | list[int] | None = None,
    device: str = "auto",
    out_json: str | Path | None = None,
) -> dict:
    """Evaluate a public or external checkpoint on a test list using ``evaluation.metrics``."""
    dev = pick_device(device)
    model = build_model(model_name, variant).to(dev)
    meta = load_public_weights(model, weights, encoder_only=False)

    if image_size is not None:
        size = (int(image_size[0]), int(image_size[1]))
    elif "height" in meta and "width" in meta:
        size = (int(meta["height"]), int(meta["width"]))
    else:
        size = DEFAULT_EVAL_SIZE[dataset]

    tr = Trainer.__new__(Trainer)
    tr.cfg = RunConfig(task="finetune", name=f"eval_{model_name}", model=model_name, variant=variant,
                       dataset=dataset, image_size=list(size), device=device)
    tr.device = dev
    tr.precision = precision_for(dev)
    tr.cap = CAPS[dataset]
    tr.range_max = PUBLIC_RANGE.get((model_name, dataset), tr.cap)
    tr.model = model

    test = DepthPairs(_resolve(str(test_list)), paths.data_root(), size, DEPTH_SCALE[dataset])
    print(f"[eval-public] {model_name} ({weights}) | {dataset} {size[0]}x{size[1]} | {len(test)} samples | device {dev}")
    res = tr.evaluate(test)
    if out_json is not None:
        save_json(
            {
                "model": model_name,
                "variant": variant,
                "dataset": dataset,
                "weights": str(weights),
                "image_size": list(size),
                "test_list": str(test_list),
                "n": len(test),
                **res,
            },
            Path(out_json),
        )
    return res
