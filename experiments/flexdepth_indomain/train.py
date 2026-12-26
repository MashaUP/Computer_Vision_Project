"""Adapt the joint FlexDepth pilot to one domain per run."""
from itertools import islice
from pathlib import Path
import sys

from torch.utils.data import DataLoader

from data.datasets import JOINT_CROP, ImageList, check_list
from training.trainer import BalancedEpochSampler, RunConfig, Trainer, recalibrate_batchnorm
from utils.paths import data_root
from utils.seed import seed_worker


class InDomainTrainer(Trainer):
    def _batches_per_epoch(self):
        cfg = self.cfg
        if cfg.task == "pretrain":
            self.train_set.aspect_crop = JOINT_CROP[cfg.dataset]
            # Cycle shuffled passes over one list to match the joint schedule.
            self.sampler = BalancedEpochSampler([len(self.train_set)], cfg.batch_size, cfg.seed)
            self.sampler.n_batches = cfg.max_steps_per_epoch
        return super()._batches_per_epoch()

    def _recalibrate_bn(self):
        cfg = self.cfg
        if set(cfg.bn_lists) != {cfg.dataset}:
            raise ValueError("BatchNorm requires only the target domain")
        path = data_root() / cfg.bn_lists[cfg.dataset]
        check_list(path, cfg.dataset, "bn")
        frames = ImageList(path, data_root(), cfg.bn_image_size, aspect_crop=JOINT_CROP[cfg.dataset],
                           dataset=cfg.dataset)
        sampler = BalancedEpochSampler([len(frames)], cfg.batch_size, cfg.seed)
        loader = DataLoader(frames, batch_size=cfg.batch_size, sampler=sampler,
                            num_workers=cfg.num_workers, worker_init_fn=seed_worker)
        n = recalibrate_batchnorm(self.model.encode, self.model.encoder,
                                  islice(loader, cfg.bn_recal_batches), self.device)
        if n != cfg.bn_recal_batches:
            raise ValueError(f"Expected {cfg.bn_recal_batches} BN batches, got {n}")
        print(f"[bn] {cfg.dataset}: {n} batches from {path}")


if __name__ == "__main__":
    config = RunConfig.from_yaml(Path(sys.argv[1]))
    InDomainTrainer(config).fit()
