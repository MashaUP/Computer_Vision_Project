"""Datasets read from plain list files, so every model and every arm sees exactly the same samples.

List files (in ``data/splits/`` or under the data root) have one sample per line, paths relative to
the data root:

* unlabelled frames (LeJEPA pre-training, BatchNorm re-estimation): ``rgb_path``
* labelled pairs (fine-tuning, validation, test): ``rgb_path depth_path``
* frame triplets (photometric and ZipDepth fine-tuning): ``prev_path target_path next_path``

Depth maps are 16-bit PNGs; ``depth_scale`` converts them to metres (NYU from our extraction: 1000,
i.e. millimetres; KITTI: 256). A value of 0 means no measurement.

Pseudo-depth targets (``loss: zipdepth``) are written by ``scripts/make_pseudo_depth.py`` under
``<data root>/pseudo_depth/<teacher>/`` with the relative path of their frame (``.png``): 16-bit
relative inverse depth, divided by its per-image maximum. ``ZipDepthLoss`` normalises every target
by its median and mean absolute deviation, so this per-image scale does not change the loss.
"""
from __future__ import annotations

import random
import re
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import Dataset
from torchvision.transforms import ColorJitter


def read_list(path: str | Path) -> list[list[str]]:
    lines = [ln.split() for ln in Path(path).read_text().splitlines()]
    return [ln for ln in lines if ln and not ln[0].startswith("#")]


def _nyu_scene(tokens: list[str]) -> str | None:
    """Scene of a list line, or None. Raw frame / triplet: folder of the first path; labelled pair: 3rd column."""
    from data.download.nyu import scene_id

    first = Path(tokens[0])
    if first.name.startswith("r-") and first.suffix in (".ppm", ".png"):    # raw frame or its rectified PNG
        return scene_id(first.parent.name)
    if len(tokens) >= 3 and "/" not in tokens[2]:
        return scene_id(tokens[2])
    return None


_KITTI_DRIVE_RE = re.compile(r"\d{4}_\d{2}_\d{2}_drive_\d{4}_sync")


def _kitti_drive(tokens: list[str]) -> str | None:
    for tok in tokens:
        m = _KITTI_DRIVE_RE.search(tok)
        if m:
            return m.group(0)
    return None


def check_list(path: str | Path, dataset: str, role: str) -> None:
    """Refuse a NYU or KITTI list that contains test scenes/drives (any role) or validation ones (train, bn, pretrain).

    ``role``: train | val | bn | pretrain. Skips with a warning when the split files are missing or the lines
    do not name their scene/drive.
    """
    from utils import paths

    splits = paths.data_root() / "splits"
    if dataset == "nyu":
        banned = {}
        for name, roles in (("nyu_test_scenes.txt", {"train", "val", "bn", "pretrain"}),
                            ("nyu_raw_val_scenes.txt", {"train", "bn", "pretrain"})):
            if role not in roles:
                continue
            f = splits / name
            if f.exists():
                banned.update({s: name for s in f.read_text().split()})
            else:
                print(f"[check_list] warning: {f} missing, {role} list {path} not checked against it")
        scenes = [_nyu_scene(t) for t in read_list(path)]
        if None in scenes:
            print(f"[check_list] warning: {scenes.count(None)} lines of {path} do not name their scene, not checked")
        bad = sorted({s for s in scenes if s in banned})
        if bad:
            raise ValueError(f"{path} ({role}) contains scenes from {sorted({banned[s] for s in bad})}: {bad[:5]}")
        return

    if dataset == "kitti":
        from data.download.download_kitti import EIGEN_TEST_DRIVES

        banned = {d: "EIGEN_TEST_DRIVES" for d in EIGEN_TEST_DRIVES}
        for name, roles in (("kitti_test_drives.txt", {"train", "val", "bn", "pretrain"}),
                            ("kitti_val_drives.txt", {"train", "bn", "pretrain"})):
            if role not in roles:
                continue
            f = splits / name
            if f.exists():
                banned.update({s: name for s in f.read_text().split()})
            elif name == "kitti_val_drives.txt":
                print(f"[check_list] warning: {f} missing, {role} list {path} not checked against it")
        drives = [_kitti_drive(t) for t in read_list(path)]
        if None in drives:
            print(f"[check_list] warning: {drives.count(None)} lines of {path} do not name their drive, not checked")
        bad = sorted({d for d in drives if d in banned})
        if bad:
            raise ValueError(f"{path} ({role}) contains drives from {sorted({banned[d] for d in bad})}: {bad[:5]}")
        return


def load_rgb(path: Path) -> torch.Tensor:
    """(3, H, W) float in [0, 1]."""
    return torch.from_numpy(np.asarray(Image.open(path).convert("RGB"), dtype=np.float32) / 255.0).permute(2, 0, 1)


def load_depth(path: Path, depth_scale: float) -> torch.Tensor:
    """(1, H, W) depth in metres, 0 where invalid."""
    return torch.from_numpy(np.asarray(Image.open(path), dtype=np.float32) / depth_scale)[None]


def resize(x: torch.Tensor, size) -> torch.Tensor:
    return F.interpolate(x[None], size=tuple(size), mode="bilinear", align_corners=False, antialias=True)[0]


def _resize_nearest(x: torch.Tensor, size) -> torch.Tensor:
    """Nearest-neighbour resize: ZipDepth's training transforms treat the pseudo-depth as an albumentations mask."""
    return F.interpolate(x[None], size=tuple(size), mode="nearest")[0]


def random_aspect_crop(x: torch.Tensor, aspect_hw: float) -> torch.Tensor:
    """Largest crop of ``x`` (C, H, W) with height / width = ``aspect_hw``, at a random position.

    Joint pre-training (protocol, 29/11): a KITTI frame (375 x 1242) gives a random 375 x 500 crop for a 4:3
    input, then the same resize as NYU. A frame that already has that aspect ratio is returned unchanged.
    """
    _, h, w = x.shape
    if w * aspect_hw > h:                                   # too wide: crop the width
        cw = max(1, round(h / aspect_hw))
        if cw >= w:
            return x
        left = int(torch.randint(0, w - cw + 1, ()))
        return x[:, :, left:left + cw]
    ch = max(1, round(w * aspect_hw))                       # too tall (or exact): crop the height
    if ch >= h:
        return x
    top = int(torch.randint(0, h - ch + 1, ()))
    return x[:, top:top + ch, :]


class ImageList(Dataset):
    """Unlabelled RGB frames resized to ``size`` (H, W).

    ``aspect_crop=True`` first takes a random crop with the aspect ratio of ``size`` (no distortion; used for
    KITTI in the joint pre-training). Without it the whole frame is resized, as for NYU (already 4:3).
    """

    def __init__(self, list_file, root, size, aspect_crop: bool = False, dataset: str | None = None):
        self.items = read_list(list_file)
        self.root, self.size, self.aspect_crop, self.dataset = Path(root), tuple(size), aspect_crop, dataset
        check_rect(self.root, [it[0] for it in self.items], dataset, list_file)

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        x = load_rgb(frame_path(self.root, self.items[i][0], self.dataset) if self.dataset else self.root / self.items[i][0])
        if self.aspect_crop:
            x = random_aspect_crop(x, self.size[0] / self.size[1])
        return resize(x, self.size)


JOINT_CROP = {"nyu": False, "kitti": True}   # joint pre-training: NYU resized as is, KITTI random 4:3 crop first


class JointFrames(Dataset):
    """Unlabelled frames of several datasets for the joint LeJEPA pre-training (NYU raw + KITTI raw).

    Index ``i`` runs over the concatenation of the sources, in the order of ``lists``; ``sizes`` gives the
    length of each source, for :class:`training.trainer.BalancedEpochSampler` (same number of frames of each
    dataset in every batch).
    """

    def __init__(self, lists: dict[str, str | Path], root, size):
        unknown = set(lists) - set(JOINT_CROP)
        if unknown or len(lists) < 2:
            raise ValueError(f"joint pre-training needs at least two of {sorted(JOINT_CROP)}, got {sorted(lists)}")
        self.names = list(lists)
        self.sources = [ImageList(lists[n], root, size, aspect_crop=JOINT_CROP[n], dataset=n) for n in self.names]
        self.sizes = [len(s) for s in self.sources]
        if 0 in self.sizes:
            raise ValueError(f"empty frame list in joint pre-training: {dict(zip(self.names, self.sizes))}")
        self.offsets = [sum(self.sizes[:k]) for k in range(len(self.sizes))]

    def __len__(self):
        return sum(self.sizes)

    def __getitem__(self, i):
        for k in range(len(self.sources) - 1, -1, -1):
            if i >= self.offsets[k]:
                return self.sources[k][i - self.offsets[k]]
        raise IndexError(i)


class DepthPairs(Dataset):
    """RGB resized to the network input ``size``; depth kept at full resolution (metres).

    ``crop`` (H, W): random crop at full resolution before resizing (training on KITTI, whose
    images differ slightly in size); a centred bottom crop when ``train`` is False.
    ``train`` also enables horizontal flips. Returns ``(rgb, depth)``.
    """

    def __init__(self, list_file, root, size, depth_scale, crop=None, train=False):
        self.items = read_list(list_file)
        self.root, self.size, self.scale = Path(root), tuple(size), float(depth_scale)
        self.crop, self.train = (tuple(crop) if crop else None), train

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        rgb_path, depth_path = self.items[i][:2]
        rgb, depth = load_rgb(self.root / rgb_path), load_depth(self.root / depth_path, self.scale)
        if self.crop:
            ch, cw = self.crop
            h, w = depth.shape[-2:]
            top = random.randint(0, h - ch) if self.train else h - ch
            left = random.randint(0, w - cw) if self.train else (w - cw) // 2
            rgb, depth = rgb[:, top:top + ch, left:left + cw], depth[:, top:top + ch, left:left + cw]
        if self.train and random.random() < 0.5:
            rgb, depth = rgb.flip(-1), depth.flip(-1)
        return resize(rgb, self.size), depth


NORM_INTRINSICS = {
    # NYU intrinsics after undistortion and 16 px border crop (448x608), matching scripts/train_flexdepth_nyu.py
    "nyu": (
        518.85790117450188 / 608.0,
        519.46961112127485 / 448.0,
        (325.58244941119034 - 16.0) / 608.0,
        (253.73616633400465 - 16.0) / 448.0,
    ),
    # Monodepth2 standard normalized KITTI intrinsics
    "kitti": (0.58, 1.92, 0.5, 0.5),
}


def frame_path(root: Path, rel: str, dataset: str) -> Path:
    """File to read for a list entry: on NYU, the rectified PNG of a raw frame (``nyu/rect/...``, written by
    ``scripts/train_flexdepth_nyu.py --make-png``), which must exist; else the file itself."""
    root = Path(root)
    if dataset == "nyu":
        p = Path(rel)
        if len(p.parts) >= 2 and p.parts[0] == "nyu" and p.parts[1] == "raw":
            png = (root / "nyu" / "rect" / p.relative_to("nyu/raw")).with_suffix(".png")
            if png.exists():
                return png
            # never the raw .ppm: other geometry, while NORM_INTRINSICS and the pseudo-depth are those of the PNG
            raise FileNotFoundError(f"{png} missing: rectified NYU frames must cover every list "
                                    "(scripts/train_flexdepth_nyu.py --make-png on that list)")
    return root / rel


def check_rect(root: Path, rels: list[str], dataset: str | None, list_file) -> None:
    """Fail at construction (not hours into a run) when NYU raw frames lack their rectified PNG in ``nyu/rect``."""
    if dataset != "nyu":
        return
    missing = [r for r in rels if not frame_path_exists(root, r)]
    if missing:
        raise FileNotFoundError(f"{len(missing)}/{len(rels)} frames of {list_file} have no rectified PNG in nyu/rect "
                                f"(first: {missing[0]}); run scripts/train_flexdepth_nyu.py --make-png on this list")


def frame_path_exists(root: Path, rel: str) -> bool:
    try:
        return frame_path(root, rel, "nyu").exists()
    except FileNotFoundError:
        return False


def target_frame(tokens: list[str]) -> str:
    """The frame a list line supervises: the middle one of a triplet, else the first column."""
    return tokens[1] if len(tokens) >= 3 else tokens[0]


def pseudo_depth_path(root: Path, teacher: str, rel: str) -> Path:
    """Where ``scripts/make_pseudo_depth.py`` writes the pseudo-depth of frame ``rel``."""
    return (Path(root) / "pseudo_depth" / teacher / rel).with_suffix(".png")


def load_pseudo_depth(path: Path, frame: torch.Tensor | None = None) -> torch.Tensor:
    """(1, H, W) relative inverse depth in [0, 1] (per-image scale, see the module docstring).

    With ``frame`` (the RGB it supervises, before any resize) the sizes must match: a pseudo-depth made from another
    version of the frame (e.g. the raw NYU ``.ppm`` instead of its rectified PNG) would be silently misaligned."""
    pd = torch.from_numpy(np.asarray(Image.open(path), dtype=np.float32) / 65535.0)[None]
    if frame is not None and pd.shape[-2:] != frame.shape[-2:]:
        raise ValueError(f"{path}: pseudo-depth {tuple(pd.shape[-2:])} but its frame is {tuple(frame.shape[-2:])}; "
                         "regenerate it with scripts/make_pseudo_depth.py on the frames training reads")
    return pd


def _color_jitter(jitter: ColorJitter, frames: torch.Tensor) -> torch.Tensor:
    """The same random colour jitter on a stack of frames (N, 3, H, W)."""
    from torchvision.transforms import functional as TF

    fn_idx, b, c, s, hue = ColorJitter.get_params(jitter.brightness, jitter.contrast, jitter.saturation, jitter.hue)
    for fn_id in fn_idx:
        if fn_id == 0 and b is not None:
            frames = TF.adjust_brightness(frames, b)
        elif fn_id == 1 and c is not None:
            frames = TF.adjust_contrast(frames, c)
        elif fn_id == 2 and s is not None:
            frames = TF.adjust_saturation(frames, s)
        elif fn_id == 3 and hue is not None:
            frames = TF.adjust_hue(frames, hue)
    return frames


class PseudoDepthList(Dataset):
    """Frames with their teacher pseudo-depth, for ZipDepth's own loss (``loss: zipdepth``).

    Reads the same list files as ``TripletList`` (the target frame of each triplet) or frame lists.
    RGB and pseudo-depth are resized to ``size``; ``train`` enables ZipDepth's own training augmentation
    (``zipdepth/data/transforms.py``): random crop after a resize or plain resize (p = 0.5 each), horizontal flip
    (p = 0.5), channel shuffle and grayscale (p = 0.05 each, input only); the pseudo-depth is resized with nearest
    neighbours, as an albumentations mask. Returns ``(rgb, pseudo_depth)``.
    """

    def __init__(self, list_file, root, size, dataset: str, teacher: str = "dav2_vitl", train: bool = True):
        self.items = read_list(list_file)
        self.root, self.size, self.dataset, self.teacher, self.train = Path(root), tuple(size), dataset, teacher, train
        check_rect(self.root, [target_frame(it) for it in self.items], dataset, list_file)
        missing = [t for t in (target_frame(it) for it in self.items)
                   if not pseudo_depth_path(self.root, teacher, t).exists()]
        if missing:
            raise FileNotFoundError(
                f"{len(missing)}/{len(self.items)} frames of {list_file} have no {teacher} pseudo-depth "
                f"(first: {pseudo_depth_path(self.root, teacher, missing[0])}); run scripts/make_pseudo_depth.py")

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        rel = target_frame(self.items[i])
        rgb = load_rgb(frame_path(self.root, rel, self.dataset))
        target = load_pseudo_depth(pseudo_depth_path(self.root, self.teacher, rel), frame=rgb)
        if not self.train:
            return resize(rgb, self.size), resize(target, self.size)
        # ZipDepth get_train_transforms: OneOf(shorter side -> max(h, w) + random crop, plain resize), flip 0.5,
        # ChannelShuffle 0.05, ToGray 0.05; no colour jitter
        h, w = self.size
        if random.random() < 0.5:
            s = max(h, w) / min(rgb.shape[-2:])
            big = (max(h, round(rgb.shape[-2] * s)), max(w, round(rgb.shape[-1] * s)))
            rgb, target = resize(rgb, big), _resize_nearest(target, big)
            y, x = random.randint(0, big[0] - h), random.randint(0, big[1] - w)
            rgb, target = rgb[:, y:y + h, x:x + w], target[:, y:y + h, x:x + w]
        else:
            rgb, target = resize(rgb, self.size), _resize_nearest(target, self.size)
        if random.random() < 0.5:
            rgb, target = rgb.flip(-1), target.flip(-1)
        if random.random() < 0.05:
            rgb = rgb[torch.randperm(3)]
        if random.random() < 0.05:
            rgb = (0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2]).expand(3, -1, -1).clone()
        return rgb, target


class TripletList(Dataset):
    """(prev, target, next) RGB triplets for self-supervised photometric fine-tuning.

    With ``teacher`` the item also carries ``pd``, the pseudo-depth of the target frame (``loss: bore``), resized and
    flipped with the frames."""

    def __init__(self, list_file, root, size, dataset: str, train: bool = True, teacher: str | None = None):
        if dataset not in NORM_INTRINSICS:
            raise ValueError(f"unknown dataset {dataset!r}")
        self.items = read_list(list_file)
        self.root, self.size, self.dataset, self.train = Path(root), tuple(size), dataset, train
        self._jitter = ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1)
        self.teacher = teacher
        check_rect(self.root, [r for it in self.items for r in it[:3]], dataset, list_file)
        if teacher:
            missing = [t for t in (target_frame(it[:3]) for it in self.items)
                       if not pseudo_depth_path(self.root, teacher, t).exists()]
            if missing:
                raise FileNotFoundError(
                    f"{len(missing)}/{len(self.items)} frames of {list_file} have no {teacher} pseudo-depth "
                    f"(first: {pseudo_depth_path(self.root, teacher, missing[0])}); run scripts/make_pseudo_depth.py")

    def __len__(self):
        return len(self.items)

    def _load_frame(self, rel: str) -> torch.Tensor:
        return resize(load_rgb(frame_path(self.root, rel, self.dataset)), self.size)

    def __getitem__(self, i):
        prev_rel, target_rel, next_rel = self.items[i][:3]
        prev = self._load_frame(prev_rel)
        target_full = load_rgb(frame_path(self.root, target_rel, self.dataset))
        target = resize(target_full, self.size)
        nxt = self._load_frame(next_rel)

        h, w = self.size
        fx, fy, cx, cy = NORM_INTRINSICS[self.dataset]
        K = torch.tensor(
            [[fx * w, 0.0, cx * w, 0.0],
             [0.0, fy * h, cy * h, 0.0],
             [0.0, 0.0, 1.0, 0.0],
             [0.0, 0.0, 0.0, 1.0]],
            dtype=torch.float32,
        )

        pd = (resize(load_pseudo_depth(pseudo_depth_path(self.root, self.teacher, target_rel), frame=target_full),
                     self.size) if self.teacher else None)
        if self.train and random.random() < 0.5:
            prev, target, nxt = prev.flip(-1), target.flip(-1), nxt.flip(-1)
            pd = pd.flip(-1) if pd is not None else None
            K[0, 2] = w - 1 - K[0, 2]          # pixel x -> w - 1 - x (pixel centres at integers, align_corners=True)

        if self.train and random.random() < 0.5:
            # one jitter draw per frame, as FlexDepth / Monodepth2 do in practice (ColorJitter resamples on each call)
            prev_aug, target_aug, next_aug = (_color_jitter(self._jitter, f[None])[0] for f in (prev, target, nxt))
        else:
            prev_aug, target_aug, next_aug = prev, target, nxt

        inv_K = torch.linalg.inv(K)
        return {
            **({"pd": pd} if pd is not None else {}),
            "prev_aug": prev_aug,
            "target_aug": target_aug,
            "next_aug": next_aug,
            "prev": prev,
            "target": target,
            "next": nxt,
            "K": K,
            "inv_K": inv_K,
        }
