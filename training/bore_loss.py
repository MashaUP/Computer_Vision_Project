"""BoRe-Depth stage-1 loss (arXiv 2511.04388, sec. III and IV-A2): ``L = L_view + L_geo + L_bnd``, every weight 1.

* ``L_view``: 0.15 L1 + 0.85 (1 - SSIM) / 2 between the target and the source frame warped with the predicted depth and
  pose, as SC-Depth: pixels where the warp is not better than the unwarped source (auto-mask) or outside the source
  image are dropped, and the error is weighted by ``1 - D_diff`` (the geometric consistency mask, no gradient).
* ``L_geo``: SC-Depth geometric consistency (Bian et al. 2019): the target depth projected into the source camera,
  ``D_proj``, against the source depth sampled at that pixel, ``D_interp``: ``D_diff = |D_proj - D_interp| / (D_proj +
  D_interp)``, averaged over the valid pixels. Weight 1 (paper Eq. 8), not SC-DepthV3's 0.1.
* ``L_bnd`` (Eq. 7, theta = vartheta = 0.1), as SC-DepthV3 (``training/scdepth_losses.py``): ``0.1 * |n(D) - n(PD)|_1 +
  0.1 * normal ranking loss``, ``n`` the unit normals computed from the intrinsics, PD the Depth Anything V2 pseudo-depth
  turned into depth (``pd_to_depth``). SC-DepthV3's mask ranking term is left out: BoRe names two terms only. Both
  terms are bounded (unit vectors).
* No smoothness term (the paper has none).

The pose network is the Monodepth2 ResNet-18 one of ``training.photometric`` (BoRe's own ``PoseNet`` downloads its
ImageNet weights with ``torch.hub`` and is not needed: only the depth network is evaluated).
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from evaluation.metrics import MIN_DEPTH
from training.photometric import PoseNet, photometric_error, transformation_from_parameters
from training.scdepth_losses import EdgeguidedNormalRankingLoss, depth_to_normals


def project(depth: torch.Tensor, src_depth: torch.Tensor, src: torch.Tensor, T: torch.Tensor, K: torch.Tensor,
            inv_K: torch.Tensor):
    """Warp the source frame and depth into the target view.

    Returns ``(warped image, D_interp, D_proj, valid)``: the source image and source depth sampled where the target
    pixels land, the target depth seen from the source camera, and a ``(B, 1, H, W)`` mask of pixels inside the source.
    """
    b, _, h, w = depth.shape
    ys, xs = torch.meshgrid(torch.arange(h, device=depth.device, dtype=torch.float32),
                            torch.arange(w, device=depth.device, dtype=torch.float32), indexing="ij")
    pix = torch.stack([xs.reshape(-1), ys.reshape(-1), torch.ones(h * w, device=depth.device)], 0).expand(b, -1, -1)
    pts = depth.float().reshape(b, 1, -1) * torch.matmul(inv_K.float()[:, :3, :3], pix)
    pts = torch.cat([pts, torch.ones(b, 1, h * w, device=depth.device)], 1)
    proj = torch.matmul(torch.matmul(K.float(), T.float())[:, :3, :], pts)
    z = proj[:, 2:3, :]
    xy = proj[:, :2, :] / z.clamp(min=1e-7)
    grid = xy.reshape(b, 2, h, w).permute(0, 2, 3, 1)
    grid = torch.stack([grid[..., 0] / max(w - 1, 1) * 2 - 1, grid[..., 1] / max(h - 1, 1) * 2 - 1], -1)
    valid = ((grid.abs() <= 1 + 1e-4).all(-1, keepdim=True).permute(0, 3, 1, 2) & (z.reshape(b, 1, h, w) > 1e-3)).float()
    kw = dict(mode="bilinear", padding_mode="border", align_corners=True)
    return (F.grid_sample(src.float(), grid, **kw), F.grid_sample(src_depth.float(), grid, **kw),
            z.reshape(b, 1, h, w), valid)


def depth_consistency(d_proj: torch.Tensor, d_interp: torch.Tensor) -> torch.Tensor:
    """SC-Depth ``D_diff = |D_proj - D_interp| / (D_proj + D_interp)``, in [0, 1]."""
    return ((d_proj - d_interp).abs() / (d_proj + d_interp).clamp(min=1e-7)).clamp(0, 1)


def pd_to_depth(pd: torch.Tensor, depth: torch.Tensor, min_depth: float, max_depth: float) -> torch.Tensor:
    """Depth Anything V2 output is affine-invariant inverse depth: fit ``s * pd + t ~ 1 / D`` per image, then ``1 / (.)``."""
    pd, inv = pd.float(), 1.0 / depth.detach().float()                       # D detached: PD is a target, not a path
    valid = ((depth > min_depth * 1.001) & (depth < max_depth * 0.999)).float()   # clamped (saturated) pixels do not count
    n = valid.sum((1, 2, 3), keepdim=True).clamp(min=1.0)
    m_p, m_i = (pd * valid).sum((1, 2, 3), keepdim=True) / n, (inv * valid).sum((1, 2, 3), keepdim=True) / n
    s = ((pd - m_p) * (inv - m_i) * valid).sum((1, 2, 3), keepdim=True) / (
        ((pd - m_p) ** 2 * valid).sum((1, 2, 3), keepdim=True) + 1e-8)
    inv_pd = (s * (pd - m_p) + m_i).clamp(1.0 / max_depth, 1.0 / min_depth)  # positive, so the inverse is a depth
    return 1.0 / inv_pd


def boundary_loss(depth: torch.Tensor, pd: torch.Tensor, K: torch.Tensor, img: torch.Tensor, ranking,
                  min_depth: float, max_depth: float, w_normal: float = 0.1, w_rank: float = 0.1):
    """``w_normal * |n(D) - n(PD)|_1 + w_rank * normal ranking``; returns ``(loss, normal_l1, normal_rank)``."""
    pd_depth = pd_to_depth(pd, depth, min_depth, max_depth)
    K3 = K[:, :3, :3].float()
    n_d, n_p = depth_to_normals(depth.float(), K3), depth_to_normals(pd_depth, K3)
    l_normal = (n_d - n_p).abs().mean()
    l_rank = ranking(pd_depth, img.float(), n_d, n_p)
    return w_normal * l_normal + w_rank * l_rank, l_normal, l_rank


class BoReLoss(nn.Module):
    """``L_view + L_geo + L_bnd`` on the depth of the three frames of a triplet and the target's pseudo-depth."""

    def __init__(self, w_view: float = 1.0, w_geo: float = 1.0, w_bnd: float = 1.0, pose_pretrained: bool = True,
                 min_depth: float = MIN_DEPTH, max_depth: float = 100.0):
        super().__init__()
        self.min_depth, self.max_depth = float(min_depth), float(max_depth)
        self.ranking = EdgeguidedNormalRankingLoss()
        self.pose_net = PoseNet(pretrained=pose_pretrained)
        self.w_view, self.w_geo, self.w_bnd = float(w_view), float(w_geo), float(w_bnd)

    def forward(self, depths: tuple[torch.Tensor, torch.Tensor, torch.Tensor], prev_aug, target_aug, next_aug,
                prev, target, nxt, K, inv_K, pd) -> dict[str, torch.Tensor]:
        """``depths`` = (prev, target, next) depth ``(B, 1, H, W)`` at the image size; ``pd`` the target's pseudo-depth (relative inverse depth)."""
        d_prev, d_tgt, d_next = (d.float() for d in depths)
        aa_p, t_p = self.pose_net(prev_aug, target_aug)
        aa_n, t_n = self.pose_net(target_aug, next_aug)
        poses = (transformation_from_parameters(aa_p, t_p, invert=True), transformation_from_parameters(aa_n, t_n))
        view = geo = 0.0
        for src, d_src, T in ((prev, d_prev, poses[0]), (nxt, d_next, poses[1])):
            warped, d_interp, d_proj, valid = project(d_tgt, d_src, src, T, K, inv_K)
            d_diff = depth_consistency(d_proj, d_interp)
            diff = photometric_error(warped, target)
            keep = valid * (diff < photometric_error(src, target)).float()          # SC-Depth auto-mask
            view = view + (diff * (1.0 - d_diff).detach() * keep).sum() / keep.sum().clamp(min=1.0)
            geo = geo + (d_diff * valid).sum() / valid.sum().clamp(min=1.0)
        view, geo = view / 2, geo / 2
        bnd, l_normal, l_rank = boundary_loss(d_tgt, pd, K, target_aug, self.ranking, self.min_depth, self.max_depth)
        loss = self.w_view * view + self.w_geo * geo + self.w_bnd * bnd
        return {"loss": loss, "view": view, "geo": geo, "bnd": bnd, "normal_l1": l_normal, "normal_rank": l_rank}
