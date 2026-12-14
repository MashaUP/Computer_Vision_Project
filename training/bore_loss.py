"""BoRe-Depth stage-1 loss (arXiv 2511.04388, sec. III and IV-A2): ``L = L_view + L_geo + L_bnd``, every weight 1.

* ``L_view``: 0.15 L1 + 0.85 (1 - SSIM) / 2 between the target and the source frame warped with the predicted depth and
  pose, as SC-Depth: pixels where the warp is not better than the unwarped source (auto-mask) or outside the source
  image are dropped, and the error is weighted by ``1 - D_diff`` (the geometric consistency mask, no gradient).
* ``L_geo``: SC-Depth geometric consistency (Bian et al. 2019): the target depth projected into the source camera,
  ``D_proj``, against the source depth sampled at that pixel, ``D_interp``: ``D_diff = |D_proj - D_interp| / (D_proj +
  D_interp)``, averaged over the valid pixels.
* ``L_bnd = 0.1 f(normals of D, normals of PD) + 0.1 f(Sobel edges of D, Sobel edges of PD)``, PD = Depth Anything V2
  pseudo-depth. The paper does not define ``f``: here normals use ``1 - cos`` and edges the L1 distance. PD is a relative
  inverse depth (no scale, no shift), so both maps are brought to the same affine-free form first: the inverse of the
  predicted depth and PD are each normalised by their median and mean absolute deviation (as MiDaS / ZipDepth), then
  treated as a height field (``n ~ (-dz/dx, -dz/dy, 1)``, Sobel 3 x 3, the image side as unit length). It is zero when the
  predicted inverse depth is an affine function of PD. SC-DepthV3's normal loss needs metric depth and intrinsics for
  both maps, which a relative PD does not give.
* No smoothness term (the paper has none).

The pose network is the Monodepth2 ResNet-18 one of ``training.photometric`` (BoRe's own ``PoseNet`` downloads its
ImageNet weights with ``torch.hub`` and is not needed: only the depth network is evaluated).
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from training.photometric import PoseNet, photometric_error, transformation_from_parameters

_SOBEL = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]]) / 8.0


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


def normalise(z: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Per-image ``(z - median) / mean|z - median|``: invariant to the scale and shift of ``z`` (scale > 0)."""
    flat = z.flatten(1)
    med = flat.median(1).values.view(-1, 1, 1, 1)
    spread = (z - med).abs().mean((1, 2, 3), keepdim=True)
    return (z - med) / (spread + eps)


def slopes(z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Sobel 3 x 3 slopes of a height field in units of the image side (so they are O(1), not O(1 / pixels))."""
    k = _SOBEL.to(z.device, z.dtype)
    zp = F.pad(z, (1, 1, 1, 1), mode="replicate")
    gx = F.conv2d(zp, k.view(1, 1, 3, 3))
    gy = F.conv2d(zp, k.t().contiguous().view(1, 1, 3, 3))
    side = 0.5 * (z.shape[-2] + z.shape[-1])
    return gx * side, gy * side


def boundary_loss(depth: torch.Tensor, pd: torch.Tensor, w_normal: float = 0.1, w_edge: float = 0.1):
    """``w_normal * (1 - cos)`` of the normals + ``w_edge * L1`` of the Sobel edge magnitudes, ``depth`` vs ``pd``."""
    z_d = normalise(1.0 / depth.float().clamp(min=1e-3))
    z_p = normalise(pd.float())
    dx, dy = slopes(z_d)
    px, py = slopes(z_p)
    n_d = F.normalize(torch.cat([-dx, -dy, torch.ones_like(dx)], 1), dim=1)
    n_p = F.normalize(torch.cat([-px, -py, torch.ones_like(px)], 1), dim=1)
    l_normal = (1.0 - (n_d * n_p).sum(1)).mean()
    l_edge = ((dx ** 2 + dy ** 2 + 1e-8).sqrt() - (px ** 2 + py ** 2 + 1e-8).sqrt()).abs().mean()
    return w_normal * l_normal + w_edge * l_edge, l_normal, l_edge


class BoReLoss(nn.Module):
    """``L_view + L_geo + L_bnd`` on the depth of the three frames of a triplet and the target's pseudo-depth."""

    def __init__(self, w_view: float = 1.0, w_geo: float = 1.0, w_bnd: float = 1.0, pose_pretrained: bool = True):
        super().__init__()
        self.pose_net = PoseNet(pretrained=pose_pretrained)
        self.w_view, self.w_geo, self.w_bnd = float(w_view), float(w_geo), float(w_bnd)

    def forward(self, depths: tuple[torch.Tensor, torch.Tensor, torch.Tensor], prev_aug, target_aug, next_aug,
                prev, target, nxt, K, inv_K, pd) -> dict[str, torch.Tensor]:
        """``depths`` = (prev, target, next) depth ``(B, 1, H, W)`` at the image size; ``pd`` the target's pseudo-depth."""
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
        bnd, l_normal, l_edge = boundary_loss(d_tgt, pd)
        loss = self.w_view * view + self.w_geo * geo + self.w_bnd * bnd
        return {"loss": loss, "view": view, "geo": geo, "bnd": bnd}
