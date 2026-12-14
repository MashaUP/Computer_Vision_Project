# Adapted from JiawangBian/sc_depth_pl (GPL-3.0), commit bf45d4d; this file is GPL-3.0.
"""SC-DepthV3 normal losses, as used by BoRe-Depth's ``L_bnd`` (``training/bore_loss.py``).

Ported from ``sc_depth_pl`` @ bf45d4d:
* ``losses/normal_ranking_loss.py`` (``EdgeguidedNormalRankingLoss`` and its edge-guided sampling), logic unchanged;
* kornia ``depth_to_normals`` / ``spatial_gradient`` (kornia is not a dependency), re-written in 15 lines.

Adaptations: the module-level ``device`` (cuda if available) is replaced by the device of the inputs; the unused
random-sampling branch, the visualisation outputs of ``edgeGuidedSampling`` and the dead ``mask_value`` plumbing are
dropped; the Sobel kernels are built once per call from the input dtype; ``depth_to_normals`` pads with ``replicate``
instead of kornia's ``reflect``, whose border gradient is exactly zero (cross product 0, then normalised to a random unit
vector: noise in the L1 and in the sampled pairs). Everything else (thresholds, 4-point sampling at
distance 3-19 px along the edge direction, ``|cos_target - cos_input|`` on the absolute cosine) is as upstream.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

_SOBEL_X = [[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]]
_SOBEL_Y = [[1.0, 2.0, 1.0], [0.0, 0.0, 0.0], [-1.0, -2.0, -1.0]]


def depth_to_normals(depth: torch.Tensor, K: torch.Tensor) -> torch.Tensor:
    """Unit surface normals ``(B, 3, H, W)`` of a depth map ``(B, 1, H, W)`` with intrinsics ``K`` ``(B, 3, 3)``.

    kornia ``depth_to_normals``: unproject with ``K^-1``, Sobel (replicate padding) finite differences, cross product.
    """
    b, _, h, w = depth.shape
    ys, xs = torch.meshgrid(torch.arange(h, device=depth.device, dtype=depth.dtype),
                            torch.arange(w, device=depth.device, dtype=depth.dtype), indexing="ij")
    pix = torch.stack([xs, ys, torch.ones_like(xs)], 0).reshape(1, 3, -1)
    xyz = (torch.linalg.inv(K.to(depth.dtype)) @ pix).reshape(b, 3, h, w) * depth
    k = torch.tensor([_SOBEL_X, [list(r) for r in zip(*_SOBEL_X)]], device=depth.device, dtype=depth.dtype) / 8.0
    k = k.repeat(3, 1, 1).unsqueeze(1)                                          # (6, 1, 3, 3): (dx, dy) of X, Y, Z
    g = F.conv2d(F.pad(xyz, (1, 1, 1, 1), mode="replicate"), k, groups=3).reshape(b, 3, 2, h, w)
    return F.normalize(torch.cross(g[:, :, 0], g[:, :, 1], dim=1), dim=1)


def _edges(images: torch.Tensor):
    """Sobel magnitude and direction of the first channel (SC-DepthV3 ``getEdge``), zero-padded back to ``H x W``."""
    dev, dt = images.device, images.dtype
    a = torch.tensor(_SOBEL_X, device=dev, dtype=dt).view(1, 1, 3, 3)
    b = torch.tensor(_SOBEL_Y, device=dev, dtype=dt).view(1, 1, 3, 3)
    x = images[:, :1]
    gx, gy = F.conv2d(x, a), F.conv2d(x, b)
    return F.pad(torch.sqrt(gx ** 2 + gy ** 2), (1, 1, 1, 1)), F.pad(torch.atan2(gy, gx), (1, 1, 1, 1))


def _normal_edges(normals: torch.Tensor):
    """Edges of a normal map (SC-DepthV3 ``getNormalEdge``): |Sobel| per channel, averaged over the 3 channels."""
    c = normals.shape[1]
    a = torch.tensor(_SOBEL_X, device=normals.device, dtype=normals.dtype).view(1, 1, 3, 3).repeat(c, 1, 1, 1)
    b = torch.tensor(_SOBEL_Y, device=normals.device, dtype=normals.dtype).view(1, 1, 3, 3).repeat(c, 1, 1, 1)
    gx = F.conv2d(normals, a, groups=c).abs().mean(1, keepdim=True)
    gy = F.conv2d(normals, b, groups=c).abs().mean(1, keepdim=True)
    return F.pad(torch.sqrt(gx ** 2 + gy ** 2), (1, 1, 1, 1)), F.pad(torch.atan2(gy, gx), (1, 1, 1, 1))


def _edge_guided_sampling(inputs, targets, edges_img, thetas_img, h, w):
    """Anchor points on the strongest edges (>= 10% of the max), 4 points along the edge direction, 3 consecutive pairs."""
    mask = edges_img.ge(edges_img.max() * 0.1)
    edges_loc, thetas_edge = mask.nonzero(as_tuple=False), torch.masked_select(thetas_img, mask)
    n = thetas_edge.shape[0]
    dev = inputs.device
    idx = torch.randint(0, n, (n,), dtype=torch.long, device=dev)
    theta = torch.gather(thetas_edge, 0, idx)
    loc = edges_loc[idx].squeeze(1)
    row_a, col_a = torch.div(loc, w, rounding_mode="floor"), loc % w
    dist = torch.randint(3, 20, (4, n), device=dev).float()
    dist[:2] = -dist[:2]
    col = (col_a.unsqueeze(0) + torch.round(dist.double() * torch.cos(theta).abs().unsqueeze(0)).long()).clamp(0, w - 1)
    row = (row_a.unsqueeze(0) + torch.round(dist.double() * torch.sin(theta).abs().unsqueeze(0)).long()).clamp(0, h - 1)
    p = row * w + col                                                    # (4, n) flat indices
    a, b = torch.cat((p[0], p[1], p[2])), torch.cat((p[1], p[2], p[3]))
    return inputs[:, a], inputs[:, b], targets[:, a], targets[:, b]


class EdgeguidedNormalRankingLoss(nn.Module):
    """SC-DepthV3 normal ranking loss: ``| |<n_A, n_B>|_target - |<n_A, n_B>|_input |`` on edge-guided point pairs."""

    def forward(self, depths: torch.Tensor, images: torch.Tensor, inputs_normal: torch.Tensor,
                targets_normal: torch.Tensor) -> torch.Tensor:
        """``depths``: pseudo-depth ``(B, 1, H, W)``; ``images``: RGB; normals ``(B, 3, H, W)``; ``targets`` = pseudo-depth normals."""
        edges_img, thetas_img = _edges(images)
        edges_normal, thetas_normal = _normal_edges(targets_normal)
        border = torch.ones_like(edges_normal)
        border[:, :, 5:-5, 5:-5] = 0
        edges_normal[border.bool()] = 0                                    # normals are unreliable on the image border
        edges_depth, _ = _edges(depths)
        dilated = F.conv2d(edges_depth.ge(edges_depth.max() * 0.1).float(),
                           torch.ones(1, 1, 3, 3, device=depths.device), padding=1).clamp(0, 1).bool()
        edges_normal[dilated] = 0                                          # no samples on depth discontinuities
        edges_img[dilated] = 0
        n, c, h, w = targets_normal.shape
        inputs, targets = (t.contiguous().view(n, c, -1).double() for t in (inputs_normal, targets_normal))
        losses = []
        for i in range(n):
            pairs = []
            for e, th in ((edges_img, thetas_img), (edges_normal, thetas_normal)):
                pairs.append(_edge_guided_sampling(inputs[i], targets[i], e[i].reshape(-1).double(),
                                                   th[i].reshape(-1).double(), h, w))
            in_a, in_b, tg_a, tg_b = (torch.cat([p[k] for p in pairs], 1) for k in range(4))
            losses.append(((tg_a * tg_b).sum(0).abs() - (in_a * in_b).sum(0).abs()).abs())
        return torch.cat(losses).mean()
