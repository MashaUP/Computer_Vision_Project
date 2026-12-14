"""NYU Depth V2 raw: RGB rectification and projection of the Kinect depth onto the rectified RGB frame.

Python port of the official NYU toolbox (``toolbox_nyu_depth_v2.zip``, cs.nyu.edu/~fergus/datasets): ``camera_params.m``
(constants below, copied digit for digit), ``project_depth_map.m`` (undistort the depth with a noise mask, relative -> metric
depth, depth plane -> depth world -> RGB world -> RGB plane, z-buffer) and ``get_synched_frames.m`` (nearest-time matching).
Nothing is filled in (no ``fill_depth_colorization``): 0 means "no Kinect measurement".

``rectify`` (RGB) uses the same camera and crop as the PNG cache of ``scripts/train_flexdepth_nyu.py --make-png``
(``cv2.undistort``, 16 px border cut, 448 x 608), so a depth from :func:`project_depth` after :func:`crop` lies on the same
pixels as its RGB.
"""
from __future__ import annotations

import re
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

FULL_W, FULL_H = 640, 480
CROP = 16                                                        # border pixels cut after undistortion
MAX_DEPTH = 10.0                                                 # camera_params.m: maxDepth
# camera_params.m, RGB camera
FX, FY, CX, CY = 5.1885790117450188e+02, 5.1946961112127485e+02, 3.2558244941119034e+02, 2.5373616633400465e+02
DIST = (2.0796615318809061e-01, -5.8613825163911781e-01, 7.2231363135888329e-04, 1.0479627195765181e-03,
        4.9856986684705107e-01)                                    # k1 k2 p1 p2 k3
CAM = np.array([[FX, 0, CX], [0, FY, CY], [0, 0, 1]])
# camera_params.m, depth camera
FX_D, FY_D, CX_D, CY_D = 5.8262448167737955e+02, 5.8269103270988637e+02, 3.1304475870804731e+02, 2.3844389626620386e+02
DIST_D = (-9.9897236553084481e-02, 3.9065324602765344e-01, 1.9290592870229277e-03, -1.9422022475975055e-03,
          -5.1031725053400578e-01)
_R_RAW = -np.array([9.9997798940829263e-01, 5.0518419386157446e-03, 4.3011152014118693e-03, -5.0359919480810989e-03,
                    9.9998051861143999e-01, -3.6879781309514218e-03, -4.3196624923060242e-03, 3.6662365748484798e-03,
                    9.9998394948385538e-01])
R = np.linalg.inv(_R_RAW.reshape(3, 3, order="F").T)             # R = inv(reshape(R, [3 3])')  (MATLAB, column-major)
T = np.array([2.5031875059141302e-02, -2.9342312935846411e-04, 6.6238747008330102e-04])   # [t_x; t_z; t_y], as depth_world2rgb_world.m
DEPTH_PARAM1, DEPTH_PARAM2 = 351.3, 1092.5


def rectify(ppm_path) -> np.ndarray:
    """RGB uint8 (448, 608, 3): the raw frame undistorted with the NYU intrinsics, borders cropped."""
    rgb = cv2.undistort(np.asarray(Image.open(ppm_path).convert("RGB")), CAM, np.array(DIST))
    return crop(rgb)


def crop(img: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(img[CROP:FULL_H - CROP, CROP:FULL_W - CROP])


def read_raw_depth(pgm_path) -> np.ndarray:
    """Raw Kinect depth (480, 640) float64, the 11-bit disparity-like values (``swapbytes(imread(...))`` of the toolbox).

    The 16-bit PGM stores its bytes the other way round than the format says, hence ``<u2`` instead of ``>u2``.
    """
    data = Path(pgm_path).read_bytes()
    m = re.match(rb"P5\s+(\d+)\s+(\d+)\s+(\d+)\s", data)
    if not m or int(m[3]) != 65535 or (int(m[2]), int(m[1])) != (FULL_H, FULL_W):
        raise ValueError(f"{pgm_path}: not a 640 x 480 16-bit PGM")
    d = np.frombuffer(data, dtype="<u2", count=FULL_H * FULL_W, offset=m.end()).reshape(FULL_H, FULL_W).astype(np.float64)
    if d.max() > 2047:
        raise ValueError(f"{pgm_path}: raw depth above 2047, wrong byte order or not a Kinect dump")
    return d


def _undistort(img: np.ndarray, fc, cc, kc, noise: np.ndarray | None = None, outside: float = 0.0) -> np.ndarray:
    """Bouguet ``rect`` of ``undistort.m`` / ``undistort_depth.m``: bilinear resampling of a distorted image onto the
    ideal pinhole grid. With ``noise`` (bool mask), noisy source pixels get no weight and the others are renormalised
    (``undistort_depth``). Pixels whose source falls outside get ``outside``."""
    h, w = img.shape
    col, row = np.meshgrid(np.arange(w, dtype=np.float64), np.arange(h, dtype=np.float64))
    x, y = (col - cc[0]) / fc[0], (row - cc[1]) / fc[1]
    r2 = x * x + y * y
    radial = 1 + kc[0] * r2 + kc[1] * r2 ** 2 + kc[4] * r2 ** 3
    xd = x * radial + 2 * kc[2] * x * y + kc[3] * (r2 + 2 * x * x)
    yd = y * radial + kc[2] * (r2 + 2 * y * y) + 2 * kc[3] * x * y
    px, py = fc[0] * xd + cc[0], fc[1] * yd + cc[1]
    x0, y0 = np.floor(px).astype(int), np.floor(py).astype(int)
    good = (x0 >= 0) & (x0 <= w - 2) & (y0 >= 0) & (y0 <= h - 2)
    x0, y0 = np.where(good, x0, 0), np.where(good, y0, 0)
    ax, ay = px - x0, py - y0
    weights = [(1 - ay) * (1 - ax), (1 - ay) * ax, ay * (1 - ax), ay * ax]
    cells = [(y0, x0), (y0, x0 + 1), (y0 + 1, x0), (y0 + 1, x0 + 1)]
    if noise is not None:
        weights = [wt * ~noise[c] for wt, c in zip(weights, cells)]
        s = sum(weights)
        weights = [np.where(s > 0, wt / np.where(s > 0, s, 1), 0.0) for wt in weights]
    out = sum(wt * img[c] for wt, c in zip(weights, cells))
    return np.where(good, out, outside)


def project_depth(raw: np.ndarray) -> np.ndarray:
    """``project_depth_map.m``: raw Kinect depth (480, 640) -> metric depth (480, 640) on the pixels of the undistorted
    RGB image, 0 where there is no measurement."""
    h, w = raw.shape
    fc_d, cc_d = (FX_D, FY_D), (CX_D, CY_D)
    noise = raw == raw.max()
    noise = _undistort(255.0 * noise, fc_d, cc_d, DIST_D, outside=255.0) > 0     # undistort(): outside stays 255
    depth = _undistort(raw, fc_d, cc_d, DIST_D, noise=noise)
    depth[depth < 600] = 2047
    depth[noise] = 2047
    with np.errstate(divide="ignore"):
        d = DEPTH_PARAM1 / (DEPTH_PARAM2 - depth)                                # depth_rel2depth_abs
    d[d > MAX_DEPTH] = MAX_DEPTH
    d[d < 0] = 0
    xx, yy = np.meshgrid(np.arange(1, w + 1, dtype=np.float64), np.arange(1, h + 1, dtype=np.float64))   # 1:W, 1:H
    pts = np.stack([(xx - CX_D) * d / FX_D, (yy - CY_D) * d / FY_D, d], -1).reshape(-1, 3)   # depth_plane2depth_world
    pts = pts @ R.T + T                                                                       # depth_world2rgb_world
    with np.errstate(divide="ignore", invalid="ignore"):
        xp = np.round(pts[:, 0] * FX / pts[:, 2] + CX)                                       # rgb_world2rgb_plane
        yp = np.round(pts[:, 1] * FY / pts[:, 2] + CY)
    good = np.flatnonzero((xp > 0) & (xp < w) & (yp > 0) & (yp < h))
    order = good[np.argsort(-d.ravel()[good], kind="stable")]    # far first: the nearest point is written last (z-buffer)
    cell = ((yp[order] - 1) * w + (xp[order] - 1)).astype(np.int64)
    last = len(cell) - 1 - np.unique(cell[::-1], return_index=True)[1]   # last write of every pixel
    out = np.zeros(h * w)
    out[cell[last]] = d.ravel()[order[last]]
    out = out.reshape(h, w)
    out[~np.isfinite(out) | (out < 0)] = 0
    return np.minimum(out, MAX_DEPTH)


def depth_png(raw: np.ndarray) -> np.ndarray:
    """Projected, cropped (448, 608) depth in millimetres, uint16 (0 = invalid): what ``nyu/rect_depth`` stores."""
    return np.round(crop(project_depth(raw)) * 1000.0).astype(np.uint16)


def frame_time(name: str) -> float:
    """Timestamp (seconds) of ``r-<seconds.fraction>-<counter>.ppm`` or the ``d-`` file of the same scene."""
    return float(re.match(r"[rd]-(\d+(?:\.\d+)?)", Path(name).name).group(1))


def nearest_depth(rgb_time: float, depth_files: list[Path], max_gap: float) -> Path | None:
    """The ``d-*.pgm`` closest in time to an RGB frame (``get_synched_frames.m`` with the RGB as the primary stream),
    None when it is more than ``max_gap`` seconds away."""
    times = np.array([frame_time(f.name) for f in depth_files])
    i = int(np.argmin(np.abs(times - rgb_time)))
    return depth_files[i] if abs(times[i] - rgb_time) <= max_gap else None
