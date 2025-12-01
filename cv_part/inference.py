# inference.py
from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple
import time, math

import numpy as np
import rasterio
from rasterio.windows import Window
import torch
import cv2
from kornia.feature import LoFTR
from tqdm.auto import tqdm

# Select compute device and initialize LoFTR matcher (pretrained weights).
# Note: this runs at import time.
device = "cuda" if torch.cuda.is_available() else "cpu"
matcher = LoFTR(pretrained="outdoor").to(device).eval()
print("device:", device)



def find_band(product_dir: Path, band: str) -> Path:
    """Locate a Sentinel-2 band file (JP2) inside a product directory."""
    hits = sorted(product_dir.glob(f"*_{band}.jp2"))
    if not hits:
        hits = sorted(product_dir.rglob(f"*_{band}.jp2"))
    if not hits:
        raise FileNotFoundError(f"No {band}.jp2 in {product_dir.name}")
    return hits[0]

def iter_windows(width: int, height: int, tile: int = 1024, overlap: int = 128):
    """Generate sliding windows (with overlap) covering an image of size (width, height)."""
    step = max(1, tile - overlap)
    for row in range(0, height, step):
        for col in range(0, width, step):
            w = min(tile, width - col)
            h = min(tile, height - row)
            if w > 0 and h > 0:
                yield Window(col, row, w, h), (col, row)

def read_rgb_u16_window(product_dir: Path, window: Window) -> np.ndarray:
    """Read B04/B03/B02 window and stack into an RGB-like uint16 array (H, W, 3)."""
    p2 = find_band(product_dir, "B02")
    p3 = find_band(product_dir, "B03")
    p4 = find_band(product_dir, "B04")
    with rasterio.open(p2) as s2, rasterio.open(p3) as s3, rasterio.open(p4) as s4:
        b2 = s2.read(1, window=window)
        b3 = s3.read(1, window=window)
        b4 = s4.read(1, window=window)
    return np.stack([b4, b3, b2], axis=-1)  # H,W,3 uint16

def rgb_u16_to_gray_tensor(rgb_u16: np.ndarray, device: str) -> torch.Tensor:
    """Convert uint16 RGB-like array to normalized grayscale tensor (1, 1, H, W)."""
    x = rgb_u16.astype(np.float32) / 10000.0  # typical Sentinel-2 reflectance scaling
    gray = 0.2989 * x[..., 0] + 0.5870 * x[..., 1] + 0.1140 * x[..., 2]
    t = torch.from_numpy(gray)[None, None]  # 1,1,H,W
    return t.to(device)

def match_loftr_and_ransac(matcher, rgb0_u16, rgb1_u16, device, ransac_thresh=3.0):
    """Run LoFTR matching and filter correspondences with RANSAC homography."""
    t0 = rgb_u16_to_gray_tensor(rgb0_u16, device)
    t1 = rgb_u16_to_gray_tensor(rgb1_u16, device)

    with torch.no_grad():
        out = matcher({"image0": t0, "image1": t1})

    mk0 = out["keypoints0"].detach().cpu().numpy()
    mk1 = out["keypoints1"].detach().cpu().numpy()
    conf = out["confidence"].detach().cpu().numpy()

    # Homography estimation requires a minimum number of correspondences.
    if len(mk0) < 8:
        return mk0, mk1, conf, None, None

    H, inl = cv2.findHomography(
        mk0, mk1, method=cv2.RANSAC, ransacReprojThreshold=ransac_thresh
    )
    if inl is None:
        return mk0, mk1, conf, H, None
    inl = inl.ravel().astype(bool)
    return mk0, mk1, conf, H, inl

@dataclass
class PatchScore:
    """Score container for one scanned window."""
    x: int
    y: int
    w: int
    h: int
    n_matches: int
    n_inliers: int
    inlier_ratio: float

def run_inference(
    prodA: Path,
    prodB: Path,
    tile: int = 1024,
    overlap: int = 256,
    top_n: int = 5,
    ransac_thresh: float = 3.0,
    min_matches: int = 40,
    min_inliers: int = 25,
    max_windows: Optional[int] = 150,
    device: Optional[str] = None,
    progress: bool = True,
) -> List[PatchScore]:
    """
    Scan two Sentinel-2 products with a sliding window, compute matches per window,
    and return top-N windows ranked by inlier ratio (then by inliers/matches).
    """
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    # Initialize matcher for the selected device.
    matcher = LoFTR(pretrained="outdoor").to(device).eval()

    # Resolve required band file paths once.
    A2, A3, A4 = find_band(prodA, "B02"), find_band(prodA, "B03"), find_band(prodA, "B04")
    B2, B3, B4 = find_band(prodB, "B02"), find_band(prodB, "B03"), find_band(prodB, "B04")

    scored: List[PatchScore] = []
    best_ratio = 0.0
    t0 = time.time()
    seen = 0

    # Open band rasters once and read windows from them (avoids reopening per patch).
    with rasterio.open(A2) as a2, rasterio.open(A3) as a3, rasterio.open(A4) as a4, \
         rasterio.open(B2) as b2, rasterio.open(B3) as b3, rasterio.open(B4) as b4:

        W, H = a2.width, a2.height

        step = max(1, tile - overlap)
        total_est = math.ceil(H / step) * math.ceil(W / step)
        total = min(total_est, max_windows) if max_windows is not None else total_est

        pbar = tqdm(total=total, desc=f"Scanning windows ({device})", disable=not progress)

        for win, (x, y) in iter_windows(W, H, tile=tile, overlap=overlap):
            # Optional early stop for faster experiments.
            if max_windows is not None and seen >= max_windows:
                break

            # Read RGB-like window data (B04/B03/B02) for both products.
            a = np.stack([a4.read(1, window=win), a3.read(1, window=win), a2.read(1, window=win)], axis=-1)
            b = np.stack([b4.read(1, window=win), b3.read(1, window=win), b2.read(1, window=win)], axis=-1)

            mk0, mk1, conf, Hm, inl = match_loftr_and_ransac(
                matcher, a, b, device=device, ransac_thresh=ransac_thresh
            )

            n_matches = int(len(mk0))
            n_inliers = int(inl.sum()) if inl is not None else 0
            ratio = float(n_inliers / max(1, n_matches)) if n_matches else 0.0

            # Store only windows with sufficient correspondences.
            if n_matches >= min_matches and n_inliers >= min_inliers:
                scored.append(PatchScore(
                    x=int(x), y=int(y), w=int(win.width), h=int(win.height),
                    n_matches=n_matches, n_inliers=n_inliers, inlier_ratio=ratio
                ))
                if ratio > best_ratio:
                    best_ratio = ratio

            # Progress reporting and ETA estimation.
            seen += 1
            avg = (time.time() - t0) / max(1, seen)
            eta = avg * (total - seen)

            pbar.update(1)
            pbar.set_postfix({
                "win": f"{seen}/{total}",
                "m": n_matches,
                "inl": n_inliers,
                "best_r": f"{best_ratio:.2f}",
                "sec/win": f"{avg:.2f}",
                "eta_min": f"{eta/60:.1f}",
            })

        pbar.close()

    # Rank windows by inlier ratio and return the top-N.
    scored.sort(key=lambda s: (s.inlier_ratio, s.n_inliers, s.n_matches), reverse=True)
    return scored[:top_n]
