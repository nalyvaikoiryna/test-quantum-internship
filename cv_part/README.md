# Seasonal Matching on Sentinel-2 (Deforestation in Ukraine) — Baseline

This repository contains a baseline pipeline for matching Sentinel-2 scenes acquired over the **same tile** in **different seasons**.  
The solution processes large satellite imagery **at native resolution using windowed reads** (tiling), avoiding global downsampling.

## Scope
- **Inference only**: the pipeline uses a **pretrained LoFTR** matcher and **does not include training/fine-tuning**.
- `inference.py` provides reusable functions; `demo.ipynb` demonstrates how to call them and visualize results.

## Method (high-level)
1. **Tiling / windowed reads (no quality loss):** read overlapping windows from JP2 bands at native resolution.
2. **LoFTR matching:** compute correspondences between window pairs.
3. **RANSAC homography:** filter matches and compute the inlier mask.
4. **Ranking:** return top-N windows by geometric consistency (`inlier_ratio`).

## Repository structure
- `inference.py` — core inference API (LoFTR + RANSAC + sliding-window scan)
- `demo.ipynb` — demo notebook (select products, run inference, visualize matches/inliers)
- `requirements.txt` — dependencies

## Setup
```bash
pip install -r requirements.txt
```

## Data
Dataset: Kaggle `isaienkov/deforestation-in-ukraine`.

Expected directory structure:
```text
deforestation-in-ukraine/
  S2*_MSIL1C_..._T36UXA_.../
    *_B02.jp2
    *_B03.jp2
    *_B04.jp2
```

Download (optional):
```bash
kaggle datasets download -d isaienkov/deforestation-in-ukraine -p ./data --unzip
```
Link:
https://www.kaggle.com/datasets/isaienkov/deforestation-in-ukraine

## Model weights
This baseline uses **pretrained LoFTR** weights loaded automatically by Kornia:
- Weights source / model card: https://github.com/kornia/kornia
- LoFTR reference: https://github.com/zju3dv/LoFTR
- In code: `LoFTR(pretrained="outdoor")`

## How to run

### Notebook demo
Open and run `demo.ipynb`.

Make sure  you have installed dataset and put `ROOT = ...` path accordingly.


### Python usage (inference as a function)
```python
from pathlib import Path
from inference import run_inference

prodA = Path(".../S2A_MSIL1C_..._T36UXA_...")
prodB = Path(".../S2B_MSIL1C_..._T36UXA_...")

top = run_inference(
    prodA, prodB,
    tile=512,
    overlap=128,
    top_n=5,
    max_windows=25,
    ransac_thresh=3.0,
    progress=True,
)
print(top)
```

## Output
`run_inference(...)` returns a list of `PatchScore` objects:
- `x, y, w, h` — window position and size in pixel coordinates (within the tile)
- `n_matches` — total LoFTR matches
- `n_inliers` — matches consistent with the RANSAC homography
- `inlier_ratio` — `n_inliers / n_matches`

## Recommended parameters
- Quick demo (CPU-friendly): `tile=512`, `overlap=128`, `max_windows=25`
- More stable results (slower): `tile=1024`, `overlap=256`, `max_windows=150`

## Notes
- **Performance:** CPU can be slow on large windows; GPU (`cuda`) is recommended if available.
- **Implementation detail:** it is recommended to **avoid initializing LoFTR at import time** in `inference.py`. Model creation should happen inside `run_inference()` (so importing the module is lightweight).
