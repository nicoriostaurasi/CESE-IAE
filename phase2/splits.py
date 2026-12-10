"""Train/val-only data access for Phase 2 (Rule 1: the official test split is never read).

The reference split helper in `datos.py` also materializes the 10,000-image test arrays.
This module reproduces its train/val permutation exactly while reading only the `x_train` /
`y_train` arrays of the cached `cifar100.npz`, so the test split is never loaded.
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
REFERENCIAS_DIR = REPO_ROOT / "referencias"
for p in (str(REFERENCIAS_DIR), str(REPO_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

import datos

N_CALIB = 512


def load_train_val_uint8(root: Path | None = None) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
    """Returns {'train': (x_u8, y), 'val': (x_u8, y)} using the official split permutation.

    The train split has 45,000 images and the val split 5,000 images; val[:512] is the
    calibration slice and val[512:] (4,488 images) is the held-out validation slice.
    """
    x, y = datos._cargar(True, root if root is not None else datos.DATASETS_DIR)
    g = torch.Generator().manual_seed(datos.SEMILLA_SPLIT)
    perm = torch.randperm(len(x), generator=g)
    idx_val, idx_tr = perm[: datos.N_VAL], perm[datos.N_VAL :]
    return {"train": (x[idx_tr], y[idx_tr]), "val": (x[idx_val], y[idx_val])}


def load_gpu_splits(dev: str | None = None, n_calib: int = N_CALIB) -> dict[str, torch.Tensor]:
    """Normalized tensors on `dev`: train (45k), calib = val[:n_calib], eval = val[n_calib:]."""
    device = dev or ("cuda" if torch.cuda.is_available() else "cpu")
    sp = load_train_val_uint8()
    xtr_u8, ytr = sp["train"]
    xva_u8, yva = sp["val"]
    return {
        "xtr": datos.normalizar(xtr_u8.to(device)),
        "ytr": ytr.to(device),
        "xcal": datos.normalizar(xva_u8[:n_calib].to(device)),
        "ycal": yva[:n_calib].to(device),
        "xva_eval": datos.normalizar(xva_u8[n_calib:].to(device)),
        "yva_eval": yva[n_calib:].to(device),
    }
