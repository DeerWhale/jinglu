#!/usr/bin/env python3
"""Export Lu et al. 2023 NIR template assets for the in-browser explorer.

Evaluates BYOST.get_Lu2023_NIR_template (PCA + ONNX GPR) on a regular
(epoch, sBV) grid, writes a bilinear-interpolation cube, and stores the
training-sample coverage used by the 2-D histogram.
"""

from __future__ import annotations

import json
import os
import sys

import numpy as np
import pandas as pd
from tqdm.auto import tqdm

from BYOST.template import get_Lu2023_NIR_template

ROOT = os.path.dirname(os.path.abspath(__file__))
TRAINING_PKL = (
    "/Users/jing/Library/CloudStorage/GoogleDrive-lujingeve158@gmail.com/"
    "My Drive/Jupyter_files/NIR_K_correction/"
    "NIRtemp_kcorr_parallel_computing/df_FIRE_final_Ia.pkl"
)

# Supported range of the published template (Lu et al. 2023 / BYOST docs).
EPOCH_MIN, EPOCH_MAX = -13.0, 96.0
SBV_MIN, SBV_MAX = 0.48, 1.30
N_EPOCH = 33
N_SBV = 17
N_SWEEP = 20


def load_training_sample():
    df = pd.read_pickle(TRAINING_PKL)
    epoch = pd.to_numeric(df["epoch"], errors="coerce")
    sbv = pd.to_numeric(df["sBV"], errors="coerce")
    ok = np.isfinite(epoch) & np.isfinite(sbv) & (sbv > 0.3) & (sbv < 1.4)
    epoch = epoch[ok].to_numpy(dtype=np.float64)
    sbv = sbv[ok].to_numpy(dtype=np.float64)
    n_sne = int(df.loc[ok, "SN"].nunique()) if "SN" in df.columns else None
    return epoch, sbv, n_sne


def histogram_1d(values, edges):
    counts, _ = np.histogram(values, bins=edges)
    return {"counts": counts.astype(int).tolist(), "bin_edges": edges.tolist()}


def main():
    epoch_train, sbv_train, n_sne = load_training_sample()
    default_epoch = float(np.median(epoch_train))
    default_sbv = float(np.median(sbv_train))

    epoch_edges = np.round(np.arange(-15.0, 100.0 + 1e-9, 5.0), 1)
    sbv_edges = np.round(np.arange(0.50, 1.30 + 1e-9, 0.05), 2)
    counts2d, _, _ = np.histogram2d(epoch_train, sbv_train, bins=[epoch_edges, sbv_edges])

    epoch_grid = np.linspace(EPOCH_MIN, EPOCH_MAX, N_EPOCH)
    sbv_grid = np.linspace(SBV_MIN, SBV_MAX, N_SBV)

    print("Evaluating template at", N_EPOCH * N_SBV, "grid points (first call loads ONNX)…")
    wave0, flux0 = get_Lu2023_NIR_template(float(epoch_grid[0]), float(sbv_grid[0]))
    n_wave = int(wave0.size)
    cube = np.empty((N_EPOCH, N_SBV, n_wave), dtype=np.float32)
    cube[0, 0] = flux0.astype(np.float32)

    for i, epoch in enumerate(tqdm(epoch_grid, desc="epoch")):
        for j, sbv in enumerate(sbv_grid):
            if i == 0 and j == 0:
                continue
            _, flux = get_Lu2023_NIR_template(float(epoch), float(sbv))
            cube[i, j] = flux.astype(np.float32)

    flux_path = os.path.join(ROOT, "fluxes.f32")
    cube.tofile(flux_path)

    meta = {
        "source": "Lu et al. 2023 NIR Type Ia template (BYOST)",
        "paper": "https://ui.adsabs.harvard.edu/abs/2023ApJ...948...27L/abstract",
        "package": "https://github.com/DeerWhale/BYOST",
        "gpr_score_threshold": 0.2,
        "n_params": 2,
        "param_names": ["epoch", "sBV"],
        "param_labels": [
            "Epoch (rest-frame days from B-band maximum)",
            "Color stretch sBV",
        ],
        "param_units": ["d", ""],
        "is_log": [False, False],
        "prior_min": [EPOCH_MIN, SBV_MIN],
        "prior_max": [EPOCH_MAX, SBV_MAX],
        "default_params": [round(default_epoch, 1), round(default_sbv, 1)],
        "n_wavelength": n_wave,
        "wavelength": np.round(wave0.astype(np.float64), 4).tolist(),
        "grid": {
            "epoch": epoch_grid.tolist(),
            "sBV": sbv_grid.tolist(),
            "n_epoch": N_EPOCH,
            "n_sBV": N_SBV,
        },
        "flux_file": "fluxes.f32",
        "flux_shape": [N_EPOCH, N_SBV, n_wave],
        "n_training_spectra": int(epoch_train.size),
        "n_training_sne": n_sne,
        "histograms": {
            "epoch": histogram_1d(epoch_train, epoch_edges),
            "sBV": histogram_1d(sbv_train, sbv_edges),
        },
        "hist2d": {
            "counts": counts2d.astype(int).tolist(),
            "epoch_edges": epoch_edges.tolist(),
            "sBV_edges": sbv_edges.tolist(),
        },
        "default_n_steps": N_SWEEP,
    }
    meta_path = os.path.join(ROOT, "metadata.json")
    with open(meta_path, "w") as f:
        json.dump(meta, f, separators=(",", ":"))

    print("wrote", meta_path, "bytes", os.path.getsize(meta_path))
    print("wrote", flux_path, "MB", os.path.getsize(flux_path) / 1e6)
    print("baseline epoch,sBV", default_epoch, default_sbv)
    print("n_wave", n_wave, "wave", float(wave0.min()), float(wave0.max()))


if __name__ == "__main__":
    sys.exit(main())
