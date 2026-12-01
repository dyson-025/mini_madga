"""Synthetic sensor data for Mini-MADGA (no PyTorch needed).

All five sensors follow one shared hidden "driver" signal, so they normally
move together. Anomalies flip that relationship (a sensor moves *against* the
driver) while staying inside its normal value range - exactly the kind of
"interdependency shift" the MADGA paper targets.

Anomalies are placed AFTER the healthy baseline zone (first ~55% of rows),
so the model never trains on them.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


def make_mini_sample() -> pd.DataFrame:
    """48 rows. Healthy zone ends ~row 26. One anomaly at rows 32-39."""
    rng = np.random.default_rng(101)
    n = 48
    drv = np.sin(2 * np.pi * np.arange(n, dtype=float) / 12.0)
    df = pd.DataFrame({
        "cpu_pct": np.round(45.0 + 12.0 * drv + rng.normal(0, 0.8, n), 2),
        "mem_pct": np.round(58.0 + 10.0 * drv + rng.normal(0, 0.8, n), 2),
        "net_mbps": np.round(100.0 + 28.0 * drv + rng.normal(0, 1.5, n), 2),
        "disk_ms": np.round(10.0 + 2.2 * drv + rng.normal(0, 0.2, n), 2),
        "temp_c": np.round(54.0 + 4.0 * drv + rng.normal(0, 0.3, n), 2),
    })
    lbl = np.zeros(n, dtype=int)
    a, b = 32, 40  # rows 32..39
    df.loc[a:b - 1, "net_mbps"] = np.round(100.0 - 28.0 * drv[a:b] + rng.normal(0, 1.5, b - a), 2)
    df.loc[a:b - 1, "disk_ms"] = np.round(10.0 - 2.2 * drv[a:b] + rng.normal(0, 0.2, b - a), 2)
    lbl[a:b] = 1
    df["label"] = lbl
    return df


def make_sample_data() -> pd.DataFrame:
    """320 rows. Healthy zone ends ~row 176. Anomalies at rows 210-225 and 270-285."""
    rng = np.random.default_rng(42)
    n = 320
    t = np.arange(n, dtype=float)
    drv = np.sin(2 * np.pi * t / 24.0) + 0.35 * np.cos(2 * np.pi * t / 60.0)
    df = pd.DataFrame({
        "cpu_pct": np.round(45.0 + 14.0 * drv + rng.normal(0, 0.9, n), 2),
        "mem_pct": np.round(58.0 + 11.0 * drv + rng.normal(0, 0.9, n), 2),
        "net_mbps": np.round(110.0 + 32.0 * drv + rng.normal(0, 1.8, n), 2),
        "disk_ms": np.round(9.5 + 2.4 * drv + rng.normal(0, 0.25, n), 2),
        "temp_c": np.round(55.0 + 4.5 * drv + rng.normal(0, 0.35, n), 2),
    })
    lbl = np.zeros(n, dtype=int)

    a, b = 210, 226  # network vs disk decouple from the driver
    df.loc[a:b - 1, "net_mbps"] = np.round(110.0 - 32.0 * drv[a:b] + rng.normal(0, 1.8, b - a), 2)
    df.loc[a:b - 1, "disk_ms"] = np.round(9.5 - 2.4 * drv[a:b] + rng.normal(0, 0.25, b - a), 2)
    lbl[a:b] = 1

    a, b = 270, 286  # cpu vs memory decouple from the driver
    df.loc[a:b - 1, "cpu_pct"] = np.round(45.0 - 14.0 * drv[a:b] + rng.normal(0, 0.9, b - a), 2)
    df.loc[a:b - 1, "mem_pct"] = np.round(58.0 - 11.0 * drv[a:b] + rng.normal(0, 0.9, b - a), 2)
    lbl[a:b] = 1

    df["label"] = lbl
    return df


def ensure_csv(path: Path, maker) -> Path:
    """Create the CSV with `maker()` if it is missing or empty."""
    if not path.exists() or path.stat().st_size == 0:
        maker().to_csv(path, index=False)
    return path
