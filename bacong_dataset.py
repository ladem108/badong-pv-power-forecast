"""巴东私有数据集接口。期望 CSV: timestamp, pv_id, power_kw, irradiance_wm2, capacity_kw"""
from __future__ import annotations
import os
import numpy as np
import pandas as pd


def load_bacong_dataset(cfg: dict) -> dict:
    csv_path = cfg["csv_path"]
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"未找到巴东数据: {csv_path}")
    df = pd.read_csv(csv_path)
    df[cfg["time_col"]] = pd.to_datetime(df[cfg["time_col"]])
    power_df = df.pivot_table(index=cfg["time_col"], columns=cfg["id_col"],
                              values=cfg["power_col"], aggfunc="last").sort_index()
    power = power_df.to_numpy(dtype=np.float32)
    timestamps = power_df.index

    if cfg.get("irradiance_col") and cfg["irradiance_col"] in df.columns:
        irr_df = df.pivot_table(index=cfg["time_col"], columns=cfg["id_col"],
                                values=cfg["irradiance_col"], aggfunc="last").sort_index()
        irradiance = irr_df.to_numpy(dtype=np.float32)
    else:
        irradiance = np.zeros_like(power)

    if cfg.get("capacity_col") and cfg["capacity_col"] in df.columns:
        cap = df.groupby(cfg["id_col"])[cfg["capacity_col"]].first().reindex(power_df.columns)
        capacity = cap.to_numpy(dtype=np.float32)
    else:
        capacity = np.nanmax(power, axis=0) * 1.1
        capacity = np.where(capacity <= 0, 10.0, capacity)

    return {
        "power": power, "irradiance": irradiance,
        "capacity": capacity.astype(np.float32),
        "efficiency": np.full(power.shape[1], 0.20, dtype=np.float32),
        "night_mask": irradiance < 5.0, "timestamps": timestamps,
    }
