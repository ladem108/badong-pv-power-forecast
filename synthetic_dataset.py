"""
基于晴空物理模型的多 PV 合成数据集。
"""
from __future__ import annotations
import numpy as np
import pandas as pd


def _solar_altitude(lat_deg: float, day_of_year: int, hour_local: np.ndarray) -> np.ndarray:
    lat = np.deg2rad(lat_deg)
    decl = np.deg2rad(23.45 * np.sin(np.deg2rad(360.0 / 365.0 * (284 + day_of_year))))
    ha = np.deg2rad(15.0 * (hour_local - 12.0))
    sin_alt = (np.sin(lat) * np.sin(decl) + np.cos(lat) * np.cos(decl) * np.cos(ha))
    return np.rad2deg(np.arcsin(np.clip(sin_alt, -1, 1)))


def build_synthetic_dataset(
    n_pv: int = 110, n_days: int = 90, freq_min: int = 15,
    latitude: float = 30.0, capacity_range=(5.0, 30.0),
    cloud_noise: float = 0.35, seed: int = 42,
):
    rng = np.random.default_rng(seed)
    steps_per_day = int(24 * 60 / freq_min)
    T = n_days * steps_per_day

    start = pd.Timestamp("2022-01-01")
    idx = pd.date_range(start, periods=T, freq=f"{freq_min}min")
    hours = (idx.hour + idx.minute / 60.0).to_numpy()
    day_of_year = idx.dayofyear.to_numpy()

    alt = _solar_altitude(latitude, day_of_year, hours)
    I0 = 1361.0
    clear_sky = np.clip(I0 * np.sin(np.deg2rad(np.clip(alt, 0, 90))), 0, None) * 0.75

    capacities = rng.uniform(*capacity_range, size=n_pv)
    efficiency = rng.uniform(0.16, 0.22, size=n_pv)
    common_cloud = rng.lognormal(mean=0.0, sigma=cloud_noise * 0.6, size=(T, 1))
    local_cloud = rng.lognormal(mean=0.0, sigma=cloud_noise, size=(T, n_pv))
    cloud = np.clip(common_cloud * local_cloud, 0.05, 2.5)

    irrad = clear_sky[:, None] * cloud
    power = capacities[None, :] * (irrad / 1000.0) * (efficiency / 0.20)
    power = np.clip(power, 0.0, capacities[None, :])
    night_mask = irrad < 5.0

    return {
        "power": power.astype(np.float32),
        "irradiance": irrad.astype(np.float32),
        "capacity": capacities.astype(np.float32),
        "efficiency": efficiency.astype(np.float32),
        "night_mask": night_mask,
        "timestamps": idx,
    }
