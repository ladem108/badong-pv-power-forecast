"""缺失模拟：随机点缺失 + 连续块缺失。"""
from __future__ import annotations
import numpy as np


def random_point_mask(T, N, rate, rng):
    return rng.random((T, N)) < rate


def continuous_block_mask(T, N, block_lengths_min, freq_min, block_per_day, rng):
    mask = np.zeros((T, N), dtype=bool)
    for n in range(N):
        n_blocks = max(1, int(T / (24 * 60 / freq_min) * block_per_day))
        for _ in range(n_blocks):
            L = int(rng.choice(block_lengths_min) / freq_min)
            L = min(L, T - 1)
            start = rng.integers(0, T - L)
            mask[start:start + L, n] = True
    return mask


def make_missing_mask(T, N, mode, random_point_rate, block_lengths_min, freq_min, block_per_day, seed=0):
    rng = np.random.default_rng(seed)
    if mode == "random_point":
        return random_point_mask(T, N, random_point_rate, rng)
    if mode == "continuous_block":
        return continuous_block_mask(T, N, block_lengths_min, freq_min, block_per_day, rng)
    if mode == "mixed":
        m1 = random_point_mask(T, N, random_point_rate, rng)
        m2 = continuous_block_mask(T, N, block_lengths_min, freq_min, block_per_day, rng)
        return m1 | m2
    raise ValueError(mode)
