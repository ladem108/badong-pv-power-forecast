# -*- coding: utf-8 -*-
"""
数据清洗模块：物理判据 + 站间一致性（仿原论文盲清洗思路）
============================================================
在 build_dataset_csv.py 产物（统一长表 CSV）之上做第二层清洗：

1. 夜间非零兜底：irradiance<=5 且 power>0.02 kW → 置 0（构建阶段已做，兜底防回归）
2. 超容量限幅：power > capacity*1.05 → 限幅（兜底）
3. 白天孤立归零：白天(irr>300) 且 功率≈0(<0.5%容量)，但站间归一化中位数有出力(>10%容量)
   → 该点是"设备停机/通讯丢失"假零 → 用站间中位数空间重建值替换
4. 站间强不一致：归一化出力偏离站间中位数 > dev_thr 且绝对偏差 > min_abs*容量
   → 用空间重建值替换（原论文式1保真度检测的硬阈值版）
5. 爬坡异常：单步功率跳变 > rate_lim*容量 → 邻域线性插值修正

原则：
- 修正不删行，保持时间网格完整（pivot 后无 NaN）
- 训练与评估共用清洗后 CSV，评估 ground truth 即"清洗后数据"（与原论文盲清洗后评估同口径）
- 输出清洗统计（各规则命中数/比例），供论文与汇报引用

用法：
    python clean_csv.py --input data/bacong_pv.csv --output data/bacong_pv_clean.csv
    python clean_csv.py --input data/nanjing_pv.csv --output data/nanjing_pv_clean.csv
"""
from __future__ import annotations
import argparse
import json
import os

import numpy as np
import pandas as pd

PARAMS = {
    "night_irr_thr": 5.0,        # 与代码 night_mask 一致
    "night_power_tol_kw": 0.02,  # 夜间非零容忍
    "pmax_factor": 1.05,         # 超容量限幅系数
    "irr_high_zero": 300.0,      # 白天判据：辐照高于此值视为"白天有光"
    "zero_tol_pu": 0.005,        # 功率 < 容量*此比例 视为零功率
    "neighbor_thr_pu": 0.10,     # 站间归一化中位数 > 容量*此比例 → 邻站有出力
    "dev_thr_pu": 1.0,           # 相对偏差 > 此值 → 强不一致（1.0=站出力是中位数2倍以上）
    "min_abs_pu": 0.15,          # 且绝对偏差 > 容量*此比例（15%容量）
    "dev_eps": 0.02,             # 相对偏差分母下限（中位数归一化出力<2%容量时退化为绝对判据）
    "rate_lim_pu": 0.40,         # 单步(15min)爬坡 > 容量*此比例 → 异常
    "smooth_win": 0,             # 平滑窗口（15min 点数，0=关闭；3≈45min 中值）
    "smooth_alpha": 0.5,         # 平滑保真度：alpha*原值+(1-alpha)*中值（越小越平滑）
    "out_csv_encoding": "utf-8",
}


def clean_power_matrix(power, irr, cap, p):
    """输入矩阵 (T,N) kW；返回 (cleaned_power, stats dict)。"""
    T, N = power.shape
    P = power.astype(np.float64).copy()
    I = np.nan_to_num(irr, nan=0.0)
    cap1 = np.where(cap > 0, cap, 1.0)
    stats = {}

    # ---- 1) 夜间非零兜底 ----
    night = I <= p["night_irr_thr"]
    night_nonzero = night & (P > p["night_power_tol_kw"])
    n_night = int(night_nonzero.sum())
    P[night_nonzero] = 0.0

    # ---- 2) 超容量限幅兜底 ----
    over = P > cap1[None, :] * p["pmax_factor"]
    n_over = int(over.sum())
    P = np.clip(P, None, cap1[None, :] * p["pmax_factor"])

    # 归一化出力（全量，用于站间统计）
    p_norm = P / cap1[None, :]
    day = I > p["irr_high_zero"]
    total_day = int(day.sum())

    # ---- 3) 白天孤立归零（先修，避免污染后续 median）----
    is_zero = P < cap1[None, :] * p["zero_tol_pu"]
    med_norm = np.nanmedian(np.where(day, p_norm, np.nan), axis=1)  # (T,)
    med_norm = np.nan_to_num(med_norm, nan=0.0)
    isolated_zero = day & is_zero & (med_norm[:, None] > p["neighbor_thr_pu"])
    n_iz = int(isolated_zero.sum())

    # ---- 4) 站间强不一致（相对偏差判据，仿原论文式1 M=|P-P̃|/P̃）----
    p_norm2 = P / cap1[None, :]
    med_norm2 = np.nanmedian(np.where(day, p_norm2, np.nan), axis=1)
    med_norm2 = np.nan_to_num(med_norm2, nan=0.0)
    abs_dev = np.abs(P - med_norm2[:, None] * cap1[None, :])
    # 相对偏差：|p_norm - median| / median（median≈0 时退化为绝对判据）
    denom = np.maximum(med_norm2[:, None], p["dev_eps"])
    dev_rel = np.abs(p_norm2 - med_norm2[:, None]) / denom
    strong = day & (dev_rel > p["dev_thr_pu"]) & (abs_dev > p["min_abs_pu"] * cap1[None, :])
    # 排除刚修正过的孤立零（它们 dev 可能仍大）
    strong = strong & ~isolated_zero
    n_strong = int(strong.sum())

    # ---- 3+4 重建：本站时间序列线性插值（保持本站出力模式，避免空间重建难预测）----
    fix = isolated_zero | strong
    P3 = P.copy()
    for s in range(N):
        mask = fix[:, s]
        if not mask.any():
            continue
        col_m = P[:, s].copy()
        col_m[mask] = np.nan
        s_col = pd.Series(col_m).interpolate(method="linear", limit_direction="both")
        new = s_col.to_numpy()
        ok = mask & ~np.isnan(new)
        if ok.any():
            P3[ok, s] = new[ok]
    P = P3

    # ---- 5) 爬坡异常（单步跳变；只判白天，避免日落骤降误伤夜间零点）----
    dP = np.abs(np.diff(P, axis=0, prepend=P[:1]))
    ramp = dP > cap1[None, :] * p["rate_lim_pu"]
    ramp = ramp & day
    n_ramp = int(ramp.sum())
    # 修正：对异常点做前后邻域线性插值（连续段内逐点向两侧最近正常值插值）
    P2 = P.copy()
    for s in range(N):
        col = P[:, s]
        bad = ramp[:, s]
        if not bad.any():
            continue
        idx = np.where(bad)[0]
        good = np.where(~bad)[0]
        if good.size == 0:
            P2[:, s] = np.median(col)
            continue
        for t in idx:
            l = good[good <= t]
            r = good[good >= t]
            if l.size == 0 and r.size == 0:
                v = np.median(col)
            elif l.size == 0:
                v = col[r[0]]
            elif r.size == 0:
                v = col[l[-1]]
            else:
                v = (col[l[-1]] + col[r[0]]) / 2.0
            P2[t, s] = v
    P = P2

    # ---- 6) 平滑去噪（仿原文 split Bregman 保真去噪：本站时间窗中值平滑，夜间保持 0）----
    if p["smooth_win"] and p["smooth_win"] > 1:
        P_before = P.copy()
        Ps = P.copy()
        for s in range(N):
            col = P[:, s]
            s_ser = pd.Series(col).rolling(p["smooth_win"], center=True, min_periods=1).median()
            new = s_ser.to_numpy()
            daymask = day[:, s]
            Ps[daymask, s] = new[daymask]
        # 保真度混合：out = alpha*清洗后原值 + (1-alpha)*平滑值（alpha 越小越平滑）
        if p["smooth_alpha"] < 1.0:
            Ps = p["smooth_alpha"] * P + (1.0 - p["smooth_alpha"]) * Ps
        Ps[night] = 0.0
        P = Ps
        n_smooth = int((np.abs(P - P_before) > 0.01).sum())

    # ---- 统计 ----
    total = int(np.prod(P.shape))
    stats = {
        "T": T, "N": N,
        "total_samples": total,
        "night_nonzero": n_night, "night_nonzero_pct": 100.0 * n_night / total,
        "over_capacity": n_over, "over_capacity_pct": 100.0 * n_over / total,
        "isolated_zero": n_iz, "isolated_zero_pct": 100.0 * n_iz / total,
        "isolated_zero_day_pct": 100.0 * n_iz / total_day if total_day else 0.0,
        "strong_inconsistency": n_strong, "strong_inconsistency_pct": 100.0 * n_strong / total,
        "strong_inconsistency_day_pct": 100.0 * n_strong / total_day if total_day else 0.0,
        "ramp_anomaly": n_ramp, "ramp_anomaly_pct": 100.0 * n_ramp / total,
        "smooth_changed": n_smooth if p["smooth_win"] and p["smooth_win"] > 1 else 0,
        "smooth_changed_pct": 100.0 * n_smooth / total if p["smooth_win"] and p["smooth_win"] > 1 else 0.0,
        "smooth_win": p["smooth_win"], "smooth_alpha": p["smooth_alpha"],
        "total_cleaned": int(n_night + n_over + n_iz + n_strong + n_ramp),
        "total_cleaned_pct": 100.0 * (n_night + n_over + n_iz + n_strong + n_ramp) / total,
        "daytime_samples": total_day,
        # 清洗后诊断
        "after_daytime_zero_pct": 100.0 * float((day & (P < cap1[None, :] * p["zero_tol_pu"])).sum()) / total_day if total_day else 0.0,
    }
    return P, stats


def main():
    ap = argparse.ArgumentParser(description="物理判据 + 站间一致性清洗")
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--irr-high-zero", type=float, default=PARAMS["irr_high_zero"])
    ap.add_argument("--dev-thr", type=float, default=PARAMS["dev_thr_pu"])
    ap.add_argument("--min-abs-pu", type=float, default=PARAMS["min_abs_pu"])
    ap.add_argument("--rate-lim-pu", type=float, default=PARAMS["rate_lim_pu"])
    ap.add_argument("--smooth-win", type=int, default=PARAMS["smooth_win"])
    ap.add_argument("--smooth-alpha", type=float, default=PARAMS["smooth_alpha"])
    args = ap.parse_args()

    p = dict(PARAMS)
    p["irr_high_zero"] = args.irr_high_zero
    p["dev_thr_pu"] = args.dev_thr
    p["min_abs_pu"] = args.min_abs_pu
    p["rate_lim_pu"] = args.rate_lim_pu
    p["smooth_win"] = args.smooth_win
    p["smooth_alpha"] = args.smooth_alpha

    df = pd.read_csv(args.input)
    ts_col, id_col, pw_col, irr_col, cap_col = "timestamp", "pv_id", "power_kw", "irradiance_wm2", "capacity_kw"
    for c in (ts_col, id_col, pw_col, irr_col, cap_col):
        if c not in df.columns:
            raise ValueError(f"缺少列 {c}，实际列: {list(df.columns)}")

    # 转矩阵
    piv = df.pivot_table(index=ts_col, columns=id_col, values=pw_col, aggfunc="last").sort_index()
    irr_piv = df.pivot_table(index=ts_col, columns=id_col, values=irr_col, aggfunc="last").sort_index()
    cap_s = df.groupby(id_col)[cap_col].first().reindex(piv.columns)
    T, N = piv.shape
    power = piv.to_numpy(dtype=np.float64)
    irr = irr_piv.to_numpy(dtype=np.float64)
    cap = cap_s.to_numpy(dtype=np.float64)

    cleaned, stats = clean_power_matrix(power, irr, cap, p)

    # 写回长表（保持原 df 行序，按 [timestamp, pv_id] 精确匹配）
    # melt 行序 = (pv_id 外循环, timestamp 内循环) == cleaned.reshape(-1, order="F") 的 F 序
    melted = piv.reset_index().melt(id_vars=ts_col, var_name=id_col)
    melted["_p_new"] = cleaned.reshape(-1, order="F")
    df2 = df.copy()
    m_map = melted.set_index([ts_col, id_col])["_p_new"]
    keys = pd.MultiIndex.from_frame(df2[[ts_col, id_col]])
    mapped = m_map.reindex(keys)
    if mapped.isna().any():
        raise RuntimeError("写回时存在未匹配行，时间/站键不一致")
    df2[pw_col] = mapped.to_numpy().round(4)

    os.makedirs(os.path.dirname(os.path.abspath(args.output)) or ".", exist_ok=True)
    df2.to_csv(args.output, index=False, encoding=p["out_csv_encoding"])

    print("=" * 60)
    print(f"清洗参数: irr_high_zero={p['irr_high_zero']} dev_thr={p['dev_thr_pu']} "
          f"min_abs_pu={p['min_abs_pu']} rate_lim_pu={p['rate_lim_pu']} "
          f"smooth_win={p['smooth_win']} smooth_alpha={p['smooth_alpha']}")
    print(f"输入: {args.input}  ({T} 时刻 × {N} 站, {stats['total_samples']:,} 样本)")
    print("清洗统计:")
    for k in ("night_nonzero", "over_capacity", "isolated_zero", "strong_inconsistency", "ramp_anomaly"):
        print(f"  {k:24s}: {stats[k]:8,}  ({stats[k + '_pct']:.3f}% 全样本)")
    print(f"  {'isolated_zero_day_pct':24s}: {stats['isolated_zero_day_pct']:.3f}% (占白天样本)")
    print(f"  {'strong_inconsistency_day_pct':24s}: {stats['strong_inconsistency_day_pct']:.3f}% (占白天样本)")
    if stats["smooth_win"] > 1:
        print(f"  {'smooth_changed':24s}: {stats['smooth_changed']:8,}  ({stats['smooth_changed_pct']:.3f}% 全样本)")
    print(f"  合计清洗(不含平滑): {stats['total_cleaned']:,}  ({stats['total_cleaned_pct']:.3f}% 全样本)")
    print(f"  清洗后白天零功率占比: {stats['after_daytime_zero_pct']:.3f}%")
    print(f"输出: {args.output}  行数={len(df2):,}（与输入一致）")
    print("=" * 60)

    # 统计 JSON 输出到同目录
    stat_path = os.path.splitext(args.output)[0] + "_clean_stats.json"
    with open(stat_path, "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)
    print(f"统计 -> {stat_path}")


if __name__ == "__main__":
    main()
