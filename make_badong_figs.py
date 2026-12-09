# -*- coding: utf-8 -*-
"""巴东组会现场出图：读评估 npz → 算逐站 MAPE/wMAPE → 选效果较好 Top4 站 → 出图。

用法：python make_badong_figs.py [--npz export_eval_data_clean_s2.npz] [--out report_figs/巴东_效果较好站示意.png]
（先跑 badong_eval_report.py 生成 npz 再跑本脚本；或 npz 已存在直接跑）
"""
from __future__ import annotations
import argparse
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

for fp in [
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/todesk/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/opentype/noto/NotoSerifCJK-Bold.ttc",
]:
    if os.path.exists(fp):
        font_manager.fontManager.addfont(fp)
plt.rcParams["font.sans-serif"] = ["Noto Sans CJK JP", "Noto Serif CJK JP"]
plt.rcParams["axes.unicode_minus"] = False

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", default="export_eval_data_clean_s2.npz")
    ap.add_argument("--out", default="report_figs/巴东_效果较好站示意.png")
    args = ap.parse_args()

    z = np.load(args.npz, allow_pickle=True)
    ts = z["ts"]; power = z["power"]; imp = z["imp_rpv"]; mask = z["mask_rpv"]
    night = z["night"]; cap = z["capacity"]
    T, N = power.shape

    err = imp - power
    miss = mask & (power > 0.01)
    mape = np.zeros(N); wmape40 = np.zeros(N)
    for j in range(N):
        s = miss[:, j]
        if s.sum() > 0:
            mape[j] = 100.0 * np.mean(np.abs(err[s, j]) / power[s, j])
            hi = s & (power[:, j] > 0.4 * cap[j])
            wmape40[j] = 100.0 * np.sum(np.abs(err[hi, j])) / np.sum(power[hi, j]) if hi.sum() > 0 else np.nan

    overall_mape = 100.0 * np.sum(np.abs(err[miss])) / np.sum(power[miss])
    hi_all = miss.copy()
    for j in range(N):
        hi_all[:, j] &= power[:, j] > 0.4 * cap[j]
    overall_wmape40 = 100.0 * np.sum(np.abs(err[hi_all])) / np.sum(power[hi_all])

    print(f"== 巴东 现场出图 (N={N}) ==")
    print(f"Overall 逐点MAPE = {overall_mape:.3f}%   wMAPE(>40%容量) = {overall_wmape40:.3f}%")

    valid = np.where(~np.isnan(wmape40) & (mape > 0))[0]
    top = valid[np.argsort(wmape40[valid])[:4]]
    print(f"效果较好站(按wMAPE40升序): {top.tolist()}")
    for j in top:
        print(f"  PV#{j}: 逐点MAPE={mape[j]:.2f}%  wMAPE40={wmape40[j]:.2f}%  MAE={np.abs(err[miss[:,j], j]).mean():.3f} kW")

    n_pts = 3 * 96
    start = T // 2 - n_pts // 2
    idx = np.arange(start, start + n_pts)
    xt = [ts[i][5:10] for i in idx]

    fig, axes = plt.subplots(4, 1, figsize=(11, 10.5), sharex=True)
    for ax, s in zip(axes, top):
        ax.plot(idx, power[idx, s], color="#888888", lw=1.5, label="真实值", zorder=2)
        ax.plot(idx, imp[idx, s], color="#c0392b", lw=1.2, ls="--", label="本文PC-DAE预测", zorder=3)
        m = mask[idx, s]
        ax.scatter(idx[m], power[idx, s][m], s=12, color="#2980b9", marker=".", label="缺失点", zorder=4, alpha=0.9)
        ax.set_ylabel(f"PV#{s} 功率/kW", fontsize=10)
        ax.grid(alpha=0.3, ls=":")
        ax.legend(loc="upper right", fontsize=8, framealpha=0.9)
        ax.set_title(f"PV#{s}  逐点MAPE={mape[s]:.2f}%  wMAPE(>40%容量)={wmape40[s]:.2f}%", fontsize=10.5, loc="left")
    fig.suptitle("巴东 clean_s2：整站数据缺失虚拟采集——效果较好电站示例（真实 vs 预测）", fontsize=13)
    axes[-1].set_xticks(idx[::24]); axes[-1].set_xticklabels(xt[::24], fontsize=9)
    axes[-1].set_xlabel("时间（15 min 采样）", fontsize=10)
    fig.tight_layout(rect=[0, 0, 1, 0.985])
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    fig.savefig(args.out, dpi=200)
    plt.close(fig)
    print("saved", args.out)


if __name__ == "__main__":
    main()
