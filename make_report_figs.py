# -*- coding: utf-8 -*-
"""重绘汇报稿用图（服务器版）：RPV外推曲线、缺失补全曲线、场景矩阵、基线对比。中文干净版。
用法：在 pv_virtual_collection_v4 目录下运行 python make_report_figs.py
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

# 中文字体（Linux / Noto CJK）
_FONT_CAND = [
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/todesk/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/opentype/noto/NotoSerifCJK-Bold.ttc",
]
for fp in _FONT_CAND:
    if os.path.exists(fp):
        font_manager.fontManager.addfont(fp)
plt.rcParams["font.sans-serif"] = ["Noto Sans CJK JP", "Noto Serif CJK JP"]
plt.rcParams["axes.unicode_minus"] = False

SRC = os.path.dirname(os.path.abspath(__file__))   # 项目根目录（npz 与 results/ 均在此）
OUT = os.path.join(SRC, "report_figs")
os.makedirs(OUT, exist_ok=True)

z = np.load(os.path.join(SRC, "export_eval_data.npz"), allow_pickle=True)
ts = z["ts"]; power = z["power"]
imp_rpv = z["imp_rpv"]; mask_rpv = z["mask_rpv"]
imp_imp = z["imp_imp"]; mask_imp = z["mask_imp"]
night = z["night"]; capacity = z["capacity"]
T = power.shape[0]

# 显示 3 天窗口（约 288 点 = 3*96）
n_pts = 3 * 96
start = T // 2 - n_pts // 2
idx = np.arange(start, start + n_pts)
xt = [f"{ts[i][5:10]}" for i in idx]

def plot_curves(imp, mask, title, fname, show_missing=True):
    sel = [0, 1, 2]
    fig, axes = plt.subplots(3, 1, figsize=(11, 8.5), sharex=True)
    for ax, s in zip(axes, sel):
        ax.plot(idx, power[idx, s], color="#888888", lw=1.4, label="真实值", zorder=2)
        ax.plot(idx, imp[idx, s], color="#c0392b", lw=1.1, ls="--", label="本文PC-DAE预测", zorder=3)
        if show_missing:
            m = mask[idx, s]
            ax.scatter(idx[m], power[idx, s][m], s=11, color="#2980b9",
                       marker=".", label="缺失点", zorder=4, alpha=0.9)
        ax.set_ylabel(f"PV#{s} 功率/kW", fontsize=10)
        ax.grid(alpha=0.3, ls=":")
        ax.legend(loc="upper right", fontsize=8, framealpha=0.9)
    axes[0].set_title(title, fontsize=13)
    axes[-1].set_xticks(idx[::24])
    axes[-1].set_xticklabels(xt[::24], rotation=0, fontsize=9)
    axes[-1].set_xlabel("时间（15 min 采样）", fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, fname), dpi=200)
    plt.close(fig)
    print("saved", fname)

plot_curves(imp_rpv, mask_rpv, "本文PC-DAE：整站数据缺失下的虚拟采集（RPV外推，三站示例）",
            "fig1_rpv外推.png")
plot_curves(imp_imp, mask_imp, "本文PC-DAE：混合缺失补全（imputation，三站示例）",
            "fig2_缺失补全.png")

# ---- 图3：场景矩阵 ----
import csv
def read_csv(p):
    with open(os.path.join(SRC, "results", p), "r", encoding="utf-8") as f:
        return list(csv.DictReader(f))

def mean_by_setting(rows):
    g = {}
    for r in rows:
        k = float(r["setting"])
        g.setdefault(k, []).append(float(r["R2"]))
    return sorted((k, float(np.mean(v))) for k, v in g.items())

rp = mean_by_setting(read_csv("scenario_matrix_random_point_evalonly.csv"))
cb = mean_by_setting(read_csv("scenario_matrix_continuous_block_evalonly.csv"))
fig, ax = plt.subplots(figsize=(8.5, 4.6))
x = np.arange(3); w = 0.36
b1 = ax.bar(x - w/2, [v for _, v in rp], w, label="随机点缺失", color="#5b8ff9")
b2 = ax.bar(x + w/2, [v for _, v in cb], w, label="连续块缺失", color="#f6bd16")
ax.set_xticks(x)
ax.set_xticklabels([f"10% / 2h", "30% / 6h", "50% / 12h"], fontsize=11)
ax.set_ylabel("R²", fontsize=11)
ax.set_ylim(0.7, 0.9)
ax.set_title("不同缺失场景下的补全精度（3 个随机种子均值，夜间/超容量违规=0）", fontsize=12)
ax.legend(fontsize=10)
for b, v in zip(list(b1) + list(b2), [v for _, v in rp] + [v for _, v in cb]):
    ax.text(b.get_x() + b.get_width()/2, b.get_height() + 0.003, f"{v:.3f}",
            ha="center", fontsize=9)
ax.grid(axis="y", alpha=0.3, ls=":")
fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig3_场景矩阵.png"), dpi=200)
plt.close(fig)
print("saved fig3_场景矩阵.png")

# ---- 图4：基线对比 ----
win = read_csv("baseline_window_only.csv")     # bilstm/transformer
sta = read_csv("baseline_compare_bacong.csv")  # linear/mlp
rows = win + sta
models_order = ["linear", "mlp", "transformer", "bilstm", "本文PC-DAE"]
labels = {"linear": "线性回归", "mlp": "MLP", "transformer": "Transformer",
          "bilstm": "BiLSTM", "本文PC-DAE": "本文PC-DAE"}
# 现场现算 PC-DAE 的 R²（缺失点上，与基线 CSV 同口径）
def r2_on_mask(imp, mask, power):
    m = mask & (power > 0.01)
    y = power[m]; p = imp[m]
    if y.size == 0:
        return float("nan")
    ss_res = float(np.sum((y - p) ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    return 1 - ss_res / ss_tot if ss_tot > 0 else float("nan")

pcdae = {"impute": r2_on_mask(imp_imp, mask_imp, power),
         "rpv": r2_on_mask(imp_rpv, mask_rpv, power)}
d_imp = {r["model"]: float(r["R2"]) for r in rows if r["mode"] == "impute"}
d_rpv = {r["model"]: float(r["R2"]) for r in rows if r["mode"] == "rpv"}
d_imp["本文PC-DAE"] = pcdae["impute"]; d_rpv["本文PC-DAE"] = pcdae["rpv"]
fig, ax = plt.subplots(figsize=(8.5, 4.8))
x = np.arange(len(models_order)); w = 0.36
v_imp = [d_imp[m] for m in models_order]; v_rpv = [d_rpv[m] for m in models_order]
b1 = ax.bar(x - w/2, v_imp, w, label="缺失补全", color="#5b8ff9")
b2 = ax.bar(x + w/2, v_rpv, w, label="RPV外推（整站缺失）", color="#f6bd16")
ax.set_xticks(x); ax.set_xticklabels([labels[m] for m in models_order], fontsize=10)
ax.set_ylabel("R²", fontsize=11)
ax.set_ylim(0.4, 0.95)
ax.set_title("与现有方法的对比（同一评估协议，夜间/超容量违规均为0）", fontsize=12)
ax.legend(fontsize=10)
for b, v in zip(list(b1) + list(b2), v_imp + v_rpv):
    ax.text(b.get_x() + b.get_width()/2, b.get_height() + 0.01, f"{v:.3f}",
            ha="center", fontsize=8.5)
ax.grid(axis="y", alpha=0.3, ls=":")
fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig4_基线对比.png"), dpi=200)
plt.close(fig)
print("saved fig4_基线对比.png")
print("ALL DONE ->", OUT)
