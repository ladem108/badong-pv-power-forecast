import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def plot_pv_sample(true, pred, missing_mask, save_path, title="PV Virtual Collection", max_pv=3):
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    T = true.shape[0]
    n_show = min(max_pv, true.shape[1])
    fig, axes = plt.subplots(n_show, 1, figsize=(12, 2.6 * n_show), sharex=True)
    if n_show == 1: axes = [axes]
    t = np.arange(T)
    for i, ax in enumerate(axes):
        ax.plot(t, true[:, i], color="tab:gray", lw=1.0, label="true")
        ax.plot(t, pred[:, i], color="tab:red", lw=1.0, alpha=0.85, label="pred")
        miss = missing_mask[:, i]
        ax.scatter(t[miss], true[miss, i], color="tab:blue", s=6, alpha=0.5, label="missing")
        ax.set_ylabel(f"PV#{i} (kW)"); ax.legend(loc="upper right", fontsize=8); ax.grid(alpha=0.3)
    axes[-1].set_xlabel("time step (15 min)")
    fig.suptitle(title); fig.tight_layout(); fig.savefig(save_path, dpi=140); plt.close(fig)
