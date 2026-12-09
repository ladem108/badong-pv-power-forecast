# -*- coding: utf-8 -*-
"""表2 消融四行在新配置下的同批重训（pc / noprior / large / stride24）。

为什么重跑：论文表2 的四行是在旧协议（全局 eff、rpv_train_mix=1.0、单种子）下跑的，
换成组合配置（按站 eff + mix 0.6）后不再可比。
沿用 run_ablation.py 的训练函数（论文原生 RPV 协议：rng seed 42 选 16 可见、其余 33 站缺失），
评估换成自带实现（run_ablation.eval_one 的归一化那行有广播 bug：(4200,49) vs (49,1)）。
支持断点续跑：已存在 ckpt 就跳过训练。
输出 checkpoints/newabl_{mode}_s{seed}.pt、logs/ablation_newcfg.json
"""
from __future__ import annotations
import json
import os
import numpy as np
import torch

import run_ablation as ra
from data.bacong_dataset import load_bacong_dataset
from sliding_window import sliding_window_impute
from utils.metrics import mae as mae_fn, rmse as rmse_fn, r2 as r2_fn

K = 16
SEEDS = [42, 137, 2024]
MIX = 0.6
MODES = ["pc", "stride24", "noprior", "large"]
OUT = "logs/ablation_newcfg.json"


def build_new(cfg, n_pv, mode):
    if mode == "large":
        return ra.CBDenoisingAE(n_pv, cfg["model"]["seq_len"], cfg["model"]["hidden_dim"],
                                cfg["model"]["latent_dim"])
    ps = mode in ("pc", "stride24")
    mdl = ra.LightweightPhysicDAE(n_pv, cfg["model"]["seq_len"], cfg["model"]["hidden_dim"],
                                  cfg["model"]["latent_dim"], per_station_eff=ps)
    if mode == "noprior":
        mdl.use_phys_bias = False
    return mdl


ra.build = build_new


class _IrrShim(torch.nn.Module):
    """CBDenoisingAE 的 forward 只有 (x, mask)，而滑窗接口按 (x, mask, irr) 调用。
    包一层把第三个位置参数丢掉，避免它被当成 hard_gate。"""

    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, x, mask, irr=None, *a, **kw):
        return self.m(x, mask)


def eval_new(ckpt_path, mode):
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = ckpt["cfg"]
    data = load_bacong_dataset(cfg["data"]["bacong"])
    T, N = data["power"].shape
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = build_new(cfg, N, mode)
    model.load_state_dict(ckpt["model"]); model.eval().to(device)
    caller = model if mode != "large" else _IrrShim(model)
    cap_np = np.asarray(data["capacity"], dtype=float)
    cap = torch.tensor(cap_np, dtype=torch.float32)
    night = torch.tensor(np.asarray(data["night_mask"], dtype=bool))
    irr = torch.tensor(np.asarray(data["irradiance"], dtype=np.float32))
    true = data["power"].astype(float)
    p_in = torch.tensor(data["power"], dtype=torch.float32)

    rng = np.random.default_rng(42)
    rpv = np.sort(rng.choice(N, 16, replace=False))
    mm = np.zeros((T, N), dtype=bool)
    mm[:, ~np.isin(np.arange(N), rpv)] = True
    p_in[torch.tensor(mm)] = 0.0
    imp = sliding_window_impute(caller, p_in, torch.tensor(mm), cap, night, irr,
                                window_len=cfg["sliding_window"]["window_len"],
                                stride=cfg["sliding_window"]["stride"],
                                device=device).numpy()
    R2 = float(r2_fn(imp, true, mm)); MAE = float(mae_fn(imp, true, mm))
    RMSE = float(rmse_fn(imp, true, mm))
    pn = np.clip(true / cap_np[None, :], 0, 1)
    in_n = np.clip(imp / cap_np[None, :], 0, 1)
    d = (in_n - pn)[mm]
    norm_mse = float(np.mean(d ** 2))
    night_v = float(np.mean(np.abs(imp[night.numpy()]) > 0.02))
    over = float(np.mean(imp > cap_np[None, :] * 1.05))
    print(f"[eval] {mode} R2={R2:.4f} MAE={MAE:.3f} RMSE={RMSE:.3f} "
          f"nMSE={norm_mse:.4f} night_v={night_v:.4f} over={over:.4f}", flush=True)
    return {"mode": mode, "R2": R2, "MAE": MAE, "RMSE": RMSE,
            "norm_miss_MSE": norm_mse, "night_violation": night_v, "over_capacity": over}


def main():
    rows = []
    for mode in MODES:
        for sd in SEEDS:
            ckpt = f"checkpoints/newabl_{mode}_s{sd}.pt"
            if os.path.exists(ckpt):
                print(f"[skip] {ckpt} 已存在", flush=True)
                best_val = float("nan")
                n_params = sum(p.numel() for p in build_new(
                    {"model": {"seq_len": 96, "hidden_dim": 64 if mode == "large" else 32,
                               "latent_dim": 128 if mode == "large" else 32}}, 49, mode).parameters())
            else:
                cfg = ra.mode_cfg(mode)
                cfg["seed"] = sd
                cfg["model"]["rpv_train_mix"] = MIX
                best_val, n_params = ra.train_one(cfg, mode, ckpt)
            r = eval_new(ckpt, mode)
            r.update({"train_seed": sd, "params_k": n_params / 1e3,
                      "best_val_miss_mse": best_val})
            rows.append(r)
            print(f"[row] {mode}-{sd} R2={r['R2']:.4f} MAE={r['MAE']:.3f} "
                  f"RMSE={r['RMSE']:.3f} nMSE={r['norm_miss_MSE']:.4f}", flush=True)

    summ = {}
    for mode in MODES:
        sub = [r for r in rows if r["mode"] == mode]
        if not sub:
            continue
        d = {k: {"mean": float(np.mean([r[k] for r in sub])),
                 "std": float(np.std([r[k] for r in sub], ddof=1))}
             for k in ("R2", "MAE", "RMSE", "norm_miss_MSE")}
        d["n_seeds"] = len(sub)
        d["params_k"] = sub[0]["params_k"]
        summ[mode] = d
        print(f"[agg] {mode:9s} R2={d['R2']['mean']:.4f}±{d['R2']['std']:.4f} "
              f"MAE={d['MAE']['mean']:.3f} RMSE={d['RMSE']['mean']:.3f} "
              f"nMSE={d['norm_miss_MSE']['mean']:.4f} params={d['params_k']:.1f}k", flush=True)

    json.dump({"runs": rows, "summary": summ, "mix": MIX, "seeds": SEEDS},
              open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(f"[json] -> {OUT}", flush=True)


if __name__ == "__main__":
    main()
