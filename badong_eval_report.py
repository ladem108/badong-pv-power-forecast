# -*- coding: utf-8 -*-
"""巴东组会演示版评估：一条命令输出逐站 MAPE / wMAPE(>40%容量) 表 + Overall + 保存 npz。

用法：python badong_eval_report.py --ckpt checkpoints/clean_s2_best.pt --out export_eval_data_clean_s2.npz --rpv-n 16
指标口径：
- 逐点MAPE = mean(|err|/true), 仅 缺失且true>0
- wMAPE(>40%容量) = sum(|err|)/sum(true), 缺失且 true>0.4*容量
"""
from __future__ import annotations
import argparse
import numpy as np
import torch

from data.bacong_dataset import load_bacong_dataset
from data.missing_simulator import make_missing_mask
from models.cb_dae import CBDenoisingAE
from models.lightweight_pc_dae import LightweightPhysicDAE
from sliding_window import sliding_window_impute


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="checkpoints/clean_s2_best.pt")
    ap.add_argument("--out", default="export_eval_data_clean_s2.npz")
    ap.add_argument("--rpv-n", type=int, default=16)
    args = ap.parse_args()

    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    cfg = ckpt["cfg"]
    data = load_bacong_dataset(cfg["data"]["bacong"])
    T, N = data["power"].shape
    device = "cuda" if torch.cuda.is_available() else "cpu"

    if cfg["model"]["type"] == "cb_dae":
        model = CBDenoisingAE(N, cfg["model"]["seq_len"],
                              cfg["model"]["hidden_dim"], cfg["model"]["latent_dim"])
    else:
        model = LightweightPhysicDAE(N, cfg["model"]["seq_len"],
                                     cfg["model"]["hidden_dim"], cfg["model"]["latent_dim"])
    model.load_state_dict(ckpt["model"])
    model.eval().to(device)

    cap = torch.tensor(data["capacity"], dtype=torch.float32)
    night = torch.tensor(data["night_mask"])
    irr = torch.tensor(data["irradiance"], dtype=torch.float32)
    p_in = torch.tensor(data["power"], dtype=torch.float32)

    rng = np.random.default_rng(42)
    rpv = np.sort(rng.choice(N, args.rpv_n, replace=False))
    mm = np.zeros((T, N), dtype=bool)
    mm[:, ~np.isin(np.arange(N), rpv)] = True
    p_in[torch.tensor(mm)] = 0.0
    imp = sliding_window_impute(model, p_in, torch.tensor(mm), cap, night, irr,
                                window_len=cfg["sliding_window"]["window_len"],
                                stride=cfg["sliding_window"]["stride"],
                                device=device).numpy()

    err = imp - data["power"]
    miss = mm & (data["power"] > 0.01)
    mape = np.zeros(N)
    wmape40 = np.zeros(N)
    for j in range(N):
        s = miss[:, j]
        if s.sum() > 0:
            mape[j] = 100.0 * np.mean(np.abs(err[s, j]) / data["power"][s, j])
            hi = s & (data["power"][:, j] > 0.4 * data["capacity"][j])
            wmape40[j] = 100.0 * np.sum(np.abs(err[hi, j])) / np.sum(data["power"][hi, j]) if hi.sum() > 0 else np.nan

    overall_mape = 100.0 * np.sum(np.abs(err[miss])) / np.sum(data["power"][miss])
    hi_all = miss.copy()
    for j in range(N):
        hi_all[:, j] &= data["power"][:, j] > 0.4 * data["capacity"][j]
    overall_wmape40 = 100.0 * np.sum(np.abs(err[hi_all])) / np.sum(data["power"][hi_all])

    print(f"== 巴东 clean_s2 评估 (N={N}, 可见站={args.rpv_n}, 缺失站={N-args.rpv_n}) ==")
    print(f"Overall 逐点MAPE = {overall_mape:.3f}%")
    print(f"Overall wMAPE(>40%容量) = {overall_wmape40:.3f}%   [原文巴东整体≈7.6%]")
    print()
    print("站号   逐点MAPE%   wMAPE40%   MAE(kW)")
    order = np.argsort(mape)
    for j in order:
        s = miss[:, j]
        if s.sum() == 0:
            continue
        mae = np.abs(err[s, j]).mean()
        print(f"{j:3d}   {mape[j]:8.3f}   {wmape40[j]:7.3f}   {mae:7.3f}")

    np.savez(args.out, ts=np.array(data["timestamps"].astype(str)),
             power=data["power"], imp_rpv=imp, mask_rpv=mm,
             night=data["night_mask"], capacity=data["capacity"])

    # ---- 混合随机点缺失补全（供 make_report_figs fig2 使用）----
    p_clean = torch.tensor(data["power"], dtype=torch.float32)
    mc = cfg["missing"]
    mm_imp = make_missing_mask(T, N, mc["mode"], mc["random_point_rate"],
                               mc["block_lengths_min"], 15, mc["block_per_day"],
                               seed=cfg["seed"] + 1)
    p_miss = p_clean.clone()
    p_miss[torch.tensor(mm_imp)] = 0.0
    imp_imp = sliding_window_impute(model, p_miss, torch.tensor(mm_imp), cap, night, irr,
                                    window_len=cfg["sliding_window"]["window_len"],
                                    stride=cfg["sliding_window"]["stride"],
                                    device=device).numpy()
    imp_old = np.load(args.out, allow_pickle=True)
    np.savez(args.out, ts=imp_old["ts"], power=imp_old["power"],
             imp_rpv=imp_old["imp_rpv"], mask_rpv=imp_old["mask_rpv"],
             imp_imp=imp_imp, mask_imp=mm_imp,
             night=imp_old["night"], capacity=imp_old["capacity"])
    print(f"saved {args.out} (+imp_imp/mask_imp, missing_rate={mm_imp.mean():.3f})")


if __name__ == "__main__":
    main()
