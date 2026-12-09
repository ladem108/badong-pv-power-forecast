# -*- coding: utf-8 -*-
"""表2 三个设计模块消融补全实验：pc / noprior / large / stride24 四形态统一训练+评估。

口径（与论文表2 完全一致）：
- 数据：data/bacong_pv_clean_s2.csv（clean_s2 平滑档，49 站）
- 训练：seed 42、随机切分(seed+7, val 0.15)、仅缺失点 MSE、cosine lr、800 epochs、
        rpv_train_mix=1.0（K=16 参考站可见 / 33 目标站缺失）
- 评估：RPV 外推 seed=42 rpv-n=16，sliding_window_impute 逐段补全，
        缺失点上 R2/MAE/RMSE（kW）+ 归一化缺失点 MSE（表2 口径）

模式：
- pc      ：LightweightPhysicDAE（本文，输出端物理先验偏置开）
- noprior ：LightweightPhysicDAE 且 use_phys_bias=False（同结构，仅去输出端先验项）
- large   ：CBDenoisingAE hidden=64 latent=128（标准卷积、无辐照无先验，≈94.3 万参数）
- stride24：LightweightPhysicDAE 且 sliding_window.stride=24
"""
from __future__ import annotations
import os, sys, time, yaml, json, argparse
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

from utils.seed import set_seed
from data.bacong_dataset import load_bacong_dataset
from data.missing_simulator import make_missing_mask
from models.cb_dae import CBDenoisingAE
from models.lightweight_pc_dae import LightweightPhysicDAE
from sliding_window import sliding_window_impute
from utils.metrics import mae, rmse, r2

BASE_CFG = "configs/clean_s2.yaml"


def make_windows(data, seq_len, stride):
    T, N = data["power"].shape
    P, M, I, NM = data["power"], data["missing_mask"], data["irradiance"], data["night_mask"]
    idx = list(range(0, T - seq_len + 1, stride))
    p = np.stack([P[s:s + seq_len] for s in idx]).transpose(0, 2, 1)
    m = np.stack([M[s:s + seq_len] for s in idx]).transpose(0, 2, 1)
    i = np.stack([I[s:s + seq_len] for s in idx]).transpose(0, 2, 1)
    nm = np.stack([NM[s:s + seq_len] for s in idx]).transpose(0, 2, 1)
    return p, m, i, nm


def build(cfg, n_pv, mode):
    if mode == "large":
        return CBDenoisingAE(n_pv, cfg["model"]["seq_len"],
                             cfg["model"]["hidden_dim"], cfg["model"]["latent_dim"])
    mdl = LightweightPhysicDAE(n_pv, cfg["model"]["seq_len"],
                               cfg["model"]["hidden_dim"], cfg["model"]["latent_dim"])
    if mode == "noprior":
        mdl.use_phys_bias = False
    return mdl


def train_one(cfg, mode, out_ckpt):
    set_seed(cfg["seed"])
    device = cfg["device"] if torch.cuda.is_available() else "cpu"
    print("[device]", device, flush=True)
    data = load_bacong_dataset(cfg["data"]["bacong"])
    T, N = data["power"].shape
    mc = cfg["missing"]
    data["missing_mask"] = make_missing_mask(T, N, mc["mode"], mc["random_point_rate"],
                                             mc["block_lengths_min"], 15, mc["block_per_day"],
                                             seed=cfg["seed"])
    seq_len = cfg["model"]["seq_len"]
    stride = cfg["sliding_window"]["stride"]
    p_win, m_win, i_win, nm_win = make_windows(data, seq_len, stride)
    W = p_win.shape[0]
    n_val = max(1, int(W * cfg["train"]["val_split"]))
    n_train = W - n_val
    _rng = np.random.default_rng(cfg["seed"] + 7)
    _perm = _rng.permutation(W)
    train_idx = np.sort(_perm[:n_train]); val_idx = np.sort(_perm[n_train:])
    print(f"[windows] mode={mode} train={n_train} val={n_val} total={W}", flush=True)

    rpv_mix = float(cfg["model"].get("rpv_train_mix", 0.0))
    if rpv_mix > 0:
        _rng2 = np.random.default_rng(cfg["seed"] + 11)
        ratio = cfg["model"].get("rpv_mix_missing_ratio")
        if ratio is not None:
            K = N - max(1, int(round(N * float(ratio))))
        else:
            K = max(1, int(round(N * 0.32)))
        _sel = _rng2.random(W) < rpv_mix
        for _i in np.where(_sel)[0]:
            _rpv = np.sort(_rng2.choice(N, K, replace=False))
            _miss = np.setdiff1d(np.arange(N), _rpv)
            m_win[_i, _miss, :] = True
        print(f"[rpv-mix] {int(_sel.sum())}/{W} -> RPV (K={K})", flush=True)

    p_norm = np.clip(p_win / data["capacity"][None, :, None], 0, 1)
    x_input = p_norm.copy(); x_input[m_win] = 0.0
    x_mask = (~m_win).astype(np.float32)
    irr_norm = np.clip(i_win / 1000.0, 0, 1)
    X = torch.tensor(x_input, dtype=torch.float32)
    M_in = torch.tensor(x_mask, dtype=torch.float32)
    Y = torch.tensor(p_norm, dtype=torch.float32)
    M_miss = torch.tensor(m_win, dtype=torch.bool)
    I = torch.tensor(irr_norm, dtype=torch.float32)
    NM = torch.tensor(nm_win, dtype=torch.bool)

    train_loader = DataLoader(TensorDataset(X[train_idx], M_in[train_idx], Y[train_idx],
                                            M_miss[train_idx], I[train_idx], NM[train_idx]),
                              batch_size=cfg["train"]["batch_size"], shuffle=True)
    val_loader = DataLoader(TensorDataset(X[val_idx], M_in[val_idx], Y[val_idx],
                                          M_miss[val_idx], I[val_idx], NM[val_idx]),
                            batch_size=cfg["train"]["batch_size"])

    model = build(cfg, N, mode).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[model] mode={mode} params={n_params/1e3:.1f}k", flush=True)

    opt = torch.optim.Adam(model.parameters(), lr=cfg["train"]["lr"],
                           weight_decay=cfg["train"]["weight_decay"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg["train"]["epochs"])
    best_val = 1e9
    os.makedirs(os.path.dirname(out_ckpt), exist_ok=True)
    t0 = time.time()
    is_cb = isinstance(model, CBDenoisingAE)
    for epoch in range(cfg["train"]["epochs"]):
        model.train()
        tot_rec = n_miss = 0.0
        for x, m_in, y, m_miss, i, nm in train_loader:
            x, m_in, y, m_miss, i = (t.to(device) for t in (x, m_in, y, m_miss, i))
            if is_cb:
                x_hat, _ = model(x, m_in)
            else:
                x_hat, _ = model(x, m_in, i)
            if m_miss.any():
                rec = nn.functional.mse_loss(x_hat[m_miss], y[m_miss])
            else:
                rec = torch.tensor(0.0, device=device)
            opt.zero_grad(); rec.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot_rec += float(rec.item()); n_miss += 1
        sched.step()
        model.eval()
        v = 0.0
        with torch.no_grad():
            for x, m_in, y, m_miss, i, nm in val_loader:
                x, m_in, y, m_miss, i = (t.to(device) for t in (x, m_in, y, m_miss, i))
                if is_cb:
                    x_hat, _ = model(x, m_in)
                else:
                    x_hat, _ = model(x, m_in, i)
                if m_miss.any():
                    v += float(nn.functional.mse_loss(x_hat[m_miss], y[m_miss]).item())
        v /= max(1, len(val_loader))
        if (epoch + 1) % 50 == 0 or epoch == 0:
            dt = time.time() - t0
            print(f"epoch {epoch+1:3d} | miss_rec {tot_rec/max(1,n_miss):.4f} | val_miss_mse {v:.4f} | {dt:.0f}s", flush=True)
        if v < best_val:
            best_val = v
            torch.save({"model": model.state_dict(), "cfg": cfg, "mode": mode,
                        "n_pv": N, "capacity": data["capacity"].tolist()}, out_ckpt)
    print(f"[done] mode={mode} best_val_miss_mse={best_val:.6f} params={n_params/1e3:.1f}k sec={time.time()-t0:.0f}", flush=True)
    return best_val, n_params


def eval_one(ckpt_path, mode):
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = ckpt["cfg"]
    mode = ckpt.get("mode", mode)
    data = load_bacong_dataset(cfg["data"]["bacong"])
    T, N = data["power"].shape
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = build(cfg, N, mode)
    model.load_state_dict(ckpt["model"]); model.eval().to(device)
    cap = torch.tensor(data["capacity"], dtype=torch.float32)
    night = torch.tensor(data["night_mask"])
    irr = torch.tensor(data["irradiance"], dtype=torch.float32)
    p_in = torch.tensor(data["power"], dtype=torch.float32)
    rng = np.random.default_rng(42)
    rpv = np.sort(rng.choice(N, 16, replace=False))
    mm = np.zeros((T, N), dtype=bool)
    mm[:, ~np.isin(np.arange(N), rpv)] = True
    p_in[torch.tensor(mm)] = 0.0
    imp = sliding_window_impute(model, p_in, torch.tensor(mm), cap, night, irr,
                                window_len=cfg["sliding_window"]["window_len"],
                                stride=cfg["sliding_window"]["stride"], device=device).numpy()
    true = data["power"]
    R2 = r2(imp, true, mm); MAE = mae(imp, true, mm); RMSE = rmse(imp, true, mm)
    cap_n = cap.numpy()[:, None]
    pn = np.clip(true / cap_n, 0, 1); in_n = np.clip(imp / cap_n, 0, 1)
    d = (in_n - pn)[mm]
    norm_mse = float(np.mean(d ** 2))
    night_v = float(np.mean(np.abs(imp[night.numpy()]) > 0.02))
    over = float(np.mean(imp > cap.numpy()[None, :] * 1.05))
    print(f"[eval] mode={mode} R2={R2:.4f} MAE={MAE:.4f} RMSE={RMSE:.4f} norm_miss_MSE={norm_mse:.6f} night_v={night_v:.4f} over_cap={over:.4f}", flush=True)
    return {"mode": mode, "R2": R2, "MAE": MAE, "RMSE": RMSE,
            "norm_miss_MSE": norm_mse, "night_violation": night_v, "over_capacity": over}


def mode_cfg(mode):
    with open(BASE_CFG, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    cfg["sliding_window"] = {"window_len": 96, "stride": 12, "context_len": 48}
    if mode == "large":
        cfg["model"]["type"] = "cb_dae"
        cfg["model"]["hidden_dim"] = 64
        cfg["model"]["latent_dim"] = 128
        cfg["train"]["ckpt_path"] = "checkpoints/abl_large.pt"
    elif mode == "noprior":
        cfg["train"]["ckpt_path"] = "checkpoints/abl_noprior.pt"
    elif mode == "stride24":
        cfg["sliding_window"]["stride"] = 24
        cfg["train"]["ckpt_path"] = "checkpoints/abl_stride24.pt"
    else:
        cfg["train"]["ckpt_path"] = "checkpoints/abl_pc.pt"
    return cfg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="pc", choices=["pc", "noprior", "large", "stride24"])
    ap.add_argument("--eval-only", action="store_true")
    args = ap.parse_args()
    cfg = mode_cfg(args.mode)
    ckpt_path = cfg["train"]["ckpt_path"]
    if args.eval_only:
        r = eval_one(ckpt_path, args.mode)
        print(json.dumps(r, ensure_ascii=False))
        return
    best_val, n_params = train_one(cfg, args.mode, ckpt_path)
    r = eval_one(ckpt_path, args.mode)
    r["best_val_miss_mse"] = best_val
    r["params_k"] = n_params / 1e3
    print(json.dumps(r, ensure_ascii=False))


if __name__ == "__main__":
    main()
