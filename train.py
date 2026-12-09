"""训练入口 v3：mask 通道 + 仅缺失点计算 loss。"""
from __future__ import annotations
import os, argparse, time, yaml
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

from utils.seed import set_seed
from data.synthetic_dataset import build_synthetic_dataset
from data.bacong_dataset import load_bacong_dataset
from data.missing_simulator import make_missing_mask
from models.cb_dae import CBDenoisingAE
from models.lightweight_pc_dae import LightweightPhysicDAE
from losses.physics_loss import physics_loss


def load_data(cfg):
    if cfg["data"]["source"] == "synthetic":
        s = cfg["data"]["synthetic"]
        data = build_synthetic_dataset(
            n_pv=s["n_pv"], n_days=s["n_days"], freq_min=s["freq_min"],
            latitude=s["latitude"], capacity_range=tuple(s["capacity_range_kw"]),
            cloud_noise=s["cloud_noise"], seed=s["seed"])
    else:
        data = load_bacong_dataset(cfg["data"]["bacong"])
    T, N = data["power"].shape
    mc = cfg["missing"]
    data["missing_mask"] = make_missing_mask(
        T, N, mc["mode"], mc["random_point_rate"], mc["block_lengths_min"],
        15, mc["block_per_day"], seed=cfg["seed"])
    return data


def make_windows(data, seq_len, stride=24):
    T, N = data["power"].shape
    P, M, I, NM = data["power"], data["missing_mask"], data["irradiance"], data["night_mask"]
    idx = list(range(0, T - seq_len + 1, stride))
    p = np.stack([P[s:s+seq_len] for s in idx]).transpose(0, 2, 1)
    m = np.stack([M[s:s+seq_len] for s in idx]).transpose(0, 2, 1)
    i = np.stack([I[s:s+seq_len] for s in idx]).transpose(0, 2, 1)
    nm = np.stack([NM[s:s+seq_len] for s in idx]).transpose(0, 2, 1)
    ts = data.get("timestamps")
    win_ts = [ts[s + seq_len // 2] for s in idx] if ts is not None else None
    return p, m, i, nm, win_ts


def build_model(cfg, n_pv):
    m = cfg["model"]
    if m["type"] == "cb_dae":
        return CBDenoisingAE(n_pv, m["seq_len"], m["hidden_dim"], m["latent_dim"])
    return LightweightPhysicDAE(n_pv, m["seq_len"], m["hidden_dim"], m["latent_dim"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    args = ap.parse_args()
    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    set_seed(cfg["seed"])
    device = cfg["device"] if torch.cuda.is_available() else "cpu"
    print(f"[device] {device}")

    data = load_data(cfg)
    T, N = data["power"].shape
    print(f"[data] T={T}, N={N}, missing_rate={data['missing_mask'].mean():.3f}")

    seq_len = cfg["model"]["seq_len"]
    p_win, m_win, i_win, nm_win, win_ts = make_windows(data, seq_len,
                                                       stride=cfg["sliding_window"]["stride"])
    W = p_win.shape[0]
    if cfg["train"].get("season_split"):
        # 季节切分：训练月 vs 测试月（窗口按中心时刻所在月归属），与原文"训练 3~7 月/测试 8~12 月"对标
        t_months = set(cfg["train"].get("train_months", [3, 4, 5, 6, 7]))
        v_months = set(cfg["train"].get("val_months", [8, 9, 10, 11, 12]))
        train_idx = np.array([i for i, t in enumerate(win_ts) if t.month in t_months], dtype=int)
        val_idx = np.array([i for i, t in enumerate(win_ts) if t.month in v_months], dtype=int)
        n_train, n_val = int(len(train_idx)), int(len(val_idx))
        print(f"[windows] train={n_train}, val={n_val} (season split: 训练月{sorted(t_months)} / 测试月{sorted(v_months)})")
    else:
        n_val = max(1, int(W * cfg["train"]["val_split"]))
        n_train = W - n_val
        # 随机切分（固定种子），避免验证集集中在单一时段（如冬季）
        _rng = np.random.default_rng(cfg["seed"] + 7)
        _perm = _rng.permutation(W)
        train_idx = np.sort(_perm[:n_train])
        val_idx = np.sort(_perm[n_train:])
        print(f"[windows] train={n_train}, val={n_val} (random split, seed={cfg['seed'] + 7})")

    capacity = torch.tensor(data["capacity"], dtype=torch.float32, device=device)

    # 归一化功率；缺失处填 0，mask 通道显式标记
    p_norm = np.clip(p_win / data["capacity"][None, :, None], 0, 1)

    # RPV 混合训练：按概率把部分窗口改成"随机 K 站全程缺失"（空间外推/虚拟采集任务）
    rpv_mix = float(cfg["model"].get("rpv_train_mix", 0.0))
    if rpv_mix > 0:
        _rng2 = np.random.default_rng(cfg["seed"] + 11)
        if cfg["model"].get("rpv_mix_missing_ratio") is not None:
            # 可见站数 K = N - round(N*ratio)，保证缺失站≈ratio（对标原文 32%）
            K = N - max(1, int(round(N * float(cfg["model"]["rpv_mix_missing_ratio"]))))
        else:
            K = max(1, int(round(N * 0.32)))          # 旧行为
        _sel = _rng2.random(m_win.shape[0]) < rpv_mix
        for _i in np.where(_sel)[0]:
            _rpv = np.sort(_rng2.choice(N, K, replace=False))
            _miss_i = np.setdiff1d(np.arange(N), _rpv)
            m_win[_i, _miss_i, :] = True
        print(f"[rpv-mix] {int(_sel.sum())}/{m_win.shape[0]} 窗口转为 RPV 外推（K={K} 站可见，缺失 {N-K} 站）")

    x_input = p_norm.copy()
    x_input[m_win] = 0.0
    x_mask = (~m_win).astype(np.float32)     # 1=已知, 0=缺失
    y_target = p_norm                          # 完整目标
    irr_norm = np.clip(i_win / 1000.0, 0, 1)

    X = torch.tensor(x_input, dtype=torch.float32)
    M_in = torch.tensor(x_mask, dtype=torch.float32)
    Y = torch.tensor(y_target, dtype=torch.float32)
    M_miss = torch.tensor(m_win, dtype=torch.bool)   # True=缺失点
    I = torch.tensor(irr_norm, dtype=torch.float32)
    NM = torch.tensor(nm_win, dtype=torch.bool)

    train_loader = DataLoader(
        TensorDataset(X[train_idx], M_in[train_idx], Y[train_idx], M_miss[train_idx], I[train_idx], NM[train_idx]),
        batch_size=cfg["train"]["batch_size"], shuffle=True)
    val_loader = DataLoader(
        TensorDataset(X[val_idx], M_in[val_idx], Y[val_idx], M_miss[val_idx], I[val_idx], NM[val_idx]),
        batch_size=cfg["train"]["batch_size"])

    model = build_model(cfg, N).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[model] {cfg['model']['type']}, params={n_params/1e3:.1f}k")

    opt = torch.optim.Adam(model.parameters(), lr=cfg["train"]["lr"],
                           weight_decay=cfg["train"]["weight_decay"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg["train"]["epochs"])
    is_pc = cfg["model"]["type"] == "lightweight_pc_dae" and cfg["model"]["physics_constraint"]

    best_val = 1e9
    os.makedirs(os.path.dirname(cfg["train"]["ckpt_path"]), exist_ok=True)

    for epoch in range(cfg["train"]["epochs"]):
        model.train()
        t0 = time.time()
        tot_rec = tot_phy = n_miss = 0.0
        for x, m_in, y, m_miss, i, nm in train_loader:
            x, m_in, y, m_miss, i, nm = (t.to(device) for t in
                                          (x, m_in, y, m_miss, i, nm))
            x_hat, g = model(x, m_in, i)

            # 关键：只在缺失点上算重建 loss
            if m_miss.any():
                rec = nn.functional.mse_loss(x_hat[m_miss], y[m_miss])
            else:
                rec = torch.tensor(0.0, device=device)
            loss = rec

            if is_pc:
                pcfg = cfg["model"]
                ph = physics_loss(x_hat, capacity, nm, i, pcfg["soft_rate_max_kw_per_step"],
                                  pcfg["lambda_hard"], 5.0, pcfg["lambda_soft_rate"],
                                  pcfg["lambda_soft_mono"])
                loss = loss + ph["physics_total"]
                tot_phy += float(ph["physics_total"].item())

            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot_rec += float(rec.item())
            n_miss += 1

        sched.step()

        model.eval()
        v = 0.0
        with torch.no_grad():
            for x, m_in, y, m_miss, i, nm in val_loader:
                x, m_in, y, m_miss, i = (t.to(device) for t in (x, m_in, y, m_miss, i))
                x_hat, _ = model(x, m_in, i)
                if m_miss.any():
                    v += float(nn.functional.mse_loss(x_hat[m_miss], y[m_miss]).item())
        v /= max(1, len(val_loader))

        if (epoch + 1) % cfg["train"]["log_every"] == 0 or epoch == 0:
            dt = time.time() - t0
            print(f"epoch {epoch+1:3d} | miss_rec {tot_rec/max(1,n_miss):.4f} "
                  f"| phy {tot_phy/max(1,n_miss):.4f} | val_miss_mse {v:.4f} | {dt:.1f}s")
        if v < best_val:
            best_val = v
            torch.save({"model": model.state_dict(), "cfg": cfg,
                        "n_pv": N, "capacity": data["capacity"].tolist()},
                       cfg["train"]["ckpt_path"])

    print(f"[done] best val missing-MSE = {best_val:.4f}, ckpt -> {cfg['train']['ckpt_path']}")


if __name__ == "__main__":
    main()
