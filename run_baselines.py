"""
基线对比实验：窗口型深度学习基线（BiLSTM / Transformer）+ 静态基线（线性 / MLP）。
- 窗口型基线：与 PC-DAE 相同的训练协议（mixed 缺失、仅缺失点 loss、可选 rpv_mix），
  用 sliding_window_impute 评估（缺失补全模式 + RPV 外推模式）。
- 静态基线：逐站拟合（样本不足时回退全局共享模型），直接对缺失点预测，不做窗口推理。
输出 results/baseline_compare.csv 与终端汇总表。

用法：
  python run_baselines.py --model bilstm --epochs 800          # 训练+评估 BiLSTM
  python run_baselines.py --model transformer --epochs 800     # 训练+评估 Transformer
  python run_baselines.py --model linear --eval-only           # 只评估静态线性基线（无需训练）
  python run_baselines.py --model mlp --eval-only
  python run_baselines.py --model all --epochs 800             # 全部
  # 冒烟（2 个 epoch，验证脚本无 bug）
  python run_baselines.py --model bilstm,mlp --epochs 2 --smoke
"""
from __future__ import annotations
import os, argparse, time, yaml, csv
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

from utils.seed import set_seed
from data.bacong_dataset import load_bacong_dataset
from data.missing_simulator import make_missing_mask
from models.lightweight_pc_dae import LightweightPhysicDAE
from models.baselines import BiLSTMImputer, TransformerImputer
from sliding_window import sliding_window_impute
from utils.metrics import mae, rmse, r2, physical_violation_rate

BASE = os.path.dirname(os.path.abspath(__file__))


def load_data(cfg, source="bacong"):
    if source == "nanjing":
        import copy
        d = copy.deepcopy(cfg["data"]["bacong"])
        d["csv_path"] = "data/nanjing_pv.csv"
        return load_bacong_dataset(d)
    return load_bacong_dataset(cfg["data"]["bacong"])


def make_windows(data, seq_len, stride, mask):
    T, N = data["power"].shape
    P, I, NM = data["power"], data["irradiance"], data["night_mask"]
    idx = list(range(0, T - seq_len + 1, stride))
    p = np.stack([P[s:s + seq_len] for s in idx]).transpose(0, 2, 1)
    m = np.stack([mask[s:s + seq_len] for s in idx]).transpose(0, 2, 1)
    i = np.stack([I[s:s + seq_len] for s in idx]).transpose(0, 2, 1)
    nm = np.stack([NM[s:s + seq_len] for s in idx]).transpose(0, 2, 1)
    return p, m, i, nm


def build_baseline(name, n_pv, seq_len):
    if name == "bilstm":
        return BiLSTMImputer(n_pv, seq_len)
    if name == "transformer":
        return TransformerImputer(n_pv, seq_len)
    raise ValueError(name)


def train_loop(model, data, mask, cfg, seed, epochs, rpv_mix, ckpt_path, device):
    set_seed(seed)
    seq_len = cfg["model"]["seq_len"]
    stride = cfg["sliding_window"]["stride"]
    p_win, m_win, i_win, nm_win = make_windows(data, seq_len, stride, mask)
    W = p_win.shape[0]
    n_val = max(1, int(W * cfg["train"]["val_split"]))
    n_train = W - n_val
    _rng = np.random.default_rng(seed + 7)
    _perm = _rng.permutation(W)
    train_idx = np.sort(_perm[:n_train]); val_idx = np.sort(_perm[n_train:])

    capacity = torch.tensor(data["capacity"], dtype=torch.float32, device=device)
    p_norm = np.clip(p_win / data["capacity"][None, :, None], 0, 1)

    if rpv_mix > 0:
        _rng2 = np.random.default_rng(seed + 11)
        K = max(1, int(round(cfg["model"].get("rpv_budget", 12))))
        _sel = _rng2.random(W) < rpv_mix
        for _i in np.where(_sel)[0]:
            _rpv = np.sort(_rng2.choice(data["power"].shape[1], K, replace=False))
            _miss_i = np.setdiff1d(np.arange(data["power"].shape[1]), _rpv)
            m_win[_i, _miss_i, :] = True

    x_input = p_norm.copy(); x_input[m_win] = 0.0
    x_mask = (~m_win).astype(np.float32)
    y_target = p_norm
    irr_norm = np.clip(i_win / 1000.0, 0, 1)

    X = torch.tensor(x_input, dtype=torch.float32)
    M_in = torch.tensor(x_mask, dtype=torch.float32)
    Y = torch.tensor(y_target, dtype=torch.float32)
    M_miss = torch.tensor(m_win, dtype=torch.bool)
    I = torch.tensor(irr_norm, dtype=torch.float32)
    NM = torch.tensor(nm_win, dtype=torch.bool)

    train_loader = DataLoader(
        TensorDataset(X[train_idx], M_in[train_idx], Y[train_idx], M_miss[train_idx], I[train_idx], NM[train_idx]),
        batch_size=cfg["train"]["batch_size"], shuffle=True)
    val_loader = DataLoader(
        TensorDataset(X[val_idx], M_in[val_idx], Y[val_idx], M_miss[val_idx], I[val_idx], NM[val_idx]),
        batch_size=cfg["train"]["batch_size"])

    model.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=cfg["train"]["lr"],
                           weight_decay=cfg["train"]["weight_decay"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    best_val = 1e9
    os.makedirs(os.path.dirname(ckpt_path), exist_ok=True)
    t_start = time.time()

    for epoch in range(epochs):
        model.train()
        tot_rec = n_miss = 0.0
        for x, m_in, y, m_miss, i, nm in train_loader:
            x, m_in, y, m_miss, i = (t.to(device) for t in (x, m_in, y, m_miss, i))
            x_hat, _ = model(x, m_in, i)
            rec = nn.functional.mse_loss(x_hat[m_miss], y[m_miss]) if m_miss.any() \
                else torch.tensor(0.0, device=device)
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
                x_hat, _ = model(x, m_in, i)
                if m_miss.any():
                    v += float(nn.functional.mse_loss(x_hat[m_miss], y[m_miss]).item())
        v /= max(1, len(val_loader))
        if v < best_val:
            best_val = v
            torch.save({"model": model.state_dict(), "cfg": cfg,
                        "n_pv": data["power"].shape[1],
                        "capacity": data["capacity"].tolist()}, ckpt_path)
    return best_val, time.time() - t_start


def evaluate_window(data, model, mm, cfg, device):
    capacity = torch.tensor(data["capacity"], dtype=torch.float32)
    night_t = torch.tensor(data["night_mask"])
    irr_t = torch.tensor(data["irradiance"], dtype=torch.float32)
    power_in = torch.tensor(data["power"], dtype=torch.float32)
    power_in[mm] = 0.0
    imputed = sliding_window_impute(
        model, power_in, torch.tensor(mm), capacity, night_t, irr_t,
        window_len=cfg["sliding_window"]["window_len"],
        stride=cfg["sliding_window"]["stride"], device=device).numpy()
    true = data["power"]
    m = {"MAE": mae(imputed, true, mm), "RMSE": rmse(imputed, true, mm),
         "R2": r2(imputed, true, mm)}
    m.update(physical_violation_rate(imputed, true, data["night_mask"], data["capacity"],
                                     cfg["model"]["soft_rate_max_kw_per_step"]))
    return m


def rpv_mask(data, rpv_n, seed):
    N = data["power"].shape[1]
    rng = np.random.default_rng(seed)
    rpv = np.sort(rng.choice(N, rpv_n, replace=False))
    mm = np.zeros((data["power"].shape[0], N), dtype=bool)
    mm[:, ~np.isin(np.arange(N), rpv)] = True
    return mm


# ---------------- 静态基线 ----------------
def static_predict(data, mm, kind, seed, max_train=200):
    """逐站拟合；样本不足回退全局共享。返回 full-shape 预测数组。"""
    rng = np.random.default_rng(seed)
    T, N = data["power"].shape
    I = data["irradiance"].astype(np.float64) / 1000.0
    P = data["power"].astype(np.float64)
    cap = data["capacity"].astype(np.float64)
    known = ~mm
    pred = np.zeros_like(P)

    for s in range(N):
        idx = np.where(known[:, s])[0]
        if len(idx) >= 10:
            sub = idx[rng.choice(len(idx), min(len(idx), max_train), replace=False)]
            I_s, P_s = I[sub, s], P[sub, s]
        else:
            rows_g, cols_g = np.where(known)
            sub = rng.choice(len(rows_g), min(len(rows_g), max_train), replace=False)
            I_s, P_s = I[rows_g[sub], cols_g[sub]], P[rows_g[sub], cols_g[sub]]
        if kind == "linear":
            a, b = np.polyfit(I_s, P_s, 1)
            pred[:, s] = a * I[:, s] + b
        else:  # mlp
            net = _train_mlp(I_s, P_s, cap[s], seed)
            with torch.no_grad():
                pred[:, s] = net(torch.tensor(I[:, s], dtype=torch.float32).unsqueeze(1)).numpy().squeeze(-1) * cap[s]
    # 与窗口模型一致的评估后处理：夜间归零 + 容量钳制（公平协议）
    pred = pred.copy()
    pred[data["night_mask"]] = 0.0
    pred = np.clip(pred, 0, cap[None, :] * 1.05)
    return pred


def _train_mlp(I_s, P_s, cap_s, seed, epochs=500):
    torch.manual_seed(seed)
    net = nn.Sequential(nn.Linear(1, 16), nn.ReLU(), nn.Linear(16, 16), nn.ReLU(),
                        nn.Linear(16, 1))
    x = torch.tensor(I_s, dtype=torch.float32).unsqueeze(1)
    y = torch.tensor(P_s / max(cap_s, 1e-6), dtype=torch.float32).unsqueeze(1)  # 按容量归一化
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    for _ in range(epochs):
        opt.zero_grad()
        loss = nn.functional.mse_loss(net(x), y)
        loss.backward(); opt.step()
    net.cap_s = float(cap_s)
    return net


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--source", choices=["bacong", "nanjing"], default="bacong")
    ap.add_argument("--model", default="all",
                    help="bilstm/transformer/linear/mlp/all（逗号分隔）")
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--rpv-mix", type=float, default=1.0, help="与 PC-DAE 一致的 RPV 混合训练比例")
    ap.add_argument("--rpv-n", type=int, default=16)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--ckpt-dir", default="checkpoints/baselines")
    ap.add_argument("--smoke", action="store_true", help="冒烟：缩短训练验证脚本可跑")
    ap.add_argument("--eval-only", action="store_true", help="静态基线评估（linear/mlp 无需训练）")
    ap.add_argument("--out-dir", default="results")
    args = ap.parse_args()

    with open(os.path.join(BASE, args.config), "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    device = cfg["device"] if torch.cuda.is_available() else "cpu"
    data = load_data(cfg, args.source)
    T, N = data["power"].shape
    epochs = args.epochs or cfg["train"]["epochs"]
    if args.smoke:
        epochs = min(epochs, 2)
    print(f"[data] source={args.source} T={T}, N={N}  device={device}  epochs={epochs}")

    # 评估掩码：缺失补全（mixed, seed+1，与 evaluate.py 一致）与 RPV 外推（K=16, seed）
    mc = cfg["missing"]
    mm_imp = make_missing_mask(T, N, mc["mode"], mc["random_point_rate"],
                               mc["block_lengths_min"], 15, mc["block_per_day"],
                               seed=cfg["seed"] + 1)
    mm_rpv = rpv_mask(data, args.rpv_n, args.seed)

    models = [m.strip() for m in args.model.split(",")]
    if "all" in models:
        models = ["bilstm", "transformer", "linear", "mlp"]

    os.makedirs(os.path.join(BASE, args.out_dir), exist_ok=True)
    out_path = os.path.join(BASE, args.out_dir, f"baseline_compare_{args.source}.csv")
    rows = []

    def record(model_name, mode, m, secs=0.0, params_k=0.0):
        rows.append({"model": model_name, "mode": mode,
                     "MAE": round(m["MAE"], 4), "RMSE": round(m["RMSE"], 4),
                     "R2": round(m["R2"], 4),
                     "night_violation": round(m["night_violation"], 5),
                     "over_capacity": round(m["over_capacity"], 5),
                     "rate_violation": round(m["rate_violation"], 5),
                     "params_k": round(params_k, 1), "train_sec": round(secs, 1)})
        print(f"[{model_name}][{mode:6s}] R2={rows[-1]['R2']:.4f} MAE={rows[-1]['MAE']:.4f} "
              f"RMSE={rows[-1]['RMSE']:.4f} night={rows[-1]['night_violation']:.4f}")

    for name in models:
        if name in ("linear", "mlp"):
            for mode, mm in (("impute", mm_imp), ("rpv", mm_rpv)):
                pred = static_predict(data, mm, name, args.seed)
                m = {"MAE": mae(pred, data["power"], mm),
                     "RMSE": rmse(pred, data["power"], mm),
                     "R2": r2(pred, data["power"], mm)}
                m.update(physical_violation_rate(pred, data["power"], data["night_mask"],
                                                 data["capacity"],
                                                 cfg["model"]["soft_rate_max_kw_per_step"]))
                record(name, mode, m)
            continue
        # 窗口型基线
        ckpt_path = os.path.join(BASE, args.ckpt_dir, f"{name}_{args.source}.pt")
        model = build_baseline(name, N, cfg["model"]["seq_len"])
        best_val, secs = train_loop(model, data, mm_imp, cfg, args.seed, epochs,
                                    args.rpv_mix, ckpt_path, device)
        print(f"[train][{name}] best val_miss_mse={best_val:.4f} ({secs:.0f}s)")
        n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        for mode, mm in (("impute", mm_imp), ("rpv", mm_rpv)):
            m = evaluate_window(data, model, mm, cfg, device)
            record(name, mode, m, secs, n_params / 1e3)

    with open(out_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    print(f"[done] -> {out_path}  ({len(rows)} 行)")


if __name__ == "__main__":
    main()
