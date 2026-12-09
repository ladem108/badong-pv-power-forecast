"""
场景矩阵实验：随机点缺失率 × 连续块时长 × 随机种子 的缺失补全评估。

两种模式：
  1) --eval-only（默认）：加载现有 ckpt（如 checkpoints/best.pt），只改变评估掩码，
     考察同一模型在不同缺失场景下的鲁棒性（快，不重训）。
  2) --retrain：对每个场景档位分别训练（训练掩码 = 评估档位掩码）再评估，
     给出 train/test 一致的完整矩阵（慢，12 组 × epochs）。

输出 CSV 到 results/scenario_matrix_<tag>.csv；可加 --epochs 做冒烟验证。

用法示例：
  # 快：用 best.pt 评估 随机点 10/30/50% × seed 0,1,2
  python run_scenario_matrix.py --mode random_point --rates 0.1,0.3,0.5 --seeds 0,1,2
  # 快：用 best.pt 评估 连续块 2/6/12 小时
  python run_scenario_matrix.py --mode continuous_block --block-hours 2,6,12 --seeds 0,1,2
  # 慢：逐档重训（连续块 12h 三档 seed）
  python run_scenario_matrix.py --mode continuous_block --block-hours 12 --seeds 0,1,2 --retrain --epochs 800
  # 冒烟：只跑 2 档、2 个 epoch，验证脚本无 bug
  python run_scenario_matrix.py --mode random_point --rates 0.1,0.5 --seeds 0 --epochs 2 --retrain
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
from sliding_window import sliding_window_impute
from utils.metrics import mae, rmse, r2, physical_violation_rate

BASE = os.path.dirname(os.path.abspath(__file__))


def load_data(cfg):
    return load_bacong_dataset(cfg["data"]["bacong"])


def make_windows(data, seq_len, stride, mask):
    T, N = data["power"].shape
    P, I, NM = data["power"], data["irradiance"], data["night_mask"]
    M = mask
    idx = list(range(0, T - seq_len + 1, stride))
    p = np.stack([P[s:s + seq_len] for s in idx]).transpose(0, 2, 1)
    m = np.stack([M[s:s + seq_len] for s in idx]).transpose(0, 2, 1)
    i = np.stack([I[s:s + seq_len] for s in idx]).transpose(0, 2, 1)
    nm = np.stack([NM[s:s + seq_len] for s in idx]).transpose(0, 2, 1)
    return p, m, i, nm


def build_model(cfg, n_pv):
    m = cfg["model"]
    return LightweightPhysicDAE(n_pv, m["seq_len"], m["hidden_dim"], m["latent_dim"])


def train_one(data, train_mask, cfg, tag, seed, epochs, rpv_mix, ckpt_dir, device):
    """与 train.py 相同协议的训练：随机切分(seed+7)、仅缺失点 loss、rpv_mix 可选、cosine lr。"""
    set_seed(seed)
    seq_len = cfg["model"]["seq_len"]
    stride = cfg["sliding_window"]["stride"]
    p_win, m_win, i_win, nm_win = make_windows(data, seq_len, stride, train_mask)
    W = p_win.shape[0]
    n_val = max(1, int(W * cfg["train"]["val_split"]))
    n_train = W - n_val
    _rng = np.random.default_rng(seed + 7)
    _perm = _rng.permutation(W)
    train_idx = np.sort(_perm[:n_train])
    val_idx = np.sort(_perm[n_train:])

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

    model = build_model(cfg, data["power"].shape[1]).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=cfg["train"]["lr"],
                           weight_decay=cfg["train"]["weight_decay"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    best_val = 1e9
    ckpt_path = os.path.join(ckpt_dir, f"{tag}.pt")
    os.makedirs(ckpt_dir, exist_ok=True)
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
            torch.save({"model": model.state_dict(), "cfg": cfg, "n_pv": data["power"].shape[1],
                        "capacity": data["capacity"].tolist()}, ckpt_path)
    return model, ckpt_path, best_val, time.time() - t_start


def evaluate_mask(data, model, mm, cfg, device):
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
    return m, imputed


def scenario_mask(data, mode, rate=None, block_hours=None, seed=0):
    T, N = data["power"].shape
    if mode == "random_point":
        rng = np.random.default_rng(seed)
        mm = rng.random((T, N)) < rate
    elif mode == "continuous_block":
        mm = make_missing_mask(T, N, "continuous_block", 0.0,
                               [block_hours * 60, block_hours * 60], 15, 1, seed=seed)
    else:
        raise ValueError(mode)
    return mm


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--mode", choices=["random_point", "continuous_block"], default="random_point")
    ap.add_argument("--rates", default="0.1,0.3,0.5", help="随机点缺失率（逗号分隔）")
    ap.add_argument("--block-hours", default="2,6,12", help="连续块小时数（逗号分隔）")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--retrain", action="store_true", help="逐档重训（默认用现有 ckpt 只评估）")
    ap.add_argument("--ckpt", default="checkpoints/best.pt")
    ap.add_argument("--epochs", type=int, default=None, help="重训 epoch 数（默认取 config）")
    ap.add_argument("--rpv-mix", type=float, default=0.0, help="重训时 RPV 混合比例（默认 0）")
    ap.add_argument("--tag", default=None, help="输出 CSV 文件名后缀")
    ap.add_argument("--out-dir", default="results")
    args = ap.parse_args()

    with open(os.path.join(BASE, args.config), "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    device = cfg["device"] if torch.cuda.is_available() else "cpu"
    data = load_data(cfg)
    T, N = data["power"].shape
    print(f"[data] T={T}, N={N}  mode={args.mode}  retrain={args.retrain}  device={device}")

    settings = (args.rates.split(",") if args.mode == "random_point"
                else args.block_hours.split(","))
    seeds = [int(s) for s in args.seeds.split(",")]
    epochs = args.epochs or cfg["train"]["epochs"]

    # 场景矩阵统一用 sliding_window 配置
    sw = cfg["sliding_window"]
    tag = args.tag or f"{args.mode}_{'retrain' if args.retrain else 'evalonly'}"
    out_path = os.path.join(BASE, args.out_dir, f"scenario_matrix_{tag}.csv")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)

    rows = []
    for sv in settings:
        for seed in seeds:
            mm = scenario_mask(data, args.mode,
                               rate=float(sv) if args.mode == "random_point" else None,
                               block_hours=float(sv) if args.mode == "continuous_block" else None,
                               seed=seed)
            if args.retrain:
                _tag = f"{args.mode}_{sv}_seed{seed}"
                model, ckpt_path, best_val, secs = train_one(
                    data, mm, cfg, _tag, seed, epochs, args.rpv_mix,
                    os.path.join(BASE, "checkpoints", "scenarios"), device)
                print(f"[train] {args.mode} {sv} seed={seed}: val_miss_mse={best_val:.4f} "
                      f"({secs:.0f}s) -> {ckpt_path}")
            else:
                ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
                model = build_model(ckpt["cfg"], N)
                model.load_state_dict(ckpt["model"]); model.to(device)
                secs = 0.0
            m, _ = evaluate_mask(data, model, mm, cfg, device)
            n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
            rows.append({
                "mode": args.mode, "setting": float(sv), "seed": seed,
                "MAE": round(m["MAE"], 4), "RMSE": round(m["RMSE"], 4),
                "R2": round(m["R2"], 4),
                "night_violation": round(m["night_violation"], 5),
                "over_capacity": round(m["over_capacity"], 5),
                "rate_violation": round(m["rate_violation"], 5),
                "params_k": round(n_params / 1e3, 1),
                "train_sec": round(secs, 1),
            })
            print(f"[eval ] {args.mode} {sv} seed={seed}: R2={rows[-1]['R2']:.4f} "
                  f"MAE={rows[-1]['MAE']:.4f} RMSE={rows[-1]['RMSE']:.4f}")

    with open(out_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    print(f"[done] -> {out_path}  ({len(rows)} 行)")
    # 汇总：按档位取均值
    import collections
    grp = collections.defaultdict(list)
    for r in rows:
        grp[(r["mode"], r["setting"])].append(r)
    print("=" * 70)
    print("按档位均值汇总：setting | R2 | MAE | RMSE | night | over_cap")
    for (md, sv), rs in sorted(grp.items()):
        print(f"  {md} {sv:>5} | {np.mean([r['R2'] for r in rs]):.4f} | "
              f"{np.mean([r['MAE'] for r in rs]):.4f} | {np.mean([r['RMSE'] for r in rs]):.4f} | "
              f"{np.mean([r['night_violation'] for r in rs]):.5f} | "
              f"{np.mean([r['over_capacity'] for r in rs]):.5f}")


if __name__ == "__main__":
    main()
