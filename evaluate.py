"""评估入口: python evaluate.py --ckpt checkpoints/best.pt
可选 RPV 外推模式（虚拟采集）：--rpv-mode 只用 K 个 RPV 站数据推算全部站。
"""
from __future__ import annotations
import os, argparse, yaml
import numpy as np
import torch

from utils.metrics import mae, rmse, r2, physical_violation_rate
from utils.visualize import plot_pv_sample
from data.synthetic_dataset import build_synthetic_dataset
from data.bacong_dataset import load_bacong_dataset
from data.missing_simulator import make_missing_mask
from models.cb_dae import CBDenoisingAE
from models.lightweight_pc_dae import LightweightPhysicDAE
from sliding_window import sliding_window_impute


def make_rpv_missing(n_pv, rpv_n, rpv_ids, seed):
    """RPV 外推掩码：非 RPV 站全程缺失(True)，RPV 站全程已知(False)。"""
    T = None
    if rpv_ids is not None:
        rpv = np.asarray(rpv_ids, dtype=int)
        rpv = rpv[(rpv >= 0) & (rpv < n_pv)]
    else:
        rng = np.random.default_rng(seed)
        rpv = np.sort(rng.choice(n_pv, rpv_n, replace=False))
    return rpv


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="checkpoints/best.pt")
    ap.add_argument("--rpv-mode", action="store_true", help="RPV 外推模式：只给 RPV 站数据，推算全部站")
    ap.add_argument("--rpv-n", type=int, default=None, help="RPV 站数量（默认 = round(N*0.32)，论文 35/110≈0.32）")
    ap.add_argument("--rpv-ids", type=str, default=None, help="逗号分隔的 RPV 站索引，如 '0,3,7'")
    ap.add_argument("--rpv-seed", type=int, default=42)
    args = ap.parse_args()
    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    cfg = ckpt["cfg"]
    device = "cuda" if torch.cuda.is_available() else "cpu"

    if cfg["data"]["source"] == "synthetic":
        s = cfg["data"]["synthetic"]
        data = build_synthetic_dataset(
            n_pv=s["n_pv"], n_days=s["n_days"], freq_min=s["freq_min"],
            latitude=s["latitude"], capacity_range=tuple(s["capacity_range_kw"]),
            cloud_noise=s["cloud_noise"], seed=s["seed"])
    else:
        data = load_bacong_dataset(cfg["data"]["bacong"])

    T, N = data["power"].shape
    if args.rpv_mode:
        rpv_n = args.rpv_n or max(1, int(round(N * 0.32)))
        rpv_ids = [int(x) for x in args.rpv_ids.split(",")] if args.rpv_ids else None
        rpv = make_rpv_missing(N, rpv_n, rpv_ids, args.rpv_seed)
        mm = np.zeros((T, N), dtype=bool)
        mm[:, ~np.isin(np.arange(N), rpv)] = True   # 非 RPV 站全缺失
        print(f"[rpv] RPV 外推模式：K={len(rpv)} 个 RPV 站（{sorted(rpv.tolist())[:10]}{'...' if len(rpv)>10 else ''}），"
              f"其余 {N - len(rpv)} 站全部缺失待推算")
    else:
        mc = cfg["missing"]
        mm = make_missing_mask(T, N, mc["mode"], mc["random_point_rate"],
                               mc["block_lengths_min"], 15, mc["block_per_day"], seed=cfg["seed"] + 1)

    if cfg["model"]["type"] == "cb_dae":
        model = CBDenoisingAE(N, cfg["model"]["seq_len"], cfg["model"]["hidden_dim"], cfg["model"]["latent_dim"])
    else:
        model = LightweightPhysicDAE(N, cfg["model"]["seq_len"], cfg["model"]["hidden_dim"], cfg["model"]["latent_dim"])
    model.load_state_dict(ckpt["model"]); model.to(device)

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
    metrics = {"MAE": mae(imputed, true, mm), "RMSE": rmse(imputed, true, mm), "R2": r2(imputed, true, mm)}
    metrics.update(physical_violation_rate(imputed, true, data["night_mask"], data["capacity"],
                                           cfg["model"]["soft_rate_max_kw_per_step"]))

    print("=" * 40)
    mode = "RPV外推(虚拟采集)" if args.rpv_mode else "缺失补全"
    print(f"model: {cfg['model']['type']} | 模式: {mode}")
    for k, v in metrics.items():
        print(f"  {k:18s}: {v:.4f}")
    print("=" * 40)

    os.makedirs(cfg["output"]["fig_dir"], exist_ok=True)
    fname = "rpv_extrapolation_sample.png" if args.rpv_mode else "imputation_sample.png"
    title = f"{cfg['model']['type']} — RPV外推 vs true" if args.rpv_mode else f"{cfg['model']['type']} — imputed vs true"
    plot_pv_sample(true, imputed, mm,
                   os.path.join(cfg["output"]["fig_dir"], fname), title=title)
    print(f"[fig] -> {cfg['output']['fig_dir']}/{fname}")


if __name__ == "__main__":
    main()
