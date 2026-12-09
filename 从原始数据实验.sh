#!/usr/bin/env bash
# 从原始数据做实验：原始逐日 Excel → 建模集（解析+清洗）→ 训练 → 评估
# 用途：不复用随包权重，完全从原始数据训练自己的模型
# 用法：bash 从原始数据实验.sh          （全链路）
#       bash 从原始数据实验.sh --skip-build  （跳过 25 分钟解析，直接训练已有的重建数据）
# 耗时：解析约 25 分钟（11 552 个 Excel）；训练约 3—5 分钟（GPU）/ 30—60 分钟（CPU）；评估约 1 分钟
# 关键口径：只有约 15 座站有实测辐照，其余站用 ERA5 逐时短波辐射（era5_badong_shortwave.csv）补缺，
#          与论文训练数据同一口径（--irr-fill era5）；筛站 --min-days 55、--day-gap-limit 60 才能得到 49 站 × 4 200 时刻。
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT"

if [ -z "${PY:-}" ]; then
  PY="$(command -v python3 || command -v python)" || { echo "[err] 未找到 python3，可用 PY=/path/to/python3 bash $0 指定" >&2; exit 1; }
fi

# ---- 还原包结构（源码使用 models.xxx / losses.xxx 包路径导入）----
if [ ! -d models ]; then
  echo "[step] 还原 Python 包结构"
  mkdir -p models losses utils data configs checkpoints logs results report_figs figures
  mv lightweight_pc_dae.py layers.py cb_dae.py baselines.py                          models/
  mv physics_loss.py                                                                losses/
  mv metrics.py seed.py visualize.py                                                utils/
  mv bacong_dataset.py build_dataset_csv.py missing_simulator.py synthetic_dataset.py data/
  mv clean_s2.yaml                                                                  configs/
  mv ./*.pt                                                                         checkpoints/
  mv bacong_pv_clean_s2.csv bacong_pv_clean_s2_clean_stats.json                      data/
  cp era5_badong_shortwave.csv                                                      data/
  cp ablation_newcfg.json ablation_eval.json fair_capacity.json form3.json k_sweep_seeds.json   logs/
  cp baseline_compare_bacong.csv baseline_window_only.csv scenario_matrix_*.csv      results/
else
  echo "[step] 包结构已存在"
fi

# ---- 1. 解析原始 Excel ----
if [ "${1:-}" != "--skip-build" ]; then
  echo
  echo "[1/4] 解析 11 552 个原始 Excel（约 25 分钟）"
  echo "      筛站口径：有效天数 >= 55（论文 49 站）；整日缺失容忍 60 天，才能补满 4 200 个公共时刻"
  echo "      辐照口径：--irr-fill era5（缺辐照站用 ERA5 逐时短波辐射补，与论文数据一致）"
  "$PY" data/build_dataset_csv.py --badong-root "$ROOT/巴东原始逐日记录" \
                                  --out-dir data --only badong --min-days 55 --day-gap-limit 60 \
                                  --irr-fill era5
fi

# ---- 2. 清洗（s2 档：六条规则）----
echo
echo "[2/4] 清洗（s2 档：孤立归零 / 站间不一致 / 超容量 / 爬坡 / 平滑）"
"$PY" clean_csv.py --input data/bacong_pv.csv --output data/bacong_pv_fromraw_clean.csv \
                   --dev-thr 0.5 --min-abs-pu 0.15 --rate-lim-pu 0.5 \
                   --smooth-win 5 --smooth-alpha 0.3
echo "      -> data/bacong_pv_fromraw_clean.csv（随包的论文建模数据 data/bacong_pv_clean_s2.csv 保持不动）"

# ---- 3. 生成本次实验的训练配置（指向重建数据，权重单独命名）----
echo
echo "[3/4] 训练（窗口 96、步长 12、潜维 32、800 轮）"
"$PY" - <<'PYEOF'
import io, os, yaml, torch
cfg = yaml.safe_load(io.open("configs/clean_s2.yaml", encoding="utf-8"))
cfg["data"]["bacong"]["csv_path"] = "data/bacong_pv_fromraw_clean.csv"
cfg["train"]["ckpt_path"] = "checkpoints/fromraw_best.pt"
if not torch.cuda.is_available():
    cfg["device"] = "cpu"
yaml.safe_dump(cfg, io.open("configs/fromraw.yaml", "w", encoding="utf-8"),
               allow_unicode=True, sort_keys=False)
print("      -> configs/fromraw.yaml（device=%s）" % cfg["device"])
PYEOF
"$PY" train.py --config configs/fromraw.yaml

# ---- 4. 评估 ----
echo
echo "[4/4] 评估（16 参考站 / 33 目标站，RPV 外推模式）"
"$PY" evaluate.py --ckpt checkpoints/fromraw_best.pt --rpv-mode --rpv-n 16

echo
echo "完成。本次实验权重：checkpoints/fromraw_best.pt；结果与论文表 3 口径一致（R2 / MAE / RMSE）。"
