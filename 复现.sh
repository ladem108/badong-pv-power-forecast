#!/usr/bin/env bash
# 一键复现：还原包结构 → （可选）从原始记录重建建模集 → 主结果 → 消融 → 逐站报告 → 图件
# 用法：bash 复现.sh            使用包内成品数据，直接复现论文指标
#       bash 复现.sh --rebuild  先由原始逐日记录重建一份建模集，用于核对数据处理流程
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT"
if [ -z "${PY:-}" ]; then
  PY="$(command -v python3 || command -v python)" || { echo "[err] 未找到 python3" >&2; exit 1; }
fi
REBUILD=0
[ "${1:-}" = "--rebuild" ] && REBUILD=1

if [ ! -d models ]; then
  echo "[step] 还原 Python 包结构"
  mkdir -p models losses utils data configs checkpoints logs results report_figs figures
  mv lightweight_pc_dae.py layers.py cb_dae.py baselines.py                            models/
  mv physics_loss.py                                                                   losses/
  mv metrics.py seed.py visualize.py                                                    utils/
  mv bacong_dataset.py build_dataset_csv.py missing_simulator.py synthetic_dataset.py   data/
  mv clean_s2.yaml                                                                     configs/
  mv ./*.pt                                                                            checkpoints/
  mv bacong_pv_clean_s2.csv bacong_pv_clean_s2_clean_stats.json                        data/
  cp era5_badong_shortwave.csv                                                      data/
  cp ablation_newcfg.json ablation_eval.json fair_capacity.json form3.json k_sweep_seeds.json  logs/
  cp baseline_compare_bacong.csv baseline_window_only.csv scenario_matrix_*.csv          results/
else
  echo "[step] 包结构已存在"
fi

if [ "$REBUILD" = "1" ]; then
  echo
  echo "[step] 从原始逐日记录重建建模集（11 552 个 Excel，约 25 分钟）"
  # 论文 49 站口径：min-days 55（默认 40 会得到 54 站）；day-gap-limit 60 才能补满 4200 时刻
  "$PY" data/build_dataset_csv.py --badong-root "$ROOT/巴东原始逐日记录" \
                                  --out-dir data --only badong --min-days 55 --day-gap-limit 60 \
                                  --irr-fill era5
  # s2 档清洗参数必须显式给出
  "$PY" clean_csv.py --input data/bacong_pv.csv --output data/bacong_pv_rebuild_clean.csv \
                     --dev-thr 0.5 --min-abs-pu 0.15 --rate-lim-pu 0.5 \
                     --smooth-win 5 --smooth-alpha 0.3
  echo "[note] 重建结果写入 data/bacong_pv_rebuild_clean.csv，仅用于核对处理流程；"
  echo "       下游评估仍使用与权重配套的 data/bacong_pv_clean_s2.csv。"
fi

echo
echo "======== 表 3 / 6.1 主结果（16 参考站 / 33 目标站）========"
"$PY" evaluate.py --ckpt checkpoints/clean_s2_best.pt --rpv-mode --rpv-n 16 2>&1 | tail -12

echo
echo "======== 表 5 消融（四形态 × 三种子，权重存在则跳过训练）========"
"$PY" run_ablation_newcfg.py 2>&1 | grep -E "^\[agg\]|^\[json\]" || true

echo
echo "======== 逐站 MAPE / wMAPE40 / MAE ========"
"$PY" badong_eval_report.py --ckpt checkpoints/clean_s2_best.pt --rpv-n 16 \
      --out export_eval_data_clean_s2.npz 2>&1 | grep -E "Overall|saved" || true

echo
echo "======== 图件========"
"$PY" make_report_figs.py 2>&1 | tail -4 || echo "[warn] make_report_figs 缺少 results 内容则跳过"
"$PY" make_badong_figs.py 2>&1 | tail -3 || echo "[warn] make_badong_figs 跳过"

echo
echo "完成。基准值："
echo "  evaluate(clean_s2_best, rpv16): R2 0.8889 / MAE 8.5180 / RMSE 12.5455"
echo "  ablation_newcfg.json pc: R2 0.8958±0.0044 / MAE 8.163 / RMSE 12.149 / params 144.3k"
echo
echo "要用原始数据自己训练模型，运行：bash 从原始数据实验.sh（解析 25 分钟 + 训练 + 评估）"
