# 20260822_single-person-baseline_original_s0

由 scripts/reorganize_workspace.py 于 2026-11-30 迁移时生成，可手动补充。

| 项 | 值 |
|---|---|
| 项目线 | NTU2P |
| 实验组 | ntu2p-single-person-baseline |
| 配置 | single-person-baseline |
| 划分/数据集 | original |
| 种子 | 0 |
| 旧路径 | `save/forecasting/ntu120_label/ntu2p_independent_single_person_o10_p50_cuda_retrain_s0_5000` |

## 目录

- `train/`：训练脚本的 `--save_dir` 原样内容。权重：无（已清理）。

## 备注

- 原协议 v2/refiner 的 --baseline_checkpoint（权重已删，NTU2PForecast 有副本）；仅剩 opt*.pt 5 个（0.23 GB，无 model 权重，无法恢复模型）；save 目录内含评价 json

## 相关文档

- `docs/ai/context/20261012-104848-ntu2p-weekly-report-vs-baseline-result.md`
- `docs/ai/context/20260926-105152-ntu2p-subject-holdout-val-plan.md`
- `docs/ai/context/20260924-113322-ntu2p-final-10k-3seed-test-eval-plan.md`
- `docs/ai/context/20260902-145142-ntu2p-articulation-recovery-training-plan.md`
- `docs/ai/context/20260822-214340-ntu2p-baseline-residual-refinement-training-result.md`
