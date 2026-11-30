# 20260822_refiner-retrain_original_s0

由 scripts/reorganize_workspace.py 于 2026-11-30 迁移时生成，可手动补充。

| 项 | 值 |
|---|---|
| 项目线 | NTU2P |
| 实验组 | ntu2p-residual-refiner |
| 配置 | refiner-retrain |
| 划分/数据集 | original |
| 种子 | 0 |
| 旧路径 | `save/forecasting/ntu120_label/ntu2p_residual_refiner_xyz_retrain_s0_5000`<br>`results/forecasting/ntu120_label/ntu2p_residual_refiner_xyz_retrain_s0_5000` |

## 目录

- `train/`：训练脚本的 `--save_dir` 原样内容。权重：无（已清理）。
- `eval/`：本 run 的评价结果（1 项），子目录名来自旧评价目录。

## 备注

- 仅剩 opt*.pt 5 个（0.28 GB，无 model 权重，无法恢复模型）
- 目录名以 run 名开头

## 相关文档

- `docs/ai/context/20260822-222701-ntu2p-residual-inter-loss-ablation-result.md`
- `docs/ai/context/20260822-214340-ntu2p-baseline-residual-refinement-training-result.md`
