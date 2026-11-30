# 20260822_refiner-inter0.01_original_s0

由 scripts/reorganize_workspace.py 于 2026-11-30 迁移时生成，可手动补充。

| 项 | 值 |
|---|---|
| 项目线 | NTU2P |
| 实验组 | ntu2p-residual-inter-ablation |
| 配置 | refiner-inter0.01 |
| 划分/数据集 | original |
| 种子 | 0 |
| 旧路径 | `save/forecasting/ntu120_label/ntu2p_residual_refiner_xyz_inter001_s0_5000`<br>`results/forecasting/ntu120_label/ntu2p_residual_refiner_xyz_inter001_s0_5000`<br>`results/forecasting/ntu120_label/ntu2p_residual_refiner_xyz_inter001_s0_5000_articulation_analysis.json`<br>`results/forecasting/ntu120_label/ntu2p_residual_refiner_xyz_inter001_s0_5000_visualization`<br>`results/forecasting/ntu120_label/ntu2p_residual_refiner_xyz_inter001_s0_5000_visualization_random`<br>`results/forecasting/ntu120_label/ntu2p_weekly_20261012/eval/refiner_first_s0_test.json` 等 |

## 目录

- `train/`：训练脚本的 `--save_dir` 原样内容。权重：无（已清理）。
- `eval/`：本 run 的评价结果（6 项），子目录名来自旧评价目录。

## 备注

- json checkpoint 字段 → save/forecasting/ntu120_label/ntu2p_residual_refiner_xyz_inter001_s0_5000
- 仅剩 opt*.pt 5 个（0.28 GB，无 model 权重，无法恢复模型）；save 目录内含评价 json
- 文件名前缀与同目录评价 json 一致 → save/forecasting/ntu120_label/ntu2p_residual_refiner_xyz_inter001_s0_5000
- 目录名以 run 名开头

## 相关文档

- `docs/ai/context/20261012-104848-ntu2p-weekly-report-vs-baseline-result.md`
- `docs/ai/context/20260924-130524-ntu2p-final-10k-3seed-test-result.md`
- `docs/ai/context/20260924-113322-ntu2p-final-10k-3seed-test-eval-plan.md`
- `docs/ai/context/20260902-150402-ntu2p-articulation-recovery-stage0-result.md`
- `docs/ai/context/20260902-145142-ntu2p-articulation-recovery-training-plan.md`
- `docs/ai/context/20260902-145142-ntu2p-articulation-recovery-design.md`
