# 20260925_v2-A6-F-A5f0.05-A4-GH0.5_original_s0

由 scripts/reorganize_workspace.py 于 2026-11-30 迁移时生成，可手动补充。

| 项 | 值 |
|---|---|
| 项目线 | NTU2P |
| 实验组 | ntu2p-v2-screen |
| 配置 | v2-A6-F-A5f0.05-A4-GH0.5 |
| 划分/数据集 | original |
| 种子 | 0 |
| 旧路径 | `save/forecasting/ntu120_label/ntu2p_v2_A6-F-A5f0.05-A4-GH0.5_s0_10000`<br>`results/forecasting/ntu120_label/ntu2p_weekly_20261012/eval/gh_s0_test.json`<br>`results/forecasting/ntu120_label/ntu2p_weekly_20261012/eval/gh_s0_test.log` |

## 目录

- `train/`：训练脚本的 `--save_dir` 原样内容。权重：`ema/test_arrays_000010000.pt`、`ema/val_arrays_000010000.pt`。
- `eval/`：本 run 的评价结果（2 项），子目录名来自旧评价目录。

## 备注

- json checkpoint 字段 → save/forecasting/ntu120_label/ntu2p_v2_A6-F-A5f0.05-A4-GH0.5_s0_10000
- 仅剩 opt*.pt 10 个（0.29 GB，无 model 权重，无法恢复模型）；save 目录内含评价数组 2 个；save 目录内含评价 json
- 文件名前缀与同目录评价 json 一致 → save/forecasting/ntu120_label/ntu2p_v2_A6-F-A5f0.05-A4-GH0.5_s0_10000

## 相关文档

- `docs/ai/context/20260926-005610-ntu2p-v2-final-result.md`
