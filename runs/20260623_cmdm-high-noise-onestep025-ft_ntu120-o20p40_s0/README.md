# 20260623_cmdm-high-noise-onestep025-ft_ntu120-o20p40_s0

由 scripts/reorganize_workspace.py 于 2026-11-30 迁移时生成，可手动补充。

| 项 | 值 |
|---|---|
| 项目线 | CMDM |
| 实验组 | cmdm-phase6d-highnoise-ft |
| 配置 | cmdm-high-noise-onestep025-ft |
| 划分/数据集 | ntu120-o20p40 |
| 种子 | 0 |
| 旧路径 | `save/forecasting/ntu120_label/phase6d_high_noise_onestep025_ft_h256_l4_s0_5600`<br>`results/forecasting/ntu120_label/phase6d_ft5600_p025_distance_ddim50_256`<br>`results/forecasting/ntu120_label/phase6d_ft5600_p025_distance_one_step_t999_full_test` |

## 目录

- `train/`：训练脚本的 `--save_dir` 原样内容。权重：无（已清理）。
- `eval/`：本 run 的评价结果（2 项），子目录名来自旧评价目录。

## 备注

- 目录内 json checkpoint 字段全部指向 save/forecasting/ntu120_label/phase6d_high_noise_onestep025_ft_h256_l4_s0_5600
- 高噪声/一步微调（名字里的步数是结束步）

## 相关文档

- `docs/ai/context/20260623-111818-forecasting-cmdm-high-noise-finetune-monitor-result.md`
