# 20260925_refiner-artic-rootdct_original_s1

由 scripts/reorganize_workspace.py 于 2026-11-30 迁移时生成，可手动补充。

| 项 | 值 |
|---|---|
| 项目线 | NTU2P |
| 实验组 | ntu2p-root-inter |
| 配置 | refiner-artic-rootdct |
| 划分/数据集 | original |
| 种子 | 1 |
| 旧路径 | `save/forecasting/ntu120_label/ntu2p_residual_refiner_xyz_artic_rootdct_s2_5_dct1_root01_s1_10000`<br>`results/forecasting/ntu120_label/ntu2p_v2_final_gh/rootdct_eval/rootdct_s1_test.json`<br>`results/forecasting/ntu120_label/ntu2p_v2_final_gh/rootdct_eval/rootdct_s1_test.log`<br>`results/forecasting/ntu120_label/ntu2p_v2_final_gh/rootdct_eval/rootdct_s1_val.json`<br>`results/forecasting/ntu120_label/ntu2p_v2_final_gh/rootdct_eval/rootdct_s1_val.log`<br>`results/forecasting/ntu120_label/ntu2p_weekly_20261012/eval/rootdct_s1_test.json` 等 |

## 目录

- `train/`：训练脚本的 `--save_dir` 原样内容。权重：无（已清理）。
- `eval/`：本 run 的评价结果（6 项），子目录名来自旧评价目录。

## 备注

- json checkpoint 字段 → save/forecasting/ntu120_label/ntu2p_residual_refiner_xyz_artic_rootdct_s2_5_dct1_root01_s1_10000
- 文件名前缀与同目录评价 json 一致 → save/forecasting/ntu120_label/ntu2p_residual_refiner_xyz_artic_rootdct_s2_5_dct1_root01_s1_10000
- 配置 s2_5_dct1_root01（摆动恢复 Stage 2 第 5 组）；仅剩 opt*.pt 10 个（0.57 GB，无 model 权重，无法恢复模型）；save 目录内含评价 json

## 相关文档

- （未找到直接引用）
