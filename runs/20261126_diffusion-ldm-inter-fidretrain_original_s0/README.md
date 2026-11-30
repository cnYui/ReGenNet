# 20261126_diffusion-ldm-inter-fidretrain_original_s0

由 scripts/reorganize_workspace.py 于 2026-11-30 迁移时生成，可手动补充。

| 项 | 值 |
|---|---|
| 项目线 | NTU2P |
| 实验组 | ntu2p-regennet-diffusion |
| 配置 | diffusion-ldm-inter-fidretrain |
| 划分/数据集 | original |
| 种子 | 0 |
| 旧路径 | `save/forecasting/ntu120_label/ntu2p_diffusion_o10_p50_ldm_inter_fidretrain_s0_5000`<br>`results/forecasting/ntu120_label/ntu2p_diffusion_o10_p50_ldm_inter_fidretrain_s0_5000_test_step4000_ddim50` |

## 目录

- `train/`：训练脚本的 `--save_dir` 原样内容。权重：`model000001000.pt`、`model000002000.pt`、`model000003000.pt`、`model000004000.pt`、`model000005000.pt`、`opt000001000.pt`、`opt000002000.pt`、`opt000003000.pt`。
- `eval/`：本 run 的评价结果（1 项），子目录名来自旧评价目录。

## 备注

- 2026-11-26 为 NTU2PForecast FID 方法 1 重训；model*.pt 5 个（其中 ema/ 0 个）
- 目录名以 run 名开头

## 相关文档

- （未找到直接引用）
