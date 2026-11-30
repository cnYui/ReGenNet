# 20261019_jitflow-J4-RLA-tmix-grpo1500_subjval_s0

由 scripts/reorganize_workspace.py 于 2026-11-30 迁移时生成，可手动补充。

| 项 | 值 |
|---|---|
| 项目线 | NTU2P |
| 实验组 | ntu2p-jitflow |
| 配置 | jitflow-J4-RLA-tmix-grpo1500 |
| 划分/数据集 | subjval |
| 种子 | 0 |
| 旧路径 | `save/forecasting/ntu120_label/ntu2p_jitflow_subjval_J4-RLA-tmix_s0_5000_grpo1500`<br>`results/forecasting/ntu120_label/ntu2p_jitflow/subjval/screen5000_tmix/J4-RLA.log`<br>`results/forecasting/ntu120_label/ntu2p_jitflow/subjval/screen5000_tmix/J4-RLA_endpoint.json`<br>`results/forecasting/ntu120_label/ntu2p_jitflow/subjval/screen5000_tmix/J4-RLA_endpoint_arrays.pt`<br>`results/forecasting/ntu120_label/ntu2p_jitflow/subjval/screen5000_tmix/J4-RLA_invalid_unscaled_pg.log`<br>`results/forecasting/ntu120_label/ntu2p_jitflow/subjval/screen5000_tmix/J4-RLA_mean.json` 等 |

## 目录

- `train/`：训练脚本的 `--save_dir` 原样内容。权重：`ema/model000001500.pt`、`model000001500.pt`。
- `eval/`：本 run 的评价结果（10 项），子目录名来自旧评价目录。

## 备注

- GRPO 微调（底座 J4-tmix 5000）；model*.pt 2 个（其中 ema/ 1 个）
- json checkpoint 字段 → save/forecasting/ntu120_label/ntu2p_jitflow_subjval_J4-RLA-tmix_s0_5000_grpo1500
- 文件名前缀与同目录评价 json 一致 → save/forecasting/ntu120_label/ntu2p_jitflow_subjval_J4-RLA-tmix_s0_5000_grpo1500

## 相关文档

- （未找到直接引用）
