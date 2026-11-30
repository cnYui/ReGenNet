# 20261018_jitflow-J4N-tmix-5k_subjval_s0

由 scripts/reorganize_workspace.py 于 2026-11-30 迁移时生成，可手动补充。

| 项 | 值 |
|---|---|
| 项目线 | NTU2P |
| 实验组 | ntu2p-jitflow |
| 配置 | jitflow-J4N-tmix-5k |
| 划分/数据集 | subjval |
| 种子 | 0 |
| 旧路径 | `save/forecasting/ntu120_label/ntu2p_jitflow_subjval_J4N-tmix_s0_5000`<br>`results/forecasting/ntu120_label/ntu2p_jitflow/subjval/screen5000_tmix/J4N.log`<br>`results/forecasting/ntu120_label/ntu2p_jitflow/subjval/screen5000_tmix/J4N_endpoint.json`<br>`results/forecasting/ntu120_label/ntu2p_jitflow/subjval/screen5000_tmix/J4N_endpoint_arrays.pt`<br>`results/forecasting/ntu120_label/ntu2p_jitflow/subjval/screen5000_tmix/J4N_mean.json`<br>`results/forecasting/ntu120_label/ntu2p_jitflow/subjval/screen5000_tmix/J4N_median.json` 等 |

## 目录

- `train/`：训练脚本的 `--save_dir` 原样内容。权重：`ema/model000005000.pt`、`model000005000.pt`、`opt000005000.pt`。
- `eval/`：本 run 的评价结果（9 项），子目录名来自旧评价目录。

## 备注

- json checkpoint 字段 → save/forecasting/ntu120_label/ntu2p_jitflow_subjval_J4N-tmix_s0_5000
- model*.pt 2 个（其中 ema/ 1 个）；同名冲突，名字加步数
- 文件名前缀与同目录评价 json 一致 → save/forecasting/ntu120_label/ntu2p_jitflow_subjval_J4N-tmix_s0_5000

## 相关文档

- （未找到直接引用）
