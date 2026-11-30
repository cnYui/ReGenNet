# 20261014_graphdiff-C4_subjval_s0

由 scripts/reorganize_workspace.py 于 2026-11-30 迁移时生成，可手动补充。

| 项 | 值 |
|---|---|
| 项目线 | NTU2P |
| 实验组 | ntu2p-graphdiff |
| 配置 | graphdiff-C4 |
| 划分/数据集 | subjval |
| 种子 | 0 |
| 旧路径 | `save/forecasting/ntu120_label/ntu2p_graphdiff_subjval_C4_s0_5000`<br>`results/forecasting/ntu120_label/ntu2p_graphdiff/subjval/screen5000/C4_s0.log`<br>`results/forecasting/ntu120_label/ntu2p_graphdiff/subjval/screen5000/C4_s0_val.json`<br>`results/forecasting/ntu120_label/ntu2p_graphdiff/subjval/screen5000/C4_s0_val_arrays.pt`<br>`results/forecasting/ntu120_label/ntu2p_graphdiff/subjval/screen5000/sampling_C4.json`<br>`results/forecasting/ntu120_label/ntu2p_graphdiff/subjval/screen5000/sampling_C4_arrays.pt` |

## 目录

- `train/`：训练脚本的 `--save_dir` 原样内容。权重：`ema/model000005000.pt`、`model000005000.pt`。
- `eval/`：本 run 的评价结果（5 项），子目录名来自旧评价目录。

## 备注

- json checkpoint 字段 → save/forecasting/ntu120_label/ntu2p_graphdiff_subjval_C4_s0_5000
- model*.pt 2 个（其中 ema/ 1 个）
- 文件名前缀与同目录评价 json 一致 → save/forecasting/ntu120_label/ntu2p_graphdiff_subjval_C4_s0_5000

## 相关文档

- `docs/ai/context/20261014-153106-ntu2p-contact-graph-diffusion-final-result.md`
- `docs/ai/context/20261014-134229-ntu2p-frozen-graphdiff-screening-and-sampling-result.md`
