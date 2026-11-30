# 20261014_graphdiff-smoke_subjval_s0

由 scripts/reorganize_workspace.py 于 2026-11-30 迁移时生成，可手动补充。

| 项 | 值 |
|---|---|
| 项目线 | NTU2P |
| 实验组 | ntu2p-graphdiff |
| 配置 | graphdiff-smoke |
| 划分/数据集 | subjval |
| 种子 | 0 |
| 旧路径 | `save/forecasting/ntu120_label/ntu2p_graphdiff_smoke_20261014`<br>`results/forecasting/ntu120_label/ntu2p_graphdiff/review_sampling_20261014-115216.json`<br>`results/forecasting/ntu120_label/ntu2p_graphdiff/review_sampling_20261014-115216_point.json`<br>`results/forecasting/ntu120_label/ntu2p_graphdiff/sampling_smoke.json`<br>`results/forecasting/ntu120_label/ntu2p_graphdiff/smoke_arrays.pt`<br>`results/forecasting/ntu120_label/ntu2p_graphdiff/smoke_eval.json` |

## 目录

- `train/`：训练脚本的 `--save_dir` 原样内容。权重：`ema/model000000100.pt`、`model000000100.pt`。
- `eval/`：本 run 的评价结果（5 项），子目录名来自旧评价目录。

## 备注

- json checkpoint 字段 → save/forecasting/ntu120_label/ntu2p_graphdiff_smoke_20261014
- 名字带日期后缀；model*.pt 2 个（其中 ema/ 1 个）
- 文件名前缀与同目录评价 json 一致 → save/forecasting/ntu120_label/ntu2p_graphdiff_smoke_20261014

## 相关文档

- `docs/ai/context/20261014-115547-ntu2p-graphdiff-evaluation-review-fixes-result.md`
- `docs/ai/context/20261014-114717-ntu2p-graphdiff-da-checkpoint2-and-evaluation-amendment-plan.md`
