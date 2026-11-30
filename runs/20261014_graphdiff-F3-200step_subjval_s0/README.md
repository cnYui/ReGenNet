# 20261014_graphdiff-F3-200step_subjval_s0

由 scripts/reorganize_workspace.py 于 2026-11-30 迁移时生成，可手动补充。

| 项 | 值 |
|---|---|
| 项目线 | NTU2P |
| 实验组 | ntu2p-graphdiff |
| 配置 | graphdiff-F3-200step |
| 划分/数据集 | subjval |
| 种子 | 0 |
| 旧路径 | `save/forecasting/ntu120_label/ntu2p_graphdiff_subjval_F3_s0_200`<br>`results/forecasting/ntu120_label/ntu2p_graphdiff/subjval/finetune_smoke200` |

## 目录

- `train/`：训练脚本的 `--save_dir` 原样内容。权重：`ema/model000000200.pt`、`model000000200.pt`。
- `eval/`：本 run 的评价结果（1 项），子目录名来自旧评价目录。

## 备注

- model*.pt 2 个（其中 ema/ 1 个）；同名冲突，名字加步数
- 目录内 json checkpoint 字段全部指向 save/forecasting/ntu120_label/ntu2p_graphdiff_subjval_F3_s0_200

## 相关文档

- `docs/ai/context/20261014-134928-ntu2p-finetune-sampling-reference-guard-plan.md`
- `docs/ai/context/20261014-134222-ntu2p-end-to-end-graphdiff-implementation-and-cpu-check-result.md`
