# 20260926_single-person-baseline_subjval_s0

由 scripts/reorganize_workspace.py 于 2026-11-30 迁移时生成，可手动补充。

| 项 | 值 |
|---|---|
| 项目线 | NTU2P |
| 实验组 | ntu2p-single-person-baseline |
| 配置 | single-person-baseline |
| 划分/数据集 | subjval |
| 种子 | 0 |
| 旧路径 | `save/forecasting/ntu120_label/ntu2p_independent_single_person_o10_p50_subjval_s0_5000` |

## 目录

- `train/`：训练脚本的 `--save_dir` 原样内容。权重：无（已清理）。

## 备注

- H-val 协议的 --baseline_checkpoint（权重已删，NTU2PForecast 有副本）；仅剩 opt*.pt 6 个（0.27 GB，无 model 权重，无法恢复模型）；save 目录内含评价 json

## 相关文档

- `docs/ai/context/20260926-162912-ntu2p-subject-holdout-val-result.md`
- `docs/ai/context/20260926-130308-ntu2p-trackb-implementation-result.md`
