# 20260623_xyz-transformer-h256-l3_ntu120-o20p40_s0

由 scripts/reorganize_workspace.py 于 2026-11-30 迁移时生成，可手动补充。

| 项 | 值 |
|---|---|
| 项目线 | NTU旧协议 |
| 实验组 | ntu-xyz-transformer |
| 配置 | xyz-transformer-h256-l3 |
| 划分/数据集 | ntu120-o20p40 |
| 种子 | 0 |
| 旧路径 | `save/forecasting/ntu120_label/xyz_transformer_len60_o20_p40_h256_l3_s0_1000`<br>`results/forecasting/ntu120_label/xyz_loss_baseline_new_metrics_s0`<br>`results/forecasting/ntu120_label/xyz_loss_stageC_eval_s0/baseline`<br>`results/forecasting/ntu120_label/xyz_transformer_1000_eval8`<br>`results/forecasting/ntu120_label/xyz_transformer_1000_tricolor_2p_videos`<br>`results/forecasting/ntu120_label/xyz_transformer_1000_tricolor_2p_videos_zflip` |

## 目录

- `train/`：训练脚本的 `--save_dir` 原样内容。权重：无（已清理）。
- `eval/`：本 run 的评价结果（5 项），子目录名来自旧评价目录。

## 备注

- 目录内 json checkpoint 字段全部指向 save/forecasting/ntu120_label/xyz_transformer_len60_o20_p40_h256_l3_s0_1000

## 相关文档

- `docs/ai/context/20260822-100457-agents-content-archive.md`
- `docs/ai/context/20260709-151151-ntu-xyz-six-angle-abcd-training-result.md`
- `docs/ai/context/20260623-142819-ntu-two-person-xyz-video-z-axis-flip-render-result.md`
- `docs/ai/context/20260623-142650-ntu-two-person-xyz-video-z-axis-flip-render-plan.md`
- `docs/ai/context/20260623-142403-ntu-two-person-xyz-gpu-training-video-result.md`
