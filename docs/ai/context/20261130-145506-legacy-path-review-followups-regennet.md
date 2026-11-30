# 旧路径解析：PR #44 审查遗留问题的修复（ReGenNet）

接 `20261130-140006-workspace-reorganization-review-round2-fixes-regennet.md`。PR #44 的第三轮本机审查结论为通过，但仍列出 4 个主要问题和 3 个次要问题。它们只在重跑已停止的研究线时才会出现。用户 2026-11-30 要求修复，结果如下。

## 修复

1. **兜底命名的种子取错。**
   - 问题：旧名里可能带 `s2_5`、`s1_6` 这类配置代号，正则改为贪婪匹配后取最后一个 `_s<种子>`。
   - 效果：`..._final_s2_5_dct1_root01_s3_10000` 解析为种子 3、`-10k` 后缀。
2. **`summarize_ntu2p_weekly_vs_baseline` 列举分散目录。**
   - 问题：它直接 `os.listdir` 旧评价目录。
   - 修复：改用 `legacy_listdir`，读文件改用 `legacy_join`。
   - 效果：历史命令能读回 6 个里程碑，共 16 个评价文件。
3. **v2_screen 汇总时漏掉迁移后新训的配置。**
   - 原因：这些 run 落在 `runs/` 下，不在映射表里，用旧名列举不出来。
   - 修复：汇总前先读上一次同步数的汇总表，补上其中的配置。
4. **articulation 驱动用空表覆盖历史汇总。**
   - 原因：权重已删，重跑（包括 `--dry_run`）评不出结果。这个问题在迁移前就存在。
   - 修复：`_write_summary` 发现新表行数少于已有 summary.json 时不写，stage2/3、final_10k、lr_ema、root_inter 都经它写汇总；`_write_final` 遇到空表不写。
   - 验证：对 stage1 的 55 行历史汇总调用空表写入，文件哈希不变。
5. **次要问题。**
   - `merge_ntu2p_pred_arrays --input 名称=路径` 与 `ntu2p_error_vs_horizon --checkpoint 名称=路径`：拆出路径后再解析。
   - `check_phase6_formal_outputs`：比较路径改用 `same_path`。
   - InterHuman 的 aggregate manifest：其中的 `run_dir`、`metrics_path`、`checkpoint` 先解析再用。
   - 归一化器加载：拼出 `normalizer.pt` 后再解析。

## 验证

- 前两轮的功能检查 34/34、驱动路径检查 34/34 仍然通过。
- 本次各项在进程内逐一验证：weekly 读取、stage1 空表不覆盖、v2_screen 能读到上次汇总（20 行）、phase6 的 `same_path`。
- 全程未重建 `save/`、`results/`。
