# 目录整理：本机审查第二轮的修复（ReGenNet）

接 `20261130-134713-workspace-reorganization-review-fixes-regennet.md`。第二轮审查（提交 fd842b4）给出 1 个阻断、3 个主要、2 个次要问题，全部属实，逐项修复如下。

## 决策：分散目录一律不能整体解析

第一轮让“内容分散到多处的非根旧目录”整体解析到多数内容所在处。但命令行参数在入口处就被整体解析了，之后的逐文件映射随之失效。例如 trackb 的 `--results_root` 被解析到 experiments/ 后，迁到 data/ 的折和残差库、迁到 runs/ 的评价都找不到了。

改为：
- 凡是内容迁到多个新位置的旧目录，不分根层与非根层，整体解析都报 `LegacyAmbiguousError`。
- `resolve_legacy_args` 遇到这类目录参数时保留旧写法，由使用处拼出完整旧路径后再解析。
- 映射表外的新文件仍可落位：非根分散目录下的新文件放进该目录对应的实验目录（因为多个 run 共用的旧目录下新增的多是跨 run 汇总）；没有实验目录时，放到多数内容所在处。

## 修复

1. **trackb（阻断）。**
   - `--results_root` 与 `--save_root` 现在保持旧写法；去掉了整体解析出来的 `Paths.dir`，折、残差库、评价、汇总与日志都逐个文件解析。
   - 复现审查场景：`--protocol subjval --stage summary` 下，folds.json、oof/insample 残差库、s0/s2 评价、diag、repro 与汇总都能找到。
2. **其它把分散目录当整体用的地方（主要）。**
   - v2_screen 的汇总目录、xyz_loss_search 的 `--result_root`、phase0 gate 的 `--save_dir`：改为逐个文件解析，不再建旧目录。
   - `analyze_ntu2p_graphdiff_results`：改用新增的 `legacy_glob`，在映射表与新位置里一起按模式找文件，能找回迁到各 run eval/ 的 4 个候选数组；manifest 比较改用 `same_path`。
   - `analyze_ntu2p_jitflow_results`：目录改用 `LegacyPath`。
   - `LegacyPath` 新增 `mkdir`、`exists`，可以直接用于分散目录：jitflow、graphdiff 驱动的 `out.mkdir()` 会在新文件落点建目录。
3. **旧驱动覆盖历史 run（主要）。**
   - 新增 `refuse_existing_run(save_dir)`：目录里已有 `args.json` 时拒绝训练。
   - 已接入 v2、jitflow、jitflow_grpo、resdiff、residual_refiner、independent_single_person 六个训练入口。其余训练入口原本已有 `--overwrite` 保护，graphdiff 原本已有同类检查。
   - 效果：旧驱动发现终点权重缺失时会尝试重训，现在会在训练脚本处报错，不再覆盖历史 args.json、日志与评价。
4. **README 的权重统计（主要）。**
   - 原因：`reorganize_workspace.py` 把 train/ 下所有 .pt 都算作权重，把评价数组也算了进去。
   - 改为只认 `model*.pt`。
   - 已改写 45 个 run README 的权重行，其中 26 个原先只列了评价数组，现在写“无（已清理）”。同步改写 runs/INDEX.md 的权重列，“有”从 57 行变为 31 行，与结果文档一致。README 只改这一行，其余内容不动。
5. **GRPO 名称（次要）。** 兜底命名支持 `_s<种子>_<步数>_<后缀>`，如 `..._s1_5000_grpo1500` → `...-5k-grpo1500_subjval_s1`。
6. **.gitignore（次要）。** `data/` 改为 `/data/`，不再误忽略 `data_loaders/humanml/data/` 下的新源码。

## 验证

- `utils/paths.py` 功能检查 34/34 通过，在第一轮基础上新增：
  - 分散目录整体解析报错。
  - 分散目录参数保持旧写法。
  - `legacy_glob` 与 GRPO 命名。
  - 拒绝重训历史 run。
  - `LegacyPath.exists`。
- 驱动路径检查 34/34 通过。
- 用 PYTHONPATH=. 对 80 个入口跑 `--help`：79 个正常，`render/crendermotion.py` 的相对导入失败是原有问题。
- `check_repo_conventions.py --base fork/main`（含 ruff）通过；全程未重建 `save/`、`results/`。
