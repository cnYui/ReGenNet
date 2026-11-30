# 目录整理：本机审查阻断项的修复（ReGenNet）

接 `20261130-102909-workspace-reorganization-result-regennet.md`。`ship_pr.py` 的本机审查对提交 00f0d25 给出 5 个阻断、3 个主要、1 个次要问题，全部属实。本次逐项修复后重新提交。

## 问题与修复

1. **旧父目录先解析再拼接，会落到虚假目录。**
   - 原因：`SAVE_ROOT = resolve_legacy("save/forecasting/ntu120_label")` 走兜底，得到 `runs/<今天>_ntu120-label_legacy_s0/train`，之后拼出的 run 路径都不再经过映射表。
   - 修复：`resolve_legacy` 改为从映射表推出每个旧祖先目录的新位置：
     - 整体平移到同一处的目录，解析到该处。
     - 内容分散到多处的非根目录，解析到多数内容所在处，目录下的新文件也放到那里。
     - 根层（`save/`、`results/` 及其 `forecasting/<数据集>`）不能整体解析，直接报 `LegacyAmbiguousError`。
   - 驱动改为先拼出完整旧路径再解析：`legacy_join`、`LegacyPath(根) / 名称`；列举旧 run 用 `legacy_listdir`。涉及 articulation stage1/2/3、final_10k、v2_screen、trackb、xyz_loss_search。
   - trackb 的折、残差库、评价与汇总分别迁到了 `data/`、`runs/`、`experiments/`，因此改成逐个文件解析。
2. **映射表外的兜底命名违反规范，且跨午夜不稳定。**
   - 修复：命名改为从旧 run 名解析出配置、划分（interhuman / subjval / original）和种子。旧名本来用步数区分版本，所以步数保留为区分后缀（如 `-5k`）。
   - 日期稳定性：同名 run 已存在（任意日期）时复用；否则取今天，并在进程内缓存，跨午夜也不会落到两个目录。
3. **存档里的旧路径会让一致性校验失败。**
   - 修复：最底层的加载函数统一解析旧路径，包括 manifest、xyz 缓存、残差库、检索库，以及 v2、graphdiff、jitflow、resdiff 的 checkpoint。
   - 路径比较改用 `same_path`：graphdiff 预登记范围、先验与评价的 manifest、bootstrap 库、驱动的复用校验。
4. **主线训练入口没有解析命令行参数。** 修复：`train_ntu2p_v2`、`train_ntu2p_jitflow`、`train_ntu2p_graphdiff` 和 `run_ntu2p_trackb` 已接入 `resolve_legacy_args`。
5. **参数解析之后才赋的默认目录会写回 `save/`、`results/`。** 修复：`eval_forecasting` 与 `eval_forecasting_xyz` 的这类默认值改为解析后再用。
6. **新增的导入放在了 `sys.path` 设置之前，或让原本可以直接运行的脚本依赖 PYTHONPATH。**
   - 修复：`check_ntu2p_graphdiff` 的导入挪到它自己的 `sys.path.insert` 之后。
   - 原本不导入任何仓库模块的 14 个脚本，在导入前加入仓库根目录，因此不设 PYTHONPATH 也能直接运行。
   - `visualize/joints2smpl/fit_seq.py` 原本就依赖仓库根目录（其 `src/smplify.py` 从 `visualize.` 导入），不改。
7. **`run_dir()` 遇到同名 run 直接复用，与"不得覆盖已有 run"冲突。** 修复：默认报错；续训或补评价传 `exist_ok=True`，训练新版本加区分后缀。AGENTS.md 同步。
8. **`check_ntu2p_resdiff` 的模板路径与两个 diag 脚本没有经过解析。** 修复：模板先填种子再解析；diag 脚本只剩 args.json 需要显式解析，其余由加载函数处理。

## 验证

- `utils/paths.py` 功能检查 29/29 通过，覆盖：
  - 映射、平移目录、分散目录、根目录报错、绝对路径。
  - 兜底命名，且解析时不建目录。
  - 在临时仓库副本里模拟跨午夜与隔天续跑。
  - `run_dir` 的报错与复用、参数解析、`same_path`、`LegacyPath`、`legacy_listdir`。
- 各驱动在进程内算出的路径 32/33 指向已迁移的 run、评价、折与残差库。唯一不存在的是测试里随手取的 jitflow 新标签目录，其解析位置正确。另外：
  - graphdiff 预登记范围不再被误判为冒烟。
  - 按旧路径能加载 manifest、缓存和残差库，残差库记录的 parent_manifest 与新默认值判为相同。
- 用 PYTHONPATH=. 对 80 个入口跑 `--help`，79 个正常。`render/crendermotion.py` 的相对导入失败是原有问题。
- `check_repo_conventions.py --base fork/main`（含 ruff）通过；运行全程未重建 `save/`、`results/`。

## 仍然存在的限制

- 2026-11-27 删除的模型权重不会因路径解析而恢复。依赖这些权重的旧驱动会照原逻辑重训，写进对应的已迁 run 目录。
- 非根的分散目录被整体解析时，指向多数内容所在处。其中迁到别处的单个文件，只有按完整旧路径解析才找得到。
