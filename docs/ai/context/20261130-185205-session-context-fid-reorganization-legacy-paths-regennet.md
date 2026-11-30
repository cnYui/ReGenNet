<!-- prune:keep -->

# 会话上下文：2026-11-26 ～ 11-30（FID 评估、两仓库目录整理与新规范、旧路径解析修复）

本会话的工作目录是 ReGenNet，FID 与研究代码在 NTU2PForecast（公开仓库 cnYui/NTU2PForecast），目录整理与路径修复两个仓库都做了。本文按时间记录用户原话、做了什么、结果、产物位置和待办；细节以文中各文档为准。NTU2PForecast 是公开仓库，导师称呼写作“导师”，导师原话一律转述。

## 1. 用户原话（按时间）

- 11-26
  1. “你看下slack老师的回信”
  2. “写 FID 方案”
  3. “开工，重训 1”
  4. “发给老师”
  5. “提交并开 PR”；随后在公开仓库隐私问题上选“改为转述后提交”。
  6. “先不合并”（PR #5）
- 11-30
  7. “你把你当前做的事全部总结一下，然后列举一下相关的代码仓库以及本地的项目情况。我要迁移这里的下文。”
  8. “当前项目的文件夹你看下应该如何进行整理，我需要是直观的，规范的文件夹，每一次的训练的全部内容都要存放在不同的文件夹中”
     - 追问后的回答：两个仓库都整理；历史产物全部按新规则迁移；先提交其它会话未提交的工作再迁移。
     - 11-27 ReGenNet model 权重被删：“是我有意删的”。只剩优化器状态的 opt*.pt：“迁移时删除”。xyz 缓存：留在 ReGenNet 的 `data/caches/`。
  9. “当前这一套项目目录的约束，你添加到CLAUDES.md中，之后模型训练的时候都要遵守这一套命名规则和项目文件管理规定”
  10. “提交并开 PR”
  11. “两个都修”（两个仓库剩下的旧路径解析问题）
  12. “你把当前上下文中做的都有的事情总结到docs/ai/context里面”（即本文）

## 2. FID 评估（11-26，NTU2PForecast）

- **起因**：导师 11-25 回复认可“3 BR:ode0 脚滑、4 BR:ode0 + PGait 迈步但 MPJPE 略高”的取舍，要求每个比较方法同时报告 MPJPE 与 FID。
- **做了什么**：
  - 设计与预登记 `NTU2PForecast/docs/ai/context/20261126-105120-ntu2p-fid-evaluation-design-and-plan.md`。
  - 方法 1（ReGenNet 移植版 rot6d 扩散）权重 8 月已清理，在本仓库按原 args.json 重训（seed 0、5000 step），取 step 4000、DDIM50 导出 test：mpjpe .5797（原 .5307，+9%，训练非逐位确定）。
  - 识别网络沿用 ReGenNet 的 STGCN 结构，输入改为 29 关节 xyz（身体 25 + 每手 index1/pinky1），帧数为观测 10 + 预测 50，坐标在场景规范系。在受试者留出划分的 train 上训练，用 H-val 选 checkpoint。3 个种子的 test GT top1 为 .895/.897/.910，全部过门槛后冻结。
  - 敏感性检查先于方法 FID 记录：GT 腿随骨盆滑行时 FID 只增加 2.8–6.8，FID 对脚步只弱敏感。
- **结果**（原协议 test，识别网络 s0）：

| 方法 | MPJPE | FID |
|---|---:|---:|
| 1 ReGenNet 移植版（重训） | .5797 | 252 |
| 2 FD2 | .1805 | 38.7 ± 3.5 |
| 3 BR:ode0 | .1791 | 43.1 ± 1.3 |
| 4 BR:ode0 + PGait v4b（主线） | .1799 | 36.1 ± 1.0 |
| 独立单人 baseline | .2397 | 121 |
| copy-last | .2960 | 318 |

  - 方法 4 相对 3：MPJPE +0.46%，FID −16%。3 个识别网络 × 3 个种子的 ΔFID 全为负，确认了精度与自然度之间的取舍。
- **沟通与提交**：
  - 11-26 21:41 已把上表、结论和散点图通过 Slack 发给导师。
  - 提交 d06af4a，开 [PR #5](https://github.com/cnYui/NTU2PForecast/pull/5)；用户决定先不合并。
- **文档**：NTU2PForecast `docs/ai/context/` 下的 `20261126-151545-ntu2p-fid-recognizer-and-sensitivity-result.md`、`20261126-153704-ntu2p-fid-evaluation-result.md`；交接用上下文 `20261130-090000-session-context-fid-evaluation-20261126.md`（写于整理前，其中路径为旧写法）。
- **产物新位置**：
  - 方法 1 重训：本仓库 `runs/20261126_diffusion-ldm-inter-fidretrain_original_s0/`，test 数组在 `eval/test_step4000_ddim50/arrays/`。
  - 识别网络：NTU2PForecast `runs/20261126_fid-recognizer-stgcn_subjval_s{0,1,2}/`。
  - 汇总与散点图：NTU2PForecast `experiments/20261126_fid-evaluation/`。

## 3. 两个仓库的目录整理与新规范（11-30）

- **规范**：
  - 每次训练一个 `runs/<YYYYMMDD>_<实验-配置>_<划分>_s<种子>/`，内含 `README.md`、`train/`、`eval/<评价名>/`、`logs/`。
  - 跨 run 的内容放 `experiments/<YYYYMMDD>_<名称>/`，数据放 `data/`。
  - 不再写 `save/`、`results/`。
  - 新增内容后在 `runs/INDEX.md`、`experiments/INDEX.md` 追加一行；删除、移动或改名已有 runs/experiments 内容须先得到用户确认。
  - 全文已写入两个仓库 AGENTS.md 的「目录与命名规范」一节。本仓库 `scripts/daily_docs_maintenance.py` 压缩 AGENTS.md 时保留该节。
- **整理前先补交其它会话的工作**：其它会话在 NTU2PForecast 留下的 11-13～11-29 未提交工作，提交为 453d6b1，开 [PR #6](https://github.com/cnYui/NTU2PForecast/pull/6)（叠在 #5 上）。其中导师称呼与原话改为转述；两个一次性脚本、预测数组和视频封面不入库。
- **迁移结果**：

| 仓库 | runs | experiments | data |
|---|---:|---:|---|
| ReGenNet | 324 个（13 GB），459 条评价归入各 run | 24 个（1.5 GB） | 13 项（3.3 GB） |
| NTU2PForecast | 84 个（22 GB），486 个评价文件归入各 run | 35 个（1.6 GB） | manifests 2 份、caches 4 个 |

  - 本仓库 save/、results/ 的 5697 个文件按逐文件映射表全部迁移。
  - 只剩 opt*.pt 的 120 个 run，按用户决定删掉 1080 个 opt*.pt（约 42 GB），磁盘可用空间从 93 GB 增加到 134 GB。
  - NTU2PForecast 的 `data/caches/xyz_seq_{original,subjval}` 软链接改指本仓库 `data/caches/ntu2p_xyz_seq_{original,subjval}`。
- **代码**：
  - 两个仓库各新增 `utils/paths.py`：`run_dir`、`resolve_legacy`、`resolve_legacy_args`、`LegacyPath`。
  - 迁移脚本 `scripts/reorganize_workspace.py`。
  - 机械替换：本仓库 82 个文件，NTU2PForecast 54 个文件。
- **文档**：
  - 本仓库：
    - 盘点 `20261130-102000-workspace-reorganization-inventory-regennet.md`。
    - 映射表 `20261130-102000-workspace-reorganization-mapping-regennet.csv`，代码依赖，须长期保留。
    - 设计 `20261130-104500-workspace-reorganization-design-regennet.md`。
    - 结果 `20261130-102909-workspace-reorganization-result-regennet.md`。
  - NTU2PForecast：
    - 设计 `20261130-094625-workspace-reorganization-design-and-plan.md`。
    - 映射表 `20261130-094625-workspace-reorganization-mapping-ntu2pforecast.csv`，代码依赖。
    - 两仓库总结果 `20261130-102909-workspace-reorganization-result.md`。

## 4. 提交与审查（11-30）

### ReGenNet：经 `ship_pr.py` 本机审查后自动合并

| PR | 提交 | 审查过程 | 记录 |
|---|---|---|---|
| [#44](https://github.com/cnYui/ReGenNet/pull/44) 目录整理 | 00f0d25、fd842b4、4e52a2f | 第 1 轮 5 个阻断，第 2 轮 1 个阻断，第 3 轮通过但留下 4 个主要、3 个次要问题 | `20261130-134713-workspace-reorganization-review-fixes-regennet.md`、`20261130-140006-workspace-reorganization-review-round2-fixes-regennet.md` |
| [#45](https://github.com/cnYui/ReGenNet/pull/45) #44 遗留问题 | d976a4a | 通过 | `20261130-145506-legacy-path-review-followups-regennet.md` |
| [#46](https://github.com/cnYui/ReGenNet/pull/46) NTU2PForecast 审查发现的同类问题 | 2675a27、5f2ce3d | 第 1 次拦下我引入的 trackb 回归（`LegacyStr` 经 `os.path.join` 丢失旧写法），修复后通过 | `20261130-153105-legacy-path-review-followups-2-regennet.md` |

本地 `main` 已同步到 469e2c4。

### 修复过程中定下的关键决策

- 内容分散到多处的旧目录（包括 `save/`、`results/` 两个根）不能整体解析，否则入口处整体解析参数后，逐文件映射就失效了。
- 命令行里的分散目录参数解析为 `LegacyStr`：它的值是新文件的落点，`legacy_text()` 返回旧写法。在这类目录下拼子路径前，先取旧写法，再用 `legacy_join`、`legacy_glob` 或 `LegacyPath` 按完整旧路径解析。
- 兜底命名从旧 run 名中取配置、划分和种子，种子取最后一个 `_s<种子>`；步数只在需要区分版本时作为后缀。日期在进程内只取一次。
- 防止覆盖已有 run，两仓库策略不同：
  - 本仓库已停止推进 NTU2P，所以 `run_dir` 默认遇到已有 run 就报错，`refuse_existing_run` 遇到已有 args.json 一律拒绝。
  - NTU2PForecast 还有驱动反复调用 `run_dir`，所以它遇到已有 run 时返回该 run。`refuse_existing_run` 在终点权重已存在或配置不同时拒绝；配置相同且未训完时允许重跑，上次的日志改名保留。
- 底层加载函数（manifest、缓存、残差库、检索库、各 checkpoint）解析存档里记录的旧路径；路径比较用 `same_path`。
- 汇总按 `(run, step)` 与已有表合并，不再整表覆盖。

### NTU2PForecast：推送分支、开 PR，均未合并

- [PR #7](https://github.com/cnYui/NTU2PForecast/pull/7) 目录整理：
  - 2e29b25 为整理本身。
  - d2d3f0d 为旧路径解析修复。提交前请独立审查子代理复核两轮：第一轮 1 个阻断、3 个主要、9 个次要，第二轮 2 个主要、4 个次要，均已修复。
  - 说明见 PR 评论 https://github.com/cnYui/NTU2PForecast/pull/7#issuecomment-7270944375 与 `NTU2PForecast/docs/ai/context/20261130-150528-legacy-path-resolution-fixes.md`。
- PR 叠放顺序：#5 → #6 → #7。[PR #8](https://github.com/cnYui/NTU2PForecast/pull/8) 是“进度回顾”会话的 JL 联合训练，base 为 #7 的分支。

## 5. 验证

- **主线结果逐位不变**：在 NTU2PForecast 用 11-07 日志里的原命令（参数全是旧路径）重跑原协议 test 的 BR:ode0 + PGait v4b seed 0。迁移后共重跑三次，mpjpe .17935081、xyz_mse .02874409、xyz_mae .08673756，均与迁移前逐位相同。
- **功能与入口检查**：
  - 本仓库：解析器功能检查 38/38，驱动路径检查 34/34；80 个入口 `--help` 中 79 个正常，`render/crendermotion.py` 的相对导入失败是原有问题；trackb 默认参数与绝对旧路径参数下 11 个关键路径都指向已迁移文件。
  - NTU2PForecast：功能检查 42/42，50 个入口 `--help` 全部正常，bandflow 驱动路径 11/11。
- **未重建旧目录**：全程未重建 `save/`、`results/`。测试曾误建一个空目录 `runs/20261130_ihpre-P_subjval_s3`，确认其中无文件后已删除，测试改为只读检查。

## 6. 与“进度回顾”会话的协调

- 它在 NTU2PForecast 跑 JL 联合训练期间，我不切分支、不用 GPU、不暂存它的文件，也不用 `git add -A`/`-u`；暂存共享文件时只放自己的改动。
- JL 结束后，它在独立 worktree `/home/rpartx3080/CodeSpace/NTU2PForecast-wt-ihjoint` 提交并开了 PR #8。它的文件仍以未提交副本留在 NTU2PForecast 主工作区，内容与 #8 相同：
  - AGENTS.md、两个 INDEX.md、`train/train_ntu2p_jitflow.py` 里它的改动。
  - `scripts/run_ntu2p_ih_joint.py`、两份 JL 文档、`runs/20261130_ihjoint-JL_*`、`experiments/20261130_ihjoint/`。
  - 以后切到含 #8 的分支时，git 可能因这些副本拒绝切换，届时删掉副本或请它处理。
- d2d3f0d 推送后，#8 仍可干净合并；我已把 `run_dir`、`refuse_existing_run` 的行为变化告诉它。

## 7. 本地状态（11-30 18:52）

- ReGenNet：`main` 在 469e2c4，干净。
- NTU2PForecast：检出 `chore/workspace-reorganization`（d2d3f0d，已推送）。工作区还有：
  - “进度回顾”的未提交副本（见第 6 节）及它的会话总结 `docs/ai/context/20261130-150825-session-context-20261125-20261130.md`。
  - 两个已取消跟踪的一次性脚本 `ih_missed.py`、`train_gap2.py`，留在 `experiments/20261129_ihpre/.../videos_missed_contact/` 下。

## 8. 待办与已知限制

- **待用户决定**：是否按 #5 → #6 → #7 的顺序合并 NTU2PForecast 的 PR；#7 合并后，由“进度回顾”把 #8 的 base 改为 main。合并后本地切回 `main` 并同步。
- **本仓库 #46 审查留下的次要提示**（目前没有调用方会碰到）：
  - 无主落位的非根分散目录返回原样字符串。
  - 绝对旧路径参数返回相对路径。
  - 对裸 `save` 调用 `LegacyPath.exists` 会报错。
- **NTU2PForecast 的已知限制**：
  - phase_gait、root_intent 不写 args.json，没有接覆盖保护。
  - 把旧根目录当 `--output_dir` 传入仍可能重建 `results/`，属极端用法。
  - 同一进程里同一新配置用两种步数解析，在 args.json 写出前会落到同一个目录。
- **存档旧路径**：存档里记录的旧路径没有改写（本仓库 254 个 args.json、310 处），由加载函数在读取时解析。历史文档里的旧路径按仓库规则不改。
