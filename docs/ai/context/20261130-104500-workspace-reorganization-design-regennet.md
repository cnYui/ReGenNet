# ReGenNet 工作区目录整理：设计与执行计划

## 起因与用户决定

用户 2026-11-30："当前项目的文件夹你看下应该如何进行整理，我需要是直观的，规范的文件夹，每一次的训练的全部内容都要存放在不同的文件夹中"。随后选择：

- 两个仓库（NTU2PForecast 与 ReGenNet）都整理，历史产物全部按新规则迁移；
- 先提交其它会话在 NTU2PForecast 的未提交工作再迁移（已完成，分支 `chore/ntu2p-research-20261113-20261129`）；
- 2026-11-27 09:52 save/ 中 120 个 run 的 `model*.pt` 被删除，**用户确认是有意删除**；
- 这些 run 只剩优化器状态 `opt*.pt`（42.4 GB），不能恢复模型，**迁移时删除**；
- NTU2P 的 xyz 序列缓存留在本仓库 `data/caches/`，NTU2PForecast 的软链接改指新位置。

约定与 NTU2PForecast 相同，见 NTU2PForecast `docs/ai/context/20261130-094625-workspace-reorganization-design-and-plan.md`。

## 目标结构

```text
ReGenNet/
├── runs/<日期>_<实验-配置>_<划分或数据集>_s<种子>/   每次训练一个文件夹
│   ├── README.md        自动生成：项目线、实验组、旧路径、权重状态、相关文档
│   ├── train/           训练脚本的 --save_dir 原样内容
│   └── eval/<旧评价目录>/ 本 run 的评价
├── runs/INDEX.md
├── experiments/<日期>_<名称>/   跨 run 的汇总、对比、诊断、页面
├── experiments/INDEX.md
├── data/caches|manifests|folds|banks/   本项目生成的缓存等
└── dataset/ body_models/ 与代码目录不动
```

## 映射

- 盘点：`docs/ai/context/20261130-102000-workspace-reorganization-inventory-regennet.md`（只读脚本 `scripts/inventory_workspace_for_reorganization.py`）。
- 映射表：`docs/ai/context/20261130-102000-workspace-reorganization-mapping-regennet.csv`，926 行，覆盖 save/ 与 results/ 的全部 5697 个文件，每个文件恰被一行覆盖，无目标冲突。
  - 324 个 run，459 条评价归入各 run 的 `eval/`，132 条进 `experiments/`，13 条进 `data/`。
  - 评价归属优先看评价 json 里记录的 checkpoint 路径，其次看文件名前缀与目录名。
  - 只有 2 条低置信：上游官方模型的 `save/chi3d`、`save/ntu`（只剩 args.json）。
- 该映射表同时是 `utils/paths.py` 解析旧路径的依据，须长期保留（AGENTS.md 引用）。

## 执行

1. `python -m scripts.reorganize_workspace` 只检查；`--apply` 移动（同一文件系统 rename），删除 opt-only run 的 `opt*.pt`，生成各 README 与两个索引。
2. 代码：新增 `utils/paths.py`（按映射表解析旧路径；映射表外的新输出按约定落到 runs/、experiments/），命令行入口解析完参数后统一解析旧路径，脚本中硬编码的旧路径改为解析后使用。
3. `.gitignore`：只跟踪 runs/、experiments/ 下的 README.md 与 INDEX.md，其余产物与 data/ 不入库（与原先 save/、results/ 整体不入库一致）。
4. NTU2PForecast 的 `data/caches/xyz_seq_original`、`xyz_seq_subjval` 软链接改指本仓库 `data/caches/ntu2p_xyz_seq_original`、`ntu2p_xyz_seq_subjval`。

## 已知限制

- 254 个 args.json、310 处 save/ 路径记录在存档内部，不改写；graphdiff 与 trackb 代码会逐字比较 args.json 里的路径，旧 checkpoint 在这两条线上可能被拒绝加载（属已停止的研究线）。
- `.claude/worktrees` 下两个过期 worktree 的 save、results 软链接会失效，不处理。
- 历史文档中的旧路径不改写（仓库规则），靠映射表与 `utils/paths.py` 查找。
