# ReGenNet 工作区目录整理结果

设计 `20261130-104500-workspace-reorganization-design-regennet.md`，盘点 `20261130-102000-workspace-reorganization-inventory-regennet.md`，逐文件映射表 `20261130-102000-workspace-reorganization-mapping-regennet.csv`（`utils/paths.py` 依赖它，须保留）。两个仓库的总结果与验证见 NTU2PForecast `docs/ai/context/20261130-102909-workspace-reorganization-result.md`。

## 结果

- save/ 与 results/ 的 5697 个文件按映射表全部迁移，旧目录已删除：
  - `runs/`：324 个 run，13 GB；459 条评价归入各 run 的 `eval/`。
  - `experiments/`：24 个实验，1.5 GB。
  - `data/`：13 项，3.3 GB。
- 只剩优化器状态的 120 个 run，其 opt*.pt 共 1080 个、约 42 GB，按用户决定删除；model 权重已于 2026-11-27 被用户有意删除。删除后仍有 model 权重的 run 共 31 个，65 个文件。
- 每个 run 和每个实验都有自动生成的 README；总索引为 `runs/INDEX.md`、`experiments/INDEX.md`。`.gitignore` 只放行这些 README 与索引，其余产物仍不入库。
- 代码：新增 `utils/paths.py`，82 个文件做了机械替换（纯字符串常量与 `Path` 根路径经解析使用，入口统一解析参数）。所有改过的文件都能编译，主要入口能导入，旧路径解析经抽查正确。
- NTU2PForecast 的 `data/caches/xyz_seq_{original,subjval}` 软链接已改指本仓库 `data/caches/ntu2p_xyz_seq_{original,subjval}`，在 NTU2PForecast 用旧命令重跑主线评价，结果与迁移前逐位一致。

## 已知限制

- 存档内部（args.json 等）记录的旧路径未改写，graphdiff、trackb 的路径逐字比较可能拒绝旧 checkpoint。
- 带 `{}` 的模板路径只出现在已停止研究线的检查脚本里，未改写。
- `.claude/worktrees` 中过期 worktree 的 save、results 软链接已失效。
