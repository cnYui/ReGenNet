# 旧路径解析：第二批跟进修复（ReGenNet）

接 `20261130-145506-legacy-path-review-followups-regennet.md`。NTU2PForecast 做同类修复时，独立审查又查出几处问题，ReGenNet 也有；另外 PR #45 审查留下的次要提示一并处理。

## 修复

1. **分散目录参数不再保持纯旧写法。**
   - 问题：上一版 `resolve_legacy_args` 遇到内容分散的旧目录时原样返回旧写法。写输出的脚本拿到后直接 `mkdir`，会悄悄重建 `results/`。
   - 修复：改为返回 `LegacyStr`。它的取值是该目录在新布局里放新文件的位置，`legacy_text` 保留旧写法。
     - 直接拿来写文件，会落到新位置。
     - `legacy_join`、`legacy_glob`、`LegacyPath` 会读取 `legacy_text`，按完整旧路径逐个文件解析。
   - 旧根目录（如 `--save_root save/forecasting/ntu120_label`）没有单一的落位处，仍保持旧写法。
2. **命令行里的绝对旧路径也会解析。** 之前只认相对前缀。
3. **`LegacyPath.exists()` 对分散目录不再恒为 True。** 改为看其下是否有已迁移或新写入的条目。
4. **articulation 汇总改为合并。**
   - 问题：上一版在新表行数少于已有汇总时直接不写。可汇总是逐 run 增量写的，结果新结果一直进不去。
   - 修复：按 `(run, step)` 与已有汇总合并，新结果替换同键的旧行，其余历史行保留。
5. **v2_screen 从上一次汇总补配置时，排除免训练参考行（`POSTHOC_LABEL`）。**
6. **去掉 `final_10k._write_final` 的空表判断。** 调用方总是传入两个固定键，这个判断不会触发。

## 验证

- 解析器功能检查 38/38，新增的检查项：
  - 分散目录参数的取值与旧写法。
  - `LegacyStr` 逐文件解析、deepcopy/pickle 后保留旧写法、可传给 `LegacyPath`。
  - 绝对旧路径参数。
- 驱动路径检查 34/34。
- 在临时副本里，用 1 行新结果写入 stage1 的 55 行历史汇总：行数仍为 55，只有同键那一行被替换。

## 本机审查阻断项的修复（同日）

- **问题**：`LegacyStr` 经 `os.path.join` 拼接后会变回普通 str，旧写法随之丢失。trackb 的 `Paths` 先 `os.path.join(opts.results_root, 协议)` 再 `legacy_join`，因此默认参数下，折、残差库和评价都会解析到错误位置。
- **修复**：新增 `legacy_text()`，trackb 先取出旧写法再拼接。AGENTS.md 同步说明：在分散目录下拼子路径前，先调用 `legacy_text()`。
- **绝对写法的旧根目录**（如绝对路径的 `--save_root`）改为返回相对旧写法，`legacy_listdir` 等函数可以识别。
- **验证**：trackb 用默认参数和用绝对旧路径参数各跑一遍，11 个关键路径都指向已迁移的现有文件。功能检查 38/38，驱动路径检查 34/34。
