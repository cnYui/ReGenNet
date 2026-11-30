# ReGenNet save/ 与 results/ 盘点（只读，2026-11-30）

## 总结

1. `save/` 46.7 GiB、3160 个文件，共 348 个目录：324 个训练 run，另有 5 个评价目录（应并入对应 run 的 `eval/`）和 19 个 InterHuman 早期的 sanity 输出（没有 args.json）。按项目线：NTU2P 167 个（46.6 GiB），NTU旧协议 81，InterHuman 59，识别网络 8，CMDM 7，上游官方 2。
2. 权重状态：173 个 run 一个 .pt 都没有，只剩 args 和日志（08-22 清理）；120 个 run 只剩 `opt*.pt`，共 42.4 GiB，占 save 的 91%。这些文件只存优化器状态，没有 model 权重就恢复不了模型。只有 31 个 run 还有 `model*.pt`（1.38 GiB）：graphdiff 9 个、jitflow 20 个、v2subj FD2 5k 1 个、fidretrain 1 个。
3. **2026-11-27 09:52 还有一次未记录的删除**：124 个 run 目录和 94 个 `ema/` 里的 `model*.pt` 被删了，`opt*.pt` 留着。ReGenNet 和 NTU2PForecast 的文档里都没找到这次删除的记录。主线 FD2 和单人 baseline 的权重在 ReGenNet 里已经没有了，NTU2PForecast 有副本，所以 ReGenNet 里 `eval_ntu2p_v2.py` 的默认 baseline 路径已经失效。
4. `results/` 11.46 GiB、2537 个文件，拆成 578 行：452 行（6.76 GiB）能归到 158 个 run 的 `eval/`，113 行（1.47 GiB）进 23 个跨 run 实验目录，13 行（3.23 GiB）是缓存、manifest、残差库和交叉拟合折。全部文件都恰好被一行覆盖，目标路径没有冲突。
5. 评价归属的依据：282 行看 json 里的 `checkpoint`/`best_checkpoint` 等字段（high）；141 行看同目录评价 json 的文件名前缀（medium，比如 `J3.log`、`*_arrays.pt`）；28 行看目录名以 run 名开头；1 行（`ntu2p_v2_fd2_test_review`）是人工推断。save 里那 5 个评价目录也是按 checkpoint 字段归属的。
6. 外部依赖：NTU2PForecast 有 4 个绝对路径软链接指向 ReGenNet（`dataset`、`body_models`、`ntu2p_xyz_seq_cache`、`ntu2p_xyz_seq_cache_subjval`）。另外它的 `scripts/run_ntu2p_bandflow.py:59` 写死了 ReGenNet 的 `results/.../ntu2p_jitflow`，FID 记录里也有 ReGenNet 的绝对路径。ReGenNet 自己的两个旧 worktree 还有软链接指向 `save/` 和 `results/`。
7. 硬编码路径：已跟踪代码里有 43 个 .py、95 行（scripts 72、eval 18、sample 3、data_loaders 2），`.sh` 和 `.github` 里没有。AGENTS.md 有 8 行，两个 README 各 3 行。`docs/ai/context` 里有 120 篇、554 处引用（196 个不同目录），按规则不能改。git 没有跟踪 save/ 或 results/ 下的任何文件（0 个，两者都在 .gitignore 里）。
8. 存档内部也写着路径：254 个 args.json 记录了 `results/` 路径，310 个记录了 `save/` 路径，results 里有 638 个 json 带路径。graphdiff 训练、评价和驱动、trackb 库都有"路径字符串必须相等"的检查，迁移后旧 checkpoint 会被拒绝。
9. 自动任务：crontab 只有 03:30 的文档维护，它在临时 worktree 里只处理 `docs/ai/context` 和 AGENTS.md，不碰 save/results。没有 systemd 定时器，当前也没有训练或评价进程。
10. 需要你决定的：(a) 42.4 GiB 的无用 opt 文件是删还是迁；(b) 确认 11-27 的删除是不是有意的；(c) 缓存迁走就要同步改 NTU2PForecast 的软链接，或者缓存原地不动；(d) 跨 run 的评价集合（周报、jitflow 里的 FD2ref）要不要拆进各个 run；(e) ReGenNet 是完整按新规则迁，还是整体放进 `archive/`（NTU2PForecast 的方案原本建议只整理它自己）。

---

## 1. save/：训练 run 盘点

### 1.1 总量与组成

| 项 | 数量 | 大小 |
|---|---|---|
| 目录行 | 348（324 run + 5 eval + 19 other） | 46.7 GiB |
| `opt*.pt` | 1103 个 | 42.41 GiB |
| `model*.pt`（含 `ema/`） | 65 个 | 1.38 GiB |
| save 内的评价数组（`val_arrays_*`、`test_arrays_*`） | 29 个 | 2.41 GiB |
| 其余（args、train_log.jsonl、eval json、log、npy） | — | 0.51 GiB |

`has_checkpoint` 的分布：`no` 173，`opt_only` 120，`yes` 31。

### 1.2 按项目线和实验组

| 项目线 | experiment_group | run 数 | GiB | yes | opt_only | no |
|---|---|---|---|---|---|---|
| NTU2P | ntu2p-v2-screen（原协议 A0–A7、GH/GL 等） | 54 | 18.33 | 0 | 54 | 0 |
| NTU2P | ntu2p-v2-fd2（主线，原协议 3 seed） | 3 | 1.21 | 0 | 3 | 0 |
| NTU2P | ntu2p-v2subj-screen（H-val） | 13 | 4.39 | 1 | 12 | 0 |
| NTU2P | ntu2p-trackb-crossfit-base（v2fold0/1/2） | 3 | 1.28 | 0 | 3 | 0 |
| NTU2P | ntu2p-trackb-resdiff | 4 | 0.00 | 0 | 0 | 4 |
| NTU2P | ntu2p-jitflow | 23 | 1.38 | 20 | 0 | 3 |
| NTU2P | ntu2p-graphdiff | 9 | 0.43 | 9 | 0 | 0 |
| NTU2P | ntu2p-root-inter（rootdct、inter1/3/10） | 12 | 6.38 | 0 | 12 | 0 |
| NTU2P | ntu2p-lr-ema（ema、cosema） | 6 | 3.18 | 0 | 6 | 0 |
| NTU2P | ntu2p-final-10k | 3 | 1.59 | 0 | 3 | 0 |
| NTU2P | ntu2p-articulation-stage0/1/2/3 | 1/7/8/4 | 6.25 | 0 | 20 | 0 |
| NTU2P | ntu2p-residual-refiner / -inter-ablation | 2/3 | 1.11 | 0 | 5 | 0 |
| NTU2P | ntu2p-single-person-baseline | 3 | 0.46 | 0 | 2 | 1 |
| NTU2P | ntu2p-regennet-diffusion（rot6d L_dm/L_inter） | 6 | 0.65 | 1 | 0 | 5 |
| NTU2P | ntu2p-cross-person-attn | 3 | 0.00 | 0 | 0 | 3 |
| NTU旧协议 | ntu-xyz-loss-search（`xyz_loss_optimal/` 嵌套） | 60 | 0.01 | 0 | 0 | 60 |
| NTU旧协议 | ntu-xyz-loss-search-formal（`xyz_loss_optimal_formal/`） | 6 | 0.00 | 0 | 0 | 6 |
| NTU旧协议 | ntu-xyz-loss / -redesign / -transformer | 9/5/1 | 0.00 | 0 | 0 | 15 |
| InterHuman | ih-main / ih-p5-ablation / ih-p3 / ih-p4 / ih-p7 / ih-p8 / ih-p9 | 9/16/2/1/8/4/7 | 0.02 | 0 | 0 | 47 |
| InterHuman | ih-regennet-gen（`save/interhuman/`，ReGenNet 生成模型复现） | 12 | 0.04 | 0 | 0 | 12 |
| CMDM | cmdm-p2-smoke / cmdm-phase6 / cmdm-phase6d-highnoise-ft | 1/1/5 | 0.00 | 0 | 0 | 7 |
| 识别网络 | ntu-xyz-action-classifier（含 xyz_loss_optimal 的 stageC_classifier_val ×3） | 5 | 0.00 | 0 | 0 | 5 |
| 识别网络 | cmdm-action-classifier（rot6d 一致性分类器） | 3 | 0.00 | 0 | 0 | 3 |
| 其它 | upstream-pretrained（`save/chi3d`、`save/ntu`：上游官方模型的 args.json） | 2 | 0.00 | 0 | 0 | 2 |

说明：HumanAct12/UESTC 线在 save/ 和 results/ 里没有产物。`recognition_training/` 是另一个被忽略的目录，里面是上游识别网络的 checkpoint，不在本次盘点范围内。

### 1.3 只剩 args 和日志的目录（08-22 清理的结果）

173 个 run 没有任何 .pt：

- 只有 args.json 的 13 个：`save/chi3d`、`save/ntu`，以及 `save/interhuman/` 下除 50K baseline 以外的 11 个 smoke；
- args、train_log、指标 json 的 149 个；
- 另有 11 个带 npy、pid 或 exit 标记。

按组看，包括 InterHuman 全部 59 个、NTU旧协议全部 81 个、CMDM 7 个、识别网络 8 个、上游 2 个；NTU2P 有 16 个，即 regennet-diffusion 5、cross-person-attn 3、trackb-resdiff 4（权重在 11-27 被删）、jitflow 3（`J3_s0_5000` 是空 run，另两个是 `_invalid_unscaled_pg`），以及 `single-person-baseline-first` 1。

### 1.4 11-27 的二次删除（文档里没有记录）

- 时间：2026-11-27 09:50–09:55。目录 mtime 显示 124 个 run 目录和 94 个 `ema/` 发生了文件删除。被删的是 `model*.pt` 和 `ema/model*.pt`，`opt*.pt`、评价数组和 json 都还在。
- 涉及的 run：08-22 到 09-26 训练的 v2、v2subj、v2fold、全部 residual refiner、单人 baseline 两份、trackb 4 个。10-14 的 graphdiff、10-18/19 的 jitflow、11-26 的 fidretrain 没受影响。
- 我查过 ReGenNet 与 NTU2PForecast 的 `docs/ai/context`、本机 Claude 与 Codex 的会话记录、回收站，都没找到这次删除的记录或去向。
- 后果：ReGenNet 的 `eval/eval_ntu2p_v2.py:39` 默认 baseline（`...cuda_retrain_s0_5000/model000005000.pt`）已经不存在。NTU2PForecast 有 FD2（原协议和 H-val 各 3 seed）、J3/J4、两份单人 baseline 的副本，主线复现不受影响。
- 结果是 120 个 run 只剩 opt 文件（42.4 GiB），这些文件没法用来恢复模型。

### 1.5 命名模式（共 10 种，问题集中在后几种）

| 模式 | 数量 | 例子 |
|---|---|---|
| P1 阶段号前缀 `p<N>_`/`phase<N>_<模型>_<超参>_s<种子>_<步数>` | 39 | `p3_concat_h256_l2_s0_5000` |
| P2 `ntu2p_<族>[_<协议>]_<配置>_s<种子>_<步数>` | 131 | `ntu2p_v2subj_A6-F-A5f0.05-A4-GH0.5-FD2_s0_10000` |
| P3 配置里嵌了 `s2_5`，和种子的 `s<N>` 同形 | 25 | `ntu2p_residual_refiner_xyz_artic_rootdct_s2_5_dct1_root01_s0_10000` |
| P4 只有种子、没有步数 | 10 | `ntu2p_diffusion_o10_p50_direct_xyz_formal_s0`、`xyz_loss_stageA_tune_v3_s0` |
| P5 smoke/probe/1step/sanity，没有种子或步数 | 53 | `ntu2p_cross_person_probe_1step`、`p2_metrics_sanity` |
| P6 搜索容器嵌套 `<搜索>/<trial>_s<种子>` | 69 | `xyz_loss_optimal/stageA_lf_l050_f075_s1` |
| P7 带状态或派生后缀 | 6 | `..._interrupted_192725`、`..._grpo1500_invalid_unscaled_pg` |
| P8 名字带日期 | 1 | `ntu2p_graphdiff_smoke_20261014` |
| P9 ReGenNet 生成复现，只有描述（种子固定为 10） | 12 | `save/interhuman/paper_config_l8_d512_accum64_50000_baseline` |
| P10 上游官方，直接放在 `save/<数据集>/args.json` | 2 | `save/chi3d`、`save/ntu` |

其它问题：

- 所有名字都没有日期。
- 同一配置有不同步数，例如 `J3-tmix` 的 5000 与 10000、`graphdiff F3` 的 200 与 5000、`v2subj FD2` 的 5000 与 10000。
- `cuda_full` 和 `cuda_retrain` 是同一配置训练了两次。
- 152 个 args.json 有 `created_at`，其余只能用最早文件 mtime 推断日期。

---

## 2. results/：评价、汇总、数据

### 2.1 去向

| 去向 | 行数 | 大小 | 说明 |
|---|---|---|---|
| `runs/<run>/eval/<原评价目录标签>/` | 452 | 6.76 GiB | 归到 158 个 run |
| `experiments/<日期>_<名>/` | 113 | 1.47 GiB | 23 个目录（save 里的 19 个 sanity 输出另外进 `20260603_ih-sanity-checks`，合计 24 个） |
| `data/` | 13 | 3.23 GiB | 缓存、manifest、残差库、交叉拟合折 |

kind 统计（全 CSV）：eval 459、run 324、page 74、other 56、cache 9、manifest 4。

### 2.2 能对应到 run 的评价（依据优先用 json 里的 checkpoint 字段）

- **json 字段（282 行，high；另有 save 内 5 个评价目录）**：键为 `checkpoint`、`best_checkpoint`、`model_path`、`run_dir`、`save_dir`，路径归一到 `save/forecasting/<数据集>/<run>` 后匹配。`baseline_checkpoint`、`prior_checkpoint` 只作依赖，不作归属。典型情况：
  - `ntu2p_cross_person_attention_..._val_step{1..5}000_ddim50/` → `runs/20260822_crossattn-diffusion_original_s0/eval/val_step1000_ddim50/`
  - `ntu2p_jitflow/subjval/rep10000_s{0,1,2}/J3_*.json` → `runs/2026101{8,9}_jitflow-J3-tmix_subjval_s{0,1,2}/eval/jitflow_subjval_rep10000_s*/`
  - `FD2ref_endpoint.json` 的 checkpoint 指向 v2subj FD2，所以归到 `runs/20260926_v2-FD2_subjval_s*/eval/...`（参照评价放进被评价模型的 run，与 NTU2PForecast 的规则一致）。
  - phase6d 和 phase7 的 distance 评价、视频按 checkpoint 归到 CMDM 底座或高噪声微调 run。
  - `xyz_loss_stageC_eval_s0/<stage>_best/` 按 best checkpoint 归到各 stage 的 run。
  - `xyz_loss_optimal{,_formal}/stage*/<trial>/` 按 trial 一一对应。
- **同目录前缀（141 行，medium）**：日志、数组没有 checkpoint 字段的，用文件名按 `_` 分词后与同目录单 run json 的最长公共前缀匹配，并且要求唯一（例如 `C1_s0_val_arrays.pt` ↔ `C1_s0_val.json`）。通用词前缀不参与匹配（sampling、review、summary、driver 等），这类文件归实验目录。
- **目录名（28 行，high）**：顶层目录名以 run 名开头，例如 `ntu2p_residual_refiner_xyz_inter001_s0_5000{,_visualization,_visualization_random}`、`phase6_cmdm_decoder_..._label_swap`。
- **人工推断（1 行，medium）**：`ntu2p_v2_fd2_test_review/` 没有 checkpoint 字段，按目录名和 AGENTS 里"单权重可视化用 s0"推断为 `runs/20260926_v2-FD2_original_s0/eval/v2_fd2_test_review/`。

### 2.3 跨 run 的汇总和页面（→ experiments/）

| 实验目录 | 内容 |
|---|---|
| `20260902_ntu2p-articulation-stage{1,2,3}`、`20260924_ntu2p-final-10k`、`20260924_ntu2p-lr-ema`、`20260925_ntu2p-root-inter` | 驱动日志、summary、decision、final、error_vs_horizon 图（整个目录原样迁） |
| `20260925_ntu2p-v2-screen` | summary_10000、review_stage1/2/3/gait（审查图和数组，281 MiB）、各阶段 driver.log；`fallback_diag/` 的单 run 文件已拆到各 run |
| `20260926_ntu2p-v2subj-screen` | 整体迁（review_fd2 的 `val_arrays_s0.pt` 是 `check_ntu2p_event_control.py` 的默认输入） |
| `20260926_ntu2p-v2-final-gh` | `test_review/`（263 MiB）；`rootdct_eval/` 拆到 rootdct run |
| `20260926_ntu2p-trackb-resdiff` | summary、review_cases、review_verdict、driver、logs |
| `20261012_ntu2p-weekly-report` | review、summary（含 weekly_report.html）；`eval/` 的 16 个 run 评价已拆到各 run |
| `20261014_ntu2p-graphdiff` | 结构检查、审查数组和图、analysis、summary、`finetune_legacy_snapshot_*.pt`（代码默认值引用它） |
| `20261014_ntu2p-graphdiff-research` | 文献下载（PDF、HTML、TXT）与审计（175 MiB） |
| `20261018_ntu2p-jitflow` | summary、analysis_stage1、review_stage1、驱动日志、structural_checks |
| `20260723_ntu2p-regennet-diffusion` | copy-last 评价（非训练基线，kind=eval）、phase0 gates（manifest 除外）与 smoke 检查 |
| `20260709_ntu-xyz-loss-search`、`20260623_ntu-xyz-redesign` | leaderboard、candidates、run_args |
| `20260603_ih-p5-main`、`20260604_ih-p5-ablation`、`20260604_ih-p6-qualitative`、`20260613_ih-p7-xyz`、`20260614_ih-p8-official-somoformer` | InterHuman 多 seed 汇总和定性页 |
| `20260603_ih-sanity-checks`（来自 save/） | 19 个 sanity、smoke、repeat 输出 |
| `20260426_upstream-chi3d-sample-smoke` | `results/chi3d_smoke`（上游模型采样烟测） |

### 2.4 数据缓存与 manifest（→ data/）

| 旧路径（`results/forecasting/ntu120_label/`） | 新路径 | 大小 | 备注 |
|---|---|---|---|
| `ntu2p_diffusion_o10_p50_phase0_gates/manifest_seed0.json` | `data/manifests/ntu2p_original/manifest_seed0.json` | 0.6 MiB | 原协议 manifest，13 个 .py 把它写成默认值；NTU2PForecast 有同 md5 副本 |
| `ntu2p_subjval/` | `data/manifests/ntu2p_subjval/` | 0.6 MiB | 受试者留出 manifest + 构建日志；NTU2PForecast 有同 md5 副本 |
| `ntu2p_xyz_seq_cache/` | `data/caches/ntu2p_xyz_seq_original/` | 310 MiB | **NTU2PForecast 软链接目标** |
| `ntu2p_xyz_seq_cache_subjval/` | `data/caches/ntu2p_xyz_seq_subjval/` | 310 MiB | **NTU2PForecast 软链接目标** |
| `ntu2p_diffusion_o10_p50_xyz_cache{,_smoke}/` | `data/caches/ntu2p_diffusion_xyz_o10p50{,_smoke}/` | 243 MiB | smoke 版 0.2 MiB，可删 |
| `xyz_cache_len60_o20_p40/`、`..._opt_split/` | `data/caches/ntu120_xyz_w60o20p40{,_optsplit}/` | 243 + 148 MiB | 旧协议 |
| `ntu2p_retrieval_bank/` | `data/banks/ntu2p_retrieval_bank/` | 2.3 MiB | v2 A3/A7 用 |
| `ntu2p_trackb/subjval/{oof_bank,insample_bank_s0}.pt` | `data/banks/ntu2p_trackb_subjval/` | 2 × 520 MiB | trackb 训练输入，由 v2fold 生成 |
| `ntu2p_trackb/subjval/folds/` | `data/folds/ntu2p_trackb_subjval/` | 497 MiB | v2fold 训练的 manifest 和缓存 |
| `ntu2p_trackb/original/folds/` | `data/folds/ntu2p_trackb_original/` | 510 MiB | 没找到用它训练的 run，可删 |

另外 `ntu2p_diffusion_o10_p50_phase0_gates/checkpoint_smoke/` 里有一个 2 步 smoke 的 model/opt，放在实验目录里，不算 run。

---

## 3. 外部依赖（迁移时不能让它们失效）

- `find NTU2PForecast -type l`（不限深度，共 5 个；只用 maxdepth 6 的结果相同），其中 4 个是绝对路径，指向 ReGenNet：
  - `NTU2PForecast/dataset -> /home/rpartx3080/CodeSpace/ReGenNet/dataset`
  - `NTU2PForecast/body_models -> /home/rpartx3080/CodeSpace/ReGenNet/body_models`
  - `NTU2PForecast/results/forecasting/ntu120_label/ntu2p_xyz_seq_cache -> /home/rpartx3080/CodeSpace/ReGenNet/results/forecasting/ntu120_label/ntu2p_xyz_seq_cache`
  - `NTU2PForecast/results/forecasting/ntu120_label/ntu2p_xyz_seq_cache_subjval -> /home/rpartx3080/CodeSpace/ReGenNet/results/forecasting/ntu120_label/ntu2p_xyz_seq_cache_subjval`
  - 第 5 个 `CLAUDE.md -> AGENTS.md` 在仓库内部，与 ReGenNet 无关。
- NTU2PForecast 代码和记录里的硬编码：
  - `scripts/run_ntu2p_bandflow.py:59`：`REGENNET_JITFLOW = .../ReGenNet/results/forecasting/ntu120_label/ntu2p_jitflow`，用来复用 `rep10000_s<seed>/{FD2ref_endpoint,J3_endpoint,J3_median,J3_samples}.json`。代码只在文件存在时才复制，迁移后会静默地重新计算，不会报错。
  - `results/.../ntu2p_fid/methods_rec_s{0,1,2}.json` 记录了 ReGenNet 的 `ntu2p_diffusion_o10_p50_ldm_inter_fidretrain_s0_5000_test_step4000_ddim50/arrays/ntu2p_diffusion_eval_samples.pt`（FID 方法 1 的输入），重算 FID 时会找不到。
- NTU2PForecast 正在做自己的整理方案（`docs/ai/context/20261130-094625-workspace-reorganization-design-and-plan.md`，`scripts/reorganize_workspace.py` 目前只出映射表）：两个缓存软链接要搬到 `data/caches/xyz_seq_{original,subjval}`，目标仍是上面的绝对路径。两边的迁移顺序要协调：ReGenNet 先迁，就得同步 `ln -sfn` 改 NTU2PForecast 的两个链接。
- 命名差异：NTU2PForecast 的 `REFERENCE_DATES` 把 `cuda_retrain` 的日期写成 20261012，但 ReGenNet 里最早文件的 mtime 是 20260822；J3/J4 的 s1、s2 在 ReGenNet 是 20261019，NTU2PForecast 统一写 20261018。同一个 run 在两个仓库会得到不同的名字，最好统一。
- ReGenNet 自身：`.claude/worktrees/` 下有 5 个陈旧 worktree（最后提交 09-24～09-27），其中 `project-research-progress-68cf16` 和 `two-person-action-prediction-model-0c948c` 有软链接 `save`、`results`、`dataset`、`body_models` 指向主仓库。还有一个 Codex worktree `/home/rpartx3080/.codex/worktrees/44aa/ReGenNet`，里面没有软链接。

---

## 4. 硬编码路径与 git 跟踪

- **已跟踪代码（不含 docs/ai/context）**：43 个 .py 文件、95 行，约 28 行写 `save/`、67 行写 `results/`。
  - 按目录：scripts 72、eval 18、sample 3、data_loaders 2。
  - 写法：多是 argparse 默认值或模块常量，例如 `DEFAULT_MANIFEST`、`DEFAULT_CACHE`、`DEFAULT_BASELINE`、`SUMMARY_DIR`、`SAVE_ROOT`；`run_ntu2p_{graphdiff,jitflow}.py` 用 `Path("save/...")`、`Path("results/...")`。
  - 按目标统计：原协议 manifest 路径出现在 13 个 .py，H-val manifest 出现在 11 个，`ntu2p_xyz_seq_cache*` 出现在 28 个（含 docstring）。
  - 引用最多的文件：`scripts/check_ntu2p_resdiff.py` 7 行，`eval/eval_forecasting.py`、`scripts/check_ntu2p_graphdiff_finetune.py`、`scripts/run_ntu2p_trackb.py` 各 5 行。
  - `.sh`：仓库里没有跟踪的 .sh。`.github/workflows/pr-auto-merge.yml`：0 处。
  - 训练脚本的 `--save_dir` 都是必填参数，没有默认值。
- **已跟踪 Markdown**：AGENTS.md 8 行（CLAUDE.md 是它的软链接），README.md 3 行，README.zh-CN.md 3 行，`visualize/joints2smpl/README.md` 1 行。
- **`docs/ai/context`（不能改）**：120 篇、554 处 `save|results/forecasting` 引用，涉及 196 个不同的 run 或结果目录。迁移后只能靠映射表查。映射表如果放进 `docs/ai/context/`，要被 AGENTS.md 引用，否则 15 天后会被每日清理删掉。
- **存档内部记录的路径**：
  - 254 个 args.json 记录了 `results/...`（manifest_path、cache_dir、xyz 缓存）；
  - 310 个 args.json 记录了 `save/...`（save_dir、baseline_checkpoint）；
  - results 下有 638 个 json 带 `results/forecasting` 路径，例如 cases.json 里的 png 和视频路径。
- **按路径字符串相等做的检查**（迁移后旧 checkpoint 会被拒绝）：
  - `train/train_ntu2p_graphdiff.py:110`：`prior_state["manifest_path"] != args.manifest_path`
  - `eval/eval_ntu2p_graphdiff_sampling.py:78`、`:90`：manifest，以及 bank 的 `parent_manifest`
  - `scripts/run_ntu2p_graphdiff.py:47`
  - `scripts/run_ntu2p_v2_screen.py:270`、`:789`（与常量 MANIFEST 比较）
  - 另外 `eval/eval_ntu2p_v2.py:199` 的检索库路径会回退到 checkpoint 里记录的旧路径。
- **git**：`git ls-files save` 0 个，`git ls-files results` 0 个（`.gitignore` 里有 `save/` 和 `results/`）。新建的 `runs/`、`experiments/`、`data/` 现在**没有被忽略**，迁移前要先改 `.gitignore`，否则约 58 GiB 会变成未跟踪文件。CI 的 `check_repo_conventions.py` 只检查 CLAUDE.md 软链接、`docs/ai/context` 规则和改动 .py 的 ruff，不受目录迁移影响。

---

## 5. 自动任务

- `crontab -l` 只有一条：每天 03:30 `flock` 运行 `scripts/daily_docs_maintenance.py`。它基于 `fork/main` 建临时 worktree，运行 `prune_ai_context.py`（只扫 git 跟踪的文件），再用 `claude -p` 压缩 AGENTS.md，最后调用 `ship_pr.py`。全程不读写 save/ 或 results/（已核对源码）。唯一的关联是：迁移后 AGENTS.md 里的新路径会被这个任务压缩或改写，需要留意。
- `systemctl --user list-timers`：0 个。当前没有训练或评价进程；GPU 上只有一个无关的 `bge-embed` 服务。

---

## 6. 建议的分组、命名与待决事项

### 6.1 命名规则（CSV 中 suggested_new_path 采用的规则）

- run：`runs/<YYYYMMDD>_<实验-配置>_<划分或数据集>_s<种子>/{README.md,train/,eval/}`。
  - 日期优先取 args.json 的 `created_at`，否则取最早文件的 mtime。
  - 配置以项目族开头，内部只用 `-`。
  - 步数默认不进名字；只有同配置、同划分、同种子同时存在多个步数时，非最长的那个加 `-5k`、`-200step`，最长的保持原名（这样能和 NTU2PForecast 的 `jitflow-J3-tmix`、`v2-FD2` 对齐）。
- 划分取值：
  - NTU2P：`original`、`subjval`、`subjval-fold{0,1,2}`
  - InterHuman：`interhuman`（150/30/120）
  - NTU 旧协议、CMDM、识别网络：`ntu120-o20p40`（窗口 60），调参划分为 `ntu120-o20p40-opt`
  - 上游：`chi3d`、`ntu`
- 评价：`runs/<run>/eval/<原评价目录标签>/<原文件名>`。标签取原目录路径（去掉 `ntu2p_` 前缀，`/` 换成 `_`）；顶层目录以 run 名开头的，只保留后缀（如 `val_step1000_ddim50`）。原文件名不变，便于对照历史文档。
- 实验：`experiments/<该组最早文件日期>_<组名>/<原相对路径>`。

### 6.2 各项目线示例

- **NTU2P**
  - `ntu2p_v2_A6-F-A5f0.05-A4-GH0.5-FD2_s0_10000` → `20260926_v2-FD2_original_s0`
  - `ntu2p_v2fold1_subjval_..._FD2_s0_10000` → `20260926_v2-FD2_subjval-fold1_s0`
  - `ntu2p_jitflow_subjval_J3-tmix_s0_5000` → `20261018_jitflow-J3-tmix-5k_subjval_s0`（10000 步的那个为 `20261018_jitflow-J3-tmix_subjval_s0`）
  - `ntu2p_residual_refiner_xyz_artic_rootdct_s2_5_dct1_root01_s2_10000` → `20260925_refiner-artic-rootdct_original_s2`
  - `ntu2p_graphdiff_subjval_F3_s0_200` → `20261014_graphdiff-F3-200step_subjval_s0`
- **InterHuman**
  - `p3_concat_h256_l2_s0_5000` → `20260603_ih-main-concat-h256-l2_interhuman_s0`
  - `p5_ablation_relation_noenc_all_s2_5000` → `20260603_ih-ablation-relation-noenc-all_interhuman_s2`
  - `p8_official_somoformer_xyz_h256_l6_dct30_s0_5000` → `20260614_ih-p8-official-somoformer-xyz-h256-l6-dct30_interhuman_s0`
  - `p9_jrt_xyz_h256_l4_s0_5000` → `20260615_ih-p9-jrt-xyz-h256-l4_interhuman_s0`
  - `save/interhuman/paper_config_l8_d512_accum64_50000_baseline` → `20260510_regennet-gen-paper-config-l8-d512-accum64-50000-baseline_interhuman_s10`
- **NTU旧协议**
  - `xyz_transformer_len60_o20_p40_h256_l3_s0_1000` → `20260623_xyz-transformer-h256-l3_ntu120-o20p40_s0`
  - `xyz_loss_stageD_formal_s0` → `20260709_xyz-loss-stageD-formal_ntu120-o20p40_s0`
  - `xyz_loss_optimal/stageA_lf_l050_f075_s1` → `20260709_xyz-loss-search-stageA-lf-l050-f075_ntu120-o20p40-opt_s1`
  - `xyz_loss_optimal_formal/stageA_lf_l050_f075_s1` → `20260709_xyz-loss-formal-stageA-lf-l050-f075_ntu120-o20p40-opt_s1`
- **CMDM**
  - `phase6_cmdm_decoder_len60_o20_p40_h256_l4_s0_5000` → `20260623_cmdm-decoder-h256-l4_ntu120-o20p40_s0`
  - `phase6d_high_noise_onestep_ft_h256_l4_s0_5100` → `20260623_cmdm-high-noise-onestep-ft_ntu120-o20p40_s0`
  - `p2_cmdm_decoder_len60_o20_p40_smoke` → `20260622_cmdm-decoder-smoke_ntu120-o20p40_s0`
- **识别网络**
  - `xyz_action_classifier_stageC_s0` → `20260709_xyz-action-cls-stageC_ntu120-o20p40_s0`
  - `phase6_action_classifier_generated_consistency_h256_b3_s0` → `20260623_rot6d-action-cls-generated-consistency-h256-b3_ntu120-o20p40_s0`
  - `xyz_loss_optimal/stageC_classifier_val_s0` → `20260709_xyz-action-cls-search-stageC-classifier-val_ntu120-o20p40-opt_s0`
- **其它**
  - `save/chi3d` → `20240714_upstream-chi3d-smplx-final-online-mask-cat_chi3d_s10`（low，见下）

### 6.3 风险最高、需要你决定的地方

1. **42.4 GiB 的 opt-only 文件**（120 个 run、1103 个文件）：没有 model 就是死数据。可以一并迁进 `train/`，也可以在迁移前删掉（需要像 08-22 那样明确授权并写记录）。删掉后 save 只剩约 4.3 GiB。
2. **11-27 的删除来源不明**：请确认是不是有意的（比如在别的会话或机器上执行的）。如果不是，被删的 ReGenNet 权重在本机无法恢复，只有 NTU2PForecast 里复制过的几份还在。
3. **缓存是否迁出 `results/`**：两个 xyz 序列缓存是 NTU2PForecast 的软链接目标。迁的话要同时改两个链接，并和 NTU2PForecast 自己的迁移排好先后；不迁的话，这两个目录就是规范之外的例外。
4. **存档里记录的路径**：args.json、checkpoint state、bank config 都存了旧路径字符串，graphdiff 和 trackb 有字符串相等检查。迁移后要么把检查改成比较 manifest 哈希、为旧路径做归一化，要么接受这些旧 checkpoint 只能存档、不能直接续评。
5. **跨 run 评价集合拆不拆**：周报 `ntu2p_weekly_20261012/eval`（16 个 run）、jitflow 各目录里的 FD2ref/FD2same、`v2_screen/fallback_diag`、`v2_final_gh/rootdct_eval`。按"每个 run 一个文件夹"的规则应该拆进各 run 的 `eval/`（CSV 现在就是这么做的），但拆开后复现对应的汇总页要跨多个 run 取文件。另一种做法是整组留在实验目录，run 的 README 只写链接。
6. **save 内的评价产物**：`eval_v2_*.json`、`ema/{val,test}_arrays_*.pt`（2.41 GiB）、`driver.log`、`metrics_val.json`。CSV 按 NTU2PForecast 的规则 5 原样留在 `train/`，以免驱动脚本的"已存在就跳过"逻辑失效。也可以挪到 `eval/`，需要决定。
7. **上游官方 args（`save/chi3d`、`save/ntu`）和 `results/chi3d_smoke`**：它们不是本项目训练的。CSV 暂时放在 `runs/` 和 `experiments/`（low），也可以改放 `archive/upstream/`。
8. **ReGenNet 是否完整迁移**：NTU2P 已迁出，ReGenNet 是存档；NTU2PForecast 的方案原本推荐只整理它自己。如果整理 ReGenNet，至少要：
   - 改 43 个 .py 的默认路径（建议集中到一个 `utils/paths.py`）；
   - 改 `.gitignore`；
   - 提交一张映射表（被 AGENTS.md 引用，否则会被每日清理删除）；
   - 清理两个带软链接的陈旧 worktree。
   如果只想要"看得懂"，也可以把 `save/`、`results/` 整体放进 `archive/`，加映射表，新训练再用新规则。
9. **命名与 NTU2PForecast 对齐**：同一批参照 run 在两个仓库的日期来源不一致（见第 3 节），统一前两边的名字会不同。
10. 其它小项：`ntu2p_trackb/original/folds`（510 MiB）没有 run 使用；`ntu2p_diffusion_o10_p50_xyz_cache_smoke` 是 smoke 缓存；`ntu2p_graphdiff_research` 是 175 MiB 的论文下载。这些可以考虑删掉或单独归档。迁移是同一文件系统内的 `mv`（/dev/sda2 剩 93 GiB），几乎瞬间完成。

---

## 附：CSV 说明

- 文件：`/tmp/claude-1000/-home-rpartx3080-CodeSpace-ReGenNet/c2187e36-ccaf-4d78-b1ed-4e274e841dfe/scratchpad/regennet_inventory.csv`，共 926 行：save 348 行，每个 run 目录一行，`xyz_loss_optimal{,_formal}` 按 trial 展开；results 578 行，粒度自适应：整个目录只属于一个 run 或一个实验时合成一行，混合目录拆到文件级。目录行的 `old_path` 以 `/` 结尾。
- 覆盖校验：save 和 results 的 5697 个文件都恰好被一行覆盖，`suggested_new_path` 没有重复。
- `has_checkpoint`：`yes` 表示有 model\*.pt；`opt_only` 表示只有 opt\*.pt；`no` 表示没有 .pt。只对 save 行填写。
- `created_date`：run 优先取 `args.created_at`，否则取目录内最早文件的 mtime；results 行取最早文件的 mtime。
- 生成脚本（只读）：`/tmp/claude-1000/-home-rpartx3080-CodeSpace-ReGenNet/c2187e36-ccaf-4d78-b1ed-4e274e841dfe/scratchpad/work/inventory.py`。
