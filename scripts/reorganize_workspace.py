"""按逐文件映射表把 save/、results/ 迁移到 runs/、experiments/、data/，并生成各 README 与索引。

映射表由 scripts/inventory_workspace_for_reorganization.py 只读盘点生成（每个文件恰被一行覆盖），
用户 2026-11-30 确认：全部迁移；只剩优化器状态（无 model 权重）的 run 删除 opt*.pt；缓存留在本仓库 data/caches/。
默认只检查不移动；`--apply` 执行。设计见 docs/ai/context/20261130-104500-workspace-reorganization-design-regennet.md。
"""

import argparse
import csv
import glob
import os
import re
from collections import Counter, OrderedDict
from datetime import datetime

import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # 直接按文件运行（不设 PYTHONPATH）时也能导入 utils.paths
from utils.paths import EXPERIMENTS_DIR, MAPPING_CSV, RUNS_DIR

GENERATED = "由 scripts/reorganize_workspace.py 于 {} 迁移时生成，可手动补充。"
DOCS = "docs/ai/context"


def load_rows():
    with open(MAPPING_CSV, encoding="utf-8") as f:
        return [OrderedDict(r) for r in csv.DictReader(f)]


def check(rows):
    missing = [r["old_path"] for r in rows if not os.path.lexists(r["old_path"].rstrip("/"))]
    exists = [r["suggested_new_path"] for r in rows if os.path.lexists(r["suggested_new_path"].rstrip("/"))]
    print("条目：", dict(Counter(r["kind"] for r in rows)), "；旧路径缺失 {}，新路径已存在 {}".format(len(missing), len(exists)))
    for item in (missing + exists)[:20]:
        print("  问题：", item)
    return not missing and not exists


def _busy():
    root = os.path.abspath(".")
    busy = []
    for pid in filter(str.isdigit, os.listdir("/proc")):
        try:
            if os.readlink("/proc/{}/cwd".format(pid)).startswith(root) and int(pid) != os.getpid():
                cmd = open("/proc/{}/cmdline".format(pid), "rb").read().replace(b"\0", b" ").decode(errors="replace")
                if "python" in cmd and "reorganize_workspace" not in cmd:
                    busy.append((pid, cmd[:120]))
        except OSError:
            continue
    return busy


def apply(rows):
    if _busy():
        raise SystemExit("有进程在本仓库运行，先停止：{}".format(_busy()))
    for row in rows:
        old, new = row["old_path"].rstrip("/"), row["suggested_new_path"].rstrip("/")
        os.makedirs(os.path.dirname(new), exist_ok=True)
        os.rename(old, new)
    removed = 0
    for row in rows:
        if row["kind"] == "run" and row["has_checkpoint"] == "opt_only":
            # 用户确认：model 权重已于 2026-11-27 有意删除，只剩优化器状态无法恢复模型，删除。
            for path in glob.glob(os.path.join(row["suggested_new_path"], "**", "opt*.pt"), recursive=True):
                os.remove(path)
                removed += 1
    for base in ("results", "save"):
        for root, _, _ in os.walk(base, topdown=False):
            if not os.listdir(root):
                os.rmdir(root)
    leftovers = [p for p in ("save", "results") if os.path.exists(p)]
    if leftovers:
        raise SystemExit("迁移后仍有残留：{}".format(leftovers))
    print("已删除 opt*.pt {} 个".format(removed))


def _docs():
    out = OrderedDict()
    for name in sorted(os.listdir(DOCS)):
        if name.endswith(".md") and "workspace-reorganization" not in name:
            with open(os.path.join(DOCS, name), encoding="utf-8") as f:
                out[name] = f.read()
    return out


def _hits(needles, docs, limit=6):
    needles = [n for n in needles if len(n) > 12]
    return sorted((name for name, text in docs.items() if any(n in text for n in needles)), reverse=True)[:limit]


# 只有 model*.pt 是可加载的权重；train/ 下的 val_arrays_*.pt 等是评价数组，opt*.pt 是优化器状态
WEIGHT_FILE = re.compile(r"model\d+\.pt")


def write_readmes(rows):
    stamp = datetime.now().strftime("%Y-%m-%d")
    docs = _docs()
    runs = OrderedDict()
    for row in rows:
        new = row["suggested_new_path"]
        if new.startswith(RUNS_DIR + "/"):
            runs.setdefault(new.split("/")[1], []).append(row)
    index = ["# 训练 run 索引", "", GENERATED.format(stamp), "",
             "命名：`<日期>_<实验-配置>_<划分或数据集>_s<种子>`。权重状态：08-22 清理后多数只剩参数与日志；"
             "11-27 用户删除 model 权重后只剩优化器状态的 run，其 opt*.pt 已在本次迁移中删除。", "",
             "| run | 项目线 | 实验组 | 划分 | 种子 | 权重 | 评价 | 旧路径 |", "|---|---|---|---|---:|---|---:|---|"]
    for name, items in sorted(runs.items()):
        run_rows = [r for r in items if r["kind"] == "run"]
        head = run_rows[0] if run_rows else items[0]
        train = os.path.join(RUNS_DIR, name, "train")
        weights = sorted(os.path.relpath(os.path.join(r, f), train) for r, _, fs in os.walk(train) for f in fs if WEIGHT_FILE.fullmatch(f))
        evals = [r for r in items if r["kind"] == "eval"]
        olds = [r["old_path"].rstrip("/") for r in items]
        lines = ["# " + name, "", GENERATED.format(stamp), "", "| 项 | 值 |", "|---|---|",
                 "| 项目线 | {} |".format(head["project_track"]), "| 实验组 | {} |".format(head["experiment_group"]),
                 "| 配置 | {} |".format(head["config"]), "| 划分/数据集 | {} |".format(head["split_or_dataset"]),
                 "| 种子 | {} |".format(head["seed"]),
                 "| 旧路径 | {} |".format("<br>".join("`{}`".format(o) for o in olds[:6]) + (" 等" if len(olds) > 6 else "")), "",
                 "## 目录", "",
                 "- `train/`：训练脚本的 `--save_dir` 原样内容。权重：{}。".format(
                     "、".join("`{}`".format(w) for w in weights[:8]) if weights else "无（已清理）")]
        if evals:
            lines.append("- `eval/`：本 run 的评价结果（{} 项），子目录名来自旧评价目录。".format(len(evals)))
        notes = sorted({r["note"] for r in items if r["note"]})
        if notes:
            lines += ["", "## 备注", ""] + ["- " + n for n in notes[:5]]
        related = _hits([os.path.basename(o) for o in olds], docs)
        lines += ["", "## 相关文档", ""] + (["- `{}/{}`".format(DOCS, d) for d in related] or ["- （未找到直接引用）"])
        with open(os.path.join(RUNS_DIR, name, "README.md"), "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")
        index.append("| [{0}]({0}/README.md) | {1} | {2} | {3} | {4} | {5} | {6} | `{7}` |".format(
            name, head["project_track"], head["experiment_group"], head["split_or_dataset"], head["seed"],
            "有" if weights else "无", len(evals), olds[0]))
    with open(os.path.join(RUNS_DIR, "INDEX.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(index) + "\n")

    exps = OrderedDict()
    for row in rows:
        new = row["suggested_new_path"]
        if new.startswith(EXPERIMENTS_DIR + "/"):
            exps.setdefault(new.split("/")[1], []).append(row)
    exp_index = ["# 实验索引（跨 run 的汇总、对比、诊断、页面）", "", GENERATED.format(stamp), "",
                 "| 实验 | 项目线 | 条目 | 旧路径 |", "|---|---|---:|---|"]
    for name, items in sorted(exps.items()):
        olds = [r["old_path"].rstrip("/") for r in items]
        related = _hits([os.path.basename(o) for o in olds], docs)
        lines = ["# " + name, "", GENERATED.format(stamp), "", "## 来自旧路径", ""]
        lines += ["- `{}`".format(o) for o in olds[:30]] + (["- ……共 {} 项".format(len(olds))] if len(olds) > 30 else [])
        lines += ["", "## 相关文档", ""] + (["- `{}/{}`".format(DOCS, d) for d in related] or ["- （未找到直接引用）"])
        with open(os.path.join(EXPERIMENTS_DIR, name, "README.md"), "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")
        exp_index.append("| [{0}]({0}/README.md) | {1} | {2} | `{3}` |".format(name, items[0]["project_track"], len(items), olds[0]))
    with open(os.path.join(EXPERIMENTS_DIR, "INDEX.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(exp_index) + "\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()
    rows = load_rows()
    if not check(rows):
        raise SystemExit("映射与磁盘不一致，未执行")
    if args.apply:
        apply(rows)
        write_readmes(rows)
        print("已迁移；README、runs/INDEX.md、experiments/INDEX.md 已生成")


if __name__ == "__main__":
    main()
