"""项目目录约定与旧路径解析（2026-11-30 目录整理）。

- data/：本项目生成的缓存、manifest、折、残差库；dataset/、body_models/ 为原始数据，不动。
- runs/<YYYYMMDD>_<实验-配置>_<划分或数据集>_s<种子>/：每次训练一个文件夹，train/ 为训练脚本的 --save_dir，
  eval/ 为该 run 的评价，README.md 说明来历；runs/INDEX.md 是总索引。
- experiments/<YYYYMMDD>_<名称>/：跨多个 run 的汇总、对比、诊断与页面。

此前的 save/、results/ 已按逐文件映射表迁移（docs/ai/context/20261130-102000-workspace-reorganization-mapping-regennet.csv）。
历史文档、旧命令和旧脚本仍写旧路径；`resolve_legacy` 按映射表把它们解析到新位置，映射表外的新输出按同样约定落位。
"""

import csv
import os
import re
from datetime import datetime
from pathlib import Path

RUNS_DIR = "runs"
EXPERIMENTS_DIR = "experiments"
DATA_DIR = "data"
MAPPING_CSV = "docs/ai/context/20261130-102000-workspace-reorganization-mapping-regennet.csv"
LEGACY_ROOTS = ("save/", "results/")

_REPO = Path(__file__).resolve().parents[1]
_prefixes = None


def _load():
    """(旧前缀, 新前缀) 按旧前缀长度降序，最长前缀优先。"""
    global _prefixes
    if _prefixes is None:
        with open(_REPO / MAPPING_CSV, encoding="utf-8") as f:
            rows = [(r["old_path"], r["suggested_new_path"]) for r in csv.DictReader(f)]
        _prefixes = sorted(rows, key=lambda item: len(item[0]), reverse=True)
    return _prefixes


def _slug(text):
    return re.sub(r"[^A-Za-z0-9.-]+", "-", text).strip("-")


def resolve_legacy(path):
    """save/... 或 results/... -> 新位置；其它路径原样返回。"""
    text = str(path)
    absolute = os.path.isabs(text)
    rel = os.path.relpath(text, str(_REPO)) if absolute and text.startswith(str(_REPO)) else text
    rel = os.path.normpath(rel)
    if not rel.startswith(LEGACY_ROOTS) and rel not in ("save", "results"):
        return Path(path)
    for old, new in _load():
        if old.endswith("/"):
            if rel == old.rstrip("/") or rel.startswith(old):
                target = new.rstrip("/") + rel[len(old.rstrip("/")):]
                return (_REPO / target) if absolute else Path(target)
        elif rel == old:
            return (_REPO / new) if absolute else Path(new)
    # 映射表外（迁移后新产生）的旧式路径：save/<...>/<run> -> runs/<今天>_<旧名>_legacy_s0/train，results/<a>/... -> experiments/<今天>_<a>/...
    parts = rel.split("/")
    today = datetime.now().strftime("%Y%m%d")
    if parts[0] == "save":
        run_index = 3 if len(parts) > 3 and parts[1] in ("forecasting",) else 2
        if len(parts) <= run_index:
            target = RUNS_DIR
        else:
            name = _slug(parts[run_index])
            target = os.path.join(RUNS_DIR, "{}_{}_legacy_s0".format(today, name), "train", *parts[run_index + 1:])
    else:
        head = 3 if len(parts) > 3 and parts[1] == "forecasting" else 1
        group = _slug("-".join(parts[head:head + 1])) or "results"
        target = os.path.join(EXPERIMENTS_DIR, "{}_{}".format(today, group), *parts[head + 1:])
    return (_REPO / target) if absolute else Path(target)


def run_name(date, config, split, seed):
    return "{}_{}_{}_s{}".format(date, config, split, int(seed))


def find_run(config, split, seed):
    """按 实验-配置/划分/种子 找已有 run（不看日期）；有多个时取日期最新的。"""
    import glob
    matches = sorted(p for p in glob.glob(str(_REPO / RUNS_DIR / "*_{}_{}_s{}".format(glob.escape(config), split, int(seed))))
                     if re.fullmatch(r"\d{8}", os.path.basename(p)[:8]))
    return Path(os.path.relpath(matches[-1], str(_REPO))) if matches else None


def run_dir(config, split, seed, date=None):
    """已有同名 run 则复用，否则新建 runs/<日期>_<配置>_<划分>_s<种子>（日期默认今天）。"""
    found = find_run(config, split, seed)
    return found if found is not None else Path(RUNS_DIR) / run_name(date or datetime.now().strftime("%Y%m%d"), config, split, seed)


def resolve_legacy_args(args):
    """argparse 结果里的旧式路径就地解析，使历史文档里的命令无需改写。"""
    for key, value in vars(args).items():
        if isinstance(value, str) and value.startswith(LEGACY_ROOTS):
            setattr(args, key, str(resolve_legacy(value)))
        elif isinstance(value, list) and any(isinstance(v, str) and v.startswith(LEGACY_ROOTS) for v in value):
            setattr(args, key, [str(resolve_legacy(v)) if isinstance(v, str) else v for v in value])
    return args


class LegacyPath(os.PathLike):
    """旧脚本用 `ROOT / "a" / "b"` 拼路径；累积到使用时再解析，属性与方法转交给解析后的 Path。"""

    def __init__(self, text):
        self._text = str(text)

    def __truediv__(self, other):
        return LegacyPath(self._text + "/" + str(other))

    def __fspath__(self):
        return str(resolve_legacy(self._text))

    def __str__(self):
        return self.__fspath__()

    def __repr__(self):
        return "LegacyPath({!r} -> {!r})".format(self._text, self.__fspath__())

    def __getattr__(self, name):
        return getattr(resolve_legacy(self._text), name)
