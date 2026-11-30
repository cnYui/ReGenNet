"""项目目录约定与旧路径解析（2026-11-30 目录整理）。

- data/：本项目生成的缓存、manifest、折、残差库；dataset/、body_models/ 为原始数据，不动。
- runs/<YYYYMMDD>_<实验-配置>_<划分或数据集>_s<种子>/：每次训练一个文件夹，train/ 为训练脚本的 --save_dir，
  eval/ 为该 run 的评价，README.md 说明来历；runs/INDEX.md 是总索引。
- experiments/<YYYYMMDD>_<名称>/：跨多个 run 的汇总、对比、诊断与页面。

此前的 save/、results/ 已按逐文件映射表迁移（docs/ai/context/20261130-102000-workspace-reorganization-mapping-regennet.csv）。
历史文档、旧命令和旧脚本仍写旧路径；`resolve_legacy` 按映射表把它们解析到新位置，映射表外的新输出按同样约定落位。
"""

import csv
import glob
import os
import re
from datetime import datetime
from collections import Counter
from pathlib import Path

RUNS_DIR = "runs"
EXPERIMENTS_DIR = "experiments"
DATA_DIR = "data"
MAPPING_CSV = "docs/ai/context/20261130-102000-workspace-reorganization-mapping-regennet.csv"
LEGACY_ROOTS = ("save/", "results/")

_REPO = Path(__file__).resolve().parents[1]
_tables = None
# 映射表外的新输出在同一进程里只取一次日期，避免跨午夜后同一旧路径解析到两个 run
_fallback_names = {}


class LegacyAmbiguousError(ValueError):
    """旧父目录下的内容迁到了多个新位置，不能整体解析为一个目录。"""


def _is_root(ancestor):
    """save/、results/ 及其 forecasting/<数据集>/ 层：其下每个条目是独立的 run 或实验组。"""
    parts = ancestor.split("/")
    return (len(parts) <= 2 and parts[-1] in ("save", "results", "forecasting")) or (len(parts) == 3 and parts[1] == "forecasting")


def _load():
    """(按旧前缀长度降序的映射, 每个旧祖先目录对应的新位置)。

    祖先目录下的内容整体平移到同一处时取该处；分散到多处时，非根层取多数内容所在处（新文件跟着放），根层为 None。
    """
    global _tables
    if _tables is None:
        with open(_REPO / MAPPING_CSV, encoding="utf-8") as f:
            rows = [(r["old_path"], r["suggested_new_path"]) for r in csv.DictReader(f)]
        prefixes = sorted(rows, key=lambda item: len(item[0]), reverse=True)
        counts = {}
        for old, new in rows:
            old_n, new_n = old.rstrip("/"), new.rstrip("/")
            parts = old_n.split("/")
            for depth in range(1, len(parts)):
                ancestor = "/".join(parts[:depth])
                suffix = old_n[len(ancestor):]
                counts.setdefault(ancestor, Counter())[new_n[:-len(suffix)] if new_n.endswith(suffix) else None] += 1
        ancestors = {}
        for ancestor, counter in counts.items():
            kept = [(n, t) for t, n in counter.items() if t is not None]
            ancestors[ancestor] = None if _is_root(ancestor) or not kept else max(kept)[1]
        _tables = (prefixes, ancestors)
    return _tables


def _slug(text):
    return re.sub(r"[^A-Za-z0-9.-]+", "-", text).strip("-")


def _steps_suffix(steps):
    steps = int(steps)
    return "{}k".format(steps // 1000) if steps % 1000 == 0 and steps >= 1000 else "{}step".format(steps)


def _stable_name(kind, key, pattern, make):
    """同名产物已存在（任意日期）则复用，否则用今天的日期新建；进程内缓存保证一次运行只落一个目录。"""
    if (kind, key) not in _fallback_names:
        found = sorted(p for p in glob.glob(str(_REPO / pattern)) if re.fullmatch(r"\d{8}", os.path.basename(p)[:8]))
        _fallback_names[(kind, key)] = os.path.basename(found[-1]) if found else make(datetime.now().strftime("%Y%m%d"))
    return _fallback_names[(kind, key)]


def _legacy_run_name(dataset, name):
    """旧 run 名 <配置>_s<种子>[_<步数>] -> runs/ 下的规范名；旧名用步数区分版本，故步数保留为区分后缀。"""
    match = re.fullmatch(r"(.+?)_s(\d+)(?:_(\d+))?", name)
    config, seed, steps = (match.group(1), int(match.group(2)), match.group(3)) if match else (name, 0, None)
    config = _slug(config.replace("_", "-")) + ("-" + _steps_suffix(steps) if steps else "")
    if dataset == "interhuman":
        split = "interhuman"
    elif dataset == "ntu120_label":
        split = "subjval" if "subj" in name.lower() else "original"
    else:
        split = "legacy" if dataset in ("save", "results") else _slug(dataset.replace("_", "-"))
    return _stable_name("run", (config, split, seed), os.path.join(RUNS_DIR, "*_{}_{}_s{}".format(glob.escape(config), split, seed)),
                        lambda date: run_name(date, config, split, seed))


def _fallback(rel, parts, boundary):
    """映射表外（迁移后新产生）的旧式路径。boundary 是其下内容分散到多个 run/实验的最深旧祖先的层数。"""
    if boundary is None:
        boundary = 3 if len(parts) > 3 and parts[1] == "forecasting" else (2 if parts[0] == "save" else 1)
    if len(parts) <= boundary:
        raise LegacyAmbiguousError(rel)
    head, rest = parts[boundary], parts[boundary + 1:]
    if parts[0] == "save":
        return os.path.join(RUNS_DIR, _legacy_run_name(parts[boundary - 1], head), "train", *rest)
    group = _slug(head.replace("_", "-")) or "results"
    name = _stable_name("experiment", group, os.path.join(EXPERIMENTS_DIR, "*_{}".format(glob.escape(group))),
                        lambda date: "{}_{}".format(date, group))
    return os.path.join(EXPERIMENTS_DIR, name, *rest)


def resolve_legacy(path):
    """save/... 或 results/... -> 新位置；其它路径原样返回。

    旧根目录（如 save/forecasting/ntu120_label）下每个条目迁到不同 run，整体解析时抛 LegacyAmbiguousError：
    应先拼出完整旧路径再解析（`LegacyPath(root) / 名称` 或 `legacy_join`）。
    非根旧目录的内容分散到多处时，目录本身解析到多数内容所在处；迁到别处的单个文件仍须按完整旧路径解析。
    """
    text = str(path)
    absolute = os.path.isabs(text)
    rel = os.path.relpath(text, str(_REPO)) if absolute and text.startswith(str(_REPO)) else text
    rel = os.path.normpath(rel)
    if not rel.startswith(LEGACY_ROOTS) and rel not in ("save", "results"):
        return Path(path)
    prefixes, ancestors = _load()
    target = None
    for old, new in prefixes:
        if old.endswith("/"):
            if rel == old.rstrip("/") or rel.startswith(old):
                target = new.rstrip("/") + rel[len(old.rstrip("/")):]
                break
        elif rel == old:
            target = new
            break
    if target is None:
        parts = rel.split("/")
        boundary = None
        for depth in range(len(parts), 0, -1):
            ancestor = "/".join(parts[:depth])
            if ancestor not in ancestors:
                continue
            if ancestors[ancestor] is not None:
                target = ancestors[ancestor] + rel[len(ancestor):]
            else:
                boundary = depth
            break
        if target is None:
            try:
                target = _fallback(rel, parts, boundary)
            except LegacyAmbiguousError:
                raise LegacyAmbiguousError("{} 下的内容迁到了多个新位置，不能整体解析；请拼出完整旧路径后再解析".format(text)) from None
    return (_REPO / target) if absolute else Path(target)


def canonical_path(path):
    """解析旧路径并统一成相对仓库根的规范形式，用于比较迁移前后记录的路径。"""
    if path is None:
        return None
    resolved = os.path.normpath(str(resolve_legacy(path)))
    return os.path.relpath(resolved, str(_REPO)) if os.path.isabs(resolved) and resolved.startswith(str(_REPO) + os.sep) else resolved


def same_path(a, b):
    """迁移前后写法不同但指向同一文件的两个路径视为相同（如 args.json 里的旧 manifest 与新默认值）。"""
    return canonical_path(a) == canonical_path(b)


def legacy_join(root, *parts):
    """旧根目录拼接后再解析；root 可以是旧父目录（整体不可解析）或新路径。"""
    return str(resolve_legacy(os.path.join(getattr(root, "legacy_text", str(root)), *map(str, parts))))


def legacy_listdir(root):
    """旧父目录下的条目名：映射表里迁走的旧名，加上解析后仍存在的新条目。"""
    rel = os.path.normpath(getattr(root, "legacy_text", str(root)))
    prefix = rel.rstrip("/") + "/"
    names = {old[len(prefix):].split("/")[0] for old, _ in _load()[0] if old.startswith(prefix)}
    try:
        names.update(os.listdir(resolve_legacy(rel)))
    except (LegacyAmbiguousError, FileNotFoundError, NotADirectoryError):
        pass
    return sorted(n for n in names if n)


def run_name(date, config, split, seed):
    return "{}_{}_{}_s{}".format(date, config, split, int(seed))


def find_run(config, split, seed):
    """按 实验-配置/划分/种子 找已有 run（不看日期）；有多个时取日期最新的。"""
    matches = sorted(p for p in glob.glob(str(_REPO / RUNS_DIR / "*_{}_{}_s{}".format(glob.escape(config), split, int(seed))))
                     if re.fullmatch(r"\d{8}", os.path.basename(p)[:8]))
    return Path(os.path.relpath(matches[-1], str(_REPO))) if matches else None


def run_dir(config, split, seed, date=None, exist_ok=False):
    """新建 run 目录路径 runs/<日期>_<配置>_<划分>_s<种子>（日期默认今天）。

    同一配置、划分、种子已有 run 时默认报错，以免新版本写进旧 run；续训或给已有 run 补评价传 exist_ok=True，
    训练新版本则在配置后加区分后缀（如 -5k）。
    """
    found = find_run(config, split, seed)
    if found is not None:
        if not exist_ok:
            raise FileExistsError("已有 run {}：续训或补评价传 exist_ok=True；新版本请在配置后加区分后缀".format(found))
        return found
    return Path(RUNS_DIR) / run_name(date or datetime.now().strftime("%Y%m%d"), config, split, seed)


def _resolve_arg(value):
    try:
        return str(resolve_legacy(value))
    except LegacyAmbiguousError:
        return value  # 旧父目录（如 --save_root）保持原样，由使用处拼出完整路径后再解析


def resolve_legacy_args(args):
    """argparse 结果里的旧式路径就地解析，使历史文档里的命令无需改写。"""
    for key, value in vars(args).items():
        if isinstance(value, str) and value.startswith(LEGACY_ROOTS):
            setattr(args, key, _resolve_arg(value))
        elif isinstance(value, list) and any(isinstance(v, str) and v.startswith(LEGACY_ROOTS) for v in value):
            setattr(args, key, [_resolve_arg(v) if isinstance(v, str) and v.startswith(LEGACY_ROOTS) else v for v in value])
    return args


class LegacyPath(os.PathLike):
    """旧脚本用 `ROOT / "a" / "b"` 拼路径；累积到使用时再解析，属性与方法转交给解析后的 Path。"""

    def __init__(self, text):
        self.legacy_text = str(text)

    def __truediv__(self, other):
        return LegacyPath(self.legacy_text + "/" + str(other))

    def joinpath(self, *parts):
        return LegacyPath("/".join([self.legacy_text] + [str(p) for p in parts]))

    def __fspath__(self):
        return str(resolve_legacy(self.legacy_text))

    def __str__(self):
        return self.__fspath__()

    def __repr__(self):
        return "LegacyPath({!r})".format(self.legacy_text)

    def __getattr__(self, name):
        return getattr(resolve_legacy(self.legacy_text), name)
