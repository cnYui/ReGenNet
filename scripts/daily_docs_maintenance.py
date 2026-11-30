#!/usr/bin/env python3
"""每日文档维护：清理 docs/ai/context 中的过期文档，经 PR 自动合并。

用法：python3 scripts/daily_docs_maintenance.py [--dry-run]
  --dry-run  清理照常在临时 worktree 中真实执行并列出待删文件，但不提交、不推送，worktree 结束即丢弃

流程：前置检查 → 基于 <remote>/main 建临时 worktree → prune_ai_context.py 清理
→ 校验改动只是 docs/ai/context/ 下的删除 → 提交 → ship_pr.py（本机审查、推送、CI 自动合并、同步本地 main）
→ 无论成败都移除 worktree 与临时分支。

只在临时 worktree 中改动，主工作区可能有并行会话的未提交工作，只在合并后由 ship_pr.py sync 快进。
2026-11-30 起入口 CLAUDE.md 只含目录与命名规范，不再每日压缩入口；原入口全文归档在
docs/ai/context/20261130-185622-claude-md-slimming-and-agents-md-archive-regennet.md。
由 crontab 每天调用，设计见 docs/ai/context/20260924-110849-daily-docs-maintenance-cron-design-and-plan.md。
"""
from __future__ import annotations

import argparse
import datetime
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import List, Tuple

from prune_ai_context import CONTEXT_DIR, DEFAULT_DAYS, prune
from ship_pr import MAIN, ShipError, main_remote, parse_github_slug, run, run_visible

REPO = Path(__file__).resolve().parent.parent
BRANCH_PREFIX = "chore/docs-maintenance-"
PR_FOOTER = "🤖 Generated with [Claude Code](https://claude.com/claude-code)"


def git(*args: str) -> str:
    return run("git", "-C", str(REPO), *args)


def pick_branch(remote: str, date: str) -> str:
    """同一天重跑时本地或远端可能留有同名分支，加序号避开。"""
    for n in range(1, 100):
        name = BRANCH_PREFIX + date + ("" if n == 1 else f"-{n}")
        local = run("git", "-C", str(REPO), "rev-parse", "--verify", "--quiet", f"refs/heads/{name}", check=False)
        if not local and not git("ls-remote", "--heads", remote, name):
            return name
    raise ShipError(f"{BRANCH_PREFIX}{date} 的序号已用尽")


def worktree_changes(tree: Path) -> List[Tuple[str, str]]:
    out = subprocess.run(["git", "-C", str(tree), "status", "--porcelain", "-z", "--untracked-files=all"],
                         check=True, capture_output=True).stdout.decode("utf-8")
    return [(entry[:2], entry[3:]) for entry in out.split("\0") if entry]


def unexpected_changes(changes: List[Tuple[str, str]]) -> List[str]:
    """只接受 docs/ai/context/ 下的文件删除。"""
    return [f"{code} {path}" for code, path in changes
            if not (path.startswith(CONTEXT_DIR) and code == " D")]


def ship(tree: Path, branch: str, today: str, pruned: str) -> None:
    title = f"chore: docs/ai/context 清理 ({today})"
    run("git", "-C", str(tree), "add", "-A", "--", CONTEXT_DIR)
    run("git", "-C", str(tree), "commit", "-q", "-m",
        f"{title}\n\n{pruned}\n\nCo-Authored-By: Claude <noreply@anthropic.com>")
    body = "\n".join([
        "每日文档维护（`scripts/daily_docs_maintenance.py`，crontab 触发）。", "",
        f"- {pruned}（被删文件可从 git 历史找回）", "", PR_FOOTER])
    # ship_pr.py 以当前目录为仓库，必须在 worktree 内以子进程运行
    code = subprocess.run([sys.executable, "scripts/ship_pr.py", "--title", title, "--body", body],
                          cwd=str(tree)).returncode
    if code != 0:
        raise ShipError(f"ship_pr.py 失败（exit={code}），PR 状态见上方输出；分支 {branch}")


def cleanup(tmp: Path, tree: Path, branch: str) -> None:
    run("git", "-C", str(REPO), "worktree", "remove", "--force", str(tree), check=False)
    run("git", "-C", str(REPO), "worktree", "prune", check=False)
    run("git", "-C", str(REPO), "branch", "-D", branch, check=False)
    shutil.rmtree(str(tmp), ignore_errors=True)


def maintain(dry_run: bool) -> None:
    now = datetime.datetime.now()
    today = now.strftime("%Y%m%d")
    print(f"== 每日文档维护 {now:%Y-%m-%d %H:%M:%S}{'（dry-run）' if dry_run else ''} ==", flush=True)

    os.chdir(str(REPO))  # ship_pr 的辅助函数以当前目录为仓库；cron 的起始目录不可依赖
    run("gh", "auth", "status")
    remote = main_remote()
    git("ls-remote", "--exit-code", remote, MAIN)
    if shutil.which("claude") is None:  # ship_pr.py 的本机审查要用
        raise ShipError("找不到 claude 命令")
    run_visible("git", "-C", str(REPO), "fetch", "-q", remote, MAIN)

    branch = pick_branch(remote, today)
    tmp = Path(tempfile.mkdtemp(prefix="regennet-docs-maintenance-"))
    tree = tmp / "repo"
    try:
        run_visible("git", "-C", str(REPO), "worktree", "add", "-q", "-b", branch, str(tree), f"{remote}/{MAIN}")
        print("\n== 清理 docs/ai/context ==", flush=True)
        cutoff, deleted = prune(tree, DEFAULT_DAYS, now.date(), dry_run=False)

        changes = worktree_changes(tree)
        problems = unexpected_changes(changes)
        if problems:
            raise ShipError("改动超出允许范围，未提交：\n" + "\n".join("  ✗ " + p for p in problems))
        if not changes:
            print("无过期文档，不建 PR")
            return
        pruned = f"清理：保留 {DEFAULT_DAYS} 天、截止 {cutoff}、删除 {len(deleted)} 个文件"
        print(f"\n{pruned}")
        if dry_run:
            print(run("git", "-C", str(tree), "status", "--short", "--", CONTEXT_DIR))
            print("dry-run：不提交、不推送")
            return
        ship(tree, branch, today, pruned)
        slug = parse_github_slug(git("remote", "get-url", remote))
        pr = run("gh", "pr", "list", "--repo", slug, "--head", branch, "--state", "all",
                 "--json", "url,state", "--jq", '.[0] | "\\(.url) \\(.state)"')
        print(f"\nPR：{pr}")
    finally:
        cleanup(tmp, tree, branch)
        print(f"已清理临时 worktree；本地 {MAIN} = {git('rev-parse', '--short', MAIN)}")


def main(argv: List[str]) -> int:
    parser = argparse.ArgumentParser(description="每日 docs/ai/context 清理")
    parser.add_argument("--dry-run", action="store_true",
                        help="在临时 worktree 中真实清理并列出待删文件，不提交、不推送，worktree 结束即丢弃")
    args = parser.parse_args(argv)
    # cron 把输出重定向到日志文件时是块缓冲，本脚本的输出会落到子进程（ship_pr.py、git）输出之后，日志顺序错乱
    sys.stdout.reconfigure(line_buffering=True)
    try:
        maintain(args.dry_run)
    except ShipError as error:
        print(f"✗ {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
