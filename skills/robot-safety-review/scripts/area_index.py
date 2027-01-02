#!/usr/bin/env python3
"""Emit a canonical, production-only file and line-range index for OpenArm safety audits.

Usage:
  python3 skills/robot-safety-review/scripts/area_index.py
  python3 skills/robot-safety-review/scripts/area_index.py --since <git-ref>
  python3 skills/robot-safety-review/scripts/area_index.py --area edge-b601

Outputs sorted production files with line cutoffs before `#[cfg(test)]` in Rust files,
excluding test suites, build artifacts, and non-control files so fresh-eyes auditors
avoid exploration turns and read in deterministic cache-friendly order.
"""
from __future__ import annotations

import argparse
import re
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]

AREAS: dict[str, dict] = {
    "edge-b601": {
        "tier": "T0",
        "roots": ["apps/edge-b601/src"],
        "exts": {".rs"},
        "disjoint_partitions": None,
    },
    "edge-so101": {
        "tier": "T0",
        "roots": ["apps/edge-so101/src"],
        "exts": {".rs"},
        "disjoint_partitions": None,
    },
    "teleop": {
        "tier": "T1/T2/T3",
        "roots": ["apps/teleop/app", "apps/teleop/web"],
        "exts": {".py", ".js", ".html"},
        "disjoint_partitions": None,
    },
    "host-gateway": {
        "tier": "T1/T2",
        "roots": ["apps/host/gateway", "apps/host/web"],
        "exts": {".py", ".js", ".html"},
        "disjoint_partitions": {
            "planner": ["apps/host/gateway/planner", "apps/host/gateway/planner_server.py"],
            "capture": ["apps/host/gateway/capture", "apps/host/gateway/capture_server.py", "apps/host/gateway/library.py", "apps/host/gateway/runtime_tools.py"],
            "web": ["apps/host/web"],
        },
    },
    "host-substrate-lib": {
        "tier": "T1",
        "roots": ["apps/host/substrate", "apps/host/lib"],
        "exts": {".py", ".sql", ".rs"},
        "disjoint_partitions": {
            "substrate": ["apps/host/substrate"],
            "lib": ["apps/host/lib"],
        },
    },
}

SKIP_DIR_NAMES = {
    "tests",
    "test",
    "__pycache__",
    "target",
    "node_modules",
    ".pytest_cache",
    "benchmarks",
}

CFG_TEST_RE = re.compile(r"^#\[cfg\(test\)\]\s*$")
MOD_TEST_RE = re.compile(r"^(?:pub\s+)?mod\s+\w+\s*\{")


def prod_line_range(path: Path) -> tuple[int, int]:
    """Return `(prod_end_line, total_lines)` where `prod_end_line` stops before `#[cfg(test)] mod ...`."""
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    total = len(lines)
    if path.suffix == ".rs":
        for idx, line in enumerate(lines, start=1):
            if CFG_TEST_RE.match(line):
                # Look ahead past blank/attribute lines for a top-level `mod ... {`.
                for nxt in lines[idx : idx + 4]:
                    stripped = nxt.strip()
                    if not stripped or stripped.startswith("#["):
                        continue
                    if MOD_TEST_RE.match(stripped):
                        return max(1, idx - 1), total
                    break
    return total, total


def collect_files(roots: list[str], exts: set[str]) -> list[Path]:
    found: set[Path] = set()
    for rel in roots:
        target = REPO_ROOT / rel
        if not target.exists():
            continue
        if target.is_file():
            if target.suffix in exts:
                found.add(target)
            continue
        for p in target.rglob("*"):
            if not p.is_file() or p.suffix not in exts:
                continue
            if any(part in SKIP_DIR_NAMES for part in p.relative_to(REPO_ROOT).parts):
                continue
            if p.name.startswith("test_") or p.name.endswith("_test.py"):
                continue
            found.add(p)
    return sorted(found, key=lambda p: str(p.relative_to(REPO_ROOT)))


def dirty_files_since(git_ref: str) -> set[str]:
    cmd = ["git", "diff", "--name-only", f"{git_ref}..HEAD"]
    res = subprocess.run(cmd, cwd=REPO_ROOT, capture_output=True, text=True, check=False)
    changed = {line.strip() for line in res.stdout.splitlines() if line.strip()}
    # Also include uncommitted working-tree changes.
    wt = subprocess.run(
        ["git", "status", "--porcelain"], cwd=REPO_ROOT, capture_output=True, text=True, check=False
    )
    for line in wt.stdout.splitlines():
        if len(line) > 3:
            changed.add(line[3:].strip())
    return changed


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--area", choices=sorted(AREAS.keys()), help="Only index one area")
    parser.add_argument("--since", help="Git ref/SHA to mark dirty vs clean areas")
    args = parser.parse_args()

    dirty = dirty_files_since(args.since) if args.since else None
    selected = [args.area] if args.area else list(AREAS.keys())

    for name in selected:
        cfg = AREAS[name]
        files = collect_files(cfg["roots"], cfg["exts"])
        rel_files = [str(p.relative_to(REPO_ROOT)) for p in files]
        status = ""
        if dirty is not None:
            touched = [r for r in rel_files if r in dirty]
            status = f" [DIRTY: {len(touched)} file(s)]" if touched else " [UNMODIFIED]"

        total_prod = 0
        entries: list[tuple[str, int, int]] = []
        for p, rel in zip(files, rel_files):
            prod_end, total = prod_line_range(p)
            total_prod += prod_end
            entries.append((rel, prod_end, total))

        print(f"## {name} ({cfg['tier']}) — {len(entries)} files, {total_prod} prod lines{status}")
        for rel, prod_end, total in entries:
            marker = "*" if (dirty is not None and rel in dirty) else " "
            if prod_end < total:
                print(f"  {marker} {rel}:1-{prod_end}  (skipped tests {prod_end + 1}-{total})")
            else:
                print(f"  {marker} {rel}:1-{total}")
        if cfg["disjoint_partitions"]:
            parts = ", ".join(cfg["disjoint_partitions"].keys())
            print(f"  Disjoint partitions (if splitting): {parts}")
        print()
    return 0


if __name__ == "__main__":
    sys.exit(main())
