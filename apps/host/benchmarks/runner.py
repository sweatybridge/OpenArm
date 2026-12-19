#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Unified runner & CLI for B601 X-Harness benchmarks (Offline & Semi-online tiers).

Usage:
    python examples/host/benchmarks/runner.py list
    python examples/host/benchmarks/runner.py doctor rebot_b601
    python examples/host/benchmarks/runner.py run --suite mock --task button_unmask_swap \
        --program examples/host/benchmarks/programs/reference_mock.py
    python examples/host/benchmarks/runner.py run --suite rebot_b601 --task A-01_flour_dough \
        --program examples/host/benchmarks/programs/reference_kitchen.py
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from benchmarks.contract import ProgramError, audit_program_source  # noqa: E402
from benchmarks.env import (  # noqa: E402
    BaseEpisode,
    MockB601Episode,
    RebotKitchenEpisode,
    RebotReplayEpisode,
    doctor_suite,
    list_suite_tasks,
    log_test_access,
)
from benchmarks.tasks import ADOPTION_SUITES, TEST_SEEDS, TRAIN_SEEDS  # noqa: E402


def load_policy_program(program_path: Path) -> Any:
    """Audit and instantiate a Policy class from a Python file."""
    source = program_path.read_text(encoding="utf-8")
    audit_program_source(source)
    ns: Dict[str, Any] = {}
    exec(compile(source, str(program_path), "exec"), ns, ns)  # noqa: S102
    policy_cls = ns.get("Policy")
    if policy_cls is None:
        raise ProgramError(f"{program_path} must define a `Policy` class with `get_action(self, obs)`")
    return policy_cls()


def run_episode(
    episode: BaseEpisode,
    policy_obj: Any,
    *,
    tier: str = "offline",
    rescue_fn: Optional[Callable[[Dict[str, Any], str], Dict[str, Any]]] = None,
    max_rescues: int = 3,
) -> Dict[str, Any]:
    """Execute one episode under X-Harness Offline (0 VLM calls) or Semi-online rescue."""
    rescues = 0
    error_msg: Optional[str] = None
    last_outcome: Dict[str, Any] = {}

    while not episode.over:
        obs = episode.observe()
        try:
            action = policy_obj.get_action(obs)
            last_outcome = episode.execute(action)
        except ProgramError as exc:
            if tier == "semi-online" and rescue_fn is not None and rescues < max_rescues:
                rescues += 1
                rescue_action = rescue_fn(obs, str(exc))
                try:
                    last_outcome = episode.execute(rescue_action)
                    continue
                except ProgramError as exc2:
                    error_msg = str(exc2)
                    break
            error_msg = str(exc)
            break

    return {
        "task": episode.task,
        "seed": episode.seed,
        "is_test": episode.is_test,
        "success": bool(episode.success),
        "steps": int(episode.steps),
        "tier": tier,
        "rescues": rescues,
        "error": error_msg,
        "last_outcome": last_outcome,
    }


def make_episode(
    suite: str,
    task: str,
    seed: int,
    *,
    split: str = "train",
    allow_test: bool = False,
    test_log: Optional[Path] = None,
    **kwargs: Any,
) -> BaseEpisode:
    is_test = split == "test"
    if is_test:
        if not allow_test:
            raise ProgramError("Held-out test split requires --allow-test / allow_test=True")
        if seed not in TEST_SEEDS:
            raise ProgramError(f"Seed {seed} is not in canonical TEST_SEEDS")
        log_test_access(test_log, suite, task, seed)
    else:
        if seed not in TRAIN_SEEDS:
            raise ProgramError(f"Seed {seed} is not in canonical TRAIN_SEEDS")

    if suite == "mock":
        return MockB601Episode(task, seed, is_test=is_test, **kwargs)
    if suite == "rebot_b601":
        return RebotKitchenEpisode(task, seed, is_test=is_test, **kwargs)
    raise ValueError(f"Suite {suite!r} requires an external simulator; run `doctor {suite}` for setup")


def _cmd_list() -> int:
    print(f"{'Stage':<6} {'Suite':<12} {'Tasks':<6} {'VLA?':<6} {'Status':<36} {'Name'}")
    print("-" * 96)
    for name, info in ADOPTION_SUITES.items():
        vla = "yes" if info["needs_vla"] else "no"
        print(
            f"{info['stage']:<6} {name:<12} {info['tasks']:<6} {vla:<6} "
            f"{info['status']:<36} {info['display_name']}"
        )
    return 0


def _cmd_doctor(suite: str) -> int:
    report = doctor_suite(suite)
    print(json.dumps(report, indent=2))
    return 0 if report["ready_locally"] else 2


def _cmd_run(args: argparse.Namespace) -> int:
    program_path = Path(args.program)
    if args.replay:
        ep = RebotReplayEpisode(
            Path(args.replay),
            is_test=(args.split == "test"),
            memory_removed=args.memory_removed,
            pixel_noise_std=args.pixel_noise,
        )
        policy_obj = load_policy_program(program_path)
        res = run_episode(ep, policy_obj, tier=args.tier)
        print(json.dumps(res, indent=2))
        return 0 if res["success"] else 1

    tasks = list_suite_tasks(args.suite) if args.task == "all" else (args.task,)
    seeds = (TEST_SEEDS if args.split == "test" else TRAIN_SEEDS)[: args.max_seeds]
    results: List[Dict[str, Any]] = []
    for task in tasks:
        for seed in seeds:
            ep = make_episode(
                args.suite,
                task,
                seed,
                split=args.split,
                allow_test=args.allow_test,
                test_log=Path(args.test_log) if args.test_log else None,
            )
            policy_obj = load_policy_program(program_path)
            results.append(run_episode(ep, policy_obj, tier=args.tier))

    solved = sum(1 for r in results if r["success"])
    summary = {"suite": args.suite, "split": args.split, "tier": args.tier, "solved": solved, "total": len(results), "results": results}
    print(json.dumps(summary, indent=2))
    return 0 if solved == len(results) else 1


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="reBot B601 X-Harness benchmark runner")
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("list", help="List adoption-order benchmarks")

    p_doc = sub.add_parser("doctor", help="Check local readiness for a suite")
    p_doc.add_argument("suite", choices=sorted(ADOPTION_SUITES))

    p_rec = sub.add_parser("record-sample", help="Generate a synthetic .npz replay episode")
    p_rec.add_argument("--out", required=True, help="Output .npz path")
    p_rec.add_argument("--task", default="A-01_flour_dough")

    p_run = sub.add_parser("run", help="Run a policy program on a suite or .npz replay")
    p_run.add_argument("--suite", default="rebot_b601", choices=["mock", "rebot_b601"])
    p_run.add_argument("--task", default="A-01_flour_dough", help="Task name or 'all'")
    p_run.add_argument("--program", required=True, help="Path to Policy .py file")
    p_run.add_argument("--split", default="train", choices=["train", "test"])
    p_run.add_argument("--allow-test", action="store_true", help="Required for held-out test seeds")
    p_run.add_argument("--test-log", default="", help="Optional JSONL audit log for test episodes")
    p_run.add_argument("--max-seeds", type=int, default=5)
    p_run.add_argument("--tier", default="offline", choices=["offline", "semi-online"])
    p_run.add_argument("--replay", default="", help="Optional .npz recording for offline replay")
    p_run.add_argument("--memory-removed", action="store_true")
    p_run.add_argument("--pixel-noise", type=float, default=0.0)

    args = parser.parse_args(argv)
    if args.cmd == "list":
        return _cmd_list()
    if args.cmd == "doctor":
        return _cmd_doctor(args.suite)
    if args.cmd == "record-sample":
        out = RebotReplayEpisode.write_sample_npz(Path(args.out), task=args.task)
        print(f"Wrote sample replay recording to {out}")
        return 0
    return _cmd_run(args)


if __name__ == "__main__":
    raise SystemExit(main())
