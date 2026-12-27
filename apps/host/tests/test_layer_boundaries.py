#!/usr/bin/env python3
"""Enforce one-way architectural layer boundaries across apps/host/{lib,gateway,cli,substrate}.

Layering contract:
  - `lib/`        is the shared bottom layer: must NEVER import from `gateway/` or `cli/`.
  - `cli/`        one-shot operator tools: must NEVER import from `gateway/`.
  - `substrate/`  production code (excluding `substrate/tests/` and `rebot_kinematics/`):
                  must NEVER import from `gateway/` or `cli/`.
  - `benchmarks/` & `apps/teleop/`: must NEVER import from `gateway/` or `cli/`.
  - Top-level module/package names across `lib/`, `gateway/`, and `cli/` must not collide.
"""
from __future__ import annotations

import ast
import unittest
from pathlib import Path

HOST_DIR = Path(__file__).resolve().parent.parent
REPO_DIR = HOST_DIR.parent.parent


def _layer_modules() -> dict[str, str]:
    buckets: dict[str, str] = {}
    for layer in ("lib", "gateway", "cli"):
        layer_dir = HOST_DIR / layer
        if not layer_dir.is_dir():
            continue
        for entry in sorted(layer_dir.iterdir()):
            if entry.name == "__pycache__":
                continue
            if entry.is_file() and entry.suffix == ".py":
                name = entry.stem
            elif entry.is_dir() and (entry / "__init__.py").is_file():
                name = entry.name
            else:
                continue
            buckets[name] = layer
    return buckets


def _top_level_imports(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8-sig"), filename=str(path))
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            imported.add(node.module.split(".")[0])
    return imported


def _find_violations(
    root: Path,
    buckets: dict[str, str],
    forbidden_layers: set[str],
    *,
    skip_dirs: tuple[str, ...] = (),
) -> list[str]:
    violations: list[str] = []
    if not root.is_dir():
        return violations
    for py in sorted(root.rglob("*.py")):
        rel = py.relative_to(REPO_DIR).as_posix()
        if any(f"/{d}/" in f"/{rel}" for d in skip_dirs):
            continue
        for mod in sorted(_top_level_imports(py)):
            target_layer = buckets.get(mod)
            if target_layer in forbidden_layers:
                violations.append(f"{rel} imports `{mod}` (from {target_layer}/)")
    return violations


class TestHostLayerBoundaries(unittest.TestCase):
    def test_no_module_name_collisions_across_layers(self) -> None:
        seen: dict[str, str] = {}
        collisions: list[str] = []
        for layer in ("lib", "gateway", "cli"):
            for entry in sorted((HOST_DIR / layer).iterdir()):
                if entry.name == "__pycache__":
                    continue
                if entry.is_file() and entry.suffix == ".py":
                    name = entry.stem
                elif entry.is_dir() and (entry / "__init__.py").is_file():
                    name = entry.name
                else:
                    continue
                if name in seen:
                    collisions.append(f"{name}: {seen[name]}/ and {layer}/")
                else:
                    seen[name] = layer
        self.assertEqual(collisions, [], "Duplicate module names across layers: " + "; ".join(collisions))

    def test_lib_never_imports_gateway_or_cli(self) -> None:
        buckets = _layer_modules()
        violations = _find_violations(HOST_DIR / "lib", buckets, {"gateway", "cli"})
        self.assertEqual(violations, [], "lib/ upward imports:\n  " + "\n  ".join(violations))

    def test_cli_never_imports_gateway(self) -> None:
        buckets = _layer_modules()
        violations = _find_violations(HOST_DIR / "cli", buckets, {"gateway"})
        self.assertEqual(violations, [], "cli/ -> gateway/ imports:\n  " + "\n  ".join(violations))

    def test_substrate_never_imports_gateway_or_cli(self) -> None:
        buckets = _layer_modules()
        violations = _find_violations(
            HOST_DIR / "substrate",
            buckets,
            {"gateway", "cli"},
            skip_dirs=("tests", "rebot_kinematics"),
        )
        self.assertEqual(violations, [], "substrate/ -> gateway|cli imports:\n  " + "\n  ".join(violations))

    def test_benchmarks_and_teleop_only_use_lib(self) -> None:
        buckets = _layer_modules()
        violations = _find_violations(HOST_DIR / "benchmarks", buckets, {"gateway", "cli"})
        teleop_dir = REPO_DIR / "apps" / "teleop"
        if teleop_dir.is_dir():
            violations += _find_violations(teleop_dir, buckets, {"gateway", "cli"})
        self.assertEqual(violations, [], "External consumers importing gateway|cli:\n  " + "\n  ".join(violations))


if __name__ == "__main__":
    unittest.main()
