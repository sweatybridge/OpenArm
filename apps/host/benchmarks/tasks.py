#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Task tables and canonical seed splits for the 3-stage X-Harness adoption order.

Stage 1: `mock` (CPU smoke test) + `maniskill` (14 tasks, 3D motion primitives only)
Stage 2: `simpler` (4 WidowX 6-DOF Bridge tasks) + `robocasa` (37 fixed-base kitchen tasks)
Stage 3: `rebot_b601` (all 15 kitchen mess-cleaning scenarios from manuals/)

Keep this module free of simulator imports so `list`, `doctor`, and unit tests
run on any CPU machine.
"""

from __future__ import annotations

from typing import Dict, Tuple

# Canonical disjoint splits (matching x-as-policies protocol)
TRAIN_SEEDS: Tuple[int, ...] = tuple(range(1000, 1005))
TEST_SEEDS: Tuple[int, ...] = tuple(range(20))

# Standard dock tools (manuals/README.md) — all < 300 g, 20 mm handle
TOOLS: Dict[str, Dict[str, object]] = {
    "T1": {"name": "Soft brush (60 mm)", "mass_kg": 0.14, "use": "Dry flour, crumbs, dust"},
    "T2": {"name": "Cellulose sponge", "mass_kg": 0.12, "use": "Damp wiping, blotting"},
    "T3": {"name": "Microfibre cloth", "mass_kg": 0.11, "use": "Final wipe, grease, vertical tile"},
    "T4": {"name": "Silicone scraper", "mass_kg": 0.16, "use": "Cooled grease, dried sauce"},
    "T5": {"name": "Crevice vacuum nozzle (12 mm)", "mass_kg": 0.19, "use": "Grounds, crumbs, fragments"},
    "T6": {"name": "Disposable pad holder", "mass_kg": 0.13, "use": "Soapy water, raw egg, wine"},
    "T7": {"name": "Detail brush (15 mm)", "mass_kg": 0.10, "use": "Grout lines, board grooves"},
    "T8": {"name": "Squeegee (100 mm)", "mass_kg": 0.18, "use": "Splashback, glass-top hob"},
}

# ---------------------------------------------------------------------------
# Stage 1A: Pure-CPU mock smoke tasks (mirrors x-as-policies/benchmarks/mock)
# ---------------------------------------------------------------------------
MOCK_TASKS: Dict[str, Dict[str, object]] = {
    "pick_cube": {
        "robot": "b601_mock",
        "horizon": 24,
        "instruction": "Pick up the red cube on the counter and lift it at least 12 cm above the table.",
    },
    "push_to_goal": {
        "robot": "b601_mock",
        "horizon": 24,
        "instruction": "Push the blue block into the green target zone on the worktop.",
    },
    "button_unmask_swap": {
        "robot": "b601_mock",
        "horizon": 24,
        "instruction": "Remember which cup covers the target after the swap, then move to the right cup.",
    },
}

# ---------------------------------------------------------------------------
# Stage 1B: ManiSkill3 (14 tasks — 3D motion primitives only, no VLA needed)
# ---------------------------------------------------------------------------
MANISKILL_TASKS: Tuple[str, ...] = (
    "StackCube-v1",
    "PullCubeTool-v1",
    "PushT-v1",
    "PegInsertionSide-v1",
    "PickCube-v1",
    "PushCube-v1",
    "PullCube-v1",
    "PlaceSphere-v1",
    "LiftPegUpright-v1",
    "PokeCube-v1",
    "RollBall-v1",
    "PlugCharger-v1",
    "PickSingleYCB-v1",
    "DrawTriangle-v1",
)

# ---------------------------------------------------------------------------
# Stage 2A: SimplerEnv Bridge / WidowX 250 (4 fixed-base 6-DOF tasks)
# ---------------------------------------------------------------------------
SIMPLER_WIDOWX_TASKS: Tuple[str, ...] = (
    "bridge_spoon",
    "bridge_carrot",
    "bridge_stack",
    "bridge_eggplant",
)

# ---------------------------------------------------------------------------
# Stage 2B: RoboCasa365 (37 fixed-base kitchen tasks)
# ---------------------------------------------------------------------------
ROBOCASA_FIXED_BASE_TASKS: Tuple[str, ...] = (
    "PickPlaceCounterToCabinet",
    "PickPlaceCabinetToCounter",
    "PickPlaceCounterToSink",
    "PickPlaceSinkToCounter",
    "PickPlaceCounterToMicrowave",
    "PickPlaceMicrowaveToCounter",
    "PickPlaceCounterToStove",
    "PickPlaceStoveToCounter",
    "OpenSingleDoor",
    "CloseSingleDoor",
    "OpenDoubleDoor",
    "CloseDoubleDoor",
    "OpenDrawer",
    "CloseDrawer",
    "TurnOnSinkFaucet",
    "TurnOffSinkFaucet",
    "TurnSinkSpout",
    "TurnOnStove",
    "TurnOffStove",
    "TurnOnMicrowave",
    "TurnOffMicrowave",
    "CoffeeSetupMug",
    "CoffeeServeMug",
    "CoffeePressButton",
    "PreSoakPan",
    "KettleBoiling",
    "PrepareCoffee",
    "ArrangeTea",
    "BreadSelection",
    "CategorizeCondiments",
    "CleanMicrowave",
    "ClearSink",
    "DefrostByCategory",
    "DryDishes",
    "HeatMug",
    "WashFruit",
    "WipeCounter",
)

# ---------------------------------------------------------------------------
# Stage 3: reBot B601 15 Kitchen Mess-Cleaning Scenarios (manuals/README.md)
# ---------------------------------------------------------------------------
KITCHEN_TASKS: Dict[str, Dict[str, object]] = {
    # Layout A — End-of-Run Sink Station (galley)
    "A-01_flour_dough": {
        "layout": "A",
        "title": "Flour & dough film",
        "robot": "b601_kitchen",
        "tools": ("T1", "T2"),
        "zone_radius_m": (0.40, 0.58),
        "default_target_xyz": (0.46, 0.14, 0.02),
        "force_cap_n": 5.0,
        "hob_interlock": False,
        "inverted": False,
        "horizon": 30,
        "instruction": "Sweep flour film on the prep board with T1 soft brush, then damp-wipe with T2 sponge and return tools.",
    },
    "A-02_coffee_grounds": {
        "layout": "A",
        "title": "Coffee grounds",
        "robot": "b601_kitchen",
        "tools": ("T5",),
        "zone_radius_m": (0.30, 0.45),
        "default_target_xyz": (0.36, -0.10, 0.02),
        "force_cap_n": 5.0,
        "hob_interlock": False,
        "inverted": False,
        "horizon": 24,
        "instruction": "Pick T5 crevice vacuum nozzle, vacuum coffee grounds around the grinder, and return T5 to dock.",
    },
    "A-03_eggshell_fragments": {
        "layout": "A",
        "title": "Eggshell fragments",
        "robot": "b601_kitchen",
        "tools": ("T2",),
        "zone_radius_m": (0.26, 0.40),
        "default_target_xyz": (0.32, 0.12, 0.02),
        "force_cap_n": 5.0,
        "hob_interlock": False,
        "inverted": False,
        "horizon": 28,
        "instruction": "Pick eggshell fragments with parallel jaw into waste, then blot yolk with T2 sponge.",
    },
    "A-04_soapy_puddle": {
        "layout": "A",
        "title": "Soapy puddle on drainboard",
        "robot": "b601_kitchen",
        "tools": ("T6", "T3"),
        "zone_radius_m": (0.15, 0.35),
        "default_target_xyz": (0.28, -0.12, 0.02),
        "force_cap_n": 5.0,
        "hob_interlock": False,
        "inverted": False,
        "horizon": 30,
        "instruction": "Blot soapy puddle on the drainboard with T6 disposable pad, then dry-wipe with T3 cloth.",
    },
    "A-05_splashback_grease": {
        "layout": "A",
        "title": "Grease on splashback return",
        "robot": "b601_kitchen",
        "tools": ("T3", "T8"),
        "zone_radius_m": (0.43, 0.56),
        "default_target_xyz": (0.48, 0.10, 0.22),
        "force_cap_n": 3.0,
        "hob_interlock": False,
        "inverted": False,
        "horizon": 30,
        "instruction": "Wipe vertical splashback grease with T3 cloth, then finish with T8 squeegee at <=3 N.",
    },
    # Layout B — Corner Bay (L-shaped; hob overlaps working disc -> heat lockout)
    "B-01_cooled_grease_ring": {
        "layout": "B",
        "title": "Cooled grease ring on hob",
        "robot": "b601_kitchen",
        "tools": ("T4", "T3"),
        "zone_radius_m": (0.46, 0.51),
        "default_target_xyz": (0.48, 0.05, 0.03),
        "hob_center_xy": (0.48, 0.05),
        "force_cap_n": 3.0,
        "hob_interlock": True,
        "inverted": False,
        "horizon": 30,
        "instruction": "Verify hob is <40 C and gas locked out; scrape cooled grease ring with T4, then wipe with T3 (abort if hot).",
    },
    "B-02_tomato_sauce_tile": {
        "layout": "B",
        "title": "Tomato sauce on splashback",
        "robot": "b601_kitchen",
        "tools": ("T3", "T7"),
        "zone_radius_m": (0.50, 0.59),
        "default_target_xyz": (0.52, -0.15, 0.20),
        "hob_center_xy": (0.48, 0.35),
        "force_cap_n": 5.0,
        "hob_interlock": True,
        "inverted": False,
        "horizon": 30,
        "instruction": "Wipe tomato splatter with damp T3 cloth, detail grout lines with T7 brush, and return tools.",
    },
    "B-03_onion_skins": {
        "layout": "B",
        "title": "Onion skins & peels",
        "robot": "b601_kitchen",
        "tools": ("T5",),
        "zone_radius_m": (0.15, 0.35),
        "default_target_xyz": (0.28, -0.15, 0.02),
        "hob_center_xy": (0.48, 0.35),
        "force_cap_n": 5.0,
        "hob_interlock": True,
        "inverted": False,
        "horizon": 26,
        "instruction": "Pick large onion skins with jaw, then vacuum <5 mm fragments with T5 nozzle.",
    },
    "B-04_raw_egg_spill": {
        "layout": "B",
        "title": "Raw egg on sink deck",
        "robot": "b601_kitchen",
        "tools": ("T6",),
        "zone_radius_m": (0.22, 0.35),
        "default_target_xyz": (0.30, -0.10, 0.02),
        "hob_center_xy": (0.48, 0.35),
        "force_cap_n": 5.0,
        "hob_interlock": True,
        "inverted": False,
        "horizon": 26,
        "instruction": "Clear raw egg spill using T6 disposable pad and flag for human biohazard verification.",
    },
    "B-05_paprika_spill": {
        "layout": "B",
        "title": "Paprika spill",
        "robot": "b601_kitchen",
        "tools": ("T1", "T3"),
        "zone_radius_m": (0.30, 0.38),
        "default_target_xyz": (0.34, -0.06, 0.02),
        "hob_center_xy": (0.48, 0.35),
        "force_cap_n": 5.0,
        "hob_interlock": True,
        "inverted": False,
        "horizon": 30,
        "instruction": "Sweep dry paprika with T1 soft brush, then wipe residual dust with T3 cloth.",
    },
    # Layout C — Overhead Island Boom (inverted mount; payload derated to 1.0 kg)
    "C-01_flour_dust": {
        "layout": "C",
        "title": "Flour dust",
        "robot": "b601_kitchen",
        "tools": ("T1",),
        "zone_radius_m": (0.18, 0.50),
        "default_target_xyz": (0.35, 0.12, 0.02),
        "force_cap_n": 5.0,
        "hob_interlock": False,
        "inverted": True,
        "horizon": 24,
        "instruction": "Sweep flour dust across the central island prep disc with tethered T1 soft brush.",
    },
    "C-02_breadcrumbs": {
        "layout": "C",
        "title": "Breadcrumbs",
        "robot": "b601_kitchen",
        "tools": ("T5", "T1"),
        "zone_radius_m": (0.18, 0.50),
        "default_target_xyz": (0.36, -0.14, 0.02),
        "force_cap_n": 5.0,
        "hob_interlock": False,
        "inverted": True,
        "horizon": 30,
        "instruction": "Vacuum island breadcrumbs with tethered T5 crevice nozzle, then brush sweep with T1.",
    },
    "C-03_honey_drizzle": {
        "layout": "C",
        "title": "Honey drizzle",
        "robot": "b601_kitchen",
        "tools": ("T3",),
        "zone_radius_m": (0.18, 0.45),
        "default_target_xyz": (0.32, 0.08, 0.02),
        "force_cap_n": 5.0,
        "hob_interlock": False,
        "inverted": True,
        "horizon": 24,
        "instruction": "Wipe sticky honey drizzle on island counter with warm damp T3 cloth.",
    },
    "C-04_red_wine_spill": {
        "layout": "C",
        "title": "Red wine spill",
        "robot": "b601_kitchen",
        "tools": ("T6", "T3"),
        "zone_radius_m": (0.20, 0.48),
        "default_target_xyz": (0.38, -0.08, 0.02),
        "force_cap_n": 5.0,
        "hob_interlock": False,
        "inverted": True,
        "horizon": 30,
        "instruction": "Absorb red wine spill with T6 pad, then finish with neutral T3 cloth.",
    },
    "C-05_vegetable_trimmings": {
        "layout": "C",
        "title": "Vegetable trimmings",
        "robot": "b601_kitchen",
        "tools": ("T5",),
        "zone_radius_m": (0.20, 0.48),
        "default_target_xyz": (0.34, 0.16, 0.02),
        "force_cap_n": 5.0,
        "hob_interlock": False,
        "inverted": True,
        "horizon": 26,
        "instruction": "Pick vegetable trimmings with parallel jaw, then vacuum <5 mm bits with T5 nozzle.",
    },
}

# Adoption-order catalog for `list` and `doctor`
ADOPTION_SUITES: Dict[str, Dict[str, object]] = {
    "mock": {
        "stage": 1,
        "display_name": "B601 Mock Tabletop (CPU)",
        "robot": "reBot B601-RS (kinematic mock)",
        "engine": "pure numpy",
        "tasks": len(MOCK_TASKS),
        "needs_vla": False,
        "status": "Verified (CPU)",
        "env_vars": (),
        "imports": ("numpy",),
    },
    "maniskill": {
        "stage": 1,
        "display_name": "ManiSkill3 (3D primitives)",
        "robot": "Franka Panda -> B601 primitives",
        "engine": "SAPIEN 3",
        "tasks": len(MANISKILL_TASKS),
        "needs_vla": False,
        "status": "Adapter ready (needs external sim)",
        "env_vars": ("XHARNESS_PERCEPTION_URL",),
        "imports": ("mani_skill", "mplib", "gymnasium"),
    },
    "simpler": {
        "stage": 2,
        "display_name": "SimplerEnv (Bridge / WidowX 6-DOF)",
        "robot": "WidowX 250 (6-DOF)",
        "engine": "SAPIEN 2 (ManiSkill2_real2sim)",
        "tasks": len(SIMPLER_WIDOWX_TASKS),
        "needs_vla": True,
        "status": "Adapter ready (needs external sim + policy)",
        "env_vars": ("XHARNESS_POLICY_URL", "XHARNESS_PERCEPTION_URL"),
        "imports": ("simpler_env", "sapien"),
    },
    "robocasa": {
        "stage": 2,
        "display_name": "RoboCasa365 (37 fixed-base kitchen)",
        "robot": "PandaOmron (fixed base)",
        "engine": "robosuite + MuJoCo",
        "tasks": len(ROBOCASA_FIXED_BASE_TASKS),
        "needs_vla": True,
        "status": "Adapter ready (needs external sim + policy)",
        "env_vars": ("XHARNESS_POLICY_URL", "XHARNESS_PERCEPTION_URL"),
        "imports": ("robocasa", "robosuite", "mujoco"),
    },
    "rebot_b601": {
        "stage": 3,
        "display_name": "reBot B601 Kitchen (15 messes + replay)",
        "robot": "reBot B601-RS (6+1 DOF)",
        "engine": "rebot_ik (numpy) / .npz replay / live HTTP",
        "tasks": len(KITCHEN_TASKS),
        "needs_vla": False,
        "status": "Verified (CPU + Replay + Gated Live)",
        "env_vars": (),
        "imports": ("numpy",),
    },
}
