# X-Harness Benchmarks for reBot B601-RS

`examples/host/benchmarks/` adopts the evaluation structure and safety discipline
of [`google-research/x-as-policies`](https://github.com/google-research/x-as-policies)
for the fixed-base 6+1 DOF **reBot B601-RS** arm in three stages.

## Adoption order

| Stage | Suite | Tasks | VLA required? | Status | Purpose |
|---|---|---|---|---|---|
| **1** | `mock` | 3 | No | Verified (CPU) | Pure-NumPy smoke test (`pick_cube`, `push_to_goal`, `button_unmask_swap`) for Offline and Semi-online loops |
| **1** | `maniskill` | 14 | No | Adapter ready (external sim) | 3D motion primitives only (`move`, `pick`, `place`, `push`, `gripper`) bridged to `rebot_ik` |
| **2** | `simpler` | 4 (Bridge/WidowX) | Yes | Adapter ready (external sim + policy) | Fixed-base 6-DOF WidowX sink/tabletop visual-matching tasks |
| **2** | `robocasa` | 37 (fixed-base) | Yes | Adapter ready (external sim + policy) | Kitchen manipulation tasks matching `manuals/` |
| **3** | `rebot_b601` | 15 kitchen messes | No | Verified (CPU + Replay + Gated Live) | All 15 mess-cleaning scenarios from `manuals/` (Layouts A, B, C; tools T1–T8), `.npz` offline replay, and gated live HTTP client |

Bimanual suites (`robotwin`, `robodojo`) are intentionally excluded for single-arm B601.

## Quick start (CPU, zero GPU)

```bash
# List the 3-stage adoption suites
python3 examples/host/benchmarks/runner.py list

# Check local readiness for a suite
python3 examples/host/benchmarks/runner.py doctor rebot_b601
python3 examples/host/benchmarks/runner.py doctor maniskill

# Stage 1: run the frozen reference policy on CPU mock tasks
python3 examples/host/benchmarks/runner.py run \
  --suite mock --task all \
  --program examples/host/benchmarks/programs/reference_mock.py

# Stage 3: run all 15 B601 kitchen mess scenarios (Offline tier, 0 VLM calls)
python3 examples/host/benchmarks/runner.py run \
  --suite rebot_b601 --task all --max-seeds 1 \
  --program examples/host/benchmarks/programs/reference_kitchen.py

# Stage 3: generate & replay an offline .npz episode recording
python3 examples/host/benchmarks/runner.py record-sample --out /tmp/b601_sample.npz
python3 examples/host/benchmarks/runner.py run \
  --replay /tmp/b601_sample.npz \
  --program examples/host/benchmarks/programs/reference_replay.py

# Run the full offline unit test suite
python3 -m unittest examples/host/tests/test_xharness_benchmarks.py -v
```

## Safety gates (mirroring `real_yam` and `rebot-edge`)

- **Dry run by default:** `RebotLiveEpisode` plans and validates trajectories without sending hardware motion unless `execute_motion=True` **and** the operator types `START` or `EXECUTE`.
- **Localhost-only bridge:** `assert_localhost_url` refuses any non-loopback hardware bridge endpoint.
- **Whole-chunk validation:** `validate_joint_chunk` checks every waypoint against `rebot_ik.LIMITS`, gripper `[0, 5]` rad, and the `0.5 rad` step cap before sending the first target; arm joints are never clipped.
- **Workspace & Layout B heat lockout:** Enforces the 600 mm working / 750 mm reach gate, 40° rear dead wedge, force caps (5 N / 3 N glass), and Layout B's 300 mm hob exclusion ring unless `< 40 °C` and gas is locked out.
- **Split discipline & AST audit:** Held-out `TEST_SEEDS` (`0..19`) require `--allow-test`, block `diagnostics()`, and append to a JSONL audit log. Policy code is statically audited against `AUDIT_LIMITS` (no unsafe imports or memorized literal tables).

## Registering with `google-research/x-as-policies`

When `x_harness` is installed or on `PYTHONPATH`, call:

```python
from benchmarks import register_with_xharness
register_with_xharness()
```

This registers `rebot_b601` directly inside `x_harness.benchmarks`.
