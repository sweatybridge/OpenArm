#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""The closed-loop oracle's pure core: hold windows, downsampling, attribution.

Everything here is a function of its arguments -- no I/O, no hardware, no
network -- so the live verdict (capture_server) and the offline labeler
(tests/trace_triage) cannot disagree, and every rule is unit-testable with a
synthetic document.

`attribute` implements the residual-signature table from the spec (§5.4): the
shape of the residual names the layer, not the size alone. The arm holding what
it was told while the camera disagrees is a camera->arm problem; a per-joint
error that tracks tau_g/kp is sag; a constant per-joint bias is joint zeros; a
z-only placement error the size of the object is the one-plane limitation, and
is labelled, never ticketed.
"""

from __future__ import annotations

from dataclasses import dataclass
import fnmatch
import math
from typing import Any, Mapping, Sequence

from field_guards import is_finite_number, require_finite_float, require_non_empty_str
import rebot_ik

# --------------------------------------------------------------------------- #
# Thresholds -- one block, tunable from measured noise floors (§5.4).
# Conservative starting values: inside the arm's ~23 mm repeatability, above
# the fit's ~5 mm normal. Single source: rebot_ik.ORACLE (world.arm_config
# "oracle" group in PG mode); these alias it and apply_config re-syncs them.
# --------------------------------------------------------------------------- #
PIXEL_ERROR_MM = rebot_ik.ORACLE["pixel_error_mm"]        # predicted-vs-detected tip, at the work plane
TIP_ERROR_MM = rebot_ik.ORACLE["tip_error_mm"]            # FK(measured) vs FK(commanded) tip distance
HOLD_ERROR_RAD = rebot_ik.ORACLE["hold_error_rad"]        # 30 mrad: ~18 mm at 0.6 m, above the fit's normal
HOLD_MIN_S = 0.8             # a window shorter than this is tracking-only
MAX_SAMPLES = 2000           # wire budget for telemetry samples
WITNESS_DRIFT_PX = rebot_ik.ORACLE["witness_drift_px"]    # the capture path's own refusal limit
WITNESS_SCALE_TOL = rebot_ik.ORACLE["witness_scale_tol"]  # focus/zoom changes the field of view
SAG_CORRELATION = rebot_ik.ORACLE["sag_correlation"]      # |cos(hold_error, tau_g/kp)| to call it sag
TIP_VECTOR_COHERENCE = rebot_ik.ORACLE["tip_vector_coherence"]  # mean resultant length of the pixel-error directions:
                             # a rig/turns shift moves every hold the same way in
                             # camera space; a detector picking wrong blob ends at
                             # rotated wrists scatters. Below this, the pixel layer
                             # is a perception limitation, not a geometry ticket.
ZERO_BIAS_SPREAD_RAD = rebot_ik.ORACLE["zero_bias_spread_rad"]  # per-joint bias this constant across poses = zeros
REACH_FRACTION = rebot_ik.ORACLE["reach_fraction"]        # "near the boundary" for the reach-model signature
PLACEMENT_XY_MM = rebot_ik.ORACLE["placement_xy_mm"]      # x/y small enough to call a placement error z-only
PLACEMENT_Z_TOL_MM = rebot_ik.ORACLE["placement_z_tol_mm"]  # z matches the object height within this
CMD_TOL = 1e-9               # waypoints repeat a hold's command exactly
IK_RESIDUAL_MM = rebot_ik.ORACLE["ik_residual_mm"]        # the sequence planner's own acceptance bound: a
                             # solver residual above it missed its own gate
HOLD_TIME_TOL = 1e-6         # plan-clock slack matching a hold window to its
                             # marker's declared hold span


def _finite_float(value):
    if not is_finite_number(value):
        return None
    return float(value)


def _same_cmd(a, b):
    """Whether two commands hold the same arm pose.

    Only joints 1-6 define a hold: the gripper (motor 7) actuates right through
    a marker hold -- that is the grasp cycle, not motion -- so comparing all
    seven would find no holds at all in a pick sequence. Short lists (arm-only
    logs) compare in full. Non-finite values fail closed as not matching.
    """
    if a is None or b is None or len(a) != len(b) or not a:
        return False
    for x, y in zip(a[:6], b[:6]):
        fx, fy = _finite_float(x), _finite_float(y)
        if fx is None or fy is None or abs(fx - fy) > CMD_TOL:
            return False
    return True


def hold_windows(waypoints, min_s=HOLD_MIN_S):
    """Runs of constant command at least `min_s` long, as index/time windows.

    The plan holds at every marker (plan_sequence builds the holds); a frame
    taken inside one shows the held pose regardless of stream latency, which is
    the same reason sweep_video.select picks window middles.
    """
    windows = []
    start = 0
    for index in range(1, len(waypoints) + 1):
        same = (index < len(waypoints)
                and _same_cmd(waypoints[index].get("q"), waypoints[index - 1].get("q")))
        if same:
            continue
        if index - start >= 2:
            t0 = float(waypoints[start]["t"])
            t1 = float(waypoints[index - 1]["t"])
            if t1 - t0 >= float(min_s):
                windows.append({"index": len(windows) + 1, "start": start, "end": index,
                                "t_start": t0, "t_end": t1,
                                "q_cmd": [float(v) for v in waypoints[start]["q"]]})
        start = index
    return windows


def match_hold_targets(windows, targets, time_tol=HOLD_TIME_TOL):
    """Which planned target each hold window belongs to, by the plan's clock.

    A marker sequence records each marker's hold span (`hold_t_start`/
    `hold_t_end`) as it builds it; a hold window lies inside exactly one such
    span. Matching by time is exact -- joint proximity would confuse a marker
    near the park pose with the gripper-opening start hold, and indexing would
    depend on whether that start hold exists at all. A target without a hold
    span (an older plan) is skipped; the start hold matches nothing.

    Pure: returns one entry per window -- the target dict, or None.
    """
    usable = [target for target in (targets or [])
              if target.get("hold_t_start") is not None
              and target.get("hold_t_end") is not None]
    matched = []
    for window in windows or []:
        t0 = float(window.get("t_start", 0.0))
        t1 = float(window.get("t_end", 0.0))
        best = None
        for target in usable:
            if (float(target["hold_t_start"]) - time_tol <= t0
                    and t1 <= float(target["hold_t_end"]) + time_tol):
                best = target
                break
        matched.append(best)
    return matched


def downsample(samples, limit=MAX_SAMPLES):
    """Thin samples to `limit`, keeping EVERY sample inside a hold window.

    Holds are where cmd is constant across consecutive samples -- those are the
    measurement points the oracle averages, so they are never dropped. The rest
    is strided uniformly; the first and last sample survive for context. If the
    holds alone exceed the budget they still all survive: the budget yields to
    the evidence. Mirrors downsample_samples in edge-rust/src/main.rs.
    """
    count = len(samples)
    if count <= limit:
        return list(samples)
    keep = [False] * count
    start = 0
    for index in range(1, count + 1):
        same = (index < count
                and _same_cmd(samples[index].get("cmd"), samples[index - 1].get("cmd")))
        if same:
            continue
        if index - start >= 2:
            for slot in range(start, index):
                keep[slot] = True
        start = index
    keep[0] = True
    keep[count - 1] = True
    kept = sum(keep)
    if kept < limit:
        free = [index for index in range(count) if not keep[index]]
        budget = limit - kept
        for step in range(budget):
            keep[free[step * len(free) // budget]] = True
    return [sample for index, sample in enumerate(samples) if keep[index]]


def _problem(kind, layer, detail):
    return {"kind": kind, "layer": layer, "detail": detail}


def _max_abs(values):
    """Max absolute value across numeric sequence; non-finite entries fail closed as +inf."""
    if not values:
        return 0.0
    best = 0.0
    for v in values:
        fv = _finite_float(v)
        if fv is None:
            return float("inf")
        av = abs(fv)
        if av > best:
            best = av
    return best


def _effective_joint_error(hold):
    """Per-joint residual for attribution: `q_meas - q_ik` on sag-compensated
    planned holds, falling back to `hold_error_rad` (`q_meas - q_cmd`) on
    uncompensated sweeps and synthetic test holds without `q_ik`."""
    q_ik = hold.get("q_ik")
    q_meas = hold.get("q_meas")
    if (isinstance(q_ik, (list, tuple)) and len(q_ik) >= 6
            and isinstance(q_meas, (list, tuple)) and len(q_meas) >= 6
            and all(v is not None for v in q_ik[:6])
            and all(v is not None for v in q_meas[:6])):
        out = []
        for j in range(6):
            fi, fm = _finite_float(q_ik[j]), _finite_float(q_meas[j])
            out.append((fm - fi) if (fi is not None and fm is not None) else float("nan"))
        return out
    out = []
    for v in (hold.get("hold_error_rad") or []):
        if v is None:
            continue
        fv = _finite_float(v)
        out.append(fv if fv is not None else float("nan"))
    return out


def _effective_tip_error_mm(hold):
    """Effective tip tracking error (mm) for attribution: `||tip_fk_meas - tip_fk_ik||`
    on sag-compensated planned holds (or `placement_mm` if only that is present),
    falling back to `tip_error_mm` (`||tip_fk_meas - tip_fk_cmd||`) on uncompensated
    holds. Prevents sag pre-compensation from inverting `sag` / `tip-error` verdicts."""
    tip_ik = hold.get("tip_fk_ik")
    tip_meas = hold.get("tip_fk_meas")
    if (isinstance(tip_ik, (list, tuple)) and len(tip_ik) >= 3
            and isinstance(tip_meas, (list, tuple)) and len(tip_meas) >= 3
            and all(v is not None for v in tip_ik[:3])
            and all(v is not None for v in tip_meas[:3])):
        vals = [_finite_float(tip_meas[k]) for k in range(3)] + [_finite_float(tip_ik[k]) for k in range(3)]
        if any(v is None for v in vals):
            return None
        dx = vals[0] - vals[3]
        dy = vals[1] - vals[4]
        dz = vals[2] - vals[5]
        return 1000.0 * math.sqrt(dx * dx + dy * dy + dz * dz)
    if hold.get("placement_mm") is not None:
        return _finite_float(hold["placement_mm"])
    if hold.get("tip_error_mm") is not None:
        return _finite_float(hold["tip_error_mm"])
    return None


def _is_planned_target_hold(hold):
    q_ik = hold.get("q_ik")
    return (isinstance(q_ik, (list, tuple)) and len(q_ik) >= 6) or (hold.get("placement_mm") is not None)


def _sag_correlation(hold):
    """|cos| between the effective per-joint error and the model's tau_g/kp sag.

    The controller has no integral term, so a load-dependent error lines up
    with the gravity prediction (under-compensation aligns with `-sag_rad`,
    over-compensation aligns with `+sag_rad`; hence the absolute cosine).
    """
    error = _effective_joint_error(hold)[:6]
    sag = [_finite_float(v) for v in (hold.get("sag_rad") or [])][:6]
    if len(error) != 6 or len(sag) != 6:
        return 0.0
    if any(not is_finite_number(v) for v in error) or any(v is None for v in sag):
        return 0.0
    ne = math.sqrt(sum(v * v for v in error))
    ns = math.sqrt(sum(v * v for v in sag))
    if ne < 1e-9 or ns < 1e-9:
        return 0.0
    return abs(sum(a * b for a, b in zip(error, sag)) / (ne * ns))


def _constant_bias(holds):
    """A per-joint bias that is pose- and load-independent: joint zeros."""
    errors = [_effective_joint_error(hold) for hold in holds]
    width = min(len(row) for row in errors)
    if width == 0:
        return False
    if any(not is_finite_number(row[j]) for row in errors for j in range(width)):
        return False
    means = [sum(row[j] for row in errors) / len(errors) for j in range(width)]
    spread = [max(row[j] for row in errors) - min(row[j] for row in errors)
              for j in range(width)]
    return _max_abs(means) > HOLD_ERROR_RAD and max(spread) <= ZERO_BIAS_SPREAD_RAD


def attribute(oracle_doc):
    """Residual shape -> {layer, problems, confidence}. Pure (§5.4).

    `oracle_doc` is what capture_server writes to state/oracle/<plan_id>.json:
    per-hold residuals, the stream-turn provenance, the witness report, the
    telemetry's abort/stall flags, and any placement measurement. Every field
    is optional -- a missing measurement is reported as missing, never guessed.
    """
    doc = oracle_doc or {}
    holds = doc.get("holds") or []
    telemetry = doc.get("telemetry") or {}
    problems = []

    # Execution faults first: they explain the run, and they truncate the
    # evidence every later signature reads. Correlate, but not a correspondence
    # bug (§5.4, last row).
    abort = telemetry.get("abort")
    if abort:
        problems.append(_problem("follow-abort", "execution",
                                 "playback aborted at t=%s: %s"
                                 % (abort.get("t"), abort.get("reason"))))
    stall = telemetry.get("gripper_stall")
    if stall:
        problems.append(_problem("gripper-stall", "execution",
                                 "gripper stalled at t=%s (commanded %s, measured %s)"
                                 % (stall.get("t"), stall.get("commanded"),
                                    stall.get("measured"))))

    # The witness already refuses capture paths when the background moved;
    # markers bypass it, so the oracle re-checks it here (§5.4, row 3).
    witness_report = doc.get("witness") or {}
    drift = witness_report.get("drift_px")
    scale = witness_report.get("scale")
    drift_f = _finite_float(drift) if drift is not None else None
    scale_f = _finite_float(scale) if scale is not None else None
    non_finite_found = (
        (drift is not None and drift_f is None)
        or (scale is not None and scale_f is None)
    )
    if ((drift_f is not None and drift_f > WITNESS_DRIFT_PX)
            or (scale_f is not None and abs(scale_f - 1.0) > WITNESS_SCALE_TOL)):
        problems.append(_problem("stale-rig", "camera-arm",
                                 "the camera moved since the rig was fitted "
                                 "(drift %s px, scale %s)" % (drift, scale)))

    for hold in holds:
        for key in ("pixel_error_mm", "tip_error_mm", "placement_mm", "ik_residual_mm"):
            if hold.get(key) is not None and _finite_float(hold.get(key)) is None:
                non_finite_found = True
        for vec_key in ("q_ik", "q_meas", "hold_error_rad", "tip_fk_ik", "tip_fk_meas"):
            vec = hold.get(vec_key)
            if isinstance(vec, (list, tuple)):
                if any(v is not None and _finite_float(v) is None for v in vec):
                    non_finite_found = True

    pixel_bad = [hold for hold in holds
                 if hold.get("pixel_error_mm") is not None
                 and _finite_float(hold["pixel_error_mm"]) is not None
                 and _finite_float(hold["pixel_error_mm"]) > PIXEL_ERROR_MM]
    if pixel_bad:
        # A rig / K / turns error is a common camera-space shift: the error
        # vectors agree in direction. The green-tip heuristic at rotated wrists
        # picks different blob ends per pose and scatters -- that is perception,
        # labelled as a limitation (§7.5), never a geometry ticket.
        vectors = []
        for hold in pixel_bad:
            det, pred = hold.get("detected_tip_px"), hold.get("predicted_tip_px")
            if det and pred:
                dx, dy = float(det[0]) - float(pred[0]), float(det[1]) - float(pred[1])
                norm = math.hypot(dx, dy)
                if norm > 1e-6:
                    vectors.append((dx / norm, dy / norm))
        coherence = (math.hypot(sum(v[0] for v in vectors), sum(v[1] for v in vectors))
                     / len(vectors)) if len(vectors) >= 2 else 1.0
        # Row 1: the arm held what it was told, the camera disagrees coherently.
        if coherence >= TIP_VECTOR_COHERENCE and all(
                _effective_tip_error_mm(hold) is not None
                and _effective_tip_error_mm(hold) <= TIP_ERROR_MM for hold in pixel_bad):
            problems.append(_problem("rig-mismatch", "camera-arm",
                                     "%d hold(s) with pixel error > %.0f mm while the tip "
                                     "held within %.0f mm: rig / K / turns"
                                     % (len(pixel_bad), PIXEL_ERROR_MM, TIP_ERROR_MM)))
        elif coherence < TIP_VECTOR_COHERENCE:
            problems.append(_problem("tip-detector", "perception",
                                     "%d hold(s) with pixel error > %.0f mm but scattered "
                                     "directions (coherence %.2f): the green-tip heuristic "
                                     "at rotated wrists, not a rig shift"
                                     % (len(pixel_bad), PIXEL_ERROR_MM, coherence)))
        # Row 2: a turns correction that was never measured (shape fallback) is
        # the quarter-turn sign. A turn measured against the base tag is not a
        # guess, so landscape alone does not indict it.
        source = (doc.get("stream_turn") or {}).get("source")
        if source != "measured" and (source == "shape" or doc.get("landscape")):
            problems.append(_problem("turns-correction", "camera-arm",
                                     "pixel error with stream_turn source %r%s"
                                     % (source, " in landscape" if doc.get("landscape") else "")))

    # When a planned sequence has target holds (`q_ik` / `placement_mm`), gate
    # motor/sag accuracy on those target holds so an un-targeted parked start
    # hold resting on the physical J2/J3 stops with sag pre-comp applied cannot
    # produce false `tip-error` / `sag` blames. Uncompensated sweeps evaluate all holds.
    target_holds = [hold for hold in holds if _is_planned_target_hold(hold)]
    accuracy_holds = target_holds if target_holds else holds

    # Rows 4 and 5: per-joint hold error, load-dependent vs constant.
    biased = [hold for hold in accuracy_holds
              if _max_abs(_effective_joint_error(hold)) > HOLD_ERROR_RAD]
    if biased:
        if any(_sag_correlation(hold) >= SAG_CORRELATION for hold in biased):
            problems.append(_problem("sag", "arm-motor",
                                     "hold error tracks tau_g/kp: sag model / gains"))
        elif len(biased) >= 2 and _constant_bias(biased):
            problems.append(_problem("joint-zeros", "arm-motor",
                                     "constant per-joint bias across poses: joint zeros"))
        else:
            problems.append(_problem("hold-error", "arm-motor",
                                     "%d hold(s) above %.0f mrad, no load or bias signature"
                                     % (len(biased), 1000.0 * HOLD_ERROR_RAD)))

    # Row 6: tip error near the reach boundary with IK refusals in the tape.
    tip_bad = [hold for hold in accuracy_holds
               if _effective_tip_error_mm(hold) is not None
               and _effective_tip_error_mm(hold) > TIP_ERROR_MM]
    if tip_bad:
        radius = doc.get("max_radius_m")
        reach = doc.get("max_reach_m")
        near = (radius is not None and reach is not None and float(reach) > 0
                and float(radius) >= REACH_FRACTION * float(reach))
        if near and int(doc.get("ik_refusals") or 0) > 0:
            problems.append(_problem("reach-model", "reach",
                                     "tip error grows near the reach boundary with IK "
                                     "refusals in the tape: reach model / --max-reach"))
        elif all(
            _is_planned_target_hold(hold)
            and hold.get("tip_error_mm") is not None
            and float(hold["tip_error_mm"]) <= TIP_ERROR_MM
            for hold in tip_bad
        ):
            # Servo tracked q_cmd tightly (`tip_error_mm <= TIP_ERROR_MM`) while
            # net placement missed `q_ik` (`placement_mm > TIP_ERROR_MM`): sag
            # pre-compensation over- or mis-compensated rather than a motor fault
            # (Issue #14 #5 / #16 P0).
            problems.append(_problem("sag-overcomp", "sag-model",
                                     "%d hold(s) with placement error > %.0f mm while "
                                     "servo tracked command within %.0f mm: sag model / bias"
                                     % (len(tip_bad), TIP_ERROR_MM, TIP_ERROR_MM)))
        else:
            problems.append(_problem("tip-error", "arm-motor",
                                     "%d hold(s) with tip error > %.0f mm"
                                     % (len(tip_bad), TIP_ERROR_MM)))

    # The FK bridge (§7.4, Cartesian coverage): the plan records each marker's
    # raw IK solution, so the solver's residual |FK(q_ik) - flange_point| is
    # measurable separately from the arm's hold error. A command that misses
    # its target while the arm holds that command faithfully is an IK/model
    # problem, not a motor problem -- the sign pattern that separates them.
    ik_bad = [hold for hold in holds
              if hold.get("ik_residual_mm") is not None
              and _finite_float(hold["ik_residual_mm"]) is not None
              and _finite_float(hold["ik_residual_mm"]) > IK_RESIDUAL_MM]
    if ik_bad and all(_effective_tip_error_mm(hold) is not None
                      and _effective_tip_error_mm(hold) <= TIP_ERROR_MM for hold in ik_bad):
        problems.append(_problem("ik-residual", "ik",
                                 "%d hold(s) where the IK solution misses its target by "
                                 "> %.0f mm while the arm held within %.0f mm: solver / model"
                                 % (len(ik_bad), IK_RESIDUAL_MM, TIP_ERROR_MM)))

    if non_finite_found:
        problems.append(_problem("non-finite-telemetry", "telemetry",
                                 "non-finite (NaN/Inf) measurement detected in oracle document"))

    # Row 7: z-only placement error the size of the object is the one-plane
    # assumption -- a limitation to report, never a bug ticket.
    placement = doc.get("placement") or {}
    error_mm = placement.get("error_mm")
    height = placement.get("object_height_mm")
    if (isinstance(error_mm, (list, tuple)) and len(error_mm) == 3 and height is not None
            and abs(float(error_mm[0])) <= PLACEMENT_XY_MM
            and abs(float(error_mm[1])) <= PLACEMENT_XY_MM
            and abs(float(error_mm[2]) - float(height)) <= PLACEMENT_Z_TOL_MM):
        problems.append(_problem("one-plane", "limitation",
                                 "placement error is z-only (%.1f mm) and matches the "
                                 "object height (%.1f mm): the one-plane assumption"
                                 % (float(error_mm[2]), float(height))))

    layer = problems[0]["layer"] if problems else "none"
    if not problems:
        measured = [hold for hold in holds if hold.get("pixel_error_mm") is not None]
        confidence = "high" if measured else ("medium" if holds else "low")
    else:
        confidence = "high"
        if abort or stall:
            confidence = "medium"   # the run was cut short; residuals are partial
        elif len(holds) <= 1 and any(p["layer"] in ("camera-arm", "arm-motor", "reach")
                                     for p in problems):
            confidence = "medium"   # one hold cannot separate pose from bias
    return {"layer": layer, "problems": problems, "confidence": confidence}


# --------------------------------------------------------------------------- #
# P1.1: Evidence vs. verdict separation, declarative Gate, 3-state status,
#       and fail-closed telemetry quality metrics.
# --------------------------------------------------------------------------- #

EVERY_KEY = "every"
ANY_KEY = "any"

_INCOMPLETE_RUN_STATUSES = frozenset({
    "unverified", "abstained", "error", "unparsed", "skipped", "pending",
})


@dataclass(frozen=True)
class Threshold:
    """Declarative bound evaluated against one or more evidence metrics.

    ``metric`` is matched against flat evidence keys with ``fnmatch.fnmatchcase``
    (exact keys work as-is; globs such as ``"*/max_abs_velocity"`` match
    per-camera or per-stream metrics).
    """

    metric: str
    maximum: float | None = None
    minimum: float | None = None
    match: str = EVERY_KEY

    def __post_init__(self) -> None:
        require_non_empty_str(self.metric, "Threshold.metric")
        if self.maximum is None and self.minimum is None:
            raise ValueError("Threshold requires at least one of maximum or minimum")
        if self.maximum is not None:
            object.__setattr__(self, "maximum", require_finite_float(self.maximum, "Threshold.maximum"))
        if self.minimum is not None:
            object.__setattr__(self, "minimum", require_finite_float(self.minimum, "Threshold.minimum"))
        if self.minimum is not None and self.maximum is not None and self.minimum > self.maximum:
            raise ValueError(
                f"Threshold minimum ({self.minimum}) cannot exceed maximum ({self.maximum})"
            )
        if self.match not in (EVERY_KEY, ANY_KEY):
            raise ValueError(f"Threshold.match must be {EVERY_KEY!r} or {ANY_KEY!r}, got {self.match!r}")

    def matches_value(self, value: Any) -> bool:
        """Return True iff ``value`` is a finite number satisfying this bound."""
        fv = _finite_float(value)
        if fv is None:
            return False
        if self.minimum is not None and fv < self.minimum:
            return False
        if self.maximum is not None and fv > self.maximum:
            return False
        return True

    def evaluate(self, metrics: Mapping[str, Any]) -> tuple[bool | None, tuple[str, ...]]:
        """Evaluate against ``metrics``; returns ``(None, ())`` if no key matches."""
        matched_keys = tuple(
            k for k in sorted(metrics.keys())
            if isinstance(k, str) and fnmatch.fnmatchcase(k, self.metric)
        )
        if not matched_keys:
            return None, ()
        outcomes = [self.matches_value(metrics[k]) for k in matched_keys]
        if self.match == EVERY_KEY:
            return all(outcomes), matched_keys
        return any(outcomes), matched_keys


@dataclass(frozen=True)
class Gate:
    """Declarative acceptance and quarantine policy evaluated over raw evidence.

    Refuses an empty ``accept_when`` so a gate can never vacuously accept every
    episode.
    """

    name: str
    accept_when: tuple[Threshold, ...] = ()
    quarantine_when: tuple[Threshold, ...] = ()
    quarantine_tags: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        require_non_empty_str(self.name, "Gate.name")
        object.__setattr__(self, "accept_when", tuple(self.accept_when))
        object.__setattr__(self, "quarantine_when", tuple(self.quarantine_when))
        object.__setattr__(self, "quarantine_tags", tuple(self.quarantine_tags))
        if not self.accept_when:
            raise ValueError("Gate.accept_when must contain at least one Threshold")


@dataclass(frozen=True)
class GateDecided:
    """Definitive verdict from evaluating a :class:`Gate`."""

    gate: str
    accepted: bool
    quarantined: bool
    failed_thresholds: tuple[str, ...] = ()
    triggered_quarantine: tuple[str, ...] = ()
    tags: tuple[str, ...] = ()


@dataclass(frozen=True)
class GateAbstained:
    """Abstention when required evidence metrics are absent (never a silent pass)."""

    gate: str
    unevaluated_patterns: tuple[str, ...]
    tags: tuple[str, ...]


def evaluate_gate(gate: Gate, metrics: Mapping[str, Any]) -> GateDecided | GateAbstained:
    """Evaluate a declarative :class:`Gate` with asymmetric conjunction.

    - Any triggered ``quarantine_when`` threshold immediately quarantines the
      episode even if other thresholds are missing.
    - Any definitively failed ``accept_when`` threshold rejects the episode
      even if another ``accept_when`` threshold is missing.
    - If no threshold failed or quarantined, but one or more ``accept_when``
      thresholds matched zero keys, the gate ABSTAINS and tags every missing
      pattern as ``gate-unevaluated:<pattern>``.
    """
    triggered_q: list[str] = []
    for thr in gate.quarantine_when:
        res, _keys = thr.evaluate(metrics)
        if res is True:
            triggered_q.append(thr.metric)
    if triggered_q:
        tags = tuple(dict.fromkeys((*gate.quarantine_tags, f"quarantined:{gate.name}")))
        return GateDecided(
            gate=gate.name,
            accepted=False,
            quarantined=True,
            triggered_quarantine=tuple(triggered_q),
            tags=tags,
        )

    failed: list[str] = []
    missing: list[str] = []
    for thr in gate.accept_when:
        res, _keys = thr.evaluate(metrics)
        if res is False:
            failed.append(thr.metric)
        elif res is None:
            missing.append(thr.metric)

    if failed:
        return GateDecided(
            gate=gate.name,
            accepted=False,
            quarantined=False,
            failed_thresholds=tuple(failed),
            tags=(f"gate-failed:{gate.name}",),
        )
    if missing:
        return GateAbstained(
            gate=gate.name,
            unevaluated_patterns=tuple(missing),
            tags=tuple(f"gate-unevaluated:{pat}" for pat in missing),
        )
    return GateDecided(
        gate=gate.name,
        accepted=True,
        quarantined=False,
        tags=(f"gate-accepted:{gate.name}",),
    )


def telemetry_quality(
    samples: Sequence[Mapping[str, Any]],
    *,
    velocity_limit: float | None = None,
) -> dict[str, Any]:
    """Compute fail-closed telemetry step metrics from ``{t, meas}`` samples.

    Tracks ``sample_count``, ``step_count``, ``measurable_step_count``,
    ``nonpositive_dt_count``, and ``nan_step_count``. When
    ``measurable_step_count == 0``, verdict-shaped keys (``max_abs_velocity``
    and ``velocity_violation_pct``) are WITHHELD rather than defaulted to
    ``0.0`` so downstream gates abstain instead of falsely passing.
    """
    limit_f = (
        require_finite_float(velocity_limit, "velocity_limit")
        if velocity_limit is not None else None
    )
    if limit_f is not None and limit_f <= 0.0:
        raise ValueError(f"velocity_limit must be > 0, got {limit_f}")

    n = len(samples)
    step_count = max(0, n - 1)
    measurable_steps = 0
    nonpositive_dt = 0
    nan_steps = 0
    max_vel = 0.0
    violations = 0

    for i in range(1, n):
        a, b = samples[i - 1], samples[i]
        ta = _finite_float(a.get("t")) if isinstance(a, Mapping) else None
        tb = _finite_float(b.get("t")) if isinstance(b, Mapping) else None
        if ta is None or tb is None:
            nan_steps += 1
            continue
        dt = tb - ta
        if dt <= 0.0:
            nonpositive_dt += 1
            continue
        ma = a.get("meas") if isinstance(a, Mapping) else None
        mb = b.get("meas") if isinstance(b, Mapping) else None
        if (not isinstance(ma, (list, tuple)) or not isinstance(mb, (list, tuple))
                or not ma or len(ma) != len(mb)):
            nan_steps += 1
            continue
        step_max = 0.0
        bad = False
        for va_raw, vb_raw in zip(ma, mb):
            va, vb = _finite_float(va_raw), _finite_float(vb_raw)
            if va is None or vb is None:
                bad = True
                break
            vel = abs(vb - va) / dt
            if vel > step_max:
                step_max = vel
        if bad:
            nan_steps += 1
            continue
        measurable_steps += 1
        if step_max > max_vel:
            max_vel = step_max
        if limit_f is not None and step_max > limit_f:
            violations += 1

    evidence: dict[str, Any] = {
        "sample_count": n,
        "step_count": step_count,
        "measurable_step_count": measurable_steps,
        "nonpositive_dt_count": nonpositive_dt,
        "nan_step_count": nan_steps,
    }
    if measurable_steps > 0:
        evidence["max_abs_velocity"] = max_vel
        if limit_f is not None:
            evidence["velocity_violation_pct"] = 100.0 * violations / measurable_steps
    return evidence


def episode_status(
    check_runs: Sequence[Mapping[str, Any]],
    *,
    quarantined: bool = False,
) -> str:
    """Three-state episode status: ``'quarantined'``, ``'unverified'``, or ``'ok'``.

    - ``'quarantined'`` if explicitly quarantined or any check run flagged quarantine.
    - ``'unverified'`` if zero check runs completed cleanly or any run abstained/errored.
    - ``'ok'`` only when not quarantined, at least one check run exists, and every
      check run completed cleanly.
    """
    if quarantined:
        return "quarantined"
    runs = list(check_runs or ())
    for run in runs:
        if not isinstance(run, Mapping):
            continue
        if run.get("quarantined") is True or run.get("status") == "quarantined":
            return "quarantined"
    if not runs:
        return "unverified"
    for run in runs:
        if not isinstance(run, Mapping):
            return "unverified"
        st = str(run.get("status") or "").strip().lower()
        if st in _INCOMPLETE_RUN_STATUSES or st not in ("ok", "passed", "decided", "completed"):
            return "unverified"
    return "ok"


def extract_evidence_metrics(oracle_doc: Mapping[str, Any] | None) -> dict[str, float]:
    """Extract raw numeric evidence from an oracle document, omitting absent/non-finite keys."""
    doc = oracle_doc or {}
    holds = doc.get("holds") or []
    metrics: dict[str, float] = {
        "hold_count": float(len(holds)),
    }
    pixel_errs = [
        _finite_float(h.get("pixel_error_mm")) for h in holds
        if isinstance(h, Mapping) and h.get("pixel_error_mm") is not None
    ]
    pixel_errs = [v for v in pixel_errs if v is not None]
    if pixel_errs:
        metrics["measured_hold_count"] = float(len(pixel_errs))
        metrics["max_pixel_error_mm"] = max(pixel_errs)

    tip_errs = [
        _effective_tip_error_mm(h) for h in holds if isinstance(h, Mapping)
    ]
    tip_errs = [v for v in tip_errs if v is not None]
    if tip_errs:
        metrics["max_tip_error_mm"] = max(tip_errs)

    joint_errs = []
    for h in holds:
        if isinstance(h, Mapping):
            je = _effective_joint_error(h)
            if je and all(is_finite_number(v) for v in je):
                joint_errs.append(max(abs(v) for v in je))
    if joint_errs:
        metrics["max_hold_error_rad"] = max(joint_errs)

    ik_errs = [
        _finite_float(h.get("ik_residual_mm")) for h in holds
        if isinstance(h, Mapping) and h.get("ik_residual_mm") is not None
    ]
    ik_errs = [v for v in ik_errs if v is not None]
    if ik_errs:
        metrics["max_ik_residual_mm"] = max(ik_errs)

    witness = doc.get("witness") or {}
    if isinstance(witness, Mapping):
        d = _finite_float(witness.get("drift_px"))
        if d is not None:
            metrics["witness_drift_px"] = d
        s = _finite_float(witness.get("scale"))
        if s is not None:
            metrics["witness_scale_err"] = abs(s - 1.0)
    return metrics


def evaluate_oracle_evidence(
    oracle_doc: Mapping[str, Any] | None,
    *,
    gates: Sequence[Gate] = (),
    samples: Sequence[Mapping[str, Any]] | None = None,
    velocity_limit: float | None = None,
) -> dict[str, Any]:
    """Separate raw evidence measurement from verdict/gate decisions and 3-state status."""
    verdict = attribute(oracle_doc)
    evidence = extract_evidence_metrics(oracle_doc)
    evidence["problem_count"] = float(len(verdict["problems"]))
    if samples is not None:
        tq = telemetry_quality(samples, velocity_limit=velocity_limit)
        for k, v in tq.items():
            if is_finite_number(v):
                evidence[f"telemetry/{k}"] = float(v)
    gate_results: list[dict[str, Any]] = []
    check_runs: list[dict[str, Any]] = []
    any_quarantined = False
    for gate in gates:
        outcome = evaluate_gate(gate, evidence)
        if isinstance(outcome, GateAbstained):
            gate_results.append({
                "gate": outcome.gate,
                "decision": "abstained",
                "unevaluated_patterns": list(outcome.unevaluated_patterns),
                "tags": list(outcome.tags),
            })
            check_runs.append({"name": outcome.gate, "status": "abstained"})
        else:
            if outcome.quarantined:
                any_quarantined = True
            gate_results.append({
                "gate": outcome.gate,
                "decision": "quarantined" if outcome.quarantined else ("accepted" if outcome.accepted else "rejected"),
                "accepted": outcome.accepted,
                "quarantined": outcome.quarantined,
                "failed_thresholds": list(outcome.failed_thresholds),
                "triggered_quarantine": list(outcome.triggered_quarantine),
                "tags": list(outcome.tags),
            })
            check_runs.append({
                "name": outcome.gate,
                "status": "quarantined" if outcome.quarantined else "ok",
                "quarantined": outcome.quarantined,
            })
    if not gates:
        # Without explicit gates, reflect whether the oracle actually had evidence.
        has_measured = bool(evidence.get("measured_hold_count") or evidence.get("max_tip_error_mm") is not None)
        check_runs.append({
            "name": "oracle",
            "status": "ok" if has_measured else "unverified",
            "quarantined": any(p["kind"] == "non-finite-telemetry" for p in verdict["problems"]),
        })
    status = episode_status(check_runs, quarantined=any_quarantined)
    return {
        "status": status,
        "evidence": evidence,
        "verdict": verdict,
        "gates": gate_results,
    }
