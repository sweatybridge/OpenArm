#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""CPU MuJoCo MIT-mode digital twin speaking `rebot-edge serve`'s HTTP API.

Adapted from Yakamoz-27/rebot-b601-pingpong (`real/drivers.py` -> `MujocoDriver`):
  * Uses Seeed/Yang-Ci's `ReBot_Arm_DigitalTwin_RS/rs_arm.xml` (never Menagerie
    `rebot_devarm`, whose joint signs are flipped).
  * Disables `mjDSBL_CONTACT` for free-space dry runs (otherwise welded
    `base_link` <-> `link1` contacts lock joint 1).
  * Applies MIT `kd` as implicit `dof_damping`, sets reflected rotor inertia
    `ARMATURE`, and clips torque to `EFFORT_LIMITS`.

When `mujoco` or `rs_arm.xml` is unavailable (e.g. lightweight CI), falls back
to a deterministic analytical MIT-PD + `rebot_ik.gravity_torques()` rigid-body
integrator with the same gains, armature, and effort limits so `selftest.py`,
`physical_eval.py`, and `x_harness` can always exercise realistic joint sag and
tracking dynamics on CPU.

Usage:
    python examples/host/tests/mujoco_edge.py --port 8081 --allow-execute
    python examples/host/tests/mujoco_edge.py --xml path/to/rs_arm.xml --port 8081
"""

from __future__ import annotations

import argparse
import json
import sys
import threading
import time
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np

HOST_APP = Path(__file__).resolve().parents[1] / "app"
if str(HOST_APP) not in sys.path:
    sys.path.insert(0, str(HOST_APP))

import rebot_ik  # noqa: E402
import traj  # noqa: E402

DEFAULT_KP = np.array([50.0, 150.0, 150.0, 50.0, 50.0, 50.0, 50.0], dtype=float)
DEFAULT_KD = np.array([3.0, 10.0, 10.0, 5.0, 4.0, 4.0, 4.0], dtype=float)
DEFAULT_ARMATURE = np.array([0.02, 0.02, 0.02, 0.005, 0.005, 0.005, 0.005], dtype=float)
EFFORT_LIMITS = np.array([traj.EFFORT_LIMITS[i] for i in traj.IDS], dtype=float)


def parse_gain_spec(spec_str: str | None, defaults: np.ndarray, ids: list[int]) -> np.ndarray:
    """Parse `rebot-edge` gain spec like `50,2:150,3:150` into a per-joint vector."""
    out = np.array([defaults[min(i - 1, len(defaults) - 1)] for i in ids], dtype=float)
    if not spec_str:
        return out
    parts = [p.strip() for p in str(spec_str).split(",") if p.strip()]
    id_to_idx = {mid: idx for idx, mid in enumerate(ids)}
    for part in parts:
        if ":" in part:
            k, v = part.split(":", 1)
            mid = int(k.strip())
            if mid in id_to_idx:
                out[id_to_idx[mid]] = float(v.strip())
        else:
            out[:] = float(part)
    return out


class MujocoEdgeSimulator:
    """Simulates B601-RS MIT-mode trajectory playback in MuJoCo or analytical fallback."""

    def __init__(
        self,
        xml_path: Path | str | None = None,
        q_init: np.ndarray | list[float] | None = None,
        physics_dt: float = 0.001,
        armature: np.ndarray | None = None,
        include_friction: bool = False,
        friction_scale: float = 1.0,
    ):
        self.physics_dt = float(physics_dt)
        self.armature = np.asarray(DEFAULT_ARMATURE if armature is None else armature, dtype=float)
        self.include_friction = bool(include_friction)
        self.friction_scale = float(friction_scale)
        self.ids = list(traj.IDS)
        self.q = np.zeros(len(self.ids), dtype=float) if q_init is None else np.asarray(q_init, dtype=float).copy()
        self.dq = np.zeros_like(self.q)
        self.backend = "analytical-mit"
        self._mj = None
        self._model = None
        self._data = None
        self._qadr = None
        self._vadr = None
        self._act = None
        self._lock = threading.Lock()

        if xml_path is not None and Path(xml_path).is_file():
            try:
                import mujoco

                self._mj = mujoco
                self._model = mujoco.MjModel.from_xml_path(str(xml_path))
                self._model.opt.timestep = self.physics_dt
                # Official rs_arm.xml welds base_link to world, causing base_link-link1
                # contacts that lock joint 1. Disable contacts for free-space dry runs.
                self._model.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_CONTACT
                self._data = mujoco.MjData(self._model)
                names = list(rebot_ik.JOINT_NAMES)
                self._qadr = np.array([self._model.joint(n).qposadr[0] for n in names])
                self._vadr = np.array([self._model.joint(n).dofadr[0] for n in names])
                self._act = np.array([self._model.actuator(f"{n}_motor").id for n in names])
                self._model.dof_armature[self._vadr] = self.armature[: len(names)]
                self._data.qpos[self._qadr] = self.q[: len(names)]
                mujoco.mj_forward(self._model, self._data)
                self.backend = "mujoco"
            except Exception:
                self._mj = None
                self._model = None
                self.backend = "analytical-mit"

    def get_pose(self) -> dict:
        with self._lock:
            return {
                "ok": True,
                "ids": list(self.ids),
                "q": [round(float(v), 6) for v in self.q],
                "backend": self.backend,
            }

    def play_trajectory(
        self,
        trajectory: dict,
        kp_spec: str | None = None,
        kd_spec: str | None = None,
        dry: bool = False,
    ) -> dict:
        """Validate and simulate a `rebot-joint-trajectory` JSON, returning `rebot-trajectory-log` v2."""
        traj.validate(trajectory)
        ids = [int(i) for i in trajectory["ids"]]
        n = len(ids)
        kp = parse_gain_spec(kp_spec, DEFAULT_KP, ids)
        kd = parse_gain_spec(kd_spec, DEFAULT_KD, ids)
        effort_lim = np.array([traj.EFFORT_LIMITS.get(i, 14.0) for i in ids], dtype=float)
        hz = float(trajectory.get("control_hz") or traj.DEFAULT_HZ)
        waypoints = trajectory["waypoints"]

        if dry:
            return {
                "ok": True,
                "executed": False,
                "dry": True,
                "backend": self.backend,
                "output": f"dry-run validated {len(waypoints)} waypoints at {hz:.1f} Hz",
            }

        with self._lock:
            q = self.q[:n].copy()
            dq = np.zeros(n, dtype=float)
            # Start from the trajectory's first waypoint (simulating the edge ease-in ramp).
            q[:] = np.asarray(waypoints[0]["q"], dtype=float)

            if self.backend == "mujoco" and self._model is not None:
                m_arm = min(n, len(self._qadr))
                self._model.dof_damping[self._vadr[:m_arm]] = kd[:m_arm]
                self._data.qpos[self._qadr[:m_arm]] = q[:m_arm]
                self._data.qvel[self._vadr[:m_arm]] = 0.0
                self._mj.mj_forward(self._model, self._data)

            # Effective diagonal inertia for analytical MIT integrator (reflected rotor + link approx).
            j_eff = np.array([0.08, 0.14, 0.10, 0.025, 0.02, 0.015, 0.01])[:n] + self.armature[:n]
            limits = np.vstack([rebot_ik.LIMITS, np.array([[0.0, 5.2]])])[:n]

            samples = []
            max_err_val = 0.0
            max_err_motor = ids[0]
            prev_t = float(waypoints[0]["t"])

            for idx, wp in enumerate(waypoints):
                t_wp = float(wp["t"])
                dt_wp = max(t_wp - prev_t, 1.0 / hz) if idx > 0 else 0.0
                prev_t = t_wp
                q_des = np.asarray(wp["q"], dtype=float)
                v_des = np.asarray(wp.get("v") or np.zeros(n), dtype=float)
                tau_ff = np.asarray(wp.get("tau") or np.zeros(n), dtype=float)

                substeps = max(1, int(round(dt_wp / self.physics_dt))) if idx > 0 else 1
                sub_dt = dt_wp / substeps if idx > 0 else self.physics_dt
                tau_applied = np.zeros(n, dtype=float)

                for _ in range(substeps):
                    if self.backend == "mujoco" and self._model is not None:
                        m_arm = min(n, len(self._qadr))
                        q_m = self._data.qpos[self._qadr[:m_arm]]
                        dq_m = self._data.qvel[self._vadr[:m_arm]]
                        # kd is in dof_damping for implicit stability; apply kd*v_des as feedforward.
                        tau_m = kp[:m_arm] * (q_des[:m_arm] - q_m) + kd[:m_arm] * v_des[:m_arm] + tau_ff[:m_arm]
                        tau_m = np.clip(tau_m, -effort_lim[:m_arm], effort_lim[:m_arm])
                        self._data.ctrl[self._act[:m_arm]] = tau_m
                        self._mj.mj_step(self._model, self._data)
                        q[:m_arm] = self._data.qpos[self._qadr[:m_arm]]
                        dq[:m_arm] = self._data.qvel[self._vadr[:m_arm]]
                        tau_applied[:m_arm] = tau_m - kd[:m_arm] * dq_m
                        if n > m_arm:
                            q[m_arm:] = q_des[m_arm:]
                            dq[m_arm:] = v_des[m_arm:]
                    else:
                        # Analytical MIT-mode PD + exact URDF gravity torques from rebot_ik.
                        g_arm = rebot_ik.gravity_torques(q[: min(n, 6)]) if n >= 6 else np.zeros(n)
                        g_full = np.zeros(n, dtype=float)
                        g_full[: len(g_arm)] = g_arm
                        tau_cmd = kp * (q_des - q) + kd * (v_des - dq) + tau_ff
                        tau_applied = np.clip(tau_cmd, -effort_lim, effort_lim)
                        tau_fric = traj.friction_ff(dq, self.friction_scale) if self.include_friction else np.zeros(n)
                        ddq = (tau_applied - g_full - tau_fric) / j_eff
                        dq = dq + ddq * sub_dt
                        q = np.clip(q + dq * sub_dt, limits[:, 0] - 0.05, limits[:, 1] + 0.05)

                errs = np.abs(q_des - q)
                j_worst = int(np.argmax(errs))
                if float(errs[j_worst]) > max_err_val:
                    max_err_val = float(errs[j_worst])
                    max_err_motor = ids[j_worst]

                samples.append({
                    "t": round(t_wp, 6),
                    "cmd": [round(float(v), 6) for v in q_des],
                    "meas": [round(float(v), 6) for v in q],
                    "vel": [round(float(v), 5) for v in dq],
                    "tau": [round(float(v), 4) for v in tau_applied],
                })

            self.q[:n] = q
            self.dq[:n] = dq

        telemetry = {
            "format": "rebot-trajectory-log",
            "version": 2,
            "created": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "trajectory": "<mujoco-edge>",
            "ids": ids,
            "kp": {str(i): float(k) for i, k in zip(ids, kp)},
            "kd": {str(i): float(d) for i, d in zip(ids, kd)},
            "control_hz": int(round(hz)),
            "speed": 1.0,
            "samples": samples,
            "follow_error_max": {"motor": int(max_err_motor), "rad": round(max_err_val, 5)},
        }
        return {
            "ok": True,
            "executed": True,
            "stopped": False,
            "grasp_missed": False,
            "backend": self.backend,
            "output": f"[{self.backend}] simulated {len(samples)} samples; max_follow_err={max_err_val:.4f} rad (motor {max_err_motor})",
            "telemetry": telemetry,
        }


def make_server(
    host: str = "127.0.0.1",
    port: int = 8081,
    sim: MujocoEdgeSimulator | None = None,
    allow_execute: bool = True,
    token: str = "",
) -> ThreadingHTTPServer:
    simulator = sim or MujocoEdgeSimulator()
    started = time.monotonic()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):  # noqa: A002
            return

        def _send(self, code: int, body: dict):
            raw = json.dumps(body).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def _authorised(self) -> bool:
            if not token:
                return True
            return self.headers.get("X-Rebot-Token", "") == token

        def do_GET(self):  # noqa: N802
            parsed = urllib.parse.urlsplit(self.path)
            if parsed.path == "/health":
                self._send(200, {
                    "ok": True,
                    "version": "mujoco-edge-0.1",
                    "channel": "mujoco",
                    "can_up": True,
                    "allow_execute": allow_execute,
                    "playing": False,
                    "backend": simulator.backend,
                    "uptime_s": int(time.monotonic() - started),
                })
                return
            if not self._authorised():
                self._send(401, {"ok": False, "error": "missing or wrong X-Rebot-Token"})
                return
            if parsed.path == "/pose":
                self._send(200, simulator.get_pose())
                return
            self._send(404, {"ok": False, "error": "no such path"})

        def do_POST(self):  # noqa: N802
            parsed = urllib.parse.urlsplit(self.path)
            if not self._authorised():
                self._send(401, {"ok": False, "error": "missing or wrong X-Rebot-Token"})
                return
            if parsed.path == "/stop":
                self._send(200, {"ok": True, "stopped": False})
                return
            if parsed.path == "/play":
                query = dict(urllib.parse.parse_qsl(parsed.query))
                dry = query.get("dry") in ("1", "true")
                if not dry and not allow_execute:
                    self._send(403, {"ok": False, "error": "execution is disabled: start with --allow-execute"})
                    return
                length = int(self.headers.get("Content-Length", "0") or 0)
                raw = self.rfile.read(length)
                try:
                    trajectory = json.loads(raw.decode("utf-8"))
                    res = simulator.play_trajectory(
                        trajectory,
                        kp_spec=query.get("kp"),
                        kd_spec=query.get("kd"),
                        dry=dry,
                    )
                    self._send(200, res)
                except Exception as exc:  # noqa: BLE001
                    self._send(400, {"ok": False, "error": str(exc)})
                return
            self._send(404, {"ok": False, "error": "no such path"})

    return ThreadingHTTPServer((host, port), Handler)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8081)
    parser.add_argument("--xml", type=Path, default=None, help="Path to ReBot_Arm_DigitalTwin_RS rs_arm.xml")
    parser.add_argument("--allow-execute", action="store_true", help="Allow live simulated playback on POST /play")
    parser.add_argument("--token", default="", help="Optional X-Rebot-Token")
    args = parser.parse_args(argv)

    sim = MujocoEdgeSimulator(xml_path=args.xml)
    server = make_server(args.host, args.port, sim=sim, allow_execute=args.allow_execute, token=args.token)
    print(f"[mujoco-edge] listening on http://{args.host}:{args.port} (backend={sim.backend})")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
