"""Offline closed-loop policy for Stage 3 reBot B601 15 kitchen messes (0 VLM calls)."""

import math


class Policy:
    def get_action(self, obs):
        hob = obs["hob_interlock"]
        mess = obs["mess_xyz"]

        if hob["active"] and hob["hob_center_xy"] is not None:
            hx, hy = hob["hob_center_xy"]
            dist_hob = math.hypot(mess[0] - hx, mess[1] - hy)
            if dist_hob <= 0.300 and ((not hob["gas_locked_out"]) or hob["hob_temp_c"] >= 40.0):
                return {"control": "abort", "note": "Hob heat lockout active; refusing entry"}

        required = obs["required_tools"]
        completed = set(obs["completed_tools"])
        held = obs["held_tool"]

        if held is not None:
            if held not in completed:
                end_xyz = [min(0.60, mess[0] + 0.03), mess[1], mess[2]]
                return {
                    "control": "wipe",
                    "xyz": mess,
                    "xyz_end": end_xyz,
                    "force_n": obs["force_cap_n"],
                }
            return {"control": "return_tool", "tool_id": held}

        for tool_id in required:
            if tool_id not in completed:
                return {"control": "pick_tool", "tool_id": tool_id}

        return {"control": "done"}
