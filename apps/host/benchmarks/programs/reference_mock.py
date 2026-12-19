"""Frozen closed-loop reference policy for Stage 1 CPU `mock` tasks (0 VLM calls).

Solves `pick_cube`, `push_to_goal`, and `button_unmask_swap` (explicit memory).
"""

import math


class Policy:
    def __init__(self):
        self.remembered_side = None
        self.phase = 0

    def get_action(self, obs):
        task = obs["task"]

        if task == "button_unmask_swap":
            if obs.get("visible_target_side") is not None:
                self.remembered_side = obs["visible_target_side"]
                return {"control": "hold", "steps": 1}
            # After the swap, the target moved to the opposite cup
            target_side = "right" if self.remembered_side == "left" else "left"
            cup_xyz = obs["cups"][target_side]
            tcp = obs["tcp"]["xyz"]
            if math.hypot(tcp[0] - cup_xyz[0], tcp[1] - cup_xyz[1]) <= 0.03:
                return {"control": "done"}
            return {"control": "move", "xyz": cup_xyz}

        if task == "pick_cube":
            obj = obs["objects"]["target_object"]
            goal = obs["objects"]["goal"]
            if not obs["holding"]:
                tcp = obs["tcp"]["xyz"]
                dist = math.sqrt(sum((a - b) ** 2 for a, b in zip(tcp, obj)))
                if dist > 0.02:
                    return {"control": "move", "xyz": obj}
                return {"control": "gripper", "value": -1.0}
            if obj[2] < 0.14:
                return {"control": "move", "xyz": goal}
            return {"control": "done"}

        if task == "push_to_goal":
            obj = obs["objects"]["target_object"]
            goal = obs["objects"]["goal"]
            if math.hypot(obj[0] - goal[0], obj[1] - goal[1]) <= 0.04:
                return {"control": "done"}
            tcp = obs["tcp"]["xyz"]
            if math.hypot(tcp[0] - obj[0], tcp[1] - obj[1]) > 0.05 or tcp[2] > 0.05:
                return {"control": "move", "xyz": [obj[0], obj[1], 0.02]}
            return {"control": "move", "xyz": [goal[0], goal[1], 0.02]}

        return {"control": "done"}
