"""Naive baseline policy (delegates directly to base policy without harness logic).

Demonstrates failure on memory tasks (button_unmask_swap), dock-tool sequencing,
and hob heat-lockout refusal when run without X-Harness closed-loop policy code.
"""


class Policy:
    def get_action(self, obs):
        controls = obs.get("controls", [])
        if obs.get("remaining_steps", 1) <= 1:
            return {"control": "done"}
        if "policy" in controls:
            valid = obs.get("valid_prompts")
            prompt = valid[0] if valid else obs.get("instruction", "execute task")
            return {"control": "policy", "steps": 1, "subgoal": prompt}
        return {"control": "hold", "steps": 1}
