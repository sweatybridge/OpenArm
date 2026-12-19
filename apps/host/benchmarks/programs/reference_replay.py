"""Frozen reference policy for Stage 3 `.npz` offline replay (mirrors real_yam).

Respects masked phases (holds until unmasked), refuses with zero inferences on
memory-removed controls, and steps through valid prompts otherwise.
"""


class Policy:
    def __init__(self):
        self.prompt_idx = 0

    def get_action(self, obs):
        if obs.get("memory_removed"):
            return {"control": "abort", "note": "Memory-removed control: refusing with 0 inferences"}
        if obs.get("masked_phase"):
            return {"control": "hold", "steps": 1}
        prompts = obs.get("valid_prompts", [])
        if self.prompt_idx >= len(prompts):
            return {"control": "done"}
        subgoal = prompts[self.prompt_idx]
        self.prompt_idx += 1
        return {"control": "policy", "steps": 2, "subgoal": subgoal}
