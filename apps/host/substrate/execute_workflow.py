"""Start and await the durable execute -> oracle workflows.

Thin convenience wrappers over `SubstrateStore` workflow methods (`WorkflowRepo`).
"""
from __future__ import annotations


def start_execute_workflow(store, exec_id: str, plan_id: str, arm_id: str,
                           episode_id: str, activity_url: str,
                           workspace: str = "default", timeout_s: int = 120,
                           play_timeout_s: int = 900, poll_s: int = 2,
                           await_s: int | None = None,
                           label: str = "execute_oracle") -> dict:
    """Start the durable execute->oracle workflow and return its receipt."""
    iid = store.start_execute_workflow(
        exec_id, plan_id, arm_id, episode_id, activity_url,
        workspace=workspace, timeout_s=timeout_s,
        play_timeout_s=play_timeout_s, poll_s=poll_s, label=label,
    )
    wait = int(await_s if await_s is not None
               else max(timeout_s + 120, play_timeout_s + 300))
    return store.await_execution_receipt(iid, exec_id, wait)


def start_coverage_workflow(store, exec_id: str, plan_id: str, arm_id: str,
                            episode_id: str, t_offset: float, activity_url: str,
                            workspace: str = "default", await_s: int = 300,
                            label: str | None = None) -> dict:
    """Run the coverage oracle graph (adopt -> extract -> detect -> finalize)."""
    iid = store.start_coverage_workflow(
        exec_id, plan_id, arm_id, episode_id, t_offset, activity_url,
        workspace=workspace, label=label,
    )
    return store.await_execution_receipt(iid, exec_id, int(await_s))


def workflow_health(store, exec_id: str) -> dict:
    """The receipt plus its extracted stills: validation/diagnostic view."""
    return store.execution_health(exec_id)
