"""delegate_task spawn diagnostics: argument-key echo, message-on-spawn handling, tasks recovery.

Live context (kejarbeasiswa/kejar-knowledge-app#13): a weak model on the chat-completions path
sent the spawn payload under the steer/continue ``message`` parameter (or an empty ``tasks``)
and every retry got the same opaque "No tasks provided". The error must name the keys the caller
actually sent, ``message`` must still mean steer/continue, and a task list that unambiguously
landed under ``message`` is recovered instead of failing the run.
"""

import json
from unittest.mock import MagicMock

import pytest

from agent.subagents import routes as routes_mod
from agent.subagents import spawn as spawn_mod
from agent.subagents.routes import TaskRoute
from agent.subagents.spawn import delegate_task
from tools import delegate_task_tool as delegate_task_tool_mod
from tools.delegate_tool_tasks import _normalize_task_list, _recover_tasks_from_message
from tools.registry import registry


class _Parent:
    """Bare parent stand-in: the spawn path reaches argument normalisation, never a child."""


def _error(out: str) -> str:
    return json.loads(out)["error"]


# ── recovered payloads ───────────────────────────────────────────────────────

def test_recover_tasks_from_message_accepts_list_of_goal_objects():
    tasks = [{"goal": "Review changeset 01a249da", "context": "read-only"}]
    assert _recover_tasks_from_message(tasks) == tasks
    assert _recover_tasks_from_message(json.dumps(tasks)) == tasks


@pytest.mark.parametrize("value", [
    None, "", "Please review changeset 01a249da", "[]", [{"context": "no goal"}],
    [{"goal": ""}], [{"goal": 42}], {"goal": "single object, not a list"},
    "[{\"goal\": not json",
])
def test_recover_tasks_from_message_refuses_ambiguous_payloads(value):
    assert _recover_tasks_from_message(value) is None


def test_normalize_task_list_recovers_a_json_tasks_array_from_message():
    tasks = [{"goal": "Review changeset 01a249da for the review loop", "context": "c"}]
    task_list, err = _normalize_task_list(
        None, None, None, None, "leaf", 10,
        message=json.dumps(tasks), received_args={"action": "spawn", "message": "..."},
    )
    assert err is None
    assert task_list[0]["goal"] == tasks[0]["goal"]


# ── error quality (issue requirements 2 and 3) ──────────────────────────────

def test_spawn_with_message_names_the_key_and_the_steer_alternative():
    secret = "Please review changeset 01a249da and return a verdict"
    out = delegate_task(action="spawn", message=secret, parent_agent=_Parent(),
                        received_args={"action": "spawn", "message": secret})
    err = _error(out)
    assert err.startswith("No tasks provided")  # existing prefix/greps keep working
    assert "Received argument keys: action, message." in err
    assert "'message' is only for action='steer'/'continue'" in err
    assert "pass the task array as 'tasks'" in err
    assert secret not in out  # values are never echoed


def test_spawn_missing_tasks_echoes_received_argument_names_only():
    secret = "a context value that must not appear in the error"
    out = delegate_task(action="spawn", context=secret, parent_agent=_Parent(),
                        received_args={"action": "spawn", "context": secret})
    err = _error(out)
    assert err.startswith("No tasks provided")
    assert "Received argument keys: action, context." in err
    assert "'message' is only" not in err
    assert secret not in out


def test_spawn_error_still_teaches_the_shape_without_received_args():
    """Direct Python callers pass no received_args: the legacy teaching text survives."""
    err = _error(delegate_task(parent_agent=_Parent()))
    assert err.startswith("No tasks provided. Pass tasks=[{goal: '...', context: '...'}, ...]")


def test_control_actions_still_accept_message():
    out = delegate_task(action="steer", subagent_id="no-such-child", message="do X",
                        parent_agent=_Parent())
    assert "No tasks provided" not in out
    assert "subagent" in _error(out).lower()


# ── plumbing: the registry handler and the agent dispatch site forward the keys ──

def test_registry_handler_forwards_received_argument_keys(monkeypatch):
    def _stop(task_list, cfg, credentials_cfg, parent_agent):
        return [], "reached-normalisation"

    monkeypatch.setattr(spawn_mod, "_routes_for", _stop)
    message = "Please review changeset 01a249da"
    out = registry.get_entry("delegate_task").handler(
        {"action": "spawn", "message": message}, parent_agent=_Parent(),
    )
    err = _error(out)
    assert "Received argument keys: action, message." in err
    assert message not in out


def test_agent_dispatch_site_forwards_received_argument_keys(monkeypatch):
    from run_agent import AIAgent

    out = AIAgent._dispatch_delegate_task(
        MagicMock(_delegate_depth=0), {"action": "spawn", "message": "review it"},
    )
    err = _error(out)
    assert "Received argument keys: action, message." in err


# ── recovery runs before the spawn refuses ──────────────────────────────────

def test_spawn_recovers_tasks_array_that_arrived_under_message(monkeypatch):
    seen = {}

    def _capture(task_list, cfg, credentials_cfg, parent_agent):
        seen["task_list"] = [dict(task) for task in task_list]
        return [], "reached-normalisation"

    monkeypatch.setattr(spawn_mod, "_routes_for", _capture)
    tasks = [{"goal": "Review changeset 01a249da for the review loop", "context": "read-only"}]
    out = delegate_task(message=json.dumps(tasks), parent_agent=_Parent(),
                        received_args={"action": "spawn", "message": json.dumps(tasks)})
    assert "No tasks provided" not in out
    assert "reached-normalisation" in out
    assert seen["task_list"][0]["goal"] == tasks[0]["goal"]


# ── profile_routes schema (the researcher's delegation backend) ─────────────

def _profile_routes_schema(monkeypatch):
    monkeypatch.setattr(delegate_task_tool_mod.delegate_tool_config, "_load_config", dict)
    monkeypatch.setattr(
        routes_mod, "schema_extension",
        lambda config: ({"profile": {"type": "string", "description": "Target profile."}},
                        "Spawn this task under a profile."),
    )
    return delegate_task_tool_mod._build_dynamic_schema_overrides()


def test_profile_routes_extension_keeps_tasks_and_adds_the_per_task_param(monkeypatch):
    overrides = _profile_routes_schema(monkeypatch)
    params = overrides["parameters"]
    tasks = params["properties"]["tasks"]
    assert tasks["type"] == "array"
    assert isinstance(tasks["maxItems"], int) and tasks["maxItems"] >= 1
    assert {"goal", "context", "profile"} <= set(tasks["items"]["properties"])
    assert tasks["items"]["required"] == ["goal"]
    assert "Spawn this task under a profile." in overrides["description"]
    # The extension is applied per call: the static schema is never mutated.
    assert "profile" not in delegate_task_tool_mod.DELEGATE_TASK_SCHEMA["parameters"]["properties"]["tasks"]["items"]["properties"]
    json.dumps(params)  # provider-serializable


def test_three_consecutive_profile_routes_spawns_keep_tasks_and_profile(monkeypatch):
    """Acceptance gate (GH#13): >=3 consecutive spawn calls under the profile_routes schema reach
    dispatch with the task list and per-task `profile` intact. Stubs only; no model, no child."""
    overrides = _profile_routes_schema(monkeypatch)
    served = overrides["parameters"]["properties"]["tasks"]["items"]["properties"]
    assert "profile" in served

    captured = []

    def _routes(task_list, cfg, credentials_cfg, parent_agent):
        return [TaskRoute(creds={"model": "stub-model", "provider": "stub"},
                          routing_cfg={}) for _ in task_list], None

    def _build_children(task_list, *args, **kwargs):
        captured.append([dict(task) for task in task_list])
        return None, "gate-stop"

    monkeypatch.setattr(spawn_mod, "_routes_for", _routes)
    monkeypatch.setattr(spawn_mod, "_build_children", _build_children)

    for i in range(3):
        out = delegate_task(
            tasks=[{"goal": f"Review changeset batch {i} for the review loop",
                    "context": "read-only", "profile": "kejar-reviewer"}],
            parent_agent=_Parent(),
            received_args={"tasks": [...]},
        )
        assert "gate-stop" in out

    assert len(captured) == 3
    for i, batch in enumerate(captured):
        assert len(batch) == 1
        assert batch[0]["goal"] == f"Review changeset batch {i} for the review loop"
        assert batch[0]["profile"] == "kejar-reviewer"
