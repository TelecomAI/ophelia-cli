import asyncio

import pytest

from src.events import (
    PermissionRequest,
    PostToolUse,
    PreToolUse,
    Stop,
    SubagentStart,
    SubagentTask,
)
from src.runner import Runner


class FakeAgent:
    async def run(self, prompt, effort):
        answer = yield PermissionRequest(
            id="test_1",
            tool_name="run_bash",
            args={"command": "echo hello"},
        )

        assert answer == [True]

        yield Stop(text="Task completed")


class FakeToolAgent:
    async def run(self, prompt, effort):
        assert prompt == "Hello"
        assert effort == "medium"

        answer = yield PermissionRequest(
            id="test_1",
            tool_name="run_bash",
            args={"command": "echo hello"},
        )
        assert answer == [True]

        answer = yield PreToolUse(
            id="test_1",
            tool_name="run_bash",
            args={"command": "echo hello"},
        )
        assert answer == ["ran run_bash"]

        yield PostToolUse(id="test_1", tool_name="run_bash", result="ran run_bash")
        yield Stop(text="Task completed")


class FakeHandler:
    def __init__(self):
        self.events = []

    async def process(self, event):
        self.events.append(type(event).__name__)

        if isinstance(event, PermissionRequest):
            return [True]
        if isinstance(event, PreToolUse):
            return [f"ran {event.tool_name}"]

        return None


def test_runner():
    handler = FakeHandler()
    runner = Runner(FakeAgent(), handler)

    result = asyncio.run(runner.run("Hello", "medium"))

    assert result == "Task completed"
    assert handler.events == ["PermissionRequest", "Stop"]


def test_runner_answers_permission_and_tool_events():
    handler = FakeHandler()
    runner = Runner(FakeToolAgent(), handler)

    result = asyncio.run(runner.run("Hello", "medium"))

    assert result == "Task completed"
    assert handler.events == [
        "PermissionRequest",
        "PreToolUse",
        "PostToolUse",
        "Stop",
    ]


class FakeParallelParentAgent:
    async def run(self, prompt, effort):
        answer = yield SubagentStart(
            subagents=(
                SubagentTask(id="child_1", task="First task", effort="medium"),
                SubagentTask(id="child_2", task="Second task", effort="high"),
            )
        )

        assert answer == {
            "child_1": "First task done",
            "child_2": "Second task done",
        }
        yield Stop(text="Both done")


def test_subagents_run_in_parallel_and_answer_with_results_by_id():
    active = 0
    max_active = 0
    seen = []

    class ParallelChildRunner:
        def __init__(self, task):
            self.task = task

        async def run(self, prompt, effort):
            nonlocal active, max_active
            assert prompt == self.task.task
            assert effort == self.task.effort
            seen.append(prompt)
            active += 1
            max_active = max(max_active, active)
            await asyncio.sleep(0)
            active -= 1
            return f"{prompt} done"

    handler = FakeHandler()
    runner = Runner(
        FakeParallelParentAgent(),
        handler,
        subagent_factory=lambda task: ParallelChildRunner(task),
    )

    result = asyncio.run(runner.run("Run both", "medium"))

    assert result == "Both done"
    assert max_active == 2
    assert sorted(seen) == ["First task", "Second task"]
    assert handler.events == ["SubagentStart", "Stop"]


class FakeFailingParentAgent:
    async def run(self, prompt, effort):
        answer = yield SubagentStart(
            subagents=(
                SubagentTask(id="bad", task="Fail"),
                SubagentTask(id="good", task="Succeed"),
            )
        )

        assert answer == {
            "bad": "Error: sub-agent failed: boom",
            "good": "Succeeded",
        }
        yield Stop(text="Recovered")


def test_failing_child_returns_an_error_and_does_not_stop_the_others():
    class MixedChildRunner:
        def __init__(self, task):
            self.task = task

        async def run(self, prompt, effort):
            if self.task.id == "bad":
                raise RuntimeError("boom")
            await asyncio.sleep(0)
            return "Succeeded"

    handler = FakeHandler()
    runner = Runner(
        FakeFailingParentAgent(),
        handler,
        subagent_factory=lambda task: MixedChildRunner(task),
    )

    result = asyncio.run(runner.run("Run both", "medium"))

    assert result == "Recovered"
    assert handler.events == ["SubagentStart", "Stop"]


class FakeHangingParentAgent:
    closed = False

    async def run(self, prompt, effort):
        try:
            yield SubagentStart(
                subagents=(
                    SubagentTask(id="child_1", task="First task", effort="medium"),
                    SubagentTask(id="child_2", task="Second task", effort="medium"),
                )
            )
        finally:
            self.closed = True


def test_cancellation_stops_all_subagents():
    async def scenario():
        both_started = asyncio.Event()
        never = asyncio.Event()
        started = []
        cancelled = []

        class HangingChildRunner:
            async def run(self, prompt, effort):
                started.append(prompt)
                if len(started) == 2:
                    both_started.set()
                try:
                    await never.wait()
                except asyncio.CancelledError:
                    cancelled.append(prompt)
                    raise

        parent = FakeHangingParentAgent()
        runner = Runner(
            parent,
            FakeHandler(),
            subagent_factory=lambda task: HangingChildRunner(),
        )
        task = asyncio.create_task(runner.run("Run both", "medium"))
        await asyncio.wait_for(both_started.wait(), timeout=1.0)

        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, timeout=1.0)

        assert sorted(cancelled) == ["First task", "Second task"]
        assert parent.closed is True

    asyncio.run(scenario())
