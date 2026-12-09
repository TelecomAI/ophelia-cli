import asyncio

from src.events import PermissionRequest, Stop, SubagentStart, SubagentTask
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


class FakeHandler:
    def __init__(self):
        self.events = []

    async def process(self, event):
        self.events.append(type(event).__name__)

        if isinstance(event, PermissionRequest):
            return [True]

        return None


def test_runner():
    handler = FakeHandler()
    runner = Runner(FakeAgent(), handler)

    result = asyncio.run(runner.run("Hello", "medium"))

    assert result == "Task completed"
    assert handler.events == ["PermissionRequest", "Stop"]


class FakeParentAgent:
    async def run(self, prompt, effort):
        answer = yield SubagentStart(
            subagents=(
                SubagentTask(
                    id="child_1",
                    task="Analyse ce fichier",
                    effort="medium",
                ),
            )
        )

        assert answer == {"child_1": "Analyse terminée"}
        yield Stop(text="Travail terminé")


class FakeChildRunner:
    async def run(self, prompt, effort):
        assert prompt == "Analyse ce fichier"
        assert effort == "medium"

        return "Analyse terminée"


def test_subagent_start():
    handler = FakeHandler()

    runner = Runner(
        FakeParentAgent(),
        handler,
        subagent_factory=lambda event: FakeChildRunner(),
    )

    result = asyncio.run(runner.run("Analyse mon projet", "medium"))

    assert result == "Travail terminé"
    assert handler.events == ["SubagentStart", "Stop"]
