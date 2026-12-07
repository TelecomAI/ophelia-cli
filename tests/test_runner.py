import asyncio

from src.events import PermissionRequest, Stop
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
