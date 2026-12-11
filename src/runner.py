"""Drive agent events, tool handlers and concurrent sub-agents."""

import asyncio
from collections.abc import Callable

from src.agent import Agent
from src.events import EventHandler, Stop, SubagentStart, SubagentTask


class Runner:
    def __init__(
        self,
        agent: Agent,
        handler: EventHandler,
        subagent_factory: Callable[[SubagentTask], Runner] | None = None,
    ) -> None:
        self.agent = agent
        self.handler = handler
        self.subagent_factory = subagent_factory

    async def run(self, prompt: str, effort: str) -> str:
        gen = self.agent.run(prompt, effort)
        answer = None

        try:
            while True:
                event = await gen.asend(answer)

                if isinstance(event, Stop):
                    await self.handler.process(event)
                    return event.text

                if isinstance(event, SubagentStart):
                    await self.handler.process(event)
                    running = {}
                    async with asyncio.TaskGroup() as group:
                        for task in event.subagents:
                            running[task.id] = group.create_task(self._run_subagent(task))
                    answer = {task_id: job.result() for task_id, job in running.items()}
                else:
                    answer = await self.handler.process(event)
        finally:
            await gen.aclose()

    async def _run_subagent(self, task: SubagentTask) -> str:
        try:
            if self.subagent_factory is None:
                raise RuntimeError("no sub-agent factory configured")
            child = self.subagent_factory(task)
            return await child.run(task.task, task.effort)
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001 - child failures are reported, not raised
            return f"Error: sub-agent failed: {exc}"
