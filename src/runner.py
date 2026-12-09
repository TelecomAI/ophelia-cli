import asyncio

from src.events import Stop, SubagentStart, SubagentTask


class Runner:
    def __init__(self, agent, handler, subagent_factory=None):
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
                    results = {}
                    for task in event.subagents:
                        results[task.id] = await self._run_subagent(task)
                    answer = results
                    continue
                answer = await self.handler.process(event)

        finally:
            await gen.aclose()

    async def _run_subagent(self, task: SubagentTask) -> str:
        if self.subagent_factory is None:
            return "Error: sub-agent failed: no factory configured"

        try:
            child_runner = self.subagent_factory(task)
            return await child_runner.run(task.task, task.effort)

        except asyncio.CancelledError:
            raise

        except Exception as exc:  # noqa: BLE001
            return f"Error: sub-agent failed: {exc}"
