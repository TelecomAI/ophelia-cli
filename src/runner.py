from src.events import Stop, SubagentStart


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
                    raise NotImplementedError("Sub-agents not implemented yet")

                answer = await self.handler.process(event)

        finally:
            await gen.aclose()
