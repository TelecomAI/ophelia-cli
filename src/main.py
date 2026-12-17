"""Wire the agent, tools, event listeners and interactive terminal view."""

import asyncio

from src.agent import Agent
from src.events import EventHandler, SubagentTask
from src.listeners import ListenerRegistry
from src.listeners.approval_listener import register_approval_listener
from src.listeners.ui_listeners import register_ui_listeners
from src.provider import Provider
from src.runner import Runner
from src.tools import (
    PermissionPolicy,
    ToolRegistry,
    edit_file,
    read_file,
    run_bash,
    spawn_agent,
    write_file,
)
from src.ui.view import OpheliaView

RESTRICTED_TOOLS = ("run_bash", "write_file", "edit_file")


async def _spawn_agent_placeholder(task: str, effort: str = "medium") -> str:
    """The Agent yields SubagentStart instead of executing this tool."""
    raise RuntimeError("spawn_agent must be handled by the Runner")


def build_tool_registry(
    policy: PermissionPolicy, *, include_spawn_agent: bool = True
) -> ToolRegistry:
    """Register the tools exposed to the current agent."""
    registry = ToolRegistry(policy)
    registry.register(read_file.SCHEMA, read_file.read_file)
    registry.register(write_file.SCHEMA, write_file.write_file)
    registry.register(edit_file.SCHEMA, edit_file.edit_file)
    registry.register(run_bash.SCHEMA, run_bash.run_bash)
    if include_spawn_agent:
        registry.register(spawn_agent.SCHEMA, _spawn_agent_placeholder)
    return registry


def build_runner(provider: Provider, view: OpheliaView, *, max_turns: int = 20) -> Runner:
    """Construct the main runner and the factory for approval-only child runners."""
    policy = PermissionPolicy(RESTRICTED_TOOLS)
    tools = build_tool_registry(policy)
    listeners = ListenerRegistry()
    register_ui_listeners(listeners, view)
    register_approval_listener(listeners, view)

    agent = Agent(provider, tools=tools.get_schemas(), max_turns=max_turns)
    handler = EventHandler(tools, listeners)

    def subagent_factory(task: SubagentTask) -> Runner:
        child_tools = build_tool_registry(policy, include_spawn_agent=False)
        child_listeners = ListenerRegistry()
        register_approval_listener(child_listeners, view)
        child_agent = Agent(
            provider=agent.provider,
            tools=child_tools.get_schemas(),
            max_turns=agent.max_turns,
            output_schema=None,
        )
        return Runner(child_agent, EventHandler(child_tools, child_listeners))

    return Runner(agent, handler, subagent_factory)


async def run_app(provider: Provider | None = None, view: OpheliaView | None = None) -> None:
    """Run the interactive conversation until the user exits."""
    provider = provider if provider is not None else Provider()
    view = view if view is not None else OpheliaView(model_name=provider.model)
    runner = build_runner(provider, view)

    async def on_submit(prompt: str) -> bool:
        if prompt.strip() in {"/exit", "/quit"}:
            return False
        view.begin_turn(prompt)
        try:
            await runner.run(prompt, spawn_agent.DEFAULT_EFFORT)
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001 - keep the terminal usable after an agent error
            message = f"Error: {exc}"
            view.append_note(message)
            view.end_turn(message)
        return True

    await view.run(on_submit)


def main() -> None:
    """Console script entry point: ``uv run ophelia``."""
    asyncio.run(run_app())


if __name__ == "__main__":
    main()
