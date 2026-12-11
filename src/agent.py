import json
from collections.abc import AsyncGenerator
from dataclasses import dataclass, field
from typing import Any

from pydantic import BaseModel, ValidationError

from src.events import (
    ClarificationRequest,
    Event,
    InvalidContentSchema,
    MessageDisplay,
    PermissionRequest,
    PostToolUse,
    PreToolUse,
    Stop,
    SubagentStart,
    SubagentStop,
    ThinkingDisplay,
)
from src.prompts import Environment, build_system_prompt
from src.provider import Provider, ToolCall
from src.tools.ask_user import validate_ask_user_args
from src.tools.spawn_agent import VALID_EFFORTS, validate_spawn_agent_args

MAX_TURNS_MESSAGE = "Maximum agent turns reached ({max_turns})."
TOOL_DENIED_RESULT = "Tool call denied by user"
TOOL_NO_RESULT = "Error: the tool call returned no result."
TOOL_INTERRUPTED_RESULT = "Error: the tool call was interrupted before it returned a result."
INVALID_SPAWN_ARGS_RESULT = "Error: invalid spawn_agent arguments: {error}"
INVALID_ASK_USER_ARGS_RESULT = "Error: invalid ask_user arguments: {error}"
ASK_USER_NO_ANSWER_RESULT = "Error: the user did not answer the clarifying question."
MAX_TURNS_SUMMARY_PROMPT = (
    "You have reached the maximum number of turns ({max_turns}) and cannot call any more "
    "tools. Reply now with a short summary of what you did, what is left to do, and any "
    "result you already have."
)


@dataclass
class _ModelTurn:
    """What the model produced during one provider call."""

    content: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)


class Agent:
    def __init__(
        self,
        provider: Provider,
        tools: list[dict] | None = None,
        max_turns: int = 20,
        output_schema: type[BaseModel] | dict[str, Any] | None = None,
    ) -> None:
        """Initialize the agent.

        Args:
            provider (Provider): The provider to use. The system prompt is built
                from the tool schemas and the detected environment.
            tools (list[dict], optional): Tool schemas sent to the provider.
            max_turns (int, optional): Max number of turns. Defaults to 20.
        """

        if max_turns < 1:
            raise ValueError("max_turns must be at least 1")

        self.provider = provider
        self.tools = tools or []

        self.system_prompt = build_system_prompt(
            tool_names=[
                tool_name
                for tool in self.tools
                if (tool_name := tool["function"]["name"]) is not None
            ],
            environment=Environment.detect(),
        )
        self.max_turns = max_turns
        self.output_schema: type[BaseModel] | dict[str, Any] | None = output_schema
        self.history: list[dict] = [
            {"role": "system", "content": self.system_prompt}
        ]  # TODO: possibly forgets first message after a long session

    async def run(
        self,
        user_input: str,
        effort: str,
        stream: bool = True,
    ) -> AsyncGenerator[Event, Any]:
        """
        Run one invocation of the agent.

        Args:
            user_input (str): The user message to send to the model.
            effort (str, optional): Reasoning effort for this run only.
            stream (bool, optional): Whether to stream the model response chunk by
                chunk. When False, one non-streaming provider call is made per turn
                and the whole message is emitted as a single MessageDisplay event.
                Defaults to True.
        """

        if effort is None or effort not in VALID_EFFORTS:
            raise ValueError(f"effort must be one of {VALID_EFFORTS}")

        self.history.append({"role": "user", "content": user_input})

        turn: int = 0
        while True:
            turn += 1
            model_turn = _ModelTurn()
            async for event in self._call_model(model_turn, effort, stream):
                yield event

            full_content = model_turn.content
            tool_calls = model_turn.tool_calls
            self._append_assistant_message(model_turn)

            # Every tool call in the assistant message must get a tool result in the
            # history, even if the caller closes the generator (or throws into it)
            # mid-loop. Otherwise the next provider call would be rejected.
            answered = 0
            try:
                for tool_call in tool_calls:
                    is_spawn = tool_call.name == "spawn_agent"
                    is_ask = tool_call.name == "ask_user"
                    task, effort_arg = "", ""
                    question, options, default = "", (), ""
                    invalid_args: str | None = None
                    if is_spawn:
                        try:
                            task, effort_arg = validate_spawn_agent_args(**tool_call.arguments)
                        except (TypeError, ValueError) as exc:
                            invalid_args = INVALID_SPAWN_ARGS_RESULT.format(error=exc)
                    elif is_ask:
                        try:
                            question, options, default = validate_ask_user_args(
                                **tool_call.arguments
                            )
                        except (TypeError, ValueError) as exc:
                            invalid_args = INVALID_ASK_USER_ARGS_RESULT.format(error=exc)

                    if invalid_args is not None:
                        # Nothing can run: report the error to the model without
                        # asking for permission or starting a sub-agent.
                        self.history.append(
                            {"role": "tool", "tool_call_id": tool_call.id, "content": invalid_args}
                        )
                        answered += 1
                        yield PostToolUse(
                            id=tool_call.id, tool_name=tool_call.name, result=invalid_args
                        )
                        continue

                    # Every tool call asks for permission. The caller answers with a
                    # list: [True] approves, anything else (including None) denies.
                    permission_answers = yield PermissionRequest(
                        id=tool_call.id, tool_name=tool_call.name, args=tool_call.arguments
                    )
                    approved = bool(permission_answers) and all(
                        answer is True for answer in permission_answers
                    )

                    if approved:
                        # The caller runs the tool (or the sub-agent, or asks the
                        # user) and answers with [result].
                        if is_spawn:
                            pre_event: Event = SubagentStart(
                                id=tool_call.id, task=task, effort=effort_arg
                            )
                        elif is_ask:
                            pre_event = ClarificationRequest(
                                id=tool_call.id, question=question, options=options, default=default
                            )
                        else:
                            pre_event = PreToolUse(
                                id=tool_call.id,
                                tool_name=tool_call.name,
                                args=tool_call.arguments,
                            )
                        tool_answers = yield pre_event
                        if is_ask:
                            # An unanswered question is not a valid answer: the
                            # model gets an explicit error instead of an empty string.
                            result = (
                                str(tool_answers[0])
                                if tool_answers and str(tool_answers[0]).strip()
                                else ASK_USER_NO_ANSWER_RESULT
                            )
                        else:
                            result = str(tool_answers[0]) if tool_answers else TOOL_NO_RESULT
                    else:
                        result = TOOL_DENIED_RESULT

                    self.history.append(
                        {"role": "tool", "tool_call_id": tool_call.id, "content": result}
                    )
                    answered += 1

                    if is_spawn:
                        yield SubagentStop(id=tool_call.id, task=task, result=result)
                    else:
                        yield PostToolUse(id=tool_call.id, tool_name=tool_call.name, result=result)
            finally:
                for tool_call in tool_calls[answered:]:
                    self.history.append(
                        {
                            "role": "tool",
                            "tool_call_id": tool_call.id,
                            "content": TOOL_INTERRUPTED_RESULT,
                        }
                    )

            if not tool_calls:
                if self.output_schema is not None and not self._matches_output_schema(full_content):
                    yield InvalidContentSchema(text="Invalid JSON content")
                yield Stop(text=full_content)
                break

            if turn >= self.max_turns:
                # The model has not seen the last tool results yet: give it one
                # final call, without tools, to report where it stands.
                self.history.append(
                    {
                        "role": "user",
                        "content": MAX_TURNS_SUMMARY_PROMPT.format(max_turns=self.max_turns),
                    }
                )
                summary = _ModelTurn()
                async for event in self._call_model(summary, effort, stream, tool_choice="none"):
                    yield event
                summary.tool_calls = []  # tools are disabled for this call
                self._append_assistant_message(summary)
                yield Stop(
                    text=summary.content or MAX_TURNS_MESSAGE.format(max_turns=self.max_turns),
                )
                break

    async def _call_model(
        self,
        model_turn: _ModelTurn,
        effort: str,
        stream: bool,
        **extra: Any,
    ) -> AsyncGenerator[Event]:
        """Make one provider call, yield its display events and fill ``model_turn``."""
        # TODO: detect truncated answers. When the provider stops on its token limit
        # (finish_reason == "length"), the cut-off text is handled like a normal final
        # answer and any half-written tool call is dropped silently. Needs
        # ProviderResponse to expose finish_reason (non-streaming path) and a way for
        # Stop to tell the caller the answer was truncated.
        # TODO: keep thinking blocks in the history. Providers with signed reasoning
        # (e.g. Anthropic extended thinking) require the assistant message's
        # thinking_blocks to be sent back with tool calls; otherwise LiteLLM silently
        # turns thinking off after the first tool call. Needs Provider to return the
        # complete thinking blocks (StreamChunk / ProviderResponse), then
        # _append_assistant_message to store them as "thinking_blocks".
        kwargs: dict[str, Any] = {
            "messages": self.history,
            "tools": self.tools,
            "output_schema": self.output_schema,
            "reasoning_effort": effort,
            **extra,
        }
        if stream:
            async for chunk in self.provider.stream(**kwargs):
                model_turn.content += chunk.content
                if chunk.reasoning:
                    yield ThinkingDisplay(text=chunk.reasoning)
                if chunk.content:
                    yield MessageDisplay(text=chunk.content)
                model_turn.tool_calls.extend(chunk.tool_calls)
        else:
            response = await self.provider.complete(**kwargs)
            model_turn.content = response.content
            model_turn.tool_calls = list(response.tool_calls)
            if model_turn.content:
                yield MessageDisplay(text=model_turn.content)

    def _append_assistant_message(self, model_turn: _ModelTurn) -> None:
        """Record the model's message and its tool calls."""
        message: dict[str, Any] = {"role": "assistant", "content": model_turn.content}
        if model_turn.tool_calls:
            message["tool_calls"] = [
                {
                    "id": t.id,
                    "type": "function",
                    "function": {"name": t.name, "arguments": json.dumps(t.arguments)},
                }
                for t in model_turn.tool_calls
            ]
        self.history.append(message)

    def _matches_output_schema(self, content: str) -> bool:
        """Return True if the final content satisfies ``self.output_schema``."""
        try:
            if isinstance(self.output_schema, type) and issubclass(self.output_schema, BaseModel):
                self.output_schema.model_validate_json(content)
            elif isinstance(self.output_schema, dict):
                json.loads(content)
        except json.JSONDecodeError, ValidationError:
            return False
        return True
