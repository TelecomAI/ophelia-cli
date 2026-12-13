"""Ophelia's tools, run inside a task container instead of on the host.

The agent gets exactly the same tool schemas (names, descriptions, parameters) as in normal
use, so the prompt does not change between a real session and an evaluation. Only the place
where the tools run changes: every command and every file access goes to the container.

Tools left out: spawn_agent (sub-agents are not wired yet, issue #30).

This is the "quick" version of the plan (step 3): it reuses the validation helpers of the
local tools but duplicates their small file logic. The clean version would be one
interchangeable executor (local or container) used by every tool.
"""

import datetime
from collections.abc import Callable

from src.eval.container import WORKDIR, Container
from src.prompts import Environment
from src.tools import ToolRegistry
from src.tools import edit_file as edit_file_tool
from src.tools import read_file as read_file_tool
from src.tools import run_bash as run_bash_tool
from src.tools import write_file as write_file_tool
from src.tools.run_bash import DEFAULT_MAX_OUTPUT, DEFAULT_TIMEOUT, MAX_TIMEOUT

EDIT_SUCCESS = "The old string was succesfully replaced by the new one in the file."
WRITE_SUCCESS = "Successfully written content to file"


def container_environment() -> Environment:
    """The Environment section of the system prompt for an agent working in a container.

    ``Environment.detect()`` would describe the host (its folder, its OS), where the
    agent's commands do not run.
    """
    return Environment(
        working_directory=WORKDIR,
        operating_system="Linux (Docker container, no network access)",
        shell="bash",
        date=datetime.date.today().isoformat(),
    )


def build_container_tools(container: Container) -> ToolRegistry:
    """A ToolRegistry whose tools act on ``container``. Nothing needs approval."""
    registry = ToolRegistry()
    for schema, func in make_container_tools(container):
        registry.register(schema, func)
    return registry


def make_container_tools(container: Container) -> list[tuple[dict, Callable]]:
    """The (schema, function) pairs of the tools, bound to ``container``."""

    async def run_bash(
        command: str, timeout: int = DEFAULT_TIMEOUT, max_output: int = DEFAULT_MAX_OUTPUT
    ) -> str:
        # Same checks and same output format as the local run_bash tool.
        timeout = run_bash_tool._positive_int("timeout", timeout)
        if timeout > MAX_TIMEOUT:
            raise ValueError(
                f"The timeout parameter of run_bash tool must be at most {MAX_TIMEOUT} seconds"
            )
        max_output = run_bash_tool._positive_int("max_output", max_output)
        if not command or not command.strip():
            return "No command is given"

        result = await container.exec(command, timeout)
        if result.timed_out:
            message = f"Command {command!r} timed out after {timeout} seconds"
            partial = run_bash_tool._format_partial_output(
                result.stdout.encode(), result.stderr.encode()
            )
            if partial:
                output = run_bash_tool._truncate(partial, max_output)
                message += f"\n\nOutput before the timeout:\n{output}"
            raise TimeoutError(message)

        output = (
            f"Command: {command!r}\n"
            f"Exit code: {result.exit_code}\n\n"
            f"STDOUT:\n{result.stdout}\n\n"
            f"STDERR:\n{result.stderr}\n"
        )
        return run_bash_tool._truncate(output, max_output)

    async def read_file(
        file_path: str, line_start: int | None = None, line_end: int | None = None
    ) -> str:
        if not isinstance(file_path, str):
            raise TypeError("file_path must be a string")
        _check_line_range(line_start, line_end)  # before reading, like the local tool
        # newline=None semantics of the local tool (text mode): \r\n and \r become \n.
        raw = (await container.read_bytes(file_path)).decode("utf-8")
        content = raw.replace("\r\n", "\n").replace("\r", "\n")
        return select_lines(content, line_start, line_end)

    async def write_file(file_path: str, content: str) -> str:
        await container.write_bytes(file_path, content.encode("utf-8"))
        return WRITE_SUCCESS

    async def edit_file(file_path: str, old_string: str, new_string: str) -> str:
        for name, value in (
            ("file_path", file_path),
            ("old_string", old_string),
            ("new_string", new_string),
        ):
            if not isinstance(value, str):
                raise TypeError(f"{name} must be a string")
        # Strict decoding: rewriting a file we could not decode would corrupt it.
        content = (await container.read_bytes(file_path)).decode("utf-8")
        new_content = replace_once(content, old_string, new_string, file_path)
        await container.write_bytes(file_path, new_content.encode("utf-8"))
        return EDIT_SUCCESS

    return [
        (run_bash_tool.SCHEMA, run_bash),
        (read_file_tool.SCHEMA, read_file),
        (write_file_tool.SCHEMA, write_file),
        (edit_file_tool.SCHEMA, edit_file),
    ]


def _check_line_range(line_start: int | None, line_end: int | None) -> None:
    """The read_file argument checks, with the local tool's error messages."""
    bounds = (("line_start", line_start), ("line_end", line_end))
    for name, value in bounds:
        if value is not None and (not isinstance(value, int) or isinstance(value, bool)):
            raise TypeError(f"{name} must be an integer")
    for name, value in bounds:
        if value is not None and value < 1:
            raise ValueError(f"{name} must be greater than or equal to 1")
    if line_start is not None and line_end is not None and line_end < line_start:
        raise ValueError("line_end must be greater than or equal to line_start")


def select_lines(content: str, line_start: int | None, line_end: int | None) -> str:
    """Keep lines line_start to line_end (1-indexed, inclusive), like the local read_file."""
    if line_start is None and line_end is None:
        return content
    lines = content.splitlines(keepends=True)
    start = line_start - 1 if line_start is not None else 0
    end = line_end if line_end is not None else len(lines)
    return "".join(lines[start:end])


def replace_once(content: str, old_string: str, new_string: str, file_path: str) -> str:
    """Replace the only occurrence of old_string, with the local edit_file's errors."""
    if not old_string:
        raise ValueError("old_string can't be empty")
    first = content.find(old_string)
    if first == -1:
        raise ValueError(f"old_string not found in the file {file_path}")
    if content.find(old_string, first + 1) != -1:
        raise ValueError("old_string must be unique")
    return content.replace(old_string, new_string)
