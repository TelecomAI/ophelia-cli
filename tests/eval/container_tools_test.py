"""Tests of the tools that run in a container, against an in-memory fake container."""

import pytest

from src.eval.container import ExecResult
from src.eval.container_tools import (
    EDIT_SUCCESS,
    WRITE_SUCCESS,
    build_container_tools,
    container_environment,
    replace_once,
    select_lines,
)
from src.tools import edit_file, read_file, run_bash, write_file


class FakeContainer:
    """Files in a dict, and a canned answer for every command."""

    def __init__(self, files=None, exec_result=None):
        self.files = dict(files or {})
        self.exec_result = exec_result or ExecResult(0, "out\n", "")
        self.commands = []

    async def exec(self, command, timeout, stdin=None):
        self.commands.append((command, timeout))
        return self.exec_result

    async def read_bytes(self, path):
        if path not in self.files:
            raise FileNotFoundError(f"cannot read {path}")
        return self.files[path]

    async def write_bytes(self, path, data):
        self.files[path] = data


def tools_for(fake):
    return build_container_tools(fake)


def test_same_schemas_as_the_local_tools():
    schemas = tools_for(FakeContainer()).get_schemas()

    assert schemas == [run_bash.SCHEMA, read_file.SCHEMA, write_file.SCHEMA, edit_file.SCHEMA]


def test_no_tool_needs_approval():
    registry = tools_for(FakeContainer())

    assert not any(
        registry.requires_permission(s["function"]["name"]) for s in registry.get_schemas()
    )


async def test_run_bash_runs_in_the_container():
    fake = FakeContainer(exec_result=ExecResult(2, "out\n", "err\n"))

    result = await tools_for(fake).execute("run_bash", {"command": "pytest", "timeout": 60})

    assert fake.commands == [("pytest", 60)]
    assert "Exit code: 2" in result
    assert "STDOUT:\nout\n" in result and "STDERR:\nerr\n" in result


async def test_run_bash_reports_a_timeout_as_an_error():
    fake = FakeContainer(exec_result=ExecResult(124, "half", "", timed_out=True))

    result = await tools_for(fake).execute("run_bash", {"command": "sleep 99", "timeout": 1})

    assert result.startswith("Error executing tool 'run_bash': TimeoutError")
    assert "Output before the timeout:\nSTDOUT:\nhalf" in result


@pytest.mark.parametrize(
    "args", [{"command": "ls", "timeout": 0}, {"command": "ls", "timeout": 10**6}]
)
async def test_run_bash_checks_the_timeout(args):
    fake = FakeContainer()

    result = await tools_for(fake).execute("run_bash", args)

    assert result.startswith("Error executing tool 'run_bash': ValueError")
    assert fake.commands == []


async def test_read_file_with_a_line_range():
    fake = FakeContainer({"a.py": b"1\n2\n3\n4\n"})

    result = await tools_for(fake).execute(
        "read_file", {"file_path": "a.py", "line_start": 2, "line_end": 3}
    )

    assert result == "2\n3\n"


async def test_read_file_missing():
    result = await tools_for(FakeContainer()).execute("read_file", {"file_path": "nope.py"})

    assert result.startswith("Error executing tool 'read_file': FileNotFoundError")


async def test_write_file_writes_utf8():
    fake = FakeContainer()

    result = await tools_for(fake).execute(
        "write_file", {"file_path": "é.py", "content": "s = 'é'\n"}
    )

    assert result == WRITE_SUCCESS
    assert fake.files["é.py"] == "s = 'é'\n".encode()


async def test_edit_file_replaces_a_unique_string():
    fake = FakeContainer({"a.py": b"x = 1\r\ny = 2\r\n"})

    result = await tools_for(fake).execute(
        "edit_file", {"file_path": "a.py", "old_string": "y = 2", "new_string": "y = 3"}
    )

    assert result == EDIT_SUCCESS
    assert fake.files["a.py"] == b"x = 1\r\ny = 3\r\n"  # line endings kept


async def test_edit_file_refuses_a_file_that_is_not_utf8():
    fake = FakeContainer({"a.py": b"caf\xe9 = 1\n"})

    result = await tools_for(fake).execute(
        "edit_file", {"file_path": "a.py", "old_string": "1", "new_string": "2"}
    )

    assert "UnicodeDecodeError" in result
    assert fake.files["a.py"] == b"caf\xe9 = 1\n"  # untouched


@pytest.mark.parametrize(
    "content, old, message",
    [("a a", "a", "must be unique"), ("abc", "z", "not found"), ("abc", "", "can't be empty")],
)
def test_replace_once_errors(content, old, message):
    with pytest.raises(ValueError, match=message):
        replace_once(content, old, "x", "f.py")


def test_select_lines_matches_the_local_tool(tmp_path):
    path = tmp_path / "f.txt"
    content = "a\nb\nc\n"
    path.write_text(content)

    for start, end in [(None, None), (2, None), (None, 2), (2, 2), (3, 10)]:
        assert select_lines(content, start, end) == read_file._read_file(str(path), start, end)


def test_container_environment_describes_the_container():
    env = container_environment()

    assert env.working_directory == "/testbed"
    assert env.shell == "bash"
    assert "no network" in env.operating_system
