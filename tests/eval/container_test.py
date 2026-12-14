"""Tests of the container wrapper.

The unit tests replace the host command runner, so they need neither Docker nor Podman.
The integration test at the end runs a real container: it is skipped unless
OPHELIA_TEST_IMAGE names a local SWE-bench image, for example
OPHELIA_TEST_IMAGE=swebench/sweb.eval.x86_64.psf_1776_requests-2148:latest
"""

import asyncio
import os

import pytest

from src.eval import container as container_module
from src.eval.container import (
    Container,
    ExecResult,
    agent_patch,
    patch_paths,
    qualified_image,
    remove_leftovers,
)
from src.eval.tasks import Task


class FakeRun:
    """Stands in for container._run: records each command, answers with canned results."""

    def __init__(self, *results):
        self.calls = []
        self.results = list(results) or [(0, b"", b"")]

    async def __call__(self, argv, stdin=None):
        self.calls.append((argv, stdin))
        return self.results.pop(0) if len(self.results) > 1 else self.results[0]


@pytest.fixture
def fake_run(monkeypatch):
    def install(*results):
        fake = FakeRun(*results)
        monkeypatch.setattr(container_module, "_run", fake)
        return fake

    return install


async def test_start_runs_a_container_without_network(fake_run):
    fake = fake_run((0, b"abc123\n", b""))

    c = await Container.start("some/image:latest", engine="docker")

    argv, _ = fake.calls[0]
    assert argv[:2] == ["docker", "run"]
    assert argv[argv.index("--network") + 1] == "none"
    assert argv[argv.index("--memory") + 1] == "4g"
    assert argv[argv.index("--cap-drop") + 1] == "ALL"
    assert argv[argv.index("--security-opt") + 1] == "no-new-privileges"
    assert argv[-3:] == ["docker.io/some/image:latest", "sleep", "infinity"]
    assert c.container_id == "abc123"
    assert "git remote remove" in fake.calls[1][0][-1]  # the history is cleaned at once
    assert (
        c.start_commit == "abc123"
    )  # the canned answer to `git rev-parse HEAD`  # the history is cleaned at once


async def test_start_removes_the_container_if_cleaning_fails(fake_run):
    fake = fake_run((0, b"abc123\n", b""), (1, b"", b"git failed"), (0, b"", b""))

    with pytest.raises(RuntimeError, match="git history"):
        await Container.start("some/image:latest", engine="docker")

    assert fake.calls[-1][0] == ["docker", "rm", "--force", "abc123"]


@pytest.mark.parametrize(
    "image, expected",
    [
        ("swebench/sweb.eval.x:latest", "docker.io/swebench/sweb.eval.x:latest"),
        ("docker.io/swebench/x:latest", "docker.io/swebench/x:latest"),
        ("localhost:5000/x:latest", "localhost:5000/x:latest"),
        ("python:3.12", "docker.io/python:3.12"),
    ],
)
def test_qualified_image(image, expected):
    assert qualified_image(image) == expected


def test_patch_paths():
    patch = (
        "diff --git a/tests/a.py b/tests/a.py\n--- a/tests/a.py\n+++ b/tests/a.py\n+x\n"
        "diff --git a/new file.py b/new file.py\n--- /dev/null\n+++ b/new file.py\n+y\n"
    )

    assert patch_paths(patch) == ["tests/a.py", "new file.py"]


async def test_start_reports_engine_errors(fake_run):
    fake_run((125, b"", b"image not found"))

    with pytest.raises(RuntimeError, match="image not found"):
        await Container.start("missing:latest", engine="docker")


async def test_exec_applies_the_timeout_inside_the_container(fake_run):
    fake = fake_run((0, b"hello\n", b""))
    c = Container("abc123", "podman", "start")

    result = await c.exec("echo hello", timeout=30)

    argv, stdin = fake.calls[0]
    assert argv[:3] == ["podman", "exec", "abc123"]
    assert argv[3:6] == ["timeout", "--kill-after=5", "30"]
    assert argv[6:8] == ["bash", "-c"]
    assert argv[8].endswith("cd /testbed\necho hello")
    assert "conda activate testbed" in argv[8]
    assert stdin is None
    assert result == ExecResult(0, "hello\n", "")


@pytest.mark.parametrize("exit_code", [124, 137])
async def test_exec_reports_timeouts(monkeypatch, exit_code):
    async def slow_run(argv, stdin=None):
        await asyncio.sleep(1.05)  # the command used its whole second
        return exit_code, b"partial", b""

    monkeypatch.setattr(container_module, "_run", slow_run)

    result = await Container("abc123", "docker", "start").exec("sleep 100", timeout=1)

    assert result.timed_out
    assert result.stdout == "partial"


@pytest.mark.parametrize("exit_code", [124, 137])
async def test_fast_124_or_137_is_not_a_timeout(fake_run, exit_code):
    # e.g. the agent's own `timeout 5 pytest`, or a process killed for lack of memory
    fake_run((exit_code, b"", b"Killed"))

    result = await Container("abc123", "docker", "start").exec("pytest", timeout=30)

    assert not result.timed_out
    assert result.exit_code == exit_code


async def test_exec_rejects_a_zero_timeout():
    with pytest.raises(ValueError, match="positive"):
        await Container("abc123", "docker", "start").exec("true", timeout=0)


async def test_exec_gives_up_when_the_engine_hangs(monkeypatch):
    async def hanging_run(argv, stdin=None):
        await asyncio.sleep(3600)

    monkeypatch.setattr(container_module, "_run", hanging_run)
    monkeypatch.setattr(container_module, "_KILL_AFTER", 0)
    monkeypatch.setattr(container_module, "_HOST_MARGIN", -0.95)  # give up after 0.05 s

    result = await Container("abc123", "docker", "start").exec("true", timeout=1)

    assert result.timed_out and result.exit_code == -1


async def test_read_bytes_quotes_the_path(fake_run):
    fake = fake_run((0, b"content", b""))

    data = await Container("abc123", "docker", "start").read_bytes("dir/my file.py")

    argv, _ = fake.calls[0]
    assert argv[argv.index("--workdir") + 1] == "/testbed"
    assert argv[-1] == "cat -- 'dir/my file.py'"
    assert data == b"content"


async def test_read_bytes_raises_when_the_file_is_missing(fake_run):
    fake_run((1, b"", b"cat: x.py: No such file or directory"))

    with pytest.raises(FileNotFoundError, match="No such file"):
        await Container("abc123", "docker", "start").read_bytes("x.py")


async def test_write_bytes_sends_the_content_on_stdin(fake_run):
    fake = fake_run()

    await Container("abc123", "docker", "start").write_bytes("a/b.py", b"x = 1\n")

    argv, stdin = fake.calls[0]
    assert "--interactive" in argv
    assert "mkdir -p" in argv[-1] and "cat > a/b.py" in argv[-1]
    assert stdin == b"x = 1\n"


async def test_diff_options_and_exclusions(fake_run):
    fake = fake_run((0, b"diff --git a/x b/x\n", b""))

    c = Container("abc123", "docker", start_commit="abc")
    patch = await c.diff(exclude=["tests/test_x.py"])

    command = fake.calls[0][0][-1]
    assert command.startswith("git add -A && git ")
    for option in ("diff.noprefix=false", "--cached", "--binary"):
        assert option in command
    assert command.endswith("abc -- . ':(exclude,literal)tests/test_x.py'")
    assert patch.startswith("diff --git")


async def test_diff_refuses_a_patch_that_is_not_utf8(fake_run):
    fake_run((0, b"+caf\xe9\n", b""))

    with pytest.raises(UnicodeDecodeError):
        await Container("abc123", "docker", "start").diff()


async def test_agent_patch_leaves_out_the_test_patch_files(fake_run):
    fake = fake_run((0, b"", b""))
    task = Task(
        instance_id="a__a-1",
        repo="a/a",
        base_commit="abc",
        problem_statement="",
        version="1",
        fail_to_pass=(),
        pass_to_pass=(),
        gold_patch="",
        image="img",
        test_patch="--- a/tests/t.py\n+++ b/tests/t.py\n--- /dev/null\n+++ b/tests/new.py\n",
    )

    await agent_patch(Container("abc123", "docker", "start"), task)

    command = fake.calls[0][0][-1]
    assert "':(exclude,literal)tests/t.py' ':(exclude,literal)tests/new.py'" in command


async def test_remove_leftovers_uses_the_label(fake_run):
    fake = fake_run((0, b"c1\nc2\n", b""), (0, b"", b""))

    await remove_leftovers("docker")

    assert "label=ophelia-eval" in fake.calls[0][0]
    assert fake.calls[1][0] == ["docker", "rm", "--force", "c1", "c2"]


async def test_context_manager_removes_the_container(fake_run):
    fake = fake_run()

    async with Container("abc123", "docker", "start"):
        pass

    assert fake.calls[-1][0] == ["docker", "rm", "--force", "abc123"]


needs_image = pytest.mark.skipif(
    not os.environ.get("OPHELIA_TEST_IMAGE"), reason="needs OPHELIA_TEST_IMAGE"
)


@needs_image
async def test_real_container_round_trip():
    image = os.environ["OPHELIA_TEST_IMAGE"]
    async with await Container.start(image) as c:
        # a 124 exit that comes before the time limit is not a timeout
        early = await c.exec("exit 124", timeout=30)
        assert early.exit_code == 124 and not early.timed_out

        # a change the agent commits stays in the diff
        await c.write_bytes("committed.txt", b"committed\n")
        await c.exec(
            "git add committed.txt && git -c user.email=a@b -c user.name=a commit -qm x", 30
        )

        # no network, nothing after base_commit is reachable
        net = await c.exec(
            "python -c \"import urllib.request as u; u.urlopen('https://github.com', timeout=5)\"",
            timeout=30,
        )
        assert net.exit_code != 0
        later = await c.exec("git rev-list --all --not HEAD --count", timeout=30)
        assert later.stdout.strip() == "0"

        # the time limit stops the command inside the container
        slow = await c.exec("sleep 60", timeout=1)
        assert slow.timed_out
        left = await c.exec("ps -eo args | grep -c '^sleep 60' || true", timeout=30)
        assert left.stdout.strip() == "0"

        # the agent's edits: a changed file, a new text file, a binary file, a git setting
        await c.write_bytes("new_dir/new_file.txt", b"hello\n")
        assert await c.read_bytes("new_dir/new_file.txt") == b"hello\n"
        readme = (await c.exec("git ls-files | grep -m1 -i readme", timeout=30)).stdout.strip()
        await c.write_bytes(readme, (await c.read_bytes(readme)) + b"\nextra line\n")
        await c.write_bytes("blob.bin", bytes(range(256)))
        await c.exec("git config diff.noprefix true", timeout=30)

        patch = await c.diff(exclude=[readme])
        assert "old mode" not in patch  # no mode change for every file of the repository
        assert "b/new_dir/new_file.txt" in patch
        assert "b/committed.txt" in patch
        assert "GIT binary patch" in patch
        assert readme not in patch  # excluded

    # the patch applies to a fresh container
    async with await Container.start(image) as fresh:
        await fresh.write_bytes("/tmp/agent.patch", patch.encode())
        applied = await fresh.exec("git apply -v /tmp/agent.patch", timeout=60)
        assert applied.exit_code == 0, applied.stderr
        assert await fresh.read_bytes("blob.bin") == bytes(range(256))
        assert await fresh.read_bytes("committed.txt") == b"committed\n"
