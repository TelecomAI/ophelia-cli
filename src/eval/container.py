"""A network-less container holding one task's repository, driven from the host.

Ophelia stays on the host, where it can reach the LLM API. Only its tool calls go into
the container, through ``docker exec`` (or ``podman exec``). The container has no network,
so the agent cannot look up the real fix on GitHub or install a newer version of the
package, and the API key never enters it.

The container is started from the task's SWE-bench image: the repository is in
``/testbed`` with the files of ``base_commit``, with its dependencies installed in the ``testbed`` conda
environment. It is the same image the scorer uses, so the agent works in the environment
its patch will be tested in.
"""

import asyncio
import os
import re
import shlex
import shutil
import time
import uuid
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Self

from src.eval.tasks import Task

WORKDIR = "/testbed"
# Every command runs with the task's Python environment active, like in swebench's scripts.
ENV_SETUP = "source /opt/miniconda3/bin/activate && conda activate testbed"
# Exit codes of GNU timeout: 124 when it stopped the command, 137 when it had to SIGKILL it.
_TIMEOUT_EXIT_CODES = (124, 137)
_KILL_AFTER = 5  # seconds between timeout's SIGTERM and its SIGKILL
_HOST_MARGIN = 30  # extra seconds the host waits before giving up on `exec` itself
_FILE_TIMEOUT = 60  # seconds to read or write one file
# Limits so that a fork bomb or a test eating all the memory cannot bring the laptop down,
# and no Linux capabilities nor privilege escalation (e.g. via sudo or setuid binaries)
# for the code the LLM runs. The scorer's containers (started by swebench) have none of this.
RESOURCE_LIMITS = [
    "--memory",
    "4g",
    "--pids-limit",
    "1024",
    "--cap-drop",
    "ALL",
    "--security-opt",
    "no-new-privileges",
]
LABEL = "ophelia-eval"  # on every container we start: `docker rm -f $(docker ps -aq -f label=…)`

# These options make the patch independent of the repository's git config, which the agent
# may have changed (diff.noprefix, external diff tools...), and keep binary files applicable.
_DIFF_OPTIONS = (
    "-c diff.noprefix=false diff --cached --binary --no-color "
    "--no-ext-diff --no-textconv --src-prefix=a/ --dst-prefix=b/"
)

# Removes what could reveal the fix: remotes, and every branch or tag that points to a
# commit HEAD does not contain (HEAD is base_commit plus swebench's file-mode commit).
# swebench's images already do most of this; we
# check again because a single leftover ref would let `git log --all` show the solution.
CLEAN_HISTORY_SCRIPT = """
set -e
for remote in $(git remote); do git remote remove "$remote"; done
git for-each-ref --format='%(refname)' | while read -r ref; do
    git merge-base --is-ancestor "$ref" HEAD 2>/dev/null || git update-ref -d "$ref"
done
git stash clear
git reflog expire --expire=now --all
git gc --prune=now --quiet
test "$(git rev-list --all --not HEAD --count)" -eq 0
"""


def qualified_image(image: str) -> str:
    """Add the registry to a Docker Hub name: podman refuses short names without a TTY."""
    first = image.split("/", 1)[0]
    if "/" in image and ("." in first or ":" in first or first == "localhost"):
        return image
    return f"docker.io/{image}"


def patch_paths(patch: str) -> list[str]:
    """The files a unified diff touches, e.g. the files of a task's test_patch.

    Read from the ``--- a/`` and ``+++ b/`` lines, which also cover paths with spaces.
    """
    paths = re.findall(r"^(?:---|\+\+\+) [ab]/(.+?)\t?$", patch, flags=re.MULTILINE)
    return list(dict.fromkeys(paths))  # without duplicates, in order


async def agent_patch(container: Container, task: Task) -> str:
    """The patch to score: the agent's changes, without the files of the task's test_patch.

    The scorer resets those files and applies test_patch itself. A file that test_patch
    creates and the agent created too would make test_patch fail to apply.
    """
    return await container.diff(exclude=patch_paths(task.test_patch))


async def remove_leftovers(engine: str | None = None) -> None:
    """Remove every container we started that is still there (crash, cancelled start)."""
    engine = engine or default_engine()
    _, stdout, _ = await _run([engine, "ps", "--all", "--quiet", "--filter", f"label={LABEL}"])
    ids = _decode(stdout).split()
    if ids:
        await _run([engine, "rm", "--force", *ids])


def default_engine() -> str:
    """The container command: $OPHELIA_CONTAINER_ENGINE, else docker, else podman."""
    engine = os.environ.get("OPHELIA_CONTAINER_ENGINE") or shutil.which("docker")
    engine = engine or shutil.which("podman")
    if not engine:
        raise RuntimeError("neither docker nor podman was found")
    return engine


@dataclass(frozen=True)
class ExecResult:
    """The outcome of one command run in the container."""

    exit_code: int
    stdout: str
    stderr: str
    timed_out: bool = False


class Container:
    """One running container. Use ``async with await Container.start(image) as c:``."""

    def __init__(
        self, container_id: str, engine: str, start_commit: str, workdir: str = WORKDIR
    ) -> None:
        self.container_id = container_id
        self.engine = engine
        self.workdir = workdir
        # The commit the agent starts from, recorded by start(): the diff is taken against
        # it. It is not base_commit: the SWE-bench images add a commit on top of
        # base_commit that only sets file modes (chmod 777), with the same file contents.
        # Against base_commit, the patch would list a mode change for every file.
        self.start_commit = start_commit

    @classmethod
    async def start(cls, image: str, engine: str | None = None) -> Self:
        """Start a container from ``image`` with no network, and clean its git history.

        Raises:
            RuntimeError: If the container cannot start or its history cannot be cleaned.
        """
        engine = engine or default_engine()
        name = f"{LABEL}-{uuid.uuid4().hex[:12]}"
        # `sleep infinity` keeps the container alive between the agent's commands.
        argv = [engine, "run", "--detach", "--rm", "--network", "none", "--name", name]
        argv += ["--label", LABEL, *RESOURCE_LIMITS, qualified_image(image), "sleep", "infinity"]
        exit_code, stdout, stderr = await _run(argv)
        if exit_code != 0:
            message = _decode(stderr).strip()
            raise RuntimeError(f"could not start a container from {image}: {message}")
        container = cls(_decode(stdout).strip(), engine, start_commit="")
        try:
            await container.clean_history()
            head = await container.exec("git rev-parse HEAD", timeout=30)
            if head.exit_code != 0 or not head.stdout.strip():
                raise RuntimeError(f"no git repository in {container.workdir}: {head.stderr}")
            container.start_commit = head.stdout.strip()
        except BaseException:
            await container.stop()
            raise
        return container

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, *exc_info: object) -> None:
        await self.stop()

    async def stop(self) -> None:
        """Remove the container and everything the agent did in it."""
        await _run([self.engine, "rm", "--force", self.container_id])

    async def exec(self, command: str, timeout: int, stdin: bytes | None = None) -> ExecResult:
        """Run a bash command in the repository, with the task's environment active.

        The time limit is applied inside the container by GNU ``timeout``, which stops the
        whole process group. Killing ``docker exec`` on the host would not be enough: the
        command would keep running in the container.

        Commands started in the background (``cmd &``) are not stopped: they keep running
        until the container is removed.
        """
        if timeout <= 0:
            raise ValueError("timeout must be positive")  # `timeout 0` means no limit
        script = f"{ENV_SETUP}\ncd {self.workdir}\n{command}"
        argv = [self.engine, "exec"]
        if stdin is not None:
            argv.append("--interactive")
        argv += [self.container_id, "timeout", f"--kill-after={_KILL_AFTER}", str(timeout)]
        argv += ["bash", "-c", script]

        started = time.monotonic()
        try:
            exit_code, stdout, stderr = await asyncio.wait_for(
                _run(argv, stdin), timeout + _KILL_AFTER + _HOST_MARGIN
            )
        except TimeoutError:
            # `timeout` should have stopped the command long before: `exec` itself is stuck.
            return ExecResult(-1, "", "the container did not answer", timed_out=True)
        # 124 and 137 also come from commands that end on their own (the agent's own
        # `timeout 5 pytest`, a process killed for lack of memory): only a command that
        # used its whole time counts as timed out.
        timed_out = exit_code in _TIMEOUT_EXIT_CODES and time.monotonic() - started >= timeout
        return ExecResult(exit_code, _decode(stdout), _decode(stderr), timed_out)

    async def read_bytes(self, path: str) -> bytes:
        """Return the exact content of a file (relative paths start in the repository).

        Raises:
            FileNotFoundError: If the file does not exist or cannot be read.
            TimeoutError: If the container does not answer within 60 seconds.
        """
        result = await self._file_command(f"cat -- {shlex.quote(path)}")
        if result[0] != 0:
            raise FileNotFoundError(f"cannot read {path}: {_decode(result[2]).strip()}")
        return result[1]

    async def write_bytes(self, path: str, data: bytes) -> None:
        """Write a file, creating its parent folders, like the write_file tool does.

        Raises:
            OSError: If the file cannot be written.
            TimeoutError: If the container does not answer within 60 seconds.
        """
        quoted = shlex.quote(path)
        command = f'mkdir -p -- "$(dirname -- {quoted})" && cat > {quoted}'
        result = await self._file_command(command, stdin=data)
        if result[0] != 0:
            raise OSError(f"cannot write {path}: {_decode(result[2]).strip()}")

    async def _file_command(
        self, command: str, stdin: bytes | None = None
    ) -> tuple[int, bytes, bytes]:
        """Run a short command in the repository, without the conda setup, as raw bytes."""
        argv = [self.engine, "exec"]
        if stdin is not None:
            argv.append("--interactive")
        argv += ["--workdir", self.workdir, self.container_id, "bash", "-c", command]
        return await asyncio.wait_for(_run(argv, stdin), _FILE_TIMEOUT)

    async def clean_history(self) -> None:
        """Remove every git ref that could show commits made after the starting commit."""
        result = await self.exec(CLEAN_HISTORY_SCRIPT, timeout=300)
        if result.exit_code != 0:
            raise RuntimeError(f"could not clean the git history: {result.stderr.strip()}")

    async def diff(self, exclude: Iterable[str] = ()) -> str:
        """The agent's changes since the container started, new files included, as a patch.

        The patch applies to the task's base_commit (same file contents as start_commit),
        even if the agent made git commits.

        ``git add -A`` stages new files so that they appear in the diff; files matched by
        .gitignore (build output, caches) stay out. Paths in ``exclude`` are left out: pass
        the files of the task's test_patch, which the scorer resets or creates itself.

        Raises:
            RuntimeError: If git fails.
            TimeoutError: If git takes more than two minutes.
            UnicodeDecodeError: If the patch is not UTF-8 (a text file written in another
                encoding): it could not be stored in the predictions file without damage.
        """
        pathspecs = " ".join(shlex.quote(f":(exclude,literal){path}") for path in exclude)
        command = (
            f"git add -A && git {_DIFF_OPTIONS} {shlex.quote(self.start_commit)} -- . {pathspecs}"
        )
        argv = [self.engine, "exec", "--workdir", self.workdir, self.container_id]
        argv += ["bash", "-c", command]
        exit_code, stdout, stderr = await asyncio.wait_for(_run(argv), 120)
        if exit_code != 0:
            raise RuntimeError(f"git diff failed: {_decode(stderr).strip()}")
        return stdout.decode("utf-8")  # strict: a replaced character would corrupt the patch


async def _run(argv: list[str], stdin: bytes | None = None) -> tuple[int, bytes, bytes]:
    """Run a host command and return its exit code, stdout and stderr.

    If the caller is cancelled (or times out), the host process is killed.
    """
    proc = await asyncio.create_subprocess_exec(
        *argv,
        stdin=asyncio.subprocess.PIPE if stdin is not None else asyncio.subprocess.DEVNULL,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    try:
        stdout, stderr = await proc.communicate(stdin)
    except asyncio.CancelledError:
        proc.kill()
        await proc.wait()
        raise
    assert proc.returncode is not None  # set once communicate() has returned
    return proc.returncode, stdout, stderr


def _decode(data: bytes) -> str:
    return data.decode("utf-8", errors="replace")
