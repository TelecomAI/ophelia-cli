import datetime
import os
import re
from pathlib import Path

import pytest

from src.prompts import (
    SYSTEM_PROMPT,
    Environment,
    build_system_prompt,
    default_shell,
    family_prompt,
    tool_guidelines,
)
from src.prompts import system_prompt as system_prompt_module
from src.tools import run_bash as run_bash_tool

# The tools Ophelia has or is about to get. Each of them needs a guidelines file.
KNOWN_TOOLS = ["edit_file", "read_file", "run_bash", "spawn_agent", "write_file"]

ENVIRONMENT = Environment(
    working_directory="/home/dev/project",
    operating_system="Linux 6.8",
    shell="/bin/sh",
    date="2026-01-31",
)


def guideline_tool_names() -> set[str]:
    """The tools that have a guidelines file, taken from the folder itself."""
    return {path.stem for path in system_prompt_module.TOOL_GUIDELINES_DIR.glob("*.md")}


def test_guidelines_folder_matches_the_known_tools() -> None:
    # A new guidelines file must also appear in KNOWN_TOOLS, which the other tests loop
    # over, or it would go unchecked.
    assert guideline_tool_names() == set(KNOWN_TOOLS)


def test_main_prompt_names_no_tools() -> None:
    # Tool names only enter the prompt through the guidelines of tools the agent has.
    # The old placeholder described tools that didn't exist, which invites bad calls.
    for name in guideline_tool_names():
        assert name not in SYSTEM_PROMPT


def test_sections_follow_the_designed_order() -> None:
    # Models follow early instructions more reliably, so how to work comes first
    # and style comes last.
    headers = ["# How you work", "# Using your tools", "# Safety", "# Communicating"]
    positions = [SYSTEM_PROMPT.index(header) for header in headers]

    assert positions == sorted(positions)


@pytest.mark.parametrize("tool", KNOWN_TOOLS)
def test_each_known_tool_has_guidelines(tool: str) -> None:
    text = tool_guidelines(tool)

    assert text is not None
    assert text.startswith(f"## {tool}\n")


@pytest.mark.parametrize("shell", ["bash", "bash (WSL)", "sh", "cmd.exe"])
def test_run_bash_guidelines_cover_every_shell(shell: str) -> None:
    # These are the shells default_shell() can report; each needs advice about
    # which syntax and commands work.
    assert f"`{shell}`" in (tool_guidelines("run_bash") or "")


@pytest.mark.parametrize("tool", KNOWN_TOOLS)
def test_prompt_only_mentions_the_tools_it_is_given(tool: str) -> None:
    prompt = build_system_prompt([tool], ENVIRONMENT)

    assert f"## {tool}" in prompt
    for other in KNOWN_TOOLS:
        if other != tool:
            assert other not in prompt


def test_prompt_without_tools_has_no_tool_section() -> None:
    assert "# Tool guidelines" not in build_system_prompt([], ENVIRONMENT)


def test_unknown_and_unsafe_tool_names_are_ignored() -> None:
    expected = build_system_prompt(["run_bash"], ENVIRONMENT)
    prompt = build_system_prompt(["run_bash", "no_such_tool", "../system_prompt"], ENVIRONMENT)

    assert prompt == expected


def test_tool_order_and_duplicates_do_not_change_the_prompt() -> None:
    first = build_system_prompt(["write_file", "run_bash"], ENVIRONMENT)
    second = build_system_prompt(["run_bash", "write_file", "run_bash"], ENVIRONMENT)

    assert first == second


def test_accepts_the_agent_tool_dictionary() -> None:
    tools = {"run_bash": object(), "read_file": object()}

    assert build_system_prompt(tools, ENVIRONMENT) == build_system_prompt(
        ["read_file", "run_bash"], ENVIRONMENT
    )


def test_environment_section_comes_last() -> None:
    prompt = build_system_prompt(KNOWN_TOOLS, ENVIRONMENT)

    assert prompt.endswith(ENVIRONMENT.render())


def test_only_the_environment_section_changes_between_machines() -> None:
    # Providers cache the start of a prompt, so everything before the Environment
    # section has to stay identical when the machine details change.
    other = Environment("C:\\work", "Windows 11", "C:\\Windows\\system32\\cmd.exe", "2027-06-01")
    first = build_system_prompt(KNOWN_TOOLS, ENVIRONMENT)
    second = build_system_prompt(KNOWN_TOOLS, other)

    fixed_part = first.removesuffix(ENVIRONMENT.render())
    assert second == fixed_part + other.render()


def test_environment_render_lists_every_detail() -> None:
    text = ENVIRONMENT.render()

    assert text.startswith("# Environment\n")
    for value in ("/home/dev/project", "Linux 6.8", "/bin/sh", "2026-01-31"):
        assert value in text


def test_detect_describes_the_current_machine() -> None:
    environment = Environment.detect()

    # The directory is reported the way run_bash's shell reads it, which is not
    # str(Path.cwd()) on Windows: C:/work for Git Bash, /mnt/c/work for WSL.
    assert environment.working_directory == run_bash_tool.shell_path(str(Path.cwd()))
    assert environment.date == datetime.date.today().isoformat()
    assert environment.shell == default_shell()
    assert environment.operating_system


def test_default_shell_is_bash_when_run_bash_finds_it(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(run_bash_tool, "BASH_PATH", "/usr/bin/bash")
    monkeypatch.setattr(run_bash_tool, "USES_WSL", False)

    assert default_shell() == "bash"


def test_default_shell_names_a_wsl_bash(monkeypatch: pytest.MonkeyPatch) -> None:
    # Under WSL the model has to use /mnt/c paths, so the label says so.
    monkeypatch.setattr(run_bash_tool, "BASH_PATH", "C:\\Windows\\System32\\bash.exe")
    monkeypatch.setattr(run_bash_tool, "USES_WSL", True)

    assert default_shell() == "bash (WSL)"


def test_default_shell_on_windows_without_bash_is_cmd(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(run_bash_tool, "BASH_PATH", None)
    monkeypatch.setattr(os, "name", "nt")

    assert default_shell() == "cmd.exe"


def test_default_shell_elsewhere_without_bash_is_sh(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(run_bash_tool, "BASH_PATH", None)
    monkeypatch.setattr(os, "name", "posix")

    assert default_shell() == "sh"


def test_environment_working_directory_uses_the_shell_view(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(run_bash_tool, "shell_path", lambda _path: "/mnt/c/work")

    assert Environment.detect().working_directory == "/mnt/c/work"


def test_prompt_stays_within_its_size_budget() -> None:
    # Every word is sent again on every request. The main instructions are about 500
    # words and the whole prompt about 850 with every tool, which leaves room for a few
    # more tools. Raising this limit should be a deliberate decision, not something that
    # happens one sentence at a time.
    words = len(build_system_prompt(KNOWN_TOOLS, ENVIRONMENT).split())

    assert words < 1_000


def test_prompt_uses_calm_wording() -> None:
    # Recent models over-react to shouted rules such as "CRITICAL: you MUST",
    # so the prompt states its rules plainly.
    prompt = build_system_prompt(KNOWN_TOOLS, ENVIRONMENT)

    assert not re.search(r"\b(MUST|NEVER|ALWAYS|CRITICAL|IMPORTANT)\b", prompt)


# --- per-family instructions --------------------------------------------------


def family_prompt_names() -> set[str]:
    """The model families that have their own instructions file."""
    return {
        path.stem
        for path in system_prompt_module.FAMILY_PROMPTS_DIR.glob("*.md")
        if path.stem != "README"
    }


def test_families_folder_holds_only_readmes() -> None:
    # No family has been tested separately yet, so no instructions exist. The
    # README documents the rules for files added later, and the tests below
    # loop over the folder itself, so they apply to those files too.
    assert family_prompt_names() == set()
    assert (system_prompt_module.FAMILY_PROMPTS_DIR / "README.md").is_file()


def test_family_without_instructions_file_keeps_the_shared_prompt() -> None:
    # A family we have never tested separately sees the shared instructions.
    prompt = build_system_prompt(["run_bash"], ENVIRONMENT, family="openai")

    assert prompt == build_system_prompt(["run_bash"], ENVIRONMENT)


@pytest.mark.parametrize("family", [None, "", "no_such_family", "../system_prompt", 42])
def test_family_without_a_file_or_a_safe_name_is_ignored(family: object) -> None:
    # `family` comes from the Provider, so it can't be trusted to be a plain
    # snake_case name: anything else falls back to the shared instructions.
    expected = build_system_prompt(["run_bash"], ENVIRONMENT)

    assert build_system_prompt(["run_bash"], ENVIRONMENT, family=family) == expected


def test_family_instructions_replace_the_main_instructions(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    family_text = "You are Ophelia, tuned for one family.\n\n# How you work\n\n- Plan first."
    (tmp_path / "anthropic.md").write_text(family_text + "\n", encoding="utf-8")
    monkeypatch.setattr(system_prompt_module, "FAMILY_PROMPTS_DIR", tmp_path)

    prompt = build_system_prompt(["run_bash", "read_file"], ENVIRONMENT, family="anthropic")

    assert prompt.startswith(family_text)
    assert SYSTEM_PROMPT not in prompt
    assert "## run_bash" in prompt and "## read_file" in prompt
    assert prompt.endswith(ENVIRONMENT.render())


def test_family_instructions_replace_the_main_instructions_in_full(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # The family file replaces the main instructions in full, the way Codex and
    # OpenCode keep a separate prompt per family, not a patch on top of them.
    family_text = "You are Ophelia, tuned for one family."
    (tmp_path / "openai.md").write_text(family_text, encoding="utf-8")
    monkeypatch.setattr(system_prompt_module, "FAMILY_PROMPTS_DIR", tmp_path)

    prompt = build_system_prompt([], ENVIRONMENT, family="openai")

    assert prompt.startswith(family_text)
    assert SYSTEM_PROMPT not in prompt


def test_family_prompt_reads_only_its_own_file(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    (tmp_path / "anthropic.md").write_text("Ophelia, for Anthropic.", encoding="utf-8")
    (tmp_path / "openai.md").write_text("Ophelia, for OpenAI.", encoding="utf-8")
    monkeypatch.setattr(system_prompt_module, "FAMILY_PROMPTS_DIR", tmp_path)

    assert family_prompt("anthropic") == "Ophelia, for Anthropic."
    assert family_prompt("openai") == "Ophelia, for OpenAI."
    assert family_prompt("groq") is None


def test_family_instructions_name_no_tools() -> None:
    # A family file that names a tool would describe the tool to agents that
    # don't have it, which was the placeholder prompt's main problem. The
    # folder is read from disk, so family files added later are covered too.
    for path in sorted(system_prompt_module.FAMILY_PROMPTS_DIR.glob("*.md")):
        if path.stem == "README":
            continue
        text = path.read_text(encoding="utf-8")
        bad = [tool for tool in KNOWN_TOOLS if tool in text]
        assert bad == [], f"{path.name} names tools: {bad}"
