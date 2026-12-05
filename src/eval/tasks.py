"""Load the SWE-bench tasks used by the evaluation harness.

The list of tasks lives in ``lite_ids.txt`` (one SWE-bench instance id per line), so that
everyone evaluates Ophelia on the same tasks. The task contents come from the public
SWE-bench Lite dataset on Hugging Face, downloaded with the ``datasets`` package
(install it with ``uv sync --group eval``).
"""

import json
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

DATASET_NAME = "princeton-nlp/SWE-bench_Lite"
DEFAULT_IDS_PATH = Path(__file__).with_name("lite_ids.txt")


@dataclass(frozen=True)
class Task:
    """One SWE-bench task: a GitHub issue to fix in a repository at a given commit."""

    instance_id: str
    repo: str
    base_commit: str  # commit the agent starts from
    problem_statement: str
    version: str  # project version, used by swebench to pick the test environment
    fail_to_pass: tuple[str, ...]  # tests the fix must make pass
    pass_to_pass: tuple[str, ...]  # tests that must keep passing
    gold_patch: str  # the developers' real fix, used to check the scorer


def load_tasks(ids_path: Path = DEFAULT_IDS_PATH, split: str = "test") -> list[Task]:
    """Download SWE-bench Lite (cached after the first call) and return the chosen tasks."""
    from datasets import load_dataset  # imported here: optional dependency (eval group)

    rows = load_dataset(DATASET_NAME, split=split)
    return select_tasks(rows, read_ids(ids_path))


def read_ids(path: Path = DEFAULT_IDS_PATH) -> list[str]:
    """Read instance ids from a text file, skipping blank lines and # comments."""
    ids = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.split("#", 1)[0].strip()
        if line:
            ids.append(line)
    if len(ids) != len(set(ids)):
        raise ValueError(f"duplicate instance ids in {path}")
    return ids


def select_tasks(rows: Iterable[dict], ids: list[str]) -> list[Task]:
    """Keep the rows whose instance id is in ``ids``, in the order of ``ids``."""
    by_id = {row["instance_id"]: row for row in rows}
    missing = [i for i in ids if i not in by_id]
    if missing:
        raise KeyError(f"instance ids not found in the dataset: {missing}")
    return [task_from_row(by_id[i]) for i in ids]


def task_from_row(row: dict) -> Task:
    """Build a Task from one row of the SWE-bench dataset."""
    return Task(
        instance_id=row["instance_id"],
        repo=row["repo"],
        base_commit=row["base_commit"],
        problem_statement=row["problem_statement"],
        version=row["version"],
        fail_to_pass=_test_list(row["FAIL_TO_PASS"]),
        pass_to_pass=_test_list(row["PASS_TO_PASS"]),
        gold_patch=row["patch"],
    )


def _test_list(value: str | list[str]) -> tuple[str, ...]:
    """Turn a test list into a tuple; the dataset stores it as a JSON string."""
    if isinstance(value, str):
        value = json.loads(value)
    return tuple(value)
