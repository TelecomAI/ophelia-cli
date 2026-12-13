"""Score patches with the official SWE-bench evaluation.

For each task, the ``swebench`` package starts the task's Docker image, applies the patch,
applies the task's ``test_patch`` (which adds the FAIL_TO_PASS tests), runs the tests and
says whether the task is resolved: every FAIL_TO_PASS test passes and every PASS_TO_PASS
test still passes.

We do not reimplement any of this: we write the patches in the format ``swebench`` reads,
run its command line, and read the report it writes. The scores are then computed the same
way as published SWE-bench results.

Before scoring Ophelia, check the setup with the developers' own fix
(``scripts/check_scorer.py``): every task must be resolved with its gold patch, otherwise
the problem is the setup, not the agent.

Needs the ``eval`` dependency group (``uv sync --group eval``) and a Docker daemon (or
Podman with its Docker-compatible socket, see ``docs/eval.md``).
"""

import json
import subprocess
import sys
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

from src.eval.tasks import DATASET_NAME, Task

GOLD_MODEL_NAME = "gold"
DEFAULT_TEST_TIMEOUT = 1800  # seconds for the tests of one task, swebench's default


@dataclass(frozen=True)
class Prediction:
    """A patch proposed for one task."""

    instance_id: str
    model_patch: str  # a unified diff against the task's base_commit, may be empty
    model_name: str  # names the run in the swebench report and log folders


@dataclass(frozen=True)
class ScoreReport:
    """What swebench says about a set of predictions.

    A submitted task is in exactly one of resolved, unresolved, empty_patch and error.
    ``infra_failures`` and ``ambiguous_failures`` are subsets of unresolved + error, from
    swebench's log classifier: tasks that failed most likely (infra) or maybe (ambiguous)
    because of the environment rather than the patch. The classifier only knows some
    messages: the gold check (``scripts/check_scorer.py``) is the reliable test.
    """

    submitted: tuple[str, ...]
    resolved: tuple[str, ...]
    unresolved: tuple[str, ...]  # the tests ran, the patch did not fix the issue
    empty_patch: tuple[str, ...]  # the agent changed nothing
    error: tuple[str, ...]  # no test result: the patch does not apply, the run crashed...
    infra_failures: tuple[str, ...]
    ambiguous_failures: tuple[str, ...]

    @property
    def resolve_rate(self) -> float:
        """Resolved tasks over submitted tasks: a failed or empty patch counts as a failure."""
        return len(self.resolved) / len(self.submitted) if self.submitted else 0.0


def gold_predictions(tasks: Iterable[Task]) -> list[Prediction]:
    """The developers' real fixes, to check that the scorer resolves every task."""
    return [Prediction(t.instance_id, t.gold_patch, GOLD_MODEL_NAME) for t in tasks]


def write_predictions(predictions: Iterable[Prediction], path: Path) -> None:
    """Write predictions as JSON lines, with the keys swebench expects."""
    lines = [
        json.dumps(
            {
                "instance_id": p.instance_id,
                "model_name_or_path": p.model_name,
                "model_patch": p.model_patch,
            }
        )
        for p in predictions
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def evaluation_command(
    predictions_path: Path,
    run_id: str,
    instance_ids: Iterable[str],
    split: str = "test",
    max_workers: int = 1,
    timeout: int = DEFAULT_TEST_TIMEOUT,
) -> list[str]:
    """The swebench command line that scores the predictions file.

    ``max_workers`` is the number of tasks evaluated at the same time. The task images
    are big, so keep it at 1 or 2 on a laptop.
    """
    return [
        sys.executable,
        "-m",
        "swebench.harness.run_evaluation",
        "--dataset_name",
        DATASET_NAME,
        "--split",
        split,
        "--predictions_path",
        str(predictions_path),
        "--instance_ids",
        *instance_ids,
        "--run_id",
        run_id,
        "--max_workers",
        str(max_workers),
        "--timeout",
        str(timeout),
        "--report_dir",
        ".",
    ]


def report_path(workdir: Path, model_name: str, run_id: str) -> Path:
    """Where swebench writes its summary: ``<model name>.<run id>.json`` in the report dir."""
    return workdir / f"{model_name.replace('/', '__')}.{run_id}.json"


def read_report(path: Path) -> ScoreReport:
    """Read the summary report written by swebench."""
    data = json.loads(path.read_text(encoding="utf-8"))
    return ScoreReport(
        submitted=tuple(data["submitted_ids"]),
        resolved=tuple(data["resolved_ids"]),
        unresolved=tuple(data["unresolved_ids"]),
        empty_patch=tuple(data["empty_patch_ids"]),
        error=tuple(data["error_ids"]),
        infra_failures=tuple(data.get("infra_failure_ids", ())),
        ambiguous_failures=tuple(data.get("ambiguous_failure_ids", ())),
    )


def score(
    predictions: list[Prediction],
    run_id: str,
    workdir: Path,
    split: str = "test",
    max_workers: int = 1,
    timeout: int = DEFAULT_TEST_TIMEOUT,
) -> ScoreReport:
    """Score the predictions with swebench and return its report.

    ``run_id`` must be new: swebench skips the tasks it already evaluated under that id.
    swebench writes its logs under ``workdir/logs/run_evaluation/<run_id>/`` (one folder
    per task, with the test output) and its summary in ``workdir``.

    Raises:
        ValueError: If there is no prediction, a task appears twice, or the predictions
            come from different models (swebench names the report after the first one).
        subprocess.CalledProcessError: If swebench itself fails.
    """
    if not predictions:
        raise ValueError("no prediction to score")
    ids = [p.instance_id for p in predictions]
    if len(ids) != len(set(ids)):
        raise ValueError("a task appears in more than one prediction")
    model_names = {p.model_name for p in predictions}
    if len(model_names) != 1:
        raise ValueError(f"predictions from several models: {sorted(model_names)}")

    workdir.mkdir(parents=True, exist_ok=True)
    predictions_path = workdir / f"predictions.{run_id}.jsonl"
    write_predictions(predictions, predictions_path)
    command = evaluation_command(
        predictions_path.resolve(), run_id, ids, split, max_workers, timeout
    )
    subprocess.run(command, cwd=workdir, check=True)
    return read_report(report_path(workdir, model_names.pop(), run_id))
