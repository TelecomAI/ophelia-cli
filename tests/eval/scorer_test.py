import json
import subprocess
from pathlib import Path

import pytest

from src.eval import scorer
from src.eval.scorer import (
    GOLD_MODEL_NAME,
    Prediction,
    ScoreReport,
    evaluation_command,
    gold_predictions,
    read_report,
    report_path,
    score,
    write_predictions,
)
from src.eval.tasks import DATASET_NAME, Task


def make_task(instance_id):
    return Task(
        instance_id=instance_id,
        repo="owner/project",
        base_commit="abc123",
        problem_statement="Bug report",
        version="1.0",
        fail_to_pass=("tests/test_x.py::test_bug",),
        pass_to_pass=(),
        test_patch="diff --git a/tests/test_x.py b/tests/test_x.py\n",
        gold_patch=f"diff --git a/x.py b/x.py\n# fix {instance_id}\n",
        image="swebench/sweb.eval.x86_64.owner_1776_project-1:latest",
    )


def make_report_data(**ids):
    """A summary shaped like the one swebench writes (only the keys we read)."""
    data = {
        "submitted_ids": [],
        "resolved_ids": [],
        "unresolved_ids": [],
        "empty_patch_ids": [],
        "error_ids": [],
        "infra_failure_ids": [],
        "ambiguous_failure_ids": [],
        "schema_version": 2,
    }
    data.update({f"{key}_ids": value for key, value in ids.items()})
    return data


def test_gold_predictions_use_the_developers_patch():
    preds = gold_predictions([make_task("a__a-1"), make_task("b__b-2")])

    assert [p.instance_id for p in preds] == ["a__a-1", "b__b-2"]
    assert preds[0].model_patch.endswith("# fix a__a-1\n")
    assert {p.model_name for p in preds} == {GOLD_MODEL_NAME}


def test_write_predictions_uses_the_swebench_keys(tmp_path):
    path = tmp_path / "preds.jsonl"
    write_predictions([Prediction("a__a-1", "diff\n", "ophelia/v1")], path)

    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert rows == [
        {"instance_id": "a__a-1", "model_name_or_path": "ophelia/v1", "model_patch": "diff\n"}
    ]


def test_evaluation_command_names_dataset_split_and_tasks(tmp_path):
    cmd = evaluation_command(tmp_path / "p.jsonl", "run1", ["a__a-1", "b__b-2"], split="dev")

    assert cmd[1:3] == ["-m", "swebench.harness.run_evaluation"]
    assert cmd[cmd.index("--dataset_name") + 1] == DATASET_NAME
    assert cmd[cmd.index("--split") + 1] == "dev"
    ids_at = cmd.index("--instance_ids") + 1
    assert cmd[ids_at : ids_at + 2] == ["a__a-1", "b__b-2"]
    assert cmd[cmd.index("--run_id") + 1] == "run1"
    assert cmd[cmd.index("--max_workers") + 1] == "1"


def test_report_path_replaces_slashes_in_the_model_name(tmp_path):
    assert report_path(tmp_path, "ophelia/v1", "run1") == tmp_path / "ophelia__v1.run1.json"


def test_read_report(tmp_path):
    path = tmp_path / "report.json"
    data = make_report_data(
        submitted=["a", "b", "c", "d"],
        resolved=["a"],
        unresolved=["b"],
        empty_patch=["c"],
        error=["d"],
        infra_failure=["d"],
        ambiguous_failure=["b"],
    )
    path.write_text(json.dumps(data))

    report = read_report(path)

    assert report.resolved == ("a",)
    assert report.empty_patch == ("c",)
    assert report.infra_failures == ("d",)
    assert report.ambiguous_failures == ("b",)
    assert report.resolve_rate == 0.25


def test_resolve_rate_of_an_empty_report():
    assert ScoreReport((), (), (), (), (), (), ()).resolve_rate == 0.0


def test_score_runs_swebench_and_reads_its_report(tmp_path, monkeypatch):
    calls = []

    def fake_run(command, cwd, check):
        # Stand-in for swebench: check what it receives, write the report it would write.
        calls.append(command)
        preds = command[command.index("--predictions_path") + 1]
        assert json.loads(Path(preds).read_text().splitlines()[0])["instance_id"] == "a__a-1"
        run_id = command[command.index("--run_id") + 1]
        data = make_report_data(submitted=["a__a-1"], resolved=["a__a-1"])
        (cwd / f"ophelia__v1.{run_id}.json").write_text(json.dumps(data))
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(scorer.subprocess, "run", fake_run)

    report = score([Prediction("a__a-1", "diff\n", "ophelia/v1")], "run1", tmp_path)

    assert len(calls) == 1
    assert report.resolved == ("a__a-1",)


@pytest.mark.parametrize(
    "predictions, message",
    [
        ([], "no prediction"),
        ([Prediction("a", "", "m"), Prediction("a", "", "m")], "more than one"),
        ([Prediction("a", "", "m1"), Prediction("b", "", "m2")], "several models"),
    ],
)
def test_score_rejects_bad_predictions(tmp_path, predictions, message):
    with pytest.raises(ValueError, match=message):
        score(predictions, "run1", tmp_path)
