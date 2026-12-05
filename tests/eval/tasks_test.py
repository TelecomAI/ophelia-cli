import json

import pytest

from src.eval.tasks import DEFAULT_IDS_PATH, read_ids, select_tasks, task_from_row


def make_row(instance_id, repo="owner/project"):
    """A row shaped like the SWE-bench dataset (test lists stored as JSON strings)."""
    return {
        "instance_id": instance_id,
        "repo": repo,
        "base_commit": "abc123",
        "problem_statement": f"Bug report for {instance_id}",
        "version": "1.0",
        "FAIL_TO_PASS": json.dumps(["tests/test_x.py::test_bug"]),
        "PASS_TO_PASS": json.dumps(["tests/test_x.py::test_ok", "tests/test_y.py::test_ok"]),
        "patch": "diff --git a/x.py b/x.py\n",
    }


def test_task_from_row_parses_test_lists():
    task = task_from_row(make_row("owner__project-1"))

    assert task.instance_id == "owner__project-1"
    assert task.fail_to_pass == ("tests/test_x.py::test_bug",)
    assert task.pass_to_pass == ("tests/test_x.py::test_ok", "tests/test_y.py::test_ok")
    assert task.gold_patch.startswith("diff --git")


def test_select_tasks_keeps_the_order_of_ids():
    rows = [make_row("a__a-1"), make_row("b__b-2"), make_row("c__c-3")]

    tasks = select_tasks(rows, ["c__c-3", "a__a-1"])

    assert [t.instance_id for t in tasks] == ["c__c-3", "a__a-1"]


def test_select_tasks_fails_on_unknown_id():
    with pytest.raises(KeyError, match="missing__id-0"):
        select_tasks([make_row("a__a-1")], ["a__a-1", "missing__id-0"])


def test_read_ids_skips_comments_and_blank_lines(tmp_path):
    path = tmp_path / "ids.txt"
    path.write_text("# header\n\na__a-1\nb__b-2  # note\n", encoding="utf-8")

    assert read_ids(path) == ["a__a-1", "b__b-2"]


def test_read_ids_rejects_duplicates(tmp_path):
    path = tmp_path / "ids.txt"
    path.write_text("a__a-1\na__a-1\n", encoding="utf-8")

    with pytest.raises(ValueError, match="duplicate"):
        read_ids(path)


def test_committed_id_list_is_valid():
    ids = read_ids(DEFAULT_IDS_PATH)

    assert len(ids) == 20
    assert all("__" in i for i in ids)  # SWE-bench ids look like "owner__repo-1234"
