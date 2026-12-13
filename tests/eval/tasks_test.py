import json

import pytest

from src.eval.tasks import (
    DEV_IDS_PATH,
    TEST_IDS_PATH,
    ids_path_for,
    read_ids,
    select_tasks,
    task_from_row,
)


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
        "test_patch": "diff --git a/tests/test_x.py b/tests/test_x.py\n",
        "patch": "diff --git a/x.py b/x.py\n",
        "image": f"swebench/sweb.eval.x86_64.{instance_id.replace('__', '_1776_')}:latest",
    }


def test_task_from_row_parses_test_lists():
    task = task_from_row(make_row("owner__project-1"))

    assert task.instance_id == "owner__project-1"
    assert task.fail_to_pass == ("tests/test_x.py::test_bug",)
    assert task.pass_to_pass == ("tests/test_x.py::test_ok", "tests/test_y.py::test_ok")
    assert task.test_patch.startswith("diff --git a/tests/")
    assert task.gold_patch.startswith("diff --git a/x.py")
    assert task.image == "swebench/sweb.eval.x86_64.owner_1776_project-1:latest"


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


def test_ids_path_for_each_split():
    assert ids_path_for("test") == TEST_IDS_PATH
    assert ids_path_for("dev") == DEV_IDS_PATH
    with pytest.raises(ValueError, match="unknown split"):
        ids_path_for("train")


def test_committed_id_lists_are_valid():
    test_ids = read_ids(TEST_IDS_PATH)
    dev_ids = read_ids(DEV_IDS_PATH)

    assert len(test_ids) == 20
    assert len(dev_ids) == 23
    assert all("__" in i for i in test_ids + dev_ids)  # SWE-bench ids look like "owner__repo-1234"
    assert not set(test_ids) & set(dev_ids)  # we never tune on the tasks we report
