"""Check the scorer with the developers' own fixes, before spending any token.

Every task must be resolved with its gold patch. If one is not, the problem is the setup
(Docker, the task image, the tests), and an agent run on that task would be scored wrong.

Usage:
    uv sync --group eval
    uv run python scripts/check_scorer.py                       # the 20 test tasks
    uv run python scripts/check_scorer.py --split dev           # the 23 dev tasks
    uv run python scripts/check_scorer.py psf__requests-2148    # chosen tasks only

The first run downloads one image per task (1 to 3 GB each): start with one task.
"""

import argparse
import sys
import uuid
from datetime import datetime
from pathlib import Path

from src.eval.scorer import gold_predictions, score
from src.eval.tasks import load_tasks

WORKDIR = Path("eval_runs")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("instance_ids", nargs="*", help="tasks to check (default: all)")
    parser.add_argument("--split", default="test", choices=["test", "dev"])
    parser.add_argument("--max-workers", type=int, default=1)
    args = parser.parse_args()

    tasks = load_tasks(args.split)
    if args.instance_ids:
        unknown = set(args.instance_ids) - {t.instance_id for t in tasks}
        if unknown:
            raise SystemExit(f"not in the {args.split} list: {sorted(unknown)}")
        tasks = [t for t in tasks if t.instance_id in args.instance_ids]

    run_id = f"gold-{datetime.now():%Y%m%d-%H%M%S}-{uuid.uuid4().hex[:6]}"
    report = score(
        gold_predictions(tasks), run_id, WORKDIR, args.split, max_workers=args.max_workers
    )

    failed = sorted(set(report.submitted) - set(report.resolved))
    print(f"\n{len(report.resolved)}/{len(report.submitted)} tasks resolved by their gold patch")
    if failed:
        print("Not resolved (look at eval_runs/logs/run_evaluation/" + run_id + "/):")
        for instance_id in failed:
            print(f"  {instance_id}")
        sys.exit(1)


if __name__ == "__main__":
    main()
