# Evaluation harness (issue #61)

Runs Ophelia on SWE-bench Lite tasks and scores the patches with the official `swebench`
evaluation. Code in `src/eval/`.

| Part | File | Status |
| --- | --- | --- |
| Task loader | `tasks.py`, `lite_ids.txt`, `lite_dev_ids.txt` | done |
| Scorer | `scorer.py`, `scripts/check_scorer.py` | done |
| Tools in a container | `container.py`, `container_tools.py` | done |
| Runner and eval listener | | needs the Harness Runner (#29) |
| Report | | to do |

## Setup

```bash
uv sync --group eval        # datasets + swebench
```

You need Docker, or Podman with:

- its Docker-compatible socket: `systemctl --user start podman.socket` then
  `export DOCKER_HOST=unix:///run/user/$UID/podman/podman.sock`;
- a `docker` command: swebench calls the `docker` binary to stop its containers. Install
  `podman-docker`, or link `docker` to `podman` somewhere in your `PATH`. Without it, the
  scoring still runs but every task container is left running.

Each task has its own image (1 to 3 GB). Run one or two tasks at a time on a laptop.

## Check the scorer first

```bash
uv run python scripts/check_scorer.py psf__requests-2148   # one task
uv run python scripts/check_scorer.py --split dev          # all dev tasks
```

Every task must be resolved with its gold patch (the developers' fix). A task that is not
resolved has a broken setup (for example a test that needs internet), and must be fixed or
left out before we score Ophelia on it. Logs: `eval_runs/logs/run_evaluation/<run id>/`.

## Run the tools in a container

```python
async with await Container.start(task.image) as container:  # history cleaned here
    registry = build_container_tools(container)  # same schemas as the local tools
    ...  # run the agent with this registry
    patch = await agent_patch(container, task)  # without the test_patch files
```

`await remove_leftovers()` removes the containers left by a crash (label `ophelia-eval`).
Limits per container: 4 GB of memory, 1024 processes, no Linux capabilities, no privilege escalation.

The container has no network; Ophelia stays on the host to reach the LLM API. Commands get
their time limit inside the container (GNU `timeout`). Set `OPHELIA_CONTAINER_ENGINE` to
choose `docker` or `podman`.

Integration test with a real container:

```bash
OPHELIA_TEST_IMAGE=docker.io/swebench/sweb.eval.x86_64.psf_1776_requests-2148:latest \
    uv run pytest tests/eval/container_test.py -k real
```
