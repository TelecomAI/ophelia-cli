# Per-family prompt files

A file `<family>.md` in this folder holds the main instructions for one model
family: `anthropic.md` for Anthropic models, `openai.md` for OpenAI models, and
so on. `Provider.model_family` decides which family a model belongs to, and a
family without a file keeps the shared instructions in
`../system_prompt.md`, so models that were never tested separately see exactly
what they saw before.

Codex and OpenCode keep a separate prompt per model family the same way
(issue #50).

## When to add a file

Add one when testing shows that a family needs different instructions — not
before. Run the scenarios in `scripts/check_system_prompt.py` against the model
(`--model openai/gpt-4o-mini`, `--runs 3`) and copy the shared instructions
into `<family>.md` with only the changes the runs justify. Keep the reasons in
`docs/system-prompt.md`.

Every family file follows the same rules as the shared instructions, and
`tests/prompts/system_prompt_test.py` checks them:

- it names no tool — tool names appear only in the tool guidelines, and only
  for tools the agent was given;
- it keeps the calm wording — no MUST, NEVER, ALWAYS, CRITICAL or IMPORTANT;
- it stays small — every word is sent again on every request.

The Environment section and the tool guidelines are shared by every family:
only the main instructions are replaced, and they keep coming last.
