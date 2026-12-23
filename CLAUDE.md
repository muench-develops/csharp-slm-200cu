# csharp-slm-200cu

Same Budget, Two Worlds: a 200 Colab Compute Unit comparison of pre-training a
~125M C# Transformer from scratch versus fine-tuning a small language model.
Evaluation uses real `dotnet build` (Compile Rate) and xUnit `dotnet test`
(Pass@1). Protocol: `docs/experiment-protocol.md`.

## Clean Code and TDD

- Write small, single-responsibility functions with expressive names.
- Keep nesting shallow. Remove dead abstractions and unused code.
- Follow strict TDD: write a failing test, add the minimal code to pass, then
  refactor.
- Do not add production behavior without a test that would have failed first.
- Prefer typed, modular Python in `src/csharp_slm_eval/`.

## Small PRs and git workflow

- Keep PRs small and focused. Target about 200-400 changed lines per PR.
- One task equals one PR.
- Work only on feature branches (`feat/...`, `fix/...`).
- Never push to `main`.
- Wait for green CI before requesting review.
- Never merge without Justin's explicit approval.

## Always-on coding skills and tools

- **Ponytail:** make the smallest correct change. Reuse existing code before
  writing new code. Run `/ponytail-review` before finishing.
- **RTK:** use `rtk <cmd>` (`rtk git status`, `rtk gh pr view`, and similar) to
  keep shell output compressed.
- **Caveman:** keep answers terse (`/caveman`). Keep code and Conventional
  Commits in normal English.
- **Graphify:** run `graphify query "<question>"` or `/graphify .` before raw
  grep.
- **Deslop:** run `/deslop` on the diff after AI-written changes.
- **Cloudflare `security-audit`:** run on every feature branch before opening a
  PR.
- **Addy Osmani agent-skills:** follow the matching skill:
  `spec-driven-development`, `planning-and-task-breakdown`,
  `test-driven-development`, `code-review-and-quality`,
  `security-and-hardening`, `git-workflow-and-versioning`,
  `shipping-and-launch`.

## Local checks

```bash
python -m pip install -e ".[dev,hf]"
pytest
ruff check src tests scripts
flake8 src tests scripts
mypy src tests scripts
black --check src tests scripts
isort --check-only src tests scripts
ec -config .editorconfig-checker.json
trivy fs --severity HIGH,CRITICAL --ignore-unfixed .
```

CI runs pytest, editorconfig-checker, Trivy, and MegaLinter.

<!-- markdownlint-disable MD022 MD032 -->
<!-- BEGIN always-on-coding-rules -->
## Always-on coding rules

These rules apply to every coding task unless Justin says otherwise.

- Caveman: terse answers (`/caveman`); code and commits stay normal.
- Ponytail: smallest correct change; `/ponytail-review` before finishing.
- Graphify: `graphify query "<question>"` or `/graphify .` before raw grep.
- Deslop: `/deslop` on the diff after AI-written changes.
- Cloudflare security-audit: run on every feature branch before opening a PR.
- Addy Osmani agent-skills: follow the matching skill for spec, plan, build,
  test, review, and ship.
- RTK: `rtk git status`, `rtk gh pr view`, and other `rtk <cmd>` wrappers.

Repository workflow:

1. Work on `feat/...` or `fix/...` branches and open PRs.
2. Never push to `main`.
3. Never merge a PR without Justin's explicit approval.
4. Wait for CI green.
5. Report the PR URL and CI status. Do not self-merge.
<!-- END always-on-coding-rules -->
<!-- markdownlint-enable MD022 MD032 -->
