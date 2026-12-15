# Film Simulation Test Runner

Workspace-scoped Antigravity plugin for `film-simulation` that isolates heavy test runs and visual render inspections into a disposable subagent context:

- **Subagent (`test-runner`)**: Runs `uv run pytest`, `uv run ruff`, `uv run filmsim` test renders, scalar density/color checks, and visual `.jpg`/`.png` inspections, returning a <25-line summary.
- **Rule (`rules/AGENTS.md`)**: Instructs the main agent to delegate test runs and render QA to `test-runner` rather than pulling raw logs or image tokens into the main conversation.
