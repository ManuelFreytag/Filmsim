# Testing & Render Verification (Context Hygiene)

To keep raw logs, tracebacks, array dumps, and high-resolution image tokens out of the main conversation context:

- Delegate test suites (`uv run pytest`), lint sweeps (`uv run ruff`), CLI render checks (`uv run filmsim ...`), numeric pixel/density diagnostics, and visual QA of rendered images (`output/*.jpg`, `output/*.png`) to the `test-runner` subagent via `invoke_subagent` (`TypeName: "test-runner"`).
- Do **not** call `read_file` on rendered images in `output/`, `.tif` files, or `samples/*.RAF` files in the main agent unless the user explicitly asks you to view a specific image directly in the main chat.
- Give `test-runner` a focused brief naming what changed, which tests or stocks/samples to run, and which physics invariants or visual qualities to report back.
