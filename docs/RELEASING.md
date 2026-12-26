# Release Process

`filmsim` uses [PEP 440](https://peps.python.org/pep-0440/) versions in `pyproject.toml` paired with matching annotated Git tags (`v<version>`), and maintains a user-facing **Release History** in [`CHANGELOG.md`](../CHANGELOG.md).

## Writing the Release History

[`CHANGELOG.md`](../CHANGELOG.md) is written for **photographers and users**, not as a commit log for developers. Each release entry should read cleanly both in the repository and verbatim as GitHub Release notes.

- **Lead with user impact:** Explain what users can now do or how their photos, workflow, or speed improved—in plain English.
- **Avoid internal jargon:** Leave out source file paths, class/function names, internal refactors, package reorganizations, variable renames, dead-code cleanups, test-suite plumbing, and `.gitignore`/tooling tweaks unless a user directly feels the change.
- **Keep only user-facing names:** Mention stock names, CLI flags, or option values when a user actually types or selects them (for example, `provia_100f`, `--push`, `--color-space p3`).
- **Be honest and accurate:** Ground every bullet in actual changes since the last tag, without inventing features, benchmarks, or claims.

Suggested structure for each release (omit any empty section):

```markdown
## [<version>] - YYYY-MM-DD

One or two plain-English sentences summarizing what this release brings.

### Highlights
- **Short title:** What's new and why it helps your photos.

### Improvements & Fixes
- Plain-English description of noticeable quality, accuracy, speed, or bug fixes.

### Good to Know
- Breaking CLI/behavior changes, new downloads, or caveats users should know before updating.
```

## Versioning Scheme

| Stage | `pyproject.toml` | Git tag | `uv version` command |
| :--- | :--- | :--- | :--- |
| First alpha | `0.1.0a1` | `v0.1.0a1` | `uv version 0.1.0a1` |
| Next alpha | `0.1.0a2` | `v0.1.0a2` | `uv version --bump alpha` |
| First beta | `0.1.0b1` | `v0.1.0b1` | `uv version --bump beta` |
| Release candidate | `0.1.0rc1` | `v0.1.0rc1` | `uv version --bump rc` |
| Stable release | `0.1.0` | `v0.1.0` | `uv version --bump stable` |
| Patch / minor / major | `0.1.1` / `0.2.0` / `1.0.0` | `v0.1.1` / `v0.2.0` / `v1.0.0` | `uv version --bump patch\|minor\|major` |

> **Note:** For the initial transition from `0.1.0` to `0.1.0a1`, pass the version explicitly (`uv version 0.1.0a1`). Once on a pre-release version, `uv version --bump alpha` increments it normally.

## Release Checklist

1. **Check Git state.** Ensure you are on `main`, synced with `origin/main`, and have no unintended uncommitted changes (`git status`).
2. **Draft user-facing release notes.** Inspect `git log <last-tag>..HEAD --oneline` (or `git log --oneline` for `v0.1.0a1`) and translate user-visible changes into plain-English notes under `## [Unreleased]` in `CHANGELOG.md` following the guidelines above. Skip internal refactors and housekeeping.
3. **Run verification gates.**
   ```bash
   uv run pytest -q
   uv run ruff check .
   ```
   For changes touching physics, optics, chemistry, or stock parameters, also run:
   ```bash
   uv run filmsim benchmark --stock all
   ```
4. **Bump the version and sync the local environment.** Updates `pyproject.toml`, `uv.lock`, and the installed `.venv` package metadata:
   ```bash
   uv version 0.1.0a1        # initial alpha only
   # or, for subsequent releases:
   uv version --bump alpha   # beta | rc | stable | patch | minor | major
   uv sync
   uv run filmsim --version  # should print: filmsim <version>
   ```
5. **Finalize `CHANGELOG.md`.**
   - Move the drafted summary and bullets from `## [Unreleased]` into a new `## [<version>] - YYYY-MM-DD` section (leave an empty `## [Unreleased]` heading above it).
   - Update the footer reference links:
     ```markdown
     [Unreleased]: https://github.com/ManuelFreytag/Filmsim/compare/v<version>...HEAD
     [<version>]: https://github.com/ManuelFreytag/Filmsim/compare/<prev-tag>...v<version>
     ```
     (For the very first tag `v0.1.0a1`, link directly to `https://github.com/ManuelFreytag/Filmsim/releases/tag/v0.1.0a1`.)
6. **Commit and create an annotated tag.**
   ```bash
   git add pyproject.toml uv.lock CHANGELOG.md
   git commit -m "release: v<version>"
   git tag -a v<version> -m "v<version>"
   ```
7. **Build distributions and publish (explicit approval step).** Review `git show --stat HEAD` and the release history section (which doubles directly as the GitHub Release notes), build a fresh wheel and source distribution into `dist/`, then push the commit and tag and create the GitHub Release (use `--prerelease` for `a`, `b`, or `rc` versions):
   ```bash
   rm -rf dist && uv build
   git push origin main v<version>
   gh release create v<version> --title "v<version>" --notes-file <notes.md> --prerelease dist/*.whl dist/*.tar.gz
   ```
   Omit `--prerelease` for stable releases.
