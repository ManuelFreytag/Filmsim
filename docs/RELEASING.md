# Release Process

`filmsim` uses [PEP 440](https://peps.python.org/pep-0440/) versions in `pyproject.toml` paired with matching annotated Git tags (`v<version>`), and tracks release notes in [`CHANGELOG.md`](../CHANGELOG.md) following [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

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
2. **Review changes since the last tag.** Inspect `git log <last-tag>..HEAD --oneline` (or `git log --oneline` for `v0.1.0a1`) and make sure user-visible changes are summarized under `## [Unreleased]` in `CHANGELOG.md` using `Added`, `Changed`, `Fixed`, `Removed`.
3. **Run verification gates.**
   ```bash
   uv run pytest -q
   uv run ruff check .
   ```
   For changes touching physics, optics, chemistry, or stock parameters, also run:
   ```bash
   uv run filmsim benchmark --stock all
   ```
4. **Bump the version.** Updates `pyproject.toml` and `uv.lock`:
   ```bash
   uv version 0.1.0a1        # initial alpha only
   # or, for subsequent releases:
   uv version --bump alpha   # beta | rc | stable | patch | minor | major
   ```
5. **Finalize `CHANGELOG.md`.**
   - Move items from `## [Unreleased]` into a new `## [<version>] - YYYY-MM-DD` section (leave an empty `## [Unreleased]` heading above it).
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
7. **Publish (explicit approval step).** Review `git show --stat HEAD` and the changelog section, then push the commit and tag and create the GitHub Release (use `--prerelease` for `a`, `b`, or `rc` versions):
   ```bash
   git push origin main v<version>
   gh release create v<version> --title "v<version>" --notes-file <notes.md> --prerelease
   ```
   Omit `--prerelease` for stable releases.
