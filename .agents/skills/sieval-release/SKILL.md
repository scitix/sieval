---
name: sieval-release
description: Release a new version of sieval — run deep preflight, update CHANGELOG and Dockerfile, push the tag, then publish and verify the GitHub Release. Use when asked to cut, ship, or tag a release. Takes a semantic version number.
---

# SiEval Release

## Input

The invocation argument (substituted below as `$ARGUMENTS`; if it appears
literally, read the user's request for it instead):

$ARGUMENTS

Expects a semantic version number, e.g. `0.3.4`. If not provided, ask the user.

## Process

### 1. Pre-flight Checks

First, run the full preflight scan:

```bash
python scripts/check_preflight.py --level deep --format text
```

If any `[FAIL]` results appear, stop and report them. Do not proceed with the release until all FAILs are resolved.

Then run in parallel and abort if any fail:

```bash
git status --porcelain                 # must be clean
git branch --show-current              # must be main

git fetch origin main
# local main must match remote
[ "$(git rev-parse HEAD)" = "$(git rev-parse origin/main)" ]

python -m pytest tests/unit tests/integration tests/acceptance -m "not benchmark" --tb=short -q
ruff check .
ty check

gh pr list --state open --limit 20     # list for user review
```

Then the wall-clock gates, alone — CI deselects `benchmark`, so this is the only
place they run. Serially and without `--cov`: both other load and the coverage
tracer distort what they measure.

```bash
SIEVAL_BENCHMARK_ARTIFACT_DIR=./outputs/benchmarks \
python -m pytest -m benchmark -q -s
```

Report the `SiEval Benchmark Summary` table (printed last, after the engine's log
lines) as the release's performance baseline; the same numbers land in
gitignored `outputs/benchmarks/benchmark_summary.json`. A breach can just mean a
busy box — re-run idle before calling it a regression.

Also collect changes since last tag:

```bash
PREV_TAG=$(git describe --tags --abbrev=0)
git log $PREV_TAG..HEAD --format="%h %s" --no-merges
git diff $PREV_TAG..HEAD --stat
```

If working tree is dirty, not on main, tests/lint/benchmark fail — stop and report.
If there are open PRs — list them and ask the user whether to include or defer.

### 2. ReferenceImpl Sanity Check

Confirms every registered `reference_impl.url` is still reachable (pinned-SHA
URLs are cryptographically immutable, so `HTTP 200 ⇒ alignment preserved`) and
lets the releaser eyeball the prose `notes` field for any stale descriptions.

1. The preflight step above (`--level deep`) already checks HTTP reachability
   of every registered `reference_impl.url`. Any 4xx on such a URL is a release
   blocker — resolve before proceeding (force-push → GC, repo deleted, repo
   privatized are the typical causes).

2. Render the checklist for manual review:

   ```bash
   python -c "
   from sieval.core.tasks.meta import import_all_tasks, iter_task_metas
   import_all_tasks()
   for m in iter_task_metas():
       if m.reference_impl:
           r = m.reference_impl
           print(f'- [ ] {m.name}')
           print(f'      source: {r.source}')
           print(f'      url:    {r.url}')
           print(f'      notes:  {r.notes}')
           print()
   "
   ```

3. Eyeball each checklist item: does `notes` still accurately describe what we
   vendored/aligned? If a note references a sieval-local symbol that has since
   been renamed, update the note in the task file. If the vendored behavior has
   diverged from the pinned upstream, either realign our implementation or bump
   the pinned SHA and re-vendor.

4. Commit any note / SHA fixes before tagging the release.

### 3. Determine Version

- Parse target version from `$ARGUMENTS`
- Validate: must be `MAJOR.MINOR.PATCH`, higher than `$PREV_TAG`

### 4. Update Files

Update version in:

- `Dockerfile`: `sieval-X.Y.Z-py3-none-any.whl` (COPY and pip install lines)

Insert a new section in CHANGELOG.md **above** the previous version entry:

```markdown
## [X.Y.Z] - YYYY-MM-DD

### Added
- feat commits

### Fixed
- fix commits

### Changed
- refactor/chore/perf commits

### Docs
- docs commits (omit if empty)
```

Rules:

- Today's date
- PR numbers where available (e.g. `(#26)`)
- Human-readable descriptions, not raw commit messages
- Omit empty categories
- Append compare link: `[X.Y.Z]: https://github.com/scitix/sieval/compare/v{prev}...vX.Y.Z`

### 5. Commit, Tag, Push

```bash
git add CHANGELOG.md Dockerfile
git commit -m "chore: release X.Y.Z"
git tag vX.Y.Z
git push origin main
git push origin vX.Y.Z
```

### 6. Publish and verify the GitHub Release

A pushed tag alone leaves GitHub's Releases page and Latest pointer unchanged.
Use the merged release commit for `release_sha`. For a backfill, use the
original release commit and set `latest=false` for a superseded version.
Never move the tag or create a second release commit to repair publication.

```bash
set -euo pipefail
repo=scitix/sieval
tag=vX.Y.Z
release_sha=$(git rev-parse "$tag^{commit}") # compare with the reviewed merge SHA
latest=true
test "$release_sha" = "$(git rev-parse HEAD)" # run at the reviewed release commit
test "$(gh api "repos/$repo/commits/$tag" --jq .sha)" = "$release_sha"
git show "$tag:CHANGELOG.md"
previous_latest=$(gh api "repos/$repo/releases/latest" --jq .tag_name)
if response=$(gh api --include "repos/$repo/releases/tags/$tag"); then
  echo "Release exists. Skip creation and verify it."
else
  test "$(awk 'NR == 1 { print $2 }' <<< "$response")" = 404
  echo "No release yet. Prepare the notes."
fi
```

If the release exists, skip creation and verify it below. Only a confirmed
missing release (HTTP 404 on the release after verifying the tag) permits
creation. Stop on authentication or network errors. Prepare `notes.md` from
the matching tagged changelog section alone. Include relevant compatibility,
migration and known-issue notes. Review the rendered Markdown before publishing.

```bash
test "$(awk 'NR == 1 { print $2 }' <<< "$response")" = 404
test -s notes.md
gh release create "$tag" --repo "$repo" --verify-tag --title "$tag" \
  --notes-file notes.md --latest="$latest"
```

Read back the published release, including on a resumed run. Compare its body
with the reviewed notes. For a backfill, verify that Latest stayed on the
previously recorded stable release.

```bash
gh api "repos/$repo/releases/tags/$tag" \
  --jq '{tag_name, html_url, published_at, draft, prerelease, body}'
expected=$previous_latest
if [ "$latest" = true ]; then expected=$tag; fi
test "$(gh api "repos/$repo/releases/latest" --jq .tag_name)" = "$expected"
```

Require the exact tag, a publication timestamp, non-draft and non-prerelease
status, and the expected Latest tag. Report the version, tag, verified commit
SHA, release URL and Latest tag. If publication or verification fails, report
the incomplete step and resume here after correction.

## Notes

- Do NOT publish to PyPI unless the user explicitly asks
- All pre-commit hooks must pass; do not skip them
- If any step fails, stop and report — do not attempt to recover automatically
