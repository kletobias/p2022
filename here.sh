bash <<'BASH'
set -euo pipefail

if [[ -n "$(git status --porcelain)" ]]; then
  echo "Refusing to continue: commit or stash existing worktree changes first." >&2
  exit 1
fi

git rm -r -- vendor/bundle .tweet-cache
git diff --cached --stat
BASH
