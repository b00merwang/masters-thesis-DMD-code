#!/usr/bin/env bash
# Mirror the code files of the private repo and the inputs of the solver into the public repo, with tools/PUBLIC_README.md as its only .md file, then commit and push there.
# Usage: tools/sync_public_code.sh <private repo dir> <public repo dir>
set -euo pipefail
PRIV=$(cd "$1" && pwd); PUB=$(cd "$2" && pwd)
LIST=$(mktemp)
git -C "$PRIV" ls-files | grep -E '\.(m|py|sbatch|sh|ps1|f)$|/header[^/~]*$|^diablo_matlab/(.*/)?(Makefile|grid_def|[^/]*\.dat|[^/]*\.c|start_states/[^/]*)$|^README\.md$' | grep -v '\.pyc$' | sort > "$LIST"
cd "$PUB"
git ls-files | sort | comm -23 - "$LIST" | while read -r f; do git rm -q -- "$f"; done
(cd "$PRIV" && xargs -a "$LIST" -d '\n' cp --parents -t "$PUB")
cp "$PRIV/tools/PUBLIC_README.md" "$PUB/README.md"
git add -A
if git ls-files | grep -vqE '\.(m|py|sbatch|sh|ps1|f)$|/header[^/~]*$|^diablo_matlab/(.*/)?(Makefile|grid_def|[^/]*\.dat|[^/]*\.c|start_states/[^/]*)$|^README\.md$'; then echo "non-code file found in public repo; not pushing"; exit 1; fi
if git diff --cached --quiet; then echo "public repo already in sync"; exit 0; fi
git commit -qm "Sync code from private repo at $(git -C "$PRIV" rev-parse --short HEAD)"
git push -q origin main
echo "pushed $(git rev-parse --short HEAD): $(git show --stat --oneline HEAD | tail -1)"
