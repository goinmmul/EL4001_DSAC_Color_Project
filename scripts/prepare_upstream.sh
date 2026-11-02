#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TARGET="$ROOT/external/dsacstar"
if [ -e "$TARGET" ]; then
  echo "Target exists: $TARGET. Refusing to overwrite."
  exit 2
fi
mkdir -p "$ROOT/external"
git clone https://github.com/vislearn/dsacstar.git "$TARGET"
git -C "$TARGET" rev-parse HEAD > "$ROOT/external/dsacstar-upstream-commit.txt"
echo "Cloned official upstream. Review docs/UPSTREAM_COMPATIBILITY.md before building."
