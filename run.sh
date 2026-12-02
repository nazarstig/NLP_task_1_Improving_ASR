#!/usr/bin/env bash
# Run any command inside the KenLM container with the repo mounted at /work.
# Usage: ./run.sh python scripts/score.py ...   |   ./run.sh lmplz -o 3 ...
set -euo pipefail
cd "$(dirname "$0")"
ROOT="$(pwd -W 2>/dev/null || pwd)"   # Windows path under Git Bash, POSIX path elsewhere
MSYS_NO_PATHCONV=1 exec docker run --rm -i -v "$ROOT":/work -w /work ukr-kenlm "$@"
