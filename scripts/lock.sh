#!/usr/bin/env bash
# Regenerate the CI-only lock (versions used by CI so scorecards and tests are reproducible).
# Library users are NOT constrained by it: pyproject.toml keeps lower bounds only.
# Needs: pip install uv
set -euo pipefail
cd "$(dirname "$0")/.."
uv pip compile pyproject.toml --extra all --extra dev --universal --python-version 3.10 --no-header \
  -o requirements/ci.txt "$@"
