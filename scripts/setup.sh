#!/usr/bin/env bash
# Clone the upstream repo into upstream/ and install it into .venv/ (CPU / Apple silicon).
set -euo pipefail
cd "$(dirname "$0")/.."

UPSTREAM_URL="https://github.com/b10-tv/speculative-encoding.git"
UPSTREAM_REF="${UPSTREAM_REF:-7657bf6}"  # commit these notes were written against

if [ ! -d upstream ]; then
  git clone "$UPSTREAM_URL" upstream
  git -C upstream checkout "$UPSTREAM_REF"
fi

if [ ! -d .venv ]; then
  python3 -m venv .venv
fi
.venv/bin/pip install -q --upgrade pip
.venv/bin/pip install -q -e upstream
.venv/bin/python -c "import torch, transformers; print('torch', torch.__version__, '| transformers', transformers.__version__)"
