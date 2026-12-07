#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

if [[ -z "${PYTHON_BIN:-}" ]]; then
  if command -v python3 >/dev/null 2>&1 && python3 -c "import mlx.core, mlx_lm, numpy" >/dev/null 2>&1; then
    PYTHON_BIN="$(command -v python3)"
  elif [[ -x "$HOME/.local/share/local-ai/runtime/venv/bin/python" ]]; then
    PYTHON_BIN="$HOME/.local/share/local-ai/runtime/venv/bin/python"
  else
    echo "ERROR: Python 3.11+ with 'mlx', 'mlx-lm', and 'numpy' is required (or set PYTHON_BIN=/path/to/python)." >&2
    exit 1
  fi
fi

if [[ ! -x "$PYTHON_BIN" ]]; then
  echo "ERROR: PYTHON_BIN is not executable: $PYTHON_BIN" >&2
  exit 1
fi

export PYTHONPATH="${REPO_ROOT}/src:${PYTHONPATH:-}"
cd "$REPO_ROOT"

"$PYTHON_BIN" -m compileall -q src tests scripts
"$PYTHON_BIN" -c "
import importlib, pathlib
for tp in sorted(pathlib.Path('tests').glob('test_*.py')):
    mod = importlib.import_module(f'tests.{tp.stem}')
    for name in sorted(dir(mod)):
        if name.startswith('test_'):
            fn = getattr(mod, name)
            if callable(fn):
                fn()
                print(f'PASS: {tp.stem}.{name}')
"
echo "GATE GREEN"
