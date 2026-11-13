#!/bin/zsh
set -eu
PROJECT_DIR="$(cd -- "$(dirname -- "$0")" && pwd)"
cd "$PROJECT_DIR"
if [[ ! -x .venv/bin/python ]]; then
  if command -v python3.12 >/dev/null 2>&1; then
    TOUCHBENCH_PYTHON=python3.12
  else
    TOUCHBENCH_PYTHON=python3
  fi
  if ! "$TOUCHBENCH_PYTHON" -c 'import sys; assert sys.version_info[:2] == (3, 12)' >/dev/null 2>&1; then
    print '请先安装 Python 3.12，再重新打开启动文件。'
    exit 1
  fi
  "$TOUCHBENCH_PYTHON" -m venv .venv
fi
if ! .venv/bin/python -c 'import mujoco, numpy; assert mujoco.__version__ == "4.0.1" and numpy.__version__ == "2.4.4"' >/dev/null 2>&1; then
  .venv/bin/python -m pip install -r requirements.txt
fi
exec .venv/bin/python server.py --open
