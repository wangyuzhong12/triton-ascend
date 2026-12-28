#!/usr/bin/env bash
set -eu
here="$(cd "$(dirname "$0")" && pwd)"
root="$(cd "$here/../../../.." && pwd)"
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$root:${PYLIB:-/root/ub_ljz_1202-exact-build/pylib}${PYTHONPATH:+:$PYTHONPATH}"
cd "$root"
exec "${P:-/root/ub_ljz_1202-venv/bin/python}" -W ignore::FutureWarning -u "$here/run_ub_demo.py" "$@"
