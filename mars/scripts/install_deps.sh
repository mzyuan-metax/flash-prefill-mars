#!/usr/bin/env bash
# Dependency installer for flash_prefill (offline-aware).
#
# Mode 1 (default, Mars offline GPU host): torch (hcPyTorch) and triton
#   (hcTriton) already live in the shared base environment (~/fa-venv).
#   Nothing is pip-installed; this script only (re)creates the isolated
#   venv ~/venv-prefill with --system-site-packages. At runtime the base
#   site-packages must be visible via PYTHONPATH (mars/tests/run_all.sh
#   does this automatically; see AGENTS.md "安装与运行").
#
# Mode 2 (online host or local wheelhouse): exact versions from
#   mars/requirements.txt are installed from WHEELHOUSE offline or from
#   the index online:
#     WHEELHOUSE=/path/to/wheels bash mars/scripts/install_deps.sh
#
# Optional: WHEEL=/path/to/flash_prefill-*.whl force-reinstalls the
#   package itself into the venv after dependencies are in place.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV="${VENV:-$HOME/venv-prefill}"
BASE_PY="${BASE_PY:-$HOME/fa-venv/bin/python}"
REQ="$HERE/../requirements.txt"

if [[ ! -x "$VENV/bin/python" && -z "${SKIP_VENV_CREATE:-}" ]]; then
    if [[ ! -x "$BASE_PY" ]]; then
        echo "ERROR: base python not found at $BASE_PY (set BASE_PY)" >&2
        exit 1
    fi
    "$BASE_PY" -m venv --system-site-packages "$VENV"
    echo "created venv: $VENV (borrowing base site-packages)"
fi

if [[ -n "${WHEELHOUSE:-}" ]]; then
    "$VENV/bin/pip" install --no-index --find-links "$WHEELHOUSE" -r "$REQ"
fi

if [[ -n "${WHEEL:-}" ]]; then
    "$VENV/bin/pip" install --no-index --no-deps --force-reinstall "$WHEEL"
    echo "installed package wheel: $WHEEL"
fi

echo "done. venv: $VENV"