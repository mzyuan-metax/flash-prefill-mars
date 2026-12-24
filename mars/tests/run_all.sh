#!/usr/bin/env bash
# One-click runner for the flash_prefill functional test suite.
#
# Conditions:
#   * Run on the Mars GPU host (air-gapped), inside/alongside the isolated
#     venv ~/venv-prefill with the flash_prefill wheel installed from the
#     current source tree (rebuild + reinstall first, see AGENTS.md).
#   * torch (hcPyTorch) / triton (hcTriton) come from the shared base env
#     (~/fa-venv site-packages, added to PYTHONPATH below when needed).
#   * GPU queueing: wrap with the shared GPU lock, e.g.
#       flock -w 7200 "$HOME/.gpu-test.lock" \
#         env CUDA_VISIBLE_DEVICES=1 bash mars/tests/run_all.sh
#   * HPCC_PATH is mandatory (Mars torch gates USE_HPCC on it); defaults to
#     /opt/hpcc below. HTCC_TOOLCHAIN_PROGRAM_TIMEOUT guards heavy kernel
#     compilation.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

export HPCC_PATH="${HPCC_PATH:-/opt/hpcc}"
export PATH="$HPCC_PATH/bin:$PATH"
export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-}:$HPCC_PATH/ompi/lib:$HPCC_PATH/lib:$HPCC_PATH/lib64"
export HTCC_TOOLCHAIN_PROGRAM_TIMEOUT="${HTCC_TOOLCHAIN_PROGRAM_TIMEOUT:-1200}"

# Borrow the shared base env (torch / hcTriton) when PYTHONPATH is unset.
if [[ -z "${PYTHONPATH:-}" && -d "$HOME/fa-venv/lib/python3.12/site-packages" ]]; then
    export PYTHONPATH="$HOME/fa-venv/lib/python3.12/site-packages"
fi

PY="${PYTHON:-$HOME/venv-prefill/bin/python}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-1}"

# Run from a neutral cwd so `import flash_prefill` resolves to the INSTALLED
# wheel (not the source tree); the wheel must match HEAD (see AGENTS.md).
rc=0
"$PY" "$HERE/test_api.py" || rc=1
"$PY" "$HERE/test_ops.py" || rc=1
exit "$rc"