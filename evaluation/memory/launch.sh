#!/usr/bin/env bash
# Keep this command in the foreground of the scheduler container.
set -euo pipefail
umask 077
here=$(dirname "$(realpath "${BASH_SOURCE[0]}")")
code=$(realpath "$here/../..")
export PB_ROOT=$(realpath "${PB_ROOT:-$code/..}")
cd "$code"
export TZ=Asia/Shanghai PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
unset PYTHONPATH PYTHONHOME PYTHONUSERBASE PYTHONEXECUTABLE PYTHONOPTIMIZE
export PB_REVISION
PB_REVISION=$(git rev-parse HEAD)
expected=$(cat "$PB_ROOT/revision")
if [[ $PB_REVISION != "$expected" || -n "$(git status --porcelain --untracked-files=normal)" ]]; then
    echo "Code changed. Check the deployed revision before running." >&2
    exit 2
fi
if [[ ${RANK:-0} != 0 || ${LOCAL_RANK:-0} != 0 ]]; then
    echo 'Run a single bash process per node, without torchrun.' >&2
    exit 2
fi
unset WORLD_SIZE RANK LOCAL_RANK LOCAL_WORLD_SIZE
python="$PB_ROOT/policy_env/venv/bin/python"
[[ -x "$python" ]] || { echo "Policy environment missing: $python" >&2; exit 2; }
if [[ ${1:-} = --help ]]; then exec "$python" -Bu "$here/run.py" --help; fi
group=runs
for arg in "$@"; do
    if [[ $arg = --check || $arg = --regression || $arg = --regression=* ]]; then group=checks; fi
done
mkdir -p "$PB_ROOT/$group"
export PB_OUT
PB_OUT=$(mktemp -d "$PB_ROOT/$group/pb_$(date +%Y%m%d_%H%M%S)_XXXXXXXX")
exec > >(tee -a "$PB_OUT/launch.log") 2>&1
echo "Run directory: $PB_OUT"
echo "Commit: $PB_REVISION"
printf 'Command: bash %q' "$here/launch.sh"
if (( $# )); then printf ' %q' "$@"; fi
printf '\n'
exec "$python" -Bu "$here/run.py" "$@"
