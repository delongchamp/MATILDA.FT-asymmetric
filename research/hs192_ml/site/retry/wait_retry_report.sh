#!/usr/bin/env bash
set -euo pipefail
umask 027

retry=$(cd "$(dirname "$0")/.." && pwd)
race=$(dirname "$retry")
python="$race/SCFT_GPU_Race_Step1/.venv/bin/python"
source "$race/MATILDA_Rasp192_Tickets/tools/wait_pid.sh"

waiters=()
for stage in r1-scalar r1-seeds r1-off r2-fields r3-response r3-refit r3-small r5-seed; do
    if [[ ! -s "$retry/logs/$stage.status" ]]; then
        wait_for_pid "$retry/logs/$stage.pid" &
        waiters+=("$!")
    fi
done
for worker in "${waiters[@]}"; do
    wait "$worker" || printf 'Could not attach to monitor PID %s\n' "$worker" >&2
done

exec "$python" "$retry/tools/retry_report.py" "$retry" "$(<"$retry/data-root.txt")"
