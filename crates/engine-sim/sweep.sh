#!/usr/bin/env bash
set -u
from=${1:?from}
to=${2:?to}
jobs=${3:-6}
shift 3 || true
extra="$*"
here=$(cd "$(dirname "$0")" && pwd)
bin=${ENGINE_SIM:-${CARGO_TARGET_DIR:-$here/../../target}/release/engine-sim}
chunk=$(( (to - from + jobs * 8 - 1) / (jobs * 8) ))
((chunk < 1)) && chunk=1
log=$(mktemp)
for ((start = from; start < to; start += chunk)); do
  end=$((start + chunk))
  ((end > to)) && end=$to
  echo "$start $end"
done | xargs -P "$jobs" -n 2 sh -c "exec \"$bin\" --seeds \"\$0..\$1\" $extra" >"$log" 2>&1
grep '^FAIL\|^CAUGHT' "$log"
awk '/^RESULT/ { for (i = 1; i <= NF; i++) { split($i, kv, "="); if (kv[1] == "passed") p += kv[2]; if (kv[1] == "failed") f += kv[2] } } END { printf "SWEEP passed=%d failed=%d\n", p, f; exit f > 0 }' "$log"
status=$?
awk '/^COVERAGE/ { for (i = 2; i <= NF; i++) { split($i, kv, "="); if (!(kv[1] in sum)) order[++n] = kv[1]; sum[kv[1]] += kv[2] } } END { printf "COVERAGE"; for (i = 1; i <= n; i++) printf " %s=%d", order[i], sum[order[i]]; print "" }' "$log"
grep -c '^panic\|panicked' "$log" | sed 's/^/panics=/'
rm -f "$log"
exit $status
