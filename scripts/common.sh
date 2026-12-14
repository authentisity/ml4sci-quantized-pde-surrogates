# Shared by the pipeline scripts.
cd "$(dirname "${BASH_SOURCE[0]}")/.."
mkdir -p runs results logs

SEEDS="0 1 2"
METHODS="onestep noise pushforward"

# run OUT LOG CMD...: runs CMD unless OUT exists, so every script can be restarted.
run() {
  local out=$1 log=$2
  shift 2
  [ -f "$out" ] && return
  echo "$(date '+%F %T') $out"
  "$@" >"$log" 2>&1 || { echo "failed: $out (see $log)"; return 1; }
}
train() { local name=$1; shift; run "runs/$name.pt" "logs/$name.train.log" "$@" --out "runs/$name.pt"; }
evaluate() { local name=$1; shift; run "results/$name.json" "logs/$name.eval.log" "$@" --out "results/$name.json"; }
