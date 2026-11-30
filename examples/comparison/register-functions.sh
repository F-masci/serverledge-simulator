#!/usr/bin/env bash
set -euo pipefail

# Registra le funzioni locali amd64 (sim_hello, sim_resize) per lo scenario di confronto.
if [[ $# -gt 1 || ( $# -eq 1 && $1 != --update ) ]]; then
  echo "Uso: compare.sh register [--update]" >&2
  exit 2
fi
update=("$@")

register() {
  local name="$1" tag="$2" memory="$3" cpu="$4" concurrency="$5" slo_s="${6:-0}" handler="${7:-synthetic}"
  local slo_args=()
  if [[ "$slo_s" != "0" && -n "$slo_s" ]]; then
    slo_args=(--slo_target_s "$slo_s")
  fi
  local result
  result="$(docker compose run --rm -T cli --host 127.0.0.1 --port 13300 create \
    --function "$name" --tag_pattern "$tag" --memory "$memory" --cpu "$cpu" \
    --max_concurrency "$concurrency" --runtime python314 --src /lab/workload.py \
    --handler "workload.$handler" "${slo_args[@]}" "${update[@]}")"
  printf '%s\n' "$result"
  python3 -c 'import json, sys; sys.exit(json.load(sys.stdin).get("Created") != sys.argv[1])' "$name" <<< "$result"
}

register sim_hello 'amd64*' 128 1.0 1 0.6
register sim_resize 'amd64*' 256 0.5 2 1.0
