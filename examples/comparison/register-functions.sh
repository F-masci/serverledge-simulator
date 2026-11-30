#!/usr/bin/env bash
set -euo pipefail

# Registra le 6 funzioni dello scenario multi-ring (edge-x86, edge-arm, edge-highmem).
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

# Ring edge-x86
register sim_hello 'edge-x86*' 128 1.0 1 0.6
register sim_resize 'edge-x86*' 256 0.5 2 1.0

# Ring edge-arm
register sim_telemetry 'edge-arm*' 128 0.5 2 0.5
register sim_ingest 'edge-arm*' 128 1.0 1 0.8

# Ring edge-highmem
register sim_analyze 'edge-highmem*' 512 1.5 2 1.5
register sim_index 'edge-highmem*' 384 1.0 2 1.2
