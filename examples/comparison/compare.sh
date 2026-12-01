#!/usr/bin/env bash
set -euo pipefail

# Framework di confronto Simulatore vs Serverledge reale su scenario a singola regione.
# Riutilizza replay.py, compare.py e report_html.py da examples/validation/.

COMPARISON_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
VALIDATION_DIR="$(cd -- "$COMPARISON_DIR/../validation" && pwd)"
ROOT_DIR="$(cd -- "$COMPARISON_DIR/../.." && pwd)"
DEFAULT_SCENARIO="$ROOT_DIR/examples/scenarios/training.toml"
DEFAULT_CHECKPOINT="$ROOT_DIR/checkpoints/ppo_training"
# Seed di valutazione separato dal range di training (12345..), così il confronto
# valuta sempre la generalizzazione su una traccia di arrivi mai vista in addestramento.
DEFAULT_EVAL_SEED="99999"

detect_default_env() {
  local env_file="$ROOT_DIR/environment.yml"
  if [[ -f "$env_file" ]]; then
    local name
    name="$(sed -nE 's/^[[:space:]]*name:[[:space:]]*([^[:space:]#]+).*/\1/p' "$env_file" | head -n 1)"
    if [[ -n "$name" ]]; then
      printf '%s\n' "$name"
      return
    fi
  fi
  printf '%s\n' "serverledge-simulator"
}

find_conda() {
  if command -v conda >/dev/null 2>&1; then
    command -v conda
    return
  fi
  local candidate
  for candidate in \
    "${CONDA_EXE:-}" \
    "/opt/conda/miniforge3/bin/conda" \
    "/opt/conda/bin/conda" \
    "$HOME/miniforge3/bin/conda" \
    "$HOME/miniconda3/bin/conda" \
    "$HOME/anaconda3/bin/conda" \
    "$HOME/mambaforge/bin/conda"; do
    if [[ -n "$candidate" && -x "$candidate" ]]; then
      printf '%s\n' "$candidate"
      return
    fi
  done
  return 1
}

activate_conda_env() {
  local env_name="$1"
  if [[ "${CONDA_DEFAULT_ENV:-}" == "$env_name" ]]; then
    return 0
  fi
  local conda_bin
  if ! conda_bin="$(find_conda)"; then
    echo "Errore: conda non trovato nel PATH né nei percorsi standard." >&2
    exit 1
  fi
  eval "$("$conda_bin" shell.bash hook)"
  conda activate "$env_name"
}

usage() {
  cat <<USAGE
Uso:
  compare.sh [run] [OPZIONI]
  compare.sh sim [--scenario FILE] [--arrivals N] [--mode-a Hold] [--mode-b PPO] [--scenario-b FILE] [--no-open]
  compare.sh up [--local-etcd] [--no-build]
  compare.sh down [--local-etcd]
  compare.sh register [--update]
  compare.sh simulator [scenario] [--arrivals N] [...]
  compare.sh replay [--scenario FILE] [--arrivals N] [--dry-run] [...]
  compare.sh compare <risultati.jsonl> [--scenario FILE] [--real-scaler FILE]

Opzioni per 'run':
  --scenario FILE       Scenario da eseguire (default: examples/scenarios/training.toml)
  --arrivals N          Numero di arrivi (default: 2000)
  --concurrency N       Massimo richieste HTTP contemporanee (default: 32)
  --timeout S           Timeout HTTP in secondi (default: 30)
  --url URL             URL del load balancer (default: http://127.0.0.1:13231)
  --scaler-policy MODE  Policy Zone Controller reale: ppo, threshold, hold, none (default: ppo)
  --scaler-checkpoint P Checkpoint RLlib per PPO (default: checkpoints/ppo_training)
  --scaler-interval S   Intervallo Delta in secondi (default: 5.0)
  --scaler-addr ADDR    Indirizzo gRPC Infra Controller (default: 127.0.0.1:50051)
  --output-dir DIR      Cartella output (default: examples/comparison/results/<timestamp>)
  --settle-s S          Attesa discovery etcd dopo avvio (default: 3)
  --local-etcd          Avvia etcd locale su 127.0.0.1:2379
  --no-build            Salta il rebuild dell'immagine Docker
  --skip-up             Presume che il lab sia già avviato
  --skip-register       Salta la registrazione delle funzioni
  --down                Ferma e rimuove i container al termine
  --no-open             Non aprire report.html nel browser
  -e, --env NOME        Ambiente Conda (default: ${CONDA_ENV_NAME})
  -h, --help            Mostra questo aiuto
USAGE
}

CONDA_ENV_NAME="${CONDA_ENV:-$(detect_default_env)}"
CLEANUP_DO_DOWN=0
CLEANUP_SKIP_UP=0
CLEANUP_LOCAL_ETCD=0
SCALER_PID=""

stop_scaler_daemon() {
  if [[ -n "${SCALER_PID}" ]] && kill -0 "${SCALER_PID}" 2>/dev/null; then
    kill -TERM "${SCALER_PID}" 2>/dev/null || true
    wait "${SCALER_PID}" 2>/dev/null || true
  fi
  SCALER_PID=""
}

remove_managed_workers() {
  local managed
  managed="$(docker ps -aq --filter 'label=serverledge.managed=true' 2>/dev/null || true)"
  if [[ -n "$managed" ]]; then
    docker stop -t 10 $managed >/dev/null 2>&1 || true
    docker rm -f $managed >/dev/null 2>&1 || true
  fi
}

cleanup() {
  stop_scaler_daemon
  if [[ "${CLEANUP_DO_DOWN}" -eq 1 && "${CLEANUP_SKIP_UP}" -eq 0 ]]; then
    echo ""
    echo "==> Arresto del lab di confronto..."
    remove_managed_workers
    run_compose "${CLEANUP_LOCAL_ETCD}" down
  fi
}

open_html_report() {
  local html_file="$1"
  if command -v xdg-open >/dev/null 2>&1; then
    nohup xdg-open "$html_file" >/dev/null 2>&1 &
  elif command -v open >/dev/null 2>&1; then
    nohup open "$html_file" >/dev/null 2>&1 &
  else
    python -m webbrowser "file://$html_file" >/dev/null 2>&1 || true
  fi
}

run_compose() {
  local local_etcd="$1"
  shift
  local docker_sock="${LAB_DOCKER_SOCKET:-/var/run/docker.sock}"
  if [[ -z "${LAB_DOCKER_GID:-}" && -S "$docker_sock" ]]; then
    export LAB_DOCKER_GID="$(stat -c '%g' "$docker_sock" 2>/dev/null || echo 0)"
  fi
  local args=()
  if [[ "$local_etcd" -eq 1 ]]; then
    export LAB_ETCD_ADDRESS="127.0.0.1:2379"
    args+=(--profile local-etcd)
  fi
  (cd -- "$COMPARISON_DIR" && docker compose "${args[@]}" "$@")
}

cmd_run() {
  local scenario="$DEFAULT_SCENARIO"
  local arrivals="2000"
  local eval_seed="$DEFAULT_EVAL_SEED"
  local concurrency="32"
  local timeout_s="30"
  local url="http://127.0.0.1:13231"
  local scaler_policy="ppo"
  local scaler_checkpoint="$DEFAULT_CHECKPOINT"
  local scaler_interval="5.0"
  local scaler_addr="127.0.0.1:50051"
  local output_dir=""
  local settle_s="3"
  local local_etcd=0
  local do_build=1
  local skip_up=0
  local skip_register=0
  local do_down=0
  local auto_open=1

  while [[ $# -gt 0 ]]; do
    case "$1" in
      --scenario) scenario="$2"; shift 2 ;;
      --arrivals) arrivals="$2"; shift 2 ;;
      --seed) eval_seed="$2"; shift 2 ;;
      --concurrency) concurrency="$2"; shift 2 ;;
      --timeout) timeout_s="$2"; shift 2 ;;
      --url) url="$2"; shift 2 ;;
      --scaler-policy) scaler_policy="$2"; shift 2 ;;
      --scaler-checkpoint) scaler_checkpoint="$2"; shift 2 ;;
      --scaler-interval) scaler_interval="$2"; shift 2 ;;
      --scaler-addr) scaler_addr="$2"; shift 2 ;;
      --output-dir) output_dir="$2"; shift 2 ;;
      --settle-s) settle_s="$2"; shift 2 ;;
      --local-etcd) local_etcd=1; shift ;;
      --no-build) do_build=0; shift ;;
      --skip-up) skip_up=1; shift ;;
      --skip-register) skip_register=1; shift ;;
      --down) do_down=1; shift ;;
      --no-open) auto_open=0; shift ;;
      -e|--env) CONDA_ENV_NAME="$2"; shift 2 ;;
      -h|--help) usage; exit 0 ;;
      *) echo "Opzione sconosciuta per 'run': $1" >&2; usage >&2; exit 2 ;;
    esac
  done

  if [[ "$scenario" != /* ]]; then
    scenario="$(cd -- "$(dirname -- "$scenario")" && pwd)/$(basename -- "$scenario")"
  fi
  if [[ -z "$output_dir" ]]; then
    output_dir="$COMPARISON_DIR/results/$(date +%Y%m%d-%H%M%S)"
  fi
  mkdir -p "$output_dir"

  local sim_report="$output_dir/simulator.txt"
  local real_jsonl="$output_dir/real.jsonl"
  local real_scaler_json="$output_dir/real_scaler.json"
  local real_scaler_log="$output_dir/real_scaler.log"
  local cmp_report="$output_dir/confronto.txt"
  local html_report="$output_dir/confronto.html"

  CLEANUP_DO_DOWN="$do_down"
  CLEANUP_SKIP_UP="$skip_up"
  CLEANUP_LOCAL_ETCD="$local_etcd"
  trap cleanup EXIT INT TERM

  activate_conda_env "$CONDA_ENV_NAME"

  echo "=== Confronto Serverledge Simulator vs Sistema Reale (Singola Regione) ==="
  echo "Scenario:   $scenario"
  echo "Arrivi:     $arrivals"
  echo "Output dir: $output_dir"
  echo ""

  if [[ "$skip_up" -eq 0 ]]; then
    echo "==> [1/5] Avvio del lab Serverledge (3 ring scalabili: edge-x86, edge-arm, edge-highmem)..."
    remove_managed_workers
    if [[ "$local_etcd" -eq 1 ]]; then
      run_compose 1 up -d --wait etcd
    fi
    local up_args=(up -d --wait)
    if [[ "$do_build" -eq 1 ]]; then
      up_args=(up -d --build --wait)
    fi
    run_compose "$local_etcd" "${up_args[@]}"
    if [[ "$settle_s" != "0" ]]; then
      echo "Attesa ${settle_s}s per il discovery dei nodi in etcd..."
      sleep "$settle_s"
    fi
  else
    echo "==> [1/5] Avvio lab saltato (--skip-up)."
  fi

  if [[ "$skip_register" -eq 0 ]]; then
    echo ""
    echo "==> [2/5] Registrazione funzioni (sim_hello, sim_resize, sim_telemetry, sim_ingest, sim_analyze, sim_index)..."
    if [[ "$local_etcd" -eq 1 ]]; then
      export LAB_ETCD_ADDRESS="127.0.0.1:2379"
    fi
    (cd -- "$COMPARISON_DIR" && bash register-functions.sh --update)
  else
    echo ""
    echo "==> [2/5] Registrazione funzioni saltata (--skip-register)."
  fi

  echo ""
  echo "==> [3/5] Esecuzione del simulatore..."
  (cd -- "$ROOT_DIR" && python -m simulator "$scenario" --arrivals "$arrivals") | tee "$sim_report"

  echo ""
  echo "==> [4/5] Replay sul sistema Serverledge reale..."
  if [[ "$scaler_policy" != "none" ]]; then
    local w_k w_t k_ref d_ref history_length max_scale_step
    read -r w_k w_t k_ref d_ref history_length max_scale_step < <(cd -- "$ROOT_DIR" && python -c "
from pathlib import Path
from simulator.io.scenario import Scenario
s = Scenario.load(Path('$scenario'))
reg = s.regions[s.primary_region]
sc = reg.scaler if reg.scaler is not None else s.scaler
print(sc.reward.w_k, sc.reward.w_t, sc.reward.k_ref, sc.reward.d_ref, sc.history_length, sc.max_scale_step)
")
    local daemon_args=(
      -m scaler.daemon
      --region SIM_EDGE
      --ring "edge-x86=${scaler_addr}"
      --ring "edge-arm=127.0.0.1:50052"
      --ring "edge-highmem=127.0.0.1:50053"
      --interval "$scaler_interval"
      --history-length "$history_length"
      --max-scale-step "$max_scale_step"
      --policy "$scaler_policy"
      --w-k "$w_k"
      --w-t "$w_t"
      --k-ref "$k_ref"
      --d-ref "$d_ref"
      --metrics-output "$real_scaler_json"
    )
    if [[ -n "$scaler_checkpoint" && "$scaler_policy" == "ppo" ]]; then
      daemon_args+=(--checkpoint "$scaler_checkpoint")
    fi
    echo "Avvio Zone Controller Python (policy=${scaler_policy}, Delta=${scaler_interval}s, history=${history_length}, w_k=${w_k}, w_t=${w_t}, k_ref=${k_ref}, d_ref=${d_ref})..."
    (cd -- "$ROOT_DIR" && python "${daemon_args[@]}") >"$real_scaler_log" 2>&1 &
    SCALER_PID="$!"
  fi

  (cd -- "$ROOT_DIR" && PYTHONPATH="$ROOT_DIR:$VALIDATION_DIR" python "$VALIDATION_DIR/replay.py" \
    --scenario "$scenario" \
    --arrivals "$arrivals" \
    --seed "$eval_seed" \
    --concurrency "$concurrency" \
    --timeout "$timeout_s" \
    --url "$url" \
    --output "$real_jsonl")

  stop_scaler_daemon

  echo ""
  echo "==> [5/5] Confronto simulatore vs sistema reale..."
  local cmp_args=("$real_jsonl" --scenario "$scenario" --seed "$eval_seed" --html "$html_report" --title "Confronto Serverledge")
  if [[ -f "$real_scaler_json" ]]; then
    cmp_args+=(--real-scaler "$real_scaler_json")
  fi
  (cd -- "$ROOT_DIR" && PYTHONPATH="$ROOT_DIR:$VALIDATION_DIR" python "$VALIDATION_DIR/compare.py" "${cmp_args[@]}") | tee "$cmp_report"

  echo ""
  echo "Risultati salvati in: $output_dir"
  echo "Report HTML:          $html_report"
  if [[ "$auto_open" -eq 1 ]]; then
    open_html_report "$html_report"
  fi
}

cmd_sim() {
  local scenario="$DEFAULT_SCENARIO"
  local scenario_b=""
  local arrivals="2000"
  local eval_seed="$DEFAULT_EVAL_SEED"
  local mode_a="Hold"
  local mode_b="PPO"
  local label_a=""
  local label_b=""
  local output_dir=""
  local auto_open=1

  while [[ $# -gt 0 ]]; do
    case "$1" in
      --scenario) scenario="$2"; shift 2 ;;
      --scenario-b) scenario_b="$2"; shift 2 ;;
      --arrivals) arrivals="$2"; shift 2 ;;
      --seed) eval_seed="$2"; shift 2 ;;
      --mode-a) mode_a="$2"; shift 2 ;;
      --mode-b) mode_b="$2"; shift 2 ;;
      --label-a) label_a="$2"; shift 2 ;;
      --label-b) label_b="$2"; shift 2 ;;
      --output-dir) output_dir="$2"; shift 2 ;;
      --no-open) auto_open=0; shift ;;
      -e|--env) CONDA_ENV_NAME="$2"; shift 2 ;;
      -h|--help) usage; exit 0 ;;
      *) echo "Opzione sconosciuta per 'sim': $1" >&2; usage >&2; exit 2 ;;
    esac
  done

  if [[ "$scenario" != /* ]]; then
    scenario="$(cd -- "$(dirname -- "$scenario")" && pwd)/$(basename -- "$scenario")"
  fi
  if [[ -n "$scenario_b" && "$scenario_b" != /* ]]; then
    scenario_b="$(cd -- "$(dirname -- "$scenario_b")" && pwd)/$(basename -- "$scenario_b")"
  fi
  if [[ -z "$output_dir" ]]; then
    output_dir="$COMPARISON_DIR/results/$(date +%Y%m%d-%H%M%S)-sim"
  fi
  mkdir -p "$output_dir"

  local cmp_report="$output_dir/confronto.txt"
  local html_report="$output_dir/confronto.html"

  activate_conda_env "$CONDA_ENV_NAME"

  local cmp_args=(
    --sim-vs-sim
    --scenario "$scenario"
    --arrivals "$arrivals"
    --seed "$eval_seed"
    --mode-a "$mode_a"
    --mode-b "$mode_b"
    --html "$html_report"
    --title "Confronto Simulazioni Serverledge"
  )
  if [[ -n "$scenario_b" ]]; then
    cmp_args+=(--scenario-b "$scenario_b")
  fi
  if [[ -n "$label_a" ]]; then
    cmp_args+=(--label-a "$label_a")
  fi
  if [[ -n "$label_b" ]]; then
    cmp_args+=(--label-b "$label_b")
  fi

  echo "=== Confronto tra due simulazioni (${mode_a} vs ${mode_b}) ==="
  echo "Scenario:   $scenario"
  echo "Arrivi:     $arrivals"
  echo "Output dir: $output_dir"
  echo ""

  (cd -- "$ROOT_DIR" && PYTHONPATH="$ROOT_DIR:$VALIDATION_DIR" python "$VALIDATION_DIR/compare.py" "${cmp_args[@]}") | tee "$cmp_report"

  echo ""
  echo "Risultati salvati in: $output_dir"
  echo "Report HTML:          $html_report"
  if [[ "$auto_open" -eq 1 ]]; then
    open_html_report "$html_report"
  fi
}

cmd_up() {
  local local_etcd=0
  local do_build=1
  while [[ $# -gt 0 ]]; do
    case "$1" in
      --local-etcd) local_etcd=1; shift ;;
      --no-build) do_build=0; shift ;;
      *) echo "Opzione sconosciuta: $1" >&2; exit 2 ;;
    esac
  done
  remove_managed_workers
  if [[ "$local_etcd" -eq 1 ]]; then
    run_compose 1 up -d --wait etcd
  fi
  if [[ "$do_build" -eq 1 ]]; then
    run_compose "$local_etcd" up -d --build --wait
  else
    run_compose "$local_etcd" up -d --wait
  fi
}

cmd_down() {
  remove_managed_workers
  (cd -- "$COMPARISON_DIR" && docker compose --profile local-etcd down)
}

cmd_benchmark() {
  local scenario="$DEFAULT_SCENARIO"
  local modes="Hold,Threshold,PPO"
  local seeds="10"
  local base_seed="99000"
  local arrivals="3200"
  local output_dir=""
  local auto_open=1

  while [[ $# -gt 0 ]]; do
    case "$1" in
      --scenario) scenario="$2"; shift 2 ;;
      --modes) modes="$2"; shift 2 ;;
      --seeds) seeds="$2"; shift 2 ;;
      --base-seed) base_seed="$2"; shift 2 ;;
      --arrivals) arrivals="$2"; shift 2 ;;
      --output-dir) output_dir="$2"; shift 2 ;;
      --no-open) auto_open=0; shift ;;
      -e|--env) CONDA_ENV_NAME="$2"; shift 2 ;;
      -h|--help) usage; exit 0 ;;
      *) echo "Opzione sconosciuta per 'benchmark': $1" >&2; exit 2 ;;
    esac
  done

  if [[ "$scenario" != /* ]]; then
    scenario="$(cd -- "$(dirname -- "$scenario")" && pwd)/$(basename -- "$scenario")"
  fi
  if [[ -z "$output_dir" ]]; then
    output_dir="$COMPARISON_DIR/results/$(date +%Y%m%d-%H%M%S)-benchmark"
  fi
  mkdir -p "$output_dir"

  activate_conda_env "$CONDA_ENV_NAME"
  (cd -- "$ROOT_DIR" && python "$COMPARISON_DIR/benchmark.py" \
    --scenario "$scenario" \
    --modes "$modes" \
    --seeds "$seeds" \
    --base-seed "$base_seed" \
    --arrivals "$arrivals" \
    --output-dir "$output_dir")

  if [[ "$auto_open" -eq 1 && -f "$output_dir/benchmark.html" ]]; then
    open_html_report "$output_dir/benchmark.html"
  fi
}

SUBCOMMAND="${1:-run}"
if [[ "$SUBCOMMAND" == -* ]]; then
  case "$SUBCOMMAND" in
    -h|--help) usage; exit 0 ;;
    *) SUBCOMMAND="run" ;;
  esac
else
  shift || true
fi

case "$SUBCOMMAND" in
  run) cmd_run "$@" ;;
  sim) cmd_sim "$@" ;;
  benchmark) cmd_benchmark "$@" ;;
  up) cmd_up "$@" ;;
  down) cmd_down "$@" ;;
  register) (cd -- "$COMPARISON_DIR" && bash register-functions.sh "$@") ;;
  simulator)
    activate_conda_env "$CONDA_ENV_NAME"
    if [[ $# -eq 0 || "$1" == -* ]]; then
      (cd -- "$ROOT_DIR" && python -m simulator "$DEFAULT_SCENARIO" "$@")
    else
      (cd -- "$ROOT_DIR" && python -m simulator "$@")
    fi
    ;;
  replay)
    activate_conda_env "$CONDA_ENV_NAME"
    (cd -- "$ROOT_DIR" && PYTHONPATH="$ROOT_DIR:$VALIDATION_DIR" python "$VALIDATION_DIR/replay.py" --scenario "$DEFAULT_SCENARIO" "$@")
    ;;
  compare)
    activate_conda_env "$CONDA_ENV_NAME"
    (cd -- "$ROOT_DIR" && PYTHONPATH="$ROOT_DIR:$VALIDATION_DIR" python "$VALIDATION_DIR/compare.py" --scenario "$DEFAULT_SCENARIO" "$@")
    ;;
  -h|--help|help) usage ;;
  *) echo "Sottocomando sconosciuto: $SUBCOMMAND" >&2; usage >&2; exit 2 ;;
esac
