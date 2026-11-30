#!/usr/bin/env bash
set -euo pipefail

# Generates Python gRPC/Protobuf stubs for scaler/grpc/v1/ from scaling.proto.
# Requires grpcio-tools in the active Python environment.

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
SIM_ROOT="$(cd -- "$SCRIPT_DIR/.." && pwd)"

PROTO_FILE="${PROTO_FILE:-$SIM_ROOT/../serverledge-infrascaler/proto/infrascaler/v1/scaling.proto}"
PROTO_DIR="$(dirname -- "$PROTO_FILE")"
PY_OUT_DIR="$SIM_ROOT/scaler/grpc/v1"

PYTHON_BIN="${PYTHON_BIN:-/opt/conda/miniforge3/envs/serverledge-simulator/bin/python}"
if [[ ! -x "$PYTHON_BIN" ]]; then
  PYTHON_BIN="$(command -v python3 || command -v python)"
fi

mkdir -p "$PY_OUT_DIR"

echo "Generating Python stubs from $PROTO_FILE -> $PY_OUT_DIR"
"$PYTHON_BIN" -m grpc_tools.protoc \
  -I "$PROTO_DIR" \
  --python_out="$PY_OUT_DIR" \
  --grpc_python_out="$PY_OUT_DIR" \
  "$PROTO_FILE"

# Fix relative import in generated scaling_pb2_grpc.py so it works as a package module.
sed -i 's/^import scaling_pb2 as scaling__pb2$/from . import scaling_pb2 as scaling__pb2/' "$PY_OUT_DIR/scaling_pb2_grpc.py"

echo "Done."
