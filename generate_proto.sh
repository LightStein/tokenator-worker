#!/usr/bin/env bash
# Generate Python gRPC stubs from proto files.
# Run from the worker project root: ./generate_proto.sh

set -euo pipefail

PROTO_DIR="../../architect/proto"
OUT_DIR="src/worker/proto"

python -m grpc_tools.protoc \
    -I"${PROTO_DIR}" \
    --python_out="${OUT_DIR}" \
    --pyi_out="${OUT_DIR}" \
    --grpc_python_out="${OUT_DIR}" \
    "${PROTO_DIR}/coordinator.proto" \
    "${PROTO_DIR}/inference.proto"

# Fix imports in generated files (grpc_tools generates absolute imports)
sed -i 's/^import coordinator_pb2/from worker.proto import coordinator_pb2/' "${OUT_DIR}/coordinator_pb2_grpc.py"
sed -i 's/^import inference_pb2/from worker.proto import inference_pb2/' "${OUT_DIR}/inference_pb2_grpc.py"

echo "Proto stubs generated in ${OUT_DIR}"
