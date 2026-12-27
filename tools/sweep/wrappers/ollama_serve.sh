#!/usr/bin/env bash
# Ollama lane wrapper for tools/sweep/cells.yaml: usage `ollama_serve.sh PORT GGUF MODEL_NAME`.
# Starts `ollama serve` on 127.0.0.1:PORT, imports the GGUF as MODEL_NAME with a one-line Modelfile
# (no root, models under /mnt/ai_models/airig-engines/ollama-models), then keeps serving in the foreground
# so the harness can kill the process group when the cell ends.
set -euo pipefail
PORT="$1"; GGUF="$2"; NAME="$3"
OLLAMA=/mnt/ai_models/airig-engines/ollama-v0.40.22/bin/ollama
WORK=/mnt/ai_models/airig-engines/logs/sweep-ollama
export OLLAMA_HOST="127.0.0.1:${PORT}"
export OLLAMA_MODELS=/mnt/ai_models/airig-engines/ollama-models
# Context must hold the 16,384-token depth: the default is smaller and truncates the prompt silently.
export OLLAMA_CONTEXT_LENGTH=17408 OLLAMA_NUM_PARALLEL=1
# CUDA only: Vulkan ignores CUDA_VISIBLE_DEVICES, so a pinned lane would load on the other card.
export OLLAMA_VULKAN=0 GGML_VK_VISIBLE_DEVICES=-1
mkdir -p "$OLLAMA_MODELS" "$WORK"
"$OLLAMA" serve &
SERVER_PID=$!
trap 'kill $SERVER_PID 2>/dev/null || true' EXIT
for _ in $(seq 1 60); do
  curl -sf "http://127.0.0.1:${PORT}/api/tags" >/dev/null 2>&1 && break
  sleep 1
done
printf 'FROM %s\n' "$GGUF" > "$WORK/Modelfile.${NAME}.${PORT}"
"$OLLAMA" create "$NAME" -f "$WORK/Modelfile.${NAME}.${PORT}"
wait "$SERVER_PID"
