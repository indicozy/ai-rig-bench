#!/bin/bash
# Dense models (Qwen3.5-9B on one card, Qwen3.8-27B on two): run each group as soon as its model file has arrived.
HERE="$(cd "$(dirname "$0")" && pwd)"; D=$HOME/ai-models/airig-dense
step() { # step MODEL REGEX: wait for MODEL.done (or .fail), then run the tests that need it
    until [ -f "$D/$1.done" ]; do sleep 10; done
    [ "$(cat "$D/$1.done")" = 0 ] || { echo "$1: download failed"; return; }
    "$HERE/prose_run.sh" "$2" "$1"
}
step 9b-gguf   '^(llamacpp|ik-llama|ollama|mistralrs|fastllm)-9b'
step 9b-exl3   '^exllamav3-9b'
step 9b-nvfp4  '^vllm-9b'
step 9b-basalt '^basalt-9b'
step 9b-awq    '^sglang-9b'
step 27b-capy  '^capy-27b'
step 27b-nvfp4 '^vllm-27b'
step 27b-gguf  '^(llamacpp|ik-llama|ollama|mistralrs|fastllm)-27b'
step 27b-basalt '^basalt-27b'
step 27b-exl3  '^exllamav3-27b'
step 27b-awq   '^sglang-27b'
echo 0 > "$D/tests.done"
