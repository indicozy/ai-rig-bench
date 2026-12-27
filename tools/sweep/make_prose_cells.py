#!/usr/bin/env python3
"""Write cells-prose.yaml: the normal-text sweep, every engine with drafting off and, where it can, on.

Run: uv run --with pyyaml python tools/sweep/make_prose_cells.py
"""
from pathlib import Path

import yaml

E = "/mnt/ai_models/airig-engines"
S = "/home/user/ai-models/airig-sweep"
CAPY = "/mnt/ai_models/llm-bench/engines/capy-flash/build/apps/ninfer-serve"
BASALT = f"{E}/basalt-0.8.0/basalt-v0.8.0-linux-x64/bin/basalt"
BASALT_PY = f"{E}/basalt-0.8.0/venv/bin/python"
LLAMA = f"{E}/llama.cpp-b13335/llama-b13335"
cells = []


def cell(cid, engine, version, model, fmt, config, launch, ready="/health", off="", on=None, **kw):
    """One cell per drafting state. off / on: flags added to the launch for each."""
    single = config == "single"
    for state, flags in (("off", off), ("on", on)):
        if flags is None:
            continue
        c = {"id": f"{cid}-draft-{state}", "engine": engine, "engine_version": version, "model_label": model,
             "format": fmt, "config": config, "launch": f"{launch} {flags} --host 127.0.0.1 --port {{port}}",
             "ready_url": f"http://127.0.0.1:{{port}}{ready}", "api_model_name": model, "startup_timeout_s": 900,
             "enabled": True, "prefix_cache": "on", "workload": "prose", "drafting": state}
        if not single:
            c.update(exclusive=True, cuda_visible="0" if config == "expert-offload" else "0,1")
        cells.append({**c, **kw})


def llama(cid, model, fmt, config, args, mtp=True):
    cell(f"llamacpp-{cid}", "llama.cpp", "b13335", model, fmt, config,
         f"{LLAMA}/llama-server {args} -ngl 99 -fa on -c 17408 -np 1 --no-webui",
         on="--spec-type draft-mtp --spec-draft-n-max 3" if mtp else None, env={"LD_LIBRARY_PATH": LLAMA})


# ---- Qwen4-35B-A3B ----
Q4 = "qwen4-35b-a3b"
pack = "/home/user/ai-models/qwen4/jesdga-2026-12-08/Qwen4-35B-A3B-NVFP4.basalt"
for name, config, gpu in (("offload", "expert-offload", "--gpu 0"), ("split", "layer-split", "--gpu 0,1 --gpu-mode split")):
    cell(f"basalt-qwen4-nvfp4-{name}", "Basalt", "0.8.0", Q4, "basalt-nvfp4", config,
         f"{BASALT} serve {pack} --python {BASALT_PY} --max-context 17408 {gpu} --alias {Q4}",
         ready="/v1/models", off="--spec 0", on="")
cell("capy-qwen4-nvfp4-tp2", "capy-flash", "v0.17.5 (80ec3603)", Q4, "capy-nvfp4-a16", "tp2",
     f"{CAPY} /mnt/ai_models/llm-bench/models/capy-flash/Qwen4-35B-A3B-NVFP4-capy-flash/"
     f"qwen4_35b_a3b_nvfp4_a16_vision.ninfer --profile 35b-a3b --model-id {Q4}", off="--spec off", on="")
Q4_FILES = {
    "q4km": ("q4_k_m", f"-m {S}/unsloth__Qwen4-35B-A3B-GGUF/UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf"),
    "mxfp4": ("mxfp4", f"-m {S}/FreedomAISVR__Qwen4-35B-A3B-MTP-MXFP4-MOE-GGUF/qwen4-35b-a3b-mxfp4_moe.gguf"),
    "nvfp4": ("nvfp4", f"-m {S}/noctem-alveare__Qwen4-35B-A3B-NVFP4-GGUF/Qwen4-35B-A3B-NVFP4.gguf "
                       f"--ple {S}/noctem-alveare__Qwen4-35B-A3B-NVFP4-GGUF/ple-Qwen4-35B-A3B-NVFP4.gguf --lazy-mode on"),
}
for key, (fmt, files) in Q4_FILES.items():
    llama(f"qwen4-{key}-split", Q4, fmt, "layer-split", f"{files} -sm layer")
    llama(f"qwen4-{key}-offload", Q4, fmt, "expert-offload", f"{files} --n-cpu-moe 24")

# ---- Dense: Qwen3.5-9B on one card, Qwen3.8-27B on two ----
D, A = "/home/user/ai-models/airig-dense", "/mnt/ai_models/airig-dense"
IK = f"{E}/ik_llama.cpp-fdbc11b4/build/bin"
WRAP = "/home/user/Documents/projects/proga/ai-rig-bench/tools/sweep/wrappers/ollama_serve.sh"
GCC = f"{E}/gcc14/bin"
SGL_ENV = {"HF_HOME": f"{E}/hf", "SGLANG_DISABLE_CUDNN_CHECK": "1", "CC": f"{GCC}/gcc", "CXX": f"{GCC}/g++",
           "CUDAHOSTCXX": f"{GCC}/g++", "NVCC_APPEND_FLAGS": f"-allow-unsupported-compiler -ccbin {GCC}/g++"}
for model, short, two in (("qwen3.5-9b", "9b", False), ("qwen3.8-27b", "27b", True)):
    config = "tp2" if two else "single"
    gguf = f"{D}/{short}-gguf/" + ("Qwen3.8-27B-UD-Q4_K_M.gguf" if two else "Qwen3.5-9B-Q4_K_M.gguf")
    split = "layer-split" if two else "single"
    llama(short, model, "q4_k_m", split, f"-m {gguf}" + (" -sm layer" if two else ""), mtp=False)
    if two:  # the 27B's drafting layer is a separate file
        cell(f"llamacpp-{short}-mtp", "llama.cpp", "b13335", model, "q4_k_m", split,
             f"{LLAMA}/llama-server -m {gguf} -md {D}/27b-gguf/MTP/mtp-Qwen3.8-27B-Q4_0.gguf -ngl 99 -sm layer -fa on "
             "-c 17408 -np 1 --no-webui --spec-type draft-mtp --spec-draft-n-max 3", off=None, on="",
             env={"LD_LIBRARY_PATH": LLAMA})
    cell(f"ik-llama-{short}", "ik_llama.cpp", "fdbc11b4", model, "q4_k_m", config,
         f"{IK}/llama-server -m {gguf} -ngl 99 -fa on -c 17408 -np 1" + (" -sm graph" if two else ""),
         ready="/v1/models", env={"LD_LIBRARY_PATH": IK})
    # the Ollama wrapper takes its port as an argument; the extra flags cell() adds are ignored
    cell(f"ollama-{short}", "Ollama", "v0.40.22", model, "q4_k_m", split, f"{WRAP} {{port}} {gguf} {model}",
         ready=f"/v1/models/{model}")
    cell(f"mistralrs-{short}", "mistral.rs", "v0.9.5", model, "q4_k_m", split,
         f"{E}/mistralrs-0.9.5/bin/mistralrs serve --format gguf -f {gguf} --max-seqs 1 --paged-attn off",
         ready="/v1/models", env={"HF_HUB_OFFLINE": "1"})
    cell(f"vllm-{short}", "vLLM", "0.35.0", model, "nvfp4", config,
         f"{E}/vllm/bin/vllm serve {D}/{short}-nvfp4 --served-model-name {model} --max-model-len 17408 --max-num-seqs 1 "
         "--gpu-memory-utilization 0.90 --no-enable-prefix-caching --limit-mm-per-prompt '{\"image\":0,\"video\":0}'"
         + (" --tensor-parallel-size 2" if two else ""),
         on="""--speculative-config '{"method":"mtp","num_speculative_tokens":3}'""", env={"VLLM_USE_FLASHINFER_SAMPLER": "0"})
    cell(f"sglang-{short}", "SGLang", "1.0.0", model, "awq", config,
         f"env PATH={GCC}:$PATH {E}/sglang/bin/python -m sglang.launch_server --model-path {A}/{short}-awq "
         f"--served-model-name {model} --context-length 17408 --mem-fraction-static 0.85 --disable-radix-cache "
         "--max-running-requests 1 --cuda-graph-max-bs-decode 1 --disable-prefill-cuda-graph" + (" --tp 2" if two else ""),
         on=f"--mem-fraction-static {0.95 if two else 0.93} --speculative-algorithm NEXTN --speculative-num-steps 3 --speculative-eagle-topk 1 --speculative-num-draft-tokens 4",
         env=SGL_ENV)
    argv = ["ftllm", "server", gguf, *(["--tp", "2"] if two else ["--device", "cuda"]), "--max_batch", "1",
            "--max_context_length", "17408", "--model_name", model]
    cell(f"fastllm-{short}", "FastLLM", "1.9.2", model, "q4_k_m", config,
         f"env PYTHONPATH={E}/ftllm-pkg {E}/ftllm-venv/bin/python -c "
         f'"import sys; sys.argv={argv}+sys.argv[1:]; from ftllm.cli import main; main()"', ready="/v1/models")
    hf = "Qwen/Qwen3.8-27B" if two else "Qwen/Qwen3.5-9B"
    row = f"{E}/logs/sweep/exl3-{short}.jsonl"
    cells.append({"id": f"exllamav3-{short}-draft-off", "engine": "ExLlamaV3", "engine_version": "1.7.4", "model_label": model,
                  "format": "exl3", "config": config, "cuda_visible": "0,1" if two else "0", "exclusive": True,
                  "bench_cmd": f"{E}/exllamav3/bin/python tools/seed/run_exl3.py --models {hf} --configs "
                               f"{'split' if two else 'gpu0'} --depths 0,4096,16384 --out {row} && cat {row}",
                  "ready_url": "http://127.0.0.1:{port}/health", "api_model_name": model, "enabled": True,
                  "workload": "filler", "drafting": "off"})
cell("basalt-27b", "Basalt", "0.8.0", "qwen3.8-27b", "basalt-nvfp4", "layer-split",
     f"{BASALT} serve {D}/27b-basalt/Qwen3.8-27B-QUASAR-NVFP4.basalt --python {BASALT_PY} --max-context 17408 "
     "--gpu 0,1 --gpu-mode split --alias qwen3.8-27b", ready="/v1/models", off="--spec 0", on="")
cell("basalt-9b", "Basalt", "0.8.0 + 4096-wide patch", "qwen3.5-9b", "basalt-nvfp4", "single",
     f"{E}/basalt-9b/src/bin/basalt serve {D}/9b-basalt/Qwen3.5-9B-NVFP4.basalt --python {BASALT_PY} --max-context 17408 "
     "--gpu 0 --alias qwen3.5-9b", ready="/v1/models", off="--spec 0", on="")
cell("capy-27b", "capy-flash", "v0.17.5 (80ec3603)", "qwen3.8-27b", "capy-nvfp4", "tp2",
     f"{CAPY} {D}/27b-capy/qwen3_8_27b_quasar_nvfp4_dflash2.ninfer --profile 27b --max-context 17408 "
     "--model-id qwen3.8-27b --no-vision --chat-template "
     "/mnt/ai_models/llm-bench/engines/capy-flash/tools/chat_templates/qwen3_8.jinja", off="--spec off", on="--spec dflash2 --draft-tokens 7 --lm-head-draft")

out = Path(__file__).with_name("cells-prose.yaml")
out.write_text("# Generated by make_prose_cells.py: edit that file, not this one.\n"
               + yaml.safe_dump({"cells": cells}, sort_keys=False, width=1000))
print(out, len(cells), "cells")
