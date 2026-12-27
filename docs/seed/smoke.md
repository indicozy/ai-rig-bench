# Seed smoke run: Qwen/Qwen3-8B Q4_K_M

- File: `Qwen3-8B-Q4_K_M.gguf` (5027784512 bytes)
- llama-bench: `/mnt/ai_models/llm-bench/engines/llama.cpp/build/bin/llama-bench`
- Build: `version: 1.0.0-dev (build 30, commit 969d733) | built with GNU 15.3.1 for Linux x86_64`
- Driver: 620.73.04
- Modes at run time: ai-resources `away`; powermode: mode:          silent; no_turbo:      1; max_perf_pct:  60; governor:      powersave (cpu0); epp:           power (cpu0); rapl PL1:      65 W; rapl PL2:      90 W; gpu 0:         limit 150 W, clock 270 MHz (max 3180); gpu 1:         limit 150 W, clock 210 MHz (max 3120);
- Flags: `-p 512 -n 128 -d <depth> -fa 1 -ngl 99 -r 3 -o jsonl`; configs via `CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES`, split adds `-sm layer`
- Peak VRAM = max nvidia-smi memory.used during the run minus the idle baseline measured just before it, for every GPU in the box (200 ms polling)

CUDA linkage (`ldd`):
```
libggml-cuda.so.1 => /mnt/ai_models/llm-bench/engines/llama.cpp/build/bin/libggml-cuda.so.1 (0x00007f1490400000)
libcuda.so.1 => /lib64/libcuda.so.1 (0x00007f148a200000)
libcudart.so.13 => /usr/local/cuda/targets/x86_64-linux/lib/libcudart.so.13 (0x00007f1489200000)
libcublas.so.13 => /usr/local/cuda/targets/x86_64-linux/lib/libcublas.so.13 (0x00007f1485c00000)
libcublasLt.so.13 => /usr/local/cuda/targets/x86_64-linux/lib/libcublasLt.so.13 (0x00007f1461600000)
```

| config | devices | depth | pp512 tok/s | tg128 tok/s | peak VRAM GPU0 (MB) | peak VRAM GPU1 (MB) | avg power GPU0/GPU1 (W) | PCIe during run | status |
|---|---|---|---|---|---|---|---|---|---|
| gpu0 | [0] | 0 | 2636.5 | 76.7 | 5020.0 | 0.0 | 62.09 / 4.54 | GPU0: gen2x8,gen4x8; GPU1: gen1x4,gen2x4 | ok |
| gpu0 | [0] | 4096 | 2222.6 | 67.0 | 5600.0 | 0.0 | 59.41 / 4.43 | GPU0: gen4x8; GPU1: gen1x4 | ok |
| gpu1 | [1] | 0 | 2326.9 | 67.6 | 0.0 | 5020.0 | 9.94 / 49.41 | GPU0: gen1x8,gen2x8,gen4x8; GPU1: gen1x4,gen4x4 | ok |
| gpu1 | [1] | 4096 | 1964.6 | 58.9 | 0.0 | 5600.0 | 7.72 / 49.49 | GPU0: gen1x8; GPU1: gen4x4 | ok |
| split | [0, 1] | 0 | 2439.9 | 70.8 | 2492.0 | 2904.0 | 30.76 / 29.39 | GPU0: gen1x8,gen4x8; GPU1: gen4x4 | ok |
| split | [0, 1] | 4096 | 2051.2 | 61.0 | 2812.0 | 3192.0 | 34.47 / 31.3 | GPU0: gen4x8; GPU1: gen4x4 | ok |

Raw rows: `data/seed/` JSONL; one row per llama-bench test (pp512, tg128) per config and depth.

## Run conditions (D20)

Each row carries `conditions`: per used GPU, `pre`/`post` nvidia-smi snapshots (clocks.sm, clocks.mem, clocks.max.sm, temperature.gpu, power.draw, power.limit, enforced.power.limit, pstate, clocks_throttle_reasons.active) taken around the llama-bench call, plus `max_temp_c`, `mean_sm_clock_mhz`, `max_sm_clock_mhz`, `mean_power_w` from a 1 s sampling loop during the run. Top level: `cpu_governor` and `loadavg_1m` at run start. Missing values are null. Summary tables show "W limit / max °C" when rows carry conditions. Check the collector without a benchmark: `python3 -I tools/seed/run_seed.py --dry-conditions`.
