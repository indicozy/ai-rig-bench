# Silent vs default power mode, 2026-12-16

Both RTX 5060 Ti loaded at the same time, llama.cpp b13335, Q4_K_M, flash attention on. Script:
`tools/seed/power_draw.sh`. Prefill is a 4,096-token prompt, decode is 256 tokens with no context. Power and
clock are means over samples with at least 90% GPU use.

- `silent` (new, powermode a9aea19): 150 W limit, clocks capped at 2,050 MHz.
- `default`: 165 W limit, clocks free. The factory limit is 180 W, which was not measured.

| Model | Test | GPU | silent tok/s | default tok/s | Change | silent W | default W | silent MHz | default MHz |
|---|---|---|---|---|---|---|---|---|---|
| Qwen3-8B | prefill | 0 | 2,791.3 | 3,631.6 | -23.1% | 87 | 166 | 2,040 | 2,716 |
| Qwen3-8B | prefill | 1 | 2,825.0 | 3,673.7 | -23.1% | 81 | 158 | 2,032 | 2,726 |
| Qwen3-8B | decode | 0 | 79.6 | 82.2 | -3.2% | 101 | 165 | 2,032 | 2,835 |
| Qwen3-8B | decode | 1 | 80.5 | 83.4 | -3.5% | 95 | 159 | 2,026 | 2,827 |
| Qwen3-14B | prefill | 0 | 1,515.4 | 1,931.5 | -21.5% | 92 | 165 | 2,040 | 2,690 |
| Qwen3-14B | prefill | 1 | 1,520.3 | 1,964.1 | -22.6% | 84 | 157 | 2,040 | 2,718 |
| Qwen3-14B | decode | 0 | 43.8 | 45.9 | -4.6% | 99 | 164 | 2,033 | 2,831 |
| Qwen3-14B | decode | 1 | 44.3 | 46.4 | -4.5% | 94 | 159 | 2,026 | 2,833 |

To estimate `default` speed from a `silent` result on one card: multiply prefill by about 1.29 and decode by
about 1.04. This was measured with llama.cpp on dense models only. Two-card splits and runs with experts in RAM
are not covered: `silent` also limits the CPU (65/90 W, no turbo), so those can lose more.

These factors do not apply to the seed runs of 2026-12-15. Those used the old `silent` caps (1,800 MHz on GPU 0,
1,600 MHz on GPU 1); see `2026-12-16-power-150w-vs-180w.md`.
