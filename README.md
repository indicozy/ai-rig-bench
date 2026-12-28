# airig

airig shows which AI models your PC can run and how fast they will run. It reads your GPUs, RAM and CPU, then lists the models from its catalog, best first. Each speed comes with a range that says how sure airig is. airig does not run a model to get the number.

The screen below uses demo data.

```text
╭ airig ─────────────────────────────────────────────────────────────────────────────────────────────        demo data ╮
│GPU0 RTX 5060 Ti 16G  VRAM ░░░░░░░░░░ -/16 GB  PWR ████████░░ 150/180 W  PCIe 4.0 x8   display                        │
│GPU1 RTX 5060 Ti 16G  VRAM ░░░░░░░░░░ -/16 GB  PWR  180 W  PCIe 4.0 x4                                                │
│CPU Intel Core i7-12700K · 64 GB DDR4-2933 x3 (2 ch) ~47 GB/s                                                         │
│! 3 limits on this rig: GPU power 150/180 W · CPU turbo off · CPU governor powersave                         r details│
│Linux   driver 580   engines: Ollama, llama.cpp                                                                       │
╰──────────────────────────────────────────────────────────────────────────────────────────────────────────────────────╯
╭ Models ────────────────────────────────────────────────────────────╮╭ Qwen3 8B · Q4_K_M · 5.0 GB ────────────────────╮
│19 models · sort rank · filter all                                  ││       demo data                                │
│    Model▼                   Quant  tok/s            Ctx   Mode     ││Model     Qwen3 8B                              │
│> ● Qwen3 8B                 Q4_K_M     62 (55-68)   16k   1 GPU    ││Quant     Q4_K_M   8.2 B params                 │
│  ● Qwen3 14B                Q5_K_M     33 (29-37)   16k   1 GPU    ││File      5.0 GB                                │
│  ◐ Qwen3 30B-A3B            Q4_K_M    ~58           16k   2 GPUs   ││                                                │
│  ◐ Qwen3 30B-A3B            Q3_K_M    ~64           16k   2 GPUs   ││Speed                                           │
│  ◐ Qwen3 30B-A3B            Q5_K_M    ~49           16k   2 GPUs   ││Measured 62 tok/s                               │
│  ◐ Qwen3 32B                Q4_K_M    ~17           8k    2 GPUs   ││median of 11 runs on 7 machine(s) with this     │
│  ● Gemma 3 4B               Q8_0       96 (90-101)  32k   1 GPU    ││card; half of them 55-68                        │
│  ● Gemma 3 12B              Q4_K_M     46 (40-52)   16k   1 GPU    ││55 ├───────────────●────────────┤ 68            │
│  ◐ Gemma 3 27B              Q4_K_M    ~21           8k    2 GPUs   ││the low end includes an estimated adjustment for│
│  ● Llama 3.1 8B             Q4_K_M     64 (58-70)   16k   1 GPU    ││your rig (below)                                │
│  ◐ Llama 3.3 70B            Q4_K_M   ~4.1           4k    GPU+RAM  ││faster than you can read                        │
│  ◐ Mistral Small 3.2 24B    Q4_K_M    ~27           8k    2 GPUs   ││                                                │
│  ● gpt-oss-20b              MXFP4     118 (109-124) 32k   1 GPU    ││Adjusted for your rig                           │
│  ◐ gpt-oss-120b             MXFP4     ~14           8k    GPU+RAM  ││• GPU power limit 150 W of 180 W: range widened │
│  ● DeepSeek-R1 Distill Qwe… Q4_K_M     39 (34-44)   16k   1 GPU    ││down 15%                                        │
│  ● Qwen2.5 Coder 14B        Q4_K_M     40 (35-45)   16k   1 GPU    ││estimated adjustment · one card model, capped   │
│  ● Phi-4 14B                Q4_K_M     38 (34-42)   8k    1 GPU    ││and clock-limited runs lost 8-18% decode, 33-39%│
│  ● Llama 3.2 3B             Q8_0      110 (101-118) 32k   1 GPU    ││prompt reading                                  │
│  ● Llama 3.2 1B             Q8_0      200 (190-210) 8k    1 GPU    ││(docs/seed/2026-12-16-power-150w-vs-180w.md)    │
│                                                                    ││                                                │
│                                                                    ││Fit at the recommended context                  │
│                                                                    ││█ weights  ▓ KV  ▒ overhead  ░ free             │
│                                                                    ││GPU0  [████████████▓▓▓▓▒▒░░░░░░░░░░░░░░░░░░░░░░]│
│                                                                    ││7.1 / 16.0 GB used, 8.9 free (weights 4.9, KV   │
╰────────────────────────────────────────────────────────────────────╯╰────────────────────────────────────────────────╯
 j/k move  enter open  tab pane  / search  s sort  f filter  i install  p prompt  r rig  ? help  q quit
```

## Install

airig 0.1 needs 64-bit Linux (x86_64) and an NVIDIA card with its driver. On other PCs the list stays empty. The [website](https://ai-rig-bench.indicozy.dev) covers AMD and Intel cards.

The source code already supports AMD Radeon cards through Vulkan, and 0.2 will include it. No one has tested it on a real AMD card yet. Built-in AMD graphics and Intel cards are not supported.

Download `airig-v0.1.0-x86_64-linux.tar.gz` and `SHA256SUMS` from the [releases page](https://github.com/indicozy/ai-rig-bench/releases), then run:

```sh
sha256sum -c SHA256SUMS
tar -xzf airig-v0.1.0-x86_64-linux.tar.gz
./airig
```

GitHub Actions builds the file from the tagged source. To check that, run `gh attestation verify airig-v0.1.0-x86_64-linux.tar.gz --repo indicozy/ai-rig-bench`.

To build airig yourself, install a recent Rust toolchain and run this in the repository:

```sh
cargo run --release -p airig
```

This opens the list of models for your rig. Press `?` for the keys. Press `q` to quit.

To get the same list as JSON:

```sh
airig list --json
```

## Commands

| Command | What it does |
|---|---|
| `airig` | Open the TUI: the model list, the detail pane and the rig panel. |
| `airig list --json` | Print the model list as JSON (schema `airig-list/1`). |
| `airig detect` | Detect this machine and print the rig. Add `--json` for JSON. |
| `airig probe` | Measure RAM bandwidth (about 2 seconds) and print it. Add `--json` for JSON. |
| `airig mcp` | Serve read-only MCP tools on stdio, for agents such as Claude Code. |

`airig install <id>` and `airig uninstall <id>` install and remove a model. Both show the steps and ask y/N first.

## How to read a range

Each speed is in tokens per second (tok/s) and has three parts:

1. The first number is the estimate, for example `62 tok/s`.
2. The range in brackets is where similar runs landed, for example `(55-68)`.
3. The text under the number says how the range was made.

A plain number with `~` (for example `~45`) is a rough guess. It has no range.

Full wording and the confidence dots are in [docs/guide.md](docs/guide.md).

## What airig reads from your PC

Detection only reads. It changes nothing on your PC.

- GPU model, VRAM, power limit and clocks. For NVIDIA cards it reads `nvidia-smi` queries. For AMD cards it reads files under `/sys/class/drm`, without the clocks.
- PCIe link width.
- RAM size, speed and channels. It reads DIMM info from `/run/udev/data/+dmi:id` and sysfs.
- CPU model, turbo state and governor. It reads sysfs.

airig needs no root. It loads nothing on the GPU. It does not run a model.

If airig gets your AMD card wrong, run `airig detect --raw` and send us the output. It prints the hardware values as text and sends nothing. It leaves out serial numbers, the PC name and user names.

## Documentation

- [docs/guide.md](docs/guide.md): screens, keys, confidence dots, range wording and rig adjustments.
- [docs/install.md](docs/install.md): how an install works.
- [docs/mcp.md](docs/mcp.md): the read-only MCP server.
- [DISCLAIMER.md](DISCLAIMER.md): what the numbers are and are not.
- [Speeds and estimates for 662 graphics cards](https://ai-rig-bench.indicozy.dev): the same data as web pages.

## Licence

The code is [MIT](LICENSE). The speed data in `catalog/pack-v1.1.json` is [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Most of it comes from results that people posted in the [llama.cpp discussions](https://github.com/ggml-org/llama.cpp/discussions).
