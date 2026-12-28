# airig user guide

This guide covers the screens, the keys, and how to read the speed numbers. For a short overview, see the [README](../README.md).

## Screens

`airig` opens a terminal screen with three parts:

- List pane: The models, best first. Each row shows the model, the quant, the speed, the context length and the mode (for example `1 GPU` or `GPU+RAM`).
- Detail pane: The selected model. It shows the speed with its range, the file size, the memory fit, and any rig adjustments.
- Rig panel: Your GPUs, RAM and CPU. It also lists the limits that airig found on this machine.

The top line of the list pane shows the sort and the filter. The footer shows the keys.

## Keys

| Key | Action |
|---|---|
| `j` / `k` | Move down / up |
| `g` / `G` | Go to the top / bottom |
| `enter` | Open the selected model |
| `/` | Search. `esc` clears the search. |
| `s` | Cycle the sort: rank, speed, size, context, model |
| `S` | Reverse the sort |
| `f` | Cycle the filter: all, 1 GPU, 2 GPUs, GPU+RAM, CPU, fast (20 tok/s or more), installed |
| `i` | Install the selected model |
| `u` | Uninstall the selected model |
| `p` | Show the prompt for the selected model |
| `tab` | Switch focus between panes |
| `r` | Open the rig details overlay |
| `?` | Open the help overlay |
| `q` | Quit |

## Confidence dots

Each row starts with a dot. The dot shows how much airig knows about that speed.

| Dot | Colour | Meaning |
|---|---|---|
| ● | green | Measured. |
| ● | accent | Near. |
| ◐ | yellow | Rough. Treat the number as a guide. |
| ○ | dim | Unknown. |

## How the speed is worded

The detail pane states how each speed was made. Each speed has one of these kinds.

| Kind | Example wording | When it is used |
|---|---|---|
| Spread | `Measured 62 tok/s · median of N runs on M machines; half of them 55-68` | Runs of this model on this card exist. Half of those runs fall in the range. |
| Checked | `Likely 46 tok/s · 8 of 10 similar runs land between 31 and 62 · from N runs` | The range was tested against runs it did not use. |
| Typical | `Likely 46 tok/s · half of similar runs land between 34 and 62 · from N runs` | The case has no checked 80% range. About half of held-out runs fall inside this range. |
| Own | `scaled to N measurements on this card model` | We or other people ran this model on this card model. airig scales from those runs. |
| Guess | `Rough guess ~45 tok/s` | No runs back the number. There is no range. |

### How well the checked ranges hold

The checked ranges were tested on held-out runs. The table shows how often the true speed fell inside the range.

| Case | Share inside the range | Runs |
|---|---|---|
| Dense model, card seen in the data | 79.6% | 1,821 |
| Longer context, pooled | 79.7% | 1,843 (22 depth rows, all inside) |
| MoE model, card seen in the data | 80.2% | 116 |
| Dense model, card not seen in the data | 78.9% | 1,816 |
| MoE model, card not seen in the data | 59% | 116 (no checked range shown) |

Two-card setups have 19 runs. They get no checked range.

Full method and numbers: [docs/model/intervals-report.md](model/intervals-report.md).

## Rig adjustments

airig checks your rig for limits that slow a model down. When a limit applies, airig changes the range and tags the change `estimated adjustment`.

| Found on your rig | What airig does | Why and limits |
|---|---|---|
| GPU power limit below the card default, or an active clock limit | Lowers the low end of the range by 15% (times 0.85). The estimate does not change. | We tested one card model. Capped and clock-limited runs lost 8-18% of decode speed and 33-39% of prompt reading speed ([evidence](seed/2026-12-16-power-150w-vs-180w.md)). |
| RAM speed and channels from DIMM info | Uses them for offload and CPU bandwidth. | If channels are unknown, airig assumes 2. |
| CPU turbo off, or CPU governor on powersave | Lowers the low end of the offload range by 15% (times 0.85). | No measured runs back the 15% for CPU limits yet. |
| PCIe link at x4 or narrower | Shows the link. Does not change the range. | It slows the model load, not the speed after the load. |
| Memory clock | Shows the clock. Does not change the range. | The catalog has no reference clocks yet. |

airig reads these facts without root. It loads nothing on the GPU.

## FAQ

### Why is my speed lower than the estimate?

Check these causes in this order:

1. GPU power limit: A card with a lower power limit than its default runs slower. Look at the rig panel.
2. Clock limit: An active clock limit caps the card's speed.
3. Display card: A GPU that drives your display uses some VRAM and GPU time for the desktop.
4. Background load: Other programs that use the GPU or CPU slow the run.
5. Other engine: The same model runs at different speeds on Ollama and llama.cpp.

Stop other GPU work and run again. If the speed is still lower, compare it with the detail pane.

### Why is there no range?

airig shows no range in these cases:

- Guess: No runs back the number. airig shows `Rough guess` with a `~` number.
- MoE model on a card not seen in the data: The range was not accurate enough to show.
- Two-card setups: There are too few runs (19) to make a checked range.

### Where do the numbers come from?

The report for the current pack is [docs/model/intervals-report.md](model/intervals-report.md). The first pack is described in [docs/model/v1-report.md](model/v1-report.md).

## More

- [docs/install.md](install.md): how an install works.
- [docs/mcp.md](mcp.md): the read-only MCP server.
- [DISCLAIMER.md](../DISCLAIMER.md): what the numbers are and are not.
