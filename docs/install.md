# Install a model

`airig` can install a model from its list. The install downloads the model file, checks it, and
sets up what the model needs to run. Nothing is installed until you say yes.

## Install

Find the id of a model with `airig list`. Then run:

```
airig install <id>
```

`airig` prints the plan first. The plan lists each step, the disk space needed, and the paths
that `uninstall` would remove. Then it asks `Install? [y/N]`. Only `y` or `yes` starts the install.

In the list screen, press Enter on a model, then `y` to install. The same plan is shown first.

Options:

- `--start` runs the plan's start command after the install. Only plans that have one do this.
  Then it waits up to 120 s for `http://127.0.0.1:<port>/health` to return 200, and prints
  `service is up on http://127.0.0.1:<port>`. On timeout it fails and points to
  `journalctl --user -u airig-<id>`.
- `--yes` skips the prompt. It does not work for plans that download an engine. Run those in a
  terminal and answer `y`.

Without a terminal, `airig install` stops without installing. Pass `--yes` to install with no
prompt, if the plan allows it.

While the install runs, one line shows the step, the bytes done, and the speed. If a step fails,
the message names the step and the reason. Files that were already downloaded and verified are
kept and not downloaded again.

## Where files go

- Model files, engines and the install record go under `$XDG_DATA_HOME/airig`. If `XDG_DATA_HOME`
  is not set, this is `~/.local/share/airig`.
- The install record for each model is `manifests/<id>.json` in that folder. It lists every path
  that the install wrote.
- A systemd user unit, when the plan has one, goes to `~/.config/systemd/user/airig-<id>.service`.
- The llama.cpp folder is `engines/llama.cpp-<tag>-<backend>`, e.g. `llama.cpp-b12887-cuda13.5`,
  `llama.cpp-b12887-vulkan` or `llama.cpp-b12887-cpu`. A different build never reuses an old one.

## GPU selection

A `one_gpu` unit runs on one card. For CUDA it sets `CUDA_DEVICE_ORDER=PCI_BUS_ID` and
`CUDA_VISIBLE_DEVICES=<n>`. For Vulkan it sets `GGML_VK_VISIBLE_DEVICES=<n>`. It also passes
`--split-mode none --main-gpu 0`. `<n>` is the card index in the rig's GPU list. An entry does not
name a card, so `<n>` is the card with the most free VRAM (total minus used); ties go to the lowest
index. `layer_split` units keep all cards visible and split the layers across them.
- The Ollama model name, when the plan has one, is `airig-<id>`.

## Uninstall

```
airig uninstall <id>
```

`airig` lists the paths from the install record and asks `[y/N]`. Only `y` removes them. It removes
only the paths in the record. It then prints what it removed.

Uninstall does not remove the Ollama model or a running service. The plan shows those as
manual steps, such as `ollama rm airig-<id>`.

## Safety rules

- Every download is checked against a pinned size and SHA-256 hash before it is used.
- Downloads come only from hosts on the allow list.
- All steps are checked before the first file is written. A bad plan writes nothing.
- A file is written only under the install folder, or under the paths the plan names.
- Symlinks in the install path are refused.
- Commands in a plan run with an argument list, never through a shell.
- The first run needs the disclaimer. Read `DISCLAIMER.md`, then accept it in `airig`.
