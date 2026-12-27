# airig MCP server

`airig mcp` runs a read-only MCP server over stdio. An agent can ask it what this machine
can run, why a model fits, and what an install would do. It never installs anything.

## Add it to Claude Code

```sh
claude mcp add airig -- airig mcp
```

The server starts when the agent asks for it. You can also start it yourself with
`airig mcp --accept-disclaimer` for a one-off test.

## Accept the disclaimer first

The server works only after you accept `DISCLAIMER.md`. Run `airig` once in a terminal and accept
it there. The acceptance is stored in `~/.config/airig/ack`. Without it, every tool returns an
error that says how to accept.

## Tools

All four tools are read-only. Each returns JSON.

- `detect_hardware` returns the detected rig. RAM bandwidth is not measured unless you pass
  `probe: true`.
- `list_runnable` returns the models this rig can run, best first (schema `airig-list/1`). Filters:
  `output_kind`, `min_tps`, `mode`, `max_vram_gb`, `search` and `limit` (default 20). Each entry has
  an `id`.
- `explain_entry` takes an `id`. It returns the mode reason, the VRAM breakdown, the speed basis,
  tier and interval, the sources and the alternatives.
- `plan_install` takes an `id`. It returns the install plan (schema `airig-plan/1`): each step with
  its exact command, URL, size and sha256, or `not pinned yet` when the catalog has no hash.

## Safety

- The server only reads. It does not download, write files, start services or run commands.
- `plan_install` returns the plan as data. Your agent can run the steps, and your host's
  permission prompts apply to each command.
- `airig mcp --allow-install` is reserved. This version prints "not available yet" and exits.
- The list tools never measure memory, so they answer quickly.
- stdout carries only protocol messages. Notes go to stderr.
