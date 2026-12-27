"""LLM extraction of the GPU / hardware of llama.cpp benchmark comments whose rows are `unresolved_gpu`.

For each comment (plus its parent post, when one is in the raw dump) a local llama-server (OpenAI-style
`/v1/chat/completions`, Qwen3 with `/no_think`) returns JSON constrained by `SCHEMA`. Mechanical gates then
decide what may be used:

- evidence: every evidence string must occur verbatim in the source text (whitespace-normalised);
- alias: a GPU name must resolve through catalog/gpus.json aliases (gpu_match.Matcher, resolve.canon_gpu);
- ambiguity: a single GPU must agree with the rows' device counts; several distinct GPUs are `mixed` when
  their counts add up to the rows' device count, otherwise `ambiguous`.

Output: one JSON line per comment in data/parsed/llm-hw.jsonl (see `main`).
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import re
import time
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path

from airig_model.gpu_match import CATALOG, Matcher, load_catalog, mention_vendor
from airig_model.resolve import BACKEND_VENDOR, api_from_row, device_count, match_catalog

REPO = Path(__file__).resolve().parents[2]
RAW_DIR = REPO / "data" / "raw" / "github"
PARSED = REPO / "data" / "parsed" / "llamacpp.jsonl"
RESOLVED = REPO / "data" / "pack" / "resolved-rows.csv"
OUT = REPO / "data" / "parsed" / "llm-hw.jsonl"
REPORT = REPO / "docs" / "model" / "llm-extract-report.md"

PROMPT_VERSION = "hw-v1"
SERVER = "http://127.0.0.1:8091"
MODEL_ID = "Qwen3-30B-A3B-Q4_K_M"
MAX_BODY = 24000  # characters; longer comments are cut (flagged in the output)
MAX_PARENT = 6000

SCHEMA = {
    "type": "object",
    "properties": {
        "gpus": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "name": {"type": "string"},
                    "count": {"type": ["integer", "null"]},
                    "evidence": {"type": "string"},
                },
                "required": ["name", "count", "evidence"],
            },
        },
        "cpu": {
            "type": ["object", "null"],
            "properties": {"name": {"type": "string"}, "evidence": {"type": "string"}},
            "required": ["name", "evidence"],
        },
        "ram_gb": {"type": ["number", "null"]},
        "os": {"type": ["string", "null"]},
        "driver": {"type": ["string", "null"]},
        "notes": {"type": ["string", "null"]},
    },
    "required": ["gpus", "cpu", "ram_gb", "os", "driver", "notes"],
}

SYSTEM = (
    "You extract the hardware of a llama.cpp benchmark post. Reply only with JSON. "
    "gpus: every GPU the benchmark ran on, with name exactly as written in the text, count = how many "
    "of that GPU were used (null if not stated), and evidence = a short VERBATIM quote copied from the text "
    "that names it. cpu: the CPU with its verbatim evidence quote. ram_gb, os, driver: the value stated, "
    "else null. notes: anything else important, else null. Never guess: if the text does not state a "
    "value, use null or an empty gpus list. Do not use GPUs of other machines mentioned in passing."
)


def norm(text: str) -> str:
    return re.sub(r"\s+", " ", text or "").strip()


def build_messages(body: str, parent: str | None, rows: list[dict]) -> list[dict]:
    row_lines = "\n".join(
        f"- backend={r.get('backend')} dev={r.get('dev')} n_devices={r.get('n_devices')}" for r in rows
    )
    parent_part = f"PARENT POST:\n<<<\n{parent}\n>>>\n\n" if parent else ""
    user = (
        "/no_think\n"
        f"Benchmark rows of this comment (device fields from the llama-bench table):\n{row_lines}\n\n"
        f"{parent_part}COMMENT:\n<<<\n{body}\n>>>\n\n"
        "Return the JSON object."
    )
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]


def call_llm(messages: list[dict], timeout: float = 600, schema: dict | None = None,
             max_tokens: int = 1024) -> dict:
    payload = {
        "messages": messages,
        "temperature": 0,
        "max_tokens": max_tokens,
        "response_format": {
            "type": "json_schema",
            "json_schema": {"name": "hw", "schema": schema or SCHEMA, "strict": True},
        },
    }
    req = urllib.request.Request(
        f"{SERVER}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def gate_gpu_name(name: str, matcher: Matcher, api_vendor: str | None = None) -> str | None:
    """Catalog canonical_id for a GPU name, or None (-> unresolved_alias). Name normalisation and the
    bare-number rule live in resolve.match_catalog, shared with the rule path."""
    entry = match_catalog(name, matcher, api_vendor)
    return entry["canonical_id"] if entry else None


def gate(llm: dict, source: str, matcher: Matcher, row_ndev: set, api_vendor: str | None = None) -> dict:
    """Apply the evidence / alias / ambiguity gates to one LLM answer.

    `source` is the comment body plus the parent post. `row_ndev` is the set of the rows' n_devices
    (None when a row has no device list). `api_vendor` is the rows' backend vendor (lower case) or None.
    Returns per-item gate results and the comment status.
    """
    src = norm(source)
    items = []
    for g in llm.get("gpus") or []:
        ev = norm(g.get("evidence") or "")
        ev_ok = bool(ev) and ev in src
        slug = gate_gpu_name(g.get("name") or "", matcher, api_vendor) if ev_ok else None
        items.append({
            "name": g.get("name"),
            "count": g.get("count"),
            "evidence": g.get("evidence"),
            "evidence_ok": ev_ok,
            "alias_ok": slug is not None,
            "gpu": slug,
        })
    cpu = llm.get("cpu")
    cpu_ev_ok = bool(cpu) and bool(norm(cpu.get("evidence") or "")) and norm(cpu["evidence"]) in src

    valid = [i for i in items if i["evidence_ok"]]
    slugs = {i["gpu"] for i in valid if i["alias_ok"]}
    counts = {i["gpu"]: (i["count"] or 1) for i in valid if i["alias_ok"]}
    known_ndev = {n for n in row_ndev if n is not None}
    total = sum(counts.values())

    if not items:
        status, slug = "no_gpu", None
    elif not valid:
        status, slug = "evidence_fail", None
    elif any(not i["alias_ok"] for i in valid):
        status, slug = "unresolved_alias", None
    elif len(slugs) == 1:
        slug = next(iter(slugs))
        cnt = counts[slug]
        if known_ndev and cnt not in known_ndev:
            status = "ambiguous"
        else:
            status = "ok"
        if status != "ok":
            slug = None
    else:
        slug = None
        if known_ndev and total in known_ndev:
            status = "mixed"
        else:
            status = "ambiguous"
    return {
        "status": status,
        "gpu": slug,
        "items": items,
        "cpu_evidence_ok": cpu_ev_ok if cpu else None,
        "total_count": sum(counts.values()) if counts else None,
    }


def row_vendor(r: dict) -> str | None:
    """Lower-case vendor of the row's compute API (CUDA -> nvidia), or None."""
    api = api_from_row(r.get("backend"), r.get("dev"))
    v = BACKEND_VENDOR.get(api or "")
    return v.lower() if v else None


def comment_vendor(rows: list[dict]) -> str | None:
    """The one vendor all of a comment's rows agree on, else None."""
    vs = {r.get("vendor") for r in rows if r.get("vendor")}
    return vs.pop() if len(vs) == 1 else None


def load_inputs():
    """Unresolved comments: {comment_id: {rows, body, parent_id, url, parent_body}} from the raw dump."""
    unresolved_rows = defaultdict(int)
    with RESOLVED.open(encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            if r["drop_reason"] == "unresolved_gpu":
                unresolved_rows[r["comment_id"]] += 1
    rows = defaultdict(list)
    with PARSED.open(encoding="utf-8") as fh:
        for line in fh:
            r = json.loads(line)
            if r["comment_id"] in unresolved_rows:
                rows[r["comment_id"]].append({
                    "backend": r.get("backend"),
                    "dev": r.get("dev"),
                    "n_devices": device_count(r.get("dev")),
                    "vendor": row_vendor(r),
                })
    raw = {}
    for path in sorted(RAW_DIR.glob("*.jsonl")):
        with path.open(encoding="utf-8") as fh:
            for line in fh:
                d = json.loads(line)
                raw[d["id"]] = {"body": d.get("body") or "", "parent_id": d.get("parent_id"), "url": d.get("url")}
    out = {}
    for cid in sorted(unresolved_rows):
        rec = raw.get(cid)
        if rec is None:
            continue
        parent = raw.get(rec["parent_id"]) if rec["parent_id"] else None
        out[cid] = {
            "rows": rows[cid],
            "n_rows": unresolved_rows[cid],
            "body": rec["body"],
            "parent_body": parent["body"] if parent else None,
            "url": rec["url"],
        }
    return out


def run(limit: int | None, out_path: Path) -> Counter:
    matcher = Matcher(load_catalog(CATALOG))
    inputs = load_inputs()
    ids = sorted(inputs)
    if limit:
        ids = ids[:limit]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    stats = Counter()
    with out_path.open("w", encoding="utf-8") as fh:
        for cid in ids:
            rec = inputs[cid]
            body = rec["body"][:MAX_BODY]
            parent = (rec["parent_body"] or "")[:MAX_PARENT] or None
            messages = build_messages(body, parent, rec["rows"])
            t0 = time.time()
            try:
                resp = call_llm(messages)
                content = resp["choices"][0]["message"]["content"]
                llm = json.loads(content)
                gates = gate(llm, rec["body"] + "\n" + (rec["parent_body"] or ""), matcher,
                             {r["n_devices"] for r in rec["rows"]}, comment_vendor(rec["rows"]))
                err = None
            except Exception as exc:  # noqa: BLE001 - record and continue
                resp, content, llm, gates, err = {}, None, None, {"status": "llm_error", "gpu": None, "items": []}, repr(exc)
            out = {
                "comment_id": cid,
                "url": rec["url"],
                "model": MODEL_ID,
                "served_model": resp.get("model"),
                "prompt_version": PROMPT_VERSION,
                "truncated": len(rec["body"]) > MAX_BODY or len(rec["parent_body"] or "") > MAX_PARENT,
                "has_parent": rec["parent_body"] is not None,
                "n_rows": rec["n_rows"],
                "raw": content,
                "llm": llm,
                "gates": gates,
                "gpu": gates["gpu"],
                "status": gates["status"],
                "error": err,
                "seconds": round(time.time() - t0, 2),
            }
            stats[gates["status"]] += 1
            fh.write(json.dumps(out, ensure_ascii=False) + "\n")
            fh.flush()
    return stats


def regate(path: Path = OUT) -> Counter:
    """Re-run the gates on the stored LLM answers (no LLM call). Rewrites `path` in place."""
    matcher = Matcher(load_catalog(CATALOG))
    inputs = load_inputs()
    results = load_results(path)
    stats = Counter()
    with path.open("w", encoding="utf-8") as fh:
        for res in results:
            rec = inputs.get(res["comment_id"])
            if res.get("llm") is not None and rec is not None:
                gates = gate(res["llm"], rec["body"] + "\n" + (rec["parent_body"] or ""), matcher,
                             {r["n_devices"] for r in rec["rows"]}, comment_vendor(rec["rows"]))
                res.update({"gates": gates, "gpu": gates["gpu"], "status": gates["status"]})
            stats[res["status"]] += 1
            fh.write(json.dumps(res, ensure_ascii=False) + "\n")
    return stats


def load_results(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").split("\n") if line.strip()]


def recovered_rows(results: list[dict]) -> int:
    return sum(r["n_rows"] for r in results if r["status"] == "ok")


def write_report(results: list[dict], path: Path = REPORT) -> None:
    run_seconds = sum(r.get("seconds") or 0 for r in results)
    by_status = Counter(r["status"] for r in results)
    rng = random.Random(1)
    sample_ids = rng.sample(sorted(r["comment_id"] for r in results), min(30, len(results)))
    by_id = {r["comment_id"]: r for r in results}
    lines = [
        "# LLM hardware extraction for unresolved_gpu comments",
        "",
        f"Model: {MODEL_ID} (Q4_K_M, llama-server, temperature 0, json_schema, /no_think). "
        f"Prompt version: {PROMPT_VERSION}. Comments: {len(results)}. Run time: {run_seconds/60:.1f} min.",
        "",
        "Gates: evidence must be a verbatim (whitespace-normalised) substring of the comment or parent post; "
        "GPU names must resolve through catalog/gpus.json aliases; a single GPU must agree with the rows' "
        "device counts, several GPUs are `mixed` when their counts sum to a row device count, else `ambiguous`.",
        "",
        "## Status counts",
        "",
        "| status | comments |",
        "| --- | ---: |",
    ]
    for status, n in by_status.most_common():
        lines.append(f"| {status} | {n} |")
    alias_names = Counter(
        i["name"] for r in results for i in r["gates"].get("items", []) if i.get("evidence_ok") and not i.get("alias_ok")
    )
    lines += [
        "",
        f"Rows recovered (status ok, comment rows of `unresolved_gpu`): **{recovered_rows(results)}** "
        f"of {sum(r['n_rows'] for r in results)}.",
        "",
        "## Most frequent GPU names that failed the alias gate (catalog gaps or generic names)",
        "",
        "| name | mentions |",
        "| --- | ---: |",
    ]
    for name, n in alias_names.most_common(25):
        lines.append(f"| {name.replace('|', chr(92) + '|')} | {n} |")
    lines += [
        "",
        "## Sample for hand-checking (30 comments, seed 1)",
        "",
        "| comment_id | URL | evidence | resolved GPU |",
        "| --- | --- | --- | --- |",
    ]
    for cid in sample_ids:
        r = by_id[cid]
        ev = "; ".join(i["evidence"] or "" for i in r["gates"].get("items", []) if i.get("evidence_ok"))
        ev = ev.replace("|", "\\|").replace("\n", " ") or "(none)"
        gpu = r["gpu"] or f"({r['status']})"
        lines.append(f"| {cid} | {r['url']} | {ev} | {gpu} |")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--report-only", action="store_true")
    ap.add_argument("--regate", action="store_true", help="re-gate the stored answers, no LLM call")
    args = ap.parse_args(argv)
    if args.regate:
        stats = regate(args.out)
        print(dict(stats))
        write_report(load_results(args.out))
        return
    if not args.report_only:
        t0 = time.time()
        stats = run(args.limit, args.out)
        print(dict(stats))
        print(f"run_seconds={time.time() - t0:.0f}")
    if args.report_only or args.limit is None:
        results = load_results(args.out)
        write_report(results)


if __name__ == "__main__":
    main()
