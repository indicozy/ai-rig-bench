"""Approved GitHub-issue rows: loader filters, reason counts, raw-row shape, missing file."""

import json

from airig_model.issue_rows import OLLAMA_MODELS, load_issue_rows, CATALOG_MODELS, _catalog

GIB = 2 ** 30


def _row(**kw):
    base = {"repo": "ollama/ollama", "number": 9701, "url": "https://github.com/ollama/ollama/issues/9701",
            "engine": "ollama", "model": "Gemma3:4B", "quant_or_precision": "Q4", "gpu_name": "Nvidia RTX 5090",
            "gpu_count": 1, "mode": "gpu_only", "metric": "decode", "tps": 130.0, "gpu": "nvidia-rtx-5090-32gb",
            "drafted": None, "review": "approved"}
    base.update(kw)
    return base


def _write(tmp_path, rows):
    p = tmp_path / "reviewed.jsonl"
    p.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    return p


def test_missing_file_gives_no_rows(tmp_path):
    rows, counts = load_issue_rows(tmp_path / "absent.jsonl")
    assert rows == []
    assert counts.total() == 0


def test_filters_and_reasons(tmp_path):
    rows = [
        _row(),                                              # accepted
        _row(review="rejected"),                             # not approved
        _row(mode="partial_offload"),                        # not gpu_only
        _row(gpu_count=2),                                   # not single GPU
        _row(drafted=True),                                  # drafted
        _row(quant_or_precision=None, model="Qwen2.5:7B"),   # no quant
        _row(model="Gemma2:9B"),                             # no catalog model
        _row(engine="llama.cpp", quant_or_precision="Q4_K"), # quant not mapped
    ]
    out, counts = load_issue_rows(_write(tmp_path, rows), CATALOG_MODELS)
    assert len(out) == 1
    assert counts["accepted"] == 1
    assert counts["not_approved"] == 1
    assert counts["not_gpu_only_single"] == 2
    assert counts["drafted"] == 1
    assert counts["no_quant"] == 1
    assert counts["no_catalog_model"] == 1
    assert counts["quant_unmapped"] == 1


def test_accepted_row_shape_and_size(tmp_path):
    out, _ = load_issue_rows(_write(tmp_path, [_row()]), CATALOG_MODELS)
    r = out[0]
    hf_id, model_str = OLLAMA_MODELS["Gemma3:4B"]
    cat = _catalog()[hf_id]
    assert r["model"] == f"{model_str} Q4_K_M"
    assert r["engine"] == "ollama"
    assert r["issue"] is True
    assert r["comment_id"] == "ISSUE-ollama/ollama#9701"
    assert r["test_kind"] == "tg" and r["depth"] is None
    assert r["hardware_mentions"] == ["Nvidia RTX 5090"]
    assert abs(r["size_gib"] - cat["gguf"]["quants"]["Q4_K_M"]["bytes"] / GIB) < 1e-9
    assert r["params_b"] == cat["params_b"]
