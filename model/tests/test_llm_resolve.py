"""Phase 2 LLM hardware extraction: name normalisation, catalog matching and the llm ingest.
Synthetic strings only."""

import json

import pytest

from airig_model.gpu_match import Matcher, load_catalog
from airig_model.prepare import _llm_ok, prepare
from airig_model.resolve import is_generic, match_catalog, normalise_name

ENTRIES = load_catalog()
MATCHER = Matcher(ENTRIES)


@pytest.mark.parametrize("raw,expected", [
    ("Intel(R) Arc(TM) A770 Graphics (DG2) (Intel open-source Mesa driver)", "Arc A770"),
    ("AMD Radeon (TM) Pro VII (RADV VEGA20) (radv)", "Radeon Pro VII"),
    ("NVIDIA GeForce RTX 3090 [synthetic tag]", "GeForce RTX 3090"),
    ("GeForce RTX 4090 (16GB)", "GeForce RTX 4090 (16GB)"),
    ("  Foo   Bar  ", "Foo Bar"),
])
def test_normalise_name(raw, expected):
    assert normalise_name(raw) == expected


def test_normalise_name_drops_gfx_suffix():
    assert normalise_name("AMD Radeon Graphics, gfx1151 (0x1151)") == "Radeon"


@pytest.mark.parametrize("name", ["Radeon", "Radeon Graphics", "Intel Graphics", "Iris Xe", "GPU", ""])
def test_generic_names_are_generic(name):
    assert is_generic(name)


@pytest.mark.parametrize("name", ["GeForce RTX 3090", "Radeon VII", "Arc A770"])
def test_specific_names_are_not_generic(name):
    assert not is_generic(name)


def test_generic_name_never_matches_catalog():
    assert match_catalog("Radeon Graphics", MATCHER, "amd") is None
    assert match_catalog("Iris Xe Graphics", MATCHER, "intel") is None


def test_bare_number_matches_unique_card_with_agreeing_vendor():
    entry = match_catalog("3090", MATCHER, "nvidia")
    assert entry is not None and entry["canonical_id"] == "nvidia-rtx-3090-24gb"


def test_bare_number_rejected_when_backend_vendor_disagrees():
    assert match_catalog("3090", MATCHER, "amd") is None


def test_bare_number_without_backend_vendor_still_matches():
    entry = match_catalog("3090", MATCHER, None)
    assert entry is not None and entry["canonical_id"] == "nvidia-rtx-3090-24gb"


def test_3090_ti_resolves_to_ti_card_not_base():
    entry = match_catalog("3090 Ti", MATCHER, "nvidia")
    assert entry is not None and entry["canonical_id"] == "nvidia-rtx-3090-ti-24gb"


def test_full_name_3090_ti_resolves_to_ti_card():
    entry = match_catalog("GeForce RTX 3090 Ti", MATCHER, "nvidia")
    assert entry is not None and entry["canonical_id"] == "nvidia-rtx-3090-ti-24gb"


def test_radeon_pro_vii_alias_maps_to_vii_card():
    entry = match_catalog("Radeon Pro VII", MATCHER, "amd")
    assert entry is not None and entry["canonical_id"] == "amd-vii-16gb"


def _llm_line(comment_id, status, gpu=None, total_count=None, raw="x"):
    rec = {"comment_id": comment_id, "url": "https://example.invalid/c", "status": status, "gpu": gpu,
           "gates": {"status": status, "gpu": gpu, "items": [], "total_count": total_count},
           "raw": raw, "llm": {}, "error": None}
    return json.dumps(rec, ensure_ascii=False)


def _write_llm(path, lines):
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _row(comment_id):
    return {"comment_id": comment_id, "source_url": "https://example.invalid/c",
            "created_at": "2026-12-15T00:00:00Z", "test_kind": "tg", "tokens": 128, "depth": 0, "fa": 1,
            "tps_mean": 50.0, "size_gib": 4.5, "model": "Qwen3 8B Q4_K - Medium",
            "backend": "CUDA", "dev": None, "sm": None, "hardware_mentions": None}


def test_llm_ok_line_resolves_with_rule_llm(tmp_path):
    p = tmp_path / "llm-hw.jsonl"
    _write_llm(p, [_llm_line("C1", "ok", gpu="nvidia-rtx-3090-24gb", total_count=1)])
    df = prepare([_row("C1")], llm_ok=_llm_ok(str(p)))
    assert df.loc[0, "resolve_rule"] == "llm"
    assert df.loc[0, "gpu"] == "nvidia-rtx-3090-24gb"
    assert bool(df.loc[0, "usable"])


def test_non_ok_status_is_ignored(tmp_path):
    p = tmp_path / "llm-hw.jsonl"
    _write_llm(p, [_llm_line("C2", "ambiguous", gpu="nvidia-rtx-3090-24gb", total_count=1),
                   _llm_line("C3", "unresolved_alias", gpu="nvidia-rtx-3090-24gb", total_count=1)])
    assert _llm_ok(str(p)) == {}
    df = prepare([_row("C2")], llm_ok=_llm_ok(str(p)))
    assert df.loc[0, "drop_reason"] == "unresolved_gpu"


def test_truncated_llm_error_line_is_skipped(tmp_path):
    p = tmp_path / "llm-hw.jsonl"
    ok = _llm_line("C4", "ok", gpu="nvidia-rtx-3090-24gb", total_count=1)
    broken = '{"comment_id": "C5", "url": "https://example.invalid/c", "status": "llm_error", "raw": "{\\"cpu\\": {\\"name'
    _write_llm(p, [broken, ok])
    got = _llm_ok(str(p))
    assert set(got) == {"C4"}
    assert got["C4"] == {"gpu": "nvidia-rtx-3090-24gb", "count": 1}


def test_ok_line_count_comes_from_total_count(tmp_path):
    p = tmp_path / "llm-hw.jsonl"
    _write_llm(p, [_llm_line("C6", "ok", gpu="nvidia-rtx-3090-24gb", total_count=2)])
    assert _llm_ok(str(p))["C6"]["count"] == 2


def test_missing_ingest_file_gives_empty_map(tmp_path):
    assert _llm_ok(str(tmp_path / "absent.jsonl")) == {}
