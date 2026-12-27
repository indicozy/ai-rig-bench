from airig_model.extract_llm import SCHEMA, build_messages, gate, norm
from airig_model.gpu_match import Matcher, load_catalog

MATCHER = Matcher(load_catalog())
SOURCE = "Results on my box:\n   Widget Zeta 9000   with  12 GB\nbuild: abc"


def _llm(gpus, cpu=None):
    return {"gpus": gpus, "cpu": cpu, "ram_gb": None, "os": None, "driver": None, "notes": None}


def test_norm_collapses_whitespace():
    assert norm("  a \r\n b\t c ") == "a b c"


def test_evidence_must_be_substring_after_whitespace_normalisation():
    llm = _llm([{"name": "RTX 3090", "count": None, "evidence": "Widget   Zeta\n9000"}])
    res = gate(llm, SOURCE, MATCHER, {1})
    assert res["items"][0]["evidence_ok"] is True
    bad = _llm([{"name": "RTX 3090", "count": None, "evidence": "Widget Zeta 9001"}])
    res = gate(bad, SOURCE, MATCHER, {1})
    assert res["items"][0]["evidence_ok"] is False
    assert res["status"] == "evidence_fail"
    assert res["gpu"] is None


def test_alias_resolves_to_catalog_slug():
    llm = _llm([{"name": "GeForce RTX 3090", "count": 1, "evidence": "Widget Zeta 9000"}])
    res = gate(llm, SOURCE, MATCHER, {1})
    assert res["status"] == "ok"
    assert res["gpu"] == "nvidia-rtx-3090-24gb"


def test_unknown_name_is_unresolved_alias():
    llm = _llm([{"name": "Widget Zeta 9000", "count": 1, "evidence": "Widget   Zeta 9000"}])
    res = gate(llm, SOURCE, MATCHER, {1})
    assert res["status"] == "unresolved_alias"
    assert res["gpu"] is None


def test_count_must_agree_with_row_device_count():
    llm = _llm([{"name": "RTX 3090", "count": 2, "evidence": "Widget Zeta 9000"}])
    assert gate(llm, SOURCE, MATCHER, {1})["status"] == "ambiguous"
    assert gate(llm, SOURCE, MATCHER, {2})["status"] == "ok"
    # rows without a device list cannot disagree
    assert gate(llm, SOURCE, MATCHER, {None})["status"] == "ok"


def test_several_gpus_mixed_or_ambiguous():
    gpus = [
        {"name": "RTX 3090", "count": 1, "evidence": "Widget Zeta 9000"},
        {"name": "RTX 4090", "count": 1, "evidence": "with  12 GB"},
    ]
    assert gate(_llm(gpus), SOURCE, MATCHER, {2})["status"] == "mixed"
    res = gate(_llm(gpus), SOURCE, MATCHER, {1})
    assert res["status"] == "ambiguous"
    assert res["gpu"] is None


def test_no_gpu_stated():
    assert gate(_llm([]), SOURCE, MATCHER, {1})["status"] == "no_gpu"


def test_prompt_carries_rows_and_parent_and_no_think():
    rows = [{"backend": "Vulkan", "dev": "Vulkan1", "n_devices": 1}]
    msgs = build_messages("BODY TEXT", "PARENT TEXT", rows)
    user = msgs[1]["content"]
    assert user.startswith("/no_think")
    assert "backend=Vulkan dev=Vulkan1 n_devices=1" in user
    assert "PARENT TEXT" in user and "BODY TEXT" in user
    assert build_messages("BODY TEXT", None, rows)[1]["content"].count("PARENT POST") == 0


def test_schema_requires_all_fields():
    assert set(SCHEMA["required"]) == {"gpus", "cpu", "ram_gb", "os", "driver", "notes"}
