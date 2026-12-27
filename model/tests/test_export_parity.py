import json

from airig_model.export_parity import OUT, build_text
from airig_model.resolve import canon_gpu


def test_export_is_deterministic():
    assert build_text() == build_text()


def test_committed_parity_file_is_current():
    assert OUT.read_text(encoding="utf-8") == build_text(), "run: uv run python -m airig_model.export_parity"


def test_parity_shape_and_coverage():
    data = json.loads(OUT.read_text(encoding="utf-8"))
    assert set(data) == {"pack", "cases"}
    assert len(data["cases"]) >= 20
    tiers = {c["expected"]["tier"] if c["expected"] else None for c in data["cases"]}
    assert tiers == {"measured", "estimated", None}
    for c in data["cases"]:
        e = c["expected"]
        if e is not None:
            assert e["low"] <= e["tps"] <= e["high"]


def test_canonical_nvidia_smi_name():
    assert canon_gpu("NVIDIA GeForce RTX 5060 Ti") == "RTX 5060 Ti"
