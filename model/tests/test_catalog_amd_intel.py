"""AMD/Intel catalog rows: real device strings (llama.cpp device logs) resolve to the expected ids,
and the model's matcher agrees with the tool's matcher and with resolve.match_catalog."""
import importlib.util

import pytest

from airig_model import gpu_match
from airig_model.gpu_match import Matcher, load_catalog, mention_vendor
from airig_model.resolve import match_catalog


@pytest.fixture(scope="module")
def matcher():
    return Matcher(load_catalog())


def _tool_module():
    spec = importlib.util.spec_from_file_location(
        "fetch_gpus", gpu_match.REPO / "tools" / "catalog" / "fetch_gpus.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.parametrize("name, api_vendor, expected", [
    ("AMD FirePro W8100", "amd", "amd-firepro-w8100-8gb"),
    ("Radeon RX 7600S", "amd", "amd-rx-7600s-8gb"),
    ("AMD Radeon Pro VII (RADV VEGA20) (radv)", "amd", "amd-vii-16gb"),
    ("Radeon 780M Graphics", "amd", "amd-radeon-780m"),
    ("Intel(R) Arc(TM) A370M Graphics (Intel Corporation)", "intel", "intel-arc-a370m-4gb"),
])
def test_real_strings_resolve_to_expected_id(matcher, name, api_vendor, expected):
    entry = match_catalog(name, matcher, api_vendor=api_vendor)
    assert entry is not None, name
    assert entry["canonical_id"] == expected


def test_generic_names_do_not_resolve(matcher):
    assert match_catalog("AMD Radeon Graphics", matcher, api_vendor="amd") is None
    assert match_catalog("Intel(R) Graphics", matcher, api_vendor="intel") is None


def test_model_matcher_agrees_with_tool_and_resolver_on_five_strings(matcher):
    tool = _tool_module().Matcher(load_catalog())
    model = matcher
    for s in ["Radeon RX 7600S", "Radeon RX 7600M XT", "Arc A370M", "Arc A550M", "RTX 4090 Laptop GPU"]:
        vendor = mention_vendor(s)
        ours = model.match(s, vendor=vendor)
        theirs = tool.match(s, vendor=_tool_module().mention_vendor(s))
        via_resolver = match_catalog(s, model, api_vendor=None)
        ids = {(x or {}).get("canonical_id") for x in (ours, theirs, via_resolver)}
        assert len(ids) == 1, (s, ids)
