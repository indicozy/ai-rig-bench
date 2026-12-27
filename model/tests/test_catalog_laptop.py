"""NVIDIA laptop catalog rule: a laptop row gets a "-laptop" id only when a desktop row shares its
base name; otherwise its existing id and bare aliases stay and it is tagged form "laptop"."""
import pytest

from airig_model.gpu_match import Matcher, load_catalog
from airig_model.resolve import match_catalog


@pytest.fixture(scope="module")
def matcher():
    return Matcher(load_catalog())


def _id(matcher, name, api_vendor="nvidia"):
    entry = match_catalog(name, matcher, api_vendor=api_vendor)
    assert entry is not None, name
    return entry["canonical_id"]


def test_desktop_rtx_3080_resolves_to_desktop_id(matcher):
    cid = _id(matcher, "NVIDIA GeForce RTX 3080")
    assert cid.startswith("nvidia-rtx-3080-")
    assert "laptop" not in cid


def test_rtx_4090_laptop_resolves_to_laptop_id(matcher):
    cid = _id(matcher, "NVIDIA GeForce RTX 4090 Laptop GPU")
    assert cid == "nvidia-rtx-4090-laptop-16gb"


def test_gtx_960m_keeps_its_existing_id(matcher):
    cid = _id(matcher, "GTX 960M")
    assert cid.startswith("nvidia-gtx-960m-")
    assert "laptop" not in cid


def test_rtx_pro_4000_blackwell_resolves(matcher):
    _id(matcher, "RTX PRO 4000 Blackwell")


def test_h100_pcie_resolves(matcher):
    _id(matcher, "NVIDIA H100 PCIe")


def test_rtx_5090_laptop_resolves_to_laptop_id(matcher):
    cid = _id(matcher, "NVIDIA GeForce RTX 5090 Laptop GPU")
    assert cid.startswith("nvidia-rtx-5090-laptop-")
