"""MoE offload flag (partial CPU offload or file larger than VRAM) and split seed mentions."""
from airig_model.physics import offload_reason
from airig_model.seed import _mentions

ARCH = {"num_hidden_layers": 24}


def test_override_tensor_flags():
    r = {"ngl": 99, "extra": {"ot": ".[1-9][0-9].ffn.*_exps=CPU"}}
    assert offload_reason(r, True, ARCH, 24.0, 10.0) == "override_tensor"


def test_n_cpu_moe_flags():
    r = {"ngl": 99, "extra": {"n_cpu_moe": "4"}}
    assert offload_reason(r, True, ARCH, 24.0, 10.0) == "n_cpu_moe"


def test_ngl_below_layers_flags():
    assert offload_reason({"ngl": 10}, True, ARCH, 12.0, 5.0) == "ngl_below_layers"
    assert offload_reason({"ngl": 25}, True, ARCH, 24.0, 10.0) is None


def test_ngl_auto_not_flagged():
    assert offload_reason({"extra": {"ngl": "-1"}}, True, ARCH, 24.0, 10.0) is None


def test_file_over_vram_flags_and_units():
    # 24 GiB file on a 24 GB card: over VRAM. 10 GiB on 16 GB: fine.
    assert offload_reason({}, True, ARCH, 24.0, 24.0) == "file_over_vram"
    assert offload_reason({}, True, ARCH, 16.0, 10.0) is None
    assert offload_reason({}, True, ARCH, None, 100.0) is None


def test_dense_rows_never_flagged():
    assert offload_reason({"ngl": 10, "extra": {"ot": "x"}}, False, ARCH, 12.0, 50.0) is None


def test_split_gpu_info_becomes_per_device_mentions():
    assert _mentions("NVIDIA GeForce RTX 5060 Ti, NVIDIA GeForce RTX 5060 Ti") == ["NVIDIA GeForce RTX 5060 Ti"]
    assert _mentions("NVIDIA GeForce RTX 5060 Ti") == ["NVIDIA GeForce RTX 5060 Ti"]
