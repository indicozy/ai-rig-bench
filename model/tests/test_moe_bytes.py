"""active_share from GGUF header bytes (catalog moe_bytes): dense + expert * k/n over the quant's file bytes."""
from airig_model.arch import _arch_from_catalog, active_share

GIB = 2 ** 30


def _moe_entry(**over):
    m = {
        "hf_id": "x/moe", "family": "gpt_oss", "params_b": 20.0, "num_hidden_layers": 24, "hidden_size": 2880,
        "num_experts": 32, "num_experts_per_tok": 4, "intermediate_size": 2880,
        "gguf": {"repo": "x/moe-GGUF", "quants": {"Q4_K_M": {"file": "m.gguf", "bytes": 11_000_000_000}}},
        "moe_bytes": {"quant": "Q4_K_M", "dense_bytes": 1_000_000_000, "expert_bytes": 10_000_000_000},
    }
    m.update(over)
    return m


def test_header_share_is_dense_plus_routed_experts():
    arch = _arch_from_catalog(_moe_entry())
    assert arch["moe_bytes"]["file_bytes"] == 11_000_000_000
    # (1e9 + 1e10 * 4/32) / 11e9
    assert abs(active_share(arch) - 2.25e9 / 11e9) < 1e-12


def test_missing_moe_bytes_falls_back_to_expert_shape():
    arch = _arch_from_catalog(_moe_entry(moe_bytes=None))
    assert arch["moe_bytes"] is None
    assert 0.15 < active_share(arch) < 0.25  # gpt-oss-20b shape: ~0.2 of the parameters


def test_missing_k_falls_back_to_old_share():
    arch = _arch_from_catalog(_moe_entry(num_experts_per_tok=None, active_params_b=3.0, params_b=30.0))
    assert abs(active_share(arch) - 0.1) < 1e-12


def test_dense_unchanged():
    arch = _arch_from_catalog({"hf_id": "x/dense", "family": "qwen3", "params_b": 8.0, "num_experts": None})
    assert active_share(arch) == 1.0
