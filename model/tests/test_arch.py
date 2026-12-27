from airig_model.arch import (resolve_arch, load_archs, kv_bytes_per_token, active_share, family_of, ALIAS)

ARCHS = load_archs()


def test_llama7b_does_not_match_8b_within_tolerance():
    # catalog llama 8.03B is ~19% from the corpus 6.74B reference, so it must not resolve
    a = resolve_arch("llama 7B Q4_0", 6.74, [x for x in ARCHS if x["hf_id"] == "meta-llama/Llama-3.1-8B-Instruct"])
    assert a is None


def test_family_alias_and_params_match():
    a = resolve_arch("qwen35moe ?B Q8_0", 35.95, ARCHS)
    assert a is not None and a["family"] == "qwen3_5_moe"
    assert resolve_arch("gpt-oss ?B F16", None, ARCHS) is None  # no params -> unresolved


def test_unmapped_family_is_unresolved():
    assert family_of("muse-glimmer 3B") is None
    assert resolve_arch("muse-glimmer 3B", 3.0, ARCHS) is None


def test_dense_kv_matches_hand_value():
    a = [x for x in ARCHS if x["hf_id"] == "Qwen/Qwen3-8B"][0]
    # 36 layers * 4096 tokens * 2 * 8 kv heads * 128 dim * 2 bytes
    assert kv_bytes_per_token(a, 4096) == 36 * 4096 * 2 * 8 * 128 * 2


def test_sliding_window_caps_kv():
    a = [x for x in ARCHS if x["hf_id"] == "google/gemma-3-12b-it"][0]
    per = 2 * 8 * 256 * 2
    assert kv_bytes_per_token(a, 4096) == (8 * 4096 + 40 * 1024) * per
    assert kv_bytes_per_token(a, 16384) == (8 * 16384 + 40 * 1024) * per


def test_depth_zero_has_no_kv():
    a = [x for x in ARCHS if x["hf_id"] == "Qwen/Qwen3-8B"][0]
    assert kv_bytes_per_token(a, 0) == 0


def test_moe_active_share_from_expert_shape():
    a = {**[x for x in ARCHS if x["hf_id"] == "Qwen/Qwen3-30B-A3B"][0], "moe_bytes": None}  # expert-shape path
    assert abs(active_share(a) - 3.0 / 30.5) < 0.01


def test_dense_share_is_one_and_kv_unknown_without_head_dim():
    a = [x for x in ARCHS if x["hf_id"] == "Qwen/Qwen3-8B"][0]
    assert active_share(a) == 1.0
    g = dict(a, head_dim=None)
    assert kv_bytes_per_token(g, 4096) is None


def test_alias_targets_exist_in_catalog():
    fams = {x["family"] for x in ARCHS}
    assert set(ALIAS.values()) <= fams | {"llama"}
