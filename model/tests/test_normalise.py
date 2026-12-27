from airig_model.normalise import normalise_model, normalise_quant


def test_mostly_prefix_is_dropped():
    a = normalise_model("llama 7B Q4_0")
    b = normalise_model("llama 7B mostly Q4_0")
    assert a == b
    assert (a.model_id, a.quant, a.size) == ("llama-7b", "Q4_0", "7b")


def test_k_quant_bucket_names():
    m = normalise_model("qwen35moe 35B.A3B Q5_K - Medium")
    assert (m.model_id, m.quant) == ("qwen35moe-35b-a3b", "Q5_K_M")
    assert normalise_model("qwen35 27B Q4_K - Small").quant == "Q4_K_S"


def test_iq_and_bpw_suffix():
    m = normalise_model("deci 70B IQ4_XS - 4.25 bpw")
    assert (m.model_id, m.quant) == ("deci-70b", "IQ4_XS")


def test_mxfp4_moe():
    m = normalise_model("gpt-oss 120B MXFP4 MoE")
    assert (m.model_id, m.quant) == ("gpt-oss-120b", "MXFP4")


def test_unknown_size_is_kept_as_unknown():
    m = normalise_model("nemotron_h ?B Q4_K - Medium")
    assert m.size is None
    assert (m.model_id, m.quant) == ("nemotron_h-unknown", "Q4_K_M")


def test_missing_model_string():
    m = normalise_model(None)
    assert m.model_id is None and m.quant is None


def test_unknown_quant():
    assert normalise_quant("llama 7B") is None


def test_fractional_size():
    assert normalise_model("phi 1.5B Q8_0").model_id == "phi-1p5b"
