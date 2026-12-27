from airig_model.extract_issue_rows import (
    SCHEMA, build_messages, gate_issue, gate_row, issue_text, trim, _snip,
    gpu_count_stated, quant_known,
)
from airig_model.gpu_match import Matcher, load_catalog

MATCHER = Matcher(load_catalog())
TEXT = (
    "Title: Slow decode on Qwen3\n"
    "Setup: GeForce RTX 3090, 1 GPU, ollama 0.12.3\n"
    "```\n"
    "eval count: 512 token(s)\n"
    "eval rate: 52.31 tokens/s\n"
    "```\n"
    "Context 4,096 tokens, batch 4.\n"
)


def _row(**kw):
    base = {
        "engine": "Ollama", "engine_version": "0.12.3", "model": "Qwen3-30B-A3B",
        "quant_or_precision": "Q4_K_M", "gpu_name": "GeForce RTX 3090", "gpu_count": 1,
        "metric": "decode", "tps_low": 52.31, "tps_high": 52.31, "range": False,
        "concurrency": 1, "mode": None, "context_or_input_len": None,
        "evidence": "eval rate: 52.31 tokens/s",
    }
    base.update(kw)
    return base


def test_trim_short_text_is_unchanged():
    assert trim("abc") == ("abc", False)


def test_trim_keeps_code_fence_lines_and_marks_cut():
    prose = "\n".join(f"prose line {i} " + "x" * 40 for i in range(200))
    fence = "```\neval rate: 52.31 tokens/s\n```"
    text = prose + "\n" + fence + "\n" + prose
    out, cut = trim(text, limit=2000)
    assert cut is True
    assert "eval rate: 52.31 tokens/s" in out
    assert "[...trimmed]" in out
    assert len(out) < len(text)


def test_trim_fence_only_overflow_is_hard_cut():
    text = "```\n" + "9" * 5000 + "\n```"
    out, cut = trim(text, limit=1000)
    assert cut is True and out.startswith("```")


def test_issue_text_labels_title_body_and_comments():
    rec = {"title": "T", "body": "B", "comments": [{"user": "u1", "body": "C1"}]}
    txt = issue_text(rec)
    assert txt.index("TITLE: T") < txt.index("BODY:") < txt.index("COMMENT 1 by u1")


def test_clean_row_is_ok():
    row = gate_row(_row(), TEXT, MATCHER)
    assert row["status"] == "ok", row
    assert row["gpu"] == "nvidia-rtx-3090-24gb"
    assert row["fails"] == []


def test_evidence_not_in_text_is_evidence_fail():
    row = gate_row(_row(evidence="eval rate: 99.99 tokens/s"), TEXT, MATCHER)
    assert row["status"] == "evidence_fail"
    assert "evidence_not_verbatim" in row["fails"]


def test_number_not_in_text_is_evidence_fail():
    row = gate_row(_row(tps_low=60.0, tps_high=60.0, evidence="eval rate: 52.31 tokens/s"), TEXT, MATCHER)
    assert row["status"] == "evidence_fail"
    assert "number_not_in_text:tps_low" in row["fails"]


def test_thousands_separator_counts_as_number_in_text():
    row = gate_row(_row(context_or_input_len=4096), TEXT, MATCHER)
    assert row["status"] == "ok", row


def test_integer_float_form_matches_text():
    row = gate_row(_row(tps_low=52.0, tps_high=52.0, evidence="eval rate: 52.31 tokens/s"),
                   "eval rate: 52 tokens/s", MATCHER)
    assert "number_not_in_text:tps_low" not in row["fails"]


def test_unknown_gpu_is_unresolved_gpu():
    row = gate_row(_row(gpu_name="Widget Zeta 9000"), TEXT.replace("RTX 3090", "Widget Zeta 9000"), MATCHER)
    assert row["status"] == "unresolved_gpu"
    assert row["gpu"] is None


def test_missing_gpu_count_is_incomplete():
    row = gate_row(_row(gpu_count=None), TEXT, MATCHER)
    assert row["status"] == "incomplete"
    assert row["missing"] == ["gpu_count"]


def test_missing_model_is_incomplete():
    row = gate_row(_row(model=None), TEXT, MATCHER)
    assert row["status"] == "incomplete"
    assert "model" in row["missing"]


def test_missing_quant_and_version_stay_ok_and_are_listed():
    row = gate_row(_row(quant_or_precision=None, engine_version=None), TEXT, MATCHER)
    assert row["status"] == "ok"
    assert {"quant_or_precision", "engine_version"} <= set(row["ok_missing_optional"])


def test_evidence_fail_takes_precedence_over_unresolved_gpu():
    row = gate_row(_row(gpu_name="Widget Zeta 9000", evidence="nope"), TEXT, MATCHER)
    assert row["status"] == "evidence_fail"


def test_gate_issue_handles_empty_rows():
    assert gate_issue({"rows": []}, TEXT, MATCHER) == []
    assert gate_issue({}, TEXT, MATCHER) == []


def test_schema_requires_every_row_key():
    item = SCHEMA["properties"]["rows"]["items"]
    assert set(item["required"]) == set(item["properties"])
    assert {"tps_low", "tps_high", "range", "concurrency", "mode"} <= set(item["properties"])
    assert "tps" not in item["properties"] and "batch_or_concurrency" not in item["properties"]
    assert item["properties"]["metric"]["enum"][:3] == ["decode", "prefill", "throughput"]


def test_messages_carry_the_no_think_flag_and_text():
    msgs = build_messages("eval rate: 1 tokens/s")
    assert msgs[1]["content"].startswith("/no_think")
    assert "eval rate: 1 tokens/s" in msgs[1]["content"]


def test_snip_is_at_most_80_chars_and_escapes_pipes():
    s = _snip("a|b " * 60)
    assert len(s) <= 80
    assert "\\|" in s


# --- one pass and one fail case per gate rule (synthetic text only) ---

RTX = "GeForce RTX 3090, 1 GPU"


def test_rule1_speed_unit_pass_when_unit_is_next_to_number():
    row = gate_row(_row(), TEXT, MATCHER)
    assert not [f for f in row["fails"] if f.startswith(("no_speed_unit", "tps_"))], row["fails"]


def test_rule1_ratio_after_number_is_rejected():
    text = f"{RTX}\nThe benchmark reported 1/1 successful requests"
    row = gate_row(_row(tps_low=1.0, tps_high=1.0, metric="decode", evidence="1/1 successful requests"),
                   text, MATCHER)
    assert row["status"] == "evidence_fail"
    assert any(f.startswith("tps_followed_by_ratio_or_percent") for f in row["fails"]), row["fails"]


def test_rule1_table_header_without_unit_is_rejected_and_with_unit_passes():
    table = "| configuration | throughput {unit} |\n|---|---|\n| 1 req | 77.0 |"
    ev = "| 1 req | 77.0 |"
    bad = gate_row(_row(tps_low=77.0, tps_high=77.0, metric="throughput", evidence=ev, gpu_count=1),
                   f"{RTX}\n" + table.format(unit=""), MATCHER)
    assert "no_speed_unit:77.0" in bad["fails"], bad["fails"]
    good = gate_row(_row(tps_low=77.0, tps_high=77.0, metric="throughput", evidence=ev, gpu_count=1),
                    f"{RTX}\n" + table.format(unit="(tok/s)"), MATCHER)
    assert not [f for f in good["fails"] if f.startswith(("no_speed_unit", "tps_"))], good["fails"]


def test_rule2_range_pass_is_one_row_with_midpoint():
    text = f"{RTX}: 200–300 tok/s"
    row = gate_row(_row(tps_low=200, tps_high=300, range=True, metric="throughput",
                        evidence="200–300 tok/s"), text, MATCHER)
    assert not [f for f in row["fails"] if f.startswith("range")], row["fails"]
    assert row["tps"] == 250.0


def test_rule2_range_fail_when_range_is_split_into_single_rows():
    text = f"{RTX}: 200–300 tok/s"
    row = gate_row(_row(tps_low=200, tps_high=200, range=False, metric="throughput",
                        evidence="200–300 tok/s"), text, MATCHER)
    assert "range_split" in row["fails"], row["fails"]


def test_rule2_range_true_without_both_ends_in_evidence_is_rejected():
    text = f"{RTX}, decode 200 tok/s and 300 tok/s"
    row = gate_row(_row(tps_low=200, tps_high=300, range=True, metric="decode",
                        evidence="decode 200 tok/s and 300 tok/s"), text, MATCHER)
    assert "range_not_in_evidence" in row["fails"], row["fails"]


def test_rule3_metric_pass_for_prompt_eval_as_prefill():
    text = f"{RTX}\nprompt eval rate: 800.5 tokens/s"
    row = gate_row(_row(tps_low=800.5, tps_high=800.5, metric="prefill",
                        evidence="prompt eval rate: 800.5 tokens/s"), text, MATCHER)
    assert not [f for f in row["fails"] if f.startswith("metric")], row["fails"]


def test_rule3_metric_fail_when_prompt_eval_is_labelled_decode():
    text = f"{RTX}\nprompt eval rate: 800.5 tokens/s"
    row = gate_row(_row(tps_low=800.5, tps_high=800.5, metric="decode",
                        evidence="prompt eval rate: 800.5 tokens/s"), text, MATCHER)
    assert "metric_mismatch:prefill" in row["fails"], row["fails"]


def test_rule4_concurrency_pass_when_streams_match():
    text = f"{RTX}\n4 streams, aggregate 210.4 tokens/s"
    row = gate_row(_row(tps_low=210.4, tps_high=210.4, concurrency=4, metric="throughput",
                        evidence="4 streams, aggregate 210.4 tokens/s"), text, MATCHER)
    assert not [f for f in row["fails"] if f.startswith("concurren")], row["fails"]


def test_rule4_concurrency_fail_when_streams_say_more_and_metric_is_decode():
    text = f"{RTX}\n4 streams, aggregate 210.4 tokens/s"
    row = gate_row(_row(tps_low=210.4, tps_high=210.4, concurrency=1, metric="decode",
                        evidence="4 streams, aggregate 210.4 tokens/s"), text, MATCHER)
    assert "concurrency_mismatch:4" in row["fails"], row["fails"]
    assert "concurrent_metric_not_throughput" in row["fails"], row["fails"]


def test_rule5_gpu_count_stated_in_text_is_detected():
    for phrase in ("2x3090", "dual 3090", "×2", "2 GPUs", "single GPU", "--tensor-parallel-size 2"):
        assert gpu_count_stated(f"Setup: {phrase}"), phrase
    assert not gpu_count_stated("Setup: GeForce RTX 3090, ollama 0.12.3")


def test_rule5_unstated_gpu_count_is_incomplete_not_evidence_fail():
    text = "Setup: GeForce RTX 3090, ollama 0.12.3\n```\neval rate: 52.31 tokens/s\n```"
    row = gate_row(_row(gpu_count=1), text, MATCHER)
    assert row["status"] == "incomplete", row
    assert row["missing"] == ["gpu_count"]
    assert row["fails"] == []
    assert row["gpu_count_unstated"] is True


def test_rule6_known_quant_is_kept():
    for q in ("Q4_K_M", "IQ4_XS", "4.0bpw", "FP8", "w4a16", "MXFP4", "_6.00bpw_"):
        assert quant_known(q), q


def test_rule6_unknown_quant_is_nulled_and_row_stays_ok():
    row = gate_row(_row(quant_or_precision="Balanced"), TEXT, MATCHER)
    assert row["quant_or_precision"] is None
    assert row["quant_nulled"] == "Balanced"
    assert row["status"] == "ok", row


# --- fix 1: thousands separators and trailing .0 on both sides of number comparisons ---
def test_fix1_thousands_separator_matches_plain_number():
    text = "1 GPU. Prefill of 3,326 tokens at 3,326 tok/s"
    row = gate_row(_row(metric="prefill", tps_low=3326.0, tps_high=3326.0, concurrency=1,
                        evidence="at 3,326 tok/s"), text, MATCHER)
    assert row["status"] == "ok", row["fails"]


def test_fix1_trailing_zero_decimal_equals_integer():
    text = "1 GPU. eval rate: 77 tokens/s"
    row = gate_row(_row(tps_low=77.0, tps_high=77.0, evidence="eval rate: 77.0 tokens/s"), text, MATCHER)
    assert row["status"] == "ok", row["fails"]


def test_fix1_range_with_thousands_separator_in_evidence():
    text = "1 GPU. Prefill 1,200–1,450 tok/s"
    row = gate_row(_row(metric="prefill", tps_low=1200.0, tps_high=1450.0, range=True, concurrency=1,
                        evidence="Prefill 1,200–1,450 tok/s"), text, MATCHER)
    assert row["status"] == "ok", row["fails"]


# --- fix 2: evidence verbatim after markdown, dash and x normalisation ---
def test_fix2_markdown_in_source_is_ignored():
    text = "1 GPU. | **eval rate:** `52.31` tokens/s |"
    row = gate_row(_row(evidence="eval rate: 52.31 tokens/s"), text, MATCHER)
    assert "evidence_not_verbatim" not in row["fails"], row["fails"]
    assert row["status"] == "ok", row["fails"]


def test_fix2_dashes_unified_for_range():
    text = "1 GPU. Decode 40–50 tokens/s"
    row = gate_row(_row(tps_low=40.0, tps_high=50.0, range=True, evidence="Decode 40-50 tokens/s"), text, MATCHER)
    assert "evidence_not_verbatim" not in row["fails"], row["fails"]
    assert row["status"] == "ok", row["fails"]


def test_fix2_times_sign_unified_and_still_substring():
    text = "1 GPU. speedup 1.7× vs baseline"
    row = gate_row(_row(metric="decode", evidence="speedup 1.7x vs baseline", tps_low=1.7, tps_high=1.7),
                   text, MATCHER)
    assert "evidence_not_verbatim" not in row["fails"], row["fails"]
    row = gate_row(_row(evidence="speedup 1.7x vs something else"), text, MATCHER)
    assert "evidence_not_verbatim" in row["fails"]


# --- fix 3: optional context that fails the number check is nulled, not failed ---
def test_fix3_context_not_in_text_is_nulled_and_row_stays_ok():
    row = gate_row(_row(context_or_input_len=8192), TEXT, MATCHER)
    assert row["context_or_input_len"] is None
    assert row["context_nulled"] == 8192
    assert row["status"] == "ok", row["fails"]


def test_fix3_required_number_still_fails_row():
    row = gate_row(_row(tps_low=99.5, tps_high=99.5, evidence="eval rate: 99.5 tokens/s"), TEXT, MATCHER)
    assert row["status"] == "evidence_fail"


def test_fix3_stored_row_restores_nulled_context_for_regate():
    from airig_model.extract_issue_rows import stored_llm_row
    stored = gate_row(_row(context_or_input_len=8192, quant_or_precision="Balanced"), TEXT, MATCHER)
    llm = stored_llm_row(stored)
    assert llm["context_or_input_len"] == 8192
    assert llm["quant_or_precision"] == "Balanced"
    assert "fails" not in llm and "status" not in llm


# --- fix 4: speed after 'Process' is prefill, never decode ---
PROCESS_TEXT = (
    "1 GPU. 465 tokens generated in 22.5 seconds (Queue: 0.0 s, Process: 0 cached tokens and 1021 new tokens "
    "at 358.25 T/s, Generate: 23.66 T/s, Context: 1021 tokens)"
)


def test_fix4_process_speed_labelled_decode_is_rejected():
    row = gate_row(_row(metric="decode", tps_low=358.25, tps_high=358.25,
                        evidence="Process: 0 cached tokens and 1021 new tokens at 358.25 T/s"),
                   PROCESS_TEXT, MATCHER)
    assert "metric_mismatch:prefill" in row["fails"], row["fails"]
    assert row["status"] == "evidence_fail"


def test_fix4_process_speed_as_prefill_is_ok():
    row = gate_row(_row(metric="prefill", tps_low=358.25, tps_high=358.25,
                        evidence="Process: 0 cached tokens and 1021 new tokens at 358.25 T/s"),
                   PROCESS_TEXT, MATCHER)
    assert row["status"] == "ok", row["fails"]


def test_fix4_generate_speed_on_same_line_stays_decode():
    row = gate_row(_row(metric="decode", tps_low=23.66, tps_high=23.66, evidence="Generate: 23.66 T/s"),
                   PROCESS_TEXT, MATCHER)
    assert row["status"] == "ok", row["fails"]


# --- fix 5: engine normalised to a fixed list; rest in engine_note; no version from engine string ---
def test_fix5_engine_aliases_map_to_fixed_list():
    from airig_model.extract_issue_rows import normalise_engine
    assert normalise_engine("IK_Llama") == ("ik_llama.cpp", None)
    assert normalise_engine("ik_llamacpp") == ("ik_llama.cpp", None)
    assert normalise_engine("llama.cpp") == ("llama.cpp", None)
    assert normalise_engine("ExLlamaV3") == ("exllamav3", None)
    assert normalise_engine("EXL3") == ("exllamav3", None)
    assert normalise_engine("ExLlamaV2") == ("exllamav2", None)
    assert normalise_engine("vLLM") == ("vllm", None)
    assert normalise_engine("Ollama") == ("ollama", None)


def test_fix5_unknown_engine_is_other_with_note():
    from airig_model.extract_issue_rows import normalise_engine, ENGINES
    assert normalise_engine("Strata") == ("other", "Strata")
    assert normalise_engine(None) == (None, None)
    assert all(e in ENGINES for e in ("llama.cpp", "ik_llama.cpp", "other", "lm-studio", "koboldcpp"))


def test_fix5_version_and_backend_go_to_note_not_engine_version():
    row = gate_row(_row(engine="llama.cpp b4000 (CUDA backend)", engine_version=None), TEXT, MATCHER)
    assert row["engine"] == "llama.cpp"
    assert row["engine_note"] == "b4000 (CUDA backend)"
    assert row["engine_version"] is None
    assert "engine_version" in row["ok_missing_optional"]
