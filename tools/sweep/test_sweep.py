"""Sweep harness tests (no GPU). Run: uv run --with pytest,pyyaml pytest tools/sweep/test_sweep.py"""
import json
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import pytest
import yaml

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))

import client  # noqa: E402
import run_sweep  # noqa: E402

FAKE = str(HERE / "fake_server.py")


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def start_fake(port, decode_tps=50.0, prefill_tps=2000.0, extra=()):
    cmd = [sys.executable, "-I", FAKE, "--port", str(port), "--decode-tps", str(decode_tps),
           "--prefill-tps", str(prefill_tps), *extra]
    proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                            start_new_session=True)
    t_end = time.monotonic() + 20
    while time.monotonic() < t_end:
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2):
                return proc
        except OSError:
            time.sleep(0.1)
    proc.kill()
    raise RuntimeError("fake server did not start")


@pytest.fixture
def fake_server():
    port = free_port()
    proc = start_fake(port)
    yield port
    run_sweep.kill_group(proc)


def fake_cell(port, cell_id="fake-gpu0", mode="ok", startup=60, extra_launch="", depths=(0,)):
    launch = (f"{sys.executable} -I {FAKE} --port {port} --decode-tps 50 --prefill-tps 2000 "
              f"--mode {mode} {extra_launch}")
    return {
        "id": cell_id, "engine": "fake", "engine_version": "0.0", "model_label": "other",
        "format": "fake", "config": "gpu0", "cuda_visible": "0", "launch": launch.strip(),
        "ready_url": f"http://127.0.0.1:{port}/health", "api_model_name": "fake",
        "startup_timeout_s": startup, "enabled": True, "notes": "test", "depths": list(depths),
    }


def write_cells(tmp_path, cells):
    p = tmp_path / "cells.yaml"
    p.write_text(yaml.safe_dump({"cells": cells}))
    return p


def sweep_args(tmp_path, cells_path, *extra):
    return ["--cells", str(cells_path), "--out", str(tmp_path / "out.jsonl"),
            "--log-dir", str(tmp_path / "logs"), "--no-gpu-probe", "--reps", "1",
            "--cell-cap-s", "150", *extra]


def read_rows(tmp_path):
    p = tmp_path / "out.jsonl"
    if not p.exists():
        return []
    return [json.loads(line) for line in p.read_text().splitlines()]


# ---------------------------------------------------------------- client rate accuracy

def test_client_measures_decode_and_prefill_rate_within_10_percent(fake_server):
    base = f"http://127.0.0.1:{fake_server}"
    results = client.bench_cell(base, "fake", depths=(0,), reps=1)
    by_test = {r["test"]: r for r in results}
    decode = by_test["tg128"]
    prefill = by_test["pp512"]
    assert decode["tps"] == pytest.approx(50.0, rel=0.10), decode
    assert prefill["tps"] == pytest.approx(2000.0, rel=0.10), prefill
    assert decode["tokens_estimated"] is False
    assert decode["gen_tokens"] == 128
    assert len(decode["reps"]) == 1  # warmup discarded, one measured rep


def test_client_falls_back_when_usage_missing(tmp_path):
    port = free_port()
    proc = start_fake(port, extra=("--no-usage",))
    try:
        base = f"http://127.0.0.1:{port}"
        results = client.bench_cell(base, "fake", depths=(0,), reps=1)
        decode = [r for r in results if r["test"] == "tg128"][0]
        assert decode["tps"] == pytest.approx(50.0, rel=0.10), decode
        # tokenize endpoint answers, so counts are not estimated
        assert decode["tokens_estimated"] is False
    finally:
        run_sweep.kill_group(proc)


def test_prompt_nonce_varies_per_rep_only_when_cache_on():
    a = client.make_prompt(512, "x-1")
    b = client.make_prompt(512, "x-2")
    assert a != b and a.split()[1:] == b.split()[1:]


# ---------------------------------------------------------------- run_sweep end to end

def test_run_sweep_end_to_end_from_cwd_root(tmp_path):
    port = free_port()
    cells_path = write_cells(tmp_path, [fake_cell(port)])
    done = tmp_path / "sweep.done"
    cmd = [sys.executable, str(HERE / "run_sweep.py"), *sweep_args(tmp_path, cells_path),
           "--done-file", str(done)]
    r = subprocess.run(cmd, cwd="/", capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stderr[-2000:]
    assert done.read_text().strip() == "0"
    rows = read_rows(tmp_path)
    assert {row["test"] for row in rows} == {"pp512", "tg128"}
    assert all(row["status"] == "ok" for row in rows)
    decode = [row for row in rows if row["test"] == "tg128"][0]
    assert decode["tps"] == pytest.approx(50.0, rel=0.10)
    assert decode["cell"] == "fake-gpu0" and decode["format"] == "fake"
    assert decode["cuda_visible"] == "0" and decode["config"] == "gpu0"
    log = (tmp_path / "logs" / "fake-gpu0.log").read_text()
    assert "launch:" in log and "status=ok" in log

    # resumable: a second run skips the ok cell and writes nothing new
    before = len(rows)
    r2 = subprocess.run(cmd, cwd="/", capture_output=True, text=True, timeout=300)
    assert r2.returncode == 0
    assert len(read_rows(tmp_path)) == before


def test_dry_run_prints_plan_and_touches_nothing(tmp_path, capsys):
    cells_path = write_cells(tmp_path, [
        {**fake_cell(1234, "a-cell"), "enabled": True},
        {**fake_cell(1235, "b-cell"), "enabled": False},
    ])
    rc = run_sweep.main(["--cells", str(cells_path), "--out", str(tmp_path / "out.jsonl"),
                         "--no-gpu-probe", "--dry-run", "--only", "cell"])
    out = capsys.readouterr().out
    assert rc == 0
    assert "a-cell" in out and "b-cell" in out
    assert "run  a-cell" in out and "skip b-cell" in out
    assert not (tmp_path / "out.jsonl").exists()


def test_shipped_cells_yaml_parses():
    cells = run_sweep.load_cells(HERE / "cells.yaml")
    assert len(cells) >= 3
    assert all(c["ready_url"].startswith("http") for c in cells)


# ---------------------------------------------------------------- failure classification

@pytest.mark.parametrize("mode,expected", [("crash", "oom"), ("unsupported", "unsupported")])
def test_exit_during_load_is_classified(tmp_path, mode, expected):
    cells_path = write_cells(tmp_path, [fake_cell(free_port(), mode=mode)])
    rc = run_sweep.main(sweep_args(tmp_path, cells_path))
    assert rc == 0
    rows = read_rows(tmp_path)
    assert len(rows) == 1 and rows[0]["status"] == expected, rows
    assert rows[0]["test"] is None and rows[0]["return_code"] is not None


def test_plain_crash_without_known_pattern_is_crash(tmp_path):
    assert run_sweep.classify_failure("segmentation fault (core dumped)") == "crash"
    assert run_sweep.classify_failure("CUDA error: out of memory") == "oom"
    assert run_sweep.classify_failure("error: unrecognized arguments: --x") == "unsupported"


def test_hung_server_hits_load_timeout(tmp_path):
    cells_path = write_cells(tmp_path, [fake_cell(free_port(), mode="hang", startup=3)])
    t0 = time.monotonic()
    rc = run_sweep.main(sweep_args(tmp_path, cells_path))
    assert rc == 0
    rows = read_rows(tmp_path)
    assert rows[0]["status"] == "load_timeout"
    assert time.monotonic() - t0 < 120


def test_skip_resume_keeps_retryable_statuses(tmp_path):
    out = tmp_path / "out.jsonl"
    out.write_text(json.dumps({"cell": "a", "status": "crash"}) + "\n"
                   + json.dumps({"cell": "b", "status": "oom"}) + "\n")
    done = run_sweep.read_done_ids(out)
    assert done == {"b"}


# ---------------------------------------------------------------- two GPU lanes

def free_port_pair():
    """A base port p with p and p+1 both free (lane N uses base + N)."""
    for _ in range(50):
        base = free_port()
        try:
            with socket.socket() as s1, socket.socket() as s2:
                s1.bind(("127.0.0.1", base))
                s2.bind(("127.0.0.1", base + 1))
            return base
        except OSError:
            continue
    raise RuntimeError("no free port pair")


def placeholder_cell(cell_id, config="single", cuda="0", **extra):
    """Fake cell whose port comes from the {port} placeholder (lane / --port-base aware)."""
    launch = f"{sys.executable} -I {FAKE} --port {{port}} --decode-tps 50 --prefill-tps 2000"
    cell = {
        "id": cell_id, "engine": "fake", "engine_version": "0.0", "model_label": "other",
        "format": "fake", "config": config, "cuda_visible": cuda, "launch": launch,
        "ready_url": "http://127.0.0.1:{port}/health", "api_model_name": "fake",
        "startup_timeout_s": 60, "enabled": True, "notes": "test", "depths": [0],
    }
    cell.update(extra)
    return cell


def run_main(tmp_path, cells, port_base, *extra):
    cells_path = write_cells(tmp_path, cells)
    args = [*sweep_args(tmp_path, cells_path, *extra), "--port-base", str(port_base)]
    t0 = time.monotonic()
    rc = run_sweep.main(args)
    return rc, time.monotonic() - t0


def test_single_cell_runs_on_both_lanes_at_once(tmp_path):
    base = free_port_pair()
    one, two = tmp_path / "one", tmp_path / "two"
    one.mkdir()
    two.mkdir()
    rc1, t_one = run_main(one, [placeholder_cell("solo", config="gpu0", cuda="0")], base)
    rc2, t_two = run_main(two, [placeholder_cell("both")], base)
    assert rc1 == 0 and rc2 == 0
    rows = read_rows(two)
    tg = [r for r in rows if r["test"] == "tg128"]
    assert {r["config"] for r in tg} == {"gpu0", "gpu1"}
    assert {r["cell"] for r in tg} == {"both-gpu0", "both-gpu1"}
    assert all(r["status"] == "ok" for r in rows)
    assert {r["port"] for r in tg} == {base, base + 1}
    assert all(r["concurrent"] is True for r in tg)
    assert all(r["concurrent_with"] for r in tg)
    assert t_two < 1.5 * t_one, (t_one, t_two)


def test_exclusive_cells_never_overlap_and_run_last(tmp_path):
    base = free_port_pair()
    cells = [
        placeholder_cell("dense"),
        placeholder_cell("offload", offload=True),  # offload -> exclusive
        placeholder_cell("tp", config="tp2", cuda="0,1"),
    ]
    rc, _ = run_main(tmp_path, cells, base)
    assert rc == 0
    rows = [r for r in read_rows(tmp_path) if r["test"] == "tg128"]
    lane_rows = [r for r in rows if r["cell"].startswith("dense-")]
    excl_rows = sorted([r for r in rows if r["cell"] in ("offload", "tp")], key=lambda r: r["t_start"])
    assert len(lane_rows) == 2 and len(excl_rows) == 2
    last_lane_end = max(r["t_end"] for r in lane_rows)
    assert all(r["t_start"] >= last_lane_end for r in excl_rows)
    assert excl_rows[0]["t_end"] <= excl_rows[1]["t_start"]
    assert all(r["concurrent"] is False and "concurrent_with" not in r for r in excl_rows)


def test_resume_skips_finished_lane_job(tmp_path):
    base = free_port_pair()
    (tmp_path / "out.jsonl").write_text(json.dumps({"cell": "both-gpu0", "status": "ok"}) + "\n")
    rc, _ = run_main(tmp_path, [placeholder_cell("both")], base)
    assert rc == 0
    new = [r for r in read_rows(tmp_path) if r["cell"] != "both-gpu0" or r.get("status") != "ok"]
    cells_run = {r["cell"] for r in new if "test" in r and r.get("tps") is not None}
    assert cells_run == {"both-gpu1"}
    before = len(read_rows(tmp_path))
    rc2, _ = run_main(tmp_path, [placeholder_cell("both")], base)
    assert rc2 == 0 and len(read_rows(tmp_path)) == before


def test_dry_run_shows_two_lanes(tmp_path, capsys):
    cells_path = write_cells(tmp_path, [placeholder_cell("dense"),
                                        placeholder_cell("tp", config="tp2", cuda="0,1")])
    rc = run_sweep.main(["--cells", str(cells_path), "--out", str(tmp_path / "out.jsonl"),
                         "--no-gpu-probe", "--dry-run", "--port-base", "8100"])
    out = capsys.readouterr().out
    assert rc == 0 and not (tmp_path / "out.jsonl").exists()
    assert "lanes=['gpu0', 'gpu1']" in out
    lines = {ln.split()[2]: ln for ln in out.splitlines() if ln.startswith("[plan] run")}
    assert "lane=gpu0 port=8100" in lines["dense-gpu0"]
    assert "lane=gpu1 port=8101" in lines["dense-gpu1"]
    assert "exclusive" in lines["tp"]


def test_lanes_follow_ai_resources_gpus(monkeypatch, tmp_path):
    monkeypatch.setattr(run_sweep.rs, "gpus_allowed", lambda: [1])
    assert run_sweep.lanes_for(False) == [1]
    cells = run_sweep.load_cells(write_cells(tmp_path, [placeholder_cell("dense")]))
    entries = run_sweep.plan(cells, None, set(), [1])
    assert [(j["id"], j["gpu"]) for j, a, _ in entries if a == "run"] == [("dense-gpu1", 1)]


def test_single_cell_without_port_placeholder_is_rejected(tmp_path):
    bad = placeholder_cell("bad")
    bad["launch"] = bad["launch"].replace("{port}", "8123")
    with pytest.raises(SystemExit):
        run_sweep.load_cells(write_cells(tmp_path, [bad]))
