"""vladmandic SD importer on synthetic positional rows (no data/, no network)."""

import json

from airig_model.import_common import make_matcher
from airig_model.import_sd import parse_row

MATCHER = make_matcher()

NEW_VERSION = "app:stable-diffusion-webui updated:2024-07-27 hash:82a973c04 url:https://example.invalid/someone/fork"
SYSTEM = "arch:AMD64 cpu:Intel64 Family 6 Model 167 Stepping 1, GenuineIntel system:Windows release:Windows-10-10.0.19045-SP0 python:3.11.9"
LIBS = "torch:2.7.0+cu128 xformers:0.0.30+4cf69f09.d20250606 diffusers:0.31.0 transformers:4.30.2"
OPT = "pipeline:a1111 crossattention:Automatic flags:none compute:unknown compile:none dtype:torch.float16"
SET = "pipeline:LatentDiffusion model:myself8.0.safetensors [44831812a9] vae:automatic width:512 height:512"
CUDA_GPU = "device:NVIDIA GeForce RTX 3060 (1) (sm_120) (8, 6) cuda:12.8 cudnn:90701 driver:591.44 12GB"


def row(over=None):
    base = {
        0: 16635, 1: "2026-01-07T04:49:31.480Z", 2: "7.41 / 8.29 / 8.65", 3: NEW_VERSION,
        4: SYSTEM, 5: LIBS, 6: CUDA_GPU, 7: OPT, 8: SET, 9: "Administrator", 10: "a private note",
    }
    base.update(over or {})
    return [base[i] for i in range(11)]


def parse(r):
    return parse_row(r, MATCHER)


def test_new_format_row_is_parsed_and_private_fields_dropped():
    out = parse(row())
    dumped = json.dumps(out)
    assert "Administrator" not in dumped and "private note" not in dumped
    assert "example.invalid" not in dumped and "url" not in out["app"]
    assert out["app"] == {"app": "stable-diffusion-webui", "updated": "2024-07-27", "hash": "82a973c04"}
    assert out["its_values"] == [7.41, 8.29, 8.65]
    assert out["system"]["cpu"].startswith("Intel64 Family 6") and out["system"]["python"] == "3.11.9"
    assert out["libs"]["torch"] == "2.7.0+cu128"
    assert out["gpu_status"] == "resolved"
    assert out["gpu_slug"] == "nvidia-rtx-3060-12gb"
    assert out["gpu"]["cuda"] == "12.8" and out["gpu"]["vram_gb"] == 12.0
    assert out["settings"] == {"pipeline": "LatentDiffusion", "model": "myself8.0.safetensors",
                               "vae": "automatic", "width": 512, "height": 512}
    assert out["optimizations"]["dtype"] == "torch.float16"


def test_amd_zluda_row_uses_hip_backend():
    gpu = "device:AMD Radeon RX 7700 XT [ZLUDA] (gfx1101) hip:6.2 12GB"
    out = parse(row({6: gpu}))
    assert out["gpu"]["backend"] == "hip"
    assert out["gpu"]["name"] == "AMD Radeon RX 7700 XT"
    assert out["gpu"]["hip"] == "6.2"


def test_unknown_gpu_name_is_unresolved_with_name_kept():
    out = parse(row({6: "device:NVIDIA Imaginary 9000 (1) (sm_90) cuda:12.8 cudnn:1 driver:1 24GB"}))
    assert out["gpu_status"] == "unresolved"
    assert out["gpu"]["name"] == "NVIDIA Imaginary 9000"
    assert out["gpu_slug"] is None


def test_no_gpu_forms_are_not_unresolved():
    assert parse(row({6: " 0GB"}))["gpu_status"] == "no_gpu"
    assert parse(row({6: " 0GB"}))["gpu"]["vram_gb"] is None
    vram_only = parse(row({6: " 12GB"}))
    assert vram_only["gpu_status"] == "no_gpu" and vram_only["gpu"]["vram_gb"] == 12.0
    chinese = parse(row({6: "GPU 设备:NVIDIA B200 (1) (compute_120) (10, 0) cuda:12.8 cudnn:90701 driver:570.86"}))
    assert chinese["gpu_status"] == "no_gpu" and chinese["gpu_slug"] is None


def test_gpu_error_row():
    out = parse(row({6: "error:cuDNN not found"}))
    assert out["gpu_status"] == "gpu_error" and out["gpu_slug"] is None


def test_old_format_row_has_null_resolution_and_bare_model():
    old_settings = "myself8.0.safetensors [44831812a9]"
    out = parse(row({7: "Disabled none", 8: old_settings, 2: "error"}))
    assert out["settings"]["width"] is None and out["settings"]["height"] is None
    assert out["settings"]["model"] == "myself8.0.safetensors"
    assert out["optimizations"] == {}
    assert out["its_values"] == [None]


def test_windows_model_path_reduced_to_basename():
    win = "pipeline:LatentDiffusion model:C:\\Users\\Administrator\\models\\dream.safetensors [abc123] width:768 height:768"
    out = parse(row({8: win}))
    assert out["settings"]["model"] == "dream.safetensors"
    assert out["settings"]["width"] == 768


def test_off_schema_rows_return_none():
    assert parse([1, "2026-01-01"] * 6) is None
    assert parse(row()[:10]) is None
    assert parse(row() + ["extra"]) is None
