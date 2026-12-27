from airig_model.resolve import canon_api, canon_gpu, resolve_row, vendor_of


def test_canon_gpu_strips_vendor_and_fixes_spacing():
    assert canon_gpu("NVIDIA GeForce RTX 4070 Ti SUPER") == "RTX 4070 Ti SUPER"
    assert canon_gpu("NVIDIA GeForce RTX 4070 ti super") == "RTX 4070 Ti SUPER"
    assert canon_gpu("RTX3090") == "RTX 3090"
    assert canon_gpu("RX 7800XT") == "RX 7800 XT"
    assert canon_gpu("Radeon RX 7900 XTX") == "RX 7900 XTX"
    assert canon_gpu("Tesla V100") == "V100"
    assert canon_gpu("M2Max") == "M2 Max"
    assert canon_gpu("Strix Halo") == "Radeon 8060S"
    assert canon_gpu("DGX Spark") == "GB10"


def test_vendor_of():
    assert vendor_of("RTX 3090") == "NVIDIA"
    assert vendor_of("RX 7900 XTX") == "AMD"
    assert vendor_of("Arc A770") == "Intel"
    assert vendor_of("M4 Max") == "Apple"
    assert vendor_of("A16") == "Apple"
    assert vendor_of("A10") == "NVIDIA"


def test_canon_api_skips_rpc_and_blas():
    assert canon_api("RPC,Vulkan") == "Vulkan"
    assert canon_api("MTL,BLAS") == "Metal"
    assert canon_api("CUDA,Vulkan") == "CUDA"


def test_dev_name_wins():
    r = resolve_row("Vulkan", "RX 7900 XTX", None, ["RTX 3090"])
    assert (r.gpu, r.rule) == ("RX 7900 XTX", "dev")


def test_dev_index_is_not_a_name():
    r = resolve_row("CUDA", "CUDA0", None, ["RTX 3090"])
    assert (r.gpu, r.rule, r.gpu_config) == ("RTX 3090", "mention", "RTX 3090")


def test_single_mention_after_dedupe():
    r = resolve_row("Vulkan", None, None, ["RX 7900 XTX", "Radeon RX 7900 XTX"])
    assert (r.gpu, r.rule) == ("RX 7900 XTX", "mention")


def test_several_mentions_narrowed_by_backend():
    r = resolve_row("CUDA", None, None, ["RTX 3090", "RX 6900 XT"])
    assert (r.gpu, r.rule) == ("RTX 3090", "backend_vendor")
    r = resolve_row("ROCm", None, None, ["RTX 3090", "RX 6900 XT"])
    assert (r.gpu, r.rule) == ("RX 6900 XT", "backend_vendor")


def test_several_mentions_not_narrowed_is_unresolved():
    r = resolve_row("Vulkan", None, None, ["RTX 3090", "RX 6900 XT"])
    assert (r.gpu, r.gpu_config, r.rule) == (None, None, "ambiguous")


def test_no_mention_is_unresolved():
    r = resolve_row("Vulkan", None, None, [])
    assert (r.gpu, r.gpu_config, r.rule) == (None, None, "no_mention")


def test_cpu_rows_have_cpu_config():
    r = resolve_row("CPU", None, None, [])
    assert (r.gpu_config, r.rule) == ("CPU", "cpu")


def test_multi_gpu_device_list_gives_config():
    r = resolve_row("SYCL", "SYCL0/SYCL1", None, ["Arc A770"])
    assert (r.gpu, r.gpu_config, r.n_devices) == ("Arc A770", "2x Arc A770", 2)


def test_split_mode_without_device_list_is_marked():
    r = resolve_row("Vulkan", None, "layer", ["RX 7900 XTX", "Radeon RX 7900 XTX"])
    assert r.gpu == "RX 7900 XTX"
    assert r.gpu_config == "RX 7900 XTX (split, count unknown)"


def test_single_device_with_split_flag_is_single():
    r = resolve_row("CUDA", "CUDA0", "row", ["RTX 3090"])
    assert r.gpu_config == "RTX 3090"
