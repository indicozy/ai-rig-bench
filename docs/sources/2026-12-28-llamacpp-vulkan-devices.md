# llama.cpp Vulkan device selection and the amdgpu.ids licence (read 2026-12-28)

Source: `ggml/src/ggml-vulkan/ggml-vulkan.cpp` and `src/llama.cpp` on llama.cpp master.

- `GGML_VK_VISIBLE_DEVICES` holds indexes into the raw `vkEnumeratePhysicalDevices` list. That list
  includes integrated GPUs, software devices (llvmpipe) and the same GPU once per installed driver.
  The variable skips the type filter and the duplicate check. An index past the end is a fatal error.
- The list order comes from the Vulkan loader. It need not match the order of `/sys/class/drm/cardN`
  or of `nvidia-smi`, so a sysfs index must not be written to this variable without checking.
- Without the variable, llama.cpp takes discrete and integrated GPUs and drops duplicate drivers.
- `amdgpu.ids`: https://gitlab.freedesktop.org/mesa/drm/-/raw/main/data/amdgpu.ids . The file has no licence
  header. Fedora packages libdrm as MIT.
- `src/llama.cpp` (model device setup): integrated GPUs are added only when no discrete GPU was found.
  With `--split-mode none`, `--main-gpu N` indexes that filtered list. So on a PC with one discrete card
  (with or without an iGPU), no variable plus `--split-mode none --main-gpu 0` uses the discrete card.
- Consequence for airig: drop the iGPU from the rig's usable cards when a discrete card exists, and do not
  write `GGML_VK_VISIBLE_DEVICES` for a single-card rig.
