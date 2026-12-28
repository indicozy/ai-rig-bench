# amdgpu sysfs facts from the kernel source (read 2026-12-28)

Kernel commit a79543c10b2022bbe6bc557a4c2f945f3b959e9e. Link pattern:
`https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/tree/<path>?id=<commit>#n<line>`.
amdgpu files are in `drivers/gpu/drm/amd/amdgpu/`, `amdgpu_pm.c` in `drivers/gpu/drm/amd/pm/`,
`pci-sysfs.c` in `drivers/pci/`. Older kernels were not compared.

## Files under /sys/class/drm/cardN/device/ (all readable by every user)
| File | Format | Source |
|---|---|---|
| vendor, device | `0x%04x` | pci-sysfs.c:52-53 |
| revision | `0x%02x` | pci-sysfs.c:56 |
| max_link_speed, current_link_speed | text from pci_speed_string | pci-sysfs.c:197-244 |
| max_link_width, current_link_width | decimal | pci-sysfs.c:207-263 |
| mem_info_vram_total, mem_info_vram_used | bytes | amdgpu_vram_mgr.c:97-213 |
| mem_info_gtt_total | bytes | amdgpu_gtt_mgr.c:38-76 |
| gpu_busy_percent | read-only | amdgpu_pm.c:2637 |
| pp_dpm_sclk, pp_dpm_mclk | world-readable, root-writable | amdgpu_pm.c:2612-2614 |
| hwmon/hwmonM/power1_cap, _default, _min, _max | microwatts | amdgpu_pm.c:3626-3700 |
| hwmon/hwmonM/temp1_input | edge temperature (hwmon ABI: millidegrees) | amdgpu_pm.c:3665 |

Never read `unique_id`, `serial_number` or KFD `unique_id`.

## Integrated or discrete
The driver hides hwmon files by its own AMD_IS_APU flag (`hwmon_attributes_visible`, amdgpu_pm.c):
- `in1_input` / `in1_label` (Northbridge voltage) exist only on APUs (line 3890). Main test: present = integrated.
- `freq2_input` / `freq2_label` (memory clock) do not exist on APUs (line 3903). Present = discrete.
- `power1_cap*` do not exist on APUs except GC 10.3.1 (Steam Deck) (line 3839), so their absence alone is weak.
Exception: MI300A (GC 9.4.3 family) is an APU without in1; it counts as discrete here, which suits its HBM.
`ip_discovery` is not a usable fallback as is: real trees use numeric folders (`die/0/11/0`). For reference,
the APU list in amdgpu_discovery.c:3822-3841: 9.1.0 9.2.2 9.3.0 10.1.3 10.1.4 10.3.1 10.3.3 10.3.6 10.3.7
11.0.1 11.0.4 11.5.0-11.5.4 11.5.6 11.7.0 11.7.1.
VRAM size is not a safe test: Strix Halo can carve out a large block.

## Slot link behind the on-card switch
Cards can hold a PCIe switch, so the GPU function reports the link inside the card. The driver skips it
(amdgpu_device.c:1959-1981): parent bridge vendor 0x1002 and type downstream, its parent vendor 0x1002
or 0x1022 and type upstream; then that upstream port is the card's real slot side.
In sysfs: `device/../vendor`, `device/../../vendor`, then `device/../../max_link_*` and `current_link_*`.
The port type is not in a sysfs text file. A motherboard root port of an AMD CPU has vendor 0x1022, so
requiring 0x1002 on the first parent keeps ordinary root ports out.

## APU memory
- `mem_info_vram_total` is the block the BIOS carves out of RAM. `mem_info_gtt_total` is the RAM the GPU may map
  on top of it: the TTM page limit, or the `gttsize` parameter, capped at physical RAM on APUs
  (amdgpu_ttm.c:2204-2231). The default page limit is not in the files read.
- How much of it llama.cpp Vulkan can use is not confirmed.

## Display attached
`/sys/class/drm/cardN-*/status` (`connected`) and `enabled` are world-readable (drm_sysfs.c:300-301).
