//! Joins the NVIDIA and AMD GPU lists into the cards the fit uses, and lists the rest.
//! Pure: no reads here, so each branch has a unit test with hand-built cards.

use rig_types::{Gpu, OtherGpu, OTHER_INTEGRATED, OTHER_NEXT_TO_NVIDIA, OTHER_NO_MEMORY};

/// An AMD card read from sysfs, with the memory sizes the merge needs.
#[derive(Debug, Clone, PartialEq)]
pub struct AmdCard {
    pub gpu: Gpu,
    /// True for a GPU on the CPU package (an APU's iGPU).
    pub integrated: bool,
    /// Dedicated (carve-out) memory in MB; None when it is not readable or reads 0.
    pub vram_mb: Option<u32>,
    /// Shared system memory the GPU may use, in MB, when readable.
    pub shared_mb: Option<u32>,
}

/// Returns the GPUs used for the fit and the GPUs that are listed but not used.
///
/// - An AMD card with no readable memory size is listed with `OTHER_NO_MEMORY`.
/// - With NVIDIA cards present, the fit uses the NVIDIA cards only; discrete AMD cards are listed
///   with `OTHER_NEXT_TO_NVIDIA`, and integrated AMD cards are dropped.
/// - Without NVIDIA cards, the discrete AMD cards are used in card order and integrated ones are
///   dropped.
/// - Only integrated AMD cards: none is used and each is listed with `OTHER_INTEGRATED`.
pub fn merge_gpus(nvidia: Vec<Gpu>, amd: Vec<AmdCard>) -> (Vec<Gpu>, Vec<OtherGpu>) {
    let nvidia_present = !nvidia.is_empty();
    let discrete_present = amd.iter().any(|card| !card.integrated);
    let keep_integrated = !nvidia_present && !discrete_present;

    let mut gpus = nvidia;
    let mut other = Vec::new();
    for card in amd {
        let AmdCard {
            gpu,
            integrated,
            vram_mb,
            shared_mb,
        } = card;
        if integrated {
            if keep_integrated {
                other.push(listed(gpu.name, OTHER_INTEGRATED, vram_mb, shared_mb));
            }
        } else if vram_mb.is_none() {
            other.push(listed(gpu.name, OTHER_NO_MEMORY, vram_mb, shared_mb));
        } else if nvidia_present {
            other.push(listed(gpu.name, OTHER_NEXT_TO_NVIDIA, vram_mb, shared_mb));
        } else {
            gpus.push(gpu);
        }
    }
    (gpus, other)
}

fn listed(name: String, reason: &str, vram_mb: Option<u32>, shared_mb: Option<u32>) -> OtherGpu {
    OtherGpu {
        name,
        reason: reason.to_string(),
        vram_mb,
        shared_mb,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn gpu(name: &str, vendor: &str) -> Gpu {
        Gpu {
            name: name.to_string(),
            vram_mb: 8176,
            pcie_gen: 4,
            pcie_width: 16,
            power_limit_w: 194,
            power_default_limit_w: 220,
            pcie_gen_current: Some(4),
            pcie_width_current: Some(16),
            vram_used_mb: None,
            drives_display: false,
            power_min_limit_w: None,
            power_max_limit_w: None,
            clock_mem_max_mhz: None,
            clock_sm_max_mhz: None,
            temp_c: None,
            clock_limits: Vec::new(),
            vendor: Some(vendor.to_string()),
        }
    }

    fn amd(name: &str, integrated: bool, vram_mb: Option<u32>) -> AmdCard {
        AmdCard {
            gpu: gpu(name, "amd"),
            integrated,
            vram_mb,
            shared_mb: Some(29977),
        }
    }

    fn names(gpus: &[Gpu]) -> Vec<&str> {
        gpus.iter().map(|g| g.name.as_str()).collect()
    }

    #[test]
    fn nothing_in_nothing_out() {
        let (gpus, other) = merge_gpus(Vec::new(), Vec::new());
        assert!(gpus.is_empty());
        assert!(other.is_empty());
    }

    #[test]
    fn discrete_amd_next_to_nvidia_is_listed_not_used() {
        let nvidia = vec![gpu("NVIDIA A", "nvidia")];
        let (gpus, other) = merge_gpus(nvidia, vec![amd("AMD Radeon RX 5700 XT", false, Some(8176))]);
        assert_eq!(names(&gpus), ["NVIDIA A"]);
        assert_eq!(other.len(), 1);
        assert_eq!(other[0].name, "AMD Radeon RX 5700 XT");
        assert_eq!(other[0].reason, OTHER_NEXT_TO_NVIDIA);
        assert_eq!(other[0].vram_mb, Some(8176));
        assert_eq!(other[0].shared_mb, Some(29977));
    }

    #[test]
    fn integrated_amd_next_to_nvidia_is_dropped() {
        let nvidia = vec![gpu("NVIDIA A", "nvidia")];
        let (gpus, other) = merge_gpus(nvidia, vec![amd("AMD Radeon 780M Graphics", true, Some(4096))]);
        assert_eq!(names(&gpus), ["NVIDIA A"]);
        assert!(other.is_empty());
    }

    #[test]
    fn two_discrete_amd_cards_are_both_used_in_card_order() {
        let cards = vec![
            amd("AMD Radeon RX 6900 XT", false, Some(16368)),
            amd("AMD Radeon RX 7900 XTX", false, Some(24560)),
        ];
        let (gpus, other) = merge_gpus(Vec::new(), cards);
        assert_eq!(names(&gpus), ["AMD Radeon RX 6900 XT", "AMD Radeon RX 7900 XTX"]);
        assert!(other.is_empty());
    }

    #[test]
    fn discrete_amd_drops_integrated_amd() {
        let cards = vec![
            amd("AMD Radeon 780M Graphics", true, Some(4096)),
            amd("AMD Radeon RX 5700 XT", false, Some(8176)),
        ];
        let (gpus, other) = merge_gpus(Vec::new(), cards);
        assert_eq!(names(&gpus), ["AMD Radeon RX 5700 XT"]);
        assert!(other.is_empty());
    }

    #[test]
    fn integrated_only_is_listed_and_not_used() {
        let (gpus, other) = merge_gpus(Vec::new(), vec![amd("AMD Radeon 780M Graphics", true, Some(4096))]);
        assert!(gpus.is_empty());
        assert_eq!(other.len(), 1);
        assert_eq!(other[0].name, "AMD Radeon 780M Graphics");
        assert_eq!(other[0].reason, OTHER_INTEGRATED);
        assert_eq!(other[0].vram_mb, Some(4096));
        assert_eq!(other[0].shared_mb, Some(29977));
    }

    #[test]
    fn discrete_without_size_is_listed_with_no_memory_reason() {
        let (gpus, other) = merge_gpus(Vec::new(), vec![amd("AMD Radeon (1002:679a rev unknown)", false, None)]);
        assert!(gpus.is_empty());
        assert_eq!(other.len(), 1);
        assert_eq!(other[0].name, "AMD Radeon (1002:679a rev unknown)");
        assert_eq!(other[0].reason, OTHER_NO_MEMORY);
        assert_eq!(other[0].vram_mb, None);
    }

    #[test]
    fn discrete_without_size_next_to_nvidia_gives_no_memory_reason() {
        let nvidia = vec![gpu("NVIDIA A", "nvidia")];
        let (gpus, other) = merge_gpus(nvidia, vec![amd("AMD Radeon (1002:679a rev unknown)", false, None)]);
        assert_eq!(names(&gpus), ["NVIDIA A"]);
        assert_eq!(other[0].reason, OTHER_NO_MEMORY);
    }

    #[test]
    fn card_with_unknown_revision_stays_in_gpus_when_it_has_memory() {
        let cards = vec![amd("AMD Radeon (1002:679a rev unknown)", false, Some(8176))];
        let (gpus, other) = merge_gpus(Vec::new(), cards);
        assert_eq!(names(&gpus), ["AMD Radeon (1002:679a rev unknown)"]);
        assert!(gpus[0].name.starts_with("AMD Radeon (1002:"));
        assert!(other.is_empty());
    }
}
