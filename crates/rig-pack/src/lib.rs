//! Reader for the speed data pack (v0, v1 and v1.1; see `docs/model/pack-schema.md`).

pub mod any;
pub mod canon;
pub mod pack;
pub mod query;
pub mod v1;
pub mod v11;

pub use any::{AnyEstimate, AnyKind, AnyPack, AnyTier};
pub use canon::{canon_api, canon_gpu, depth_bucket};
pub use pack::{Pack, PackError};
pub use query::{Gate, Query, SpeedEstimate, Tier};
pub use v1::{GpuSpec, PackV1, match_key};
pub use v11::{ArchSpec, FallbackV1, ModelV11, MoeBytes, PackV11, V11Input};
