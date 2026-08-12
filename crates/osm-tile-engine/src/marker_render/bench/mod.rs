//! AC-6 marker-pass benchmark harness (library-side, offscreen).
//!
//! This module stands up an **offscreen** wgpu target (own device/queue, no
//! window/swapchain — so frame time is not quantized by vsync/`Fifo`, which would
//! mask the ≤2 ms delta) and drives the instanced marker pass along a scripted
//! pan/zoom/rotate path, timing **only the marker render pass** per frame.
//!
//! Two timing methods (chosen at runtime, recorded in the output):
//! - **GPU timestamp** (`Features::TIMESTAMP_QUERY`): `RenderPassTimestampWrites`
//!   bracket the marker pass (begin/end), resolved → read back, converted via
//!   `Queue::get_timestamp_period`. Isolates the GPU pass cost.
//! - **CPU-poll fallback** (adapter lacks `TIMESTAMP_QUERY`): wall-clock around
//!   `submit` + `device.poll(PollType::wait_indefinitely())`.
//!
//! The p95 statistic is computed **manually** from the sorted sample vector by the
//! bench binary (`benches/marker_pass.rs`); criterion is only the harness. The
//! `added-cost = p95(N markers) − p95(0 markers)` uses the same timing method for
//! both terms on the identical scripted path.
//!
//! Everything here is bench-support (behind `marker-render`, re-exported as
//! `osm_tile_engine::marker_bench`); it is NOT part of the shipped render path.

mod anim_diff;
mod animation;
mod config;
mod fixtures;
mod gpu;
mod position;
mod report;
mod report_animation;

pub use anim_diff::*;
pub use animation::*;
pub use config::*;
pub use fixtures::*;
pub use gpu::*;
pub use position::*;
pub use report::*;
pub use report_animation::*;

// The unit tests below are the module's only direct users of these names (they
// reach them through `use super::*`); the harness code itself lives in the
// submodules above, which import what they need themselves.
#[cfg(test)]
use osm_renderer::{MarkerId, diff_transitions, groupings_topologically_equal, topology_fingerprint};
#[cfg(test)]
use std::collections::HashMap;
#[cfg(test)]
use std::time::{Duration, Instant};

#[cfg(test)]
mod tests;
