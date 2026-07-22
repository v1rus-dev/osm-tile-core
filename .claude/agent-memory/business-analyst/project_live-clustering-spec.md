---
name: live-clustering-spec
description: Scope/phasing decisions for the live-transit clustering feature (cluster sizing, meter radius, dynamic positions)
metadata:
  type: project
---

Feature spec `docs/specs/2026-07-22-live-transit-clustering.md` (branch `add_clusters`) — a **general/composable** marker mechanism, NOT transit-specific despite the title. Anchor scenario (depot buses) is explicitly illustrative, not binding.

Phasing: **A** (cluster sizing + count buckets + `ClusterRadius::{Pixels,Meters}` enum) + **B** (cheap dynamic marker positions, `set_marker_position`) ship together now; **C** (break-apart/merge animations) deferred to a future spec.

Key decisions:
- Meters radius = **focal-latitude** (single viewport-center lat), zoom-invariant; `clustering.rs` stays pure pixel-only, conversion at 2 call sites.
- Phase B buffer strategy = **Conservative full-rebuild first**, slot-map only if the AC-13 bench fails budget. Same public API either way, so escalation costs no churn.
- Frozen mobile-parity id contract `cluster:{zoom}:{x}:{y}` must be preserved.

**Why:** User steered toward "start simple, escalate complexity only when a bench proves it necessary" and toward a flexible mechanism over a transit feature.

**How to apply:** Watch the tension — the non-functional SLA hard-gates 60fps at N=10k continuously-moving markers (AC-13), while the anchor is only hundreds. Conservative full-rebuild is likely to fail at 10k, so "ship simple" may be a foregone escalation to slot-map. Flag if the 10k gate is treated as a must-pass ship criterion rather than a stress target.
