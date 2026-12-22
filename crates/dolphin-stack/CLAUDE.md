# dolphin-stack — ministack planning (reference: `dolphin/stack.py`)

## Domain
Ansari et al. (2017) sequential estimator — pure planning logic, no numerics.
- `MiniStackPlanner` partitions N dates into `ministack_size` (default 15) batches.
- Each ministack compresses to one SLC (dolphin-phaselink), carried forward ahead of the
  next ministack's real SLCs. `CompressedSlcPlan::AlwaysFirst` references each ministack to
  the newest carried compressed SLC (dolphin v0.42.9; issue #192);
  `AlwaysFirstLegacy` keeps the pre-v0.39 rule (the oldest).
- `max_num_compressed` (default 10) caps accumulated compressed SLCs.

## Contracts
- Unit-test the planner against the published sequential scheme for several
  `(N, ministack_size)` combinations.
- Adaptive partitioning (issue #108; Wang et al. 2025, JAG 139): `adaptive_segments` cuts
  the dates where adjacent-date coherence falls at or below the Otsu threshold of the
  coherence matrix's upper triangle, merges segments `< min_size` into the more coherent
  neighbour, and splits runs `> max_size` into balanced pieces. `plan_segments` plans the
  variable sizes and must reproduce `plan(size)` on dolphin's uniform segments
  (`tests/adaptive_partition_contract.rs`). Library-only: the workflow still plans fixed
  `ministack_size` (wiring it in waits on the #108 re-entry gate — sealing/resume assume
  full fixed-size ministacks).
