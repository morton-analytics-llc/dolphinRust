# Idea Scout Ledger

Gate-tracked backlog for dolphinRust. `idea-scout` writes **Build after X** candidates here as
`## DEFERRED` entries with a re-entry gate; `backlog-pipeline` reads them, evaluates the gate, and
on a successful PR moves the entry to `## SHIPPED`. Items approved for immediate build live on
GitHub as issues labeled `backlog-ready` instead — not here.

This ledger is only for items that genuinely need gate-tracking (uncertain evidence, a blocking
prior phase, an upstream product). It is not a general TODO list — PLAYBOOK.md owns the phase
roadmap, and memory owns milestones/deferrals.

Entry format:

```
### D{n} — {short title}
- **Source**: {competitive / ecosystem / inbound issue #}
- **Issue**: #{n}  (enhancement-labeled, NOT yet backlog-ready)
- **Re-entry gate**: {the "X" — a verifiable-now check or an external/human condition}
- **Design sketch**: {one or two lines, or a md/design/ path}
- **Added**: {date} by {manual | scheduled scout run}
```

## DEFERRED

### D9 — Incremental PS amplitude-dispersion updates + small-stack quality metrics
- **Source**: researcher (Staniewicz et al., arXiv:2511.12051 — dolphin's own lead-author team)
- **Issue**: #107 — GitHub shows this **closed `completed`**, but this run found no
  incremental-amplitude-dispersion code: `dolphin-ps/src/lib.rs` and `stamps.rs` still carry only
  the original full-history `amp_dispersion` field, and `dolphin-stack`'s `MiniStackPlanner`/
  `update_sequential` carry-forward has no amplitude-statistics counterpart. Flagging a possible
  stale closure (resolved some other way not visible in this repo, or closed in error) rather than
  asserting shipped or reclassifying — a human check is needed either way.
- **Re-entry gate**: unchanged — dolphin ships either refinement in a release, giving a concrete
  algorithm and oracle to validate against. (If #107's closure turns out to be correct because the
  work landed under a different issue/PR, that should retire this entry instead.)
- **Design sketch**: extend `MiniStackPlanner`/`update_sequential`'s carry-forward pattern
  to amplitude-dispersion running statistics rather than the full amplitude history.
- **Added**: 2026-09-01 by scheduled scout run
- **Reconciled (2027-01-01 scheduled scout run)**: issue closure checked against the tree;
  no matching code found. Left DEFERRED with the discrepancy noted above instead of guessing.

### D22 — Confirm dolphin v0.43.2/v1.0.0 nodata-mask-intersection and NISAR-GSLC-HDF5 changes are real deltas beyond the v0.43.1 pin
- **Source**: researcher (dolphin GitHub Releases, v0.43.2 PR #759/#760/#761, v1.0.0 PR #762)
- **Issue**: #341 (enhancement-labeled, NOT backlog-ready)
- **Re-entry gate**: read the actual dolphin PR diffs for #759–#762 (this run's sandbox could only
  read the GitHub Releases one-line descriptions, not the diffs) and confirm each is a real
  behavioral delta from what dolphinRust already does at v0.43.1 parity.
- **Design sketch**: none yet — gated on reading the diffs. If confirmed real, the cheapest path
  is a targeted forward oracle against dolphin v0.43.2/v1.0.0 for just the nodata-mask and
  NISAR-GSLC-compressed-SLC behaviors (the project's established cheaper middle path vs. a full
  re-pin; see PLAYBOOK §Elevated questions #3).
- **Added**: 2027-01-01 by scheduled scout run

### D23 — Diffusion-model refinement on top of SNAPHU (UnwrapDiff family)
- **Source**: researcher (Song, Biggs, Achim, Popescu, Orrego, Anantrasirichai, "UnwrapDiff,"
  arXiv:2512.04749, submitted 2025-12-04)
- **Issue**: #342 (enhancement-labeled, NOT backlog-ready)
- **Re-entry gate**: (a) the full paper is read (blocked this run — arxiv.org unreachable,
  description sourced from secondary WebSearch snippets only) to confirm the method and the
  ~10% NRMSE claim against primary text, **and** (b) a reproducible, open-source reference
  implementation exists, **and** (c) it is validated on a real scene already in dolphinRust's own
  validation corpus against the existing native-unwrapper-vs-SNAPHU parity gate before any
  adoption is considered. A generative model sits awkwardly against this project's
  "contract test first, known analytic answer" methodology — the bar should be at least as high
  as D17's (GPU unwrap, now OUT OF SCOPE) gate was, not lower.
- **Design sketch**: none yet — gated on (a)–(c) above.
- **Added**: 2027-01-01 by scheduled scout run
- **New evidence (2027-01-01 scheduled scout run, same run, not sufficient to change the gate)**:
  the same author group has a follow-up, Song, Biggs et al., "An InSAR Phase Unwrapping Framework
  for Large-Scale and Complex Events," arXiv:2603.21378 (submitted 2026-03-22), extending the
  diffusion approach specifically to near-fault coseismic discontinuities at scale — the same
  problem family as D16 (spurt-style 3D unwrapping, OUT OF SCOPE below; Houston-stack
  fault-discontinuity evidence there was under the 20% reopen threshold). Also found, as a
  counter-signal worth weighing when (a)–(c) are eventually attempted: Anantrasirichai et al.
  (different venue), "When Less Is More: Simplicity Beats Complexity for Physics-Constrained InSAR
  Phase Unwrapping," arXiv:2605.00896 — an argument against adding generative-model complexity to
  unwrapping that directly bears on whether this gate is worth pursuing at all. Neither paper was
  read in full this run; both are positioned as evidence to weigh, not new findings requiring a
  separate issue (same authors/problem family as #342, so folded in here rather than filed
  separately, per the dedup rule).

### D24 — Kalman-filter sequential/online displacement inversion (Instantaneous State InSAR)
- **Source**: researcher (Wang, Brouwer, van Leijen, Hanssen, "Instantaneous State InSAR," IEEE
  TGRS vol. 64 (2026), art. 5206214, DOI 10.1109/TGRS.2026.3681072 — peer-reviewed, not a preprint)
- **Issue**: #343 (enhancement-labeled, NOT backlog-ready)
- **Re-entry gate**: a design review weighing whether the RLS-equals-batch-least-squares
  equivalence (closed-form-checkable on a linear-Gaussian fixture, no oracle needed) gives a clean
  first contract, against the cost of a second inversion code path alongside the existing batch
  inverter — **and** a concrete measured case (existing NRT/`update_displacement` usage, or a
  future GroundPulse streaming case) where batch re-inversion's cost is an actual measured
  bottleneck, not a hypothetical one. Same shape as D12's (now SHIPPED, see below) original
  "needs a design review" gate — here it is the time-series-inversion ↔ sequential-ministack
  architectural boundary instead of the PS/DS one.
- **Design sketch**: none yet — needs the design review; if it proceeds, RLS-equals-batch-LS
  under linear-Gaussian noise is the natural first contract test, before touching
  `update_sequential`.
- **Added**: 2027-01-01 by scheduled scout run

## SHIPPED

### D19 — Richer edge-cost model for the native unwrapper (joint phase-gradient + coherence)
- **Source**: researcher + competitive, independently (Whirlwind / ISCE3, Huang et al.,
  arXiv:2609.36267)
- **Issue**: #149 (enhancement-labeled at write time)
- **Gate result**: confirmed and shipped. `dolphin-unwrap/src/native/cost.rs` now derives directed
  edge costs from both the wrapped phase gradient (deviation from a box-smoothed local slope) and
  the CRLB interferometric-phase precision `γ²/(1−γ²)`, matching the joint cost-model shape the
  entry was gated on.
- **Design sketch**: as originally sketched — the existing CRLB-only `native/cost.rs` extended
  with the gradient term, no new trait seam needed.
- **Added**: 2026-10-01 by scheduled scout run
- **Shipped**: PR #260, "fix(unwrap): native MCF edge cost sees the phase gradient (#149)"
- **Reconciled**: 2027-01-01 scheduled scout run (ledger still listed this as DEFERRED after it
  had already shipped)

### D10 — Adaptive (data-driven) ministack partitioning
- **Source**: researcher (Wang et al. 2025, IJAEOG v139, S1569843225001992)
- **Issue**: #108
- **Gate result**: built as an alternative `MiniStackPlanner` path, off by default, without the
  PLAYBOOK §Elevated questions #2 prerequisite this entry's gate named being formally closed in
  the ledger (that question's thread stayed open in PLAYBOOK.md). Flagging, not reverting: the
  code exists, is off by default, and has its own contract tests (`adaptive_partition_contract.rs`)
  — moved here as a factual "shipped" record, not an endorsement that the gate was honored.
- **Design sketch**: `dolphin-stack/src/adaptive.rs` — Otsu's-algorithm coherence-matrix
  partitioning, config-gated, validated against the fixed-size planner's existing contracts.
- **Added**: 2026-09-01 by scheduled scout run
- **Shipped**: PR #319, "feat(stack): plan variable-size ministacks from an Otsu coherence
  partition"
- **Reconciled**: 2027-01-01 scheduled scout run

### D11 — Complex-elliptical-model SHP selection
- **Source**: researcher (Yao, Frery, Balz, arXiv:2509.12700)
- **Issue**: #109
- **Gate result**: built as a shape-consistency refinement layered on top of the existing
  GLRT/KS selection (not a third standalone `ShpMethod`, as originally sketched) — narrower than
  the original design sketch but matching this entry's underlying gap.
- **Design sketch (as shipped)**: `dolphin-shp/src/shape.rs::glrt_shape` — after Tyler's
  fixed-point shape estimate of the complex angular central Gaussian, re-tests each GLRT-selected
  neighbor and keeps the shape-consistent subset; pinned by closed-form Tyler/Imhof-integral
  fixtures.
- **Added**: 2026-09-01 by scheduled scout run
- **Shipped**: `crates/dolphin-shp/src/shape.rs` (issue #109), research note
  `md/research/shp-complex-elliptical-2026-10.md`
- **Reconciled**: 2027-01-01 scheduled scout run

### D12 — Sequential joint-scatterer (PS+DS unified) estimation
- **Source**: researcher (S-JSInSAR, Remote Sensing 18(2):329, 2026, doi:10.3390/rs18020329)
- **Issue**: #110 — was flagged "high bar, scope-only, do not commit without the gate"
- **Gate result**: not met as originally written (no evidence dolphin/MintPy/ISCE3/the OPERA
  DISP-S1 SAS adopted a joint PS+DS estimator, and no decorrelation-bias measurement was run). A
  related but distinct capability shipped instead: **a second scatterer in the same pixel**
  (`timeseries_options.separate_scatterers`, CHANGELOG `[Unreleased]`) — the second eigenvector of
  the pixel's covariance (CAESAR) gives a second scatterer's height/power with its own rate and
  seasonal fit, alongside the dominant scatterer's `dem_error.tif`. This addresses multi-scatterer
  mixing within one pixel, not a unified PS/DS *selection* estimator across pixels — narrower than
  D12's original scope, but the closest thing in the tree to its motivating concern. Moved here as
  a factual record rather than left stale under DEFERRED; the original joint-PS+DS question (if
  still live) would need a fresh issue.
- **Design sketch**: none (D12 itself was never designed; CAESAR is a separate, already-built
  feature — see `dolphin-phaselink/src/tomography.rs`, `dolphin-workflows/src/tomography.rs`).
- **Added**: 2026-09-01 by scheduled scout run
- **Shipped (adjacent capability)**: CAESAR second-scatterer decomposition, CHANGELOG
  `[Unreleased]` / `tomography.rs`
- **Reconciled**: 2027-01-01 scheduled scout run

### D14 — Full DEM identity (dataset, DSM/DTM, vertical accuracy, validity epoch) in provenance
- **Source**: inbound (cross-repo signal, `../eo`#483 — Table 5 processing-provenance
  audit, DEM sub-items not closed by #118)
- **Issue**: #131
- **Gate result**: confirmed — shipped as the caller-asserted DEM product identity, matching
  sketch option (a) (`CorrectionOptions.dem_product`-shaped struct passed through into
  provenance), not option (b).
- **Design sketch**: as shipped — see PR #326.
- **Added**: 2026-09-14 by scheduled scout run
- **Shipped**: PR #326, "feat(provenance): record the caller-asserted DEM product identity"
- **Reconciled**: 2027-01-01 scheduled scout run

### D18 — StaMPS-style iterative PS-selection refinement and proximity weeding
- **Source**: competitive (StaMPS)
- **Issue**: #148
- **Gate result**: built as an opt-in refinement pass, matching the original design sketch.
- **Design sketch**: as shipped — `dolphin-ps/src/stamps.rs`, `ps_options`-gated iterative
  refinement with spatial-proximity weeding on the final candidate set.
- **Added**: 2026-10-01 by scheduled scout run
- **Shipped**: PR #328, "feat(ps): add StaMPS-style iterative PS selection and proximity weeding
  as a research layer"
- **Reconciled**: 2027-01-01 scheduled scout run

### D20 — Gaussian-weighted multilook SHP method with ENL quality metric
- **Source**: researcher (isce-framework/dolphin v0.42.8, PR #734/follow-up, commits
  `2d0aa18`/`dc5e928`)
- **Issue**: #177
- **Gate result**: confirmed and shipped as a new `dolphin-shp` module, matching the design
  sketch (fixed 2D Gaussian neighbor weights, Kish's-formula effective-number-of-looks).
- **Design sketch**: as shipped — `dolphin-shp/src/gaussian.rs`.
- **Added**: 2026-11-01 by scheduled scout run
- **Shipped**: PR #330, "feat(shp): add Gaussian-weighted multilook covariance and Kish ENL as a
  research layer"
- **Reconciled**: 2027-01-01 scheduled scout run

### D2 — External-TEC-free (split-spectrum) ionospheric correction
- **Source**: competitive + ecosystem (MintPy split-spectrum; Earth Planets and Space 2025
  practical-recipe paper)
- **Issue**: #23 (closed 2026-08-10, gate checked and NOT met at the time)
- **Gate result**: the precondition tracked since 2026-09-01 (real NISAR L-band data flowing) is
  now moot — the method itself shipped. `correction_options.split_spectrum_ionosphere` is the
  production NISAR ionosphere path (DISP-NI's method, not the original MintPy-recipe design
  sketch): the side band runs through the whole displacement workflow, each date's two
  displacements split into dispersive/non-dispersive parts, smoothed per
  `split_spectrum_smoothing_m` or DISP-NI's 5-pixel default, masked to pixels inside both bands'
  validity masks. The per-pair 10 km low-pass alternative this entry originally sketched was
  built and then removed when the NISAR ionosphere path was brought to DISP-NI parity.
- **Design sketch**: superseded by the DISP-NI split-spectrum method actually shipped — see
  `correction_options.split_spectrum_ionosphere` (`dolphin-corrections`/`dolphin-workflows`).
- **Added**: 2026-08-01 by scheduled scout run
- **Shipped**: PR #324 ("fix(nisar): report an unsolved split-spectrum ionosphere as not
  applied"), PR #339 ("Smooth the NISAR ionosphere over kilometres, from pixels both bands
  measured"), and the broader NASA/JPL stage-by-stage conformance pivot (PR #337)
- **Reconciled**: 2027-01-01 scheduled scout run (ledger was stale — this gate was overtaken by
  the project's own NISAR ionosphere work rather than closed explicitly)

## OUT OF SCOPE

### D7 — NISAR azimuth-block splitting for parallel full-frame processing
- **Source**: researcher (isce-framework/dolphin PR #717 + #723, merged 2026-06, unreleased on
  `main`)
- **Issue**: #105 (closed `not_planned`)
- **Disposition**: gate confirmed unmet — full-frame NISAR processing already uses per-pixel
  `rayon` parallelism plus the existing haloed block-tiling scheme (`StridedBlockManager`), so the
  specific bottleneck this entry named (single-block wall-clock/memory at full-frame scale) has
  its own answer in the tree already.
- **Re-entry gate**: unchanged — a real full-frame NISAR GSLC processing case exists where
  single-block wall-clock or memory is measured as an actual bottleneck the existing tiling
  doesn't address.
- **Added**: 2026-09-01 by scheduled scout run
- **Closed locally**: 2027-01-01 scheduled scout run

### D8 — COFI-PL sequential covariance-fitting phase linking (third estimator)
- **Source**: researcher (El Hajjar et al., arXiv:2502.09248 / arXiv:2403.08646)
- **Issue**: #106 (closed `completed`)
- **Disposition**: built as an opt-in research estimator (PR #322), then removed in the NASA/JPL
  stage-by-stage conformance pivot (PR #337, CHANGELOG `[Unreleased]` → Removed: "COFI-PL ...")
  because dolphin itself has no equivalent estimator and the project recommitted to strict parity
  over speculative additions. `dolphin-phaselink/src/estimator.rs` now has no COFI-PL variant.
  This is the gate's original condition resolving in the negative, not a new decision: "dolphin
  adopts an equivalent estimator" never happened.
- **Re-entry gate**: unchanged — dolphin adopts an equivalent estimator (parity target + oracle),
  or an independent benchmark on a real dolphinRust-validated scene shows EVD/EMI's bias/variance
  is measurably worse than COFI-PL's reported numbers.
- **Added**: 2026-09-01 by scheduled scout run
- **Closed locally**: 2027-01-01 scheduled scout run (shipped 2026-12-22 as PR #322, removed
  2026-12-29 as part of PR #337)

### D13 — NSBAS-style temporal-smoothness gap-bridging inversion
- **Source**: competitive (LiCSBAS `LiCSBAS13_sb_inv.py`, NSBAS / Lopez-Quiroz et al. 2009)
- **Issue**: #111 (closed `completed`)
- **Disposition**: built as an opt-in second-derivative smoothness term (PR #323), then removed
  in PR #337 (CHANGELOG `[Unreleased]` → Removed: "... temporal smoothness ...") — dolphin/DISP-S1
  has no NSBAS equivalent, and the pivot stripped additions without a parity target.
- **Re-entry gate**: unchanged — a real production interferogram network (GNSS harness or
  GroundPulse run) shows a rank-deficient or gap-degraded inversion that denser network
  construction (`max_bandwidth`) cannot practically resolve.
- **Added**: 2026-09-01 by scheduled scout run
- **Closed locally**: 2027-01-01 scheduled scout run (shipped 2026-12-22 as PR #323, removed
  2026-12-29 as part of PR #337)

### D15 — Estimator-agnostic heuristic quality coefficients
- **Source**: researcher (Heimpel, Hajnsek, Frey, arXiv:2510.24512)
- **Issue**: #145 (closed `completed`)
- **Disposition**: built as a new module (PR #327), then removed in PR #337 (CHANGELOG
  `[Unreleased]` → Removed: "heuristic quality") — no parity target ever adopted an equivalent
  coefficient, and no real-scene disagreement was measured before the pivot stripped it.
- **Re-entry gate**: unchanged — dolphin or a peer tool (MintPy, ISCE3) adopts an equivalent
  coefficient as a parity target, or a real dolphinRust-validated scene shows
  CRLB/temporal-coherence/closure-phase disagreeing with observed reliability in a way one of the
  paper's three coefficients would plausibly resolve.
- **Added**: 2026-10-01 by scheduled scout run
- **Closed locally**: 2027-01-01 scheduled scout run (shipped 2026-12-23 as PR #327, removed
  2026-12-29 as part of PR #337)

### D16 — spurt-style joint spatiotemporal (3D) unwrapping
- **Source**: competitive (isce-framework/spurt) + inbound (issue #138 production evidence)
- **Issue**: #146 (closed `completed`/DEFER)
- **Disposition**: the Houston-stack reopen condition was re-checked and stayed unmet — measured
  valid-fraction loss there is ~1.1 percentage points, far under the 20% threshold this entry's
  gate used to justify a clean-room joint spatiotemporal solver over issue #139's (loop-closure
  integer-correction) cheaper path.
- **Re-entry gate**: unchanged — a design review weighing issue #139's approach, once built and
  measured, against the complexity of a clean-room 3D solver; the `UnwrapBackend` trait seam
  stays unused until that review.
- **Added**: 2026-10-01 by scheduled scout run
- **Closed locally**: 2027-01-01 scheduled scout run

### D17 — GPU-accelerated unwrap solve
- **Source**: competitive (PyGMTSAR) + inbound (issue #104 bottleneck measurement)
- **Issue**: #147 (closed `completed`/REJECT)
- **Disposition**: both recommended CPU-solver arms shipped and outperformed the original
  bottleneck instead: the network-simplex solver (PR #204/#161, thread-indexed spanning tree) and
  the opt-in whirlwind backend (PR #226/#169). No GPU unwrap path was built; the CPU path closed
  the gap this entry was gated on.
- **Re-entry gate**: unchanged — a feasibility spike reads PyGMTSAR's actual unwrap algorithm and
  assesses whether dolphinRust's network-simplex MCF, or an alternative GPU-amenable formulation,
  could realize a comparable win without regressing the tiling/dense-parity contracts.
- **Added**: 2026-10-01 by scheduled scout run
- **Closed locally**: 2027-01-01 scheduled scout run

### D21 — Opt-in integer LAD inversion refinement with shared-threshold rounding
- **Source**: researcher (isce-framework/dolphin v0.42.8, PR #743, `docs/integer-ambiguities.md`)
- **Issue**: #178 (closed `completed`)
- **Disposition**: built as a post-solve refinement (PR #263), then removed in PR #337
  (CHANGELOG `[Unreleased]` → Removed: "integer ambiguities") — dolphin's own v0.43.1 pin target
  has no equivalent at the DISP-S1 production settings the pivot standardized on.
- **Re-entry gate**: unchanged — a production AOI or the existing GNSS/Houston validation stacks
  show dolphinRust's continuous LAD leaving residual non-integer-cycle noise this rounding
  refinement would plausibly resolve, or a targeted forward-oracle run against dolphin v0.42.8's
  `invert_stack_l1_integer` validates the algorithm before re-adopting it.
- **Added**: 2026-11-01 by scheduled scout run
- **Closed locally**: 2027-01-01 scheduled scout run (shipped as PR #263, removed 2026-12-29 as
  part of PR #337)

### D4 — Possible output-grid geometry ambiguity under asymmetric strides
- **Source**: inbound (cross-repo signal, `../eo`#277 — P1 production incident, unconfirmed hypothesis)
- **Issue**: #26 (closed 2026-08-09 — gate resolved away from dolphinRust)
- **Disposition**: `../eo`#277's own resolution (closed 2026-08-03) states the root cause
  as "fixed by rebuilding the AOI water mask from the authoritative CSLC output grid" — the
  eo-side branch of the gate, not dolphinRust's output-grid geometry math. The re-entry
  condition ("...and it points at dolphinRust's own output-grid/analysis-domain geometry as
  the actual locus") was not met, so no dolphinRust bug was built. Residual test coverage
  was added anyway: `crates/dolphin-core/tests/blocks_contract.rs` gained the exact
  `{y:1, x:2}` override from eo#277 and its transpose `{y:6, x:3}` (`dfdfeb1`) — both pass
  all three block-manager invariants, independently confirming the bug was never here.
- **Re-entry gate**: a future incident's reproduction points at dolphinRust's own
  output-grid/analysis-domain geometry math (not `../eo`'s water-mask/geotransform
  derivation) as the actual locus.
- **Added**: 2026-08-03 by scheduled scout run
- **Closed locally**: 2026-08-09 after eo-side root-cause resolution
- **Reconciled**: 2026-08-31 scheduled scout run (ledger was stale — resolution on
  2026-08-09 was never reflected here)

### D5 — ERA5-based tropospheric delay as a dolphinRust correction source
- **Source**: inbound (cross-repo signal, `../eo`#238, itself sourced from an ecosystem scan)
- **Issue**: #41 (close as out of scope in this repository)
- **Intake IDs**: EO-238-ARCH, DR-041
- **Disposition**: `../eo`#238 was closed by `../eo`#379 as superseded by open
  `../eo`#188. The successor constrains any future correction to eo's wrapper chain or an
  upstream pointer bump, never a local dolphinRust implementation. Do not scope an
  `era5_troposphere` module here.
- **Re-entry gate**: eo explicitly reverses that boundary and selects a per-pixel dolphinRust
  layer, and both source papers (PMC11819746 and ScienceDirect S0273117726001419) are read in
  full and show that the power-law+ERA5 estimate is reproducible from ERA5 alone without the
  proprietary Beijing GNSS-ZTD-gradient enhancement.
- **Added**: 2026-08-10 by scheduled scout run
- **Closed locally**: 2026-08-17 after eo ownership resolution

## SHIPPED (earlier runs)

### D6 — Expose orbit ephemeris class (POE/RESORB) for processing provenance
- **Source**: inbound (cross-repo signal, `../eo`#483 — Table 5 processing-provenance audit)
- **Issue**: #57
- **Gate result**: confirmed — `dolphin-io::cslc_metadata` already reads
  `/metadata/orbit/orbit_type` directly (added alongside the module's existing
  `/identification` and orbit-state-vector readers); no separate
  `processing_information/inputs/orbit_files` group was needed. Classification lives in
  `dolphin-workflows::provenance` (`read_cslc_orbit_type` → `POEORB`→`precise`,
  `RESORB`→`restituted`, case-insensitive, cross-granule consistency checked, unknown/mixed
  values kept explicit and non-fatal).
- **Design sketch**: as originally sketched — small `dolphin-io` reader plus a
  `dolphin-workflows::provenance` classification step, keeping the module's IO-only /
  interpretation-elsewhere split. Geometry-provenance artifact schema bumped to
  `dolphinrust-geometry-provenance/4` (prior `/2`/`/3` remain deserializable).
- **Added**: 2026-08-24 by scheduled scout run
- **Shipped**: 2026-08-24 by manual contract-first implementation (PR #63, `853cc5e`)
- **Reconciled**: 2026-08-31 scheduled scout run (ledger was stale — issue closure on
  2026-08-10 was never reflected here)

### D3 — Automated loop-closure QC gate for unwrap-network errors
- **Source**: competitive (LiCSBAS)
- **Issue**: #24
- **Gate result**: design review confirmed the gap — wrapped-domain closure phase is
  mathematically blind to whole-cycle (2π) unwrap errors (`.arg()` discards them by
  construction), and the existing conncomp labels give correction granularity + a free
  prefilter but no cross-interferogram/network-loop signal, so new machinery was needed.
- **Design sketch**: `dolphin-timeseries::loop_closure` closes every network triangle on
  the unwrapped stack; residual `φ_ij + φ_jk − φ_ik` ≈ 0 for a good unwrap and ±2πn for an
  error. Masks failing pixels across every interferogram before the SBAS solve, gated by
  `timeseries_options.mask_unwrap_loop_errors` (off by default). Emits
  `loop_closure_bad_count.tif` / `loop_closure_worst_cycles.tif`. Noted scope finding: a
  single-reference network has no loops (no-op, warns not errors) — ties to issue #36's
  over-determined-network conclusion and dolphin v0.42's nearest-3 default (issue #25).
- **Added**: 2026-08-01 by scheduled scout run
- **Shipped**: 2026-08-09 by manual contract-first implementation (`dfdfeb1`)
- **Note (2027-01-01 scheduled scout run)**: the config knob this entry shipped
  (`mask_unwrap_loop_errors`/`correct_unwrap_loop_errors`) was itself removed by PR #337's
  NASA/JPL conformance pivot (CHANGELOG `[Unreleased]` → Removed: "loop-closure masking and
  correction") — dolphin/DISP-S1 has no such step. Left under SHIPPED rather than moved to OUT
  OF SCOPE because the underlying `loop_closure` QC module and its re-entry value as a
  diagnostic are a separate question from whether the pipeline-wired masking option should
  exist; flagging for a maintainer to confirm intent rather than reinterpreting it unasked.

### D1 — Degenerate all-non-finite input window silently yields temporal_coherence=1.0 / displacement=0.0
- **Source**: inbound (cross-repo signal, `../eo` `dolphin-safety-report.md` Finding #2)
- **Issue**: #8
- **Gate result**: pinned dolphin v0.35.0 raises `PhaseLinkRuntimeError` when any SLC date is
  all NaN (`oracle/check_all_nan_v035.py`), so this is a direct parity fix rather than a
  forward divergence.
- **Design sketch**: `dolphin-phaselink/src/covariance.rs::finite_or_zero` +
  `coherence_entry` (AMP_FLOOR underflow → 0+0j matrix) combined with
  `quality.rs::temp_coh_single`/`pair_diff` (phase-only, `arg(0+0j)==0.0`) reproduces the
  observed 1.0/0.0 exactly. The phase-link entry now rejects an all-non-finite acquisition
  before covariance estimation while preserving partially valid masking.
- **Added**: 2026-07-20 by scheduled scout run
- **Shipped**: 2026-07-21 by manual contract-first implementation
