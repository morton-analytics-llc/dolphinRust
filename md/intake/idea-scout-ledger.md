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

### D2 — External-TEC-free (split-spectrum) ionospheric correction
- **Source**: competitive + ecosystem (MintPy split-spectrum; Earth Planets and Space 2025 practical-recipe paper)
- **Issue**: #23 (closed 2026-08-10, gate checked and NOT met — closed as "deferred with
  the gate unchanged" rather than left open; this ledger entry is the live record)
- **Re-entry gate**: a real scene is found where IONEX/GNSS TEC coverage is missing or
  demonstrably insufficient, OR the real multi-date NISAR validation work (ROADMAP.md's
  "NISAR calibrated-data timing" external gate) surfaces an ionospheric residual large
  enough to justify a second correction path. Still unmet as of 2026-09-01 — see new
  evidence below; no NISAR validation run and no real-data IONEX shortfall reported since
  #23 was closed.
- **Design sketch**: analytic fixture with injected sub-band ionospheric phase ramp;
  recover known TEC/delay via split-spectrum estimator; additive fallback/cross-check to
  the existing IONEX path in `dolphin-corrections::ionosphere`, off by default.
- **Added**: 2026-08-01 by scheduled scout run
- **Reconciled**: 2026-08-31 scheduled scout run (ledger was stale — issue closure on
  2026-08-10 was never reflected here)
- **New evidence (2026-09-01 scheduled scout run, not sufficient to close the gate)**:
  NISAR L-band data is now flowing — calibrated observations from acquisitions on/after
  2026-06-17 are at the ASF DAAC, with provisional L-band products released 2026-07-20
  explicitly flagged by the mission as more uncertain at higher latitudes "where
  ionospheric variability" is higher. NISAR's built-in dual sub-bands are architecturally
  suited to the split-spectrum method, and a practical-recipe paper targeting NISAR
  specifically now exists (Earth Planets and Space, doi:10.1186/s40623-025-02206-9,
  2025-06). This is evidence the *precondition* for the gate (real NISAR data existing)
  is now met, but the gate itself requires an actual multi-date NISAR validation run
  surfacing a measured ionospheric residual, or a real scene with demonstrated IONEX/GNSS
  shortfall — neither has happened yet. No new issue opened; re-check at the next
  scheduled run once NISAR validation work (if any) produces a residual measurement.

### D8 — COFI-PL sequential covariance-fitting phase linking (third estimator)
- **Source**: researcher (El Hajjar et al., arXiv:2502.09248 / arXiv:2403.08646)
- **Issue**: #106
- **Re-entry gate**: dolphin adopts an equivalent estimator (parity target + oracle), OR
  an independent benchmark on a real dolphinRust-validated scene (e.g. MMX1/ICMX) shows
  EVD/EMI's bias/variance is measurably worse than the paper's reported COFI-PL numbers.
- **Design sketch**: new estimator variant in `dolphin-phaselink/src/estimator.rs`
  alongside `FixedEstimatorBranch::{Evd,Emi}`; analytic fixture first, then the paper's
  own real-data statistics as a secondary check (no dolphin oracle exists for this).
- **Added**: 2026-09-01 by scheduled scout run
- **New evidence (2026-10-01 scheduled scout run, not sufficient to change the gate)**:
  the same author group published a sequential/streaming extension — El Hajjar, Ginolhac,
  Yan, El Korso, "Sequential Covariance Fitting for InSAR Phase Linking,"
  arXiv:2502.09248 / IEEE TGRS 2025 — using KL-divergence and Frobenius-norm objectives
  designed to fold in new acquisitions block-by-block without refitting the whole
  covariance. This variant is conceptually closer to dolphinRust's own NRT
  incremental-ministack architecture (`run_sequential_resumable`/`update_sequential`)
  than the original static COFI-PL paper this entry was opened against. No new issue
  opened — if D8's gate is ever met, prefer this sequential variant as the reference,
  not the original.

### D9 — Incremental PS amplitude-dispersion updates + small-stack quality metrics
- **Source**: researcher (Staniewicz et al., arXiv:2511.12051 — dolphin's own lead-author team)
- **Issue**: #107
- **Re-entry gate**: dolphin ships either refinement in a release, giving a concrete
  algorithm and oracle to validate against.
- **Design sketch**: extend `MiniStackPlanner`/`update_sequential`'s carry-forward pattern
  to amplitude-dispersion running statistics rather than the full amplitude history.
- **Added**: 2026-09-01 by scheduled scout run

### D10 — Adaptive (data-driven) ministack partitioning
- **Source**: researcher (Wang et al. 2025, IJAEOG v139, S1569843225001992)
- **Issue**: #108
- **Re-entry gate**: a real production AOI with heterogeneous coherence regimes shows
  fixed `ministack_size` measurably underperforming an adaptive partition **and**
  PLAYBOOK §Elevated questions #2 (ministack/tile partitioning vs. the bit-identical
  tiled/whole contract) has been answered.
- **Design sketch**: alternative `MiniStackPlanner` path using Otsu's-algorithm
  coherence-matrix partitioning, config-gated, validated against the fixed-size planner's
  existing contract tests before enabling adaptivity.
- **Added**: 2026-09-01 by scheduled scout run

### D11 — Complex-elliptical-model SHP selection
- **Source**: researcher (Yao, Frery, Balz, arXiv:2509.12700)
- **Issue**: #109
- **Re-entry gate**: a production AOI with mixed urban/vegetated terrain shows GLRT/KS
  SHP selection producing PS/DS density anomalies or clustering issues this method would
  plausibly fix.
- **Design sketch**: third `shp_method` in `dolphin-shp` driven by the complex angular
  central Gaussian distribution, plus a non-Rayleigh phase estimator variant.
- **Added**: 2026-09-01 by scheduled scout run

### D12 — Sequential joint-scatterer (PS+DS unified) estimation
- **Source**: researcher (S-JSInSAR, Remote Sensing 18(2):329, 2026, doi:10.3390/rs18020329)
- **Issue**: #110 — high bar, scope-only, do not commit without the gate
- **Re-entry gate**: dolphin/MintPy/ISCE3/the OPERA DISP-S1 SAS adopts a joint PS+DS
  estimator (parity target), OR dolphinRust's separate PS/DS pipeline is shown on real
  data to have decorrelation bias or redundant compute a joint estimator would fix.
- **Design sketch**: none yet — needs a design review given the Phase 1↔Phase 3
  architectural boundary it crosses; do not scaffold ahead of the gate.
- **Added**: 2026-09-01 by scheduled scout run

### D13 — NSBAS-style temporal-smoothness gap-bridging inversion
- **Source**: competitive (LiCSBAS `LiCSBAS13_sb_inv.py`, NSBAS / Lopez-Quiroz et al. 2009)
- **Issue**: #111
- **Re-entry gate**: a real production interferogram network is shown (GNSS harness or
  GroundPulse run) to have a rank-deficient or gap-degraded inversion that denser network
  construction (`max_bandwidth`) cannot practically resolve.
- **Design sketch**: second-derivative temporal-smoothness regularization term added to
  the existing L2 design-matrix assembly in `dolphin-timeseries`, config-gated, off by
  default (dolphin has no NSBAS equivalent).
- **Added**: 2026-09-01 by scheduled scout run

### D14 — Full DEM identity (dataset, DSM/DTM, vertical accuracy, validity epoch) in provenance
- **Source**: inbound (cross-repo signal, `../eo`#483 — Table 5 processing-provenance
  audit, DEM sub-items not closed by #118)
- **Issue**: #131 (enhancement-labeled, NOT yet backlog-ready)
- **Re-entry gate**: a real production run needs this field surfaced in a customer-facing
  or compliance report (GroundPulse's report generator has a concrete field to populate),
  forcing the config-vs-eo-side design question below to get answered — or eo's own #483
  gets a maintainer ruling on where DEM product identity should be authored/carried.
- **Design sketch**: none yet — depends on the gate; candidate shapes are (a) a new
  `CorrectionOptions.dem_product` struct (`name`, `dsm_or_dtm`, `vertical_accuracy_m`,
  `validity_epoch`) passed through verbatim into `GeometryProvenance`, or (b) no
  dolphinRust change at all — eo carries DEM product identity in its own
  `DolphinBuildIdentityV1` keyed by the DEM file path/hash instead. Grid spacing and
  vertical datum (the fields recoverable from the raster's own geotransform/CRS) already
  shipped in #118 — this entry is only the remaining, non-derivable product-metadata
  fields.
- **Added**: 2026-09-14 by scheduled scout run

### D15 — Estimator-agnostic heuristic quality coefficients
- **Source**: researcher (Heimpel, Hajnsek, Frey, arXiv:2510.24512)
- **Issue**: #145 (enhancement-labeled, NOT backlog-ready)
- **Re-entry gate**: dolphin or a peer tool (MintPy, ISCE3) adopts an equivalent
  coefficient as a parity target, OR a real dolphinRust-validated scene (MMX1/ICMX or
  the Houston stack) shows CRLB/temporal-coherence/closure-phase disagreeing with
  observed reliability in a way one of the paper's three coefficients would plausibly
  resolve.
- **Design sketch**: new module in `dolphin-phaselink` alongside `crlb.rs`/`closure.rs`,
  fed from the per-pixel coherence matrix already computed in `link_fused`; analytic
  fixture first (the paper's own closed-form bounds).
- **Added**: 2026-10-01 by scheduled scout run

### D18 — StaMPS-style iterative PS-selection refinement and proximity weeding
- **Source**: competitive (StaMPS)
- **Issue**: #148
- **Re-entry gate**: a production AOI with mixed urban/high-PS-density terrain shows the
  current single-pass D_A<0.25 threshold producing PS density or spatial-clustering
  issues this method would plausibly fix.
- **Design sketch**: optional iterative refinement pass in `dolphin-ps` gated by a new
  `ps_options` flag — relaxed D_A start, phase-stability tightening, spatial-proximity
  weeding on the final candidate set.
- **Added**: 2026-10-01 by scheduled scout run

### D20 — Gaussian-weighted multilook SHP method with ENL quality metric
- **Source**: researcher (isce-framework/dolphin v0.42.8, PR #734 "Add Gaussian multilooking
  option for phase linking" + follow-up "Fix ENL weighting for GAUSSIAN SHP" — verified by
  cloning dolphin and reading the actual commits, `2d0aa18`/`dc5e928`)
- **Issue**: #177 (enhancement-labeled, NOT backlog-ready)
- **Re-entry gate**: a production AOI shows GLRT/KS SHP selection producing PS/DS density or
  spatial-clustering issues a fixed-weight Gaussian method would plausibly fix (same shape as
  D11/D18's gates), OR a targeted forward-oracle run against dolphin v0.42.8 validates the new
  method's actual output before adopting it.
- **Design sketch**: third `ShpMethod` variant in `dolphin-shp`/`dolphin-core::config` alongside
  Glrt/Ks/Rect; fixed 2D Gaussian neighbor weights feeding a float-weight generalization of the
  covariance kernel's existing boolean SHP-mask path; new effective-number-of-looks (Kish's
  formula) quality output for weighted methods, replacing a raw neighbor count.
- **Added**: 2026-11-01 by scheduled scout run

### D21 — Opt-in integer LAD inversion refinement with shared-threshold rounding
- **Source**: researcher (isce-framework/dolphin v0.42.8, PR #743 "Add opt-in integer LAD
  inversion with shared-threshold rounding", `docs/integer-ambiguities.md` — verified by cloning
  dolphin and reading the actual commit, `d1b28a4`)
- **Issue**: #178 (enhancement-labeled, NOT backlog-ready)
- **Re-entry gate**: a production AOI or the existing GNSS/Houston validation stacks show
  dolphinRust's continuous LAD (`TimeseriesMethod::L1`, already dolphin's own default) leaving
  residual non-integer-cycle noise at unwrap-ambiguity-prone pixels/edges this rounding
  refinement would plausibly resolve, OR a targeted forward-oracle run against dolphin v0.42.8's
  `invert_stack_l1_integer` validates the algorithm before adopting it.
- **Design sketch**: post-solve refinement appended to the existing ADMM/LAD path in
  `dolphin-timeseries/src/inversion.rs` — after convergence, derive one shared rounding
  threshold per dolphin's non-increasing-objective proof on integer-structured inputs; reject
  disconnected/non-integer network inputs the same way dolphin does; off by default, bit-identical
  output when disabled.
- **Added**: 2026-11-01 by scheduled scout run

### D22 — ISCE3 unwrap preprocessing: multiple mask types (isce-framework/isce3 PR #288)
- **Source**: competitive (isce-framework/isce3, release `R05.03.0`/`v0.25.18`, 2026-09-24,
  verified against the releases page: PR #288 "Support multiple preprocessing mask types for
  unwrap", alongside PR #367 adding a native whirlwind unwrap backend in the same release)
- **Issue**: #267 (enhancement-labeled, NOT backlog-ready)
- **Re-entry gate**: PR #288's actual diff is read (release notes give only the PR title, not
  the mask-type list or dispatch mechanics) to confirm ISCE3's pre-unwrap masking is genuinely
  richer than dolphinRust's current masking (every `UnwrapBackend` gates on a single
  correlation threshold; the separate `unwrap_options.run_interpolation` pre-unwrap stage
  masks on similarity-or-correlation but is a distinct code path, not an unwrap-backend mask
  type), **and** a production AOI shows a concrete case the single mask type mishandles.
- **Design sketch**: none yet — gated on reading the PR. Note this is a different axis from
  D19 (closed/shipped edge-*cost* model, #149): this is pre-unwrap *masking*, not the MCF
  solver's edge weighting.
- **Added**: 2026-12-01 by scheduled scout run

### D23 — Automatic earthquake-offset date detection (USGS ComCat) for the velocity step term
- **Source**: competitive (comet-licsar/LiCSBAS releases `v1.16`/`v1.17`, read directly:
  automatic or user-specified earthquake-date lookup via an optional `comcat` extra, feeding
  a per-pixel step offset or interferogram nulling at the inversion step)
- **Issue**: #268 (enhancement-labeled, NOT backlog-ready)
- **Re-entry gate**: a production run shows manually supplying `timeseries_options.
  velocity_step_dates` (shipped, issue #22) is a practical operational bottleneck — e.g. a
  frame-automation path where no human reviews the config per run before a coseismic event.
  Note dolphinRust's step term already handles the *math* once given a date (#22); the gap is
  narrower than #22's — only the date-sourcing step is missing, not the estimator.
- **Design sketch**: none yet — candidate shape is a USGS ComCat/earthquake-catalog lookup
  feeding `velocity_step_dates` automatically given the AOI bounding box and acquisition date
  range, upstream of the existing joint WLS fit; no changes needed inside `velocity_model.rs`
  itself.
- **Added**: 2026-12-01 by scheduled scout run

### D24 — Adaptive-neighborhood SHP sizing via a spatial phase coherence statistic
- **Source**: researcher (arXiv:2611.20125, "Spatial phase coherence and its applications to
  masking and adaptive neighborhood sizing in multitemporal InSAR", found 2026-11; only
  title/abstract-fragment snippets read — direct arXiv fetch was DNS-blocked this run)
- **Issue**: #269 (enhancement-labeled, NOT backlog-ready)
- **Re-entry gate**: the full paper is read (unread this run) to confirm the actual method and
  validation, **and** a production AOI shows `dolphin-shp`'s fixed-size GLRT/KS/Rect windows
  (plus still-deferred D20 Gaussian) producing PS/DS density or clustering issues an
  adaptively-sized neighborhood would plausibly fix (same evidentiary shape as D11/D18/D20).
- **Design sketch**: none yet — gated on reading the paper in full. Distinct axis from D11
  (different *test distribution*, same fixed window) and D18 (iterative *refinement* of a
  fixed-size candidate set) — this is adaptive window *sizing* itself, from a per-pixel
  coherence statistic.
- **Added**: 2026-12-01 by scheduled scout run

## SHIPPED

### D19 — Richer edge-cost model for the native unwrapper (joint phase-gradient + coherence)
- **Source**: researcher + competitive, independently (Whirlwind / ISCE3, Huang et al.,
  arXiv:2609.36267)
- **Issue**: #149
- **Gate result**: the full paper was read; gate (a) met. Gate (b) confirmed on the dense
  synthetic/real goldens: the old coherence-only cost misrouted cuts through coherent steep
  slopes (0.38–72% wrong depending on gradient/coherence), and a per-edge `+1`/`-1` first-unit
  marginal of the smooth (Gaussian) cost about the 7×7 box-mean wrapped slope, weighted by the
  existing CRLB precision, brought disagreement to ≤0.025% (contract
  `native_gradient_cost_contract`) and the committed dense CI scene to 0%.
- **Design sketch**: as sketched — new edge-cost term in `dolphin-unwrap/src/native/cost.rs`,
  combined multiplicatively with the existing CRLB-precision weight; Whirlwind's own
  Carballo/Touzi cost was measured and rejected (worse on the dense scenes) — only the
  phase-gradient *axis* of the idea was adopted, not Whirlwind's specific formula.
- **Added**: 2026-10-01 by scheduled scout run
- **Shipped**: 2026-11-28 by manual contract-first implementation (issue #149 closed
  completed; `fix(unwrap): native MCF edge cost sees the phase gradient (#149)`, `9b981a1`,
  PR #260)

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
- **Reconciled**: 2026-08-31 scheduled scout run (ledger still listed this as DEFERRED
  after it had already shipped and closed)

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

## OUT OF SCOPE

### D7 — NISAR azimuth-block splitting for parallel full-frame processing
- **Source**: researcher (isce-framework/dolphin PR #717 + #723, merged 2026-06)
- **Issue**: #105 (closed 2026-11-23, `not_planned`)
- **Disposition**: the gap dolphin's PR fixes (a Python `ProcessPoolExecutor` dispatching by
  burst, so a burst-less NISAR frame ran single-worker) does not exist in dolphinRust.
  dolphinRust parallelizes inside each kernel over output pixels via rayon
  (`covariance.rs`, `fused.rs`, `estimator.rs`, `glrt.rs`, `dolphin-ps/src/lib.rs`), so a
  single NISAR spatial group already gets full core-level parallelism; and every burst
  (NISAR frame included) is already split into memory-bounded, haloed tiles
  (`phase_link_tiled_impl`/`tiling::plan_tiles`) stitched bit-for-bit. Confirmed by running
  `tiled_phase_link_is_bit_identical_to_whole_burst` and the tiling tests on `main`.
- **Re-entry gate** (unchanged, still open): a real full-frame NISAR GSLC processing case
  exists (validation harness or GroundPulse NISAR integration) where single-block wall-clock
  or memory is measured as an actual bottleneck despite the existing tiling.
- **Added**: 2026-09-01 by scheduled scout run
- **Closed**: 2026-11-23 by backlog-runner gate check (workflow run 45171369756)
- **Reconciled**: 2026-12-01 scheduled scout run (ledger still listed this as DEFERRED
  after the backlog runner had already closed it)

### D16 — spurt-style joint spatiotemporal (3D) unwrapping
- **Source**: competitive (isce-framework/spurt) + inbound (issue #138 production evidence)
- **Issue**: #146 (closed 2026-11-28, `completed`)
- **Disposition**: design review done (`md/research/unwrap-spurt-3d-2026-10.md`,
  merged in PR #256). Conclusion: **DEFER, do not build.** spurt is sparse-point EMCF
  (Pepe & Lanari 2006), not a joint Hooper & Zebker solve, and underperforms a plain 2D
  unwrapper on GNSS agreement in its own published head-to-head (arXiv:2609.36267 Table
  III: 37/103 stations at r=0.77 vs. 101/103 at r=0.93 for 2D). The review's reopen
  condition 1 (#142's loop-closure correction lands and Houston frame-rejection is still
  >20%) was re-checked this cycle and **did not hold**: #142 landed in PR #180
  (`a46abbf`); on the real Houston T034-071054-IW3 crop the valid fraction is 0.904 with no
  gate, 0.823 with the gate alone, and 0.893 with gate+correction — a residual loss of
  ~1.1 points, far under the 20% threshold.
- **Re-entry gate** (unchanged, still open): all three conditions in the design review's
  "Reopen when" list — condition 1 now confirmed unmet; conditions 2–3 (component-interior
  failure analysis; a dense-grid EMCF/spurt prototype beating #142-corrected per-pair
  results on GNSS agreement) remain unevaluated.
- **Added**: 2026-10-01 by scheduled scout run
- **Closed**: 2026-11-28 by backlog-runner gate check (workflow run 46086610089)
- **Reconciled**: 2026-12-01 scheduled scout run

### D17 — GPU-accelerated unwrap solve
- **Source**: competitive (PyGMTSAR) + inbound (issue #104 bottleneck measurement)
- **Issue**: #147 (closed 2026-11-28, `completed`)
- **Disposition**: feasibility spike done (`md/research/unwrap-gpu-solve-2026-10.md`,
  merged in PR #256). Conclusion: **REJECT the GPU solve.** PyGMTSAR itself unwraps with
  SNAPHU; its successor InSAR.dev's GPU unwrapper (`irls_unwrap_2d`) is IRLS/DCT-CG, a
  continuous relaxation not congruent mod 2π (not a comparable algorithm family to MCF), and
  is under a non-commercial license. A CPU profile put the MCF solve at ~97% of native
  unwrap CPU with no SIMT mapping (network simplex's pivots are sequentially dependent), so
  moving every data-parallel part to GPU caps the gain at ~1.09× for the unwrap stage. Both
  recommended CPU-solver arms from the doc have since shipped: Arm A (thread/depth arrays in
  `simplex.rs`, issue #161) and Arm B (`WhirlwindBackend`, issue #169, 5.1–6.3× lower CPU at
  matched accuracy).
- **Re-entry gate** (unchanged, still open): the data-parallel share of unwrap CPU exceeds
  ~30% post-Arm-A/B (not re-measured since #161/#169 landed), **or** a published
  *congruent* GPU MCF/SSP unwrapper appears under a commercially usable license with SNAPHU
  per-component parity reported.
- **New evidence (2026-12-01 scheduled scout run, does not meet the gate)**: Remote Sensing
  18(11):1801, "FAUST-ADMM" (doi:10.3390/rs18111801) reports a GPU weighted-L1/ADMM
  unwrapper, 99.7% pixel agreement with SNAPHU on a real Sentinel-1 scene, 10–100× claimed
  speedups. This is the kind of "alternative GPU-amenable formulation" the gate's first
  clause anticipates, but it is ADMM/continuous-relaxation like the already-rejected IRLS
  path, not an MCF/SSP formulation, and its congruence-mod-2π property and exact publication
  date are both unconfirmed from search snippets alone. Logged for whoever next evaluates
  this gate; does not reopen it on its own.
- **Added**: 2026-10-01 by scheduled scout run
- **Closed**: 2026-11-28 by backlog-runner gate check (workflow run — see PR #256 discussion)
- **Reconciled**: 2026-12-01 scheduled scout run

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
