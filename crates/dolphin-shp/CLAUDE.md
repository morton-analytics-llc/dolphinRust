# dolphin-shp — homogeneous-pixel selection (reference: `dolphin/shp/`)

Rust rebuild of the SHP algorithms. Produces the boolean `(rows, cols, win_h, win_w)`
neighbor mask consumed by dolphin-phaselink covariance estimation.

## Domain
- **GLRT (default):** Rayleigh amplitude model; `σ² = (var + mean²)/2`;
  `T = N(2 log σ_pooled − log σ_1 − log σ_2)`; threshold `χ²(1, 1−α)`, α=0.001 (statrs).
  The caller chooses the samples: for `shp_method: glrt` the sequential workflow passes the
  mean and variance of every real date in the run with `N` that date count, the same for all
  ministacks, as dolphin does (issue #165); `glrt_ministack` passes each ministack's own.
- **KS test:** non-parametric, sorted-amplitude ECDF max distance vs. critical value. In
  dolphin this is the numba `njit(parallel=True)` hot loop; here it is rayon over center
  pixels — a prime optimization target.
- **Shape refinement (`glrt_shape`, opt-in, issue #109):** `shape.rs` keeps a GLRT
  neighbor only if its unit-normalised complex series `z̃` passes the right-sided CACG test
  `z̃ᴴ Σ̂⁻¹ z̃ ≤ c` against Tyler's trace-`N` shape `Σ̂` of the kept set (Yao, Frery & Balz,
  arXiv:2509.12700), iterated up to 10 times from the GLRT set. `c` is the exact `α` quantile
  (Imhof integral of `Σ(1 − cλᵢ)Eᵢ`), not the paper's bootstrap; the workflow uses α = 0.05.
  Output ⊆ GLRT mask; untestable pixels keep the GLRT decision. No seeding or mask-reversal
  heuristics (see `md/research/shp-complex-elliptical-2026-10.md`). Not a dolphin method.
- **Gaussian multilook (`gaussian.rs`, research layer, issue #177):** dolphin v0.42.8 PR #734's
  fixed window `exp(-r²/2σr² − c²/2σc²)`, `σ = half/2` (`0.5` for a zero half-width), center
  zeroed, normalised to sum 1 — one `(win_h, win_w)` array, not broadcast per pixel. Quality is
  Kish's ENL `(Σw)²/Σw²` (= the neighbor count for 0/1 weights). Consumed by
  `dolphin_phaselink::covariance::estimate_stack_covariance_weighted`; not a `ShpMethod` and not
  wired into the fused/GPU/source-replay engine, which carry boolean support.
- **Spatial phase coherence (`spatial_coherence.rs`, research layer, issue #269):** Heimpel,
  Hajnsek & Frey (arXiv:2611.20125). Corrected SPC `Q = (N|Σū_p u_q|²/N² − 1)/(N − 1)` over unit
  phasors (Eqs. 3–4; = mean cosine of interferometric phase differences, Eq. 5). NSPC: mean `√Q⁺`
  over valid direct neighbors, `0` if none (Eq. 14). PCI ring: the 24 nearest offsets with
  `|ρ_az(a)ρ_rg(r)| < ρ_min` in `‖d‖²_b = (d₁/b₁)² + (d₂/b₂)²`, `b = half + ½` (half the side
  lengths), ties cut in point-symmetric pairs; caller supplies the predicted lag correlations.
  `η̃` = ring mean `√Q⁺` (`NaN` without estimate); PCI `η` = mean of finite `η̃` over `5×5`.
  ANS: `τ = 1 − clamp((η − η₀)/(1 − η₀), 0, 1)(1 − τ_min)` (`NaN` PCI → `τ = 1`); scaled window =
  eligible pixels in the inscribed ellipse with `‖d‖_b ≤ τ` plus the `n_min` nearest (ties kept).
  Not a `ShpMethod`; no mask threshold `h` or `η₀` calibration (both are per-sensor simulations).

## Contracts
- Validate the mask against analytic distributions (known SHP / non-SHP pairs), with
  dolphin as a reference oracle. The decision boundary must agree; the vectorization is
  ours to optimize.
- `tests/shape_contract.rs`: threshold vs. the closed-form exponential-sum tail (1e-8);
  Tyler fixed point, scale invariance, consistency; the #109 synthetic window (research
  coherence model `(1 − η∞)ζ^|i−j| + η∞`).
- `tests/gaussian_contract.rs`: closed-form window and ENL (1e-15 / 1e-12); weighted coherence
  equals the unmasked / boolean-masked direct kernel for 0/1 weights and `−4a` on a `±1` pattern.
- `tests/spatial_coherence_contract.rs`: closed-form SPC (`1`, `1/3`, `−1/3`, Eq. 5 identity),
  NSPC/PCI by neighbor and ring-parity counts, ring tie cut, Eq. 17 scale and `n_min` support
  from lattice-point counts (1e-12 / exact).
