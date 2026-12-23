# dolphin-phaselink — phase linking (reference: `dolphin/phase_link/`)

The numerical core and highest-value crate — the main reason for the Rust rebuild. dolphin
defines the algorithms; the data layout, solver choice, and parallelism are ours to
optimize. All math in `Cf64`.

## Domain
- **Covariance:** sliding-window sample coherence matrix
  `C_ij = Σ(z_i z_j*) / sqrt(Σ|z_i|² · Σ|z_j|²)`, optionally masked by the SHP neighbor
  array. The #1 hot path. Two kernels: the **direct** per-pixel path (`_direct`,
  parallel over output pixels — the SHP-masked implementation and the tolerance oracle)
  and the **row-separable box-sum** (default for the unmasked rectangular window,
  `neighbors: None`, i.e. `shp_method: rect`): parallel over output *rows*, reusing each
  row's per-column vertical sums across its output columns and summing each window in
  fixed left-to-right order. The sliding kernel matches direct to coherence ~1e-4 (order
  differs), **not** bit-exactly; but `fused==staged` and `tiled==whole` stay bit-identical
  because both share the one `sliding_row_numerators` and each window depends only on its
  own samples. Do **not** materialize an `nslc²·area` cube — per-row buffers only.
  `estimate_stack_covariance_weighted` (research layer, #177) is the direct kernel with one
  fixed float window `w` (`C_ij = Σw z_i z_j* / √(Σw|z_i|² Σw|z_j|²)`, samples scaled by `√w`,
  dolphin v0.42.8 `coh_mat_single`); not wired into the fused/GPU engines.
- **EVD:** largest eigenvector of `C ⊙ |C|` (power iteration).
- **EMI (default):** smallest eigenvector of `Γ⁻¹ ⊙ C`, where `Γ = |C|`. Regularize
  `Γ ← (1−β)Γ + βI`, threshold near-zero entries, Cholesky-invert (no jitter; only the CRLB path adds one),
  inverse iteration (shift μ=0.99). **On singular `Γ⁻¹` (NaN), fall back to EVD** — this
  fallback is part of the algorithm, keep it.
- **Heuristic quality** (`heuristic_quality`, Heimpel et al. arXiv:2510.24512v2; **not in
  dolphin**, not wired into outputs): ED goodness of fit `F = (λ − f_min)/(f_max − f_min)` (EW:
  `λ_max(Φ)`, bounds `1..N`; ML: `λ_max(−Γ⁻¹ ⊙ C)`, bounds `tr/N..−1`) rescaled above the
  Table 3 sigmoid noise floor (fitted only for `4 ≤ N ≤ 100`, `9 ≤ W ≤ 7000`, ML `W ≥ 3N` —
  outside is an error); ambiguity from the second eigenvalue; equal/coherence-weighted
  triplet closure. No CW-ED: the paper's CW floor contradicts its own `λ_max(|T|)` bound.
- **COFI-PL** (`cofi`, Vu et al. arXiv:2403.08646; **not in dolphin**, not wired into config):
  `min wᴴMw` over unit-modulus `w`, `M = −C ⊙ |C|` (LS) or `Ψ̃⁻¹ ⊙ C` (KL, `Ψ̃` = EMI's `Γ`);
  MM update `w ← exp(j∠((λ_max I − M)w))` from the EVD (LS) / EMI (KL) phase. Singular `Ψ̃` is
  an error, no fallback. Validate analytically: `C = Ψ ⊙ θθᴴ` ⇒ optimum `θ` (KL objective = `n`,
  Fiedler), plus torus stationarity `Im(w̄ᵢ(Mw)ᵢ) = 0`.
- Eigensolvers: power / inverse iteration are dolphin's approach; we are free to use faer's
  direct dense eigensolvers if faster, as long as the result converges to the correct
  eigenvector. The N×N systems are small (N = ministack size).
- **Phase referencing:** `θ ← θ · exp(−j·∠θ[ref_idx])`.
- **Quality:** temporal coherence `|Σ_{i>j} C_ij e^{−j(θ_i−θ_j)} W_ij| / Σ W_ij`; average
  coherence magnitude per real SLC date `mean_j |C_ij|` (optionally reduced to the distinct
  workflow `phase_linking_coherence` raster); CRLB from the Fisher matrix; closure phase on
  nearest triples. Dolphin v0.35's public `avg_coh` is an argmax date index, so do not expose
  or name that integer as a coherence value.
- **Compressed SLC:** `Σ_k z_k e^{−jθ_k} / N` projection (carried forward by dolphin-stack).
- **Phase-bias correction** (`phasebias`, Michaelides 2022; forward divergence, **not in dolphin**):
  nearest-neighbour closure `Ξ_k = β_k + β_{k+1}` ⇒ first-order constant bias velocity
  `β̄ = mean_k(Ξ_k)/2`, subtract cumulative `B_n = n·β̄` from the linked phase. Opt-in
  (`correct_phase_bias`, off by default). Validate analytically (exact for constant bias) + by
  measured non-closure reduction — no oracle (it leads dolphin).

## Contracts
- Validate against analytic covariance fixtures (known dominant eigenvector) plus dolphin
  as a reference oracle, to physically-meaningful tolerances — not bit-exactness.
  Eigenvector compared as `|⟨v_rust, v_oracle⟩|` (sign / global-phase ambiguity); referenced
  phase ~1e-3 rad; coherence ~1e-4. Write the contract test first.
