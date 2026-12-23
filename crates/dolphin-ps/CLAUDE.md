# dolphin-ps — persistent scatterers (reference: `dolphin/ps.py`)

## Domain
- Amplitude dispersion `D_A = std(|z|) / mean(|z|)` over the temporal stack; threshold
  (default 0.25) → uint8 mask (1=PS, 255=nodata). Tiled (512×512).
- **PS-fill rule:** PS pixels bypass covariance — they take phase from the brightest PS in
  the look window and get `temporal_coherence = 1.0`.
- **StaMPS-style selection (research, `stamps.rs`; not in dolphin):** relaxed `D_A < 0.4`
  candidates, `γ = |Σ_t exp(jψ_t)|/(N−1)` of each single-reference interferogram against the
  leave-one-out `γ`-weighted window phasor sum of the other candidates, iterated to RMS
  `Δγ < 0.005`, then greedy best-first proximity weeding. Library kernel only; the pipeline
  still selects PS by single-pass `D_A`.

## Contracts
- Validate `D_A` and the threshold decision against a fixture with known per-pixel stats.
- `stamps_contract`: common phase removed exactly (`γ = 1` ≤ 1e-9), a full-cycle residual
  impostor at `γ = 0` ≤ 1e-9, and weeding separation/coverage invariants.
