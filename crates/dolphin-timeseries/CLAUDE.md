# dolphin-timeseries — SBAS inversion (reference: `dolphin/timeseries.py`)

## Domain
- Incidence matrix `A (n_ifgs × n_dates−1)` of ±1; solve `A φ = Δφ_unwrapped`.
- **L2 weighted least squares first** (faer), block-parallel; optional coherence weighting
  and `correlation_threshold` censoring. Linear velocity = trend of the series.
- L1/ADMM deferred until L2 is validated.
- **Post-unwrap loop-closure QC (`loop_closure.rs`, issue #24)** — closes every triangle in
  the *unwrapped* network and masks pixels whose loops miss closure by >½ cycle, before the
  solve. Distinct from `dolphin-phaselink`'s closure phase, which is computed on the
  coherence matrix and bounded by `.arg()` to `(−π, π]`: a 2π unwrap error wraps to zero
  there and cannot be seen. **No-op on a single-reference network** (no loops), so it needs
  `max_bandwidth`/`max_temporal_baseline`. The independent-IFG covariance approximation also
  uses that network shape, but shared acquisition errors mean it has no independent empirical
  scale. Off by default. Never masks a pixel with no evaluable loop: positive evidence only.
- **Integer-cycle correction before the gate (`loop_correction.rs`, issue #142)** —
  `U = argmin ‖U‖₁ s.t. C U = −k` (Yunjun et al. 2019 / MintPy), solved exactly: every
  closing correction is `a + B m` (a fan-triangle particular solution plus an integer date
  potential), and `min ‖a + B m‖₁` is a min-cost tension problem solved through its
  unit-capacity circulation dual. Corrects a pixel only when the optimum is unique; ties are
  left for the gate. Junction offsets in the linked phase cancel in every loop, so closure
  only ever sees per-interferogram unwrap errors. Off by default, requires the gate.
- **Integer LAD with shared-threshold rounding (`integer_ambiguities.rs`, issue #178)** —
  port of dolphin v0.42.8 `invert_stack_l1_integer` (PR #743): inputs are *integer cycle*
  edge observations `round((u − Aθ)/2π)`, not radians. Continuous L1/ADMM, then
  `floor(x + t)` with one threshold `t` shared by every date and the zero reference; the best
  `t` never increases the LAD objective (each edge's mean over `t` equals its continuous
  value). Rejects disconnected graphs, malformed rows and non-integer observations with
  `IntegerAmbiguityError`. Array API only — not wired into the workflow, which keeps the
  continuous `invert_stack_l1` unchanged. The fixed ADMM budget certifies nothing.

- **Velocity time-function terms (`velocity_model.rs`, issues #22, #102)** — an annual
  sinusoid, configured Heaviside steps, and/or exponential relaxations
  `A·(1 − exp(−(t − t₀)/τ))` fitted *jointly* with the rate, so the reported rate is the rate
  rather than the rate plus whatever those signals contributed over the sampled window.
  Forward divergence from dolphin (linear-only), config-gated by
  `timeseries_options.velocity_seasonal` / `velocity_step_dates` / `velocity_relaxation`,
  **off by default**. `estimate_velocity_with_model` **panics on a linear model** on purpose:
  the linear fit has exactly one implementation (`inversion.rs`), the parity-critical one, and
  this module must never become a second one that drifts. Step epochs, relaxation onsets, and
  time constants are inputs, never detected or fitted.
- **Earthquake step dates (`earthquake_steps.rs`, issue #268)** — sources step epochs from the
  USGS ComCat catalog (LiCSBAS v1.16+), not from the data: query URL, GeoJSON parse, and a
  magnitude/depth selection whose thresholds the caller sets. A step's date matters only through
  the inter-acquisition gap it falls in (`t >= t_step`), so it emits one step per gap, drops
  events outside the acquisition span, and clamps the date strictly inside the gap — the
  workflow resolves dates to whole days from acquisition 0's calendar date, so a date equal to an
  acquisition day sits on either side of it by orbit jitter. Library API only; no network.
- **Temporal-smoothness gap bridging (`temporal_smoothness.rs`, issue #111)** — NSBAS idea
  (López-Quiroz 2009): `min ‖√W(Aφ−Δφ)‖² + γ²‖Dp‖²`, `D` the second divided difference on
  uneven acquisition times over `p = [0, φ]`. `D` annihilates linear series, so a linear
  signal is unbiased for any `γ`; the penalty fixes offsets the network leaves free.
  `γ = 0` *is* `invert_stack`. Not LiCSBAS's line-fit constraint. Array API only, not wired
  into the workflow; small `γ` (relative to data precision, in time-unit²) is ill-conditioned.

## Scope note
In scope. GroundPulse is adopting the Python dolphin, so dolphinRust replaces *dolphin's*
timeseries here — GP's older `gp-displacement` SBAS (Berardino 2002) becomes legacy. Match
dolphin's L1/L2 inversion as the drop-in target (L2 first, then L1/ADMM).
