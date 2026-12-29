# dolphinRust — project guide for Claude Code

The NASA/JPL InSAR processing for Sentinel-1 and NISAR, in Rust. This is a **port**:
COMPASS and OPERA RTC-S1 for the Sentinel-1 front end, ISCE3 and `nisar.workflows` for
NISAR, dolphin under DISP-S1 and DISP-NI for displacement. Their algorithms, settings and
order of steps are the target; data layouts and parallelism are ours. Every stage is
compared with theirs on the same input (`validation/nasa/README.md` has the versions and
the numbers). A mismatch is fixed by matching their code, never with a branch for one scene
or a looser tolerance. Bit-identical floats are not the goal. **v1.0.0 (2026-06-16) was the first
complete build** — end-to-end displacement from a real CSLC burst stack; see CHANGELOG.md
for releases since.

**Inputs.** Production reads raw Sentinel-1 IW SLC bursts (CDSE) and NISAR L1 RSLC through
`dolphin-l1`, which geocodes them to CSLC and builds the static layers in-house. OPERA
CSLC/DISP and NISAR GSLC are backtest references only, never inputs.

Domain knowledge is **dispersed**: each crate carries its own `CLAUDE.md` with the InSAR
math and conventions specific to it. Read the crate's `CLAUDE.md` before working in it. The
phased roadmap and parity strategy live in [PLAYBOOK.md](PLAYBOOK.md).

## Workflow — dynamic, contract-first

- Build **phase by phase** per PLAYBOOK.md. The flow is dynamic/iterative, not the staged
  /design→/implement pipeline: take the next phase, write its contract, make it pass, move on.
- **Test/contract-driven.** For every kernel, write the contract test FIRST (red) — a
  fixture with a known analytic answer, and/or golden data from dolphin used as an oracle.
  A kernel is "done" only when its contract test is green. Code existence is not done.
- One phase at a time. Don't scaffold ahead of the phase you are proving.

## Idiomatic Rust (enforced)

- **Minimal branching and nesting.** Early returns and guard clauses over nested `if`;
  `match` over `if/else` ladders; iterator chains over manual index loops. Keep nesting
  ≤3 levels — the PostToolUse hook pushes back past that, and `clippy::cognitive_complexity`
  warns.
- **Small, single-purpose functions.** The hook pushes back on large writes;
  `clippy::too_many_lines` warns.
- **Result-based errors in library code** — no `unwrap`/`expect`/`panic!` on the happy
  path; propagate with `?` and crate error enums. (`unwrap` is fine in tests.)
- **Human-readable naming.** Descriptive names, no cryptic abbreviations. Mirror dolphin's
  scientific terms where it aids parity (`temporal_coherence`, `half_window`, `ministack`).
- **Linters stay green continuously.** `cargo fmt` runs on every Rust edit via hook; keep
  `cargo clippy --all-targets -- -D warnings` clean before completing a phase.

## Verify before claiming done

`cargo check --workspace`, `cargo clippy`, then `cargo test` including the phase's
parity/contract test. Report failures with output; never claim success unverified.

## Working with me

- **Elevate genuine blockers.** When a decision changes the architecture or a contract and
  is not answerable from the code or the playbook, ask. Standing strategic questions are
  tracked under "Elevated questions" in PLAYBOOK.md.

## Host app

GroundPulse (`../eo`) consumes dolphinRust **in production**: eo vendors this repo as a git
submodule (`vendor/dolphinRust`), and its standalone `gp-dolphin` worker crate links
`dolphin-workflows` (`no-gpu` feature — CPU path; the worker runs on the GroundPulse DigitalOcean droplet) as a synchronous
library, bridging to its tokio runtime via `spawn_blocking`. Merging here is **not**
deployment — GP picks up changes only when its submodule pin is bumped (human-gated). The
cleanest correctness oracle is GP's own production output. See PLAYBOOK.md §GroundPulse
integration.

## Standing rules (Ryan)

- Change only what Ryan named, by a measured step from the last approved state; never swing to the opposite extreme (Ryan 2026-12-02: "Too much overcorrection in the design and implementation").
- Fix defects at their cause, not by loosening an approved tolerance or contract.
- Commit by explicit paths, never `git commit -am` or `git add -A` in a shared checkout.
- Hold labels (`deferred`, `needs-human-auth`, `blocked-on-infra`) are applied only by Ryan.
- CI: run local gates first and push once.
- GroundPulse users never see "provisional" wording; OPERA is offline backtest only.
