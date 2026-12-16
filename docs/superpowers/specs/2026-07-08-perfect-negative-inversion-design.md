# Design: Plausibility-correct default negative inversion

Date: 2026-07-08
Branch: `perfect-negative-inversion`
Status: Approved (design), autonomous execution authorized by user.

## Problem

The ScanStitch corpus (`PROCESS_WORK`, 3,069 frames) was produced with default flags. For all
1,429 negative-film frames, the default pipeline path bypasses color reconstruction entirely:

- `pipeline.rs:1750` sets `render_negative_as_positive = true` for any uncalibrated negative in
  `--render-input auto` + `--color-mode auto`.
- That path density-inverts (`density.rs:450`,
  `invert_negative_to_linear_positive_with_diagnostics`) using three **independent per-channel
  robust auto-levels** (each channel normalized to its own 99.5th-percentile density) plus
  per-channel gamma. There is **no cross-channel color matrix and no shared white balance**.
- The inverted "balanced linear positive" is then color-mapped by
  `map_positive_scan_rgb_to_prophoto_d50` (`colorspace.rs:2625`), an **identity passthrough**
  (`mapping_strategy = positive_rgb_passthrough` for 100% of the corpus). The tested image-derived
  matrix machinery (`colorspace.rs:4804`, used by the LOGAN fixture) is never invoked for negatives.
- `tonemap.rs` then applies the positive-scan tone fit whose `slope = (1.05/DR).clamp(1.35,3.80)`
  collapses to the min clamp because the inversion pins p95≈1.0 (so DR is large); a low target
  median forces midpoint→0.999. Chroma protection (shadow chroma min-scale 0.25) and chroma-denoise
  (0.96) then crush color to fight the very casts the missing matrix would have removed; vibrance is
  only 0.10.

### Measured symptoms (corpus report.json aggregation, 1,179 negative content frames)

- **Color casts** driven by scene content: neutral-band cast magnitude p95 = 0.30 even after the
  pipeline fights it; cool scenes render cyan, sunsets/portraits render magenta. Within-roll cast
  stdev (0.089) exceeds across-roll (0.063) → casts are scene-driven, not roll-stable.
- **Contrast**: slope pinned at min clamp for ~25% of frames; midpoint pinned at 0.999 for ~25%+.
- **Dynamic range / exposure**: a tail of frames render near-black (mapped p50 down to 0.003);
  bottom-quartile p05–p95 range < 0.62.
- **Saturation**: forced shadow-chroma compression median 0.40 (up to 0.88); midtone-neutral up to
  1.0; chroma-denoise max delta up to 0.84.

All three named defects (color, contrast, dynamic range) trace to the one decision to bypass color
reconstruction, plus its downstream tone/chroma compensations.

## Goal & operational definition of "perfect"

No colorimetric ground truth exists (no IT8/ColorChecker in the corpus; film already shot). "Perfect"
is therefore **plausibility-based**, defined by measurable acceptance targets on the corpus:

| Axis | Metric (report.json) | Baseline | Target |
|-|-|-|-|
| Color neutrality | neutral-band cast magnitude p95 | 0.30 | ≤ 0.12 |
| Color plausibility | skin/sky/foliage implausible-ratio (memory color) | high | materially reduced, none worse |
| Contrast | fraction at slope-min clamp | ~25% | < 8% |
| Contrast | fraction at midpoint-max (0.999) | ~25% | < 8% |
| Dynamic range | content frames with mapped p50 in [0.10, 0.55] | tail to 0.003 | ≥ 98% |
| Saturation | forced shadow-chroma compression median | 0.40 | lower, speckle still controlled |
| No hard clipping | post-tone clip high/low | 0 | remains ~0 |
| Regression | LOGAN compare + synthetic-color suite | pass | pass (re-blessed w/ documented deltas) |
| Do-no-harm | daylight-neutral frames | good | not regressed (cast/DR not worse) |

## Approach (A): activate + harden the existing image-derived path

Work within the existing phase architecture and diagnostic/gating philosophy ("no silent changes;
every new path adds report fields"). Three workstreams.

### Workstream 1 — Color reconstruction (spine)

- Keep `invert_negative_to_linear_positive_with_diagnostics` as the linear-positive front-end (it
  also produces the neutral candidates), but **stop treating its output as final color**.
- In `pipeline.rs`, route the default uncalibrated negative through
  `map_to_prophoto_d50_with_color_mode_and_calibration_diagnostics` (image-derived matrix candidate:
  neutral estimate → `estimate_work_to_xyz` → memory-color/gamut-scored candidate), reusing the
  existing safe/trusted/stabilized gamut blends and weak-anchor regularization. This replaces the
  `positive_rgb_passthrough` selection for negatives while leaving positive-mode passthrough intact.
- Harden `estimate_neutral_stats_detailed` (`colorspace.rs:823`) for **scene-invariance** so a
  color-dominant scene cannot bias the neutral toward its dominant hue: broaden neutral sampling,
  cap any single dominant-band's influence on the neutral estimate, and require achromatic-cluster
  support. When in-scene neutral support is weak, regularize the estimate toward a **per-roll neutral
  prior** (optional; the roll is known from the source path) and/or toward equal-energy, with the
  weight driven by measured neutral confidence.
- ICA stays opt-in (`--render-input ica`); not required for the plausibility target.
- New/updated report fields document the chosen candidate, neutral confidence, prior weight, and
  gamut/trust decisions so the change is auditable.

### Workstream 2 — Tone / contrast / dynamic range

- Add a **dedicated negative tone policy** (distinct from `positive_scan_rgb`) whose slope/midpoint
  derive from the **true tonal spread** using robust inner percentiles (e.g., p10–p90, or a p99.x
  that excludes the pinned top) instead of `1.05/DR` where DR is inflated by a pinned p95. Target:
  <8% of frames pin either clamp.
- Fix exposure placement so the dark tail lands: ensure the negative auto-exposure reliably lifts
  median into the target window and eliminates the p50≈0.003 cases; keep it bounded and clip-safe.
- Preserve highlight rolloff / no hard clipping.

### Workstream 3 — Saturation / chroma / denoise rebalance

- With casts corrected at the matrix stage, reduce compensatory chroma-fighting: raise
  shadow/midtone-neutral chroma min-scales, reduce chroma-denoise amount (0.96 → lower) with a
  capped max chroma delta, and lift adaptive vibrance modestly. All **gated by color trust state**
  (only relax when the selected color candidate is trusted), so speckle control survives on
  low-signal/weak-color frames.

## Validation (plausibility-based)

1. **Curated dev subset (~48 negatives)** spanning failure modes: cyan-cast (snow/water/sky),
   magenta-cast (sunset/dusk/portrait), crushed-shadow, near-black tail, **daylight-neutral (do-no-
   harm guard)**, skin, saturated foliage. Auto-selected from corpus cast/tone metrics + rolls.
2. **Objective proxy harness**: script computes the §Goal acceptance metrics before-vs-after from
   report.json, aggregated over the subset (and later the full corpus).
3. **Visual before/after** contact sheets (old render vs new render) for the subset, surfaced to the
   user as an artifact.
4. **Existing gates**: `cargo fmt`/`clippy`/`test` + LOGAN compare + synthetic-color suite pass.
   Re-bless LOGAN + synthetic baselines only with documented metric deltas and rationale.
5. Iterate on the subset until targets met and visuals clean → then full reprocess.

Verification gates (from `docs/color-reconstruction-audit.md`) require `TEMP`/`TMP` pointed at
`target/tmp` before cargo runs on this machine.

## Full reprocess

- Negatives only. Positives are already correct (passthrough is right for slides); left untouched
  unless the shared tone/chroma rebalance measurably changes them, in which case positives are
  re-run under the same build and regression-checked.
- Bulk per-frame outputs: `output.tiff` (~141 MB) + review proof (jpg/png) + `report.json`; float
  master only on the dev subset. ~210 GB total; E: has ~1.28 TB free.
- Write to a **new dir** (`PROCESS_WORK_V2`) so old renders remain for comparison; regenerate the
  `PROCESSED_XXXX` deliverables from the new renders.
- ~35 s/frame; run with 6–8-way concurrency over 32 cores → ~2–4 h wall-clock.
- Produce a final corpus-wide before/after metrics report + contact sheets.

## Out of scope

- Stitching split frames (corpus used `--force-no-stitch`; separate concern).
- Auto-orientation (beauty-judge already recorded rotation flags for a separate step).
- True colorimetric calibration (no targets exist).
- Positive/slide rendering changes beyond avoiding regressions.

## Risks & mitigations

| Risk | Mitigation |
|-|-|
| Image-derived matrix unstable on weak-neutral frames | Existing gamut/weak-anchor gates + per-roll/equal-energy prior + stabilized blend; bounded fallback toward neutral when trust is low; validate hardest subset cases |
| Baseline re-bless churn | Document every metric delta; keep changes gated + reported |
| Positives changed by shared tone/chroma code | Keep positive tone policy separate; regression-check a positive subset |
| Reprocess disk/time | Negatives only, new dir, no bulk float master, bounded concurrency |
| Long autonomous session | Commit at every green checkpoint; keep pipeline buildable/testable throughout |

## Execution decisions (autonomous)

Since the user is unavailable overnight, these defaults are chosen and documented:

- Work on branch `perfect-negative-inversion`; commit at each green checkpoint.
- Reprocess negatives only, to `PROCESS_WORK_V2`, leaving `PROCESS_WORK` intact.
- Prefer conservative, gated changes; never disable existing safety gates to force a pass.
- If a workstream cannot meet its target safely, ship the safe partial improvement, keep gates
  green, and document the gap for morning review rather than shipping a regression.
