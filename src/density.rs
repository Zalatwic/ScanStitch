use ndarray::parallel::prelude::*;
use ndarray::{Array3, Axis};

use crate::constants::{EPSILON_T, MAX_14BIT, MAX_16BIT};
use crate::streaming;

const HISTOGRAM_BINS: usize = 4096;
const DENSITY_DMAX_PERCENTILE: f64 = 0.995;
const LINEAR_DIVISION_PERCENTILE: f64 = 0.995;
/// Density anchors for the linear-positive inversion ignore this outer fraction of the
/// frame, so nearly-opaque scanner-bar / rebate bands cannot poison the white point.
const LINEAR_POSITIVE_ANCHOR_EDGE_INSET: f64 = 0.05;
/// Plausibility cap for the recorded scene density span above base: C-41 negatives do not
/// record much beyond ~2.4 decades, so anchors claiming more are treated as artifacts.
const LINEAR_POSITIVE_MAX_SCENE_DENSITY_SPAN: f64 = 2.4;
/// Minimum OUTPUT density span for the render. A thin, flat negative records well under a
/// decade; rendered at its native span the deepest black is 10^-span (>= 0.1 linear), a
/// milky grey. Small spans are stretched up to this print-like floor. (Corpus survey 2026-06:
/// 611/1429 negatives recorded a span < 1.0 and published milky.) The crush of low-key frames
/// was NOT this stretch but the unclamped Pass-3 normalisation (see the `.clamp(0.0, 1.0)`
/// below); with that clamp in place this print floor is safe and keeps thin negatives from
/// going milky.
const LINEAR_POSITIVE_MIN_RENDER_DENSITY_SPAN: f64 = 1.40;
/// Per-channel auto-level gains are trusted up to this ratio between the widest and the
/// narrowest channel span. Real film-layer contrast spreads stay within roughly 1.6x;
/// a channel whose recorded span is narrower than that is barely exposed for SCENE
/// reasons (tungsten night frames barely expose blue), and fully levelling it amplifies
/// its noisy sliver of signal into a strong cast (teal night frames in the corpus).
const LINEAR_POSITIVE_MAX_CHANNEL_GAIN_RATIO: f64 = 1.60;
/// Bounded per-channel midtone equalisation: after range normalisation the channel
/// MEDIANS of a neutral scene should coincide; film-layer curve-shape differences and
/// imperfect base estimates leave a midtone colour crossover (neutral ends, tinted mids).
/// Each fully-levelled channel is gamma-corrected so its median meets the joint target,
/// clamped to this range so genuinely tinted scenes (sunsets) keep their character.
const LINEAR_POSITIVE_MIDTONE_GAMMA_MIN: f64 = 0.75;
const LINEAR_POSITIVE_MIDTONE_GAMMA_MAX: f64 = 1.30;
/// Midtone medians this close to either anchor are degenerate (blank or clipped frames);
/// equalisation is skipped for such channels.
const LINEAR_POSITIVE_MIDTONE_MEDIAN_FLOOR: f64 = 0.02;
/// Equalisation evidence is weighted by per-pixel channel agreement: weight
/// exp(-(spread/sigma)^2). Near-neutral pixels (including crossover-TINTED neutrals,
/// whose spread is modest) dominate the medians; legitimately saturated subjects (dusk
/// skies, sunsets) decay to negligible weight and cannot drag them. The smooth falloff
/// matters: with a hard cutoff, heavily crossover-tinted frames lose their own evidence.
const LINEAR_POSITIVE_NEUTRAL_EVIDENCE_SIGMA: f64 = 0.10;
/// Below this effective share/count of neutral evidence the frame offers nothing to
/// anchor on and midtone equalisation is skipped rather than guessed from tinted content.
const LINEAR_POSITIVE_NEUTRAL_CANDIDATE_MIN_FRACTION: f64 = 0.02;
const LINEAR_POSITIVE_NEUTRAL_CANDIDATE_MIN_PIXELS: u64 = 64;

#[derive(Debug, Clone)]
pub struct ChannelPercentileSummary {
    pub min_value: f64,
    pub max_value: f64,
    pub high_percentile: f64,
}

#[derive(Debug, Clone)]
pub struct LinearDivisionDiagnostics {
    pub exact_max: f64,
    pub robust_high_percentile: f64,
    pub percentile: f64,
}

#[derive(Debug, Clone)]
pub struct DensityDiagnostics {
    pub base_transmittance: [f64; 3],
    pub base_density: [f64; 3],
    pub robust_d_max: [f64; 3],
    pub shared_robust_d_max: f64,
    pub exact_d_max: [f64; 3],
    pub d_max_percentile: f64,
    pub histogram_bins: usize,
    pub clamped_to_zero: [u64; 3],
    pub epsilon_t: f64,
    pub density_stats: [ChannelPercentileSummary; 3],
    pub linear_division: [LinearDivisionDiagnostics; 3],
}

pub struct Phase3Result {
    pub positive_density: Array3<f64>,
    pub diagnostics: DensityDiagnostics,
}

/// Convert a u16 image to f64 in [EPSILON_T, 1.0], clamping zeros to EPSILON_T.
pub fn normalize_to_float(img: &Array3<u16>, bit_depth: u8) -> Array3<f64> {
    let max_val = match bit_depth {
        14 => MAX_14BIT,
        _ => MAX_16BIT,
    };
    img.mapv(|v| normalize_sample(v, max_val))
}

/// Convert an already-positive RGB scan to linear [0, 1] without density inversion.
pub fn normalize_positive_scan_to_linear_rgb(img: &Array3<u16>, bit_depth: u8) -> Array3<f64> {
    let (height, width, channels) = img.dim();
    assert_eq!(channels, 3, "Expected 3-channel image");

    let max_val = bit_depth_max(bit_depth);
    let mut out = Array3::<f64>::zeros((height, width, channels));
    out.axis_chunks_iter_mut(Axis(0), streaming::DEFAULT_TILE_ROWS)
        .into_par_iter()
        .enumerate()
        .for_each(|(chunk_idx, mut out_chunk)| {
            let row_start = chunk_idx * streaming::DEFAULT_TILE_ROWS;
            let chunk_h = out_chunk.dim().0;
            for local_y in 0..chunk_h {
                let y = row_start + local_y;
                for x in 0..width {
                    for c in 0..3 {
                        out_chunk[[local_y, x, c]] =
                            (img[[y, x, c]] as f64 / max_val).clamp(0.0, 1.0);
                    }
                }
            }
        });
    out
}

/// Convert transmittance to optical density: D = -log10(T).
pub fn transmittance_to_density(t: f64) -> f64 {
    -normalize_transmittance(t).log10()
}

/// Convert optical density back to transmittance: T = 10^(-D).
pub fn density_to_transmittance(d: f64) -> f64 {
    if !d.is_finite() {
        return EPSILON_T;
    }
    normalize_transmittance(10.0f64.powf(-d.max(0.0)))
}

/// Convert a density-domain image to linear transmittance.
pub fn density_image_to_transmittance(img: &Array3<f64>) -> Array3<f64> {
    let (h, w, c) = img.dim();
    let mut out = Array3::<f64>::zeros((h, w, c));

    out.axis_chunks_iter_mut(Axis(0), streaming::DEFAULT_TILE_ROWS)
        .into_par_iter()
        .enumerate()
        .for_each(|(chunk_idx, mut out_chunk)| {
            let row_start = chunk_idx * streaming::DEFAULT_TILE_ROWS;
            let chunk_h = out_chunk.dim().0;
            for local_y in 0..chunk_h {
                let y = row_start + local_y;
                for x in 0..w {
                    for ch in 0..c {
                        out_chunk[[local_y, x, ch]] = density_to_transmittance(img[[y, x, ch]]);
                    }
                }
            }
        });

    out
}

/// Convert an optical-density image to render-space transmittance after normalizing
/// the roll/frame density range.
///
/// Phase 3 stores direct-density data in scanner optical-density units, whose
/// useful range can be several density stops on sparse high-key negatives. ICA
/// output is already normalized before transmittance conversion; this helper
/// gives the direct-density render path the same bounded density domain.
pub fn density_image_to_normalized_transmittance(
    img: &Array3<f64>,
    density_scale: f64,
) -> Array3<f64> {
    let (h, w, c) = img.dim();
    let mut out = Array3::<f64>::zeros((h, w, c));
    let density_scale = density_scale.max(1e-6);

    out.axis_chunks_iter_mut(Axis(0), streaming::DEFAULT_TILE_ROWS)
        .into_par_iter()
        .enumerate()
        .for_each(|(chunk_idx, mut out_chunk)| {
            let row_start = chunk_idx * streaming::DEFAULT_TILE_ROWS;
            let chunk_h = out_chunk.dim().0;
            for local_y in 0..chunk_h {
                let y = row_start + local_y;
                for x in 0..w {
                    for ch in 0..c {
                        let normalized_density = (img[[y, x, ch]] / density_scale).max(0.0);
                        out_chunk[[local_y, x, ch]] = density_to_transmittance(normalized_density);
                    }
                }
            }
        });

    out
}

fn histogram_bin(value: f64, min_value: f64, max_value: f64) -> usize {
    let span = (max_value - min_value).max(1e-12);
    let t = ((value - min_value) / span).clamp(0.0, 1.0);
    ((t * (HISTOGRAM_BINS - 1) as f64).round() as usize).min(HISTOGRAM_BINS - 1)
}

/// Median of a weighted histogram over the normalised [0, 1] domain.
fn weighted_histogram_median(hist: &[f64], total_weight: f64) -> f64 {
    if total_weight <= 0.0 {
        return 0.0;
    }
    let target = total_weight * 0.5;
    let mut cumulative = 0.0f64;
    for (idx, weight) in hist.iter().enumerate() {
        cumulative += *weight;
        if cumulative >= target {
            return idx as f64 / (HISTOGRAM_BINS - 1) as f64;
        }
    }
    1.0
}

fn percentile_from_histogram(hist: &[u64], min_value: f64, max_value: f64, percentile: f64) -> f64 {
    let total: u64 = hist.iter().sum();
    if total == 0 {
        return min_value;
    }

    let target = ((total as f64 - 1.0) * percentile.clamp(0.0, 1.0)).round() as u64;
    let mut cumulative = 0u64;
    for (idx, count) in hist.iter().enumerate() {
        cumulative += *count;
        if cumulative > target {
            let span = (max_value - min_value).max(1e-12);
            let t = idx as f64 / (HISTOGRAM_BINS - 1) as f64;
            return min_value + t * span;
        }
    }

    max_value
}

fn bit_depth_max(bit_depth: u8) -> f64 {
    match bit_depth {
        14 => MAX_14BIT,
        _ => MAX_16BIT,
    }
}

fn normalize_transmittance(value: f64) -> f64 {
    if value.is_finite() {
        value.clamp(EPSILON_T, 1.0)
    } else {
        EPSILON_T
    }
}

fn normalize_sample(pixel: u16, max_val: f64) -> f64 {
    normalize_transmittance(pixel as f64 / max_val)
}

fn normalize_base_sample(value: f64, max_val: f64) -> f64 {
    normalize_transmittance(value / max_val)
}

fn density_after_base(pixel: u16, max_val: f64, base_density: f64) -> f64 {
    let t = normalize_sample(pixel, max_val);
    transmittance_to_density(t) - base_density
}

fn linear_division_value(pixel: u16, max_val: f64, base_transmittance: f64) -> f64 {
    let t = normalize_sample(pixel, max_val);
    base_transmittance / t
}

/// Phase 3: density-domain orange mask removal and negative inversion.
///
/// 1. Normalize u16 pixels to [EPSILON_T, 1.0]
/// 2. Subtract film-base density (orange mask) per channel
/// 3. Invert in density domain via `D_pos = D_max_robust - D'`
pub fn phase3_invert_with_diagnostics(
    img: &Array3<u16>,
    base_color: &[f64; 3],
    bit_depth: u8,
) -> Phase3Result {
    let (height, width, channels) = img.dim();
    assert_eq!(channels, 3, "Expected 3-channel image");

    let max_val = bit_depth_max(bit_depth);
    let base_transmittance: [f64; 3] =
        std::array::from_fn(|c| normalize_base_sample(base_color[c], max_val));
    let base_density: [f64; 3] =
        std::array::from_fn(|c| transmittance_to_density(base_transmittance[c]));

    let mut density_min = [f64::INFINITY; 3];
    let mut density_max = [f64::NEG_INFINITY; 3];
    let mut linear_min = [f64::INFINITY; 3];
    let mut linear_max = [f64::NEG_INFINITY; 3];

    for (y0, y1) in streaming::tile_ranges(height, streaming::DEFAULT_TILE_ROWS) {
        for y in y0..y1 {
            for x in 0..width {
                for c in 0..3 {
                    let d = density_after_base(img[[y, x, c]], max_val, base_density[c]);
                    density_min[c] = density_min[c].min(d);
                    density_max[c] = density_max[c].max(d);

                    let ratio =
                        linear_division_value(img[[y, x, c]], max_val, base_transmittance[c]);
                    linear_min[c] = linear_min[c].min(ratio);
                    linear_max[c] = linear_max[c].max(ratio);
                }
            }
        }
    }

    for c in 0..3 {
        if !density_min[c].is_finite() || !density_max[c].is_finite() {
            density_min[c] = 0.0;
            density_max[c] = 0.0;
        }
        if !linear_min[c].is_finite() || !linear_max[c].is_finite() {
            linear_min[c] = 1.0;
            linear_max[c] = 1.0;
        }
    }

    let mut density_hist = vec![vec![0u64; HISTOGRAM_BINS]; 3];
    let mut linear_hist = vec![vec![0u64; HISTOGRAM_BINS]; 3];

    for (y0, y1) in streaming::tile_ranges(height, streaming::DEFAULT_TILE_ROWS) {
        for y in y0..y1 {
            for x in 0..width {
                for c in 0..3 {
                    let d = density_after_base(img[[y, x, c]], max_val, base_density[c]);
                    density_hist[c][histogram_bin(d, density_min[c], density_max[c])] += 1;

                    let ratio =
                        linear_division_value(img[[y, x, c]], max_val, base_transmittance[c]);
                    linear_hist[c][histogram_bin(ratio, linear_min[c], linear_max[c])] += 1;
                }
            }
        }
    }

    let robust_d_max: [f64; 3] = std::array::from_fn(|c| {
        percentile_from_histogram(
            &density_hist[c],
            density_min[c],
            density_max[c],
            DENSITY_DMAX_PERCENTILE,
        )
    });
    let shared_robust_d_max = robust_d_max
        .iter()
        .copied()
        .filter(|value| value.is_finite())
        .fold(f64::NEG_INFINITY, f64::max)
        .max(0.0);
    let robust_linear_high: [f64; 3] = std::array::from_fn(|c| {
        percentile_from_histogram(
            &linear_hist[c],
            linear_min[c],
            linear_max[c],
            LINEAR_DIVISION_PERCENTILE,
        )
    });

    let mut positive_density = Array3::<f64>::zeros((height, width, channels));
    let mut clamped_to_zero = [0u64; 3];
    for (y0, y1) in streaming::tile_ranges(height, streaming::DEFAULT_TILE_ROWS) {
        for y in y0..y1 {
            for x in 0..width {
                for c in 0..3 {
                    let d = density_after_base(img[[y, x, c]], max_val, base_density[c]);
                    let inverted = shared_robust_d_max - d;
                    if inverted <= 0.0 {
                        clamped_to_zero[c] += 1;
                        positive_density[[y, x, c]] = 0.0;
                    } else {
                        positive_density[[y, x, c]] = inverted;
                    }
                }
            }
        }
    }

    let density_stats = std::array::from_fn(|c| ChannelPercentileSummary {
        min_value: density_min[c],
        max_value: density_max[c],
        high_percentile: robust_d_max[c],
    });
    let linear_division = std::array::from_fn(|c| LinearDivisionDiagnostics {
        exact_max: linear_max[c],
        robust_high_percentile: robust_linear_high[c],
        percentile: LINEAR_DIVISION_PERCENTILE,
    });

    Phase3Result {
        positive_density,
        diagnostics: DensityDiagnostics {
            base_transmittance,
            base_density,
            robust_d_max,
            shared_robust_d_max,
            exact_d_max: density_max,
            d_max_percentile: DENSITY_DMAX_PERCENTILE,
            histogram_bins: HISTOGRAM_BINS,
            clamped_to_zero,
            epsilon_t: EPSILON_T,
            density_stats,
            linear_division,
        },
    }
}

/// Compatibility wrapper that returns only the positive density image.
pub fn phase3_invert(img: &Array3<u16>, base_color: &[f64; 3], bit_depth: u8) -> Array3<f64> {
    phase3_invert_with_diagnostics(img, base_color, bit_depth).positive_density
}

/// Per-channel inversion result for the unified positive-render path.
pub struct LinearPositiveResult {
    pub linear_rgb: Array3<f64>,
    pub base_transmittance: [f64; 3],
    pub base_density: [f64; 3],
    pub robust_d_max: [f64; 3],
    /// Effective per-channel normalisation span: `robust_d_max` bounded below so that no
    /// channel is stretched more than [`LINEAR_POSITIVE_MAX_CHANNEL_GAIN_RATIO`] beyond
    /// the widest channel (scene-driven imbalance is kept, film-driven is levelled).
    pub channel_scale: [f64; 3],
    /// Raw measured scene density span (widest channel's robust D_max).
    pub scene_density_span: f64,
    /// Output density span actually rendered: the measured span held between
    /// [`LINEAR_POSITIVE_MIN_RENDER_DENSITY_SPAN`] and the plausibility cap.
    pub render_density_span: f64,
    /// Bounded per-channel midtone equalisation gammas (1.0 = untouched).
    pub midtone_gamma: [f64; 3],
}

/// Negative -> balanced linear positive RGB in `[0, 1]` (thin wrapper).
pub fn invert_negative_to_linear_positive(
    img: &Array3<u16>,
    base_color: &[f64; 3],
    bit_depth: u8,
) -> Array3<f64> {
    invert_negative_to_linear_positive_with_diagnostics(img, base_color, bit_depth).linear_rgb
}

/// Negative -> balanced linear positive RGB in `[0, 1]`, with per-channel diagnostics.
///
/// Inverts each channel against ITS OWN robust D_max (per-channel auto-levels), which
/// removes the orange mask's per-channel imbalance at the same time as the inversion.
/// The result is the negative-film analogue of [`normalize_positive_scan_to_linear_rgb`]:
/// a white-balanced, scene-referred linear positive that the positive-scan colour and
/// tone path can render directly, without any per-image colour matrix.
///
/// Unlike [`phase3_invert_with_diagnostics`] (which keeps every channel in a single
/// shared-D_max density frame for the legacy ICA / direct-density paths), this routine
/// normalises each channel independently, so a neutral scene returns neutral.
pub fn invert_negative_to_linear_positive_with_diagnostics(
    img: &Array3<u16>,
    base_color: &[f64; 3],
    bit_depth: u8,
) -> LinearPositiveResult {
    let (height, width, channels) = img.dim();
    assert_eq!(channels, 3, "Expected 3-channel image");

    let max_val = bit_depth_max(bit_depth);
    let base_transmittance: [f64; 3] =
        std::array::from_fn(|c| normalize_base_sample(base_color[c], max_val));
    let base_density: [f64; 3] =
        std::array::from_fn(|c| transmittance_to_density(base_transmittance[c]));

    // Density anchors (white point + white balance) are estimated from an interior window:
    // nearly-opaque scanner-bar / rebate bands that survive the border crop sit at the frame
    // edge and would otherwise own the high percentile in every channel, crushing real scene
    // content to black. The full frame is still rendered in pass 3.
    let y_inset = (height as f64 * LINEAR_POSITIVE_ANCHOR_EDGE_INSET).floor() as usize;
    let x_inset = (width as f64 * LINEAR_POSITIVE_ANCHOR_EDGE_INSET).floor() as usize;
    let (y_anchor_start, y_anchor_end) = if height > 2 * y_inset {
        (y_inset, height - y_inset)
    } else {
        (0, height)
    };
    let (x_anchor_start, x_anchor_end) = if width > 2 * x_inset {
        (x_inset, width - x_inset)
    } else {
        (0, width)
    };

    // Pass 1: per-channel density range (after base subtraction) over the anchor window.
    let mut density_min = [f64::INFINITY; 3];
    let mut density_max = [f64::NEG_INFINITY; 3];
    for y in y_anchor_start..y_anchor_end {
        for x in x_anchor_start..x_anchor_end {
            for c in 0..3 {
                let d = density_after_base(img[[y, x, c]], max_val, base_density[c]);
                density_min[c] = density_min[c].min(d);
                density_max[c] = density_max[c].max(d);
            }
        }
    }
    for c in 0..3 {
        if !density_min[c].is_finite() || !density_max[c].is_finite() {
            density_min[c] = 0.0;
            density_max[c] = 0.0;
        }
    }

    // Pass 2: per-channel histogram -> robust D_max (ignores sparse clipped extremes), with
    // a plausibility cap: no C-41 scene records much beyond ~2.4 decades above base, so an
    // anchor claiming more is an artifact and must not set the render range.
    let mut density_hist = vec![vec![0u64; HISTOGRAM_BINS]; 3];
    for y in y_anchor_start..y_anchor_end {
        for x in x_anchor_start..x_anchor_end {
            for c in 0..3 {
                let d = density_after_base(img[[y, x, c]], max_val, base_density[c]);
                density_hist[c][histogram_bin(d, density_min[c], density_max[c])] += 1;
            }
        }
    }
    let robust_d_max: [f64; 3] = std::array::from_fn(|c| {
        percentile_from_histogram(
            &density_hist[c],
            density_min[c],
            density_max[c],
            DENSITY_DMAX_PERCENTILE,
        )
        .min(LINEAR_POSITIVE_MAX_SCENE_DENSITY_SPAN)
    });
    // Black point: a robust LOW density percentile, not the film base (d = 0). Low-key frames
    // (dusk, night, deep interiors) whose base sits a touch dark record scene shadows CLEARER
    // than base (d < 0); anchoring the black point at d = 0 pushed those pixels past the output
    // black point and crushed them (the 2026-06 corpus dusk/lake/party frames). Anchoring at the
    // actual dark percentile keeps their shadow DETAIL instead of clamping it flat. A
    // well-exposed frame records robust_d_min ~ 0, so its auto-levels are unchanged.
    let robust_d_min: [f64; 3] = std::array::from_fn(|c| {
        percentile_from_histogram(
            &density_hist[c],
            density_min[c],
            density_max[c],
            1.0 - DENSITY_DMAX_PERCENTILE,
        )
        .min(robust_d_max[c])
    });
    // Each channel's ACTUAL dynamic range (white point minus black point) is auto-levelled to
    // [0, 1] (the white balance) and sets the scene's output contrast range. Neutrality is
    // preserved because every channel maps its own [black, white] anchors to the same [0, 1].
    let channel_span: [f64; 3] =
        std::array::from_fn(|c| (robust_d_max[c] - robust_d_min[c]).max(EPSILON_T));
    let scene_density_span = channel_span
        .iter()
        .copied()
        .filter(|value| value.is_finite())
        .fold(f64::NEG_INFINITY, f64::max)
        .max(EPSILON_T);
    // Channels whose recorded span is implausibly narrow relative to the widest channel
    // are barely exposed for SCENE reasons (not film gamma); their auto-level gain is
    // bounded so a noisy sliver of signal is not amplified into a cast.
    let min_channel_scale = scene_density_span / LINEAR_POSITIVE_MAX_CHANNEL_GAIN_RATIO;
    let channel_scale: [f64; 3] =
        std::array::from_fn(|c| channel_span[c].max(min_channel_scale).max(EPSILON_T));
    let channel_gain_bounded: [bool; 3] =
        std::array::from_fn(|c| channel_scale[c] > channel_span[c] + 1e-12);
    // Thin negatives are stretched up to a print-like minimum output contrast.
    let render_density_span = scene_density_span.clamp(
        LINEAR_POSITIVE_MIN_RENDER_DENSITY_SPAN,
        LINEAR_POSITIVE_MAX_SCENE_DENSITY_SPAN,
    );

    // Pass 2.5 — bounded midtone equalisation evidence. A crossover error tints pixels
    // that SHOULD be neutral; a dominant sky or sunset is legitimately tinted. The two
    // are separated by per-pixel channel agreement: medians are taken only over
    // neutral-candidate pixels (normalised channels within a small spread — crossover
    // tints stay inside it, saturated subjects fall outside). A frame with too few
    // candidates offers no neutral evidence, and equalisation is skipped rather than
    // guessed from tinted content. Channels with bounded gains are excluded — their
    // imbalance was judged scene character.
    let mut norm_hist = vec![vec![0.0f64; HISTOGRAM_BINS]; 3];
    let mut window_pixels = 0u64;
    let mut evidence_weight = 0.0f64;
    for y in y_anchor_start..y_anchor_end {
        for x in x_anchor_start..x_anchor_end {
            let mut norm = [0.0f64; 3];
            for c in 0..3 {
                let d = density_after_base(img[[y, x, c]], max_val, base_density[c]);
                norm[c] = ((robust_d_max[c] - d).max(0.0) / channel_scale[c]).clamp(0.0, 1.0);
            }
            window_pixels += 1;
            let spread = norm.iter().copied().fold(f64::NEG_INFINITY, f64::max)
                - norm.iter().copied().fold(f64::INFINITY, f64::min);
            let weight = (-(spread / LINEAR_POSITIVE_NEUTRAL_EVIDENCE_SIGMA).powi(2)).exp();
            if weight > 1e-4 {
                evidence_weight += weight;
                for c in 0..3 {
                    norm_hist[c][histogram_bin(norm[c], 0.0, 1.0)] += weight;
                }
            }
        }
    }
    let evidence_floor = (window_pixels as f64 * LINEAR_POSITIVE_NEUTRAL_CANDIDATE_MIN_FRACTION)
        .max(LINEAR_POSITIVE_NEUTRAL_CANDIDATE_MIN_PIXELS as f64);
    let mut midtone_gamma = [1.0f64; 3];
    if evidence_weight >= evidence_floor {
        let median_normalized: [f64; 3] = std::array::from_fn(|c| {
            weighted_histogram_median(&norm_hist[c], evidence_weight).clamp(0.0, 1.0)
        });
        let participating: Vec<usize> = (0..3)
            .filter(|&c| {
                !channel_gain_bounded[c]
                    && median_normalized[c] > LINEAR_POSITIVE_MIDTONE_MEDIAN_FLOOR
                    && median_normalized[c] < 1.0 - LINEAR_POSITIVE_MIDTONE_MEDIAN_FLOOR
            })
            .collect();
        if participating.len() >= 2 {
            let log_target = participating
                .iter()
                .map(|&c| median_normalized[c].ln())
                .sum::<f64>()
                / participating.len() as f64;
            for &c in &participating {
                midtone_gamma[c] = (log_target / median_normalized[c].ln()).clamp(
                    LINEAR_POSITIVE_MIDTONE_GAMMA_MIN,
                    LINEAR_POSITIVE_MIDTONE_GAMMA_MAX,
                );
            }
        }
    }

    // Pass 3: per-channel inversion + normalisation + bounded midtone equalisation,
    // rescaled to the rendered density span.
    let mut out = Array3::<f64>::zeros((height, width, channels));
    for (y0, y1) in streaming::tile_ranges(height, streaming::DEFAULT_TILE_ROWS) {
        for y in y0..y1 {
            for x in 0..width {
                for c in 0..3 {
                    let d = density_after_base(img[[y, x, c]], max_val, base_density[c]);
                    let inverted = (robust_d_max[c] - d).max(0.0);
                    // Clamp to [0,1] to match the Pass 2.5 evidence pass. Pixels CLEARER than
                    // the estimated base (d < 0, common in dusk/night frames whose base sits a
                    // touch dark) invert to more than channel_scale; left unclamped they map
                    // BELOW the output black point (10^-span) and crush to an unrecoverable
                    // near-zero the tone stage cannot lift. Clamping pins the darkest scene
                    // content to the recoverable black point instead.
                    let normalized = (inverted / channel_scale[c]).clamp(0.0, 1.0);
                    let shaped = if (midtone_gamma[c] - 1.0).abs() > 1e-9 {
                        normalized.powf(midtone_gamma[c])
                    } else {
                        normalized
                    };
                    out[[y, x, c]] = density_to_transmittance(shaped * render_density_span);
                }
            }
        }
    }
    LinearPositiveResult {
        linear_rgb: out,
        base_transmittance,
        base_density,
        robust_d_max,
        channel_scale,
        scene_density_span,
        render_density_span,
        midtone_gamma,
    }
}

pub fn linear_division_diagnostic_image(
    img: &Array3<u16>,
    base_color: &[f64; 3],
    bit_depth: u8,
    robust_high_percentile: &[f64; 3],
) -> Array3<f64> {
    let (height, width, channels) = img.dim();
    assert_eq!(channels, 3, "Expected 3-channel image");

    let max_val = bit_depth_max(bit_depth);
    let base_transmittance: [f64; 3] =
        std::array::from_fn(|c| normalize_base_sample(base_color[c], max_val));
    let mut out = Array3::<f64>::zeros((height, width, channels));

    out.axis_chunks_iter_mut(Axis(0), streaming::DEFAULT_TILE_ROWS)
        .into_par_iter()
        .enumerate()
        .for_each(|(chunk_idx, mut out_chunk)| {
            let row_start = chunk_idx * streaming::DEFAULT_TILE_ROWS;
            let chunk_h = out_chunk.dim().0;
            for local_y in 0..chunk_h {
                let y = row_start + local_y;
                for x in 0..width {
                    for c in 0..3 {
                        let ratio =
                            linear_division_value(img[[y, x, c]], max_val, base_transmittance[c]);
                        out_chunk[[local_y, x, c]] = if robust_high_percentile[c] <= 1e-12 {
                            ratio
                        } else {
                            (ratio / robust_high_percentile[c]).clamp(0.0, 1.5)
                        };
                    }
                }
            }
        });

    out
}
