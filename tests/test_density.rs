use approx::assert_relative_eq;
use ndarray::Array3;

#[test]
fn test_normalize_u16_to_float() {
    let mut img = Array3::<u16>::zeros((2, 2, 3));
    img[[0, 0, 0]] = 16383;
    img[[0, 0, 1]] = 8192;
    img[[0, 0, 2]] = 0;
    let float_img = scanstitch::density::normalize_to_float(&img, 14);
    assert_relative_eq!(float_img[[0, 0, 0]], 1.0, epsilon = 1e-4);
    assert_relative_eq!(float_img[[0, 0, 1]], 0.5, epsilon = 0.01);
    assert!(float_img[[0, 0, 2]] >= 1e-6);
}

#[test]
fn test_density_transmittance_paths_clamp_overrange_samples() {
    let mut img = Array3::<u16>::zeros((1, 2, 3));
    for c in 0..3 {
        img[[0, 0, c]] = 16_383;
        img[[0, 1, c]] = 65_535;
    }

    let normalized = scanstitch::density::normalize_to_float(&img, 14);
    assert_relative_eq!(normalized[[0, 0, 0]], 1.0, epsilon = 1e-12);
    assert_relative_eq!(normalized[[0, 1, 0]], 1.0, epsilon = 1e-12);

    let overrange_density = scanstitch::density::transmittance_to_density(4.0);
    assert_relative_eq!(overrange_density, 0.0, epsilon = 1e-12);
    assert_relative_eq!(
        scanstitch::density::density_to_transmittance(-2.0),
        1.0,
        epsilon = 1e-12
    );

    let result = scanstitch::density::phase3_invert_with_diagnostics(
        &img,
        &[65_535.0, 65_535.0, 65_535.0],
        14,
    );
    assert_eq!(result.diagnostics.base_transmittance, [1.0, 1.0, 1.0]);
    assert!(result
        .positive_density
        .iter()
        .all(|value| value.is_finite()));
}

#[test]
fn test_positive_scan_normalization_preserves_luminance_order_without_density_inversion() {
    let mut img = Array3::<u16>::zeros((1, 3, 3));
    for c in 0..3 {
        img[[0, 0, c]] = 0;
        img[[0, 1, c]] = 8192;
        img[[0, 2, c]] = 16383;
    }

    let positive = scanstitch::density::normalize_positive_scan_to_linear_rgb(&img, 14);

    assert_relative_eq!(positive[[0, 0, 0]], 0.0, epsilon = 1e-12);
    assert_relative_eq!(positive[[0, 2, 0]], 1.0, epsilon = 1e-12);
    assert!(
        positive[[0, 0, 0]] < positive[[0, 1, 0]] && positive[[0, 1, 0]] < positive[[0, 2, 0]],
        "positive-mode normalization must not apply density-domain inversion"
    );
}

#[test]
fn test_density_conversion_roundtrip() {
    let t = 0.5f64;
    let d = scanstitch::density::transmittance_to_density(t);
    let t2 = scanstitch::density::density_to_transmittance(d);
    assert_relative_eq!(t, t2, epsilon = 1e-10);
}

#[test]
fn test_direct_density_render_transmittance_normalizes_optical_density_range() {
    let mut density = Array3::<f64>::zeros((1, 3, 3));
    for c in 0..3 {
        density[[0, 0, c]] = 0.0;
        density[[0, 1, c]] = 2.5;
        density[[0, 2, c]] = 5.0;
    }

    let raw_transmittance = scanstitch::density::density_image_to_transmittance(&density);
    let render_transmittance =
        scanstitch::density::density_image_to_normalized_transmittance(&density, 5.0);

    assert_relative_eq!(render_transmittance[[0, 0, 0]], 1.0, epsilon = 1e-12);
    assert_relative_eq!(
        render_transmittance[[0, 1, 0]],
        10f64.powf(-0.5),
        epsilon = 1e-12
    );
    assert_relative_eq!(render_transmittance[[0, 2, 0]], 0.1, epsilon = 1e-12);
    assert!(
        raw_transmittance[[0, 2, 0]] < 0.000_02,
        "unbounded scanner optical density would collapse direct-density render shadows"
    );
}

#[test]
fn test_phase3_uses_shared_robust_dmax_for_all_channels() {
    let mut img = Array3::<u16>::zeros((1, 256, 3));
    let base = [12_000u16, 8_000, 4_000];
    for x in 0..256 {
        let t = x as f64 / 255.0;
        img[[0, x, 0]] = (base[0] as f64 * (0.80 - 0.50 * t)).round().max(1.0) as u16;
        img[[0, x, 1]] = (base[1] as f64 * (0.85 - 0.25 * t)).round().max(1.0) as u16;
        img[[0, x, 2]] = (base[2] as f64 * (0.90 - 0.10 * t)).round().max(1.0) as u16;
    }

    let result = scanstitch::density::phase3_invert_with_diagnostics(
        &img,
        &[base[0] as f64, base[1] as f64, base[2] as f64],
        14,
    );
    let max_channel_dmax = result
        .diagnostics
        .robust_d_max
        .iter()
        .copied()
        .fold(f64::NEG_INFINITY, f64::max);

    assert_relative_eq!(
        result.diagnostics.shared_robust_d_max,
        max_channel_dmax,
        epsilon = 1e-12
    );
    assert!(
        result.diagnostics.robust_d_max[0] > result.diagnostics.robust_d_max[1]
            && result.diagnostics.robust_d_max[1] > result.diagnostics.robust_d_max[2],
        "fixture should exercise uneven per-channel density ranges: {:?}",
        result.diagnostics.robust_d_max
    );
    assert!(
        result.positive_density[[0, 0, 2]] > result.positive_density[[0, 255, 2]],
        "blue channel should be inverted against shared Dmax instead of its smaller channel-local Dmax"
    );
}

#[test]
fn test_base_subtraction_in_density() {
    let base_t = [0.7, 0.4, 0.2];
    let base_d: Vec<f64> = base_t
        .iter()
        .map(|&t| scanstitch::density::transmittance_to_density(t))
        .collect();
    let pixel_t = [0.5, 0.3, 0.15];
    let pixel_d: Vec<f64> = pixel_t
        .iter()
        .map(|&t| scanstitch::density::transmittance_to_density(t))
        .collect();
    let sub: Vec<f64> = pixel_d
        .iter()
        .zip(base_d.iter())
        .map(|(d, db)| d - db)
        .collect();
    for &s in &sub {
        assert!(s >= -0.01, "negative density: {}", s);
    }
}

#[test]
fn test_density_inversion() {
    let d_values = [0.1, 0.5, 1.0, 1.5];
    let d_max = 1.8;
    let inverted: Vec<f64> = d_values.iter().map(|&d| d_max - d).collect();
    assert!(inverted[0] > inverted[3]);
    assert_relative_eq!(inverted[0], 1.7, epsilon = 0.01);
}

#[test]
fn test_full_phase3_pipeline() {
    let mut img = Array3::<u16>::zeros((100, 100, 3));
    let base_rgb = [12000u16, 7000, 3000];
    for y in 0..100 {
        for x in 0..100 {
            if x < 10 {
                img[[y, x, 0]] = base_rgb[0];
                img[[y, x, 1]] = base_rgb[1];
                img[[y, x, 2]] = base_rgb[2];
            } else {
                img[[y, x, 0]] = 6000;
                img[[y, x, 1]] = 3500;
                img[[y, x, 2]] = 1500;
            }
        }
    }
    let base_color = [base_rgb[0] as f64, base_rgb[1] as f64, base_rgb[2] as f64];
    let result = scanstitch::density::phase3_invert(&img, &base_color, 14);
    let (h, w, c) = result.dim();
    assert_eq!((h, w, c), (100, 100, 3));
    for y in 0..h {
        for x in 0..w {
            for ch in 0..c {
                let v = result[[y, x, ch]];
                assert!(v >= 0.0, "negative density: {} at ({},{},{})", v, y, x, ch);
            }
        }
    }
}

#[test]
fn test_phase3_does_not_hard_clip_dense_pixels() {
    let mut img = Array3::<u16>::zeros((1, 3, 3));
    let base = [12000u16, 7000, 3000];
    for c in 0..3 {
        img[[0, 0, c]] = base[c];
        img[[0, 1, c]] = (base[c] / 2).max(1);
        img[[0, 2, c]] = 64;
    }

    let result = scanstitch::density::phase3_invert(
        &img,
        &[base[0] as f64, base[1] as f64, base[2] as f64],
        14,
    );

    assert!(
        result.iter().copied().fold(0.0, f64::max) > 1.0,
        "phase3 should preserve density headroom instead of clipping to [0,1]"
    );
}

#[test]
fn test_phase3_uses_robust_percentile_not_exact_max() {
    let mut img = Array3::<u16>::zeros((1, 1000, 3));
    let base = [12000u16, 7000, 3000];
    for x in 0..1000 {
        for c in 0..3 {
            img[[0, x, c]] = if x == 999 { 8 } else { (base[c] / 2).max(1) };
        }
    }

    let result = scanstitch::density::phase3_invert_with_diagnostics(
        &img,
        &[base[0] as f64, base[1] as f64, base[2] as f64],
        14,
    );

    for c in 0..3 {
        assert!(
            result.diagnostics.robust_d_max[c] < result.diagnostics.exact_d_max[c],
            "channel {} robust Dmax should ignore the single extreme outlier",
            c
        );
        assert!(
            result.diagnostics.clamped_to_zero[c] > 0,
            "channel {} should clamp the outlier against the robust Dmax",
            c
        );
    }
}

#[test]
fn test_phase3_dmax_percentile_ignores_sparse_clipped_border_pixels() {
    let mut img = Array3::<u16>::zeros((1, 1000, 3));
    let base = [12000u16, 7000, 3000];
    for x in 0..1000 {
        for c in 0..3 {
            img[[0, x, c]] = if x >= 995 { 8 } else { (base[c] / 2).max(1) };
        }
    }

    let result = scanstitch::density::phase3_invert_with_diagnostics(
        &img,
        &[base[0] as f64, base[1] as f64, base[2] as f64],
        14,
    );

    for c in 0..3 {
        assert!(
            result.diagnostics.robust_d_max[c] < result.diagnostics.exact_d_max[c],
            "channel {c} Dmax should ignore a 0.5% clipped-border tail"
        );
    }
}

#[test]
fn test_phase3_film_base_changes_channel_balance() {
    let mut img = Array3::<u16>::zeros((1, 8, 3));
    for x in 0..8 {
        img[[0, x, 0]] = 6000 + x as u16 * 200;
        img[[0, x, 1]] = 3600 + x as u16 * 120;
        img[[0, x, 2]] = 1800 + x as u16 * 60;
    }

    let neutral_base = [9000.0, 9000.0, 9000.0];
    let orange_base = [9000.0, 4500.0, 2200.0];
    let neutral = scanstitch::density::phase3_invert(&img, &neutral_base, 14);
    let orange = scanstitch::density::phase3_invert(&img, &orange_base, 14);

    let neutral_green_red = neutral[[0, 3, 1]] / neutral[[0, 3, 0]].max(1e-9);
    let orange_green_red = orange[[0, 3, 1]] / orange[[0, 3, 0]].max(1e-9);

    assert!(
        (neutral_green_red - orange_green_red).abs() > 0.05,
        "film-base color should affect rendered channel balance"
    );
}

#[test]
fn test_invert_negative_to_linear_positive_white_balances_per_channel_ranges() {
    // A neutral grey scene recorded through an orange film base. The base attenuates
    // channels unequally (R passes most, B least) AND each channel records a different
    // scene-density range (modelled here as per-channel gamma 0.78/0.62/0.50 — real C-41
    // channel-contrast spreads stay within roughly a 1.6x ratio). A correct per-channel
    // inversion auto-levels each channel against its OWN robust Dmax, so a neutral scene
    // must come back neutral (R == G == B at every pixel). A shared-Dmax inversion would
    // leave a per-channel cast on the narrower-range channels. (Spreads beyond ~1.6x are
    // scene/exposure effects, not film gamma, and are deliberately NOT fully levelled —
    // see test_invert_negative_to_linear_positive_bounds_barely_exposed_channel_stretch.)
    let width = 64usize;
    let base = [13_000.0f64, 6_000.0, 3_000.0];
    let gamma = [0.78f64, 0.62, 0.50];
    let mut img = Array3::<u16>::zeros((1, width, 3));
    for x in 0..width {
        let s = x as f64 / (width as f64 - 1.0); // neutral scene ramp, identical per channel
        for c in 0..3 {
            // d_after_base(c) = gamma[c] * s  =>  sample(c) = base[c] * 10^(-gamma[c]*s)
            let sample = base[c] * 10f64.powf(-gamma[c] * s);
            img[[0, x, c]] = sample.round().clamp(1.0, 16_383.0) as u16;
        }
    }

    let positive = scanstitch::density::invert_negative_to_linear_positive(&img, &base, 14);

    assert_eq!(positive.dim(), (1, width, 3));
    for x in 0..width {
        let r = positive[[0, x, 0]];
        let g = positive[[0, x, 1]];
        let b = positive[[0, x, 2]];
        for v in [r, g, b] {
            assert!(
                (0.0..=1.0).contains(&v),
                "linear positive must be in [0,1], got {v} at x={x}"
            );
        }
        let max = r.max(g).max(b);
        let min = r.min(g).min(b);
        assert!(
            max - min <= 0.05 * max + 1e-3,
            "neutral scene through orange base must invert to neutral positive at x={x}: [{r:.4},{g:.4},{b:.4}]"
        );
    }

    // It must still be a positive: the most-exposed (densest-negative) end is brightest.
    assert!(
        positive[[0, width - 1, 0]] > positive[[0, 0, 0]],
        "inverted output must increase with scene exposure"
    );
}

#[test]
fn test_invert_negative_to_linear_positive_preserves_scene_density_range() {
    // A contrasty scene (wide recorded density span) must come back with deeper blacks than
    // a flat scene (narrow span). Normalising every scene to the same fixed range would wash
    // out high-contrast outdoor frames; the scene's own density span sets the output range.
    let width = 64usize;
    let base = [13_000.0f64, 6_000.0, 3_000.0];
    let build = |span: f64| {
        let mut img = Array3::<u16>::zeros((1, width, 3));
        for x in 0..width {
            let s = x as f64 / (width as f64 - 1.0); // neutral scene ramp
            for c in 0..3 {
                let sample = base[c] * 10f64.powf(-span * s);
                img[[0, x, c]] = sample.round().clamp(1.0, 16_383.0) as u16;
            }
        }
        img
    };

    let contrasty = scanstitch::density::invert_negative_to_linear_positive(&build(2.0), &base, 14);
    let flat = scanstitch::density::invert_negative_to_linear_positive(&build(0.8), &base, 14);

    let min_of = |img: &Array3<f64>| {
        (0..width)
            .map(|x| img[[0, x, 1]])
            .fold(f64::INFINITY, f64::min)
    };
    let contrasty_black = min_of(&contrasty);
    let flat_black = min_of(&flat);

    // Both scenes place their brightest point at full white.
    assert!(contrasty[[0, width - 1, 1]] > 0.95 && flat[[0, width - 1, 1]] > 0.95);
    // The contrasty scene's blacks must sit well below the flat scene's blacks.
    assert!(
        contrasty_black < 0.5 * flat_black,
        "scene density span must be preserved: contrasty black {contrasty_black:.4} should be far deeper than flat black {flat_black:.4}"
    );
}

#[test]
fn test_invert_negative_to_linear_positive_ignores_dense_edge_bands() {
    // A nearly-opaque scanner-bar/rebate band that survives the border crop must not poison
    // the density anchors: the white anchor and white balance have to come from interior
    // scene content, not from an edge artifact several decades denser than any scene.
    let width = 64usize;
    let height = 40usize;
    let base = [13_000.0f64, 6_000.0, 3_000.0];
    let build = |poison_rows: usize| {
        let mut img = Array3::<u16>::zeros((height, width, 3));
        for y in 0..height {
            for x in 0..width {
                let s = x as f64 / (width as f64 - 1.0); // neutral scene ramp, span 0.8
                for c in 0..3 {
                    let sample = if y < poison_rows {
                        1.0 // nearly opaque scan-edge band (~3.9D above base)
                    } else {
                        base[c] * 10f64.powf(-0.8 * s)
                    };
                    img[[y, x, c]] = sample.round().clamp(1.0, 16_383.0) as u16;
                }
            }
        }
        img
    };

    let clean = scanstitch::density::invert_negative_to_linear_positive(&build(0), &base, 14);
    let poisoned = scanstitch::density::invert_negative_to_linear_positive(&build(2), &base, 14);

    // Interior scene pixels must render the same with or without the edge band.
    let y_probe = height / 2;
    for x in 0..width {
        for c in 0..3 {
            let delta = (poisoned[[y_probe, x, c]] - clean[[y_probe, x, c]]).abs();
            assert!(
                delta < 0.06,
                "edge band must not shift interior rendering: x={x} c={c} clean={:.4} poisoned={:.4}",
                clean[[y_probe, x, c]],
                poisoned[[y_probe, x, c]]
            );
        }
    }
    assert!(
        (0..width)
            .map(|x| poisoned[[y_probe, x, 1]])
            .fold(f64::NEG_INFINITY, f64::max)
            > 0.85,
        "interior scene highlights must stay bright despite the edge band"
    );
}

#[test]
fn test_invert_negative_to_linear_positive_caps_implausible_density_span() {
    // No C-41 scene records 3.5 decades above base; if the anchors claim such a span the
    // render range is capped at a plausible film maximum so content is not crushed black.
    let width = 64usize;
    let base = [13_000.0f64, 6_000.0, 3_000.0];
    let mut img = Array3::<u16>::zeros((1, width, 3));
    for x in 0..width {
        let s = x as f64 / (width as f64 - 1.0);
        for c in 0..3 {
            let sample = base[c] * 10f64.powf(-3.5 * s);
            img[[0, x, c]] = sample.round().clamp(1.0, 16_383.0) as u16;
        }
    }

    let positive = scanstitch::density::invert_negative_to_linear_positive(&img, &base, 14);
    let darkest = (0..width)
        .map(|x| positive[[0, x, 1]])
        .fold(f64::INFINITY, f64::min);
    assert!(
        darkest > 10f64.powf(-2.5),
        "render span must be capped at a plausible film range, got darkest {darkest:.5}"
    );
}

#[test]
fn test_invert_negative_to_linear_positive_enforces_minimum_render_contrast() {
    // A thin, flat negative (narrow recorded density span) must still render with
    // print-like contrast: without a minimum output span the deepest black is
    // 10^-span (>= 0.2 linear for span 0.7), a milky grey. Like printing a thin
    // negative on harder paper, the render stretches small spans up to a floor.
    let width = 64usize;
    let base = [13_000.0f64, 6_000.0, 3_000.0];
    let mut img = Array3::<u16>::zeros((1, width, 3));
    for x in 0..width {
        let s = x as f64 / (width as f64 - 1.0); // neutral scene ramp, span 0.7
        for c in 0..3 {
            let sample = base[c] * 10f64.powf(-0.7 * s);
            img[[0, x, c]] = sample.round().clamp(1.0, 16_383.0) as u16;
        }
    }

    let positive = scanstitch::density::invert_negative_to_linear_positive(&img, &base, 14);

    let darkest = (0..width)
        .map(|x| positive[[0, x, 1]])
        .fold(f64::INFINITY, f64::min);
    let brightest = (0..width)
        .map(|x| positive[[0, x, 1]])
        .fold(f64::NEG_INFINITY, f64::max);
    assert!(brightest > 0.95, "white anchor must stay white");
    assert!(
        darkest < 0.06,
        "thin negatives must render with at least print-like contrast, got black floor {darkest:.4}"
    );
    assert!(
        darkest > 0.005,
        "contrast normalisation must not over-stretch a flat scene to crushed black, got {darkest:.5}"
    );
}

#[test]
fn test_invert_negative_to_linear_positive_bounds_barely_exposed_channel_stretch() {
    // A tungsten night scene barely exposes the blue layer: its recorded span is far
    // narrower than red's for SCENE reasons, not film-gamma reasons. Fully auto-levelling
    // blue would amplify its (noisy) sliver of signal ~3x into a teal cast. Per-channel
    // gains are therefore bounded to a plausible film-gamma spread; beyond that the
    // imbalance is treated as scene character and kept.
    let width = 64usize;
    let base = [13_000.0f64, 6_000.0, 3_000.0];
    let gamma = [0.90f64, 0.62, 0.28]; // R/B ratio 3.2 — far beyond any film-gamma spread
    let mut img = Array3::<u16>::zeros((1, width, 3));
    for x in 0..width {
        let s = x as f64 / (width as f64 - 1.0);
        for c in 0..3 {
            let sample = base[c] * 10f64.powf(-gamma[c] * s);
            img[[0, x, c]] = sample.round().clamp(1.0, 16_383.0) as u16;
        }
    }

    let result =
        scanstitch::density::invert_negative_to_linear_positive_with_diagnostics(&img, &base, 14);
    let positive = &result.linear_rgb;

    let floor_of = |c: usize| {
        (0..width)
            .map(|x| positive[[0, x, c]])
            .fold(f64::INFINITY, f64::min)
    };
    let red_floor = floor_of(0);
    let blue_floor = floor_of(2);
    assert!(
        red_floor < 0.06,
        "fully recorded red channel keeps deep blacks, got {red_floor:.4}"
    );
    assert!(
        blue_floor > 3.0 * red_floor,
        "barely-exposed blue must not be stretched to full black: blue {blue_floor:.4} red {red_floor:.4}"
    );
    assert!(
        result.channel_scale[2] > result.robust_d_max[2] + 1e-9,
        "blue scale must be bounded above its tiny recorded span: scale {:.4} dmax {:.4}",
        result.channel_scale[2],
        result.robust_d_max[2]
    );
}

#[test]
fn test_invert_negative_to_linear_positive_equalizes_midtone_crossover() {
    // Channels that share endpoints but distribute density differently through the
    // midtones (different film-layer curve shapes / imperfect base estimates) produce a
    // midtone colour crossover after plain range normalisation: whites and blacks neutral,
    // mids tinted. A bounded per-channel midtone equalisation pulls the channel medians
    // together so a neutral grey ramp stays neutral through the middle as well.
    let width = 257usize;
    let base = [13_000.0f64, 6_000.0, 3_000.0];
    let exponent = [1.0f64, 1.18, 0.88];
    let mut img = Array3::<u16>::zeros((1, width, 3));
    for x in 0..width {
        let s = x as f64 / (width as f64 - 1.0);
        for c in 0..3 {
            // Same 0..0.9 density range per channel, different mid-curve shapes.
            let sample = base[c] * 10f64.powf(-0.9 * s.powf(exponent[c]));
            img[[0, x, c]] = sample.round().clamp(1.0, 16_383.0) as u16;
        }
    }

    let result =
        scanstitch::density::invert_negative_to_linear_positive_with_diagnostics(&img, &base, 14);
    let positive = &result.linear_rgb;

    // The midtone crossover must be largely neutralised at the centre of the ramp.
    let x_mid = width / 2;
    let r = positive[[0, x_mid, 0]];
    let g = positive[[0, x_mid, 1]];
    let b = positive[[0, x_mid, 2]];
    let max = r.max(g).max(b);
    let min = r.min(g).min(b);
    assert!(
        max - min < 0.10 * max,
        "midtone crossover must be equalised: mid pixel [{r:.4},{g:.4},{b:.4}]"
    );
    // Endpoints stay neutral (gamma equalisation fixes mids without disturbing ends).
    for x in [0, width - 1] {
        let r = positive[[0, x, 0]];
        let g = positive[[0, x, 1]];
        let b = positive[[0, x, 2]];
        let max = r.max(g).max(b);
        let min = r.min(g).min(b);
        assert!(
            max - min <= 0.05 * max + 1e-3,
            "endpoints must stay neutral at x={x}: [{r:.4},{g:.4},{b:.4}]"
        );
    }
    // Diagnostics expose the applied per-channel midtone gammas. Note the direction:
    // G's density curve bows DOWN (exponent > 1 on the scene ramp), so its NORMALIZED
    // median (1 - s^1.4 at the median pixel) sits HIGH and needs gamma > 1 to pull it
    // back to the joint target; B is the mirror case.
    assert!(
        result.midtone_gamma[1] > 1.0 + 1e-3 && result.midtone_gamma[2] < 1.0 - 1e-3,
        "midtone gammas should reflect the correction: {:?}",
        result.midtone_gamma
    );
}

#[test]
fn test_invert_negative_to_linear_positive_preserves_scene_dominant_tint() {
    // A dusk sky filling most of the frame is legitimately blue-cyan: its channels
    // disagree strongly, so it must NOT be treated as a crossover error. Midtone
    // equalisation takes its evidence only from neutral-candidate pixels (channels in
    // near-agreement). Here the candidates already agree, so the gammas stay at 1 and
    // the saturated sky survives untouched.
    let width = 256usize;
    let base = [13_000.0f64, 6_000.0, 3_000.0];
    let mut img = Array3::<u16>::zeros((4, width, 3));
    for y in 0..4 {
        for x in 0..width {
            let s = x as f64 / (width as f64 - 1.0);
            for c in 0..3 {
                let d = if y < 3 {
                    // 75% of frame: strongly tinted "sky" — channel densities far apart.
                    match c {
                        0 => 0.30 + 0.25 * s, // red dense (sky bright in B/G, dim in R)
                        1 => 0.62 + 0.25 * s,
                        _ => 0.70 + 0.25 * s,
                    }
                } else {
                    // 25% of frame: a truly neutral ramp (identical per channel).
                    0.95 * s
                };
                let sample = base[c] * 10f64.powf(-d);
                img[[y, x, c]] = sample.round().clamp(1.0, 16_383.0) as u16;
            }
        }
    }

    let result =
        scanstitch::density::invert_negative_to_linear_positive_with_diagnostics(&img, &base, 14);

    for c in 0..3 {
        assert!(
            (result.midtone_gamma[c] - 1.0).abs() < 0.06,
            "neutral candidates agree, so the tinted sky must not drive the gammas: {:?}",
            result.midtone_gamma
        );
    }
}
