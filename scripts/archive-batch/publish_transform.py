#!/usr/bin/env python3
"""publish_transform.py - per-frame publish transforms for ScanStitch outputs.

Reads a ScanStitch output.tiff (16-bit linear ProPhoto RGB D50, ICC embedded),
optionally rotates 180 degrees and/or applies a bounded highlight-neutral white
balance (for cold slide scans), then writes:
  - a 16-bit TIFF with the source ICC profile preserved
  - an sRGB JPEG rendered from the same pixels (ProPhoto D50 -> Bradford -> sRGB D65)

Never touches the input file.
"""
import argparse
import sys
import numpy as np
import tifffile

# ProPhoto (ROMM) RGB -> XYZ D50
M_PROPHOTO_TO_XYZ_D50 = np.array([
    [0.7976749, 0.1351917, 0.0313534],
    [0.2880402, 0.7118741, 0.0000857],
    [0.0000000, 0.0000000, 0.8252100],
])
# Bradford-adapted XYZ D50 -> D65
M_D50_TO_D65 = np.array([
    [0.9555766, -0.0230393, 0.0631636],
    [-0.0282895, 1.0099416, 0.0210077],
    [0.0122982, -0.0204830, 1.3299098],
])
# XYZ D65 -> linear sRGB
M_XYZ_D65_TO_SRGB = np.array([
    [3.2404542, -1.5371385, -0.4985314],
    [-0.9692660, 1.8760108, 0.0415560],
    [0.0556434, -0.2040259, 1.0572252],
])
M_PROPHOTO_TO_SRGB = M_XYZ_D65_TO_SRGB @ M_D50_TO_D65 @ M_PROPHOTO_TO_XYZ_D50


def load_tiff(path):
    with tifffile.TiffFile(path) as tif:
        page = tif.pages[0]
        arr = page.asarray()
        icc = None
        tag = page.tags.get(34675)
        if tag is not None:
            icc = tag.value
    if arr.dtype != np.uint16 or arr.ndim != 3 or arr.shape[2] != 3:
        raise SystemExit(f"unexpected TIFF layout: dtype={arr.dtype} shape={arr.shape}")
    return arr, icc


def save_tiff(path, arr, icc):
    extratags = []
    if icc:
        extratags.append((34675, 7, len(icc), icc, True))
    tifffile.imwrite(path, arr, photometric='rgb', extratags=extratags)


def highlight_wb_gains(linear, lo=0.70, hi=1.80):
    """Bounded highlight-neutral white balance gains for a linear [0,1] image."""
    lum = linear @ np.array([0.2126, 0.7152, 0.0722])
    p90 = np.percentile(lum, 90.0)
    p999 = np.percentile(lum, 99.9)
    sel = (lum >= p90) & (lum <= p999)  # bright but not clipped
    if sel.sum() < 1000:
        return np.ones(3), 'wb-skip:too-few-highlights'
    m = np.array([np.percentile(linear[..., c][sel], 95.0) for c in range(3)])
    if m.min() <= 1e-6:
        return np.ones(3), 'wb-skip:degenerate'
    gains = m.max() / m
    gains = np.clip(gains, lo, hi)
    # Avoid pushing highlights into clipping: rescale if needed.
    peak = np.percentile((linear * gains).max(axis=-1), 99.95)
    if peak > 1.0:
        gains /= peak
    if np.abs(gains - 1.0).max() < 0.04:
        return np.ones(3), 'wb-noop:already-neutral'
    return gains, 'wb-applied:' + ','.join(f'{g:.3f}' for g in gains)


LUMA = np.array([0.2126, 0.7152, 0.0722])


def finalize(linear, infrared=False, inset=0.06, black_pct=1.0, white_pct=99.0,
             target_median=0.36, target_sat=0.42, max_sat_boost=1.40):
    """Deterministic bounded salvage grade for a linear ProPhoto [0,1] render.

    Per-channel black/white points both restore contrast AND neutralize crossed colour
    casts (washed CoolScan negatives; teal/magenta raw slides) - this is the white balance.
    A bounded gamma places the midtone; an adaptive saturation lift revives washed colour and
    auto-noops when the frame is already vivid. Statistics come from a central inset so scan
    borders/rebate don't poison them. Infrared (EIR) keeps its intentional false colour: a
    single luminance black/white stretch only, no per-channel neutralization, no saturation.
    Returns (graded_linear, note)."""
    h, w = linear.shape[:2]
    # Preserve the input dtype through the big-array ops (np.percentile returns float64, which
    # would silently upcast a float32 frame and double publish memory). lum_w keeps matmuls in dt.
    dt = linear.dtype
    lum_w = LUMA.astype(dt)
    iy, ix = int(h * inset), int(w * inset)
    core = linear[iy:h - iy, ix:w - ix].reshape(-1, 3)

    if infrared:
        lum = core @ lum_w
        b = dt.type(np.clip(np.percentile(lum, black_pct), 0.0, 0.30))
        wv = dt.type(np.clip(np.percentile(lum, white_pct), 0.45, 1.0))
        if wv - b < 0.05:
            return linear, 'ir-noop'
        out = np.clip((linear - b) / (wv - b), 0.0, 1.0)
        return out, f'ir-levels b={b:.3f} w={wv:.3f}'

    b = np.clip(np.percentile(core, black_pct, axis=0), 0.0, 0.30).astype(dt)
    wv = np.clip(np.percentile(core, white_pct, axis=0), 0.45, 1.0).astype(dt)
    if float(np.min(wv - b)) < 0.04:
        return linear, 'levels-noop:degenerate'
    out = np.clip((linear - b) / (wv - b), 0.0, 1.0)
    note = f'wb b={np.round(b,3).tolist()} w={np.round(wv,3).tolist()}'

    core_l = np.clip((core - b) / (wv - b), 0.0, 1.0)
    med = float(np.median(core_l @ lum_w))
    if 1e-6 < med < 0.999:   # med~1 (blank white) -> log(med)~0; skip gamma to avoid div-by-zero
        gamma = float(np.clip(np.log(target_median) / np.log(med), 0.60, 1.45))
        if abs(gamma - 1.0) > 0.02:
            out = np.power(out, gamma)
            core_l = np.power(core_l, gamma)
            note += f' g={gamma:.3f}'

    # Adaptivity needs a perceptual saturation measure: HSV S in display gamma, not linear
    # (linear chroma is tiny for everything and would always max the boost). Washed frames
    # land near 0.15, already-vivid frames near 0.45+ and auto-noop.
    disp = np.power(np.clip(core_l, 0.0, 1.0), 1 / 2.2)
    mx = disp.max(axis=1)
    sat = float(np.mean((mx - disp.min(axis=1)) / np.clip(mx, 1e-6, None)))
    if sat > 1e-4:
        boost = dt.type(np.clip(target_sat / sat, 1.0, max_sat_boost))
        if boost > 1.02:
            lum3 = (out @ lum_w)[..., None]
            out = np.clip(lum3 + (out - lum3) * boost, 0.0, 1.0)
            note += f' sat={boost:.2f}(s{sat:.2f})'
    return out, note


def to_srgb_jpeg(linear, path, quality=93):
    import imagecodecs
    srgb_lin = np.clip(linear @ M_PROPHOTO_TO_SRGB.T.astype(linear.dtype), 0.0, 1.0)
    enc = np.where(srgb_lin <= 0.0031308,
                   srgb_lin * 12.92,
                   1.055 * np.power(srgb_lin, 1 / 2.4) - 0.055)
    rgb8 = (np.clip(enc, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
    with open(path, 'wb') as f:
        f.write(imagecodecs.jpeg8_encode(rgb8, level=quality))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--in', dest='src', required=True)
    ap.add_argument('--out-tif')
    ap.add_argument('--out-jpg')
    ap.add_argument('--rot180', action='store_true')
    ap.add_argument('--rot90cw', action='store_true')
    ap.add_argument('--rot90ccw', action='store_true')
    ap.add_argument('--wb-slide', action='store_true')
    args = ap.parse_args()

    arr, icc = load_tiff(args.src)
    note = []
    if args.rot180:
        arr = arr[::-1, ::-1].copy()
        note.append('rot180')
    if args.rot90cw:
        arr = np.rot90(arr, k=-1).copy()
        note.append('rot90cw')
    if args.rot90ccw:
        arr = np.rot90(arr, k=1).copy()
        note.append('rot90ccw')

    linear = arr.astype(np.float64) / 65535.0
    if args.wb_slide:
        gains, msg = highlight_wb_gains(linear)
        note.append(msg)
        if not np.allclose(gains, 1.0):
            linear = np.clip(linear * gains, 0.0, 1.0)
            arr = (linear * 65535.0 + 0.5).astype(np.uint16)

    if args.out_tif:
        save_tiff(args.out_tif, arr, icc)
    if args.out_jpg:
        to_srgb_jpeg(linear, args.out_jpg)
    print(f"ok icc={'yes' if icc else 'MISSING'} {' '.join(note) if note else 'passthrough'}")


if __name__ == '__main__':
    main()
