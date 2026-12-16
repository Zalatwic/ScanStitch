#!/usr/bin/env python3
"""classify_modes.py - set per-frame negative/positive mode using the pipeline's own
orange-mask probe, reimplemented exactly from src/positive_input.rs but reading sampled
pixels from a memory-map so it runs in minutes, not hours.

likely_negative_like == true  -> negative mode (true orange-mask negative)
likely_negative_like == false -> positive mode (already-positive / slide / VueScan-inverted)

Reads manifest.csv, writes manifest.csv (backing up the prior copy), and a per-frame
classify.csv audit trail. Read-only on ANALOGUE.
"""
import argparse
import csv
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import tifffile

# Constants mirror src/positive_input.rs exactly.
MAX_SAMPLES = 250_000
RG_RATIO, GB_RATIO, RB_DELTA, MIN_RED = 1.25, 1.08, 0.08, 0.08
SCORE_WARN, SCORE_MIN_RG, SCORE_MIN_GB = 0.95, 2.0, 1.35


def orange_mask_score(rg, gb, rb, red):
    rg_c = np.clip((rg - 1.0) / max(RG_RATIO - 1.0, 1e-9), 0.0, 1.0)
    gb_c = np.clip((gb - 1.0) / max(GB_RATIO - 1.0, 1e-9), 0.0, 1.0)
    rb_c = np.clip(rb / max(RB_DELTA, 1e-9), 0.0, 1.0)
    rl_c = np.clip(red / max(MIN_RED, 1e-9), 0.0, 1.0)
    return rg_c * 0.35 + gb_c * 0.25 + rb_c * 0.25 + rl_c * 0.15


def classify(src):
    """Return (mode, medians, rg, gb, score, neg_like) for one scan file."""
    try:
        try:
            arr = tifffile.memmap(src)        # fast path: uncompressed scans
        except (ValueError, MemoryError):
            arr = tifffile.imread(src)        # compressed fallback
        if arr.ndim == 2:
            arr = np.stack([arr] * 3, axis=-1)
        if arr.shape[2] >= 4:
            arr = arr[..., :3]
        elif arr.shape[2] != 3:
            arr = arr[..., :3]
        h, w = arr.shape[:2]
        stride = max(1, int(np.ceil(np.sqrt((h * w) / MAX_SAMPLES))))
        samp = np.asarray(arr[::stride, ::stride, :3], dtype=np.float64)
        maxv = 65535.0 if arr.dtype == np.uint16 else float(np.iinfo(arr.dtype).max)
        samp = np.clip(samp / maxv, 0.0, 1.0).reshape(-1, 3)
        med = np.median(samp, axis=0)
        rg = (med[0] + 1e-9) / (med[1] + 1e-9)
        gb = (med[1] + 1e-9) / (med[2] + 1e-9)
        rb = med[0] - med[2]
        score = orange_mask_score(rg, gb, rb, med[0])
        # An un-inverted C-41 negative carries the orange film-mask: red>green>blue in BOTH
        # ratios. This signature survives even when the scan is dark/dense (BANFF rg=5.4 but
        # low medians), where the pipeline's absolute-level gates miss it. Two ways in:
        #   hard  - camera/DSLR negatives: milder orange but adequate brightness (JACKSON)
        #   ratio - CoolScan negatives: strong orange in both ratios, any brightness (BANFF)
        # Already-positive scans (slides, VueScan-inverted, warm sunsets with low green) and
        # the WY25 already-positive roll (rg 1.87, R-B 0.065) all fall below both -> positive.
        hard = med[0] >= MIN_RED and rg >= RG_RATIO and gb >= GB_RATIO and rb >= RB_DELTA
        ratio = rg >= SCORE_MIN_RG and gb >= SCORE_MIN_GB
        neg_like = bool(hard or ratio)
        return ('negative' if neg_like else 'positive', med, rg, gb, score, neg_like, '')
    except Exception as e:  # noqa: BLE001
        return (None, [0, 0, 0], 0, 0, 0, None, repr(e))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--work-dir', default=r'D:\PROCESS_WORK')
    ap.add_argument('--workers', type=int, default=6)
    ap.add_argument('--validate-only', action='store_true')
    args = ap.parse_args()
    work = Path(args.work_dir)

    with open(work / 'manifest.csv', newline='') as f:
        rows = list(csv.DictReader(f))

    print(f"classifying {len(rows)} frames, {args.workers} workers ...")
    results, flips, errs, done = {}, 0, 0, 0
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(classify, r['src']): r for r in rows}
        for fut in as_completed(futs):
            r = futs[fut]
            mode, med, rg, gb, score, neg, err = fut.result()
            done += 1
            if mode is None:
                errs += 1
                print(f"  ERR {r['id']} {r['src']}: {err}")
                results[r['id']] = (r['mode'], med, rg, gb, score, neg, err)
                continue
            results[r['id']] = (mode, med, rg, gb, score, neg, '')
            if mode != r['mode']:
                flips += 1
            if done % 200 == 0:
                print(f"  {done}/{len(rows)} ({flips} flips so far)")

    # Audit trail.
    with open(work / 'classify.csv', 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['id', 'src', 'old_mode', 'new_mode', 'r_med', 'g_med', 'b_med',
                    'rg', 'gb', 'orange_score', 'neg_like', 'error'])
        for r in rows:
            mode, med, rg, gb, score, neg, err = results[r['id']]
            w.writerow([r['id'], r['src'], r['mode'], mode,
                        f'{med[0]:.4f}', f'{med[1]:.4f}', f'{med[2]:.4f}',
                        f'{rg:.3f}', f'{gb:.3f}', f'{score:.3f}', neg, err])

    n_neg = sum(1 for r in rows if results[r['id']][0] == 'negative')
    n_pos = sum(1 for r in rows if results[r['id']][0] == 'positive')
    print(f"flips={flips} errors={errs}  ->  negative={n_neg} positive={n_pos}")

    if args.validate_only:
        return
    import shutil
    shutil.copyfile(work / 'manifest.csv', work / 'manifest.premode.csv')
    for r in rows:
        m = results[r['id']][0]
        if m:
            r['mode'] = m
    with open(work / 'manifest.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    print(f"manifest.csv rewritten ({flips} mode changes); prior saved as manifest.premode.csv")


if __name__ == '__main__':
    main()
