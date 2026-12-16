#!/usr/bin/env python3
"""apply_overrides.py - apply pilot-derived source-tier and mode corrections to manifest.csv.

All decisions come from the Phase-2 pilot (see report.md). Targeted edits, not a rebuild,
so the dedup/suffix work in the existing manifest is preserved. Backs up to manifest.preoverride.csv.

  1. Camera-scan negatives: swap TIFF-tier rows -> sibling RAW\\RAW_<n>.dng (DNG won the A/B).
  2. WY25 (RAW+SCAN): already-positive despite the r-suffix CoolScan naming -> mode=positive.
  3. Slide rolls (EUROSLIDES/THINSLIDES/SLIDEBANFF/SLIDECREEK): SCAN tier is VueScan-processed
     and far less red-crushed than the raw teal dump -> swap RAW rows to sibling SCAN\\<n>.tif.

Idempotent: rows already pointing at .dng / SCAN are left alone. size/sha256 are blanked on
swapped rows (no longer describe the file; only id/src/mode drive processing).
"""
import csv
import sys
from pathlib import Path

WORK = Path(r'D:\PROCESS_WORK')
CAMERA_TIFF = ('JACKSON', 'CHRISTMAS', 'NEWYEARS', 'ALTON')
# CoolScan rolls whose "RAW" scans are already-positive despite negative-style naming,
# confirmed by render test (negative mode produces garbage, positive mode is recognizable):
# WY25 (mild-warm forest) and EUROPE (orange-faded street/interior positives).
ALREADY_POSITIVE_COOLSCAN = ('WY25', 'EUROPE')


def main():
    mp = WORK / 'manifest.csv'
    with open(mp, newline='') as f:
        rows = list(csv.DictReader(f))
    fields = list(rows[0].keys())

    swap_dng = swap_scan = wy25 = loose = 0
    for r in rows:
        src = Path(r['src'])
        up = r['src'].upper()

        # 1. camera TIFF -> sibling DNG
        is_cam_tiff = ('\\TIFF\\' in up and any(f'\\{c}\\' in up for c in CAMERA_TIFF)) \
            or '\\ANALOGUE\\TIFF\\' in up
        if is_cam_tiff and src.suffix.lower() == '.tif':
            dng = src.parent.parent / 'RAW' / f'RAW_{src.stem}.dng'
            if dng.exists():
                r['src'] = str(dng)
                r['mode'] = 'negative'
                r['size'] = ''
                r['sha256'] = ''
                swap_dng += 1
                continue

        # 3. slide RAW -> sibling SCAN
        if '\\RAW\\' in up and any(f'\\{s}\\' in up for s in
                                   ('EUROSLIDES', 'THINSLIDES', 'SLIDEBANFF', 'SLIDECREEK')):
            scan_stem = ''.join(ch for ch in src.stem)
            import re
            scan_stem = re.sub(r'[rR](?=\d)', '', src.stem)
            scan = src.parent.parent / 'SCAN' / f'{scan_stem}.tif'
            if scan.exists():
                r['src'] = str(scan)
                r['mode'] = 'positive'
                r['size'] = ''
                r['sha256'] = ''
                swap_scan += 1
                continue

        # 2. Already-positive CoolScan rolls (WY25, EUROPE) -> positive
        if any(f'\\{roll}\\' in up for roll in ALREADY_POSITIVE_COOLSCAN):
            if r['mode'] != 'positive':
                r['mode'] = 'positive'
                wy25 += 1
            continue

        # 4. Loose root-level files (ANALOGUE\<ROLL>\file or ANALOGUE\file, no RAW/SCAN/TIFF
        # subdir) are all already-positive rescans: VARIED_EXPOSURE, LOCAL night scans, OLD
        # faded positives, CHRISTMAS's misfiled ALTON seaplanes. Camera \TIFF\ scans were
        # already swapped to DNG above and skipped via continue, so they never reach here.
        depth = len(src.parts) - 2  # parts: ['D:\\', 'ANALOGUE', <ROLL>, ..., file]
        if depth <= 2 and r['mode'] != 'positive':
            r['mode'] = 'positive'
            loose += 1

    import shutil
    shutil.copyfile(mp, WORK / 'manifest.preoverride.csv')
    with open(mp, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)

    from collections import Counter
    modes = Counter(r['mode'] for r in rows)
    print(f"camera TIFF->DNG swaps: {swap_dng}")
    print(f"slide RAW->SCAN swaps:  {swap_scan}")
    print(f"WY25 ->positive:        {wy25}")
    print(f"loose-root ->positive:  {loose}")
    print(f"manifest: {len(rows)} rows  negative={modes['negative']} positive={modes['positive']}")


if __name__ == '__main__':
    main()
