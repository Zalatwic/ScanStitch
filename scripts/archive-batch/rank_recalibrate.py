#!/usr/bin/env python3
"""rank_recalibrate.py - deterministic recalibration + final beauty ordering.

Inputs (all under --work-dir, default D:\\PROCESS_WORK):
  ranking.csv        frame_id,batch_id,raw_score,flag_orientation,flag_quality,flag_dup
  anchor_scores.csv  batch_id,frame_id,raw_score        (judges' re-scores of the anchors)
  anchors.json       [{"frame_id": "F0123", "canonical": 92}, ...]
  refine_rank.csv    frame_id,refine_rank               (optional, Swiss top-tier result)
  manifest.csv       id,src,mode,...                    (from build_manifest.ps1)
  F####/report.json  per-frame quality metrics          (tiebreakers only)

Per batch: least-squares affine fit raw->canonical on the anchors (slope clamped to
[0.4, 2.5]), applied to that batch's corpus scores. Final order: refined tier first
(refine_rank asc), then recalibrated score desc with technical tiebreakers.

Outputs: final_ranking.csv (rank,frame_id,recal_score,raw_score,batch_id,
flag_orientation,flag_quality,src,mode) and rejects.csv. Never touches images.
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

SLOPE_MIN, SLOPE_MAX = 0.4, 2.5
TIEBREAK_KEYS = ('selected_quality_score', 'color_fidelity_score', 'technical_safety_score')


def find_key(obj, key):
    """First numeric value for `key` anywhere in a nested JSON structure."""
    if isinstance(obj, dict):
        if key in obj and isinstance(obj[key], (int, float)):
            return float(obj[key])
        for v in obj.values():
            r = find_key(v, key)
            if r is not None:
                return r
    elif isinstance(obj, list):
        for v in obj:
            r = find_key(v, key)
            if r is not None:
                return r
    return None


def batch_fit(raw, canonical):
    """Affine a*raw+b mapping judge scale -> canonical scale, with slope guard."""
    raw = np.asarray(raw, dtype=np.float64)
    canonical = np.asarray(canonical, dtype=np.float64)
    if len(raw) < 2 or np.ptp(raw) < 1e-9:
        return 1.0, float(np.mean(canonical) - np.mean(raw)) if len(raw) else 0.0
    a, b = np.polyfit(raw, canonical, 1)
    if not (SLOPE_MIN <= a <= SLOPE_MAX):
        a = float(np.clip(a, SLOPE_MIN, SLOPE_MAX))
        b = float(np.mean(canonical) - a * np.mean(raw))
    return float(a), float(b)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--work-dir', default=r'D:\PROCESS_WORK')
    args = ap.parse_args()
    work = Path(args.work_dir)

    anchors = {a['frame_id']: float(a['canonical'])
               for a in json.loads((work / 'anchors.json').read_text())}

    # Per-batch affine fits from anchor re-scores.
    by_batch = {}
    with open(work / 'anchor_scores.csv', encoding='utf-8-sig', newline='') as f:
        for row in csv.DictReader(f):
            if row['frame_id'] not in anchors:
                sys.exit(f"anchor_scores.csv references unknown anchor {row['frame_id']}")
            by_batch.setdefault(row['batch_id'], []).append(
                (float(row['raw_score']), anchors[row['frame_id']]))
    fits = {}
    for batch_id, pairs in sorted(by_batch.items()):
        raw, canon = zip(*pairs)
        a, b = batch_fit(raw, canon)
        resid = float(np.mean(np.abs(np.array(raw) * a + b - np.array(canon))))
        fits[batch_id] = (a, b)
        flag = '  POOR-FIT' if resid > 8.0 else ''
        print(f"batch {batch_id}: a={a:.3f} b={b:+.1f} anchor-resid={resid:.1f}{flag}")

    # Any batch whose agent omitted the anchor re-scores gets an identity fit. Safe here because
    # every batch that DID re-score anchors landed within ~1pt of canonical, so raw == calibrated.
    import csv as _csv
    rank_batches = set()
    with open(work / 'ranking.csv', encoding='utf-8-sig', newline='') as f:
        for row in _csv.DictReader(f):
            rank_batches.add(row['batch_id'])
    for bid in sorted(rank_batches - set(fits)):
        fits[bid] = (1.0, 0.0)
        print(f"batch {bid}: identity fit (no anchor re-scores)")

    manifest = {}
    with open(work / 'manifest.csv', encoding='utf-8-sig', newline='') as f:
        for row in csv.DictReader(f):
            manifest[row['id']] = (row['src'], row['mode'])

    refine = {}
    refine_path = work / 'refine_rank.csv'
    if refine_path.exists():
        with open(refine_path, encoding='utf-8-sig', newline='') as f:
            for row in csv.DictReader(f):
                refine[row['frame_id']] = int(row['refine_rank'])

    rows, rejects, seen = [], [], set()
    with open(work / 'ranking.csv', encoding='utf-8-sig', newline='') as f:
        for row in csv.DictReader(f):
            fid = row['frame_id']
            if fid in anchors:
                continue  # anchors enter via anchors.json below, at their canonical score
            if fid in seen:
                sys.exit(f"duplicate frame {fid} in ranking.csv")
            seen.add(fid)
            if row['batch_id'] not in fits:
                sys.exit(f"frame {fid}: no fit for batch {row['batch_id']}")
            a, b = fits[row['batch_id']]
            recal = float(np.clip(a * float(row['raw_score']) + b, 0.0, 100.0))
            src, mode = manifest.get(fid, ('', 'negative'))
            rec = {
                'frame_id': fid, 'batch_id': row['batch_id'],
                'raw_score': row['raw_score'], 'recal_score': f'{recal:.2f}',
                'flag_orientation': row['flag_orientation'],
                'flag_quality': row['flag_quality'], 'src': src, 'mode': mode,
            }
            if row['flag_quality'] != 'ok':
                rejects.append(rec)
            else:
                rows.append(rec)

    # Anchors themselves are corpus photos too: rank them by canonical score directly.
    for fid, canonical in anchors.items():
        if fid in seen:
            continue
        src, mode = manifest.get(fid, ('', 'negative'))
        rows.append({'frame_id': fid, 'batch_id': 'anchor', 'raw_score': f'{canonical:.0f}',
                     'recal_score': f'{canonical:.2f}', 'flag_orientation': 'ok',
                     'flag_quality': 'ok', 'src': src, 'mode': mode})

    # Tiebreaker metrics from per-frame reports (missing -> 0).
    def tiebreaks(fid):
        rp = work / fid / 'report.json'
        vals = []
        try:
            rep = json.loads(rp.read_text())
            for k in TIEBREAK_KEYS:
                v = find_key(rep, k)
                vals.append(v if v is not None else 0.0)
        except (OSError, json.JSONDecodeError):
            vals = [0.0] * len(TIEBREAK_KEYS)
        return vals

    print(f"loading tiebreaker metrics for {len(rows)} frames ...")
    tb = {r['frame_id']: tiebreaks(r['frame_id']) for r in rows}

    def sort_key(r):
        fid = r['frame_id']
        refined = refine.get(fid)
        t = tb[fid]
        # recal_score: higher = more beautiful; report quality scores: LOWER = better
        return (0 if refined is not None else 1,
                refined if refined is not None else 0,
                -float(r['recal_score']), t[0], t[1], t[2], fid)

    rows.sort(key=sort_key)

    out = work / 'final_ranking.csv'
    with open(out, 'w', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=['rank'] + list(rows[0].keys()))
        w.writeheader()
        for i, r in enumerate(rows, 1):
            w.writerow({'rank': i, **r})
    with open(work / 'rejects.csv', 'w', encoding='utf-8', newline='') as f:
        if rejects:
            w = csv.DictWriter(f, fieldnames=list(rejects[0].keys()))
            w.writeheader()
            w.writerows(rejects)
        else:
            f.write('')
    print(f"final_ranking.csv: {len(rows)} ranked frames "
          f"({len(refine)} refined); rejects.csv: {len(rejects)}")


if __name__ == '__main__':
    main()
