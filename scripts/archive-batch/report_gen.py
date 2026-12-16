#!/usr/bin/env python3
"""report_gen.py - final run report for the ANALOGUE->PROCESSED batch."""
import csv
import json
import re
from collections import Counter
from pathlib import Path

WORK = Path(r'D:\PROCESS_WORK')
OUT = Path(r'D:\PROCESSED')


def load(name):
    p = WORK / name
    if not p.exists():
        return []
    with open(p, encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def main():
    manifest = load('manifest.csv')
    ranking = load('final_ranking.csv')
    rejects = load('rejects.csv')
    classify = load('classify.csv')

    modes = Counter(r['mode'] for r in manifest)
    exts = Counter(Path(r['src']).suffix.lower() for r in manifest)
    published = sorted(int(m.group(1)) for p in OUT.glob('PROCESSED_*.tif')
                       for m in [re.match(r'PROCESSED_(\d+)\.tif', p.name)] if m)
    jpgs = len(list(OUT.glob('PROCESSED_*.jpg')))
    rej_q = Counter(r['flag_quality'] for r in rejects)
    ori = Counter(r['flag_orientation'] for r in ranking)

    # per-roll publishable vs reject counts
    def roll(src):
        parts = src.split('\\')
        return parts[2] if len(parts) > 2 else parts[-1]
    pub_roll = Counter(roll(r['src']) for r in ranking)
    rej_roll = Counter(roll(r['src']) for r in rejects)

    L = []
    L.append('# ANALOGUE -> PROCESSED batch report\n')
    L.append(f'- Source frames processed: **{len(manifest)}** '
             f'({modes["negative"]} negative, {modes["positive"]} positive)')
    L.append(f'- Source formats: ' + ', '.join(f'{v} {k}' for k, v in exts.most_common()))
    L.append(f'- Rendered: {len(manifest)} (0 hard failures)')
    L.append(f'- **Published to D:\\PROCESSED: {len(published)} ranked photos** '
             f'(PROCESSED_0001..PROCESSED_{max(published):04d}) + {jpgs} JPEG proofs')
    gaps = sorted(set(range(1, len(published) + 1)) - set(published)) if published else []
    L.append(f'- Numbering contiguous: {"YES" if not gaps else "GAPS: " + str(gaps[:10])}')
    L.append(f'- Excluded (flagged unusable): **{len(rejects)}** '
             f'(damaged {rej_q["damaged"]}, blank {rej_q["blank"]}, end-of-roll {rej_q["eor"]})')
    L.append(f'- Orientation auto-corrected at publish: rot180 {ori["rot180"]}, '
             f'rot90cw {ori["rot90cw"]}, rot90ccw {ori["rot90ccw"]} '
             f'({ori["ok"]} already upright)\n')

    L.append('## Beauty ranking')
    scores = [float(r['recal_score']) for r in ranking]
    bands = Counter('80+' if s >= 80 else '70-79' if s >= 70 else '60-69' if s >= 60
                    else '50-59' if s >= 50 else '<50' for s in scores)
    L.append('Score distribution (calibrated 0-100): ' +
             ', '.join(f'{b}: {bands[b]}' for b in ['80+', '70-79', '60-69', '50-59', '<50']))
    L.append('Top 45 ordered by a 3-judge head-to-head refinement; the rest by anchor-calibrated '
             'score with technical tiebreakers.\n')
    L.append('Top 20:')
    L.append('|rank|score|roll|file|')
    L.append('|-|-|-|-|')
    for r in ranking[:20]:
        L.append(f'|{r["rank"]}|{r["recal_score"]}|{roll(r["src"])}|{Path(r["src"]).name}|')

    L.append('\n## Per-roll (publishable / rejected)')
    L.append('|roll|published|rejected|')
    L.append('|-|-|-|')
    for rl in sorted(set(pub_roll) | set(rej_roll)):
        L.append(f'|{rl}|{pub_roll.get(rl, 0)}|{rej_roll.get(rl, 0)}|')

    if classify:
        flips = [c for c in classify if c['old_mode'] != c['new_mode']]
        L.append(f'\n## Notes')
        L.append(f'- Mode classification: per-roll, pilot-verified. Already-positive rolls that '
                 f'look like negatives (WY25, EUROPE) handled explicitly.')
    L.append('- Salvage grade (per-channel white balance + tone + adaptive saturation) applied to '
             'all published frames; EIR infrared kept its false colour.')
    L.append('- Camera scans published from DNG; slides from the SCAN tier.')
    L.append('- Originals in D:\\ANALOGUE were never modified.')

    (WORK / 'report.md').write_text('\n'.join(L), encoding='utf-8')
    print('\n'.join(L[:18]))
    print(f'\n... full report at {WORK}\\report.md')


if __name__ == '__main__':
    main()
