#!/usr/bin/env python3
"""collect_scores.py - assemble scoring-agent outputs into the ranking state files.

Each scoring agent writes D:\\PROCESS_WORK\\scores\\<batch_id>.json:
  {"scores":[{"id","score","orientation","quality","dup_of"}, ...]}

This reads batches.json + every scores/*.json and emits:
  ranking.csv        frame_id,batch_id,raw_score,flag_orientation,flag_quality,flag_dup
                     (corpus frames; a frame scored in multiple batches via overlap keeps its
                      first/home batch's row, but all scores feed calibration)
  anchor_scores.csv  batch_id,frame_id,raw_score   (the anchors' per-batch re-scores)
  scores_coverage.txt   which batches are done / missing

Idempotent; safe to re-run as more batches complete.
"""
import csv
import json
from pathlib import Path

WORK = Path(r'D:\PROCESS_WORK')
VALID_ORI = {'ok', 'rot180', 'rot90cw', 'rot90ccw'}
VALID_QUAL = {'ok', 'blank', 'eor', 'damaged'}


def main():
    batches = json.loads((WORK / 'batches.json').read_text())
    anchor_ids = set(batches[0]['anchors']) if batches else set()
    sdir = WORK / 'scores'
    sdir.mkdir(exist_ok=True)

    done, missing = [], []
    parsed = {}
    for b in batches:
        bid = b['batch_id']
        p = sdir / f'{bid}.json'
        if not p.exists():
            missing.append(bid)
            continue
        try:
            data = json.loads(p.read_text())
            parsed[bid] = {s['id']: s for s in data['scores']}
            done.append(bid)
        except (json.JSONDecodeError, KeyError) as e:
            missing.append(f'{bid}(bad:{e})')

    # Corpus rows: each frame's home batch is where it appears in 'corpus'.
    ranking, anchor_rows, seen = [], [], set()
    for b in batches:
        bid = b['batch_id']
        scores = parsed.get(bid)
        if not scores:
            continue
        for aid in b['anchors']:
            if aid in scores:
                anchor_rows.append({'batch_id': bid, 'frame_id': aid,
                                    'raw_score': scores[aid].get('score', '')})
        for fid in b['corpus']:
            if fid in seen:
                continue
            s = scores.get(fid)
            if not s:
                continue
            seen.add(fid)
            ori = s.get('orientation', 'ok')
            qual = s.get('quality', 'ok')
            ranking.append({
                'frame_id': fid, 'batch_id': bid,
                'raw_score': s.get('score', ''),
                'flag_orientation': ori if ori in VALID_ORI else 'ok',
                'flag_quality': qual if qual in VALID_QUAL else 'ok',
                'flag_dup': s.get('dup_of', '') or '',
            })

    with open(WORK / 'ranking.csv', 'w', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=['frame_id', 'batch_id', 'raw_score',
                                          'flag_orientation', 'flag_quality', 'flag_dup'])
        w.writeheader()
        w.writerows(ranking)
    with open(WORK / 'anchor_scores.csv', 'w', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=['batch_id', 'frame_id', 'raw_score'])
        w.writeheader()
        w.writerows(anchor_rows)

    cov = (f'batches: {len(batches)}  scored: {len(done)}  missing: {len(missing)}\n'
           f'corpus frames scored: {len(ranking)}\n'
           f'missing batch ids: {" ".join(missing) if missing else "(none)"}\n')
    (WORK / 'scores_coverage.txt').write_text(cov)
    print(cov)


if __name__ == '__main__':
    main()
