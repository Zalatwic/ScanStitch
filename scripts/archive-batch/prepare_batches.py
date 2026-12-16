#!/usr/bin/env python3
"""prepare_batches.py - chunk rendered frames into scoring batches for the beauty ranking.

Each batch = the fixed anchor set (scored every batch for cross-batch calibration) + a chunk
of corpus frames + a small overlap tail from the previous batch (connects the score graph).
Writes batches.json. Only frames with a thumb.jpg are included.

anchors.json (authored by hand after viewing thumbs) drives calibration:
  [{"frame_id":"F0123","canonical":92,"note":"..."}]
"""
import csv
import json
from pathlib import Path

WORK = Path(r'D:\PROCESS_WORK')
BATCH = 24      # corpus frames judged per batch (+ anchors + overlap)
OVERLAP = 3     # trailing frames repeated into the next batch


def main():
    with open(WORK / 'manifest.csv', encoding='utf-8-sig', newline='') as f:
        rows = list(csv.DictReader(f))
    anchors = json.loads((WORK / 'anchors.json').read_text())
    anchor_ids = [a['frame_id'] for a in anchors]
    anchor_set = set(anchor_ids)

    # Corpus = frames with a thumb, excluding anchors. Stable order by id.
    corpus = [r['id'] for r in rows
              if r['id'] not in anchor_set and (WORK / r['id'] / 'thumb.jpg').exists()]
    corpus.sort()
    missing = sum(1 for r in rows if not (WORK / r['id'] / 'thumb.jpg').exists()
                  and r['id'] not in anchor_set)
    for aid in anchor_ids:
        if not (WORK / aid / 'thumb.jpg').exists():
            raise SystemExit(f'anchor {aid} has no thumb.jpg')

    batches = []
    i = 0
    while i < len(corpus):
        chunk = corpus[i:i + BATCH]
        overlap = corpus[max(0, i - OVERLAP):i] if i > 0 else []
        bid = f'B{len(batches):04d}'
        batches.append({
            'batch_id': bid,
            'anchors': anchor_ids,
            'corpus': chunk,
            'overlap': overlap,         # scored too, used only as a calibration cross-check
        })
        i += BATCH

    (WORK / 'batches.json').write_text(json.dumps(batches, indent=0))
    print(f'{len(corpus)} corpus frames ({missing} lack thumbs, skipped) + {len(anchor_ids)} '
          f'anchors -> {len(batches)} batches of {BATCH} (+{OVERLAP} overlap)')


if __name__ == '__main__':
    main()
