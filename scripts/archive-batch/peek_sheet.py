#!/usr/bin/env python3
"""peek_sheet.py - one raw-source thumbnail per source dir, tiled into a labeled contact
sheet for manual negative/positive classification. Gamma-normalized for visibility only."""
import csv
import sys
from pathlib import Path

import numpy as np
import tifffile
import imagecodecs
from PIL import Image, ImageDraw

sys.path.insert(0, r'D:\scripts')
from classify_modes import classify

work = Path(r'D:\PROCESS_WORK')
with open(work / 'manifest.csv', newline='') as f:
    rows = list(csv.DictReader(f))

# One representative (first) frame per source dir.
seen, reps = {}, []
for r in rows:
    d = str(Path(r['src']).parent)
    if d not in seen:
        seen[d] = r['src']
        reps.append((d, r['src']))

# Only the dirs whose path ends with one of the passed segments (e.g. "\RAW" "\SCAN").
filters = sys.argv[1:]
if filters:
    reps = [(d, s) for d, s in reps if any(d.lower().endswith(f.lower()) for f in filters)]

tile, cols = 460, 4
rows_n = (len(reps) + cols - 1) // cols
labelh = 34
sheet = Image.new('RGB', (cols * tile, rows_n * (tile + labelh)), (20, 20, 20))
draw = ImageDraw.Draw(sheet)

for i, (d, src) in enumerate(reps):
    try:
        try:
            arr = tifffile.memmap(src)
        except Exception:
            arr = tifffile.imread(src)
        if arr.ndim == 2:
            arr = np.stack([arr] * 3, -1)
        if arr.shape[2] >= 4:
            arr = arr[..., :3]
        small = np.asarray(arr[::12, ::12], np.float64)
        lo, hi = np.percentile(small, 0.5), np.percentile(small, 99.5)
        norm = np.clip((small - lo) / max(hi - lo, 1e-6), 0, 1)
        rgb8 = (np.power(norm, 1 / 2.2) * 255 + 0.5).astype(np.uint8)
        img = Image.fromarray(rgb8)
        img.thumbnail((tile, tile))
        mode, med, rg, gb, score, neg, err = classify(src)
        label = f"{Path(d).name if Path(d).name not in ('RAW','SCAN','TIFF') else Path(d).parent.name+'/'+Path(d).name}"
        sub = f"{mode[:3]} rg{rg:.2f} gb{gb:.2f}"
    except Exception as e:  # noqa: BLE001
        img = Image.new('RGB', (tile, tile), (60, 0, 0))
        label, sub = Path(d).name, f"ERR {e}"[:40]
    cx, cy = (i % cols) * tile, (i // cols) * (tile + labelh)
    sheet.paste(img, (cx + (tile - img.width) // 2, cy + (tile - img.height) // 2))
    draw.text((cx + 3, cy + tile + 2), label, fill=(255, 255, 120))
    draw.text((cx + 3, cy + tile + 17), sub, fill=(150, 220, 255))

tag = ('_'.join(filters) if filters else 'all').replace('\\', '').replace('/', '') or 'sheet'
out = work / 'pilot' / ('peek_sheet_' + tag + '.jpg')
sheet.save(out, quality=88)
print(f"{out}  ({len(reps)} dirs, {sheet.width}x{sheet.height})")
