#!/usr/bin/env python3
"""sample_sheet.py - evenly-sampled labeled contact sheet across the whole ranked corpus,
for picking calibration anchors. Samples every Nth frame (by id order) so all rolls appear.
Usage: sample_sheet.py [count] [out.jpg]"""
import csv
import sys
from pathlib import Path
from PIL import Image, ImageDraw

WORK = Path(r'D:\PROCESS_WORK')
count = int(sys.argv[1]) if len(sys.argv) > 1 else 70
out = Path(sys.argv[2]) if len(sys.argv) > 2 else WORK / 'pilot' / 'anchor_sample.jpg'

with open(WORK / 'manifest.csv', encoding='utf-8-sig', newline='') as f:
    rows = [r for r in csv.DictReader(f) if (WORK / r['id'] / 'thumb.jpg').exists()]
if not rows:
    sys.exit('no thumbs yet')
step = max(1, len(rows) // count)
sample = rows[::step][:count]

tile, cols = 300, 7
rows_n = (len(sample) + cols - 1) // cols
lh = 26
sheet = Image.new('RGB', (cols * tile, rows_n * (tile + lh)), (16, 16, 16))
draw = ImageDraw.Draw(sheet)
for i, r in enumerate(sample):
    img = Image.open(WORK / r['id'] / 'thumb.jpg').convert('RGB')
    img.thumbnail((tile, tile))
    cx, cy = (i % cols) * tile, (i // cols) * (tile + lh)
    sheet.paste(img, (cx + (tile - img.width) // 2, cy + (tile - img.height) // 2))
    roll = r['src'].split('\\')[-1][:16]
    draw.text((cx + 2, cy + tile + 2), r['id'], fill=(255, 230, 80))
    draw.text((cx + 2, cy + tile + 13), f"{r['mode'][:3]} {roll}", fill=(150, 200, 255))
sheet.save(out, quality=85)
print(f'{out}  ({len(sample)} of {len(rows)} frames, step {step}, {sheet.width}x{sheet.height})')
