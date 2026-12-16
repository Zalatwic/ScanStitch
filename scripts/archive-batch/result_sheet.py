#!/usr/bin/env python3
"""result_sheet.py - tile review_srgb.png renders under a root into one labeled contact sheet.
Usage: result_sheet.py <root_dir> [out.jpg] [tile_px]   (recurses for review_srgb.png)"""
import sys
from pathlib import Path
from PIL import Image, ImageDraw

root = Path(sys.argv[1])
out = Path(sys.argv[2]) if len(sys.argv) > 2 else root / 'result_sheet.jpg'
tile = int(sys.argv[3]) if len(sys.argv) > 3 else 380

pngs = sorted(root.rglob('review_srgb.png'))
if not pngs:
    sys.exit(f'no review_srgb.png under {root}')
cols = 4
rows_n = (len(pngs) + cols - 1) // cols
labelh = 22
sheet = Image.new('RGB', (cols * tile, rows_n * (tile + labelh)), (18, 18, 18))
draw = ImageDraw.Draw(sheet)
for i, p in enumerate(pngs):
    try:
        img = Image.open(p).convert('RGB')
        img.thumbnail((tile, tile))
    except Exception as e:  # noqa: BLE001
        img = Image.new('RGB', (tile, tile // 2), (60, 0, 0))
        print(f'ERR {p}: {e}')
    cx, cy = (i % cols) * tile, (i // cols) * (tile + labelh)
    sheet.paste(img, (cx + (tile - img.width) // 2, cy + (tile - img.height) // 2))
    # Label = parent dir slug (roll) + frame dir.
    label = f'{p.parent.parent.name}/{p.parent.name}'[:46]
    draw.text((cx + 3, cy + tile + 4), label, fill=(230, 230, 120))
sheet.save(out, quality=86)
print(f'{out}  ({len(pngs)} renders, {sheet.width}x{sheet.height})')
