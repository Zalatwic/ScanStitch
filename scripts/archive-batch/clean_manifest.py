#!/usr/bin/env python3
"""Force a clean BOM-free manifest header. The id values are intact in the data rows;
only the header cell was corrupted by PowerShell/Python UTF-8-BOM round-trips."""
import csv
import sys

HEADER = ['id', 'src', 'mode', 'size', 'sha256']
path = sys.argv[1] if len(sys.argv) > 1 else r'D:\PROCESS_WORK\manifest.csv'

with open(path, encoding='utf-8-sig', newline='') as f:
    rows = list(csv.reader(f))

# Drop any leading header-like rows (first cell normalizes to 'id'), keep data.
def norm(s):
    return ''.join(ch for ch in s if ch.isalnum()).lower()

data = [r for r in rows if r and norm(r[0]) != 'id' and len(r) == len(HEADER)]
# Sanity: first cell of every kept row should look like an id (F####).
bad = [r for r in data if not (r[0].startswith('F') and r[0][1:].isdigit())]
if bad:
    sys.exit(f'{len(bad)} rows have non-id first cell, e.g. {bad[0]!r}')

with open(path, 'w', encoding='utf-8', newline='') as f:
    w = csv.writer(f)
    w.writerow(HEADER)
    w.writerows(data)
print(f'clean header written; {len(data)} data rows')
