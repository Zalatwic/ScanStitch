#!/usr/bin/env python3
"""publish_rank.py - publish ranked ScanStitch renders to a flat PROCESSED folder.

Walks final_ranking.csv (from rank_recalibrate.py) in rank order and writes, per frame:
  PROCESSED_####.tif   16-bit TIFF, source ICC profile preserved
  PROCESSED_####.jpg   sRGB JPEG (q93) rendered from the same pixels

Applies the orientation fix flagged during judging and a bounded highlight-neutral
white balance for positive (slide) frames. Sources are opened read-only; work dirs
and originals are never modified. Refuses a non-empty --out-dir unless --resume.

Writes are atomic (tmp + os.replace); resume skips ranks whose .tif AND .jpg exist.
"""
import argparse
import csv
import os
import re
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402
import publish_transform as pt  # noqa: E402


def publish_one(job):
    rank, frame_dir, out_tif, out_jpg, orientation, infrared, salvage = job
    arr, icc = pt.load_tiff(os.path.join(frame_dir, 'output.tiff'))
    note = []
    if orientation == 'rot180':
        arr = arr[::-1, ::-1].copy()
        note.append('rot180')
    elif orientation == 'rot90cw':
        arr = np.rot90(arr, k=-1).copy()
        note.append('rot90cw')
    elif orientation == 'rot90ccw':
        arr = np.rot90(arr, k=1).copy()
        note.append('rot90ccw')

    linear = arr.astype(np.float32) / np.float32(65535.0)   # float32 keeps publish memory-light
    del arr
    if salvage:
        linear, msg = pt.finalize(linear, infrared=infrared)
        note.append(msg)
        arr = (linear * 65535.0 + 0.5).astype(np.uint16)
    else:
        arr = (linear * 65535.0 + 0.5).astype(np.uint16)

    tmp_tif, tmp_jpg = out_tif + '.tmp', out_jpg + '.tmp'
    pt.save_tiff(tmp_tif, arr, icc)
    pt.to_srgb_jpeg(linear, tmp_jpg)
    os.replace(tmp_tif, out_tif)
    os.replace(tmp_jpg, out_jpg)
    return rank, ' '.join(note) if note else 'passthrough'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--work-dir', default=r'D:\PROCESS_WORK')
    ap.add_argument('--out-dir', default=r'D:\PROCESSED')
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--resume', action='store_true')
    args = ap.parse_args()
    work, out = Path(args.work_dir), Path(args.out_dir)

    out.mkdir(exist_ok=True)
    existing = [p for p in out.iterdir() if not p.name.endswith('.tmp')]
    if existing and not args.resume:
        sys.exit(f"{out} is not empty ({len(existing)} items); pass --resume to continue a run")
    for p in out.glob('*.tmp'):
        p.unlink()  # half-written leftovers from an interrupted run

    with open(work / 'final_ranking.csv', encoding='utf-8-sig', newline='') as f:
        ranking = list(csv.DictReader(f))
    if not ranking:
        sys.exit('final_ranking.csv is empty')

    jobs, skipped = [], 0
    for row in ranking:
        rank = int(row['rank'])
        stem = out / f'PROCESSED_{rank:04d}'
        out_tif, out_jpg = str(stem) + '.tif', str(stem) + '.jpg'
        if os.path.exists(out_tif) and os.path.exists(out_jpg):
            skipped += 1
            continue
        frame_dir = work / row['frame_id']
        if not (frame_dir / 'output.tiff').exists():
            sys.exit(f"missing render: {frame_dir}\\output.tiff (rank {rank})")
        infrared = '\\EIR\\' in row.get('src', '').upper() or row.get('infrared') == '1'
        salvage = row.get('salvage', '1') != '0'   # default on; set 0 to publish pipeline-pure
        jobs.append((rank, str(frame_dir), out_tif, out_jpg,
                     row['flag_orientation'], infrared, salvage))

    print(f"{len(ranking)} ranked frames; {skipped} already published; {len(jobs)} to write; "
          f"{args.workers} workers", flush=True)

    # Chunked fresh pools: full-res salvage is ~2-3GB/worker; a fresh pool per chunk releases
    # accumulated memory and isolates any OOM-killed worker to its chunk (resumable regardless).
    failures, done = [], 0
    CHUNK = 120
    for c in range(0, len(jobs), CHUNK):
        chunk = jobs[c:c + CHUNK]
        try:
            with ProcessPoolExecutor(max_workers=args.workers) as ex:
                futs = {ex.submit(publish_one, j): j for j in chunk}
                for fut in as_completed(futs):
                    try:
                        rank, note = fut.result()
                        done += 1
                    except Exception as e:  # noqa: BLE001
                        failures.append((futs[fut][0], repr(e)))
                        print(f"  FAIL rank {futs[fut][0]:04d}: {e!r}", flush=True)
        except Exception as pool_err:  # noqa: BLE001 - BrokenProcessPool: redo chunk serially
            print(f"  pool broke at chunk {c}: {pool_err!r}; retrying serially", flush=True)
            for j in chunk:
                if os.path.exists(j[2]) and os.path.exists(j[3]):
                    continue
                try:
                    publish_one(j)
                    done += 1
                except Exception as e:  # noqa: BLE001
                    failures.append((j[0], repr(e)))
                    print(f"  FAIL rank {j[0]:04d}: {e!r}", flush=True)
        print(f"  {done}/{len(jobs)} published (failures {len(failures)})", flush=True)

    # ---- Verification ----
    pat = re.compile(r'^PROCESSED_(\d{4})\.(tif|jpg)$')
    nums = {'tif': set(), 'jpg': set()}
    stray = []
    for p in out.iterdir():
        m = pat.match(p.name)
        if m:
            nums[m.group(2)].add(int(m.group(1)))
        else:
            stray.append(p.name)
    n = len(ranking)
    expect = set(range(1, n + 1))
    problems = []
    for ext in ('tif', 'jpg'):
        missing = sorted(expect - nums[ext])
        extra = sorted(nums[ext] - expect)
        if missing:
            problems.append(f"missing .{ext}: {missing[:10]}{'...' if len(missing) > 10 else ''}")
        if extra:
            problems.append(f"unexpected .{ext} numbers: {extra[:10]}")
    if stray:
        problems.append(f"stray files: {stray[:10]}")
    if failures:
        problems.append(f"{len(failures)} publish failures")

    if problems:
        print('VERIFICATION PROBLEMS:')
        for p in problems:
            print(f'  - {p}')
        sys.exit(1)
    print(f"OK: PROCESSED_0001..PROCESSED_{n:04d} complete, "
          f"{n} TIFF + {n} JPEG, no gaps, no strays.")


if __name__ == '__main__':
    main()
