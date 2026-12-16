#!/usr/bin/env python3
"""make_derivatives.py - generate full.jpg + thumb.jpg next to every rendered output.tiff.

Walks --work-dir recursively for frame dirs containing output.tiff and writes:
  full.jpg   sRGB JPEG q93 at native size (correct ProPhoto D50 -> sRGB D65 conversion)
  thumb.jpg  same, longest edge capped at --thumb-px (default 1024)

Resumable: frames with both JPEGs newer than output.tiff are skipped. Read-only on
output.tiff. Run after each roll-suite or at any time; safe to re-run.
"""
import argparse
import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402
import publish_transform as pt  # noqa: E402


def derive_one(frame_dir, thumb_px, infrared):
    """Generate a SALVAGED thumbnail so ranking judges the final published look, not the
    washed pipeline-pure render. Memory-light: stride-downsample the raw 16-bit image FIRST,
    then salvage the small copy (percentile stats are scale-invariant, so the look matches a
    full-res salvage). A 6k-wide float64 full-frame salvage is ~3GB/worker and OOMs the pool."""
    src = os.path.join(frame_dir, 'output.tiff')
    arr, _ = pt.load_tiff(src)
    h, w = arr.shape[:2]
    step = max(1, int(round(max(h, w) / thumb_px)))
    small = np.ascontiguousarray(arr[::step, ::step])     # 16-bit, ~1280px longest edge
    linear = small.astype(np.float64) / 65535.0
    linear, _ = pt.finalize(linear, infrared=infrared)
    srgb_lin = np.clip(linear @ pt.M_PROPHOTO_TO_SRGB.T, 0.0, 1.0)
    enc = np.where(srgb_lin <= 0.0031308,
                   srgb_lin * 12.92,
                   1.055 * np.power(srgb_lin, 1 / 2.4) - 0.055)
    rgb8 = (np.clip(enc, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)

    import imagecodecs
    thumb_tmp = os.path.join(frame_dir, 'thumb.jpg.tmp')
    with open(thumb_tmp, 'wb') as f:
        f.write(imagecodecs.jpeg8_encode(np.ascontiguousarray(rgb8), level=90))
    os.replace(thumb_tmp, os.path.join(frame_dir, 'thumb.jpg'))
    return frame_dir


def needs_work(frame_dir, force):
    src = frame_dir / 'output.tiff'
    if not src.exists():
        return False
    if force:
        return True
    d = frame_dir / 'thumb.jpg'
    return not d.exists() or d.stat().st_mtime < src.stat().st_mtime


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--work-dir', default=r'D:\PROCESS_WORK')
    ap.add_argument('--thumb-px', type=int, default=1024)
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--force', action='store_true', help='regenerate even if thumbs exist')
    args = ap.parse_args()

    work = Path(args.work_dir)
    # frame_id -> infrared flag, from the manifest (frame dirs are just F####, no roll info).
    infrared = {}
    import csv
    mpath = work / 'manifest.csv'
    if mpath.exists():
        with open(mpath, encoding='utf-8-sig', newline='') as f:
            for r in csv.DictReader(f):
                infrared[r['id']] = '\\EIR\\' in r['src'].upper()

    # Only real frame dirs (F####), never the pilot/modeverify/drvtest scratch dirs.
    import re
    pending = [p for p in (work / d.name for d in work.iterdir() if d.is_dir())
               if re.fullmatch(r'F\d+', p.name) and (p / 'output.tiff').exists()
               and needs_work(p, args.force)]
    pending.sort(key=lambda p: p.name)
    print(f"{len(pending)} frame dirs need derivatives", flush=True)
    if not pending:
        return

    # Process in chunks with a FRESH pool per chunk so a killed worker (OOM / bad frame) only
    # affects its chunk. On BrokenProcessPool, redo that chunk single-threaded: a genuinely bad
    # frame then raises a catchable exception we log and skip instead of cascading.
    CHUNK = 150
    failures, done = [], 0
    for c in range(0, len(pending), CHUNK):
        chunk = pending[c:c + CHUNK]
        try:
            with ProcessPoolExecutor(max_workers=args.workers) as ex:
                futs = {ex.submit(derive_one, str(d), args.thumb_px,
                                  infrared.get(d.name, False)): d for d in chunk}
                for fut in as_completed(futs):
                    try:
                        fut.result()
                        done += 1
                    except Exception as e:  # noqa: BLE001
                        failures.append((futs[fut].name, repr(e)))
        except Exception as pool_err:  # noqa: BLE001 - BrokenProcessPool: redo chunk serially
            print(f"  pool broke at chunk {c}: {pool_err!r}; retrying serially", flush=True)
            for d in chunk:
                if (d / 'thumb.jpg').exists() and not args.force:
                    continue
                try:
                    derive_one(str(d), args.thumb_px, infrared.get(d.name, False))
                    done += 1
                except Exception as e:  # noqa: BLE001
                    failures.append((d.name, repr(e)))
                    print(f"  FAIL {d.name}: {e!r}", flush=True)
        print(f"  {done}/{len(pending)} (failures {len(failures)})", flush=True)

    if failures:
        (work / 'derivative_failures.txt').write_text(
            '\n'.join(f'{fid}\t{err}' for fid, err in failures))
        print(f"{len(failures)} derivative failures (logged to derivative_failures.txt)", flush=True)


if __name__ == '__main__':
    main()
