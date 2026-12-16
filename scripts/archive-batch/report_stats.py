#!/usr/bin/env python3
"""report_stats.py - extract per-frame render diagnostics from F####/report.json.

Writes PROCESS_WORK/report_stats.csv: frame_id, mode-ish render path, base source,
base confidence, scene_density_span, robust_d_max rgb, auto_exposure_ev,
tone input linear percentiles p5/p50/p95.
"""
import csv
import json
from pathlib import Path

WORK = Path(r"D:\PROCESS_WORK")
out_rows = []
for d in sorted(WORK.glob("F[0-9][0-9][0-9][0-9]")):
    rp = d / "report.json"
    if not rp.exists():
        continue
    try:
        rep = json.loads(rp.read_text(encoding="utf-8", errors="replace"))
    except Exception:
        continue
    row = {
        "frame_id": d.name, "render_path": "", "base_source": "", "base_conf": "",
        "span": "", "dmax_r": "", "dmax_g": "", "dmax_b": "",
        "ae_ev": "", "p5": "", "p50": "", "p95": "",
    }
    for ph in rep.get("phases", []):
        met = ph.get("metrics") or {}
        if ph.get("name") == "film_base_detection":
            row["base_conf"] = ph.get("confidence", "")
            row["base_source"] = met.get("base_estimate_source", "") or met.get("source", "")
        if ph.get("name") == "density_inversion":
            row["render_path"] = met.get("render_path", "") or met.get("inversion", "")
            if not row["base_source"]:
                row["base_source"] = met.get("base_estimate_source", "")
            span = met.get("scene_density_span")
            if span is not None:
                row["span"] = round(span, 4)
            dm = met.get("robust_d_max")
            if isinstance(dm, list) and len(dm) == 3:
                row["dmax_r"], row["dmax_g"], row["dmax_b"] = (round(v, 4) for v in dm)
        ae = met.get("auto_exposure_ev")
        if ae is not None:
            row["ae_ev"] = round(ae, 4)
        pct = met.get("tone_input_linear_percentiles")
        if isinstance(pct, list) and len(pct) == 3:
            row["p5"], row["p50"], row["p95"] = (round(v, 6) for v in pct)
    out_rows.append(row)

out = WORK / "report_stats.csv"
with open(out, "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(out_rows[0].keys()))
    w.writeheader()
    w.writerows(out_rows)
print(f"wrote {len(out_rows)} rows -> {out}")
