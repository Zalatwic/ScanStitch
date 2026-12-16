#!/usr/bin/env python3
"""survey_join.py - join quality_survey batch verdicts with final_ranking.csv.

Outputs:
  quality_survey/survey_joined.csv  - every image: rank, frame, roll, mode, verdict, severity, cast, note
  stdout: verdict totals, verdict x mode crosstab, worst rolls, severity-3 list
"""
import csv
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

WORK = Path(r"D:\PROCESS_WORK")
SURVEY = WORK / "quality_survey"

# rank -> row
ranking = {}
with open(WORK / "final_ranking.csv", encoding="utf-8-sig") as f:
    for row in csv.DictReader(f):
        ranking[int(row["rank"])] = row

def roll_of(src: str) -> str:
    m = re.match(r"D:\\ANALOGUE\\([^\\]+)", src)
    return m.group(1) if m else "?"

rows = []
seen = set()
for bp in sorted(SURVEY.glob("batch_*.json")):
    try:
        data = json.loads(bp.read_text(encoding="utf-8-sig"))
    except Exception as e:
        print(f"WARN unreadable {bp.name}: {e}")
        continue
    for item in data:
        m = re.search(r"PROCESSED_(\d{4})", item.get("file", ""))
        if not m:
            continue
        rank = int(m.group(1))
        if rank in seen:
            continue
        seen.add(rank)
        r = ranking.get(rank)
        if not r:
            continue
        rows.append({
            "rank": rank,
            "frame_id": r["frame_id"],
            "roll": roll_of(r["src"]),
            "mode": r["mode"],
            "src": r["src"],
            "verdict": item.get("verdict", "?"),
            "severity": item.get("severity", ""),
            "cast": item.get("cast") or "",
            "note": (item.get("note") or "").replace(",", ";"),
        })

rows.sort(key=lambda x: x["rank"])
out = SURVEY / "survey_joined.csv"
with open(out, "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    w.writeheader()
    w.writerows(rows)
print(f"joined {len(rows)} images -> {out}\n")

tot = Counter(r["verdict"] for r in rows)
print("== verdict totals ==")
for v, n in tot.most_common():
    print(f"{v:10s} {n:5d}  ({100*n/len(rows):.1f}%)")

print("\n== verdict x mode ==")
vm = Counter((r["verdict"], r["mode"]) for r in rows)
verdicts = sorted({r["verdict"] for r in rows})
print(f"{'verdict':10s} {'negative':>9s} {'positive':>9s}")
for v in verdicts:
    print(f"{v:10s} {vm.get((v,'negative'),0):9d} {vm.get((v,'positive'),0):9d}")

print("\n== rolls by defect count (verdict != ok, severity >= 2) ==")
bad = [r for r in rows if r["verdict"] != "ok" and str(r["severity"]) in ("2", "3")]
per_roll = defaultdict(Counter)
roll_pub = Counter(r["roll"] for r in rows)
for r in bad:
    per_roll[r["roll"]][r["verdict"]] += 1
for roll, c in sorted(per_roll.items(), key=lambda kv: -sum(kv[1].values()))[:25]:
    n = sum(c.values())
    detail = " ".join(f"{v}:{k}" for v, k in c.most_common())
    print(f"{roll:14s} {n:4d}/{roll_pub[roll]:4d}  {detail}")

print("\n== 'negative' (non-inverted) verdicts by roll/mode ==")
ni = Counter((r["roll"], r["mode"]) for r in rows if r["verdict"] == "negative")
for (roll, mode), n in ni.most_common():
    print(f"{roll:14s} {mode:9s} {n:4d}")

print("\n== severity-3 count by verdict ==")
s3 = Counter(r["verdict"] for r in rows if str(r["severity"]) == "3")
for v, n in s3.most_common():
    print(f"{v:10s} {n:4d}")
