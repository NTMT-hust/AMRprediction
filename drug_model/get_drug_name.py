"""
List every antibiotic (drug) name found in all DRIAMS <year>_clean.csv files.

Usage:  python collect_drug_names.py DRIAMS
Output: drug_names_all.csv  (drug, n_files, sites, years)
"""
import csv
import glob
import os
import re
import sys
from pathlib import Path
from collections import defaultdict

META_COLS = {"code", "species", "laboratory_species"}

PROJECT_ROOT = Path(__file__).resolve().parents[1]
root = Path(sys.argv[1]).expanduser() if len(sys.argv) > 1 else PROJECT_ROOT.parent.parent / "DRIAMS"
# DRIAMS/<site>/id/<year>/<year>_clean.csv  (recursive, so odd layouts also work)
files = sorted(glob.glob(os.path.join(root, "**", "*_clean.csv"), recursive=True))
print(f"Found {len(files)} files under {root}")

info = defaultdict(lambda: {"files": 0, "sites": set(), "years": set()})
for path in files:
    parts = path.replace("\\", "/").split("/")
    site = next((p for p in parts if p.startswith("DRIAMS-")), "?")
    year = (re.search(r"(\d{4})", os.path.basename(path)) or [None, "?"])[1]
    with open(path, newline="", encoding="utf-8", errors="replace") as f:
        header = next(csv.reader(f))  # header only, so it is fast
    for name in {h.strip() for h in header} - META_COLS:
        d = info[name]
        d["files"] += 1
        d["sites"].add(site)
        d["years"].add(year)

rows = sorted(info.items(), key=lambda kv: (-kv[1]["files"], kv[0].lower()))
output_path = Path(__file__).resolve().with_name("drug_names_all.csv")
with output_path.open("w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["drug", "n_files", "sites", "years"])
    for name, d in rows:
        w.writerow([name, d["files"], ";".join(sorted(d["sites"])), ";".join(sorted(d["years"]))])

print(f"{len(rows)} unique drug names -> {output_path}")
for name, d in rows:
    print(f"  {name:45s} {d['files']:3d} files")
