"""Transcribe the published values from the paper's supplementary CSVs (sources/, from the
PMC Open Access bucket) into one numeric table, keeping the authors' column names.

Writes <repo name>.csv with one row per trial of the six
datasets (Supporting Information S1, S2, S5, S6, S8, S9 = MOESM2, 3, 6, 7, 9, 10).
Run once: python make_published_csv.py   (the output is committed; sources/ is not).
"""
import csv
from pathlib import Path

HERE = Path(__file__).resolve().parent
NAME = HERE.name + ".csv"
SUPP = {2: "S1", 3: "S2", 6: "S5", 7: "S6", 9: "S8", 10: "S9"}
COLS = ["subj", "trial", "condition", "block", "blockposition", "x1", "p1", "y1", "x2", "q1", "y2",
        "choice", "outcomec", "outcomeuc", "RT", "rating", "onset_rating", "onset_ratingfinish", "ISI"]

rows = []
for n in SUPP:
    src = HERE / "sources" / f"41598_2018_30680_MOESM{n}_ESM.csv"
    with open(src, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            rows.append([n] + [r[c] for c in COLS])
with open(HERE / NAME, "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["supplement"] + COLS)
    w.writerows(rows)
print(f"wrote {NAME}: {len(rows)} rows from {len(SUPP)} supplementary files")
