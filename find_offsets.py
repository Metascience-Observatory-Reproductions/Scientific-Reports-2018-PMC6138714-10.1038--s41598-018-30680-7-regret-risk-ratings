"""Find, for every participant, where in the stream of seed 5489 their ISI column starts.

For each participant (a supplement + subj) it looks for the stream position k such that
ISI of trial t equals round(1 + u[k + t - 1], 2) for EVERY row, searching the first 1,000,000
draws of numpy RandomState(5489).random_sample (the same doubles as MATLAB's default rand).
Writes stream_offsets.csv for the participants that match completely and reports the best
partial match for the others. replay.py / replay.m read stream_offsets.csv.

    python find_offsets.py
"""
import csv
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PUB = HERE / (HERE.name + ".csv")
SEED, SPAN = 5489, 1_000_000

u = np.random.RandomState(SEED).random_sample(SPAN)
isi_stream = np.round(1 + u, 2)

rows = list(csv.DictReader(open(PUB, newline="", encoding="utf-8")))
by = {}
for r in rows:
    by.setdefault((int(r["supplement"]), int(r["subj"])), []).append(r)

out, partial = [], []
for (sup, subj), g in sorted(by.items()):
    t = np.array([int(r["trial"]) for r in g])
    isi = np.array([float(r["ISI"]) for r in g])
    cand = np.where(isi_stream == isi[0])[0] - (t[0] - 1)
    full, best = [], 0
    for k in cand:
        if k < 0 or k + t.max() > SPAN:
            continue
        m = int((isi_stream[k + t - 1] == isi).sum())
        best = max(best, m)
        if m == len(g):
            full.append(int(k))
    # a participant whose first rows are missing/odd: also try anchoring on later rows
    if not full:
        for j in range(1, min(8, len(g))):
            for k in np.where(isi_stream == isi[j])[0] - (t[j] - 1):
                if k < 0 or k + t.max() > SPAN:
                    continue
                m = int((isi_stream[k + t - 1] == isi).sum())
                best = max(best, m)
                if m == len(g):
                    full.append(int(k))
    if full:
        out.append((sup, subj, 96 if t.max() > 60 else 60, len(g), full[0], len(full)))
    else:
        partial.append((sup, subj, len(g), best))

with open(HERE / "stream_offsets.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["supplement", "subj", "session_trials", "n_rows", "isi_offset", "n_solutions"])
    w.writerows(out)
print(f"{len(out)} participants whose ISI column equals the stream at one offset (every row); "
      f"{sum(1 for o in out if o[5] != 1)} with more than one solution")
per = {}
for o in out:
    per[o[0]] = per.get(o[0], 0) + 1
for s, n in sorted(per.items()):
    print(f"  MOESM{s}: {n} participants matched in full")
for s in sorted({p[0] for p in partial}):
    ps = [p for p in partial if p[0] == s]
    print(f"  MOESM{s}: {len(ps)} participants with no full match; best partial match "
          f"{max(p[3] for p in ps)} rows of {max(p[2] for p in ps)}")
