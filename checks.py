"""Consistency checks that need no random-number generator: they read the published values
(<repo name>.csv), stream_offsets.csv and compare.csv (written by replay.py).

    python replay.py && python checks.py
"""
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
FULL = {(6, 31), (7, 5)}            # participants whose whole rating column equals the stream
TOL = 0.005 + 1e-9

pub = list(csv.DictReader(open(HERE / (HERE.name + ".csv"), newline="", encoding="utf-8")))
cmp_ = list(csv.DictReader(open(HERE / "compare.csv", newline="", encoding="utf-8")))
offs = {(int(r["supplement"]), int(r["subj"])): (int(r["isi_offset"]), int(r["session_trials"]))
        for r in csv.DictReader(open(HERE / "stream_offsets.csv"))}

def col(rows, name, typ=float):
    return np.array([typ(r[name]) for r in rows])

key = lambda r: (int(r["supplement"]), int(r["subj"]))
by = defaultdict(list)
for r in pub:
    by[key(r)].append(r)
matched = set(offs)                  # participants of MOESM2, 3, 6, 7

print("1. Sizes of the six datasets (participants x rows) and the paper's n")
for s in (2, 3, 6, 7, 9, 10):
    ids = sorted(k for k in by if k[0] == s)
    n_rows = sum(len(by[k]) for k in ids)
    trials = max(int(r["trial"]) for k in ids for r in by[k])
    print(f"   MOESM{s}: {len(ids)} participants, {n_rows} rows, up to {trials} trials each")
print(f"   total {len(by)} participants (the paper: 'A total of 117 healthy participants'; "
      f"n = 19 for Exp1 and 20 for Exp2 in each culture)")

isi = col([r for r in pub if key(r) in matched], "ISI")
print(f"\n2. ISI in the four datasets with a stream start: min {isi.min():.2f}, max {isi.max():.2f}, "
      f"mean {isi.mean():.3f} s over {len(isi)} rows (paper: 'a blank screen presented for 1-2 s (mean = 1.5 s)')")

eq = {}
for r in cmp_:
    eq.setdefault((int(r["supplement"]), int(r["subj"])), []).append(abs(float(r["rating_published"]) - float(r["rating_generated"])) <= TOL)
tot = sum(len(v) for v in eq.values())
n_eq = sum(sum(v) for v in eq.values())
print(f"\n3. Rating cells equal to the stream value at the position after the ISI draws: {n_eq} of {tot} "
      f"({100 * n_eq / tot:.1f}%) in the four datasets")
print(f"   participants with at least one equal rating: {sum(1 for v in eq.values() if sum(v) > 0)} of {len(eq)}")
print(f"   expected by chance for independent ratings printed to 2 decimals: about {tot / 10001:.1f} cells "
      f"(1 in 10,001 values of a uniform draw on [-50, 50])")
cnt = sorted(((sum(v), k) for k, v in eq.items()), reverse=True)
print("   largest counts (equal cells / rows):", ", ".join(f"MOESM{k[0]} subj {k[1]}: {c}/{len(eq[k])}" for c, k in cnt[:6]))
print("   participants with every rating equal:", ", ".join(f"MOESM{k[0]} subj {k[1]}" for c, k in cnt if c == len(eq[k])))

print("\n4. Do the ratings follow the outcome? (Pearson r of rating with outcomec, per participant)")
rr = {}
for k, g in by.items():
    rr[k] = np.corrcoef(col(g, "rating"), col(g, "outcomec"))[0, 1]
others = [v for k, v in rr.items() if k not in FULL]
print(f"   all {len(others)} other participants: min {min(others):.2f}, median {np.median(others):.2f}, max {max(others):.2f}")
for k in sorted(FULL):
    print(f"   MOESM{k[0]} subj {k[1]}: r = {rr[k]:.2f}  (rank {sorted(rr.values()).index(rr[k]) + 1} of {len(rr)} from the lowest)")
low = sorted((v, k) for k, v in rr.items())[:5]
print("   five lowest r:", ", ".join(f"MOESM{k[0]} subj {k[1]} {v:.2f}" for v, k in low))

print("\n5. Ratings at the ends of the scale (exactly -50.00 or 50.00)")
for k in sorted(FULL):
    v = col(by[k], "rating")
    print(f"   MOESM{k[0]} subj {k[1]}: {int((np.abs(v) == 50).sum())} of {len(v)}; range {v.min():.2f} to {v.max():.2f}")
ends = {k: float((np.abs(col(g, 'rating')) == 50).mean()) for k, g in by.items() if k not in FULL}
print(f"   the other {len(ends)} participants: median {100 * np.median(list(ends.values())):.1f}% of ratings at an end; "
      f"{sum(1 for v in ends.values() if v == 0)} of them have none")

print("\n6. Which rating cells equal the stream? (the 719 - 146 = 573 cells of the other participants)")
agree = np.array([]); mt = np.array([]); outc = {}
cells = []
for r in cmp_:
    k = (int(r["supplement"]), int(r["subj"]))
    if k in FULL:
        continue
    cells.append((float(r["rating_generated"]), abs(float(r["rating_published"]) - float(r["rating_generated"])) <= TOL,
                  k, int(r["trial"])))
oc = {(k, int(r["trial"])): float(r["outcomec"]) for k, g in by.items() for r in g}
a = np.array([np.sign(g) == np.sign(oc[(k, t)]) for g, m, k, t in cells])
m = np.array([m for g, m, k, t in cells])
print(f"   share equal when the generated value has the same sign as the outcome: {100 * m[a].mean():.1f}% of {int(a.sum())}")
print(f"   share equal when the signs differ:                                      {100 * m[~a].mean():.1f}% of {int((~a).sum())}")
dur = {k: (col(g, "onset_ratingfinish") - col(g, "onset_rating")) for k, g in by.items() if k in matched and k not in FULL}
mm = np.concatenate([d[np.array([c[1] for c in cells if c[2] == k])] for k, d in dur.items()])
um = np.concatenate([d[~np.array([c[1] for c in cells if c[2] == k])] for k, d in dur.items()])
print(f"   rating screen duration (onset_ratingfinish - onset_rating), median: {np.median(mm):.2f} s for equal cells, "
      f"{np.median(um):.2f} s for the others")
fd = np.concatenate([col(by[k], "onset_ratingfinish") - col(by[k], "onset_rating") for k in FULL])
print(f"   the two all-equal participants: median {np.median(fd):.2f} s")

print("\n7. Participants that share a stream start have identical trial sequences")
seq = lambda g: tuple((r["condition"], r["block"], r["blockposition"], r["x1"], r["p1"], r["y1"], r["x2"], r["q1"], r["y2"]) for r in g)
groups = defaultdict(list)
for k, (o, n) in offs.items():
    groups[(k[0], o)].append(k)
same = diff = 0
for (s, o), ks in groups.items():
    if len(ks) < 2:
        continue
    base = {int(r["trial"]): r for r in by[ks[0]]}
    for k in ks[1:]:
        common = [t for t in (int(r["trial"]) for r in by[k]) if t in base]
        a_ = tuple(tuple(base[t][c] for c in ("condition", "block", "blockposition", "x1", "p1", "y1", "x2", "q1", "y2")) for t in common)
        b_ = tuple(tuple(r[c] for c in ("condition", "block", "blockposition", "x1", "p1", "y1", "x2", "q1", "y2")) for r in by[k] if int(r["trial"]) in base)
        same += a_ == b_
        diff += a_ != b_
print(f"   {len(offs)} participants have {len({(k[0], o) for k, (o, n) in offs.items()})} distinct (dataset, start) pairs; "
      f"{same} pairs of participants with the same start have identical stimulus sequences, {diff} do not")

print("\n8. The paper's rating analysis (MOESM5 R code, ratingnormalanalysis): per-participant z-scored ratings,"
      " mean for regret / relief (complete feedback) and disappointment / joy (partial feedback)")
cat = {}
for k, g in by.items():
    rat = col(g, "rating"); z = (rat - rat.mean()) / rat.std(ddof=1)
    cond = col(g, "condition"); oc_ = col(g, "outcomec"); ou = col(g, "outcomeuc")
    ch = col(g, "choice"); x1, y1, x2, y2 = (col(g, c) for c in ("x1", "y1", "x2", "y2"))
    obtain = np.where(ch == 1, np.where(oc_ == x1, x1, y1), np.where(oc_ == x2, x2, y2))
    unobt = np.where(ch == 1, np.where(oc_ == x1, y1, x1), np.where(oc_ == x2, y2, x2))
    cat[k] = [z[(cond == 2) & (oc_ < ou)].mean(), z[(cond == 2) & (oc_ > ou)].mean(),
              z[(cond == 1) & (obtain < unobt)].mean(), z[(cond == 1) & (obtain > unobt)].mean()]
names = ["regret", "relief", "disappointment", "joy"]
oth = np.array([v for k, v in cat.items() if k not in FULL])
for i, nme in enumerate(names):
    col_ = oth[:, i]
    print(f"   {nme:15s} other {len(col_)} participants: median {np.nanmedian(col_):5.2f} (min {np.nanmin(col_):5.2f}, max {np.nanmax(col_):5.2f});"
          + "".join(f"  MOESM{k[0]} subj {k[1]}: {cat[k][i]:5.2f}" for k in sorted(FULL)))
print("   The R code (MOESM4/MOESM5) reads all six files and takes every participant of every file; "
      "no line in either script mentions an exclusion.")

print("\n9. MOESM9 and MOESM10 (no stream start found)")
print("   no participant of MOESM9 or MOESM10 has an ISI column equal to the seed-5489 stream "
      "(see find_offsets.py output); their ratings were not tested beyond that.")
