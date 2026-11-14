"""Regenerate, with NumPy only, the values of three columns of the paper's supplementary trial
data from the stream of np.random.RandomState(5489) (= MATLAB's default `rand` stream), and
compare them with the published values.

Every participant of four of the six datasets (MOESM2, 3, 6, 7) has a start position k in the
stream (stream_offsets.csv; `python find_offsets.py` re-derives it). With u = the stream and
t = the trial number (1..96 in Exp1, 1..60 in Exp2):

    ISI[t]            = 1 + u[k + t - 1]                     printed to 2 decimals
    blockposition[t]  = rank of u[k-60+t-1] among u[k-60 : k]   (Exp2 datasets only, 60 trials)
    rating[t]         = -50 + 100 * u[k + N + t - 1]           N = 96 (Exp1) or 60 (Exp2)

Claimed (must all equal the published value, or this script exits non-zero):
  ISI              every trial of every participant in the four datasets
  blockposition    every trial of every participant in the two Exp2 datasets
  rating           every trial of the two participants whose whole rating column equals the
                   stream (MOESM6 subj 31, MOESM7 subj 5)
Reported but not claimed: the other rating cells that are equal to the stream (their number is
pinned below; the script also fails if that number changes).

Writes compare.csv: published, generated (exact, before rounding) and diff = published - generated.
"""
import csv
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PUB = HERE / (HERE.name + ".csv")
SEED = 5489
FULL_RATING = {(6, 31), (7, 5)}      # participants whose whole rating column equals the stream
EXPECTED_OTHER_RATING_MATCHES = 573  # pinned; other rating cells equal to the stream (not claimed)
TOL = 0.005 + 1e-9                   # printed to 2 decimals: half the rounding step

offsets = {}
for r in csv.DictReader(open(HERE / "stream_offsets.csv")):
    offsets[(int(r["supplement"]), int(r["subj"]))] = (int(r["isi_offset"]), int(r["session_trials"]))
u = np.random.RandomState(SEED).random_sample(max(k + 2 * n for k, n in offsets.values()) + 1)

def rank_of(v):
    """MATLAB: [~, i] = sort(v); rank(i) = 1:numel(v)."""
    order = np.argsort(v, kind="stable")
    rank = np.empty(len(v), int)
    rank[order] = np.arange(1, len(v) + 1)
    return rank

rank60 = {key: rank_of(u[k - 60:k]) for key, (k, n) in offsets.items() if n == 60}

rows = list(csv.DictReader(open(PUB, newline="", encoding="utf-8")))
out = []
tally = {"ISI": [0, 0], "blockposition": [0, 0], "rating (participants 5 and 31)": [0, 0]}
other_rating_equal = other_rating_total = 0
for r in rows:
    key = (int(r["supplement"]), int(r["subj"]))
    if key not in offsets:
        continue                      # MOESM9 / MOESM10: no stream start found, not claimed
    k, n = offsets[key]
    t = int(r["trial"])
    isi_pub, rat_pub = float(r["ISI"]), float(r["rating"])
    isi_gen = 1 + u[k + t - 1]
    rat_gen = -50 + 100 * u[k + n + t - 1]
    row = {"supplement": key[0], "subj": key[1], "trial": t,
           "ISI_published": r["ISI"], "ISI_generated": repr(float(isi_gen)),
           "ISI_diff": "0" if isi_pub == isi_gen else f"{isi_pub - isi_gen:.2e}"}
    tally["ISI"][1] += 1
    tally["ISI"][0] += abs(isi_pub - isi_gen) <= TOL
    if n == 60:
        bp_gen = int(rank60[key][t - 1])
        row.update(blockposition_published=r["blockposition"], blockposition_generated=str(bp_gen),
                   blockposition_diff="0" if int(r["blockposition"]) == bp_gen else str(int(r["blockposition"]) - bp_gen))
        tally["blockposition"][1] += 1
        tally["blockposition"][0] += int(r["blockposition"]) == bp_gen
    else:
        row.update(blockposition_published="", blockposition_generated="", blockposition_diff="")
    row.update(rating_published=r["rating"], rating_generated=repr(float(rat_gen)),
               rating_diff="0" if rat_pub == rat_gen else f"{rat_pub - rat_gen:.2e}")
    equal = abs(rat_pub - rat_gen) <= TOL
    if key in FULL_RATING:
        tally["rating (participants 5 and 31)"][1] += 1
        tally["rating (participants 5 and 31)"][0] += equal
    else:
        other_rating_total += 1
        other_rating_equal += equal
    out.append(row)

with open(HERE / "compare.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, list(out[0]))
    w.writeheader()
    w.writerows(out)

ok = n_all = 0
for name, (a, b) in tally.items():
    print(f"{name}: {a} of {b} claimed values reproduced")
    ok += a
    n_all += b
print(f"not claimed: {other_rating_equal} of {other_rating_total} rating cells of the other participants "
      f"also equal the stream (expected {EXPECTED_OTHER_RATING_MATCHES})")
print(f"\n{ok} of {n_all} claimed values reproduced.")
bad = ok != n_all or other_rating_equal != EXPECTED_OTHER_RATING_MATCHES
sys.exit(1 if bad else 0)
