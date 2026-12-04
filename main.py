"""Undervisited Radar: rank the next Roblox breakout.

Reads a snapshot from /input/<id>.in and writes {"ranked": [...]} to
/output/<id>.out. A game is a candidate when it has under 25,000 total
visits and was released fewer than 60 days ago. A platform-wide drift
estimate (winsorized daily visits, last 3 days over first 3 days, all
games) decides the week kind: below 0.99 the answer is empty; the
higher bands return 3 / 6 / 10 picks. Candidates are ordered by the
sum of two ranks: a pairwise ranking model and a ridge regression on
log added visits, both linear over 16 robust features. The weights,
feature means and scales below were fitted on the 12 public practice
snapshots. Standard library only; fully deterministic.
"""

import json
import math
import os

INPUT_DIR = os.environ.get("RADAR_INPUT_DIR", "/input")
OUTPUT_DIR = os.environ.get("RADAR_OUTPUT_DIR", "/output")

MEANS = [5.2312309847, 5.2791462903, 2.0358055532, 1.2736248839,
         0.0531053374, 13.8920853407, 2.1505227091, 2.7368159353,
         11.7921307419, 7.8526422103, 2.6910242037, 3.3097040606,
         0.4287680661, 161.2795185987, 0.0571231934, 0.8803734048]
SCALES = [1.1838156547, 1.2194308415, 3.0489312278, 1.6316190852,
          0.0305317617, 7.8065072024, 3.8977312297, 4.9908639868,
          18.7382347224, 1.3473530266, 0.9042501049, 4.6744412883,
          0.4949000016, 420.407868135, 0.2320778623, 0.8670229446]
W_RANK = [3.7429730476, -0.1578094589, -0.3946807927, -0.2892887132,
          1.2038453666, 1.0509382473, 0.2650499126, 0.6188096607,
          -0.6823199879, -1.9434222373, 0.8675209749, 1.2401079199,
          -0.5630775204, -0.2797654499, 0.4217035457, -1.336250631]
W_RIDGE = [8.7108647613, 1.2801910226, 0.4926202259, 0.1606166961,
           -0.0678554496, 0.1449566897, 0.1065686637, 0.0661038612,
           0.1527701379, -0.3461760449, -0.7253926837, 0.1743565237,
           0.0731915758, -0.2518198823, -0.0955871192, 0.0046520714,
           -0.1267061275]


def median(xs):
    s = sorted(xs)
    n = len(s)
    if n == 0:
        return 0.0
    return s[n // 2] if n % 2 else 0.5 * (s[n // 2 - 1] + s[n // 2])


def winsorized(daily):
    med = median(daily)
    cap = 3.0 * med if med > 0 else (max(daily) if daily else 0.0)
    return [min(x, cap) for x in daily]


def features(g):
    d = [float(x) for x in g["daily_visits"]]
    n = len(d)
    w = winsorized(d)
    med = median(d)
    last3w = sum(w[-3:]) / 3.0
    last3r = sum(d[-3:]) / 3.0
    h = n // 2
    first = sum(w[:h]) + 1.0
    second = sum(w[n - h:]) + 1.0
    growth = math.log(second / first)
    ys = [math.log1p(x) for x in w]
    xm = (n - 1) / 2.0
    ym = sum(ys) / n
    sxy = sum((i - xm) * (y - ym) for i, y in enumerate(ys))
    sxx = sum((i - xm) ** 2 for i in range(n))
    slope = (sxy / sxx * 7.0) if sxx > 0 else 0.0
    robust_level = math.log1p(last3w)
    raw_level = math.log1p(last3r)
    fav_ratio = g["favorites"] / max(g["visits"], 1)
    session = float(g["avg_session_min"])
    age = g["days_since_release"]
    return [
        robust_level,
        raw_level,
        growth,
        slope,
        fav_ratio,
        session,
        growth * fav_ratio * 20.0,
        growth * session / 10.0,
        robust_level * growth,
        math.log1p(g["visits"]),
        math.log1p(age),
        float(sum(1 for x in d if x == 0)),
        1.0 if age <= 14 else 0.0,
        max(d[-3:]) / (med + 1.0),
        1.0 if age >= 45 else 0.0,
        fav_ratio * session,
    ]


def platform_drift(games):
    num = 0.0
    den = 0.0
    for g in games:
        w = winsorized([float(x) for x in g["daily_visits"]])
        num += sum(w[-3:])
        den += sum(w[:3])
    return num / den if den > 0 else 1.0



def _z(feats):
    return [(feats[i] - MEANS[i]) / SCALES[i] for i in range(16)]


def _ranks_of(vals):
    order = sorted(range(len(vals)), key=lambda i: (-vals[i], i))
    r = [0] * len(vals)
    for rank, i in enumerate(order):
        r[i] = rank
    return r


def rank_snapshot(snap):
    games = snap["games"]
    drift = platform_drift(games)
    if drift < 0.99:
        return []
    cands = [g for g in games
             if g["visits"] < 25000 and g["days_since_release"] < 60]
    if not cands:
        return []
    s_rank = []
    s_final = []
    for g in cands:
        x = _z(features(g))
        s_rank.append(sum(W_RANK[i] * x[i] for i in range(16)))
        pred = W_RIDGE[0] + sum(W_RIDGE[i + 1] * x[i] for i in range(16))
        s_final.append(g["visits"] + math.expm1(max(pred, 0.0)))
    r1 = _ranks_of(s_rank)
    r2 = _ranks_of(s_final)
    order = sorted(range(len(cands)),
                   key=lambda i: (r1[i] + r2[i], r1[i], cands[i]["id"]))
    k = 3 if drift < 1.08 else (6 if drift < 1.30 else 10)
    return [cands[i]["id"] for i in order[:k]]


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    for name in sorted(os.listdir(INPUT_DIR)):
        if not name.endswith(".in"):
            continue
        with open(os.path.join(INPUT_DIR, name), encoding="utf-8") as fh:
            snap = json.load(fh)
        ranked = rank_snapshot(snap)
        out_path = os.path.join(OUTPUT_DIR, name[:-3] + ".out")
        with open(out_path, "w", encoding="utf-8") as fh:
            fh.write(json.dumps({"ranked": ranked}) + "\n")


if __name__ == "__main__":
    main()
