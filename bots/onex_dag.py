"""Runde 40, del 4: hvad skete der på One Trading efter 9. december, især den 22.? Pr. dag og mønt: hvor mange skødesløse handler (A) fanger et fast bud, og kommer gevinsten fra rigtige handler på den anden side eller kun fra vores antagelse om salg til markedet? Kun samlede tal."""
import pickle
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone

import numpy as np
from .onex_sim import en, sek

dag = lambda m: datetime.fromtimestamp(m * 60, timezone.utc).strftime("%d/%m")


def skaev(a):
    """pr. time: antal minutter med handel, og hvor langt One Tradings luk lå fra Binances i de minutter."""
    n, m, ym, o = a; t0, _, _, luk = sek(m, ym); i = o[:, 0].astype(int) - t0 // 60; ok = (i >= 0) & (i < len(luk) // 60) & (o[:, 5] > 0); i, x = i[ok], o[ok]; r = 100 * (x[:, 4] / luk[i * 60 + 59] - 1); lo = 100 * (x[:, 3] / luk[i * 60 + 59] - 1); hi = 100 * (x[:, 2] / luk[i * 60 + 59] - 1)
    ud = defaultdict(list)
    for q, a_, b, c, v in zip(i, r, lo, hi, x[:, 5]): ud[(t0 // 60 + q) // 60].append((a_, b, c, v))
    return m, {h: (len(z), *np.median([y[0] for y in z], 0, keepdims=True), min(y[1] for y in z), max(y[2] for y in z), sum(y[3] for y in z)) for h, z in ud.items()}


def main():
    I, K, _ = pickle.load(open("onexdata/minutter.pkl", "rb")); L = [(n, n.split("_")[0], "2026-12", o) for n, o in K.items() if I[n]["type"] == "DATED_FUTURE" and o[-1, 0] * 60 > 1796083200]; print("OD kontrakter", len(L), "| nyeste minut", max(dag(o[-1, 0]) for *_, o in L), flush=True)
    R = defaultdict(list)
    with ProcessPoolExecutor(4) as ex:
        for n, ym, u in ex.map(en, L):
            if isinstance(u, str): print("OD fejl", n, u); continue
            for k, v in u.items(): R[k] += [(n.split("_")[0], *e) for e in v]
        S = dict(ex.map(skaev, L))
    for d, lag in ((.002, 2), (.003, 2), (.005, 2), (.005, 4)):
        pr = defaultdict(list)
        for x in R[d, lag]: pr[dag(x[1])].append(x)
        for k in sorted(pr):
            a = [x for x in pr[k] if x[3] == 0]; b = [x for x in pr[k] if x[3] == 1]; mk = defaultdict(list)
            for x in a: mk[x[0]].append(x)
            print("OD d %.1f%% lag %d %s | A %d stk. %+.2f%%, heraf solgt til en rigtig handel %d stk. %+.2f%% | B %d stk. %+.2f%% | dollar i A-minutterne median %.0f | %s" % (100 * d, lag, k, len(a), 100 * sum(x[6] for x in a), sum(x[7] < 30 for x in a), 100 * sum(x[6] for x in a if x[7] < 30), len(b), 100 * sum(x[6] for x in b), np.median([x[8] for x in a]) if a else 0, " ".join("%s %d %+.1f" % (m, len(v), 100 * sum(x[6] for x in v)) for m, v in sorted(mk.items(), key=lambda z: -len(z[1]))[:5])), flush=True)
    sidste = sorted({h for v in S.values() for h in v})[-60:]
    for m, v in S.items():
        print("OD skæv", m, " ".join("%s:%02d %d/%+.2f(%+.1f..%+.1f)" % (dag(h * 60), h % 24, *v[h][:4]) for h in sidste if h in v and (abs(v[h][1]) > .25 or v[h][2] < -.7 or v[h][3] > .7)), flush=True)


if __name__ == "__main__":
    main()
