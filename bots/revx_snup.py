"""Runde 15: omvendt idé. I stedet for selv at lægge bud, køber botten salgsbud, som andre ikke har nået at flytte, efter at kursen er steget på Binance. Så kan ingen overbyde os; vi skal bare være først.
Her måles, hvor tit nogen faktisk købte til en forældet kurs, hvor længe den havde været forældet, og hvad der skete bagefter. Kun oplysninger, der var kendt FORSINKELSE før handlen, bruges."""
import os
import pickle
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from . import fastebud as fb

MAPPE = "revxdata"
X = (.0015, .002, .003, .005)
LAT = (0, 1, 3, 5, 10, 20)


def en(dag):
    H, B = pickle.load(open(f"{MAPPE}/{dag}.pkl", "rb")), pickle.load(open(f"{MAPPE}/m{dag}.pkl", "rb"))
    navne, _, M, bs, sp, ur = fb.klargoer(H, B); ud = []
    for j, s in enumerate(navne):
        x = H[s]; k = x[(x[:, 3] > 0) & (x[:, 0] > 10800) & (x[:, 0] < fb.S - 3600)]; z = x[x[:, 3] < 0]
        if not len(k):
            continue
        g = (k[:, 0] * 10).astype(int); p = k[:, 1]; m = M[j]
        i = np.searchsorted(z[:, 0], k[:, 0] + 60)                                      # første rigtige salg mindst et minut efter
        ns = np.where(i < len(z), z[np.minimum(i, len(z) - 1), 1], np.nan); nt = np.where(i < len(z), z[np.minimum(i, len(z) - 1), 0] - k[:, 0], np.nan)
        kant = np.stack([m[g - la] / p - 1 for la in LAT], 1)
        ud.append(np.c_[np.full(len(k), j), p * k[:, 2] * (1.1 if s.endswith("EUR") else 1), kant, m[np.minimum(g + 600, fb.TRIN - 1)] / p - 1, m[np.minimum(g + 6000, fb.TRIN - 1)] / p - 1, ns / p - 1, nt, sp[j][g // 10], ur[j][g // 10]])
    return dag, navne, np.concatenate(ud)


def main():
    dage = [d for d in sorted(x[1:-4] for x in os.listdir(MAPPE) if x.startswith("m2")) if os.environ.get("FRA", "") <= d <= os.environ.get("TIL", "9")]
    t0 = time.time()
    with ProcessPoolExecutor(4) as ex:
        R = list(ex.map(en, dage))
    print("SN", len(dage), "dage", dage, "sek.", round(time.time() - t0), flush=True)
    A = np.concatenate([np.c_[r[2], np.full(len(r[2]), d)] for d, r in enumerate(R)]); n = len(dage)
    print("SN køb i alt pr. dag %.0f, beløb %.0f USD" % (len(A) / n, A[:, 1].sum() / n))
    c = 2 + len(LAT)
    print("SN kant ses så lang tid før handlen | antal pr. dag, beløb (højst 36 / 181 USD pr. handel), kant ved handlen, Binance efter 1 min, efter 10 min, næste rigtige salg (median ventetid), fratrukket 0,18 % gebyr")
    for x in X:
        for l, la in enumerate(LAT):
            v = A[(A[:, 2 + l] > x) & (A[:, 2] > x)]
            if len(v) < 5:
                continue
            w = np.minimum(v[:, 1], 181); ok = np.isfinite(v[:, c + 2])
            print("SN over %.2f%% set %.1f s før | %6.1f pr. dag, %6.0f / %6.0f USD | kant %+.2f%% | 1 min %+.2f%% 10 min %+.2f%% | næste salg %+.2f%% (vægtet %+.2f%%), median %3.0f s | sikker gevinst højst %.2f / %.2f USD pr. dag" % (
                100 * x, la / 10, len(v) / n, np.minimum(v[:, 1], 36).sum() / n, w.sum() / n, 100 * v[:, 2].mean(), 100 * v[:, c].mean(), 100 * v[:, c + 1].mean(), 100 * v[ok, c + 2].mean(), 100 * np.average(v[ok, c + 2], weights=w[ok]), np.median(v[ok, c + 3]),
                (np.minimum(v[ok, 1], 36) * (v[ok, c + 2] - .0018)).sum() / n, (w[ok] * (v[ok, c + 2] - .0018)).sum() / n), flush=True)
    v = A[(A[:, 2 + LAT.index(3)] > .002) & (A[:, 2] > .002)]
    print("SN pr. dag (over 0,20 %, set 0,3 s før): " + ", ".join("%s %d stk %+.2f%%" % (dage[d][5:], (v[:, -1] == d).sum(), 100 * np.nanmean(v[v[:, -1] == d, c + 2]) if (v[:, -1] == d).any() else 0) for d in range(n)))
    s = {}
    for d, r in enumerate(R):
        q = v[v[:, -1] == d]
        for j in np.unique(q[:, 0]).astype(int):
            y = q[q[:, 0] == j]; e = s.setdefault(r[1][j], [0, 0., 0.]); e[0] += len(y); e[1] += np.minimum(y[:, 1], 181).sum(); e[2] += np.nansum(np.minimum(y[:, 1], 181) * (y[:, c + 2] - .0018))
    o = sorted(s, key=lambda a: -s[a][2])
    print("SN par med mest gevinst: " + ", ".join("%s %d stk %.0f USD %+.2f" % (a, *s[a]) for a in o[:15]), "| mest tab:", ", ".join("%s %d stk %+.2f" % (a, s[a][0], s[a][2]) for a in o[-8:]))


if __name__ == "__main__":
    main()
