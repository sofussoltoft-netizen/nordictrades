"""Runde 51, del 9: tjek af Upbit-reglen. Hvad koster renten, blev der handlet til de priser, regnestykket bruger, hvor bredt holder reglen, og hvor meget svinger den? Kun samlede tal."""
import pickle
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from . import meldinger as m
from .kort_bog import FIL as FIL2
from .korea_bog import FIL
from .korea_bog_an import handel
from .korea_laast import samlet
from .meld_handler import handler as hent_handler
from .meld_handler import pris

UP = lambda y: y.startswith("noteres") and y.endswith("upbit")


def grupper(R, typ, dag=86400, **kw):
    g, sidst = defaultdict(list), {}
    for x in sorted(R, key=lambda q: q[0]):
        if not typ(x[2]) or x[0] - sidst.get(x[1], 0) < dag: continue
        sidst[x[1]] = x[0]; v = handel(x, **kw)
        if v is not None and np.isfinite(v): g[x[0] // 1800 * 1800].append(v)
    return [(t, float(np.mean(g[t])), "") for t in sorted(g)]


def main():
    R = pickle.load(open(FIL, "rb")); B = pickle.load(open(FIL2, "rb")); alle = lambda y: True
    # 1. rente: forskellen med og uden
    for navn, D, typ in (("Upbit", R, UP), ("Binance", B, alle)):
        d = []
        for x in D:
            if typ(x[2]) and x[4]:
                a, b = handel(x, stop=30), handel((*x[:4], []), stop=30)
                if a is not None: d.append(a - b)
        d = np.array(d); print("KR rente %s: %d handler med rentetal, snit %+.3f%%, median %+.3f, værst %+.2f, bedst %+.2f" % (navn, len(d), d.mean(), np.median(d), d.min(), d.max()), flush=True)
    # 2. rigtige handler
    L = []; sidst = {}
    for x in sorted(R, key=lambda q: q[0]):
        if not UP(x[2]) or x[0] - sidst.get(x[1], 0) < 86400: continue
        sidst[x[1]] = x[0]; bud = [(int(y[0]), y[3], y[4]) for y in x[3] if np.isfinite(y[3]) and np.isfinite(y[4])]; h = m.handel(x[0], bud, x[4])
        if "afkast" in h: L.append((x[0], x[1], h))
    with ThreadPoolExecutor(6) as ex: X = list(ex.map(lambda q: (hent_handler(q[1], q[2]["ind"] - 60, q[2]["ind"] + 1800), hent_handler(q[1], q[2]["ud"] - 60, q[2]["ud"] + 1800)), L))
    for tid in (300, 900, 1800):
        g, f, n = defaultdict(list), defaultdict(list), 0
        for (t, c, h), (a, b) in zip(L, X):
            s, k = pris(a, h["ind"], -1, tid), pris(b, h["ud"], 1, tid); r = 1 - k[0] / s[0] - 2 * m.GEBYR + h["rente"] if s and k else None; n += r is not None; g[t // 1800].append(h["afkast"] if r is None else r); f[t // 1800].append(h["afkast"])
        a, b = (np.array([np.mean(v) for v in q.values()]) * 100 for q in (f, g)); print("KR rigtige handler inden for %d min: %d af %d mønter handlet begge steder | regnet %+.2f%%, med rigtige handler %+.2f%%, plus %d af %d" % (tid // 60, n, len(L), a.mean(), b.mean(), (b > 0).sum(), len(b)), flush=True)
    # 3. gitter, alle år
    G = []
    for d in (1800, 3600, 5400, 7200, 10800):
        for h in (14400, 21600, 28800, 36000):
            for s in (.7, 1, 1.5, 2, 3):
                for st in (None, 20, 30):
                    H = grupper(R, UP, d=d, h=h, s=s, stop=st); a = np.array([x[1] for x in H]); G.append((d, h, s, st, len(a), a.mean(), a.mean() / a.std(ddof=1) * len(a)**.5, *(np.mean([x[1] for x in H if time.gmtime(x[0]).tm_year == y]) for y in (2024, 2025, 2026))))
    g = np.array([x[4:] for x in G], float); print("KR gitter Upbit, %d udgaver: i plus %d, alle tre år i plus %d, snit pr. handel median %+.2f%% (25-75 %%: %+.2f til %+.2f), t median %.1f" % (len(g), (g[:, 1] > 0).sum(), (g[:, 3:] > 0).all(1).sum(), np.median(g[:, 1]), *np.percentile(g[:, 1], (25, 75)), np.median(g[:, 2])))
    for d in (1800, 3600, 5400, 7200, 10800): q = np.array([x[4:] for x in G if x[0] == d], float); print("KR   ind %3d min: snit %+.2f%%, 2024 %+.2f 2025 %+.2f 2026 %+.2f" % (d // 60, *q[:, 1:2].mean(0), *q[:, 3:].mean(0)))
    for h in (14400, 21600, 28800, 36000): q = np.array([x[4:] for x in G if x[1] == h], float); print("KR   hold %2d timer: snit %+.2f%%, 2024 %+.2f 2025 %+.2f 2026 %+.2f" % (h // 3600, *q[:, 1:2].mean(0), *q[:, 3:].mean(0)))
    # 4. begge sammen: hvad kan man vente? Træk måneder tilfældigt; hårdt = 0,5 % dyrere pr. handel og de to bedste handler væk
    H, K = grupper(R, UP, stop=30), grupper(B, alle, dag=1, stop=30); S = sorted(H + K); samlet("begge, stop 30 % på alt", S); rng = np.random.default_rng(1)
    for navn, S_ in (("som regnet", S), ("hårdt: 0,5 % dyrere pr. handel", [(t, v - .5, "") for t, v, _ in S]), ("hårdt og uden de 5 bedste", sorted([(t, v - .5, "") for t, v, _ in sorted(S, key=lambda q: q[1])[:-5]])), ("halv effekt", [(t, v - 2, "") for t, v, _ in S])):
        samlet(navn, S_); mdr = defaultdict(list)
        for t, v, _ in S_: mdr[time.strftime("%Y-%m", time.gmtime(t))].append(v)
        M = [mdr.get(f"{y}-{i:02d}", []) for y in (2024, 2025, 2026) for i in range(1, 13)]
        for gear in (1, 2):
            for n in (3, 6, 12):
                e = []
                for _ in range(4000):
                    k = 1.
                    for i in rng.integers(0, 36, n):
                        for v in M[i]: k *= max(1 + gear * v / 100, 0)
                    e.append(k)
                e = np.array(e); print("KR   %s, %dx, %d mdr.: 1.000 kr -> typisk %.0f (8 af 10: %.0f-%.0f), minus i %.0f%%, over 5 %%/md i %.0f%%" % (navn, gear, n, 1000 * np.median(e), *(1000 * np.percentile(e, (10, 90))), 100 * (e < 1).mean(), 100 * (e > 1.05**n).mean()))


if __name__ == "__main__":
    main()
