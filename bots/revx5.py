"""Runde 13, del 6: hvor kommer gevinsten fra? Pr. par og pr. dag for udvalgte indstillinger, og de største enkelte handler."""
import pickle
import sys

import numpy as np
from .revx4 import GITTER, MAPPE, hent, samlet

G, R = pickle.load(open(f"{MAPPE}/mm.pkl", "rb"))
dage = sorted(R)
find = lambda **k: [i for i, g in enumerate(G) if all(g[a] == b for a, b in k.items())]
VALG = {"fast, 5 s": find(L=5, c1=.95, dmin=.002, kv=.5, c2=.7, T=28800, stop=0., kapital=10., foran=0)[0],
        "fast, 20 s": find(L=20, c1=.95, dmin=.002, kv=.5, c2=.7, T=28800, stop=0., kapital=10., foran=0)[0],
        "foran, 20 s": find(L=20, c1=.75, dmin=.002, kv=.5, c2=.7, T=7200, stop=0., kapital=10., foran=1)[0]}
for navn, j in VALG.items():
    for d in dage:
        z = sorted(((v[3][j], s, v) for s, v in R[d].items()), key=lambda a: -a[0][0])
        e = np.array([a[0] for a in z])
        print("PAR", navn, d, "| snit %+.2f%% median %+.2f%% plus %d af %d | handler %.0f omsætning %.1fx tvang %.1f" % (
            100 * e[:, 0].mean(), 100 * np.median(e[:, 0]), (e[:, 0] > 0).sum(), len(e), e[:, 1].mean(), e[:, 2].mean(), e[:, 3].mean()))
        f = lambda a: "%s %+.1f%% (%d handler, %.1fx, spread %.2f%%, udsving %.2f%%)" % (a[1], 100 * a[0][0], a[0][1], a[0][2], 200 * a[2][0], 100 * a[2][2])
        print("PAR    bedst:", "; ".join(f(a) for a in z[:7]))
        print("PAR    værst:", "; ".join(f(a) for a in z[-7:]))
        k = np.array([(a[2][0], a[2][2], a[2][1]) for a in z])
        for n, i in (("spread", 0), ("udsving", 1), ("antal handler", 2)):
            r = np.argsort(k[:, i])
            print("PAR    efter %s (lav, mellem, høj):" % n, " ".join("%+.2f%%" % (100 * e[q, 0].mean()) for q in np.array_split(r, 3)))
for d in dage:
    ud = []
    for s, x, M, hs, sv in hent(d):
        z = samlet(x)
        k = z[:, 0].astype(int)
        m = M[np.maximum(k - 5, 0)]
        w = np.minimum(z[:, 2] * z[:, 1], 10)
        u = -z[:, 3] * (M[np.minimum(k + 300, 86399)] / z[:, 1] - 1) * -1 * -1
        u = np.where(z[:, 3] < 0, M[np.minimum(k + 300, 86399)] / z[:, 1] - 1, 1 - M[np.minimum(k + 300, 86399)] / z[:, 1])
        ud += [(a * b, s, int(t), p, mm, a, b, g) for a, b, t, p, mm, g in zip(u, w, z[:, 0], z[:, 1], m, z[:, 3])]
    ud.sort(key=lambda a: -a[0])
    tot = np.array([a[0] for a in ud])
    print("PAR", d, "alle ordrer: %d, gevinst efter 5 min i alt %.2f (loft 10 pr. handel), de 20 bedste %.2f, de 20 værste %.2f" % (len(ud), tot.sum(), tot[:20].sum(), tot[-20:].sum()))
    for a in ud[:12]:
        print("PAR    %s kl. %02d:%02d side %+d afvigelse fra midten %+.2f%% gevinst efter 5 min %+.2f%% beløb %.1f" % (a[1], a[2] // 3600, a[2] % 3600 // 60, a[7], 100 * (a[3] / a[4] - 1), 100 * a[5], a[6]))
