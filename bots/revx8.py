"""Runde 13, del 10: hvor ofte bliver forældede bud på Revolut X ramt af folk, der ser Binance-kursen først? Andel af alle handler, hvor den, der handlede med det samme, fik en bedre kurs end Binance."""
import os
import numpy as np
from .revx4 import MAPPE
from .revx6 import hent

ud = {}
for d in sorted(x[:-4] for x in os.listdir(MAPPE) if x[0] == "2"):
    n, X, M, H, V = hent(d)
    for j, s in enumerate(n):
        z = X[X[:, 4] == j]; k = z[:, 0].astype(int); g = z[:, 3]
        ref = lambda e: M[j][np.clip(k + e, 0, 86399)]
        e0 = np.minimum.reduce([-g * (z[:, 1] / ref(e) - 1) for e in (-1, 0, 1)])      # fordel for den, der handlede straks, målt mod den mindst gunstige af tre sekunder
        ef = -g * (z[:, 1] / ref(60) - 1)                                               # fordel mod kursen et minut senere (negativ = de faste bud tjente)
        b = z[:, 1] * z[:, 2]
        ud.setdefault(s, []).append((len(z), b.sum(), (e0 > .001).sum(), b[e0 > .001].sum(), (e0 > .0005).sum(), -(ef * np.minimum(b, 50)).sum(), -(ef * b)[np.abs(ef) < .05].sum(), np.median(H[j][H[j] > 0]) if (H[j] > 0).any() else 0))
R = {s: np.array(v) for s, v in ud.items()}
S = sorted(R, key=lambda s: R[s][:, 7].mean())
print("ARB par | spread %, ordrer/dag, USD/dag | andel af ordrer, der slog Binance med over 0,05 / 0,1 %, andel af beløb | de faste buds gevinst pr. dag i USD (alle), med loft 50 USD pr. handel")
for s in S:
    a = R[s]; t = a.sum(0)
    print("ARB %-10s %.2f%% %6.0f %9.0f | %4.1f%% %4.1f%% %4.1f%% | %8.1f %7.1f" % (s, 200 * a[:, 7].mean(), a[:, 0].mean(), a[:, 1].mean(), 100 * t[4] / t[0], 100 * t[2] / t[0], 100 * t[3] / t[1], a[:, 6].mean(), a[:, 5].mean()))
for navn, q in (("smalle", S[:len(S) // 3]), ("mellem", S[len(S) // 3:2 * len(S) // 3]), ("brede", S[2 * len(S) // 3:])):
    t = np.sum([R[s].sum(0) for s in q], 0); dg = max(len(R[s]) for s in q)
    print("ARB SAMLET %-7s ordrer %.0f, andel der slog Binance over 0,05/0,1 %%: %.1f%%/%.1f%% (beløb %.1f%%) | faste buds gevinst pr. dag %.0f USD, med loft %.0f USD" % (navn, t[0] / dg, 100 * t[4] / t[0], 100 * t[2] / t[0], 100 * t[3] / t[1], t[6] / dg, t[5] / dg))
