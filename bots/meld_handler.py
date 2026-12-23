"""Tjek af Meldings-forsøget: blev der faktisk handlet til de priser, regnestykket bruger? For hver melding sammenlignes ordrebogens pris med de rigtige handler på Kraken lige efter ind- og udgang. Kun samlede tal og afkast."""
import pickle
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from . import meldinger as m
from .kort_bog import FIL
from .kraken_hdl_hent import H, hent


def handler(c, a, b):
    """(sekund, pris, antal, markpris, 1 hvis den hurtige købte)"""
    d = hent(f"{H}PF_{c}USD/executions?since={int(a * 1000)}&before={int(b * 1000)}&sort=asc") or {"elements": []}; ud = []
    for x in d["elements"]: e = x["event"]["Execution"]["execution"]; ud.append((e["timestamp"] / 1000, float(e["price"]), float(e["quantity"]), float(e["markPrice"] or "nan"), 1 if e["takerOrder"]["direction"] == "Buy" else -1))
    return np.array(ud, float).reshape(-1, 5)


def pris(h, t, side, tid):
    """gennemsnitsprisen for de rigtige handler i den retning, vi selv skal handle, i de første `tid` sekunder; None hvis ingen"""
    q = h[(h[:, 0] >= t) & (h[:, 0] < t + tid) & (h[:, 4] == side)]; return ((q[:, 1] * q[:, 2]).sum() / q[:, 2].sum(), (q[:, 1] * q[:, 2]).sum(), q[0, 1]) if len(q) else None


def main():
    R = pickle.load(open(FIL, "rb")); L = []
    for t, c, ty, b, F in R:
        bud = [(int(x[0]), x[3], x[4]) for x in b if np.isfinite(x[3]) and np.isfinite(x[4])]; h = m.handel(t, bud, F)
        if "afkast" in h: L.append((t, c, ty, h))
    def en(q):
        t, c, ty, h = q; return handler(c, h["ind"] - 600, h["ind"] + 1800), handler(c, h["ud"] - 600, h["ud"] + 1800)
    with ThreadPoolExecutor(6) as ex: X = list(ex.map(en, L))
    M = {}; afv = []
    for (t, c, ty, h), (a, b) in zip(L, X):
        for tid in (300, 900, 1800):
            s, k = pris(a, h["ind"], -1, tid), pris(b, h["ud"], 1, tid); M.setdefault(tid, []).append((t, c, h["afkast"], 1 - k[0] / s[0] - 2 * m.GEBYR + h["rente"] if s and k else np.nan, 1 - k[2] / s[2] - 2 * m.GEBYR + h["rente"] if s and k else np.nan))
            if tid == 900: afv.append((s[0] / h["salg"] - 1 if s else np.nan, k[0] / h["koeb"] - 1 if k else np.nan, s[1] if s else 0, k[1] if k else 0))
        ma, mb = a[(a[:, 0] >= h["ind"] - 600) & (a[:, 0] < h["ind"] + 900), 3], b[(b[:, 0] >= h["ud"] - 600) & (b[:, 0] < h["ud"] + 900), 3]
        print("MT", time.strftime("%F", time.gmtime(t)), ty, c, "regnet %+.1f%% | rigtige handler 15 min: %s | først handlet: %s | markpris: %s | solgt for $%d, købt for $%d" % (100 * h["afkast"], *("%+.1f%%" % (100 * q) if np.isfinite(q) else "ingen" for q in M[900][-1][3:]), "%+.1f%%" % (100 * (1 - np.median(mb) / np.median(ma))) if len(ma) and len(mb) else "ingen", afv[-1][2], afv[-1][3]), flush=True)
    a = np.array(afv); print("MT salgspris i handler mod regnet: median %+.2f%%, snit %+.2f%% | købspris: median %+.2f%%, snit %+.2f%% (plus er godt ved salg, skidt ved køb) | beløb median $%d og $%d" % (*(100 * f(a[:, 0]) for f in (np.nanmedian, np.nanmean)), *(100 * f(a[:, 1]) for f in (np.nanmedian, np.nanmean)), np.median(a[:, 2]), np.median(a[:, 3])))
    for tid, r in M.items():
        for navn, k in (("snitpris", 3), ("første handel", 4)):
            E = {}
            for x in r: E.setdefault(x[0], []).append((x[2], x[k]))
            f, g = (np.array([np.mean([x[i] if np.isfinite(x[1]) else x[0] for x in v]) for v in E.values()]) for i in (0, 1)); n = sum(np.isfinite(x[k]) for x in r)
            print("MT %4d s, %s: %d af %d mønter havde handler begge steder | pr. melding regnet %+.2f%%, med rigtige handler %+.2f%% (median %+.2f, plus %d af %d, værst %+.1f) | 1.000 kr -> %.0f mod %.0f" % (tid, navn, n, len(r), 100 * f.mean(), 100 * g.mean(), 100 * np.median(g), (g > 0).sum(), len(g), 100 * g.min(), 1000 * np.prod(1 + g), 1000 * np.prod(1 + f)))


if __name__ == "__main__":
    main()
