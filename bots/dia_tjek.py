"""Er de store gevinster i DIA den 23. dec. ægte? Papirbottens køb og salg holdt op mod de handler, der faktisk skete på Revolut X, og Binances kurs sekund for sekund. Alt skrives i procent."""
import csv
import json
import os
import time
import urllib.request
from collections import defaultdict

import numpy as np

from . import revolutx as rx

H = os.path.dirname(__file__); D0 = 1797984000; PAR = os.environ.get("PAR", "DIA/USD"); KONTI = os.environ.get("KONTI", "dybe-1,dybe-2,begge-1,begge-2,vild-1").split(","); VIS = int(os.environ.get("VIS", "45"))
k = lambda t: time.strftime("%H:%M:%S", time.gmtime(t))


def handler(par, fra, til):
    q, ud = dict(symbol=par, start_date=int(fra * 1000), end_date=int(til * 1000), limit=100), []
    for _ in range(600):
        r = rx.revolut("/trades/all", **q); ud += [(x["timestamp"] / 1000, float(x["price"]), float(x["quantity"]), 1 if x["side"] == "buy" else -1) for x in r.get("data", [])]
        q["cursor"] = (r.get("metadata") or {}).get("next_cursor")
        if not q["cursor"] or not r.get("data"): break
    return np.array(sorted(ud))


def sek(m, fra, til):
    ud = {}
    while fra < til:
        with urllib.request.urlopen(f"https://data-api.binance.vision/api/v3/klines?symbol={m}USDT&interval=1s&startTime={int(fra * 1000)}&limit=1000", timeout=30) as r: d = json.load(r)
        if not d: break
        for x in d: ud[x[0] // 1000] = (float(x[2]), float(x[3]), float(x[4]))
        fra = d[-1][0] // 1000 + 1
    return ud


def main():
    R = [r for f in ("dybe_idag.csv", "vild_idag.csv") for r in csv.DictReader(open(os.path.join(H, f))) if r["par"] == PAR and r["konto"] in KONTI and int(r["koebt"]) >= D0]
    fra, til = min(int(r["koebt"]) for r in R) - 120, max(int(r["solgt"]) for r in R) + 120; T = handler(PAR, fra, til); B = sek(PAR.split("/")[0], fra, til)
    print("DT", PAR, k(fra), k(til), "handler på Revolut X", len(T), "| køb", int((T[:, 3] > 0).sum()), "salg", int((T[:, 3] < 0).sum()), "| omsat USD %.0f" % (T[:, 1] * T[:, 2]).sum(), "| sekunder fra Binance", len(B), flush=True)
    def omk(a, b, side):
        x = T[(T[:, 0] >= a) & (T[:, 0] <= b) & (T[:, 3] == side)]; return x
    f = lambda x, p: "ingen" if not len(x) else "%d stk %+.1f..%+.1f%% %.0f USD" % (len(x), 100 * x[:, 1].min() / p - 100, 100 * x[:, 1].max() / p - 100, (x[:, 1] * x[:, 2]).sum())
    S = defaultdict(list)
    for r in sorted(R, key=lambda r: (r["konto"], int(r["koebt"]))):
        u, t, p, s = int(r["koebt"]), int(r["solgt"]), float(r["koebskurs"]), float(r["salgskurs"]); b1, b2 = B.get(u), B.get(t); s0 = s / (1 - .0009) if r["maade"] == "koebsbud" else s
        solgt = omk(t - 3, t + 10, -1); koebt = omk(t - 3, t + 10, 1); lavt = omk(t - 1.5, t + 1.5, -1)
        S[r["konto"], r["maade"]].append((float(r["resultat"]), float(r["resultat"]) * float(r["beloeb"]), bool(len(solgt)) and solgt[:, 1].max() >= s0 * .999, bool(len(lavt)) and lavt[:, 1].min() < s0 * .99, bool(len(koebt)) and koebt[:, 1].max() >= s0 * .999, np.nan if b2 is None else s0 / b2[2] - 1))
        if r["konto"] == KONTI[0] and VIS > 0 and int(r["koebt"]) < D0 + 86400: print("DV", k(u), "køb | Binance %s | andres salg ±1 s: %s |" % ("-" if b1 is None else "%+.1f%%" % (100 * b1[2] / p - 100), f(omk(u - 1, u + 1.5, -1), p)), k(t), r["maade"], "solgt %+.1f%%" % (100 * s0 / p - 100), "| Binance %s" % ("-" if b2 is None else "%+.1f%%" % (100 * b2[2] / p - 100)), "| andres salg -3..+10 s:", f(solgt, p), "| andres køb:", f(koebt, p), flush=True)
    for (a, m), v in sorted(S.items()):
        A = np.array(v, float); print("DS %s %-8s n %3d snit %+.2f%% i alt %+.2f USD | nogen solgte faktisk til mindst vores salgskurs: %d%% | nogen solgte samtidig over 1 %% lavere: %d%% | nogen købte til mindst vores kurs: %d%% | vores salgskurs mod Binance median %+.2f%%" % (a, m, len(v), 100 * A[:, 0].mean(), A[:, 1].sum(), 100 * A[:, 2].mean(), 100 * A[:, 3].mean(), 100 * A[:, 4].mean(), 100 * np.nanmedian(A[:, 5])), flush=True)


if __name__ == "__main__": main()
