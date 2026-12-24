"""Hvor meget af livebottens gevinst den første dag kan bevises med handler, der faktisk skete på Revolut X? Et køb er bevist, når en anden købte til samme kurs eller dyrere-end-ingenting lige efter; et salg, når nogen handlede til mindst vores kurs. Alt skrives i procent."""
import csv
import os
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from . import revolutx as rx

H = os.path.dirname(__file__); D0 = 1797984000; UDEN = os.environ.get("UDEN", "DIA").split(",")
HAARD = lambda a: a.split("-")[1] in ("2", "4", "6", "8")
START = lambda a: 145. if (a.split("-")[1] in ("1", "2", "5", "6") if a.startswith("live") else a.split("-")[1] in ("1", "2")) else 725.


def stykke(a):
    """Ét pars handler i ét tidsrum."""
    par, fra, til = a; q, ud, fejl = dict(symbol=par, start_date=int(fra * 1000), end_date=int(til * 1000) - 1, limit=100), [], None
    for _ in range(400):
        for forsoeg in range(6):
            try: r = rx.revolut("/trades/all", **q); break
            except Exception as e: fejl = repr(e)[:120]; time.sleep(1.5 * 2 ** forsoeg)
        else: print("DB mangler", par, round((til - ud[-1][0]) / 60 if ud else (til - fra) / 60), "min", fejl, flush=True); break
        ud += [(x["timestamp"] / 1000, float(x["price"]), float(x["quantity"]), 1 if x["side"] == "buy" else -1) for x in r.get("data", [])]
        q["cursor"] = (r.get("metadata") or {}).get("next_cursor")
        if not q["cursor"] or not r.get("data"): break
    return par, ud


def hent(R):
    """Kun de timer, hvor vi selv handlede parret (og en halv time efter salget)."""
    S = sorted({(r["par"], h) for r in R for x, y in ((int(r["koebt"]) - 10, int(r["koebt"]) + 100), (int(r["solgt"]) - 10, int(r["solgt"]) + 1800)) for h in range(x // 3600, y // 3600 + 1)}); T = defaultdict(list); a = time.time()
    with ThreadPoolExecutor(4) as ex:
        for p, ud in ex.map(stykke, [(p, h * 3600, (h + 1) * 3600) for p, h in S]): T[p] += ud
    print("DB", len(S), "par-timer hentet paa", round(time.time() - a), "sek.", flush=True)
    return {p: np.array(sorted(T[p])).reshape(-1, 4) for p in {r["par"] for r in R}}


def main():
    R = [r for f in ("live_idag.csv", "vild_idag.csv", "dybe_idag.csv") for r in csv.DictReader(open(os.path.join(H, f))) if int(r["koebt"]) >= D0]
    T = hent(R); P = sorted(T)
    print("DB par", len(P), "handler", sum(map(len, T.values())), flush=True)
    G = defaultdict(list)
    for r in R:
        a, p, u, s = r["konto"], r["par"], int(r["koebt"]), int(r["solgt"]); X = T[p]; k0, s0, b = float(r["koebskurs"]), float(r["salgskurs"]), float(r["beloeb"]); dyr = .0005 if HAARD(a) else 0.; dyb = a.startswith(("dybe", "net"))
        kr = k0 if dyb else k0 / (1 + dyr)
        w = lambda x, y, side: X[(X[:, 0] >= x) & (X[:, 0] <= y) & (X[:, 3] == side)]
        # købet: dybe = nogen solgte ned til vores bud; ellers = nogen købte selv til den kurs, vi købte til (eller billigere) inden for halvandet minut
        kb = w(u - 3, u + 3, -1) if dyb else w(u - 2, min(u + 90, max(s, u + 20)), 1); kb = kb[kb[:, 1] <= kr * 1.0003]
        bevist = bool(len(kb)); maengde = (kb[:, 1] * kb[:, 2]).sum()
        gebyr = .0009 if r["maade"] in ("koebsbud", "tid") or HAARD(a) else 0.
        raa = s0 / (1 - gebyr) / ((1 - dyr) if r["maade"] == "koebsbud" else 1)
        z = np.concatenate([w(s - 3, s + 60, -1), w(s - 3, s + 60, 1)]); solgt = r["maade"] == "fast" or bool(len(z)) and z[:, 1].max() >= raa * .9997
        res = float(r["resultat"]); foer = np.interp
        efter = w(s, s + 1800, -1); koebsg = (0. if not HAARD(a) else .0009) if dyb else .0009
        streng = 0. if not bevist else res if solgt else (efter[0, 1] * (1 - .0009) / (k0 * (1 + koebsg)) - 1 if len(efter) else res - .01)
        G[a].append((p, res, b, bevist, solgt, streng, maengde >= .5 * b, r["maade"], u))
    ALT = dict(G)
    for vindue, x0, x1 in (("23. dec. hele døgnet", D0, D0 + 86400), ("23. dec. 16.13 til 24. dec. morgen", 1798042380, 9e12), ("kun 24. dec.", D0 + 86400, 9e12)):
        G = {a: [x for x in v if x0 <= x[8] < x1] for a, v in ALT.items()}; print("DB =====", vindue, flush=True)
        for navn, med in (("alle mønter", lambda p: True), ("uden " + "+".join(UDEN), lambda p: p.split("/")[0] not in UDEN)):
            for a, v in sorted(G.items()):
                v = [x for x in v if med(x[0])]
                if not v or a.split("-")[1] not in ("1", "2", "5", "6"): continue
                res, b, bev, sol, st, nok = (np.array([x[i] for x in v], float) for i in (1, 2, 3, 4, 5, 6)); S = START(a)
                print("DB %-11s %-7s n %3d, i plus %3d, bogført %+6.2f%% | kun beviste køb %+6.2f%% | streng %+6.2f%% | køb bevist %3d%% (halvt så stort %3d%%), salg bevist %3d%% | snit bevist %+.2f%%, ikke bevist %+.2f%%" % (
                    navn, a, len(v), (res > 0).sum(), 100 * (res * b).sum() / S, 100 * (res * b * bev).sum() / S, 100 * (st * b).sum() / S, 100 * bev.mean(), 100 * nok.mean(), 100 * sol.mean(), 100 * (res[bev > 0].mean() if bev.any() else np.nan), 100 * (res[bev == 0].mean() if (bev == 0).any() else np.nan)), flush=True)
        for a in ("begge-2", "vild-2", "live-2", "live-6", "net-1", "net-2"):
            D = defaultdict(list)
            for x in G.get(a, []): D[x[0]].append(x)
            L = sorted(D.items(), key=lambda kv: -sum(x[1] * x[2] for x in kv[1]))
            print("DB mønter", a, len(L), "|", " ".join("%s %+.2f%%/%+.2f%% (%d)" % (p, 100 * sum(x[1] * x[2] for x in v) / START(a), 100 * sum(x[5] * x[2] for x in v) / START(a), len(v)) for p, v in (L if len(L) < 15 else L[:8] + L[-6:])), flush=True)


if __name__ == "__main__": main()
