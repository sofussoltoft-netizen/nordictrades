"""Runde 42, del 3: hvad sker der på de børser, danskere kan bruge, når Binance melder nyt om en mønt? Rigtige handler på børsen selv: vi køber til første køb efter T+d (altså til salgsbuddet) og sælger til sidste salg før T+d+h (købsbuddet).
BOERS=bitvavo|kraken|revolutx. nyhed_liste.txt: tidspunkt, type, mønt (offentlige meldinger). Kun samlede tal og afkast."""
import os
import time
from collections import defaultdict

import numpy as np
from . import revolutx as rx
from .dybe_andre import hent

BOERS = os.environ.get("BOERS", "bitvavo"); D, H = (2, 5, 10, 20, 30, 60, 300), (60, 300, 900, 3600, 14400); TAGER = {"bitvavo": .25, "kraken": .6, "revolutx": .09}[BOERS]; _s = [0.]


def ro(s): time.sleep(max(0, _s[0] + s - time.time())); _s[0] = time.time()


def par():
    if BOERS == "bitvavo": return {(x["base"], x["quote"]): x["market"] for x in hent("https://api.bitvavo.com/v2/markets") if x["quote"] in ("EUR", "USDC")}
    if BOERS == "kraken": om = {"XBT": "BTC", "XDG": "DOGE"}; return {(om.get(b, b), q): k for k, v in hent("https://api.kraken.com/0/public/AssetPairs")["result"].items() if v.get("wsname") for b, q in [v["wsname"].split("/")] if q in ("USD", "EUR")}
    P = rx.revolut("/configuration/pairs"); P = P.get("data", P); return {tuple(p.split("/")): p for p in P if p.split("/")[-1] in ("USD", "EUR")}


def handler(k, fra, til):
    """(sek. efter T0=fra, kurs, antal, side)"""
    if BOERS == "bitvavo":
        ud, e = {}, til * 1000
        for _ in range(30):
            ro(.35); x = hent(f"https://api.bitvavo.com/v2/{k}/trades", limit=1000, start=fra * 1000, end=e); n = len(ud)
            for a in x: ud[a["id"]] = (a["timestamp"] / 1000, float(a["price"]), float(a["amount"]), 1 if a["side"] == "buy" else -1)
            if len(x) < 1000 or len(ud) == n: break
            e = min(a["timestamp"] for a in x)
        return np.array(sorted(ud.values()))
    if BOERS == "kraken":
        ud, s = [], str(fra * 10**9)
        for _ in range(12):
            ro(1.05); r = hent("https://api.kraken.com/0/public/Trades", pair=k, since=s, count=1000).get("result", {}); x = next((v for n, v in r.items() if n != "last"), []); ud += [(float(a[2]), float(a[0]), float(a[1]), 1 if a[3] == "b" else -1) for a in x]
            if len(x) < 1000 or float(x[-1][2]) >= til: break
            s = r["last"]
        return np.array(sorted(a for a in ud if a[0] <= til))
    q, ud = dict(symbol=k, start_date=fra * 1000, end_date=til * 1000, limit=100), []
    for _ in range(60):
        r = rx.revolut("/trades/all", **q); ud += [(x["timestamp"] / 1000, float(x["price"]), float(x["quantity"]), 1 if x["side"] == "buy" else -1) for x in r.get("data", [])]; q["cursor"] = (r.get("metadata") or {}).get("next_cursor")
        if not q["cursor"] or not r.get("data"): break
    return np.array(sorted(ud))


def main():
    t0 = time.time(); P = par(); E = [(int(a), b, c) for a, b, c in (l.split() for l in open(os.path.join(os.path.dirname(__file__), "nyhed_liste.txt")))]; E = [e for e in E if any((e[2], q) in P for q in ("USD", "EUR", "USDC"))]; print("NB", BOERS, len(P), "par,", len(E), "hændelser med mønt på børsen i dag", flush=True); R = defaultdict(list); intet = defaultdict(int)
    for t, ty, m in E:
        bedst = None
        for q in ("USD", "EUR", "USDC"):
            if (m, q) not in P: continue
            try: x = handler(P[m, q], t - 3600, t + (4 if BOERS != "revolutx" else 1) * 3600 + 400)
            except Exception as e: print("NB fejl", P[m, q], repr(e)[:100], flush=True); continue
            if len(x) < 5 or not (x[:, 0] < t).any(): continue
            if bedst is None or len(x) > len(bedst): bedst = x
        if bedst is None: intet[ty] += 1; continue
        x = bedst; foer = x[x[:, 0] < t][-1, 1]; kb, sg = x[x[:, 3] > 0], x[x[:, 3] < 0]; G = np.full((len(D), len(H)), np.nan); F = np.full(len(D), np.nan)
        for i, d in enumerate(D):
            k = kb[(kb[:, 0] >= t + d) & (kb[:, 0] < t + d + 120)]
            if not len(k): continue
            F[i] = 100 * (k[0, 1] / foer - 1)
            for j, h in enumerate(H):
                s = sg[(sg[:, 0] > k[0, 0]) & (sg[:, 0] <= k[0, 0] + h)]
                if len(s) and h <= (14400 if BOERS != "revolutx" else 3600): G[i, j] = 100 * (s[-1, 1] / k[0, 1] - 1) - 2 * TAGER
        R[ty].append((t, m, F, G))
        print("NB", time.strftime("%F %T", time.gmtime(t)), ty, m, "stigning ved køb 2/10/60 s: %+.1f/%+.1f/%+.1f" % (F[0], F[2], F[5]), "| køb 2 s: 5m/1t %+.1f/%+.1f | 10 s: 5m/1t/4t %+.1f/%+.1f/%+.1f | 60 s: 5m/1t/4t %+.1f/%+.1f/%+.1f" % (G[0, 1], G[0, 3], G[2, 1], G[2, 3], G[2, 4], G[5, 1], G[5, 3], G[5, 4]), "| handler timen før %d, første minut %d" % (((x[:, 0] >= t - 3600) & (x[:, 0] < t)).sum(), ((x[:, 0] >= t) & (x[:, 0] < t + 60)).sum()), flush=True)
    print("NB ingen handler:", dict(intet))
    for ty, v in R.items():
        G = np.array([g for *_, g in v]); print("NB SAMLET", BOERS, ty, len(v), "hændelser (efter gebyr)")
        for i, d in enumerate(D): print("NB    køb efter %3d s:" % d, " | ".join("%s %+.2f (med %+.2f, plus %.0f%%, n %d)" % (n, np.nanmean(a), np.nanmedian(a), 100 * np.mean(a[np.isfinite(a)] > 0), np.isfinite(a).sum()) for n, a in zip(("1m", "5m", "15m", "1t", "4t"), G[:, i].T) if np.isfinite(a).any()), flush=True)
    print("NB færdig", round(time.time() - t0))


if __name__ == "__main__":
    main()
