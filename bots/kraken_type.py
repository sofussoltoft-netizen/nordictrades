"""Er de handler, der ligger langt fra kursen på Krakens futures, rigtige handler i ordrebogen? Børsen oplyser typen for de sidste 100 handler pr. mønt (fill, liquidation, assignment, unwind, rfq). Sammenholdes med historikken. Kun antal og typer."""
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime

import numpy as np

from .kraken_hdl_hent import H, hent

G = "https://futures.kraken.com/derivatives/api/v3/"


def en(s):
    h = (hent(f"{G}history?symbol={s}") or {}).get("history") or []
    if not h: return []
    t = [int(datetime.fromisoformat(x["time"].replace("Z", "+00:00")).timestamp() * 1000) for x in h]; E = {}; tok = ""
    for _ in range(3):
        d = hent(f"{H}{s}/executions?since={min(t)}&before={max(t) + 1}&sort=asc" + (f"&continuation_token={tok}" if tok else "")) or {"elements": []}
        for x in d["elements"]: e = x["event"]["Execution"]["execution"]; E[e["uid"]] = e
        tok = d.get("continuationToken")
        if not tok: break
    pr = {}
    for e in E.values(): pr.setdefault((e["timestamp"], float(e["price"])), e)
    ud = []
    for x, q in zip(h, t):
        e = E.get(x.get("uid")) or pr.get((q, float(x["price"]))); k = None
        if e: k = (e["takerOrder"]["orderType"], e["makerOrder"]["orderType"], e["takerOrder"]["direction"], e["limitFilled"]); mk = float(e["markPrice"] or "nan"); dyb = abs(float(e["price"]) / mk - 1) * 100
        else: dyb = np.nan
        ud.append((s, x.get("type"), k, dyb, x.get("uid") in E))
    return ud


def main():
    S = sorted(t["symbol"] for t in hent(G + "tickers")["tickers"] if t["symbol"].startswith("PF_") and not t.get("suspended")); U = []
    with ThreadPoolExecutor(6) as ex:
        for q in ex.map(en, S): U += q
    print("KTY mønter", len(S), "handler", len(U), "fundet i historikken på id", sum(u[4] for u in U), "| typer", dict(Counter(u[1] for u in U)))
    for ty in sorted({u[1] for u in U}, key=str):
        q = [u for u in U if u[1] == ty]; d = np.array([u[3] for u in q]); print("KTY", ty, len(q), "| findes i historikken: %.0f%%" % (100 * np.isfinite(d).mean()), "| afstand til markprisen median %.2f%%" % np.nanmedian(d) if np.isfinite(d).any() else "", "| mindst 0,75/1/1,5/2 %%: %s" % "/".join(str(int((d >= g).sum())) for g in (.75, 1, 1.5, 2)), "| ordretyper", Counter(u[2] for u in q).most_common(8))
    dybe = [u for u in U if u[3] >= 1]; print("KTY handler mindst 1 % fra markprisen, efter type:", Counter(u[1] for u in dybe).most_common(), "| ordretyper", Counter(u[2] for u in dybe).most_common(8), "| mønter", Counter(u[0] for u in dybe).most_common(12)); print("KTY færdig")


if __name__ == "__main__":
    main()
