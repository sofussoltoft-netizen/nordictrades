"""Runde 23: par mod digitale dollar (USDC) på Revolut X. De store mønter er udeladt i de andre forsøg, fordi afstanden mellem køb og salg er for lille mod dollar og euro. Mod USDC er den ti gange så stor (BTC/USDC ca. 0,26 %), og der handles for ca. en million dollar om dagen.
Henter alle handler i USDC-parrene og i de samme mønters dollar-par, plus Binances kurs, på de samme 48 dage som de andre forsøg. Gemmes kun i Actions' interne cache. DEL=0/2 tager hver anden dag."""
import glob
import os
import pickle
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from . import revolutx as rx

MAPPE = "revxdata"


def kurs(m, dag):
    try: return rx.binance(m, dag)
    except Exception as e: print("UH uden kurs", m, dag, str(e)[:60], flush=True)


def main():
    t0 = time.time(); k, n = map(int, os.environ.get("DEL", "0/1").split("/")); dage = os.environ["DAGE"].split(",")[k::n]; os.makedirs(MAPPE, exist_ok=True)
    P = rx.revolut("/configuration/pairs"); P = P.get("data", P); q = {}
    for p in P: q[p.split("/")[-1]] = q.get(p.split("/")[-1], 0) + 1
    par = {p: float(v["quote_step"]) for p, v in P.items() if p.endswith("/USDC") or p in ("USDC/USD", "USDC/EUR", "USDT/USD", "USDT/EUR", "BTC/USD", "ETH/USD", "SOL/USD")}
    print("UH par pr. valuta", q, "| hentes", len(par), par, flush=True)
    for dag in dage:
        if os.path.exists(f"{MAPPE}/u{dag}.pkl"): continue
        H = {p: rx.handler(p, dag, 30) for p in par}; M = sorted({p.split("/")[0] for p in H if len(H[p]) >= 20 and p.endswith("/USDC")})
        with ThreadPoolExecutor(3) as ex:
            B = {m: b for m, b in zip([*M, "EUR", "USDC"], ex.map(lambda m: kurs(m, dag), [*M, "EUR", "USDC"])) if b is not None}
        pickle.dump((H, B, par), open(f"{MAPPE}/u{dag}.pkl", "wb"))
        print("UH", dag, " ".join("%s %d (%.0f)" % (p, len(x), (x[:, 1] * x[:, 2]).sum()) for p, x in H.items() if len(x) >= 20), "| kurser", len(B), "| sek.", round(time.time() - t0), flush=True)


if __name__ == "__main__":
    main()
