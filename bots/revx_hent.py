"""Henter handler fra Revolut X for udvalgte dage: de par, der var mest handlet de 30 dage før hver dag (uden bagklogskab), og Binances kurs sekund for sekund.
Åbne data uden nøgle, højst ét kald i sekundet. Gemmes kun i Actions' interne cache."""
import os
import pickle
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone

import numpy as np
from .revx import get
from .revx2 import STABIL, binance

STORE = {"BTC", "ETH", "SOL", "XRP"}                 # for smalt spread til, at et fast bud kan tjene noget

DAGE = os.environ["DAGE"].split(",")
FRA, TIL, SIDER = int(os.environ.get("FRA", 0)), int(os.environ.get("TIL", 60)), int(os.environ.get("SIDER", 25))
ms = lambda d: int(datetime.fromisoformat(d).replace(tzinfo=timezone.utc).timestamp() * 1000)


def omsaetning():
    """{par: {dag: omsætning i quote-valuta}} fra dagskurser."""
    f = "revxdata/dagsoms.pkl"
    if os.path.exists(f):
        return pickle.load(open(f, "rb"))
    P = list(get("/1.0/public/configuration/pairs", region="EEA"))
    P = [p for p in P if "/" in p and p.split("/")[0] not in STABIL | STORE and p.split("/")[1] in ("USD", "EUR")]
    ud, fejl = {}, 0
    for i, p in enumerate(P):
        try:
            d = get(f"/1.0/public/candles/{p.replace('/', '-')}", interval=1440, since=ms("2025-10-15"), until=ms("2026-12-20"), region="EEA")
            d = d.get("data", d)
            if i == 0:
                print("eksempel på dagskurs:", d[0] if d else None, len(d), flush=True)
            ud[p] = {datetime.fromtimestamp(int(x["start"]) / 1000, timezone.utc).strftime("%Y-%m-%d"): float(x["volume"]) * float(x["close"]) for x in d}
        except Exception as e:
            fejl += 1
            if fejl < 4:
                print("FEJL dagskurs", p, repr(e)[:200], flush=True)
    print(len(ud), "par med dagskurser,", fejl, "fejl", flush=True)
    pickle.dump(ud, open(f, "wb"))
    return ud


def tape(sym, dag):
    """Handler (sekund, kurs, mængde, 1 hvis køb). Højst SIDER sider; er der flere, tages de seneste, og starttidspunktet gemmes."""
    t0 = ms(dag); q, ud = dict(region="EEA", symbol=sym, start_date=t0, end_date=t0 + 86399_999, limit=100), []
    for _ in range(SIDER):
        r = get("/1.0/public/trades/all", **q)
        ud += [((x["timestamp"] - t0) / 1000, float(x["price"]), float(x["quantity"]), 1 if x["side"] == "buy" else -1) for x in r.get("data", [])]
        c = (r.get("metadata") or {}).get("next_cursor")
        if not c or not r.get("data"):
            break
        q["cursor"] = c
    return np.array(sorted(ud)) if ud else np.zeros((0, 4))


def main():
    os.makedirs("revxdata", exist_ok=True)
    O = omsaetning()
    for dag in DAGE:
        f, t1 = f"revxdata/{dag}.pkl", time.time()
        D = pickle.load(open(f, "rb")) if os.path.exists(f) else {}
        foer = [(datetime.fromisoformat(dag) - timedelta(days=k)).strftime("%Y-%m-%d") for k in range(1, 31)]
        L = sorted(((sum(v.get(x, 0) for x in foer) / 30 * (1.1 if p.endswith("EUR") else 1), p) for p, v in O.items()), reverse=True)
        baser = list(dict.fromkeys(p.split("/")[0] for _, p in L[:TIL + 60]))
        with ThreadPoolExecutor(6) as ex:
            B = dict(zip(baser, ex.map(lambda b: binance(b + "USDT", dag), baser)))
        B["EUR"] = binance("EURUSDT", dag)
        L = [(o, p) for o, p in L if B.get(p.split("/")[0]) is not None]
        pickle.dump(dict(rang=[p for _, p in L], oms={p: o for o, p in L}), open(f"revxdata/r{dag}.pkl", "wb"))
        for o, p in L[FRA:TIL]:
            if p not in D:
                D[p] = tape(p, dag)
        pickle.dump(D, open(f, "wb"))
        pickle.dump({k: v for k, v in B.items() if v is not None}, open(f"revxdata/b{dag}.pkl", "wb"))
        print(dag, len(D), "par,", sum(map(len, D.values())), "handler, omsætning nr.", FRA + 1, "og", TIL, [round(L[i][0]) for i in (FRA, min(TIL, len(L)) - 1)], "tid", round(time.time() - t1), flush=True)


if __name__ == "__main__":
    main()
