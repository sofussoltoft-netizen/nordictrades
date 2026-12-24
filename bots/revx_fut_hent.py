"""Runde 29: mønter, der findes på Revolut X, men ikke som almindelig mønt på Binance. De har været udeladt, fordi vi manglede en kurs at måle mod. Mange af dem har en future på Binance, og den kurs kan bruges i stedet.
Færre andre botter følger dem, så måske bliver flere salgsbud glemt. Henter de 20 mest handlede par af den slags (snit af 30 dage før, uden bagklogskab) og alle, der har svinget mindst 15 % på et døgn.
DAGE=dag,dag. Gemmes kun i Actions' interne cache."""
import os
import pickle
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta

import numpy as np
from . import revolutx as rx
from . import revolutx_ny as ny

MAPPE = "revxdata"; DAGE = sorted(os.environ["DAGE"].split(",")); SPOT, FUT = ny.BINANCE, ny.BINANCE.replace("/spot/", "/futures/um/"); MINDST, ANTAL = .15, 20


def main():
    t0 = time.time(); os.makedirs(MAPPE, exist_ok=True)
    P = rx.revolut("/configuration/pairs"); P = P.get("data", P); par = {p: float(v["quote_step"]) for p, v in P.items() if p.split("/")[0] not in rx.UDELADT and p.split("/")[-1] in ("USD", "EUR")}; moenter = sorted({p.split("/")[0] for p in par})
    fra, til = date.fromisoformat(DAGE[0]) - timedelta(30), date.fromisoformat(DAGE[-1]); OMS = {}
    with ThreadPoolExecutor(16) as ex: paa_spot = {d: dict(zip(moenter, ex.map(lambda m: ny.findes(m, d), moenter))) for d in (DAGE[0], DAGE[len(DAGE) // 2], DAGE[-1])}
    kand = [m for m in moenter if not all(x[m] for x in paa_spot.values())]; ny.BINANCE = FUT
    with ThreadPoolExecutor(16) as ex: paa_fut = {d: dict(zip(kand, ex.map(lambda m: ny.findes(m, d), kand))) for d in (DAGE[0], DAGE[len(DAGE) // 2], DAGE[-1])}
    kf = [m for m in kand if any(x[m] for x in paa_fut.values())]; print("FH", len(moenter), "mønter på Revolut X | mangler på Binance mindst én af dagene:", len(kand), "| heraf med future:", len(kf), kf, "| ingen kurs:", sorted(set(kand) - set(kf)), "| sek.", round(time.time() - t0), flush=True)
    def lys(p, a, b): r = rx.revolut(f"/candles/{p.replace('/', '-')}", interval=1440, since=rx.ms(str(a)), until=rx.ms(str(b)) - 1); return r.get("data", r) if isinstance(r, dict) else r
    x = lys("NEAR/USD", fra, til); trin = (til - fra).days if len(x) >= (til - fra).days - 2 else max(len(x), 30); L = [p for p in par if p.split("/")[0] in kf]
    for p in L:
        d = {}; a = fra
        while a < til:
            for c in lys(p, a, min(a + timedelta(trin), til)): d[int(c["start"])] = float(c["volume"]) * float(c["close"]) * (1.1 if p.endswith("EUR") else 1)
            a += timedelta(trin)
        OMS[p] = d
    print("FH omsætning for", len(L), "par hentet | sek.", round(time.time() - t0), flush=True)
    for dag in DAGE:
        a, b = rx.ms(str(date.fromisoformat(dag) - timedelta(30))), rx.ms(dag); oms = {p: sum(v for t, v in OMS[p].items() if a <= t < b) / 30 for p in L}
        ny.BINANCE = SPOT
        with ThreadPoolExecutor(16) as ex: sp = dict(zip(kf, ex.map(lambda m: ny.findes(m, dag), kf)))
        ny.BINANCE = FUT; kun = [m for m in kf if not sp[m]]
        with ThreadPoolExecutor(16) as ex: V = {m: v for m, v in zip(kun, ex.map(lambda m: ny.udsving(m, dag), kun)) if v is not None}
        top = {m: float(np.nanmax(v[179:1380])) for m, v in V.items()}; R = sorted((p for p in L if p.split("/")[0] in V), key=lambda p: -oms[p]); T = R[:ANTAL]; W = [p for p in R[ANTAL:] if top[p.split("/")[0]] >= MINDST]
        H = {p: x for p, x in ((p, rx.handler(p, dag)) for p in T + W) if len(x) >= 20}; ms = sorted({p.split("/")[0] for p in H})
        with ThreadPoolExecutor(3) as ex: B = {m: v for m, v in zip(ms, ex.map(lambda m: ny.binance(m, dag), ms)) if v is not None}
        pickle.dump((H, V, B, par, {p: oms[p] for p in R}, T), open(f"{MAPPE}/f{dag}.pkl", "wb"))
        print("FH", dag, len(V), "mønter kun med future, svinget over 15 %:", sum(x >= MINDST for x in top.values()), "| omsætning pr. dag nr. 1/5/10/20:", *[round(oms[R[i]]) for i in (0, 4, 9, 19) if i < len(R)], "USD | par", len(T), "+", len(W), "med handel", len(H), "handler", sum(map(len, H.values())), "| sek.", round(time.time() - t0), flush=True)


if __name__ == "__main__":
    main()
