"""Runde 28: 24 dage mere fra september til 7. december, trukket tilfældigt blandt dage, som ingen regel er valgt eller prøvet på. Både de 56 mest handlede par og dagens vilde mønter.
Døgnomsætningen hentes én gang for alle dage. DEL=0/2 tager hver anden dag. Gemmes kun i Actions' interne cache."""
import os
import pickle
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta

import numpy as np
from . import revolutx as rx
from .revx_vild_hent import MINDST, udsving

MAPPE = "revxdata"; DAGE = os.environ["DAGE"].split(",")


def main():
    t0 = time.time(); os.makedirs(MAPPE, exist_ok=True); k, n = map(int, os.environ.get("DEL", "0/1").split("/")); dage = sorted(DAGE)[k::n]
    P = rx.revolut("/configuration/pairs"); P = P.get("data", P); par = {p: float(v["quote_step"]) for p, v in P.items() if p.split("/")[0] not in rx.UDELADT and p.split("/")[-1] in ("USD", "EUR")}; moenter = sorted({p.split("/")[0] for p in par})
    fra, til = date.fromisoformat(dage[0]) - timedelta(30), date.fromisoformat(dage[-1]); OMS = {}
    def lys(p, a, b): r = rx.revolut(f"/candles/{p.replace('/', '-')}", interval=1440, since=rx.ms(str(a)), until=rx.ms(str(b)) - 1); return r.get("data", r) if isinstance(r, dict) else r
    x = lys("NEAR/USD", fra, til); helt = len(x) >= (til - fra).days - 2; print("FL", len(par), "par,", len(dage), "dage, lys i ét kald:", len(x), "af", (til - fra).days, flush=True); trin = (til - fra).days if helt else max(len(x), 30)
    for p in par:
        d = {}; a = fra
        while a < til:
            for c in lys(p, a, min(a + timedelta(trin), til)): d[int(c["start"])] = float(c["volume"]) * float(c["close"]) * (1.1 if p.endswith("EUR") else 1)
            a += timedelta(trin)
        OMS[p] = d
    print("FL omsætning hentet | sek.", round(time.time() - t0), flush=True)
    for dag in dage:
        a, b = rx.ms(str(date.fromisoformat(dag) - timedelta(30))), rx.ms(dag); rang = sorted(par, key=lambda p: -sum(v for t, v in OMS[p].items() if a <= t < b)); L, kendt = [], {}
        for p in rang:
            m = p.split("/")[0]
            if m not in kendt: kendt[m] = rx.findes(m, dag)
            if kendt[m]: L.append(p)
            if len(L) == rx.ANTAL: break
        with ThreadPoolExecutor(16) as ex: V = {m: v for m, v in zip(moenter, ex.map(lambda m: udsving(m, dag), moenter)) if v is not None}
        top = {m: float(np.nanmax(v[179:1380])) for m, v in V.items()}; W = [p for p in par if top.get(p.split("/")[0], 0) >= MINDST and p not in L]
        H = {p: rx.handler(p, dag) for p in L}; H2 = {p: rx.handler(p, dag) for p in W}; H2 = {p: x for p, x in H2.items() if len(x) >= 20}; ms1 = [*dict.fromkeys(p.split("/")[0] for p in L), "EUR"]; ms2 = sorted({p.split("/")[0] for p in H2} - set(ms1))
        with ThreadPoolExecutor(3) as ex: B = {m: b for m, b in zip(ms1 + ms2, ex.map(lambda m: rx.binance(m, dag), ms1 + ms2)) if b is not None}
        pickle.dump(H, open(f"{MAPPE}/{dag}.pkl", "wb")); pickle.dump({m: B[m] for m in ms1 if m in B}, open(f"{MAPPE}/m{dag}.pkl", "wb")); pickle.dump((H2, V, {m: B[m] for m in ms2 if m in B}, par), open(f"{MAPPE}/v{dag}.pkl", "wb"))
        print("FL", dag, "handler i de 56:", sum(map(len, H.values())), "| vilde par", len(W), "med handel", len(H2), "handler", sum(map(len, H2.values())), "| INIT:", any(p.startswith("INIT/") for p in [*H, *H2]), "| sek.", round(time.time() - t0), flush=True)


if __name__ == "__main__":
    main()
