"""Prøver papirforsøgets egen hentning og regnestykke på en dag, der også ligger i cachen (DAG)."""
import os
import time
from . import fastebud as fb

dag, t0 = os.environ["DAG"], time.time()
P = fb.revolut("/configuration/pairs"); P = P.get("data", P)
par = {p: float(v["quote_step"]) for p, v in P.items() if p.split("/")[0] not in fb.UDELADT and p.split("/")[-1] in ("USD", "EUR")}
H, B = fb.hent(dag, par)
print("FB", dag, len(par), "par i alt,", len(H), "valgt,", sum(map(len, H.values())), "handler,", len(B), "mønter fra Binance | sek.", round(time.time() - t0), flush=True)
print("FB valgte:", " ".join(sorted(H)))
for r in fb.regn(dag, H, B, par, {k: v[0] for k, v in fb.KONTI.items()}):
    print("FB", r, flush=True)
print("FB sek. i alt", round(time.time() - t0))
