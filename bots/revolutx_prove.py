"""Papirforsøgets egen kode (bots/revolutx.py fra main) på dage, ingen regel er valgt eller tjekket på. DAGE=dag,dag,... Hver dag starter med friske konti.
Dagskurserne til valg af par hentes én gang for alle dagene. Rådata gemmes kun i Actions' interne cache."""
import os
import pickle
import time

from . import revolutx as rx

DAGE = os.environ["DAGE"].split(",")
STEN = {}


def dagskurser(par):
    fra, til = str(rx.date.fromisoformat(min(DAGE)) - rx.timedelta(days=rx.HANDLET_I)), rx.ms(max(DAGE)) - 1
    r = rx.revolut(f"/candles/{par.replace('/', '-')}", interval=1440, since=rx.ms(fra), until=til)
    r = r.get("data", r) if isinstance(r, dict) else r
    return {int(x["start"]): float(x["volume"]) * float(x["close"]) for x in r}


def omsaetning(par, dag):
    """Samme regnestykke som i papirforsøget, men på de gemte dagskurser."""
    fra = rx.ms(str(rx.date.fromisoformat(dag) - rx.timedelta(days=rx.HANDLET_I)))
    return sum(v for t, v in STEN[par].items() if fra <= t < rx.ms(dag)) / rx.HANDLET_I * (1.1 if par.endswith("EUR") else 1)


def main():
    t0 = time.time(); os.makedirs("revxdata", exist_ok=True)
    P = rx.revolut("/configuration/pairs"); P = P.get("data", P)
    par = {p: float(v["quote_step"]) for p, v in P.items() if p.split("/")[0] not in rx.UDELADT and p.split("/")[-1] in ("USD", "EUR")}
    for p in par:
        STEN[p] = dagskurser(p)
    rx.omsaetning = omsaetning
    print("PV", len(par), "par, sek.", round(time.time() - t0), flush=True)
    for dag in DAGE:
        if not rx.findes("BTC", dag):
            print("PV", dag, "mangler hos Binance", flush=True); continue
        H, B = rx.hent(dag, par)
        pickle.dump(H, open(f"revxdata/{dag}.pkl", "wb")); pickle.dump(B, open(f"revxdata/m{dag}.pkl", "wb"))
        R = rx.regn(dag, H, B, par, dict(rx.SALDO))
        print("PV", dag, len(H), "par", sum(map(len, H.values())), "handler |", " ".join("%s %+.2f (%d, %.1fx)" % (r["konto"], 100 * r["afkast"], r["handler"], r["omsat"] / rx.SALDO[r["konto"]]) for r in R), "| sek.", round(time.time() - t0), flush=True)
    pickle.dump(par, open("revxdata/kurstrin.pkl", "wb"))


if __name__ == "__main__":
    main()
