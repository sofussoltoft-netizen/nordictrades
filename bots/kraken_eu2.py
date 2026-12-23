"""Hvor stor sikkerhed skal en privat kunde i EU stille for hver af Krakens futures (første trin), og hvad gælder for de mønter, de to regler har handlet?"""
import os
import pickle
from collections import defaultdict

from .fjern_boers import hent


def main():
    I = {i["symbol"][3:-3].replace("XBT", "BTC"): i for i in hent("https://futures.kraken.com/derivatives/api/v3/instruments")["instruments"] if i["symbol"].startswith("PF_")}; M = {}
    for n, i in I.items():
        s = (i.get("marginSchedules") or {}).get("europa_crypto") or (i.get("marginSchedules") or {}).get("europa")
        if s: M[n] = s["retail"][0]["initialMargin"]
    g = defaultdict(list); [g[v].append(k) for k, v in M.items()]
    for v in sorted(g): print("KEV startsikkerhed %.0f %% (højst %.1fx): %d |" % (100 * v, 1 / v, len(g[v])), " ".join(sorted(g[v])))
    U = set()
    for f in ("nyheddata/kort_bog.pkl", "nyheddata/korea_bog.pkl"):
        if os.path.exists(f): m = {x[1] for x in pickle.load(open(f, "rb"))}; U |= m; print("KEV", f, len(m), "mønter; på listen nu", len(m & set(I)), "| åbne i EU", len(m & set(M)), "| findes ikke mere:", " ".join(sorted(m - set(I))))
    d = [M[m] for m in U & set(M)]; print("KEV mønter i de to regler, der kan handles med 2x:", sum(x <= .5 for x in d), "af", len(d), "| med 1x:", sum(x <= 1 for x in d))


if __name__ == "__main__":
    main()
