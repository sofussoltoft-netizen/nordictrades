"""Runde 55c: Binances meldinger om lavere sikkerhedssats ("Collateral Ratio") for mange mønter på én gang. Skriver mønt, sats før og efter (offentlige oplysninger)."""
import re
import time

from .bin_kroppe import D, side, tekst
from .fjern_boers import hent


def main():
    t0 = time.time(); A = {}
    for p in range(1, 93):
        for c, ti, t in side(49, p)[0]:
            if re.search(r"Collateral (Ratio|Haircut|Value)|Portfolio Margin", ti): A[c] = (t, ti)
        if time.time() - t0 > 60: break
    print("KS2 fundet", len(A), "sek", round(time.time() - t0), flush=True)
    for c, (t, ti) in sorted(A.items(), key=lambda q: -q[1][0]):
        if time.time() - t0 > 240: break
        b = tekst((hent(D.format(c)).get("data") or {}).get("body")); r = re.findall(r"\b([A-Z0-9]{2,12})\s*\n[\s\n]*(\d+(?:\.\d+)?)\s*%[\s\n]*(\d+(?:\.\d+)?)\s*%", b); time.sleep(.8)
        print("KSR", t, "|", ti[:130], "|", " ".join("%s:%s>%s" % x for x in r), "|", len(b), flush=True)
        if not r and len(b) and time.time() - t0 < 90: print("KS2 form", re.sub(r"\s*\n\s*", " / ", b)[600:1300], flush=True)


if __name__ == "__main__":
    main()
