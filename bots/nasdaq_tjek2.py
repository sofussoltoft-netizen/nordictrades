"""Kontrollerer hentningen i papirbotten: de seneste dage hentet på ny skal give samme tal som kurserne fra søgningen."""
from datetime import date

from . import nasdaq as N
from .billig import load
from .short_live import Api


def main():
    ny = N.hent(Api(), date(2026, 5, 20), "2026-12-18")
    ds, a = load("etf", range(2025, 2027))["QQQ"]
    gl = [(str(date.fromordinal(int(d))), x) for d, x in zip(ds, a)]
    A, B = ({d: N.dagens(D, i) for i, (d, _) in enumerate(D) if i > 91} for D in (ny, gl))
    faelles = sorted(set(A) & set(B))
    print("TJEK2 dage", len(faelles), faelles[0], faelles[-1], "største forskel", {k: max(abs(A[d][k] - B[d][k]) for d in faelles) for k in N.KOL[1:]})
    for d in faelles[-6:]:
        print("TJEK2", d, {k: A[d][k] for k in ("brutto", "handlet", "koeb", "short", "udsving")})
    print("TJEK2 saldo", {b: k[-1] for b, k in N.regnskaber([A[d] for d in faelles]).items()})


if __name__ == "__main__":
    main()
