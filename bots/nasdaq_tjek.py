"""Kontrollerer, at papirbotten (nasdaq.py) giver præcis samme tal som søgekoden på alle dage siden 2016."""
import numpy as np
from datetime import date
from . import nasdaq as N
from .billig import load
from .billig3 import dag, familier, flyt, gear


def main():
    ds, a = load("etf", range(2016, 2027))["QQQ"]
    F, r, s14 = familier(a)
    g, t, low = dag(flyt(F["støjbånd, alle 128"]), r)
    D = [(str(date.fromordinal(int(d))), x) for d, x in zip(ds, a)]
    U = [N.dagens(D, i) for i in range(91, len(D))]
    i = np.arange(91, len(D))
    for navn, v, k in (("brutto", g, "brutto"), ("handlet", t, "handlet"), ("dybest", low, "dybest"), ("udsving", s14, "udsving")):
        print("TJEK", navn, "største forskel", np.abs(np.array([u[k] for u in U]) - v[i]).max(), "| dage", len(U))
    K = N.regnskaber(U)
    for b, m in N.KONTI.items():
        rr, e, *_ = gear(g, t, low, s14, m, N.LOFT, N.OMK, i)
        print("TJEK konto", b, K[b][-1][1] / N.C.START_CAPITAL, e[-1], "gearing snit", np.mean([k[2] for k in K[b]]))


if __name__ == "__main__":
    main()
