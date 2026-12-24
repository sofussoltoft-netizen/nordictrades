"""Runde 28: den sidste prøve. 24 tilfældige dage fra 4. september til 28. november, som ingen regel har set. De fire låste regler (uden upræcise mønter), én gang. Kun samlede tal."""
import os
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from .revx_grov import REGLER
from .revx_streng import SAG
from .revx_tabel import MAPPE, en


def main():
    dage = sorted(x[1:-4] for x in os.listdir(MAPPE) if x.startswith("v2") and os.path.exists(f"{MAPPE}/m{x[1:-4]}.pkl") and x[1:-4] in os.environ.get("DAGE", x)); t0 = time.time(); en(dage[0])
    with ProcessPoolExecutor(4) as ex: R = dict(ex.map(en, dage))
    print("TI", len(dage), "dage:", " ".join(dage), "| sek.", round(time.time() - t0), flush=True)
    for navn in REGLER:
        for K in (145., 725.):
            for s in SAG:
                a = np.array([R[d][navn, s, K, False] for d in dage]); b = np.array([R[d][navn, s, K, True] for d in dage]); print("TI %-6s %3.0f USD %-10s %+.2f%%/dag, median %+.2f, %d af %d i plus, værste %+.1f | uden INIT %+.2f (%d i plus) | 1.000 kr -> %.0f | dage: %s" % (navn, K, s, a.mean(), np.median(a), (a > 0).sum(), len(a), a.min(), b.mean(), (b > 0).sum(), 1000 * np.prod(1 + a / 100), " ".join("%+.1f" % v for v in a)), flush=True)


if __name__ == "__main__":
    main()
