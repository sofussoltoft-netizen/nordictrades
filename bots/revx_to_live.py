"""Runde 16, del 3: samme mønt i dollar og euro, prøvet live. Hver gang prislisten viser en gevinst to gange i træk, slås begge ordrebøger op: ligger buddene der virkelig, og hvor mange penge er der i dem?
Et beløb, vi har taget én gang på papir, regnes for brugt, så det samme bud ikke tælles igen."""
import os
import time
from collections import Counter

import numpy as np
from . import revolutx as rx, revolutx_live as lv

GEB, MIN = .0009, float(os.environ.get("MIN", "35"))
UDELADT = {"USDC", "USDT", "EURC", "PAXG", "XAUT", "DAI", "USDS", "PYUSD", "RLUSD", "USDG"}


def bog(par):
    r = rx.revolut(f"/order-book/{par.replace('/', '-')}", version="2.0", limit=10)["data"]
    f = lambda L: [(float(x["price"]), float(x["quantity"])) for x in L]
    return sorted(f(r["asks"])), sorted(f(r["bids"]), reverse=True)


def match(asks, bids, fa, fb, brugt, a, b):
    """Køb i den ene bog og sælg i den anden, så længe det giver gevinst efter gebyr. Giver [(antal, købspris, salgspris)] i dollar og noterer, hvad der er brugt."""
    ud, i, k = [], 0, 0
    A = [[p, q - brugt.get((a, "a", p), 0.)] for p, q in asks]; B = [[p, q - brugt.get((b, "b", p), 0.)] for p, q in bids]
    while i < len(A) and k < len(B):
        if A[i][1] * A[i][0] < .01: i += 1; continue
        if B[k][1] * B[k][0] < .01: k += 1; continue
        if B[k][0] * fb * (1 - GEB) <= A[i][0] * fa * (1 + GEB): break
        q = min(A[i][1], B[k][1]); A[i][1] -= q; B[k][1] -= q; ud.append((q, A[i][0] * fa, B[k][0] * fb))
        brugt[(a, "a", A[i][0])] = brugt.get((a, "a", A[i][0]), 0.) + q; brugt[(b, "b", B[k][0])] = brugt.get((b, "b", B[k][0]), 0.) + q
    return ud


def main():
    t0, slut = time.time(), time.time() + 60 * MIN; foer, vent, brugt = {}, {}, {}; R, n, tom = [], 0, Counter(); alder = []
    while time.time() < slut:
        try:
            t, B = lv.bud(); n += 1
            fx = np.median([sum(B[f"{c}/USD"]) / sum(B[f"{c}/EUR"]) for c in ("BTC", "ETH", "SOL", "XRP")]); nu = {}
            for p in B:
                c, v = p.split("/")
                if v != "EUR" or c in UDELADT or c + "/USD" not in B: continue
                (be, ae), (bu, au) = B[p], B[c + "/USD"]
                for d, k, s in (("euro", ae * fx, bu), ("dollar", au, be * fx)):
                    g = s * (1 - GEB) / (k * (1 + GEB)) - 1 if k > 0 and s > 0 else -1
                    if g > 0: nu[(c, d)] = g
            for (c, d), g in sorted(nu.items(), key=lambda x: -x[1]):
                if (c, d) not in foer or vent.get((c, d), 0) > t or time.time() - t > 6: continue
                a, b = (c + "/EUR", c + "/USD") if d == "euro" else (c + "/USD", c + "/EUR"); fa, fb = (fx, 1.) if d == "euro" else (1., fx)
                asks = bog(a)[0]; t1 = time.time(); bids = bog(b)[1]; t2 = time.time()
                ny = B[a][1], B[b][0]
                m = match(asks, bids, fa, fb, brugt, a, b); usd = sum(q * k for q, k, _ in m); gev = sum(q * (s * (1 - GEB) - k * (1 + GEB)) for q, k, s in m)
                R.append((t - t0, c, d, g, asks[0][0] / ny[0] - 1 if asks else np.nan, bids[0][0] / ny[1] - 1 if bids else np.nan, asks[0][0] * asks[0][1] * fa if asks else 0, bids[0][0] * bids[0][1] * fb if bids else 0, usd, gev, t2 - t))
                tom[(c, d)] = 0 if m else tom[(c, d)] + 1; vent[(c, d)] = time.time() + (3 if m else min(120, 5 * 2 ** tom[(c, d)]))
            foer = nu
        except (RuntimeError, OSError, KeyError, ValueError, ZeroDivisionError) as e:
            print("TL fejl", repr(e)[:200], flush=True); foer = {}
    T = (time.time() - t0) / 3600; A = np.array([r[3:] for r in R], float)
    print("TL %.2f timer, %d billeder, %d opslag, heraf %d med gevinst i bøgerne | listens salgsbud passer i %.0f%%, købsbud i %.0f%%" % (T, n, len(R), (A[:, 6] > 0).sum() if len(A) else 0, 100 * (np.abs(A[:, 1]) < 1e-5).mean() if len(A) else 0, 100 * (np.abs(A[:, 2]) < 1e-5).mean() if len(A) else 0), flush=True)
    if len(A):
        m = A[A[:, 6] > 0]
        print("TL beløb i bedste salgsbud: 10/25/50/75/90%%: %s | i bedste købsbud: %s" % tuple(" ".join("%.0f" % x for x in np.percentile(A[:, i], (10, 25, 50, 75, 90))) for i in (3, 4)))
        if len(m):
            print("TL pr. handel: beløb 10/25/50/75/90%%: %s | netto %s | i alt %.0f USD handlet, %.2f USD gevinst (%.2f i timen)" % (" ".join("%.0f" % x for x in np.percentile(m[:, 5 + 0], (10, 25, 50, 75, 90))), " ".join("%+.3f%%" % (100 * x) for x in np.percentile(m[:, 6] / m[:, 5], (10, 25, 50, 75, 90))), m[:, 5].sum(), m[:, 6].sum(), m[:, 6].sum() / T))
            for loft in (36, 72, 181, 362):
                f = np.minimum(1, loft / m[:, 5]); print("TL med højst %d USD pr. handel: gevinst %.2f USD i timen, omsat %.0f USD i timen" % (loft, (f * m[:, 6]).sum() / T, (f * m[:, 5]).sum() / T))
    for r in R[:400]:
        print("TL %6.0f s %-6s køb i %-6s liste %+.3f%% | bog mod liste: salg %+.3f%%, køb %+.3f%% | beløb %7.0f / %7.0f | handlet %7.1f USD, gevinst %+.4f USD (%+.3f%%) | %.1f s" % (r[0], r[1], r[2], 100 * r[3], 100 * r[4], 100 * r[5], r[6], r[7], r[8], r[9], 100 * r[9] / r[8] if r[8] else 0, r[10]))


if __name__ == "__main__":
    main()
