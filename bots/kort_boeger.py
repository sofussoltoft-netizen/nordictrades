"""Runde 42, del 5: hvad koster det i dag at sælge kort og købe tilbage på Krakens futures for 150 og 700 dollar? Ordrebøger for alle evighedsfutures, og om børsens historik over spread kan hentes. Kun samlede tal skrives ud."""
import json
import time

import numpy as np

from .fjern_boers import hent

B = "https://futures.kraken.com/derivatives/api/v3/"
MAERKET = "ACT BICO BLUR COOKIE DATA MOVR ONE STX SYN TLM WIF ZIL".split()


def pris(niv, usd):
    """snitpris for at handle usd dollar ned gennem bogen"""
    q = k = 0.
    for p, s in niv:
        d = min(s, (usd - k) / p); q += d; k += d * p
        if k >= usd - 1e-6: return k / q
    return np.nan


def main():
    T = [t for t in hent(B + "tickers")["tickers"] if t["symbol"].startswith("PF_") and t.get("bid") and t.get("ask")]; V = {t["symbol"]: float(t.get("volumeQuote") or 0) for t in T}
    s = np.array([200 * (t["ask"] - t["bid"]) / (t["ask"] + t["bid"]) for t in T]); print("KB", time.strftime("%F %H:%M", time.gmtime()), len(T), "futures, spread i %: 10/25/50/75/90 pct.", " ".join("%.3f" % x for x in np.percentile(s, [10, 25, 50, 75, 90])), flush=True); R = {}
    for t in sorted(T, key=lambda t: V[t["symbol"]]):
        o = hent(B + "orderbook?symbol=" + t["symbol"]).get("orderBook") or {}; time.sleep(.15); b, a = sorted(o.get("bids") or [], key=lambda x: -x[0]), sorted(o.get("asks") or [], key=lambda x: x[0])
        if not b or not a: continue
        m = (b[0][0] + a[0][0]) / 2; R[t["symbol"]] = [100 * (pris(a, u) - pris(b, u)) / m for u in (150, 700, 1400)]
    M = np.array(list(R.values())); v = np.array([V[k] for k in R])
    for navn, o in (("alle", v >= 0), ("under 20.000 USD i døgnet", v < 2e4), ("20.000-100.000", (v >= 2e4) & (v < 1e5)), ("100.000-1 mio.", (v >= 1e5) & (v < 1e6)), ("over 1 mio.", v >= 1e6)):
        if o.any(): print("KB tur-retur i %% uden gebyr, %-26s (%3d): 150 USD median %.2f, 75 pct. %.2f | 700 USD %.2f, %.2f | 1.400 USD %.2f, %.2f" % (navn, o.sum(), *np.nanpercentile(M[o], [50, 75], axis=0).T.ravel()), flush=True)
    for c in MAERKET:
        k = f"PF_{c}USD"
        if k in R: print("KB mærket mønt", c, "handlet i døgnet %.0f tusind USD, tur-retur 150/700/1.400 USD %.2f/%.2f/%.2f%%" % (V[k] / 1e3, *R[k]), flush=True)
    n = int(time.time())
    for sym, fra in (("PF_COOKIEUSD", n - 7200), ("PF_TRUUSD", 1776416400), ("PF_MOVRUSD", 1765162800 + 0), ("PF_XMRUSD", 1707202800)):
        for ty in ("spreads", "slippage", "liquidity", "orderbook"): print("KA", sym, ty, json.dumps(hent(f"https://futures.kraken.com/api/charts/v1/analytics/{sym}/{ty}?since={fra}&to={fra + 7200}&interval=60"))[:420], flush=True); time.sleep(.3)


if __name__ == "__main__":
    main()
