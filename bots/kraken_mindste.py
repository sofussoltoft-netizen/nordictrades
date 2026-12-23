"""Kan reglen handles med 1.000 kr? Mindste ordre i dollar for hver evighedsfuture på Kraken og hvor stor sikkerhed private skal stille."""
import numpy as np

from .fjern_boers import hent


def main():
    I = [i for i in hent("https://futures.kraken.com/derivatives/api/v3/instruments")["instruments"] if i["symbol"].startswith("PF_")]; T = {t["symbol"]: t for t in hent("https://futures.kraken.com/derivatives/api/v3/tickers")["tickers"]}
    print("KMI felter", {k: v for k, v in I[0].items() if k not in ("marginLevels", "retailMarginLevels")}); print("KMI sikkerhed", str(I[0].get("retailMarginLevels") or I[0].get("marginLevels"))[:400]); R = []
    for i in I:
        t = T.get(i["symbol"]) or {}
        if not t.get("markPrice") or i.get("contractValueTradePrecision") is None: continue
        m = (i.get("retailMarginLevels") or i.get("marginLevels") or [{}])[0].get("initialMargin"); R.append((10.0 ** -i["contractValueTradePrecision"] * float(i.get("contractSize") or 1) * float(t["markPrice"]), i["symbol"], m, i.get("category"), i.get("tradeable")))
    a = np.array([r[0] for r in R]); print("KMI", len(R), "futures, mindste ordre i USD: median %.2f, 90 %% %.2f, størst %.2f, over 5 USD: %d, over 36 USD: %d" % (np.median(a), np.quantile(a, .9), a.max(), (a > 5).sum(), (a > 36).sum()))
    for r in sorted(R, reverse=True)[:25]: print("KMI", r[1], "%.2f" % r[0], r[2:])
    m = np.array([float(r[2]) for r in R if r[2]]); print("KMI startsikkerhed private: ", {float(x): int((m == x).sum()) for x in np.unique(m)})


if __name__ == "__main__":
    main()
