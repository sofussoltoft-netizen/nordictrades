"""Hvilke mønter har en future hos OKX i EU (X-Perps) og hos Kraken? Kun navne, åbningsdag, største gearing og mindste ordre."""
import time

from .fjern_boers import hent

if __name__ == "__main__":
    o = [x for x in hent("https://www.okx.com/api/v5/public/instruments?instType=FUTURES").get("data", []) if int(x.get("expTime") or 0) / 1000 - time.time() > 400 * 86400]
    for x in o: print("XP okx", x["instId"].split("-")[0], x["instId"], x.get("instCategory"), time.strftime("%Y-%m-%d", time.gmtime(int(x.get("listTime") or 0) / 1000)), x.get("lever"), x.get("minSz"), x.get("ctVal"), x.get("state"))
    k = hent("https://futures.kraken.com/derivatives/api/v3/instruments")["instruments"]
    for x in k:
        if x["symbol"].startswith("PF_"): print("XP kraken", x["symbol"][3:-3], x.get("openingDate"), x.get("tradeable"), x.get("minimumTradeSize"), max([1 / m["initialMargin"] for m in x.get("retailMarginLevels") or x.get("marginLevels") or [] if m.get("initialMargin")] or [0]), sorted(k for k in x if "argin" in k or "retail" in k.lower() or "mifir" in k.lower() or "post" in k.lower()))
