"""Hvilke futures findes på Kraken og OKX (navn og åbningsdag)."""
from datetime import datetime, timezone

from .ny_hent import kald

for t in kald("https://futures.kraken.com/derivatives/api/v3/instruments")["instruments"]:
    if t["symbol"].startswith("PF_"): print("KR", t["symbol"][3:-3], (t.get("openingDate") or "")[:10])
for t in kald("https://www.okx.com/api/v5/public/instruments?instType=FUTURES")["data"]:
    if "XPERP" in t["instId"].upper(): print("OX", t["instId"].split("-")[0], datetime.fromtimestamp(int(t["listTime"]) / 1000, timezone.utc).date())
