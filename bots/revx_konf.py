"""Revolut X: mindste ordre, kurstrin og status pr. par."""
import json
from collections import Counter
from .revx import get
P = get("/1.0/public/configuration/pairs", region="EEA")
P = P.get("data", P)
P = {x.get("symbol", "?"): x for x in P} if isinstance(P, list) else P
print("KONF", len(P), json.dumps(dict(list(P.items())[:2])))
print("KONF status", Counter(x.get("status") for x in P.values()))
for k in ("min_order_size_quote", "min_order_size", "quote_step"):
    print("KONF", k, Counter(str(x.get(k)) for x in P.values()).most_common(12))
for s in ("FET/EUR", "WLD/EUR", "TRX/EUR", "LTC/EUR", "ONDO/EUR", "NEAR/EUR", "INIT/USD", "RARE/USD", "KAT/USD", "SKY/USD", "APT/USD", "BTC/EUR"):
    print("KONF", s, json.dumps(P.get(s)))
try:
    C = get("/1.0/public/configuration/currencies", region="EEA")
    C = C.get("data", C)
    print("KONF valutaer", len(C), json.dumps(dict(list(C.items())[:2]) if isinstance(C, dict) else C[:2]))
except Exception as e:
    print("KONF valutaer", repr(e)[:200])
