"""Prøver, hvordan dagskurser og symboler skal skrives i Revolut X' åbne API."""
from .revx import get


def main():
    for s in ("SOL-USD", "ONDO-USD", "SOL/USD"):
        for i in (1440, 60):
            try:
                d = get(f"/1.0/public/candles/{s}", interval=i, since=1760486400000, until=1797724800000 if i == 1440 else 1760572800000, region="EEA")
                x = d.get("data", d)
                print("PROVE", s, i, len(x), x[0], x[-1], [k for k in d if k != "data"])
            except Exception as e:
                print("PROVE", s, i, repr(e)[:300])
    for s in ("ONDO/USD", "ONDO-USD"):
        try:
            r = get("/1.0/public/trades/all", region="EEA", symbol=s, start_date=1766188800000, end_date=1766275199999, limit=100)
            print("PROVE handler", s, len(r.get("data", [])), r.get("metadata"))
        except Exception as e:
            print("PROVE handler", s, repr(e)[:300])


if __name__ == "__main__":
    main()
