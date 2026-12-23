"""Skriver Binances offentlige meldinger om nye, kommende og fjernede mønter: tidspunkt og overskrift (offentlige oplysninger, ingen kurser)."""
import pickle
import re

if __name__ == "__main__":
    M = pickle.load(open("nyheddata/meldinger.pkl", "rb"))
    for k, m in (("N", "binance-nye"), ("F", "binance-fjernes")):
        for t, _, s in M.get(m, []):
            if t > 1609459200 and re.search(r"Will List|Futures Will Launch|Futures Will List|HODLer|Launchpool|Megadrop|Will Delist|Removal of|Monitoring|Seed Tag|Completes|Will Add|Opens Trading|Will Support|Alpha", s) and "bStocks" not in s: print("NV", k, "%.0f" % t, " ".join(s.split())[:230], flush=True)
