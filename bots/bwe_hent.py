"""Runde 53: noteringer på Coinbase, Robinhood og andre store børser og hack-nyheder med tid på sekundet fra to offentlige nyhedskanaler på Telegram. Skriver kun tid og de første ord."""
import os
import re
import time

from .korea_hent import telegram

MIN = r"coinbase|robinhood|upbit|bithumb|kraken|roadmap|list(ed|ing|s)?\b|hack|exploit|attack|drain|stolen|compromis|delist"


def main():
    for k in os.environ.get("KANAL", "BWEnews").split(","):
        t0 = time.time(); U = telegram(k, int(os.environ.get("MAKS", "900"))); T = [v[0] for v in U.values()]
        print("BO", k, len(U), "beskeder fra", time.strftime("%F", time.gmtime(min(T))), "til", time.strftime("%F", time.gmtime(max(T))), "sek", round(time.time() - t0), flush=True)
        for i, (t, x) in sorted(U.items()):
            if re.search(MIN, x, re.I): print("BN", k, int(t), i, x[:150])


if __name__ == "__main__":
    main()
