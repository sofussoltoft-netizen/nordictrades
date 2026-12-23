"""Runde 51, del 6: Upbits egne meldinger fra deres Telegram-kanal, så langt tilbage den går. Skriver kun tid og overskrift."""
import time

from .korea_hent import telegram


def main():
    t0 = time.time(); U = telegram("upbit_news", 300); T = [v[0] for v in U.values()]
    print("UO", len(U), "beskeder fra", time.strftime("%F", time.gmtime(min(T))), "til", time.strftime("%F", time.gmtime(max(T))), "sek", round(time.time() - t0))
    for i, (t, x) in sorted(U.items()): print("UN", int(t), i, x[:170])


if __name__ == "__main__":
    main()
