"""Runde 54, del 2: OKX' og Bybits egne meldinger om nye mønter fra deres Telegram-kanaler, og hvornår det blev kendt, at Robinhood satte mønter på. Skriver tid og de første ord."""
import re
import time
from concurrent.futures import ThreadPoolExecutor

from .hack_tid import beskeder
from .korea_hent import telegram


def soeg(k, q):
    ud, foer = {}, None
    for _ in range(40):
        b = beskeder(k, q=q, **(dict(before=foer) if foer else {})); ny = [x for x in b if x[0] not in ud]
        if not ny: break
        for i, t, x in ny: ud[i] = (t, x)
        foer = min(ud); time.sleep(.3)
    return ud


def main():
    with ThreadPoolExecutor(2) as ex:
        for k, U in zip(("OKXAnnouncements", "Bybit_Announcements"), ex.map(lambda k: telegram(k, 700), ("OKXAnnouncements", "Bybit_Announcements"))):
            print("NO", k, len(U))
            for i, (t, x) in sorted(U.items()):
                if t > 1640995200 and re.search(r"\blist|new token|spot trading", x, re.I) and not re.search(r"delist", x, re.I): print("NN", k, int(t), i, x[:140])
    for k in ("theblockbeats", "WuBlockchainEnglish", "BWEnews", "cointelegraph", "TreeNewsFeed", "news_crypto", "foresightnews", "unfolded"):
        U = soeg(k, "Robinhood"); print("NO", k, "Robinhood", len(U), flush=True)
        for i, (t, x) in sorted(U.items()):
            if re.search(r"\blist|adds?\b|added|now available|support|上线|上架|新增", x, re.I): print("NR", k, int(t), i, x[:110])


if __name__ == "__main__":
    main()
