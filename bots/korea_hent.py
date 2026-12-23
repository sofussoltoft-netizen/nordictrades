"""Runde 50: de koreanske børsers meldinger (Upbit, Bithumb, Coinone) fra Bloomingbits offentlige liste, og andre børsers meldinger om fjernelser fra deres egne Telegram-kanaler. Skriver kun tidspunkt, børs og overskrift."""
import html
import re
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime

from .korea_proev import side

KANALER = ("Bybit_Announcements", "OKXAnnouncements", "Bitget_Announcements", "Kucoin_News", "gateio_announcements", "MEXC_Announcements", "HTX_announcements")


def liste(p):
    for k in range(4):
        s, h = side(f"https://bloomingbit.io/reporters/exchange-announcement-bot?page={p}")
        if s == 200: break
        time.sleep(3 + 5 * k)
    return re.findall(r'"@id": ?"https://bloomingbit\.io/news/(\d+)",\s*"headline": ?"((?:[^"\\]|\\.)*)",\s*"url": ?"[^"]*",\s*"datePublished": ?"([^"]+)"', h)


def telegram(k, maks=400):
    """alle beskeder, nyeste først: (tid, første linje)"""
    ud, foer = {}, None
    for _ in range(maks):
        s, h = side(f"https://t.me/s/{k}" + (f"?before={foer}" if foer else "")); B = re.findall(r'data-post="[^"/]+/(\d+)"(.*?)(?=data-post="|\Z)', h, re.S); ny = 0
        for i, b in B:
            t = re.search(r'datetime="([^"]+)"', b); x = re.search(r'<div class="tgme_widget_message_text[^>]*>(.*?)</div>', b, re.S)
            if t and int(i) not in ud: ud[int(i)] = (datetime.fromisoformat(t[1]).timestamp(), re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", x[1]))).strip()[:300] if x else ""); ny += 1
        if not ny or not B: break
        foer = min(ud)
        if foer <= 1: break
        time.sleep(.25)
    return ud


def main():
    t0 = time.time()
    with ThreadPoolExecutor(3) as ex: L = [x for q in ex.map(liste, range(1, 74)) for x in q]
    U = {i: (datetime.fromisoformat(d).timestamp(), t) for i, t, d in L}; print("KO meldinger", len(U), "fra", time.strftime("%F", time.gmtime(min(v[0] for v in U.values()))), "sek", round(time.time() - t0), flush=True)
    for i, (t, x) in sorted(U.items(), key=lambda q: q[1][0]):
        if re.search("유의|거래지원 종료|촉구|주의|상장폐지|상장 폐지|종료", x): print("KE", int(t), i, x[:120])
    def en(k):
        try: return k, telegram(k)
        except Exception as e: return k, repr(e)[:200]
    with ThreadPoolExecutor(4) as ex:
        for k, ud in ex.map(en, KANALER):
            if isinstance(ud, str) or not ud: print("KO telegram", k, ud or "intet"); continue
            print("KO telegram", k, len(ud), "beskeder fra", time.strftime("%F", time.gmtime(min(v[0] for v in ud.values()))), "sek", round(time.time() - t0), flush=True)
            for i, (t, x) in sorted(ud.items()):
                if re.search(r"delist|special treatment|\bST\b|trading suspension|remov(e|al)", x, re.I): print("KD", k, int(t), i, x[:220])


if __name__ == "__main__":
    main()
