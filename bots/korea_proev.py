"""Runde 50: kan de koreanske børsers advarsler (Upbit, Bithumb, Coinone) hentes bagud med klokkeslæt? Kun form, titler og tidspunkter."""
import re
import time
import urllib.error
import urllib.request

UA = {"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/130.0 Safari/537.36", "Accept-Language": "ko-KR,ko;q=0.9,en;q=0.8"}


def side(u):
    try:
        with urllib.request.urlopen(urllib.request.Request(u, headers=UA), timeout=30) as r: return r.status, r.read().decode("utf8", "replace")
    except urllib.error.HTTPError as e: return e.code, e.read()[:200].decode("utf8", "replace")
    except Exception as e: return 0, repr(e)[:200]


def main():
    for p in (1, 16, 40, 60, 72, 80, 120):
        s, h = side(f"https://bloomingbit.io/reporters/exchange-announcement-bot?page={p}"); L = re.findall(r"/feed/news/(\d+)", h); L = list(dict.fromkeys(L)); print("KP side", p, s, len(h), "artikler", len(L), L[:2], L[-2:], flush=True)
        if p == 16 and L:
            i = h.find(L[0]); print("KP omkring første:", re.sub(r"\s+", " ", h[max(0, i - 300):i + 900])[:1200]); j = [m.start() for m in re.finditer(L[0], h)]; print("KP forekomster", len(j), "| sidste:", re.sub(r"\s+", " ", h[max(0, j[-1] - 500):j[-1] + 700])[:1200])
        time.sleep(.5)
    s, h = side("https://bloomingbit.io/feed/news/103239"); print("KP artikel", s, len(h), "tider:", sorted(set(re.findall(r'"?(?:datePublished|dateModified|publishedAt|createdAt|created_at|published_time|regDate|publishAt|updatedAt)"?[^0-9]{1,25}([0-9T:\-\.Z+ ]{10,32})', h)))[:12], "| iso", sorted(set(re.findall(r"20\d\d-\d\d-\d\dT\d\d:\d\d:\d\d[^\"\\<]{0,8}", h)))[:12], flush=True)
    for m in re.finditer(r"article:published_time|datePublished", h): print("KP", re.sub(r"\s+", " ", h[m.start() - 60:m.start() + 140]))
    for k in ("upbit_korea", "upbitkorea", "upbit_official", "upbit_kr", "official_upbit", "bithumb_official", "BithumbOfficial", "binance_announcements", "Bybit_Announcements", "OKXAnnouncements"):
        s, h = side(f"https://t.me/s/{k}"); t = re.findall(r'datetime="([^"]+)"', h); x = re.sub(r"<[^>]+>", " ", (re.findall(r'<div class="tgme_widget_message_text[^>]*>(.*?)</div>', h, re.S) or [""])[-1]); print("KP telegram", k, s, len(h), "beskeder", len(t), t[:1], t[-1:], "|", re.sub(r"\s+", " ", x)[:160], flush=True); time.sleep(.3)
    s, h = side("https://www.aicoin.com/en/news-flash/2732182"); print("KP aicoin", s, len(h), sorted(set(re.findall(r'"?(?:createtime|createTime|publishTime|datePublished|time)"?\s*[:=]\s*"?([0-9T:\-\. Z+]{10,30})', h)))[:10])


if __name__ == "__main__":
    main()
