"""Runde 52, del 2: hvornår stod det første gang i en offentlig nyhedskanal på Telegram, at en protokol var hacket? Skriver kun tid, kanal og de første ord."""
import html
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from urllib.parse import quote

from .korea_proev import side

KANALER = ("theblockbeats", "WuBlockchainEnglish", "foresightnews", "BWEnews", "unfolded_defi", "cointelegraph", "odaily_news", "news_crypto", "lookonchainchannel")
ORD = r"攻击|被盗|黑客|漏洞|盗取|异常|私钥|增发|铸造|hack|exploit|attack|drain|stolen|compromis|mint|breach|vulnerab|incident|paus|halt|phish|rug|suspicious|dns|hijack|脱锚|depeg"


def beskeder(k, **q):
    s, h = side(f"https://t.me/s/{k}" + ("?" + "&".join(f"{a}={quote(str(b))}" for a, b in q.items()) if q else "")); ud = []
    for i, b in re.findall(r'data-post="[^"/]+/(\d+)"(.*?)(?=data-post="|\Z)', h, re.S):
        t = re.search(r'datetime="([^"]+)"', b); x = re.search(r'<div class="tgme_widget_message_text[^>]*>(.*?)</div>', b, re.S)
        if t: ud.append((int(i), datetime.fromisoformat(t[1]).timestamp(), re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", x[1]))).strip() if x else ""))
    return ud


def main():
    H = [l.rstrip("\n").split("|") for l in open(os.path.join(os.path.dirname(__file__), "hack_liste.txt"))]; t0 = time.time()

    def kanal(k):
        B = beskeder(k); C = {B[-1][0]: B[-1][1]} if B else {}; ud = []
        if not C: return k, ud, 0

        def nr(t):
            """mindste nummer med tid >= t"""
            K = sorted(C); hi = min([i for i in K if C[i] >= t], default=K[-1]); lo = max([i for i in K if C[i] < t], default=1)
            for _ in range(12):
                if hi - lo <= 40: break
                m = (lo + hi) // 2; b = beskeder(k, before=m + 10); time.sleep(.15)
                if not b: lo = m; continue
                for i, x, _ in (b[0], b[-1]): C[i] = x
                if b[-1][1] >= t: hi = min(hi, b[-1][0] if b[0][1] >= t else b[-1][0]); hi = min(hi, m)
                else: lo = m
            return hi
        for d, y, navn in H:
            d = int(d); e = nr(d + 86400 * 2.5)
            for q in dict.fromkeys((navn, y)):
                if len(q) < 3: continue
                for i, t, x in beskeder(k, q=q, before=e + 1):
                    if d - 43200 <= t <= d + 86400 * 2.5 and re.search(ORD, x, re.I) and re.search(re.escape(q), x, re.I): ud.append((d, y, int(t), k, i, x[:90]))
                time.sleep(.15)
        return k, ud, len(C)
    with ThreadPoolExecutor(5) as ex:
        for k, ud, n in ex.map(kanal, KANALER):
            print("HO kanal", k, "opslag", n, "fund", len(ud), "sek", round(time.time() - t0), flush=True)
            for r in sorted(set(ud)): print("HT", *r[:5], r[5])


if __name__ == "__main__":
    main()
