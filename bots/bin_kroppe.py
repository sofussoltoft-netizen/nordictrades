"""Runde 55: Binances meldinger, hvor mønterne kun står i selve teksten: fjernede handelspar (spot og lån), ændrede gearingsgrænser og sikkerhedssatser, møntbytte og nye navne.
Skriver tid, slags, overskrift og de par eller mønter, teksten nævner (offentlige oplysninger)."""
import html
import json
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor

from .fjern_boers import hent

L = "https://www.binance.com/bapi/composite/v1/public/cms/article/list/query?type=1&catalogId={}&pageNo={}&pageSize=50"
D = "https://www.binance.com/bapi/composite/v1/public/cms/article/detail/query?articleCode={}"
SLAGS = (("par fjernes", r"Notice of Removal of (Spot )?Trading Pairs"), ("lånepar fjernes", r"Notice of Removal of (Isolated )?Margin|Margin.* Will Delist|Margin (And|and) Loans? Will Delist"), ("gearing ændres", r"Leverage (&|and) Margin Tier|Margin Tiers|Tick Size.*Leverage"),
         ("sikkerhed ændres", r"Collateral (Ratio|Haircut)|Haircut|Collateral Value"), ("bytte/nyt navn", r"Token Swap|Rebrand|Redenominat|Migration|Contract Swap|Contract Upgrade|Plan.*Swap|Token Merge"), ("rente ændres", r"Funding (Rate|Interval|Fee)|Settlement Frequency|Capped"), ("indeks ændres", r"Index Price|Price Index"), ("afstemning", r"Vote to (List|Delist)"))


def side(k, p):
    d = hent(L.format(k, p)); c = ((d.get("data") or {}).get("catalogs") or [{}])[0]
    return [(x["code"], x["title"], x["releaseDate"] // 1000) for x in c.get("articles") or []], c.get("total", 0)


def tekst(x):
    ud = []
    def ned(n):
        if isinstance(n, dict):
            if n.get("node") == "text" or "text" in n: ud.append(str(n.get("text", "")))
            [ned(v) for v in n.get("child", []) or []]
            if n.get("tag") in ("p", "li", "td", "tr", "h2", "h3", "h4", "br"): ud.append("\n")
        elif isinstance(n, list): [ned(v) for v in n]
    try: ned(json.loads(x))
    except (TypeError, ValueError): return html.unescape(re.sub(r"<[^>]+>", " ", x or ""))
    return html.unescape("".join(ud))


def en(q):
    kode, titel, t, s = q
    b = tekst(((hent(D.format(kode)).get("data") or {}).get("body"))); f = re.split(r"\n\s*(?:Please (?:Note|note)|Note:|Notes:|Guidelines|For More|Details of|Risk Warning|Disclaimer|Thank you)", b)[0]
    par = list(dict.fromkeys(re.findall(r"\b([A-Z0-9]{2,12})\s?/\s?(USDT|USDC|FDUSD|BTC|ETH|BNB|TRY|EUR|BUSD|TUSD|USD1|BRL|JPY|U|AUD|GBP|DAI|XRP|DOGE)\b", f))); fut = list(dict.fromkeys(re.findall(r"\b([A-Z0-9]{2,14})(?:USDT|USDC|BUSD)\b", f)))
    return t, s, titel, par, fut, re.sub(r"\s+", " ", f)[:0], len(b)


def main():
    t0 = time.time(); A = {}
    for k in [int(x) for x in os.environ.get("KAT", "161,49,157,48").split(",")]:
        s1, tot = side(k, 1); print("KRO katalog", k, "i alt", tot, flush=True)
        with ThreadPoolExecutor(3) as ex:
            for nr, (v, _) in enumerate(ex.map(lambda p: side(k, p), range(1, min(tot // 50 + 2, int(os.environ.get("SIDER", "130")))))):
                if nr % 10 == 0: print("KRO side", k, nr, len(v), "sek", round(time.time() - t0), flush=True)
                for c, ti, t in v:
                    for s, r in SLAGS:
                        if re.search(r, ti, re.I): A[c] = (c, ti, t, s); break
        print("KRO", k, "fundet", len(A), "sek", round(time.time() - t0), flush=True)
    n = 0; kun = os.environ.get("KUN"); A = {c: v for c, v in A.items() if not kun or re.search(kun, v[1])}
    for c, ti, t, s in sorted(A.values(), key=lambda q: q[2]): print("KRT", t, s.replace(" ", "_"), "|", ti[:170], flush=True)
    H = [v for v in A.values() if not re.search(r"[A-Z0-9]{2,}(USDT|USDC|BUSD)\b|\([A-Z0-9]{2,10}\)", v[1])]; print("KRO henter", len(H), "tekster af", len(A), flush=True)
    for v in sorted(H, key=lambda q: -q[2]):                 # Binance lukker for flere end ca. 200 på kort tid, så roligt
        if time.time() - t0 > float(os.environ.get("MAKS", "400")): break
        t, s, ti, par, fut, f, l = en(v); n += 1; time.sleep(float(os.environ.get("PAUSE", ".6")))
        print("KRP", t, s.replace(" ", "_"), "|", ti[:150], "|", " ".join("/".join(p) for p in par[:80]), "|", " ".join(fut[:120]), "|", l, flush=True)
    print("KRO færdig", n, "sek", round(time.time() - t0))


if __name__ == "__main__":
    main()
