"""Runde 42: hvilke børsers meldinger om nye mønter kan hentes med klokkeslæt? Skriver kun antal, tidsrum og eksempler (mønt + tidspunkt). Gemmer listen i nyheddata/meldinger.pkl."""
import json
import os
import pickle
import re
import time
import urllib.parse
import urllib.request
from datetime import datetime

UA = {"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/130.0 Safari/537.36", "Accept": "application/json", "Accept-Language": "ko-KR,ko;q=0.9,en;q=0.8"}


def hent(u, **q):
    if q: u += "?" + urllib.parse.urlencode(q)
    for k in range(4):
        try:
            with urllib.request.urlopen(urllib.request.Request(u, headers=UA), timeout=30) as r: return json.loads(r.read())
        except urllib.error.HTTPError as e:
            if e.code in (429, 500, 502, 503) and k < 3: time.sleep(5 + 10 * k); continue
            raise RuntimeError(f"{e.code} {e.read()[:150]!r}")
        except OSError:
            if k == 3: raise
            time.sleep(3)


def iso(s): return datetime.fromisoformat(s.replace("Z", "+00:00")).timestamp()


def upbit():
    ud = {}
    for vaert in ("https://api-manager.upbit.com", "https://sg-api-manager.upbit.com"):
        try:
            for p in range(1, 400):
                d = hent(vaert + "/api/v1/announcements", os="web", page=p, per_page=20, category="trade")["data"]; n = d.get("notices") or []
                for x in n: ud[x["id"]] = (iso(x.get("first_listed_at") or x["listed_at"]), iso(x["listed_at"]), x["title"])
                if not n or p >= d.get("total_pages", 0): break
                time.sleep(.25)
            if ud: print("NP upbit vært", vaert, "sider", p, flush=True); break
        except Exception as e: print("NP upbit fejl", vaert, repr(e)[:250], flush=True)
    return [*ud.values()]


def bithumb():
    ud = {}
    for p in range(1, 400):
        n = hent("https://api.bithumb.com/v1/notices", page=p, count=20)
        n = n if isinstance(n, list) else n.get("data", [])
        ny = [x for x in n if x["pc_url"] not in ud]
        for x in ny: t = datetime.fromisoformat(x["published_at"]).timestamp() - 9 * 3600; ud[x["pc_url"]] = (t, t, " ".join(map(str, x.get("categories", []))) + " | " + x["title"])
        if not ny: break
        time.sleep(.15)
    return [*ud.values()]


def binance(kat):
    ud = {}
    for p in range(1, 200):
        d = hent("https://www.binance.com/bapi/composite/v1/public/cms/article/list/query", type=1, catalogId=kat, pageNo=p, pageSize=50)["data"]; n = [a for c in d.get("catalogs", []) for a in c.get("articles", [])]
        for a in n: ud[a["id"]] = (a["releaseDate"] / 1000,) * 2 + (a["title"],)
        if len(n) < 50: break
        time.sleep(.3)
    return [*ud.values()]


def okx(typ):
    ud = []
    for p in range(1, 200):
        d = hent("https://www.okx.com/api/v5/support/announcements", annType=typ, page=p)["data"]; n = d[0]["details"] if d else []; ud += [(int(a["pTime"]) / 1000,) * 2 + (a["title"],) for a in n]
        if not n or p >= int(d[0].get("totalPage", 0)): break
        time.sleep(.45)
    return ud


def kucoin(typ):
    ud = []
    for p in range(1, 200):
        d = hent("https://api.kucoin.com/api/v3/announcements", annType=typ, lang="en_US", pageSize=50, currentPage=p)["data"]; ud += [(a["cTime"] / 1000,) * 2 + (a["annTitle"],) for a in d["items"]]
        if p >= d["totalPage"]: break
        time.sleep(.2)
    return ud


KILDER = {"upbit": upbit, "bithumb": bithumb, "binance-nye": lambda: binance(48), "binance-fjernes": lambda: binance(161), "okx-nye": lambda: okx("announcements-new-listings"), "okx-fjernes": lambda: okx("announcements-delistings"), "kucoin-nye": lambda: kucoin("new-listings"), "kucoin-fjernes": lambda: kucoin("delistings")}

if __name__ == "__main__":
    os.makedirs("nyheddata", exist_ok=True); ud = {}
    for k, f in KILDER.items():
        t0 = time.time()
        try: ud[k] = sorted(f())
        except Exception as e: print("NP fejl", k, repr(e)[:300], flush=True); continue
        x = ud[k]; d = lambda t: time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime(t))
        print("NP", k, len(x), "meldinger fra", d(x[0][0]) if x else "-", "til", d(x[-1][0]) if x else "-", "| sekunder forskellige fra 0:", sum(int(a[0]) % 60 > 0 for a in x), "| sek.", round(time.time() - t0), flush=True)
        for a in x[-6:]: print("NP    ", d(a[0]), a[2][:110], flush=True)
    pickle.dump(ud, open("nyheddata/meldinger.pkl", "wb"))
