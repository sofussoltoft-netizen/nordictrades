"""Runde 42, del 2: Binances meldinger om overvågningsmærke (Monitoring Tag) og fjernelse i de andre nyhedskategorier. Kun offentlige overskrifter og tidspunkter."""
import re
import time

from .nyhed_pilot import hent

if __name__ == "__main__":
    for kat in (49, 161, 48, 51, 157, 93, 128):
        ud, t0, navn = {}, time.time(), ""
        try:
            for p in range(1, 400):
                d = hent("https://www.binance.com/bapi/composite/v1/public/cms/article/list/query", type=1, catalogId=kat, pageNo=p, pageSize=50)["data"]; c = [c for c in d.get("catalogs", []) if c.get("catalogId") == kat] or d.get("catalogs", []); navn = c[0].get("catalogName") if c else navn; n = [a for x in c for a in x.get("articles", [])]
                for a in n: ud[a["id"]] = (a["releaseDate"] / 1000, a["title"])
                if len(n) < 50: break
                time.sleep(.25)
        except Exception as e: print("NQ fejl", kat, p, repr(e)[:200], flush=True)
        x = sorted(ud.values()); print("NQ kategori", kat, navn, len(x), "meldinger", *(time.strftime("%Y-%m-%d", time.gmtime(z[0])) for z in (x[:1] + x[-1:])), "| sek.", round(time.time() - t0), flush=True)
        for t, s in x:
            if re.search(r"Monitoring Tag|Vote to Delist|Cease Trading|Suspend Trading", s) and t > 1609459200: print("NV2", kat, "%.0f" % t, " ".join(s.split())[:230], flush=True)
