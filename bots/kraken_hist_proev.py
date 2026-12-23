"""Findes hver enkelt handel (og ordre) på Krakens futures bagud, med millisekunder? Kun form og antal, ingen kurser."""
import json
import time
import urllib.error
import urllib.request

G = "https://futures.kraken.com/api/history/v3/market/"


def hent(u):
    t = time.time()
    try:
        with urllib.request.urlopen(urllib.request.Request(u, headers={"User-Agent": "Mozilla/5.0"}), timeout=30) as r: return r.status, json.load(r), dict(r.headers), time.time() - t
    except urllib.error.HTTPError as e: return e.code, e.read()[:300].decode("utf8", "replace"), dict(e.headers), time.time() - t
    except Exception as e: return 0, repr(e)[:300], {}, time.time() - t


def form(x, d=0):
    if isinstance(x, dict): return "{" + ", ".join(f"{k}: {form(v, d + 1)}" for k, v in x.items()) + "}"
    if isinstance(x, list): return f"[{len(x)} x {form(x[0], d + 1) if x else ''}]"
    return type(x).__name__ if not isinstance(x, (str, bool)) else (repr(x)[:24] if isinstance(x, bool) or not any(c.isdigit() for c in x) else "str med tal")


def main():
    t1 = 1772323200000                                             # 2026-03-01 00:00 UTC
    for hvad in ("executions", "orders", "price"):
        for m in ("PF_COOKIEUSD", "PF_XBTUSD"):
            for ekstra in ("", "&count=1000", "&count=5000"):
                s, d, h, sek = hent(f"{G}{m}/{hvad}?since={t1}&before={t1 + 86400000}&sort=asc{ekstra}")
                if s != 200: print("PH", hvad, m, ekstra, s, str(d)[:200]); continue
                e = d.get("elements") or []
                print("PH", hvad, m, ekstra or "-", "antal", len(e), "len", d.get("len"), "sek %.1f" % sek, "fra/til (min efter midnat)", [round((x["timestamp"] - t1) / 60000, 2) for x in (e[:1] + e[-1:])], "token", bool(d.get("continuationToken")), {k: v for k, v in h.items() if "limit" in k.lower() or "rate" in k.lower() or "token" in k.lower()}, flush=True)
                if not ekstra and e: print("PH form", form(e[0])[:1500], flush=True); print("PH slags", {k: sum(k in x["event"] for x in e) for k in {q for x in e for q in x["event"]}})
                time.sleep(.5)
    for t in ("2024-01-05", "2024-09-05", "2025-06-05"):
        import calendar; a = calendar.timegm(time.strptime(t, "%Y-%m-%d")) * 1000
        s, d, h, sek = hent(f"{G}PF_XBTUSD/executions?since={a}&before={a + 3600000}&sort=asc"); print("PH gammel", t, s, len(d.get("elements") or []) if isinstance(d, dict) else str(d)[:200], "sek %.1f" % sek)
    # sidemåling: hvor hurtigt går 5 sider?
    for hvad in ("executions", "orders"):
        t0 = time.time(); tok = ""; n = 0; sider = 0; sidst = t1
        while sider < 6:
            s, d, h, sek = hent(f"{G}PF_COOKIEUSD/{hvad}?since={t1}&before={t1 + 86400000}&sort=asc" + (f"&continuationToken={tok}" if tok else ""))
            if s != 200: print("PH side", hvad, s, str(d)[:200]); break
            e = d["elements"]; n += len(e); sider += 1; sidst = e[-1]["timestamp"] if e else sidst; tok = d.get("continuationToken")
            if not tok: break
        print("PH sider", hvad, sider, "elementer", n, "nået til minut", round((sidst - t1) / 60000, 1), "sek %.1f" % (time.time() - t0), "mere", bool(tok), flush=True)
    print("PH færdig")


if __name__ == "__main__":
    main()
