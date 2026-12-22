"""Runde 40: henter minutkurser for alle aktive kontrakter på One Trading, så langt tilbage de findes, og Binances minutkurser (spot, USDT) for de samme mønter. Gemmes kun i Actions' interne cache (onexdata)."""
import csv
import io
import os
import pickle
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone

import numpy as np
from .onex_pilot import OT, f, hent

MAPPE = "onexdata"; VISION = "https://data.binance.vision/data/spot"


def iso(t): return datetime.fromtimestamp(t, timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def ot(n):
    """Alle minutter: (minut siden 1970, åbn, høj, lav, luk, volumen), nyeste først hentet, sorteret til sidst."""
    ud, til, tomme = {}, int(time.time()) // 60 * 60, 0
    while tomme < 3 and til > 1735689600:
        try: c = hent(f"{OT}/candlesticks/{n}", unit="MINUTES", period=1, countBack=5000, to=iso(til), **{"from": iso(til - 300000)})
        except RuntimeError as e: print("OH fejl", n, str(e)[:200], flush=True); break
        L = [z for z in (c.get("candlesticks") if isinstance(c, dict) else c) or [] if isinstance(z, dict)]; t = [int(datetime.fromisoformat(z["start_time"].replace("Z", "+00:00")).timestamp()) // 60 for z in L]
        for m, z in zip(t, L): ud[m] = (m, f(z["open"]), f(z["high"]), f(z["low"]), f(z["close"]), f(z["volume"]))
        ny = min(t) * 60 if t else til - 300000; tomme = 0 if t and ny < til else tomme + 1; til = min(ny, til - 60) if t else til - 300000; time.sleep(.15)
    return np.array(sorted(ud.values())) if ud else np.zeros((0, 6))


def bi(m, fra):
    """Binances minutter for mønten fra dagen fra (dato) til i går."""
    def zipfil(u):
        import urllib.request, urllib.error
        for k in range(4):
            try:
                with urllib.request.urlopen(u, timeout=60) as r: z = zipfile.ZipFile(io.BytesIO(r.read())); return [x for x in csv.reader(io.TextIOWrapper(z.open(z.namelist()[0]))) if x[0].isdigit()]
            except urllib.error.HTTPError as e:
                if e.code == 404: return []
            except OSError: time.sleep(2 + 3 * k)
        return []
    d, slut, U = fra.replace(day=1), datetime.now(timezone.utc).date(), []
    while d < slut:
        n = (d.replace(day=28) + timedelta(days=5)).replace(day=1)
        if n <= slut.replace(day=1): U.append(f"{VISION}/monthly/klines/{m}USDT/1m/{m}USDT-1m-{d:%Y-%m}.zip")
        else: U += [f"{VISION}/daily/klines/{m}USDT/1m/{m}USDT-1m-{d + timedelta(days=i):%Y-%m-%d}.zip" for i in range((slut - d).days)]
        d = n
    with ThreadPoolExecutor(8) as ex: R = [x for L in ex.map(zipfil, U) for x in L]
    return np.array([(int(x[0]) // (60_000_000 if len(x[0]) > 14 else 60_000), *map(float, x[1:6])) for x in R]) if R else np.zeros((0, 6))


if __name__ == "__main__":
    t0 = time.time(); os.makedirs(MAPPE, exist_ok=True); I = {x["id"]: x for x in hent(OT + "/instruments") if x.get("state") == "ACTIVE"}; print("OH", len(I), "kontrakter", flush=True)
    with ThreadPoolExecutor(3) as ex: O = dict(zip(I, ex.map(ot, I)))
    for n, a in O.items(): print("OH %-14s %d minutter fra %s, med handel %d, med handel siden 9. dec. %d" % (n, len(a), iso(a[0, 0] * 60)[:10] if len(a) else "-", (a[:, 5] > 0).sum() if len(a) else 0, ((a[:, 5] > 0) & (a[:, 0] * 60 >= 1796774400)).sum() if len(a) else 0), flush=True)
    print("OH sek.", round(time.time() - t0), flush=True); B = {}
    for m in sorted({n.split("_")[0] for n, x in I.items() if x["type"] != "EQUITY_FUTURE" and x["type"] != "EQUITY_INDEX_FUTURE"} | {"EUR"}):
        fra = min((a[0, 0] for n, a in O.items() if n.split("_")[0] == m and len(a)), default=None) if m != "EUR" else min(a[0, 0] for a in O.values() if len(a)); B[m] = bi(m, datetime.fromtimestamp(fra * 60, timezone.utc).date()) if fra else np.zeros((0, 6)); print("OH Binance", m, len(B[m]), flush=True)
    pickle.dump((I, O, B), open(f"{MAPPE}/minutter.pkl", "wb")); print("OH færdig | sek.", round(time.time() - t0), "| MB", round(os.path.getsize(f"{MAPPE}/minutter.pkl") / 1e6), flush=True)
