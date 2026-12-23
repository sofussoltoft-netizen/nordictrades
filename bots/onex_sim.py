"""Runde 40, del 3: faste ordrer på begge sider af kursen på One Trading (0 % i gebyr), der følger Binances kurs sekund for sekund. Hvad giver de, når de også bliver ramt, fordi Binance selv har flyttet sig?
Købsbud B = Binances kurs for lag sekunder siden (med kontraktens skævhed) x (1 - d), salgsbud tilsvarende. To måder at blive ramt på i et minut:
A) nogen handler så stort eller skødesløst, at One Tradings kurs i minuttet går ud over ALLE vores bud i minuttet. Vi får snittet af vores bud.
B) Binance falder forbi vores forsinkede bud, og de hurtige tager det (altid, uanset om der ses en handel). Vi får det bud, der blev overhalet.
Ud: fast ordre på Binances kurs, når One Tradings kurs går forbi den i et af de næste 30 minutter, ellers til markedet (0,03 % halvt spread + 0,04 %). Højst én handel pr. side ad gangen. Kun samlede tal."""
import io
import os
import pickle
import time
import urllib.error
import urllib.request
import zipfile
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone

import numba as nb
import numpy as np

DS, LAGS, UDE = (.0005, .00075, .001, .0015, .002, .003, .005), (1, 2, 4), 30; FRA = os.environ.get("FRA", "2026-01"); VOL = 200.                       # mindst 200 dollar handlet i minuttet, ellers tæller handlen ikke


def sek(m, ym):
    """(høj, lav, luk) pr. sekund for måneden fra Binance."""
    import calendar
    import pandas as pd
    y, mm = map(int, ym.split("-")); t0 = int(datetime(y, mm, 1, tzinfo=timezone.utc).timestamp()); n = calendar.monthrange(y, mm)[1]; ud = np.full((3, n * 86400), np.nan, np.float32)
    U = [f"monthly/klines/{m}USDT/1s/{m}USDT-1s-{ym}.zip"] if ym < datetime.now(timezone.utc).strftime("%Y-%m") else [f"daily/klines/{m}USDT/1s/{m}USDT-1s-{ym}-{d:02d}.zip" for d in range(1, n + 1)]
    for u in U:
        for k in range(4):
            try:
                with urllib.request.urlopen("https://data.binance.vision/data/spot/" + u, timeout=180) as r: z = zipfile.ZipFile(io.BytesIO(r.read()))
                a = pd.read_csv(z.open(z.namelist()[0]), header=None, usecols=[0, 2, 3, 4], low_memory=False); a = a[a[0].astype(str).str.isdigit()].astype(float).to_numpy(); i = (a[:, 0] / (1e6 if a[0, 0] > 1e14 else 1e3) - t0).astype(int); ok = (i >= 0) & (i < n * 86400); ud[:, i[ok]] = a[ok, 1:].T; break
            except urllib.error.HTTPError as e:
                if e.code == 404: break
            except OSError: time.sleep(2 + 3 * k)
    c = ud[2]; g = np.where(np.isfinite(c), np.arange(len(c)), 0); np.maximum.accumulate(g, out=g); c = c[g]; return t0, np.where(np.isfinite(ud[0]), ud[0], c), np.where(np.isfinite(ud[1]), ud[1], c), c


@nb.njit(cache=True)
def koer(O, hoej, lav, luk, sk, d, lag, ude, vol):
    """O[minut] = (høj, lav, volumen) på One Trading. Giver liste over (minut, side, art 0=A 1=B, gevinst mod kursen efter 1 min, efter 5 min, endeligt, minutter holdt)."""
    n = len(O); ud = []
    for side in (1, -1):
        m = 5
        while m < n - ude - 2:
            if not (sk[m] > 0) or not np.isfinite(luk[m * 60 - 10]): m += 1; continue
            s0 = m * 60; ramt, pris = -1, 0.; mn = 1e18; sm = 0.; mx = 0.
            for s in range(s0, s0 + 60):
                b = luk[s - lag] * sk[m] * (1 - side * d); sm += b; mn = min(mn, b); mx = max(mx, b)
                if ramt < 0 and (side > 0 and lav[s] * sk[m] < b * (1 - .0001) or side < 0 and hoej[s] * sk[m] > b * (1 + .0001)): ramt, pris = 1, b
            if ramt < 0 and O[m, 2] >= vol and (side > 0 and O[m, 1] < mn * (1 - 1e-5) or side < 0 and O[m, 0] > mx * (1 + 1e-5)): ramt, pris = 0, sm / 60
            if ramt < 0: m += 1; continue
            f = lambda q: luk[min((q + 1) * 60 - 1, len(luk) - 1)] * sk[m]
            slut, h = 0., 0
            for q in range(m + 1, m + 1 + ude):
                hi = lo = luk[q * 60 - lag] * sk[m]; sm = 0.
                for s in range(q * 60, q * 60 + 60): a = luk[s - lag] * sk[m]; hi = max(hi, a); lo = min(lo, a); sm += a
                if O[q, 2] >= vol and (side > 0 and O[q, 0] > hi * (1 + 1e-5) or side < 0 and O[q, 1] < lo * (1 - 1e-5)): slut = side * (sm / 60 / pris - 1); h = q - m; break
            if h == 0: slut = side * (f(m + ude) / pris - 1) - .0007; h = ude
            ud.append((m, side, ramt, side * (f(m + 1) / pris - 1), side * (f(m + 5) / pris - 1), slut, h)); m += h + 1
    return ud


def en(a):
    n, m, ym, o = a
    try: t0, hoej, lav, luk = sek(m, ym)
    except Exception as e: return n, ym, repr(e)[:200]
    M = len(luk) // 60; O = np.zeros((M, 3)); i = o[:, 0].astype(int) - t0 // 60; ok = (i >= 0) & (i < M); O[i[ok]] = o[ok][:, [2, 3, 5]]; sk = np.zeros(M); u = []; c = o[ok][:, 4]; j = dict(zip(i[ok], range(ok.sum())))
    for x in range(M):                                                                                                                     # skævhed: median af de seneste 30 minutter med handel, kendt før minuttet
        if len(u) >= 10: sk[x] = np.median(u[-30:])
        if O[x, 2] > 0: r = c[j[x]] / luk[x * 60 + 59]; (u.append(r) if abs(r - 1) < .02 else None)
    hoej, lav, luk = (z.astype(np.float64) for z in (hoej, lav, luk)); return n, ym, {(d, lag): [(t0 // 60 + e[0], *e[1:], O[e[0], 2]) for e in koer(O, hoej, lav, luk, sk, d, lag, UDE, VOL)] for d in DS for lag in LAGS}


def main():
    t0 = time.time(); I, K, _ = pickle.load(open("onexdata/minutter.pkl", "rb")); L = []
    for n, o in K.items():
        if I[n]["type"] != "DATED_FUTURE": continue
        for ym in sorted({datetime.fromtimestamp(t * 60, timezone.utc).strftime("%Y-%m") for t in o[::500, 0]}): L += [(n, n.split("_")[0], ym, o)] if ym >= FRA else []
    R = defaultdict(list)
    with ProcessPoolExecutor(4) as ex:
        for n, ym, u in ex.map(en, L):
            if isinstance(u, str): print("OS fejl", n, ym, u, flush=True); continue
            for k, v in u.items(): R[k] += [(n, *e) for e in v]
    print("OS", len(L), "kontraktmåneder | sek.", round(time.time() - t0), flush=True); dage = lambda f, t: (t - f) / 1440; nu = time.time() / 60; start = min(e[1] for v in R.values() for e in v); dec9 = 1796774400 / 60
    for (d, lag), v in sorted(R.items()):
        for navn, f, t in (("jan-aug", 0, 1788220800 / 60), ("sep-8. dec", 1788220800 / 60, dec9), ("fra 9. dec", dec9, 1e12)):
            e = np.array([x[1:] for x in v if f <= x[1] < t], float)
            if not len(e): continue
            D = dage(max(f, start), min(t, nu)); A = e[:, 2] == 0; print("OS d %.3f%% lag %d s %-10s | %.1f handler/dag, heraf overhalet %.0f%% | gevinst pr. handel: efter 1/5 min %+.3f/%+.3f%%, endeligt %+.3f%% (A %+.3f, B %+.3f) | sum pr. dag uden gearing %+.2f%% | i plus %.0f%%, holdt median %d min" % (100 * d, lag, navn, len(e) / D, 100 * (~A).mean(), *(100 * e[:, 3:5].mean(0)), 100 * e[:, 5].mean(), 100 * e[A, 5].mean() if A.any() else 0, 100 * e[~A, 5].mean() if (~A).any() else 0, 100 * e[:, 5].sum() / D, 100 * (e[:, 5] > 0).mean(), np.median(e[:, 6])), flush=True)
    for d in (.001, .002):
        v = [x for x in R[d, 2] if x[1] >= dec9]; pd_, pk = defaultdict(list), defaultdict(list)
        for x in v: pd_[datetime.fromtimestamp(x[1] * 60, timezone.utc).strftime("%d/%m")].append(x[6]); pk[x[0].split("_")[0]].append(x[6])
        print("OS fra 9. dec, d %.2f%%, lag 2 s, pr. dag:" % (100 * d), " ".join("%s %+.2f%% (%d)" % (k, 100 * sum(q), len(q)) for k, q in sorted(pd_.items())), "| pr. mønt:", " ".join("%s %+.2f%% (%d)" % (k, 100 * sum(q), len(q)) for k, q in sorted(pk.items(), key=lambda z: -sum(z[1]))))
    pickle.dump(dict(R), open("onexdata/sim.pkl", "wb")); print("OS færdig", round(time.time() - t0))


if __name__ == "__main__":
    main()
