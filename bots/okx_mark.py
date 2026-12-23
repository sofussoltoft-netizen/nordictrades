"""Runde 57: kan de to meldingsregler få flere handler ved også at bruge OKX' europæiske futures (X-Perps), når Kraken ikke har mønten? OKX gemmer ikke ordrebøger, så kursen er OKX' egen markpris minut for minut, og spreadet er sat til dagens målte. Kun afkast i procent."""
import os
import pickle
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from .fjern_boers import hent
from .korea_bog import FIL
from .korea_bog_an import handel
from .kort_bog import FIL as FIL2

O = "https://www.okx.com/api/v5/"


def mark(i, fra, til):
    ud, efter = {}, int(til * 1000) + 60000
    for _ in range(12):
        d = hent(f"{O}market/history-mark-price-candles?instId={i}&bar=1m&after={efter}&limit=100").get("data") or []; time.sleep(.25)
        if not d: break
        for x in d: ud[int(x[0]) // 1000] = [float(v) for v in x[1:5]]
        efter = int(d[-1][0])
        if efter < fra * 1000: break
    return ud


def bog(i, usd=1000):
    """halvt spread i % for usd lige nu"""
    d = (hent(f"{O}market/books?instId={i}&sz=100").get("data") or [{}])[0]; ct = float(I[i]["ctVal"]) * float(I[i].get("ctMult") or 1); ud = []
    for s in ("asks", "bids"):
        rest, sum_, n = usd, 0., 0.
        for p, q, *_ in d.get(s) or []:
            p, q = float(p), float(q) * ct; tag = min(q * p, rest); sum_ += tag; n += tag / p; rest -= tag
            if rest <= 0: break
        ud.append(sum_ / n if n and rest <= 0 else np.nan)
    return 100 * (ud[0] - ud[1]) / (ud[0] + ud[1]) if len(ud) == 2 else np.nan


I = {}
KILDE = os.environ.get("KILDE", "upbit")


def main():
    I.update({x["instId"]: x for x in hent(f"{O}public/instruments?instType=FUTURES").get("data", []) if "XPERP" in x["instId"]}); N = {k.split("-")[0]: k for k in I}; H = os.path.dirname(__file__); E, sidst = [], {}
    for fil, valg in (("korea_liste.txt", lambda y: y.startswith("noteres") and y.endswith(KILDE)),) + ((("kort_liste.txt", lambda y: True),) if KILDE == "upbit" else ()):
        for l in open(os.path.join(H, fil)):
            p = l.split(); t, m, ty = int(float(p[0])), p[1], p[2]
            if valg(ty) and t > 1774800000:
                if t - sidst.get((m, fil), 0) >= 86400: E.append((t, m, "upbit" if fil.startswith("korea") else "binance"))
                sidst[m, fil] = t
    if KILDE != "upbit":                    # kun de meldinger, Upbit ikke selv er kommet med inden for et døgn
        P = [(int(a), b) for a, b, c in (l.split() for l in open(os.path.join(H, "korea_liste.txt"))) if c.startswith("noteres") and c.endswith("upbit")]; E = [(t, m, "upbit") for t, m, k in E if not any(b == m and abs(a - t) < 86400 for a, b in P)]; print("KQ kilde", KILDE, len(E))
    K = {}
    for x in pickle.load(open(FIL, "rb")):
        if x[2].startswith("noteres") and x[2].endswith(KILDE): K[x[0], x[1]] = handel(x, stop=30)
    for x in pickle.load(open(FIL2, "rb")): K[x[0], x[1]] = handel(x)
    V = [e for e in E if e[1] in N and int(I[N[e[1]]]["listTime"]) / 1000 < e[0]]; print("KQ hændelser siden 30. marts 2026:", {k: sum(e[2] == k for e in E) for k in ("upbit", "binance")}, "| havde future på OKX:", {k: sum(e[2] == k for e in V) for k in ("upbit", "binance")}, "| kunne handles på Kraken:", {k: sum(K.get(e[:2]) is not None for e in E if e[2] == k) for k in ("upbit", "binance")}, flush=True)

    def en(e):
        t, m, k = e; i = N[m]; slut = min(t + 32400, t - t % 86400 + 85800)
        if slut < t + 7200: return e, None
        M = mark(i, t - 600, slut); T = np.array(sorted(M)); foer = [M[x][3] for x in T if x < t - t % 60]; a = M.get(t + 3600 - (t + 3600) % 60 + 60); b = M.get(slut - slut % 60)
        if not foer or a is None or b is None: return e, None
        p, u = a[0], b[0]; ti = slut
        if k == "upbit":
            for x in T:
                if t + 3660 < x < slut and M[x][3] >= 1.3 * p: u, ti = M[x][3], x; break
        F = hent(f"{O}public/funding-rate-history?instId={i}&before={int((t + 3600) * 1000)}&after={int(ti * 1000)}&limit=100").get("data") or []; r = 100 * sum(float(x["realizedRate"]) for x in F); s = bog(i); time.sleep(.2)
        return e, (100 * (p / foer[-1] - 1), 100 * (1 - u / p), r, s, 100 * max(M[x][1] for x in T if t + 3660 < x <= ti) / p - 100)
    with ThreadPoolExecutor(3) as ex: R = list(ex.map(en, V))
    G = {n: defaultdict(list) for n in ("OKX alle", "OKX kun nye", "Kraken", "Kraken, ellers OKX")}
    for (t, m, k), v in R:
        q = K.get((t, m)); print("KQ", time.strftime("%F %H:%M", time.gmtime(t)), k, m, "| ingen markpris" if v is None else "| første time %+.1f%% | kort på markpris %+.1f%%, rente %+.2f, halvt spread nu %.2f, højst imod %+.0f%%" % v, "| Kraken", "-" if q is None else "%+.1f%%" % q, flush=True)
        if v is not None and np.isfinite(v[3]) and 2 * v[3] <= 1.5:
            z = v[1] + v[2] - .1 - 2 * max(v[3], .15); G["OKX alle"][k, t // 1800].append(z)
            if q is None: G["OKX kun nye"][k, t // 1800].append(z); G["Kraken, ellers OKX"][k, t // 1800].append(z)
    for (t, m, k) in E:
        q = K.get((t, m))
        if q is not None: G["Kraken"][k, t // 1800].append(q); G["Kraken, ellers OKX"][k, t // 1800].append(q)
    for n, g in G.items():
        for kk in (("upbit",), ("binance",), ("upbit", "binance")):
            z = sorted((x[1], np.mean(v)) for x, v in g.items() if x[0] in kk); a = np.array([v for _, v in z])
            if len(a) < 2: print("KQ", n, kk, "n", len(a)); continue
            c = np.cumprod(1 + a / 100); print("KQ %-22s %-18s n %2d snit %+.2f%% median %+.2f plus %d t %.1f værst %+.1f | 1.000 kr -> %.0f på 8,8 mdr. = %+.1f%%/md, største fald %.0f%%" % (n, "+".join(kk), len(a), a.mean(), np.median(a), (a > 0).sum(), a.mean() / a.std(ddof=1) * len(a)**.5, a.min(), 1000 * c[-1], 100 * (c[-1]**(1 / 8.8) - 1), 100 * (np.r_[1, c] / np.maximum.accumulate(np.r_[1, c]) - 1).min()))


if __name__ == "__main__":
    main()
