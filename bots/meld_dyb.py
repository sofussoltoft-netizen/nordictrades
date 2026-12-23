"""Runde 58: den udvalgte regel (kort efter Binances og Upbits meldinger) kulegravet, før den bliver stående på siden. Ingen ny regel vælges her.
Hvad bærer gevinsten, hvor langt imod os går det undervejs, hvad koster dårligere priser, hvad gør markedet, og hvad kan man vente af 3, 6 og 12 måneder? Kun afkast i procent."""
import json
import pickle
import time
import urllib.request
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from .kort_bog import FIL as FIL2
from .korea_bog import FIL
from .upbit_tabel import UP

FRA, TIL = 1704067200, 1798000000; MD = (TIL - FRA) / 2629800; dg = lambda t: time.strftime("%Y-%m-%d", time.gmtime(t))


def handel(x, d=3600, h=28800, s=1.5, w=1800, stop=None, ekstra=0.):
    """som korea_bog_an.handel, men med tider og det værste undervejs"""
    t, m, ty, b, F = x; slut = t - t % 86400 + 85800; ud = min(t + d + h, slut); sp = 100 * (b[:, 4] - b[:, 3]) / b[:, 4]
    if ud < t + d + 3600: return None
    i = np.flatnonzero((b[:, 0] >= t + d) & (b[:, 0] < t + d + w) & (sp <= s))
    if not len(i): return None
    i = i[0]; p = b[i, 3]; z = None
    if stop:
        o = (np.arange(len(b)) > i) & (b[:, 0] < ud) & (b[:, 4] >= p * (1 + stop / 100)) & (sp <= 4); j = np.flatnonzero(o[1:] & o[:-1]) + 1
        if len(j): z = j[0]
    if z is None:
        j = np.flatnonzero((b[:, 0] >= ud) & (b[:, 0] <= min(ud + w, slut + 540)) & (sp <= s))
        if len(j): z = j[0]
        else:
            j = np.flatnonzero((b[:, 0] >= ud) & (b[:, 0] <= min(ud + w, slut + 540)) & np.isfinite(b[:, 4]))
            if not len(j): j = np.flatnonzero((b[:, 0] > b[i, 0]) & np.isfinite(b[:, 4]))
            if not len(j): return None
            z = j[np.argmin(b[j, 4])] if b[j[0], 0] >= ud else j[-1]
    mel = (np.arange(len(b)) > i) & (np.arange(len(b)) <= z) & (sp <= 4); vaerst = b[mel, 4].max() / p - 1 if mel.any() else 0.; bedst = b[mel, 4].min() / p - 1 if mel.any() else 0.
    r = 100 * (1 - b[z, 4] / p) - .1 + 100 * sum(q for u, q in F if b[i, 0] < u <= b[z, 0]) - ekstra
    return r, b[i, 0], b[z, 0], 100 * vaerst, 100 * bedst, sp[i], sp[z]


def beskeder(R, typ, dag, rente, slags, **kw):
    g, sidst = defaultdict(list), {}
    for x in sorted(R, key=lambda q: q[0]):
        if not typ(x[2]) or x[0] - sidst.get(x[1], 0) < dag: continue
        sidst[x[1]] = x[0]; v = handel(x, **kw)
        if v is not None and np.isfinite(v[0]): g[x[0] // 1800 * 1800 if slags == "upbit" else x[0]].append((v[0] - (0 if x[4] else rente), *v[1:], x[1]))
    return [dict(t=t, slags=slags, r=float(np.mean([v[0] for v in g[t]])), ind=min(v[1] for v in g[t]), ud=max(v[2] for v in g[t]), imod=float(np.mean([v[3] for v in g[t]])), imod1=max(v[3] for v in g[t]), sp=float(np.mean([v[5] for v in g[t]])), m="+".join(v[7] for v in g[t])) for t in sorted(g) if FRA <= t < TIL]


def tal(r):
    r = np.asarray(r, float); k = np.cumprod(np.maximum(1 + r / 100, 0)); return 100 * (k[-1] ** (1 / MD) - 1), 100 * (np.r_[1, k] / np.maximum.accumulate(np.r_[1, k]) - 1).min()


def vis(navn, S, g=1.):
    r = g * np.array([x["r"] for x in S]); a, f = tal(r); print("MD %-46s n %3d snit %+.2f%% plus %d (%d%%) t %.1f værst %+.1f | %+.1f%%/md, største fald %.0f%%" % (navn, len(r), r.mean(), (r > 0).sum(), 100 * (r > 0).mean(), r.mean() / r.std(ddof=1) * len(r) ** .5, r.min(), a, f), flush=True)


def btc(t):
    with urllib.request.urlopen(f"https://data-api.binance.vision/api/v3/klines?symbol=BTCUSDT&interval=1m&startTime={int(t // 60 * 60000)}&limit=1", timeout=30) as r: return float(json.load(r)[0][1])


def main():
    U, B = pickle.load(open(FIL, "rb")), pickle.load(open(FIL2, "rb")); alle = lambda y: True
    byg = lambda ub={}, bi={}: sorted(beskeder(U, UP, 86400, .69, "upbit", **{"stop": 30, **ub}) + beskeder(B, alle, 1, .04, "binance", **bi), key=lambda x: x["t"])
    S = byg(); r = np.array([x["r"] for x in S]); vis("alle, som papirbotten", S)
    for x in S: print("ML %s %s %-9s %s | %+.1f%% | værst undervejs %+.0f%% | spread %.2f%%" % (dg(x["t"]), time.strftime("%H:%M", time.gmtime(x["t"])), x["slags"], x["m"], x["r"], x["imod1"], x["sp"]))
    print("MD -- hvad bærer den?"); o = np.argsort(-r)
    for n in (3, 5, 10, 20): vis(f"uden de {n} bedste", [x for i, x in enumerate(S) if i not in set(o[:n])])
    vis("uden de 5 bedste og de 5 værste", [x for i, x in enumerate(S) if i not in set(o[:5]) | set(o[-5:])])
    for a, b, n in ((2024, 1, "2024 1. halvår"), (2024, 7, "2024 2. halvår"), (2025, 1, "2025 1. halvår"), (2025, 7, "2025 2. halvår"), (2026, 1, "2026 1. halvår"), (2026, 7, "2026 2. halvår")):
        q = [x for x in S if time.gmtime(x["t"]).tm_year == a and (time.gmtime(x["t"]).tm_mon >= 7) == (b == 7)]; y = np.array([x["r"] for x in q]); print("MD %-20s n %2d snit %+.2f%% plus %d | 1.000 -> %.0f" % (n, len(y), y.mean(), (y > 0).sum(), 1000 * np.prod(1 + y / 100)))
    print("MD -- dårligere priser")
    for e in (.25, .5, 1, 1.5, 2, 3): vis(f"{e} % dyrere pr. handel", [dict(x, r=x["r"] - e) for x in S])
    for d in (5, 15, 30, 60): vis(f"{d} min senere ind (samme udgang)", byg(dict(d=3600 + 60 * d, h=28800 - 60 * d), dict(d=3600 + 60 * d, h=28800 - 60 * d)))
    print("MD -- hvor langt imod undervejs?"); w = np.array([x["imod1"] for x in S]); wm = np.array([x["imod"] for x in S])
    print("MD   værst undervejs pr. mønt: median %+.0f%%, 9 af 10 under %+.0f%%, de fem værste %s | over 30 %%: %d, over 45 %%: %d, over 80 %%: %d" % (np.median(w), np.percentile(w, 90), " ".join("%+.0f" % q for q in np.sort(w)[::-1][:5]), (w > 30).sum(), (w > 45).sum(), (w > 80).sum()))
    for st in (15, 20, 30, 40): vis(f"stop {st} % på begge slags", byg(dict(stop=st), dict(stop=st)))
    vis("uden stop på Upbit", byg(dict(stop=None)))
    print("MD -- hvor stor en del af pengene?")
    for g in (.25, .5, .75, 1., 1.5, 2.):
        a, f = tal(g * r); print("MD   %3d %% af pengene pr. handel: %+.1f%%/md, største fald %.0f%% | ville være lukket med tvang undervejs: %d gange" % (100 * g, a, f, (g * wm > 90).sum()))
    ov = [b for a, b in zip(S, S[1:]) if b["ind"] < a["ud"]]; fri, sl = [], 0
    for x in S:
        if x["ind"] >= sl: fri.append(x); sl = x["ud"]
    print("MD -- overlap: %d meldinger kommer, mens en anden handel er åben" % len(ov)); vis("springes de over", fri)
    print("MD -- markedet"); tider = [q for x in S for q in (x["ind"], x["ud"])]
    with ThreadPoolExecutor(8) as ex: K = dict(zip(tider, ex.map(btc, tider)))
    m = np.array([100 * (K[x["ud"]] / K[x["ind"]] - 1) for x in S]); c = np.polyfit(m, r, 1); print("MD   sammenhæng med bitcoin i de samme timer %.2f, hældning %.2f, gevinst når bitcoin står stille %+.2f%%" % (np.corrcoef(m, r)[0, 1], *c))
    for n, v in (("bitcoin steg over 1 %", m > 1), ("bitcoin inden for 1 %", abs(m) <= 1), ("bitcoin faldt over 1 %", m < -1)): y = r[v]; print("MD   %-24s n %2d snit %+.2f%% plus %d" % (n, len(y), y.mean(), (y > 0).sum()))
    print("MD -- hvad kan man vente? 20.000 tænkte forløb af tilfældige måneder fra 2024-2026"); mdr = [f"{y}-{a:02d}" for y in (2024, 2025, 2026) for a in range(1, 13)]; P = defaultdict(list)
    for x in S: P[time.strftime("%Y-%m", time.gmtime(x["t"]))].append(x["r"])
    rng = np.random.default_rng(1)
    for navn, skift in (("som i historikken", 0.), ("halv virkning", r.mean() / 2), ("en fjerdedel virkning", .75 * r.mean()), ("ingen virkning", r.mean())):
        M = np.array([np.prod([1 + (q - skift) / 100 for q in P[a]]) if P[a] else 1. for a in mdr])
        for n in (3, 6, 12):
            z = M[rng.integers(0, len(M), (20000, n))]; s = z.prod(1); k = np.cumprod(z, 1); f = (np.c_[np.ones(len(k)), k] / np.maximum.accumulate(np.c_[np.ones(len(k)), k], 1)).min(1) - 1
            print("MD   %-22s %2d mdr.: 1.000 kr -> typisk %.0f, 8 af 10 mellem %.0f og %.0f | i minus %d%% | mindst 5 %%/md %d%% | fald på over 20 %% undervejs %d%%" % (navn, n, 1000 * np.median(s), *(1000 * np.percentile(s, (10, 90))), 100 * (s < 1).mean(), 100 * (s >= 1.05 ** n).mean(), 100 * (f < -.2).mean()), flush=True)


if __name__ == "__main__":
    main()
