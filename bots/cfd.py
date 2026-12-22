"""Runde 5: samme regler på 24-timers CFD-lignende kurser (HistData) i hvert markeds egen handelstid. 2024-26 vises kun med LAAST=1."""
import os
import pickle
import sys
from concurrent.futures import ProcessPoolExecutor
from datetime import date, datetime, timedelta
from zoneinfo import ZoneInfo

import numpy as np
from .billig import lagm, rules
from .billig2 import grund, stoej

LAAST = bool(os.environ.get("LAAST"))
# (tidszone, åbner, lukker) i minutter efter midnat
NY, LON, BER, TOK, HK, SYD = "America/New_York", "Europe/London", "Europe/Berlin", "Asia/Tokyo", "Asia/Hong_Kong", "Australia/Sydney"
EGEN = {"nsxusd": (NY, 570, 960), "spxusd": (NY, 570, 960), "grxeur": (BER, 540, 1050), "frxeur": (BER, 540, 1050), "etxeur": (BER, 540, 1050), "ukxgbp": (LON, 480, 990),
        "jpxjpy": (TOK, 540, 900), "hkxhkd": (HK, 570, 960), "auxaud": (SYD, 600, 960), "xauusd": (NY, 500, 1020), "xagusd": (NY, 500, 1020), "wtiusd": (NY, 540, 1020), "bcousd": (NY, 540, 1020)}
ANDRE = {"london": (LON, 480, 990), "new york": (NY, 570, 960), "døgn": (NY, -360, 1015)}
# omkostning pr. side (halvt spread + glidning) og højeste gearing for private i EU
OMK = {"nsxusd": (.00006, 20), "spxusd": (.00006, 20), "grxeur": (.00006, 20), "ukxgbp": (.00008, 20), "frxeur": (.0001, 20), "etxeur": (.00018, 20), "jpxjpy": (.00012, 20), "hkxhkd": (.0002, 10),
       "auxaud": (.00012, 20), "xauusd": (.00006, 20), "xagusd": (.0003, 10), "wtiusd": (.0003, 10), "bcousd": (.0003, 10), "eurusd": (.00005, 30), "gbpusd": (.00005, 30), "usdjpy": (.00005, 30),
       "audusd": (.00007, 20), "usdcad": (.00006, 30), "usdchf": (.00008, 30), "nzdusd": (.0001, 20), "eurjpy": (.00006, 30), "gbpjpy": (.00007, 30), "eurgbp": (.00007, 30)}
PER = ((2012, 2015), (2016, 2020), (2021, 2023)) + (((2024, 2026),) if LAAST else ())


def session(x, tz, a, b):
    """(dage, tabel (dag, 5-min bar, ohlcv)) for én handelstid. Volumen findes ikke, så snitprisen vægtes med tid."""
    z, T = ZoneInfo(tz), (b - a) // 5
    d0, d1 = date.fromtimestamp(x[0, 0]), date.fromtimestamp(x[-1, 0])
    ds, ud = [], []
    ts = x[:, 0]
    for i in range((d1 - d0).days + 1):
        d = d0 + timedelta(days=i)
        if d.weekday() > 4 or not LAAST and d.year > 2023:
            continue
        t0 = (datetime(d.year, d.month, d.day, tzinfo=z) + timedelta(minutes=a)).timestamp()
        i0, i1 = np.searchsorted(ts, (t0, t0 + T * 300))
        if i1 - i0 < .8 * T:
            continue
        k = ((ts[i0:i1] - t0) // 300).astype(int)
        m = np.full((T, 5), np.nan)
        m[k, :4], m[:, 4] = x[i0:i1, 1:5], 1
        if k[0] > 2:
            continue
        for q in range(k[0]):
            m[q, :4] = m[k[0], 0]
        for q in np.flatnonzero(np.isnan(m[:, 3])):
            m[q, :4] = m[q - 1, 3]
        ds.append(d.toordinal()); ud.append(m)
    return np.array(ds), np.array(ud)


def en(job):
    m, sn, tz, a, b = job
    ds, x = session(pickle.load(open(f"cfddata/{m}.pkl", "rb")), tz, a, b)
    if len(ds) < 500:
        return job, None, None, None
    c = OMK[m][0]
    O, C, r, pc, vw, s14 = grund(x)
    vt = np.nan_to_num(np.minimum(8, .02 / s14))
    ab, ud = np.abs(C / O[:, :1] - 1), {}

    def gem(navn, p):
        h = np.zeros_like(p); h[:, 1:] = np.nan_to_num(p)[:, :-1]
        for rn, q in (("begge", h), ("koeb", np.maximum(h, 0)), ("short", np.minimum(h, 0))):
            t = np.abs(np.diff(q, axis=1, prepend=0)).sum(1) + np.abs(q[:, -1])
            ud[navn, rn] = (vt * (q * r).sum(1), vt * t * c)
    P = {(n, mu, ev, ex): stoej(C, vw, O[:, 0], pc, lagm(ab, n), mu, ev, ex) for n in (14, 30, 60, 90) for mu in (1., 1.25, 1.5, 2.) for ev in (6, 12) for ex in range(4)}
    gem("STØJBÅND snit af 128", np.mean(list(P.values()), 0))
    gem("STØJBÅND snitpris-udgang", np.mean([v for k, v in P.items() if k[3] == 3], 0))
    gem("STØJBÅND original", P[14, 1., 6, 0])
    for k, p in P.items():
        gem("støjbånd %d %.2f %d %d" % k, p)
    for n, p in rules(x):
        gem(n, p)
    return job, ds, ud, (x[:, -1, 3] / x[:, 0, 0] - 1).std()


def sh(v):
    return v.mean() / max(v.std(), 1e-12) * 252 ** .5 if len(v) > 60 else np.nan


def main():
    M = [m for m in OMK if os.path.exists(f"cfddata/{m}.pkl")]
    jobs = [(m, "egen", *EGEN[m]) for m in M if m in EGEN] + [(m, s, *v) for m in M for s, v in ANDRE.items() if not (m in ("nsxusd", "spxusd") and s == "new york" or m == "ukxgbp" and s == "london")]
    with ProcessPoolExecutor() as ex:
        R = [r for r in ex.map(en, jobs) if r[1] is not None]
    aar = lambda ds: np.array([date.fromordinal(int(d)).year for d in ds])
    print("== støjbånd pr. marked: Sharpe normal (dårlige handelspriser) i", PER)
    for (m, s, *_), ds, ud, v in R:
        y = aar(ds)
        for n in ("STØJBÅND snit af 128", "STØJBÅND original"):
            print("  %-7s %-9s %-22s" % (m, s, n), " | ".join("%5.2f (%5.2f)" % tuple(sh((g - k * t)[(y >= A) & (y <= B)]) for k in (1, 2.5)) for (A, B) in PER for g, t in [ud[n, "begge"]]), "| køb/short normal:",
                  " | ".join("%5.2f/%5.2f" % tuple(sh((ud[n, q][0] - ud[n, q][1])[(y >= A) & (y <= B)]) for q in ("koeb", "short")) for (A, B) in PER), "| dage", len(ds), "| dagsudsving %.2f%%" % (100 * v))
    # alle regler: valg på 2012-20, tjek 2021-23
    K, S = [], []
    for (m, s, *_), ds, ud, v in R:
        y = aar(ds)
        for k, (g, t) in ud.items():
            K.append((m, s) + k)
            S.append([sh((g - f * t)[z]) for f in (1, 2.5) for z in (y <= 2015, (y >= 2016) & (y <= 2020), (y >= 2021) & (y <= 2023))])
    S = np.nan_to_num(np.array(S), nan=-9)
    va, vh = np.where(S[:, 0] > -9, (S[:, 0] * 4 + S[:, 1] * 5) / 9, S[:, 1]), np.where(S[:, 3] > -9, (S[:, 3] * 4 + S[:, 4] * 5) / 9, S[:, 4])
    print(f"\n== alle regler: {len(K)} varianter. Sharpe>1 i valg {(va > 1).sum()}, også tjek {((va > 1) & (S[:, 2] > 1)).sum()}, begge hårdt {((vh > 1) & (S[:, 5] > 1)).sum()}")
    o = np.argsort(-vh)
    for n in (20, 100, 500, 2000):
        print("  de %d bedste i valget (hårdt): valg %.2f -> tjek %.2f, hårdt %.2f -> %.2f" % (n, va[o[:n]].mean(), S[o[:n], 2].mean(), vh[o[:n]].mean(), S[o[:n], 5].mean()))
    for i in np.argsort(-np.minimum(np.minimum(np.where(S[:, 3] > -9, S[:, 3], 9), S[:, 4]), S[:, 5]))[:40]:
        print("  hårdt %5.2f %5.2f %5.2f | normal %5.2f %5.2f %5.2f" % (*S[i, 3:], *S[i, :3]), K[i])
    # regler i snit over markeder i egen handelstid
    G = {}
    for i, k in enumerate(K):
        if k[1] == "egen" or k[0] not in EGEN and k[1] == "london":
            G.setdefault(("indeks" if k[0] in list(EGEN)[:9] else "råvarer" if k[0] in EGEN else "valuta", k[2], k[3]), []).append(i)
    for gr in ("indeks", "råvarer", "valuta"):
        print("  -- snit over", gr, "i egen handelstid (normal 2012-15 / 2016-20 / 2021-23, hårdt samme)")
        L = sorted(((np.mean([S[i, j] for i in ix if S[i, j] > -9]) for j in range(6)), k) for k, ix in G.items() if k[0] == gr) if False else [([np.mean([S[i, j] for i in ix if S[i, j] > -9] or [np.nan]) for j in range(6)], k) for k, ix in G.items() if k[0] == gr and not k[1].startswith("støjbånd")]
        for v, k in sorted(L, key=lambda z: -np.nanmean(z[0][:2]))[:14]:
            print("    ", " ".join("%5.2f" % q for q in v), k[1:])
    # én samlet konto: lige meget risiko i hvert marked
    print("\n== støjbånd (snit af 128, begge veje) samlet på flere markeder, normal og hårdt")
    D = {(m, s): (ds, ud["STØJBÅND snit af 128", "begge"]) for (m, s, *_), ds, ud, v in R}
    for navn, L in (("alle indeks i egen tid", [(m, "egen") for m in list(EGEN)[:9]]), ("Nasdaq+S&P", [("nsxusd", "egen"), ("spxusd", "egen")]), ("indeks+guld+olie", [(m, "egen") for m in EGEN]), ("Nasdaq+DAX+Nikkei+guld", [(m, "egen") for m in ("nsxusd", "grxeur", "jpxjpy", "xauusd")]),
                    ("valuta london", [(m, "london") for m in list(OMK)[13:]])):
        L = [k for k in L if k in D]
        if not L:
            continue
        dg = np.array(sorted({d for k in L for d in D[k][0]})); y = aar(dg)
        for f in (1, 2.5):
            tot = np.zeros(len(dg))
            for k in L:
                ds, (g, t) = D[k]
                tot[np.searchsorted(dg, ds)] += (g - f * t) / len(L)
            print("  %-26s x%.1f" % (navn, f), " | ".join("%d-%d Sharpe %5.2f, %.2f%%/md ved 1x" % (A, B, sh(tot[(y >= A) & (y <= B)]), 2100 * tot[(y >= A) & (y <= B)].mean()) for A, B in PER))


if __name__ == "__main__":
    main()
