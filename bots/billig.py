"""Runde 4: kun ting, en dansk privatkunde kan handle billigt: indeks, guld, olie og valuta (CFD) og store aktier. Køb og short, alt lukkes samme dag.
Vælger på 2016-20, tjekker på 2021-23. 2024-26 er låst til LAAST=1. ETF-kurser bruges som stedfortræder for CFD-kurserne."""
import itertools
import os
import pickle
from concurrent.futures import ProcessPoolExecutor
from datetime import date

import numba as nb
import numpy as np

B = "smaadata/b"
# (spread/2 + glidning pr. side, højeste gearing for private i EU)
OMK = {**{s: (.00006, 20) for s in ("SPY", "QQQ", "DIA", "GLD")}, "IWM": (.0001, 10), "SLV": (.0004, 10), "USO": (.0003, 10), "UNG": (.0010, 10),
       "FXE": (.00005, 30), "FXB": (.00006, 30), "FXY": (.00006, 30), "FXA": (.00008, 20), "TLT": (.0002, 5), "EWG": (.0001, 20), "EWU": (.0001, 20), "EWJ": (.0001, 20)}
AKTIE = (.0004, 5)
HAARD = 2.5


def load(navn, years):
    kal = pickle.load(open(f"{B}/kalender.pkl", "rb"))
    days, X = [], {}
    for y in years:
        for d, x in sorted(pickle.load(open(f"{B}/{navn}{y}.pkl", "rb")).items()):
            iso = str(date.fromordinal(d))
            if iso not in kal:
                continue
            n = (int(kal[iso][:2]) * 60 + int(kal[iso][-2:]) - 570) // 5
            days.append(d)
            for s, a in x.items():
                a = a.astype(float)
                a[n:] = np.nan
                X.setdefault(s, {})[d] = a
    out = {}
    for s, x in X.items():
        ds = [d for d in days if d in x and not np.isnan(x[d][0, 0])]
        if len(ds) < 300:
            continue
        a = np.stack([x[d] for d in ds])
        for k in range(1, 78):
            m = np.isnan(a[:, k, 3])
            a[m, k, :4] = a[m, k - 1, 3][:, None]
            a[m, k, 4] = 0
        out[s] = (np.array(ds), a)
    return out


@nb.njit(cache=True)
def hold(up, dn, xl, xs, maxn):
    """Stilling efter hver bars luk: 1 ved up, -1 ved dn, 0 når xl/xs siger ud. Højst maxn indgange om dagen."""
    D, T = up.shape
    p = np.zeros((D, T))
    for d in range(D):
        s, n = 0, 0
        for t in range(T):
            if s > 0 and xl[d, t] or s < 0 and xs[d, t]:
                s = 0
            if up[d, t] and s <= 0 and n < maxn:
                s = 1; n += 1
            elif dn[d, t] and s >= 0 and n < maxn:
                s = -1; n += 1
            p[d, t] = s
    return p


def lagm(x, n):
    """Snit af de n foregående dage (uden dagen selv)."""
    c = np.nancumsum(np.where(np.isnan(x), 0, x), 0)
    o = np.full_like(c, np.nan)
    o[n:] = (c[n - 1:-1] - np.concatenate([np.zeros_like(c[:1]), c[:-n - 1]])[:len(c) - n]) / n
    return o


def ema(x, n):
    o = np.empty_like(x)
    o[:, 0] = x[:, 0]
    for t in range(1, x.shape[1]):
        o[:, t] = o[:, t - 1] + (x[:, t] - o[:, t - 1]) * 2 / (n + 1)
    return o


def rules(a):
    """Giver (navn, stilling efter luk af hver bar). Kun oplysninger til og med baren selv."""
    O, H, L, C, V = (a[:, :, i] for i in range(5))
    D, T = C.shape
    op = O[:, :1]
    pc = np.r_[np.nan, C[:-1, -1]][:, None]
    ph, pl = np.r_[np.nan, H.max(1)[:-1]][:, None], np.r_[np.nan, L.min(1)[:-1]][:, None]
    tp = (H + L + C) / 3
    vw = np.cumsum(tp * V, 1) / np.maximum(np.cumsum(V, 1), 1)
    k = np.arange(T)[None, :]
    nej = np.zeros((D, T), bool)
    sig = lagm(np.abs(C / op - 1), 14)
    dv = lagm((H.max(1) / L.min(1) - 1)[:, None], 14)
    after = lambda n: np.broadcast_to(k >= n, (D, T))
    for m in (1, 3, 6, 12):
        h, l = H[:, :m].max(1)[:, None], L[:, :m].min(1)[:, None]
        up, dn = (C > h) & after(m), (C < l) & after(m)
        yield f"aabningsudbrud {m * 5} min, vend", hold(up, dn, nej, nej, 9)
        yield f"aabningsudbrud {m * 5} min, 1 forsoeg", hold(up, dn, C < l, C > h, 1)
        yield f"aabningsudbrud {m * 5} min, stop midt", hold(up, dn, C < (h + l) / 2, C > (h + l) / 2, 2)
        z = np.sign(C[:, m - 1:m] / op - 1) * after(m - 1)
        yield f"foelg foerste {m * 5} min", z
        yield f"imod foerste {m * 5} min", -z
    ub0, lb0 = np.maximum(op, pc), np.minimum(op, pc)
    for mu in (.6, 1., 1.4, 2.):
        for ev in (1, 6):
            tj = (k % ev == ev - 1)
            u, l = ub0 * (1 + mu * sig), lb0 * (1 - mu * sig)
            p = np.where(C > np.maximum(u, vw), 1., np.where(C < np.minimum(l, vw), -1., 0.))
            if ev > 1:
                q = np.zeros_like(p)
                for t in range(T):
                    q[:, t] = p[:, t] if t % ev == ev - 1 else (q[:, t - 1] if t else 0)
                p = q
            yield f"stoejbaand {mu} hver {ev * 5} min", p
            if ev == 1:
                yield f"imod stoejbaand {mu}", hold((C < l), (C > u), C > op, C < op, 3)
    for a0, b0 in ((6, 66), (6, 72), (12, 72), (66, 72), (72, 75), (24, 48), (36, 60)):
        r = np.sign(C[:, a0 - 1:a0] / pc - 1)
        yield f"bevaegelse til bar {a0} -> fra bar {b0}", r * after(b0 - 1)
        yield f"imod bevaegelse til bar {a0} -> fra bar {b0}", -r * after(b0 - 1)
    g = op / pc - 1
    for x in (.15, .4, .8):
        for e in (12, 78):
            s = np.where(np.abs(g) > x * dv, np.sign(g), 0) * (k < e - 1)
            yield f"foelg gap {x} til bar {e}", s * 1.
            yield f"luk gap {x} til bar {e}", hold((s < 0) & (k == 0), (s > 0) & (k == 0), (C >= pc) | (k >= e - 2), (C <= pc) | (k >= e - 2), 1)
    for bu in (0, .1, .25):
        yield f"snitpris-trend {bu}", hold((C > vw * (1 + bu * dv)) & after(5), (C < vw * (1 - bu * dv)) & after(5), nej, nej, 9)
    for q in (.3, .5, .8):
        yield f"retur til snitpris {q}", hold((C < vw * (1 - q * dv)) & after(5), (C > vw * (1 + q * dv)) & after(5), C >= vw, C <= vw, 3)
    yield "udbrud af gaarsdagen, vend", hold(C > ph, C < pl, nej, nej, 4)
    yield "udbrud af gaarsdagen, ud igen", hold(C > ph, C < pl, C < ph, C > pl, 3)
    yield "falsk udbrud af gaarsdagen", hold((C > pl) & (np.minimum.accumulate(L, 1) < pl), (C < ph) & (np.maximum.accumulate(H, 1) > ph), nej, nej, 1)
    for n1, n2 in ((3, 12), (6, 24), (12, 48)):
        e = np.sign(ema(C, n1) - ema(C, n2)) * after(n2 // 2)
        yield f"glidende snit {n1}/{n2}", e
        yield f"imod glidende snit {n1}/{n2}", -e
    r1 = np.r_[np.nan, C[1:, -1] / C[:-1, -1] - 1]
    y1 = np.r_[np.nan, r1[:-1]][:, None]
    for x in (0, .4, .8):
        s = np.where(np.abs(y1) > x * dv, np.sign(y1), 0)
        yield f"foelg gaarsdagen {x}", np.broadcast_to(s, (D, T)) * 1.
        yield f"imod gaarsdagen {x}", np.broadcast_to(-s, (D, T)) * 1.
    for b0, e in ((0, 6), (0, 24), (24, 54), (54, 78), (66, 78), (72, 78)):
        yield f"fast tid bar {b0}-{e}", 1. * np.broadcast_to((k >= b0 - 1) & (k < e - 1) if b0 else k < e - 1, (D, T))


def series(sym, ds, a, cost):
    """{(aktie, regel, retning, filter): netto pr. dag ved 1x} for normale og hårde omkostninger."""
    O, C = a[:, :, 0], a[:, :, 3]
    D, T = C.shape
    r = np.concatenate([O[:, 1:] / O[:, :-1] - 1, C[:, -1:] / O[:, -1:] - 1], 1)
    dc = C[:, -1]
    ma = np.r_[np.full(50, np.nan), np.convolve(dc, np.ones(50) / 50, "valid")[:-1]] if D > 51 else np.full(D, np.nan)
    trend = np.r_[np.nan, dc[:-1]] > ma
    rng = (a[:, :, 1].max(1) / a[:, :, 2].min(1) - 1)[:, None]
    v14, v120 = lagm(rng, 14)[:, 0], lagm(rng, 120)[:, 0]
    F = {"alle": np.ones(D, bool), "urolig": v14 > v120, "rolig": v14 <= v120}
    out = {}
    for navn, p in rules(a):
        p = np.nan_to_num(p)
        h = np.zeros((D, T))
        h[:, 1:] = p[:, :-1]          # handles først ved næste bars åbning
        if navn[:9] == "fast tid " and " 0-" in navn or "gaarsdagen" in navn[-14:] and navn[:5] in ("foelg", "imod "):
            h[:, 0] = p[:, 0]         # afgjort før åbning
        for rn, q in (("begge", h), ("koeb", np.maximum(h, 0)), ("short", np.minimum(h, 0)), ("medtrend", np.where(trend[:, None], np.maximum(h, 0), np.minimum(h, 0)))):
            turn = np.abs(np.diff(q, axis=1, prepend=0)).sum(1) + np.abs(q[:, -1])
            g = (q * r).sum(1)
            for fn, m in F.items():
                out[sym, navn, rn, fn] = ((np.where(m, g, 0)).astype(np.float32), (np.where(m, turn, 0)).astype(np.float32))
    return sym, ds, out, cost


def one(x):
    return series(*x)


def beregn(navn, years):
    X = load(navn, years)
    jobs = [(s, *X[s], OMK.get(s, AKTIE)[0]) for s in X]
    with ProcessPoolExecutor() as ex:
        return list(ex.map(one, jobs))


def sharpe(x):
    s = x.std()
    return x.mean() / s * 252 ** .5 if s > 0 else 0.


def main():
    laas = bool(os.environ.get("LAAST"))
    for navn in ("etf", "store"):
        R = beregn(navn, range(2016, 2027 if laas else 2024))
        days = np.array(sorted({d for x in R for d in x[1]}))
        y = np.array([date.fromordinal(d).year for d in days])
        A, Bm = y <= 2020, (y >= 2021) & (y <= 2023)
        keys, N, Hd = [], [], []
        for sym, ds, out, c in R:
            ix = np.searchsorted(days, ds)
            for k, (g, t) in out.items():
                for M, mu in ((N, 1), (Hd, HAARD)):
                    v = np.zeros(len(days), np.float32); v[ix] = g - c * mu * t; M.append(v)
                keys.append(k)
        N, Hd = np.array(N), np.array(Hd)
        sr = lambda M, m: M[:, m].mean(1) / np.maximum(M[:, m].std(1), 1e-9) * 252 ** .5
        sa, sb, ha, hb = sr(N, A), sr(N, Bm), sr(Hd, A), sr(Hd, Bm)
        print(f"\n== {navn}: {len(R)} markeder, {len(keys)} varianter; Sharpe>1 valg {(sa > 1).sum()}, begge {((sa > 1) & (sb > 1)).sum()}, begge haard {((ha > 1) & (hb > 1)).sum()}; sammenhæng valg/tjek {np.corrcoef(sa, sb)[0, 1]:.2f}")
        for i in np.argsort(-np.minimum(sa, sb))[:15]:
            print("  %s | Sharpe %.2f / %.2f haard %.2f / %.2f | pr. dag %.3f%% handler/dag %.1f" % (keys[i], sa[i], sb[i], ha[i], hb[i], 100 * N[i][A].mean(), 0))
        fam = {}
        for i, k in enumerate(keys):
            fam.setdefault((k[1], k[2]), []).append(i)
        print("  Regler med bedst snit over alle markeder (valg / tjek / haard tjek):")
        F = sorted(((np.mean(sa[ix]), np.mean(sb[ix]), np.mean(hb[ix]), k) for k, ix in fam.items()), key=lambda x: -x[0])
        for f in F[:12]:
            print("   %.2f / %.2f / %.2f %s" % f)
        # porteføljer: de bedste n i valget, højst 2 pr. marked og regel, lige meget risiko i hver
        for n in (5, 10, 20, 40, 80):
            pick, cm, cr = [], {}, {}
            for i in np.argsort(-ha):
                k = keys[i]
                if cm.get(k[0], 0) >= max(2, n // 6) or cr.get(k[1], 0) >= max(2, n // 6):
                    continue
                pick.append(i); cm[k[0]] = cm.get(k[0], 0) + 1; cr[k[1]] = cr.get(k[1], 0) + 1
                if len(pick) == n:
                    break
            w = 1 / N[pick][:, A].std(1)
            pn, ph = (w[:, None] * N[pick]).mean(0), (w[:, None] * Hd[pick]).mean(0)
            print("  portefølje top %d: Sharpe valg %.2f, tjek %.2f, haard %.2f / %.2f" % (n, sharpe(pn[A]), sharpe(pn[Bm]), sharpe(ph[A]), sharpe(ph[Bm])))


if __name__ == "__main__":
    main()
