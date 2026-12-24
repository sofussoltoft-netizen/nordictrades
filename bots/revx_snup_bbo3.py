"""Runde 31: slår regnestykket på handler til, når vi ser på de rigtige bud? På de optagne bud (alle par, hvert sekund):
A) Hvor mange af de "glemte" salgsbud, regnestykket køber, lå faktisk synligt i ordrebogen, før de blev købt? Et bud, der blev lagt og købt i samme sekund, kan vi ikke nå.
B) De tre låste regler som rigtig konto på de rigtige bud (også dem, ingen købte), og samme timer regnet på handlerne som i papirforsøget."""
import glob
import json
import os
import pickle
import time
import urllib.request
import warnings
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone

import numpy as np
from . import revolutx as rx
from . import revolutx_ny as ny
from .revx_snup_bbo2 import laes

warnings.filterwarnings("ignore"); MAPPE = "revxdata"; REGLER = {"låst": (.003, .8, 0, 7200, 9.), "hurtig": (.004, 0., 0, 7200, 9.), "vild": (.004, 0., 1, 7200, 9.), "begge": (.004, .8, 1, 14400, -.001)}


def sving(moent, t0, t1):
    """Højeste mod laveste kurs de seneste 24 timer, kendt ved udgangen af hvert minut fra t0 til t1."""
    n = int((t1 - t0) // 60) + 1441; x = np.full((2, n), np.nan); a = int(t0 // 60 - 1440) * 60000
    for k in range(0, n, 1000):
        for f in range(4):
            try:
                r = json.load(urllib.request.urlopen(urllib.request.Request(f"https://data-api.binance.vision/api/v3/klines?symbol={moent}USDT&interval=1m&startTime={a + k * 60000}&limit=1000", headers={"User-Agent": "Mozilla/5.0"}), timeout=20)); break
            except OSError: time.sleep(1 + f); r = []
        for q in r:
            i = (q[0] - a) // 60000
            if 0 <= i < n: x[:, i] = float(q[2]), float(q[3])
    v = np.lib.stride_tricks.sliding_window_view(x, 1440, 1); return np.nanmax(v[0], 1) / np.nanmin(v[1], 1) - 1


def konto(tid, bid, ask, M, h, ok, T, K, c2, slip=1, andre=0., gebyr=0., seed=0, frist=7200, y0=9.):
    rng = np.random.default_rng(seed); n, P = ask.shape; penge, ejer, siden, kost, vent = K, np.zeros(P), np.zeros(P), np.zeros(P), np.zeros(P); koeb = 0; g = []; nr = [np.searchsorted(t[:, 0], tid) for t in T]; maade = [0, 0, 0]
    for k in range(601, n):
        for j in np.flatnonzero(ejer):
            s = M[k - slip, j] * (1 + (max(c2 * h[k - slip, j], .0002) if tid[k] - siden[j] < frist / 2 else 0.)); y = 0.
            if tid[k] - siden[j] > frist or k == n - 1 or not s > 0: y = ejer[j] * bid[k, j] * (1 - rx.TAKER); maade[2] += 1
            elif bid[k, j] >= s: y = ejer[j] * bid[k, j] * (1 - rx.TAKER); maade[1] += 1             # vores salgsbud rammer et købsbud med det samme: øjeblikkelig handel
            elif y0 < 1 and tid[k - slip] > siden[j] and min(bid[k - slip, j] / M[k - slip, j], bid[k - slip - 1, j] / M[k - slip - 1, j], bid[k, j] / M[k - slip, j]) > 1 + y0: y = ejer[j] * bid[k, j] * (1 - rx.TAKER); maade[1] += 1
            else:
                t = T[j][nr[j][k - 1]:nr[j][k]]; t = t[t[:, 1] > s * 1.00002]
                if len(t) and tid[k - 1] - siden[j] >= slip:
                    t = t[rng.random(len(t)) >= andre]; v = min(ejer[j], t[:, 2].sum()); penge += v * s * (1 - gebyr); kost[j] -= v * s * (1 - gebyr); ejer[j] -= v
                    if ejer[j] * s < .05: y = max(ejer[j] * s, 1e-9); maade[0] += 1
            if y: penge += y; g.append((y - kost[j]) / (K / 4)); ejer[j] = kost[j] = 0.
        for j in np.flatnonzero(ok[k - slip] & ok[k - slip - 1]) if k < n - 600 else ():
            if not ask[k, j] <= ask[k - slip, j] * (1 + 1e-6) or vent[j] > k: continue
            v = min(penge / (1 + rx.TAKER), K / 4 - ejer[j] * ask[k, j])
            if v > K / 40:
                if not ejer[j]: siden[j] = tid[k]
                ejer[j] += v / ask[k, j]; penge -= v * (1 + rx.TAKER); kost[j] += v * (1 + rx.TAKER); koeb += 1; vent[j] = k + 5
    return penge / K - 1, koeb, np.array(g), maade


def main():
    for fil in sorted(glob.glob(f"{MAPPE}/bbo*.npz")):
        par, tid, bid, ask, M, h, skaev, H = laes(fil)
        if len(tid) < 1500: continue
        timer = (tid[-1] - tid[600]) / 3600; paa = np.isfinite(M[-1]); T = [H[p][H[p][:, 3] > 0][:, :3] if p in H else np.zeros((0, 3)) for p in par]; P = len(par)
        dag = str(datetime.fromtimestamp(tid[0], timezone.utc).date()); oms = np.zeros(P)
        kendt = f"{MAPPE}/2026-12-21.pkl"                                                              # gårsdagens 56 mest handlede par, hvis de ligger i cachen; ellers spørges Revolut X om omsætningen
        if os.path.exists(kendt): oms = np.isin(par, list(pickle.load(open(kendt, "rb")))).astype(float)
        else:
            for j in np.flatnonzero(paa):
                try: oms[j] = rx.omsaetning(par[j], dag)
                except Exception as e: print("B3 ingen omsætning", par[j], repr(e)[:80])
        rang = np.argsort(np.argsort(-oms)); top = paa & (oms > 0) if os.path.exists(kendt) else paa & (rang < 56); moent = [p.split("/")[0] for p in par]; ms = sorted({m for m, a in zip(moent, paa) if a})
        with ThreadPoolExecutor(8) as ex: S = dict(zip(ms, ex.map(lambda m: sving(m, tid[0], tid[-1]), ms)))
        mi = np.clip(((tid - tid[0]) // 60).astype(int) - 1, 0, None); SV = np.array([S[m][np.minimum(mi, len(S[m]) - 1)] if a else np.zeros(len(tid)) for m, a in zip(moent, paa)]).T; vild = SV >= .15
        grund = (np.abs(skaev) < .01) & (h > .0003) & (h < .04) & (ask > bid); print("B3", os.path.basename(fil), datetime.fromtimestamp(tid[600], timezone.utc).strftime("%d/%m %H:%M"), "%d billeder, %.1f timer, %d par, heraf vilde på et tidspunkt %d (uden for de 56: %d): %s" % (len(tid), timer, paa.sum(), (vild.any(0) & paa).sum(), (vild.any(0) & paa & ~top).sum(), " ".join(p for p, v in zip(par, vild.any(0) & paa) if v)), flush=True)
        # A) var buddet synligt, før det blev købt?
        for x in (.003, .004, .006):
            for navn, m in (("top 56", top), ("vilde uden for", paa & ~top), ("resten, ikke vilde", paa & ~top)):
                U = []
                for j in np.flatnonzero(m):
                    t = T[j]; sidst = -99.
                    for a, p, q in t:
                        k = np.searchsorted(tid, a - .3, side="right") - 1; k2 = np.searchsorted(tid, a - 1.05, side="right") - 1
                        if k2 < 600 or not (grund[k, j] and M[k, j] > p * (1 + x) and M[k2, j] > p * (1 + x)) or (navn != "top 56" and vild[k, j] != (navn == "vilde uden for")): continue
                        i60 = min(np.searchsorted(tid, a + 60), len(tid) - 1); i900 = min(np.searchsorted(tid, a + 900), len(tid) - 1)
                        U.append((ask[k, j] <= p * (1 + 2e-6), ask[k2, j] <= p * (1 + 2e-6), a - sidst > 5, p * q, 100 * (M[k, j] / p - 1), 100 * (bid[i60, j] / p - 1), 100 * (M[i60, j] / p - 1), 100 * (bid[i900, j] / p - 1), 100 * (ask[k, j] / p - 1))); sidst = a
                if not U: print("B3 A over %.1f%% %-18s ingen" % (100 * x, navn)); continue
                u = np.array(U, float); n = u[:, 2] > 0; s = u[:, 0] > 0; f = lambda a: "ingen" if not len(a) else "kant %+.2f%%, efter 1 min bud %+.2f%% / Binance %+.2f%%, efter 15 min bud %+.2f%%" % tuple(np.nanmean(a[:, i]) for i in (4, 5, 6, 7))
                print("B3 A over %.1f%% %-18s %d køb (%.1f i timen), %.0f USD | synlige 0,3 s før: %.0f%% (%.0f%% af pengene), 1 s før: %.0f%% | synlige: %s | usynlige: %s, bedste salgsbud lå %+.2f%% over" % (100 * x, navn, n.sum(), n.sum() / timer, u[:, 3].sum(), 100 * s[n].mean(), 100 * u[s, 3].sum() / u[:, 3].sum(), 100 * u[n, 1].mean(), f(u[n & s]), f(u[n & ~s]), np.nanmean(u[n & ~s, 8]) if (n & ~s).any() else 0), flush=True)
        TS = [H[p][H[p][:, 3] < 0][:, :3] if p in H else np.zeros((0, 3)) for p in par]
        for x in (-.001, .003):
            for navn, m in (("top 56", top), ("andre par", paa & ~top)):
                U = []
                for j in np.flatnonzero(m):
                    sidst = -99.
                    for a, p, q in TS[j]:
                        k = np.searchsorted(tid, a - .3, side="right") - 1; k2 = np.searchsorted(tid, a - 1.05, side="right") - 1
                        if k2 < 600 or not (grund[k, j] and p > M[k, j] * (1 + x) and p > M[k2, j] * (1 + x)): continue
                        U.append((bid[k, j] >= p * (1 - 2e-6), a - sidst > 5, p * q)); sidst = a
                if U: u = np.array(U, float); print("B3 A2 købsbud mindst %+.1f%% mod Binance, %-10s %d salg (%.1f i timen) | synlige 0,3 s før: %.0f%% (%.0f%% af pengene)" % (100 * x, navn, (u[:, 1] > 0).sum(), (u[:, 1] > 0).sum() / timer, 100 * u[u[:, 1] > 0, 0].mean(), 100 * u[u[:, 0] > 0, 2].sum() / u[:, 2].sum()), flush=True)
        # B) konto på de rigtige bud
        for navn, (x, c2, w, frist, y0) in REGLER.items():
            ok = grund & (ask * (1 + x) < M) & (top | (vild if w else False)) & paa
            for sag, (slip, andre, gebyr) in {"som regnet": (1, 0., 0.), "mellem": (2, .5, 0.), "hårdt": (3, .8, .0009)}.items():
                r = [konto(tid, bid, ask, M, h, ok, T, 145., c2, slip, andre, gebyr, s, frist, y0) for s in range(5 if andre else 1)]; g = np.concatenate([v[2] for v in r])
                print("B3 B rigtige bud  %-6s %-10s i alt %+.2f%% (%+.3f%% i timen) | køb %.0f, solgt til købere/købsbud/til sidst %s | pr. handel %+.2f%%, median %+.2f%%, plus %.0f%%, værst %+.2f%%" % (navn, sag, 100 * np.mean([v[0] for v in r]), 100 * np.mean([v[0] for v in r]) / timer, np.mean([v[1] for v in r]), "/".join("%.0f" % np.mean([v[3][i] for v in r]) for i in range(3)), *(100 * f(g) if len(g) else 0 for f in (np.mean, np.median, lambda y: (y > 0).mean(), np.min))), flush=True)
        t0 = tid[0]; N = int((tid[-1] - t0) * 10); ix = np.searchsorted(tid - t0, np.arange(N) / 10, side="right") - 1; sek = np.maximum(np.searchsorted(tid - t0, np.arange(N // 10 + 1), side="right") - 1, 0); js = np.flatnonzero(top | (vild.any(0) & paa)); MM = M[np.maximum(ix, 0)][:, js].T.astype(np.float32); MM[~np.isfinite(MM)] = 1e-9; hh = np.where(np.isfinite(h[sek][:, js]) & grund[sek][:, js], h[sek][:, js], 0.).T
        koeb = np.concatenate([np.c_[T[j] - [t0, 0, 0], np.full(len(T[j]), i)] for i, j in enumerate(js)]); koeb = koeb[np.argsort(koeb[:, 0], kind="stable")]; jk = js[koeb[:, 3].astype(int)]; k_ = np.clip(np.searchsorted(tid - t0, koeb[:, 0] - .3, side="right") - 1, 0, None); syn = ask[k_, jk] <= koeb[:, 1] * (1 + 2e-6)
        TS = [H[p][H[p][:, 3] < 0][:, :3] if p in H else np.zeros((0, 3)) for p in par]; saelg = np.concatenate([np.c_[TS[j] - [t0, 0, 0], np.full(len(TS[j]), i)] for i, j in enumerate(js)]); saelg = saelg[np.argsort(saelg[:, 0], kind="stable")]
        Y = np.concatenate([np.c_[(s := rx.samlet(H[par[j]] - [t0, 0, 0, 0])), np.full(len(s), i)] for i, j in enumerate(js) if par[j] in H]); Y = Y[np.argsort(Y[:, 0], kind="stable")]; kol = lambda x: (x[:, 0].copy(), x[:, -1].astype(np.int64), x[:, 1].copy(), x[:, 2].copy())
        for navn, (x, c2, w, frist, y0) in REGLER.items():
            m = top[jk] | (vild[k_, jk] if w else False)
            for ekstra, mm in (("", m), (", kun synlige", m & syn)):
                for sag, (andre, *a) in (("som regnet", rx.NORMAL), ("mellem", (.5, 10, 20, 0., 0.)), ("hårdt", rx.HAARDT)):
                    q = [ny.glemte(*kol(koeb[mm]), *kol(saelg[g.random(len(saelg)) >= andre]), *kol(y), y[:, 3].copy(), MM, hh, np.zeros(len(js)), 145., *a, x, c2, frist, y0, start=6100, slut=N - 20) for g, y in ((g, Y[g.random(len(Y)) >= andre]) for g in map(np.random.default_rng, range(5 if andre else 1)))]
                    print("B3 B regnestykket %-6s %-10s i alt %+.2f%% (%+.3f%% i timen) | handler %.0f%s" % (navn, sag, 100 * (np.mean([v[0] for v in q]) / 145 - 1), 100 * (np.mean([v[0] for v in q]) / 145 - 1) / timer, np.mean([v[1] for v in q]), ekstra), flush=True)


if __name__ == "__main__":
    main()
