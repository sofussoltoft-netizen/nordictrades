"""Runde 15, del 5: glemte salgsbud på de optagne bud, som en rigtig konto. Alle salgsbud er med, også dem ingen købte.
1) hvad sker der med kursen bagefter (uden antagelser om vores salg), 2) hvor længe ligger buddene, 3) en konto på 145 og 725 USD, 4) samme timer regnet som i papirforsøget (kun de bud, andre købte)."""
import glob
import os

import numpy as np
from . import revolutx as rx
from .revx_snup_bbo import fremad, loebende

MAPPE, X, OVER = "revxdata", .003, .8
STABIL = ("USDC", "USDT", "EURC", "PAXG", "XAUT", "DAI", "USDS", "PYUSD", "RLUSD", "USDG", "BTC", "ETH", "SOL", "XRP")


def lige(bid, ask):
    """Mens en stor markedsordre bliver handlet, viser Revolut X den som et bud op til 5 % på den forkerte side. Ingen andre kan handle til den kurs, så imens er der intet salgsbud, og købsbuddet er det seneste rigtige."""
    with np.errstate(all="ignore"): ok = ask > bid
    print("KRYDS %.4f%% af alle bud, %d gange med mere end 2%% på den forkerte side" % (100 * (np.isfinite(ask + bid) & ~ok).mean(), ((d := np.nan_to_num(bid / ask - 1, nan=0.) > .02)[1:] & ~d[:-1]).sum()), flush=True)
    b = np.where(ok, bid, np.nan); ix = np.maximum.accumulate(np.where(ok, np.arange(len(b))[:, None], 0), 0); return np.take_along_axis(b, ix, 0), np.where(ok, ask, np.nan)


def laes(fil):
    z = np.load(fil, allow_pickle=False); par, rv, tid = list(z["par"]), z["rv"], z["rt"][:, 1]
    ib = {b: i for i, b in enumerate(z["bi"])}; bm = fremad(z["bt"], z["bv"].mean(2), tid); rm = rv.mean(2)
    F = np.full(rm.shape, np.nan)
    for q in ("USD", "EUR"):
        b = np.nanmedian([rm[:, par.index(f"{c}/{q}")] / bm[:, ib[c + "USDT"]] for c in ("BTC", "ETH", "SOL", "XRP")], 0)
        b = np.array([np.median(b[max(0, k - 60):k + 1]) for k in range(len(b))])
        for j, p in enumerate(par):
            a, v = p.split("/")
            if v == q and a + "USDT" in ib and a not in STABIL:
                F[:, j] = bm[:, ib[a + "USDT"]] * b
    with np.errstate(all="ignore"):
        skaev = loebende(rm / F - 1, 10800, 600); h = loebende((rv[:, :, 1] - rv[:, :, 0]) / rm / 2, 10800, 600)
    H = {p: z[f"h{i}"] for i, p in enumerate(z["hp"])}
    return par, tid, *lige(rv[:, :, 0], rv[:, :, 1]), F * (1 + skaev), h, skaev, H


def konto(tid, bid, ask, M, h, ok, T, K, slip=1, andre=0., gebyr=0., seed=0, par_ok=None):
    """Sekund for sekund. ok[k, j]: salgsbuddet er glemt i billede k. Køber i billede k + slip, hvis det stadig ligger der. T[j]: andres køb (tid, kurs, mængde)."""
    rng = np.random.default_rng(seed); n, P = ask.shape; penge, ejer, siden, kost = K, np.zeros(P), np.zeros(P), np.zeros(P); koeb = salg = marked = 0; gevinst = []
    vent = {}
    nr = [np.searchsorted(t[:, 0], tid) if len(t) else None for t in T]
    for k in range(601, n):
        for j in np.flatnonzero(ejer):
            s = M[k - slip, j] * (1 + (max(OVER * h[k - slip, j], .0002) if tid[k] - siden[j] < 3600 else 0.))
            if tid[k] - siden[j] > 7200 or k == n - 1:
                y = ejer[j] * bid[k, j] * (1 - rx.TAKER); marked += 1
            else:
                y = 0.
                if bid[k, j] >= s:
                    y = ejer[j] * s * (1 - gebyr)
                elif nr[j] is not None:
                    t = T[j][nr[j][k - 1]:nr[j][k]]; t = t[t[:, 1] > s * 1.00002]
                    if len(t) and tid[k - 1] - siden[j] >= slip:
                        t = t[rng.random(len(t)) >= andre]; v = min(ejer[j], t[:, 2].sum())
                        penge += v * s * (1 - gebyr); kost[j] -= v * s * (1 - gebyr); ejer[j] -= v
                        if ejer[j] * s < .05:
                            y = ejer[j] * s; ejer[j] = 1e-12
            if y:
                penge += y; gevinst.append((y - kost[j]) / (K / 4)); ejer[j] = kost[j] = 0.; salg += 1
        for j in np.flatnonzero(ok[k - slip] & ok[k - slip - 1]) if k < n - 600 else ():
            if (par_ok is not None and not par_ok[j]) or not ask[k, j] <= ask[k - slip, j] * (1 + 1e-6) or vent.get(j, 0) > k:
                continue
            v = min(penge / (1 + rx.TAKER), K / 4 - ejer[j] * ask[k, j])
            if v > K / 40:
                if not ejer[j]:
                    siden[j] = tid[k]
                ejer[j] += v / ask[k, j]; penge -= v * (1 + rx.TAKER); kost[j] += v * (1 + rx.TAKER); koeb += 1; vent[j] = k + 5
    return penge / K - 1, koeb, salg, marked, np.array(gevinst)


def main():
    for fil in sorted(glob.glob(f"{MAPPE}/bbo*.npz")):
        par, tid, bid, ask, M, h, skaev, H = laes(fil)
        if len(tid) < 1500:
            continue
        timer = (tid[-1] - tid[600]) / 3600; mid = (bid + ask) / 2
        T = [H[p][H[p][:, 3] > 0][:, :3] if p in H else np.zeros((0, 3)) for p in par]
        oms = np.array([(H[p][:, 1] * H[p][:, 2]).sum() if p in H else 0. for p in par]) * np.isfinite(M[-1]); rang = np.argsort(np.argsort(-oms))
        with np.errstate(all="ignore"):
            grund = (np.abs(skaev) < .01) & (h > .0003) & (h < .01) & (ask > bid)
        print("S5", os.path.basename(fil), len(tid), "billeder, %.1f timer, %d par" % (timer, np.isfinite(M[-1]).sum()), flush=True)
        for x in (.002, .003, .005):
            with np.errstate(all="ignore"):
                ok = grund & (ask * (1 + x) < M)
            for navn, m in (("de 56 mest handlede", rang < 56), ("resten", (rang >= 56) & np.isfinite(M[-1])), ("alle", np.isfinite(M[-1]))):
                E, L = [], []
                for j in np.flatnonzero(m):
                    k = 601
                    while k < len(tid) - 2:
                        if ok[k, j] and ok[k - 1, j] and ask[k + 1, j] <= ask[k, j] * (1 + 1e-6):
                            z = k + 1
                            while z < len(tid) - 1 and ask[z, j] <= ask[k, j] * (1 + 1e-6): z += 1
                            t = T[j]; taget = len(t) and ((t[:, 0] > tid[z - 1] - .5) & (t[:, 0] < tid[z] + .5) & (t[:, 1] <= ask[k, j] * 1.00001)).any()
                            L.append((tid[z] - tid[k], bool(taget)))
                            fr = [np.searchsorted(tid, tid[k] + s) for s in (10, 60, 300, 900, 1800, 3600)]
                            E.append([v for i in fr for v in ((bid[i, j] / ask[k, j] - 1, mid[i, j] / ask[k, j] - 1, M[i, j] / ask[k, j] - 1) if i < len(tid) else (np.nan,) * 3)] + [M[k, j] / ask[k, j] - 1])
                            k = max(z, k + 60)
                        k += 1
                if not E:
                    print("S5   over %.1f%% %s: ingen" % (100 * x, navn)); continue
                e, l = 100 * np.array(E), np.array(L, float)
                with np.errstate(all="ignore"):
                    s = np.nanmean(e, 0); md = np.nanmedian(e, 0)
                print("S5   over %.1f%% %-20s %3d muligheder (%.1f i timen), kant %+.2f%% | ligger median %.0f s, over 5 s %.0f%%, slutter med at blive købt %.0f%% | bedste bud / midte / Binance mod købskurs efter 10 s, 1, 5, 15, 30, 60 min: %s | median: %s" % (
                    100 * x, navn, len(e), len(e) / timer, s[-1], np.median(l[:, 0]), 100 * (l[:, 0] > 5).mean(), 100 * l[:, 1].mean(),
                    "  ".join("%+.2f/%+.2f/%+.2f" % tuple(s[3 * i:3 * i + 3]) for i in range(6)), "  ".join("%+.2f/%+.2f/%+.2f" % tuple(md[3 * i:3 * i + 3]) for i in range(6))), flush=True)
        with np.errstate(all="ignore"):
            ok = grund & (ask * (1 + X) < M)
        for navn, m in (("56 par", rang < 56), ("alle par", np.isfinite(M[-1]))):
            for sag, (slip, andre, gebyr) in {"som regnet": (1, 0., 0.), "3 s langsom": (3, 0., 0.), "andre tager 80 %": (1, .8, 0.), "hårdt": (2, .8, .0009)}.items():
                for K in (145., 725.):
                    r = [konto(tid, bid, ask, M, h, ok, T, K, slip, andre, gebyr, s, m) for s in range(3 if andre else 1)]
                    g = np.concatenate([v[4] for v in r])
                    print("S5   konto %.0f %-8s %-17s i alt %+.2f%% (%+.3f%% i timen) | køb %.0f, solgt %.0f, heraf til bedste bud til sidst eller efter 2 t %.0f | pr. handel %+.2f%%, median %+.2f%%, plus %.0f%%, værst %+.2f%%" % (
                        K, navn, sag, 100 * np.mean([v[0] for v in r]), 100 * np.mean([v[0] for v in r]) / timer, *[np.mean([v[i] for v in r]) for i in (1, 2, 3)],
                        *(100 * f(g) if len(g) else 0 for f in (np.mean, np.median, lambda y: (y > 0).mean(), np.min))), flush=True)
        # samme timer som papirforsøget: kun de salgsbud, andre købte
        t0 = tid[0]; N = int((tid[-1] - t0) * 10); ix = np.searchsorted(tid - t0, np.arange(N) / 10, side="right") - 1; js = np.flatnonzero((rang < 56) & np.isfinite(M[-1]))
        MM = np.full((len(js), N), np.nan, np.float32); MM[:] = M[np.maximum(ix, 0)][:, js].T; sek = np.searchsorted(tid - t0, np.arange(N // 10 + 1), side="right") - 1
        with np.errstate(all="ignore"):
            hh = np.where(np.isfinite(h[np.maximum(sek, 0)][:, js]) & grund[np.maximum(sek, 0)][:, js], h[np.maximum(sek, 0)][:, js], 0.).T
        MM[~np.isfinite(MM)] = 1e-9
        koeb = np.concatenate([np.c_[T[j] - [t0, 0, 0], np.full(len(T[j]), i)] for i, j in enumerate(js)]); koeb = koeb[np.argsort(koeb[:, 0], kind="stable")]
        Y = np.concatenate([np.c_[(s := rx.samlet(H[par[j]] - [t0, 0, 0, 0])), np.full(len(s), i)] for i, j in enumerate(js)]); Y = Y[np.argsort(Y[:, 0], kind="stable")]
        kol = lambda x: (x[:, 0].copy(), x[:, -1].astype(np.int64), x[:, 1].copy(), x[:, 2].copy())
        for navn, (andre, *a) in (("som regnet", rx.NORMAL), ("hårdt", rx.HAARDT)):
            for K in (145., 725.):
                y = Y[np.random.default_rng(0).random(len(Y)) >= andre]
                r = rx.glemte(*kol(koeb), *kol(y), y[:, 3].copy(), MM, np.full(len(js), 2e-4), hh, np.zeros(len(js)), K, *a, start=6100, slut=N - 20)
                print("S5   papirforsøgets metode %.0f %-10s i alt %+.2f%% (%+.3f%% i timen) | handler %d, omsat %.1fx" % (K, navn, 100 * (r[0] / K - 1), 100 * (r[0] / K - 1) / timer, r[1], r[2] / K), flush=True)


if __name__ == "__main__":
    main()
