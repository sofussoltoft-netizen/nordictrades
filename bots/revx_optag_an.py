"""Runde 34: de optagne bud med kurser fra fem andre børser (revx_optag.py).
1) Mønter uden god kurs på Binance: hvor mange glemte bud er der, når midten af de andre børser er målestokken, og hvad giver reglerne "låst" og "begge" på dem?
2) Mønter, Binance har: bliver signalet bedre, når en anden børs skal være enig? Kun samlede tal."""
import glob
import os
import warnings
from datetime import datetime, timezone

import numpy as np
from . import revolutx as rx
from .revx_snup_bbo import fremad, loebende
from .revx_snup_bbo2 import STABIL, lige
from .revx_snup_bbo3 import konto

warnings.filterwarnings("ignore"); MAPPE = "revxdata"; GROV = .005; REGLER = {"låst": (.003, .8, 7200, 9.), "hurtig": (.004, 0., 7200, 9.), "begge": (.004, .8, 14400, -.001)}
SAG = {"som regnet": (1, 0., 0.), "mellem": (2, .5, 0.), "hårdt": (3, .8, .0009)}


def laes(fil):
    z = np.load(fil, allow_pickle=False); par, moent, kilder = [*z["par"]], [*z["moent"]], [*z["kilder"]]; rv, tid = z["rv"], z["rt"][:, 1]; rm = rv.mean(2); im = {m: i for i, m in enumerate(moent)}; K = {}
    for i, k in enumerate(kilder):
        if not len(z[f"t{i}"]): continue
        v = z[f"v{i}"].astype(np.float32); sp = np.nanmedian(v[:: max(1, len(v) // 400), :, 1] / v[:: max(1, len(v) // 400), :, 0] - 1, 0); mid = v.mean(2); mid[:, ~(sp <= GROV)] = np.nan; K[k] = fremad(z[f"t{i}"], mid, tid)
    H = {p: z[f"h{i}"] for i, p in enumerate(z["hp"])}; H = {p: h[h[:, 0] > tid[0]] for p, h in H.items()}; F3 = {p: (z[f"h{i}"][:, 0] < tid[0]).sum() for i, p in enumerate(z["hp"])}
    return par, moent, im, tid, *lige(rv[:, :, 0], rv[:, :, 1]), rm, K, H, F3


def marked(par, im, tid, rm, rv0, rv1, R):
    """R[k, mønt]: kursen i USDT. Giver kursen på Revolut X, som den burde være, parrets normale halve spread og skævhed."""
    F = np.full(rm.shape, np.nan)
    for q in ("USD", "EUR"):
        b = np.nanmedian([rm[:, par.index(f"{c}/{q}")] / R[:, im[c]] for c in ("BTC", "ETH", "SOL", "XRP")], 0); b = np.array([np.median(b[max(0, k - 60):k + 1]) for k in range(len(b))])
        for j, p in enumerate(par):
            a, v = p.split("/")
            if v == q and a in im and a not in STABIL: F[:, j] = R[:, im[a]] * b
    skaev = loebende(rm / F - 1, 10800, 600); h = loebende((rv1 - rv0) / rm / 2, 10800, 600); return F * (1 + skaev), h, skaev


def main():
    for fil in sorted(glob.glob(f"{MAPPE}/opt*.npz")):
        par, moent, im, tid, bid, ask, rm, K, H, F3 = laes(fil); bi = K["binance"]; andre = [k for k in K if k != "binance"]; A = np.array([K[k] for k in andre]); n_andre = np.isfinite(A).sum(0); mid = np.nanmedian(A, 0)
        # andre børsers midte rettes for deres normale skævhed mod Binance dér, hvor begge findes, så de kan sammenlignes
        har_b = np.isfinite(bi).mean(0) > .9; har_a = np.isfinite(mid).mean(0) > .9; timer = (tid[-1] - tid[600]) / 3600; P = len(par); pm = np.array([im.get(p.split("/")[0], 0) for p in par]); valuta = np.array([p.split("/")[1] in ("USD", "EUR") and p.split("/")[0] not in STABIL for p in par])
        print("OA", os.path.basename(fil), datetime.fromtimestamp(tid[600], timezone.utc).strftime("%d/%m %H:%M"), "%d billeder, %.1f timer | mønter med god kurs på Binance %d, på de andre %d, kun på de andre %d" % (len(tid), timer, har_b.sum(), har_a.sum(), (har_a & ~har_b).sum()), "| pr. børs:", {k: int((np.isfinite(v).mean(0) > .9).sum()) for k, v in K.items()}, flush=True)
        T = [H[p][H[p][:, 3] > 0][:, :3] if p in H else np.zeros((0, 3)) for p in par]; oms = np.array([(H[p][:, 1] * H[p][:, 2]).sum() if p in H else 0. for p in par]); foer = np.array([F3.get(p, 0) for p in par])
        R1 = np.where(har_b, bi, np.nan); R2 = np.where(har_b, bi, mid); M1, h1, s1 = marked(par, im, tid, rm, bid, ask, R1); M2, h2, s2 = marked(par, im, tid, rm, bid, ask, R2); M3, h3, s3 = marked(par, im, tid, rm, bid, ask, np.where(har_b & har_a, mid, np.nan))
        g = lambda M, h, s: (np.abs(s) < .01) & (h > .0003) & (h < .02) & (ask > bid) & valuta; nye = valuta & har_a[pm] & ~har_b[pm]; gamle = valuta & har_b[pm]
        rang = lambda m, n: m & (np.argsort(np.argsort(-np.where(m, foer, -1))) < n) & (foer > 0); top = rang(gamle, 56); top20 = rang(nye, 20)                       # flest handler de tre timer før
        print("OA de 56:", " ".join(p for p, t in zip(par, top) if t)[:600]); print("OA de 20 nye:", " ".join("%s(%d)" % (p, f) for p, t, f in zip(par, top20, foer) if t), flush=True)
        for navn, maa, M, h, s in (("Binance-mønter", top, M1, h1, s1), ("de 20 nye", top20, M2, h2, s2), ("alle nye", nye, M2, h2, s2), ("56 + 20 nye", top | top20, M2, h2, s2)):
            for x in (.003, .004):
                ok = g(M, h, s) & (ask * (1 + x) < M) & maa; start = ok[601:] & ok[600:-1] & ~np.vstack([np.zeros((1, P), bool), (ok[601:] & ok[600:-1])[:-1]]); k, j = np.nonzero(start); k += 601; i60, i900 = (np.minimum(np.searchsorted(tid, tid[k] + u), len(tid) - 1) for u in (60, 900))
                if len(k): print("OA %-15s glemte salgsbud over %.1f%%: %d (%.1f i timen, %d par) | bedste bud mod vores pris efter 1 min %+.2f%%, 15 min %+.2f%% | målestokken efter 1 min %+.2f%%, 15 min %+.2f%%" % (navn, 100 * x, len(k), len(k) / timer, len(set(j)), *(100 * np.nanmean(v / ask[k, j] - 1) for v in (bid[i60, j], bid[i900, j], M[i60, j], M[i900, j]))), flush=True)
            for regel, (x, c2, frist, y0) in REGLER.items():
                ok = g(M, h, s) & (ask * (1 + x) < M) & maa
                for sag, (slip, an, geb) in SAG.items():
                    r = [konto(tid, bid, ask, M, h, ok, T, 145., c2, slip, an, geb, q, frist, y0) for q in range(5 if an else 1)]; w = np.concatenate([v[2] for v in r]); print("OA %-15s %-6s %-10s %+.2f%% (%+.3f%% i timen) | køb %.0f, pr. handel %+.2f%%, plus %.0f%%" % (navn, regel, sag, 100 * np.mean([v[0] for v in r]), 100 * np.mean([v[0] for v in r]) / timer, np.mean([v[1] for v in r]), 100 * w.mean() if len(w) else 0, 100 * (w > 0).mean() if len(w) else 0), flush=True)
        # 2) skal en anden børs være enig?
        enig = har_a[pm]
        for x in (.002, .003, .004):
            a = g(M1, h1, s1) & (ask * (1 + x) < M1) & top & enig; b = a & (ask * (1 + x / 2) < M3); c = a & ~(ask * (1 + x / 2) < M3)
            for navn, ok in (("alle", a), ("de andre er enige", b), ("de andre er uenige", c)):
                kk = ok[601:] & ok[600:-1]; start = kk & ~np.vstack([np.zeros((1, P), bool), kk[:-1]]); k, j = np.nonzero(start); k += 601
                if len(k): i60, i900 = (np.minimum(np.searchsorted(tid, tid[k] + u), len(tid) - 1) for u in (60, 900)); print("OA enighed %.1f%% %-19s %d bud | bedste bud mod vores pris efter 1 min %+.2f%%, 15 min %+.2f%% | Binance efter 1 min %+.2f%%, 15 min %+.2f%%" % (100 * x, navn, len(k), *(100 * np.nanmean(v / ask[k, j] - 1) for v in (bid[i60, j], bid[i900, j], M1[i60, j], M1[i900, j]))), flush=True)


if __name__ == "__main__":
    main()
