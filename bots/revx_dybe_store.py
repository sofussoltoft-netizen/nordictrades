"""Runde 37: faste bud lige uden for det normale spread i de par, der handles mest (BTC, ETH, SOL, XRP og USDC i dollar, euro og USDC). De har været udeladt, fordi spreadet er smalt, men der sælges for millioner om dagen.
Købsbud d under Binances kurs og salgsbud u over, begge gratis. De rammes kun, når nogen handler så stort, at ordren æder sig forbi de bedste bud. Hele kontoen i ét par ad gangen. På de 5,4 optagne timer. Kun samlede tal."""
import glob
import os
import warnings
from itertools import product

import numpy as np
from . import revolutx as rx, revx_snup_bbo2 as s2
from .revx_dybe2 import dybe2
from .revx_snup_bbo import fremad, loebende
from .revx_udgang import kol

warnings.filterwarnings("ignore"); MAPPE = "revxdata"; STORE = ("BTC", "ETH", "SOL", "XRP")
SAG = {"som regnet": (0., 3, 0., 0.), "mellem": (.5, 10, 0., 0.), "hårdt": (.8, 20, 0., .0005), "hårdt m. gebyr": (.8, 20, .0009, .0005)}      # hårdt: 2 s langsom, andre tager 80 %. Med gebyr: hvis Revolut X begynder at tage 0,09 % for faste bud


def main():
    for fil in sorted(glob.glob(f"{MAPPE}/bbo*.npz")):
        z = np.load(fil, allow_pickle=False); par, rv, tid = [*z["par"]], z["rv"], z["rt"][:, 1]
        if len(tid) < 1500: continue
        ib = {b: i for i, b in enumerate(z["bi"])}; bm = fremad(z["bt"], z["bv"].mean(2), tid); rm = rv.mean(2); H = {p: z[f"h{i}"] for i, p in enumerate(z["hp"])}; F = {}; print("DS", os.path.basename(fil), "Binance har:", [x for x in ("USDCUSDT", "EURUSDT", "BTCUSDT") if x in ib], flush=True)
        bas = {}
        for q in ("USD", "EUR"):
            b = np.nanmedian([rm[:, par.index(f"{c}/{q}")] / bm[:, ib[c + "USDT"]] for c in STORE], 0); bas[q] = np.array([np.median(b[max(0, k - 60):k + 1]) for k in range(len(b))])
        usdc = bm[:, ib["USDCUSDT"]] if "USDCUSDT" in ib else 1 / bas["USD"]
        for p in par:
            a, v = p.split("/")
            if a in STORE: F[p] = bm[:, ib[a + "USDT"]] * (bas[v] if v in bas else 1 / usdc)
            elif a == "USDC" and v in bas: F[p] = usdc * bas[v]
        midnat = np.floor(tid[0] / 86400) * 86400; t = tid - midnat; start, slut = int(t[600] * 10), int(t[-1] * 10) - 20; ix = np.clip(np.searchsorted(t, np.arange(864000) / 10, side="right") - 1, 0, len(t) - 1); sek = ix[::10]; maa = np.ones((1, 1440), bool); timer = (slut - start) / 36000; R = {}
        for p in sorted(F):
            j = par.index(p); b, a = s2.lige(rv[:, [j], 0], rv[:, [j], 1]); m = (np.nan_to_num(b, nan=np.nan) + a) / 2; sk = loebende(rm[:, [j]] / F[p][:, None] - 1, 10800, 600); h = loebende((rv[:, [j], 1] - rv[:, [j], 0]) / rm[:, [j]] / 2, 10800, 600)[:, 0]; M = (F[p] * (1 + sk[:, 0]))[ix][None].astype(np.float32); hh = np.nan_to_num(h, nan=0.)[sek][None].astype(float)
            if p not in H or len(H[p]) < 50: continue
            x = H[p] - [midnat, 0, 0, 0]; X = rx.samlet(x); X = np.c_[X, np.zeros(len(X))]; q = np.c_[x[x[:, 3] < 0][:, :3], np.zeros((x[:, 3] < 0).sum())]
            print("DS %-9s halvt spread %.4f%%, %d handler, %.0f USD i timen, målestok mod midten: median afvigelse %.4f%%" % (p, 100 * np.nanmedian(h), len(x), (x[:, 1] * x[:, 2]).sum() / (len(tid) and (tid[-1] - tid[0]) / 3600), 100 * np.nanmedian(np.abs(rm[600:, j] / (F[p] * (1 + sk[:, 0]))[600:] - 1))), flush=True)
            for d, u in product((.0002, .0003, .0004, .0006, .0008, .001, .0015, .002, .003), (.0002, 1.)):
                for K in (145., 725.):
                    for sag, (andre, lat, maker, glid) in SAG.items():
                        w = []
                        for k in range(4 if andre else 1): g = np.random.default_rng(k); y = X[g.random(len(X)) >= andre]; w.append(dybe2(*kol(y), y[:, 3].copy(), *kol(q), g.random(len(q)) >= andre, maa, M, hh, np.zeros(1), np.zeros(1), K, 1, d, 0., 0., .8 if u < 1 else 0., 14400, 9., lat, lat, maker, glid, start=start, slut=slut, a0=u if u < 1 else d))
                        R[p, d, u, K, sag] = 100 * (np.mean([v[0] for v in w]) / K - 1), np.mean([v[1] for v in w]), np.mean([v[2][3] for v in w]) / K, np.mean([v[2][6] for v in w]), -100 * np.mean([v[2][7] for v in w]) / K, np.mean([v[2][2] for v in w]) / K
            for K in (145., 725.):
                bedst = sorted({k[1:3] for k in R if k[0] == p}, key=lambda k: -R[p, *k, K, "mellem"][0])[:3]
                for d, u in bedst: print("DS %-9s %3.0f USD køb %.2f%% under, salg %s: %s" % (p, K, 100 * d, "lige så langt over" if u == 1 else "lidt over kursen", " | ".join("%s %+.2f%% (købt for %.1f x, udnyttet %.0f gange %+.2f%%, til markedet %.1f x)" % (s, *(R[p, d, u, K, s][i] for i in (0, 2, 3, 4, 5))) for s in SAG)), flush=True)


if __name__ == "__main__":
    main()
