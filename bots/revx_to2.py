"""Runde 35: samme mønt i dollar og euro på Revolut X, regnet som en konto på de optagne bud.
Køb i den valuta, hvor salgsbuddet er billigst, og sælg straks i den anden, når forskellen er større end gebyrerne (0,09 % hver vej). Ingen kursrisiko, men pengene flytter sig mellem dollar og euro, så begge skal holdes ved lige.
Købet sker først i næste billede (ca. 1 sekund), og kun hvis buddet stadig er der; salget i billedet efter til den pris, der så er. Størrelsen på buddene kendes ikke, så den afprøves med flere lofter. Kun samlede tal."""
import glob
import os

import numpy as np

MAPPE, GEB = "revxdata", .0009
STABIL = {"USDC", "USDT", "EURC", "PAXG", "XAUT", "DAI", "USDS", "PYUSD", "RLUSD", "USDG"}


def konto(E, K, graense, loft, salg_om=1, andel=1.):
    """E: hændelser i tidsorden (k, mønt, retning, g). ask, bid i dollar pr. mønt og valuta: [2][mønt, k]; 0 = dollar, 1 = euro."""
    pung = np.array([K / 2, K / 2]); n = 0; tabt = 0; gev = []
    for k, c, v, g in E:                                                             # v: valutaen, der købes i
        if g < graense or k + 1 + salg_om >= T: continue
        if not (ASK[v][c, k + 1] <= ASK[v][c, k] * (1 + 1e-6)): tabt += 1; continue   # buddet er væk
        x = min(pung[v] / (1 + GEB), loft, andel * K)
        if x < 1: continue
        b = BID[1 - v][c, k + 1 + salg_om]
        if not b > 0: continue
        m = x / ASK[v][c, k + 1]; pung[v] -= x * (1 + GEB); f = m * b * (1 - GEB); pung[1 - v] += f; n += 1; gev.append(f / (x * (1 + GEB)) - 1)
    skaev = abs(pung[0] - pung[1]) / 2
    return pung.sum() - skaev * (2 * GEB) - K, n, tabt, skaev, np.array(gev)


for fil in sorted(glob.glob(f"{MAPPE}/bbo*.npz")):
    z = np.load(fil, allow_pickle=False); par, rv, tid = list(z["par"]), z["rv"], z["rt"][:, 1]
    if len(tid) < 1500: continue
    T = len(tid); rm = rv.mean(2); timer = (tid[-1] - tid[0]) / 3600
    fx = np.nanmedian([rm[:, par.index(f"{c}/USD")] / rm[:, par.index(f"{c}/EUR")] for c in ("BTC", "ETH", "SOL", "XRP")], 0)
    # kursen mellem dollar og euro skal selv kunne handles: afstanden mellem de fire store mønters skøn viser, hvor sikker den er
    sp = np.nanstd([rm[:, par.index(f"{c}/USD")] / rm[:, par.index(f"{c}/EUR")] / fx for c in ("BTC", "ETH", "SOL", "XRP")], 0)
    H = {p: z[f"h{i}"] for i, p in enumerate(z["hp"])}
    S = sorted({p.split("/")[0] for p in par if p.endswith("/USD") and p.split("/")[0] + "/EUR" in par} - STABIL)
    BID = [np.array([rv[:, par.index(f"{c}/USD"), 0] for c in S]), np.array([rv[:, par.index(f"{c}/EUR"), 0] * fx for c in S])]
    ASK = [np.array([rv[:, par.index(f"{c}/USD"), 1] for c in S]), np.array([rv[:, par.index(f"{c}/EUR"), 1] * fx for c in S])]
    print("T2", os.path.basename(fil), "%.1f timer, %d billeder, %d mønter | eurokursens usikkerhed %.4f%%" % (timer, T, len(S), 100 * np.nanmedian(sp)), flush=True)
    oms = {p: (h[:, 1] * h[:, 2]).sum() / timer * 24 for p, h in H.items()}
    E, vis = [], []
    for c, navn in enumerate(S):
        for v in (0, 1):
            with np.errstate(all="ignore"): g = np.nan_to_num(BID[1 - v][c] * (1 - GEB) / (ASK[v][c] * (1 + GEB)) - 1, nan=-1.)
            pos = g > 0; k = 0
            while k < T - 3:
                if pos[k]:
                    n = k
                    while n < T - 1 and pos[n]: n += 1
                    E.append((k, c, v, g[k])); mm = g[k:n].max()
                    kp = navn + ("/USD" if v == 0 else "/EUR"); t = H.get(kp, np.zeros((0, 4))); q = t[(t[:, 0] > tid[k] - 1) & (t[:, 0] < tid[n] + 1) & (t[:, 3] > 0)]
                    if mm > .001: vis.append((navn, "dollar" if v == 0 else "euro", 100 * g[k], 100 * mm, tid[n] - tid[k], (q[:, 1] * q[:, 2]).sum(), oms.get(navn + "/USD", 0), oms.get(navn + "/EUR", 0)))
                    # samme bud tælles igen hvert 10. sekund, hvis det bliver liggende (vi kan købe mere, hvis der er mere)
                    k = n
                k += 1
    E.sort()
    print("T2 hændelser over 0 netto: %d | over 0,05%%: %d | 0,1%%: %d | 0,2%%: %d | mønter med mindst én over 0,1%%: %d" % (len(E), sum(e[3] > .0005 for e in E), sum(e[3] > .001 for e in E), sum(e[3] > .002 for e in E), len({e[1] for e in E if e[3] > .001})))
    for r in sorted(vis, key=lambda r: -r[3])[:45]: print("T2 over 0,1%%: %-7s køb i %-6s først %+.2f%% højst %+.2f%% i %.0f s | andre købte for %.0f USD | omsætning pr. dag %.0f/%.0f USD" % r)
    for K in (145., 725.):
        for graense in (0., .0002, .0005, .001):
            ud = []
            for loft in (10., 25., 75., 200.):
                a, n, tabt, skaev, gg = konto(E, K, graense, loft); a2 = konto(E, K, graense, loft, 0)[0]
                uden = konto([e for e in E if e[3] < .01], K, graense, loft)[0]
                ud.append("loft %3.0f: %+.2f%% (%d køb, %d væk, snit %+.3f%%, plus %.0f%%, skæv %.0f; straks %+.2f%%; uden de vildeste %+.2f%%)" % (loft, 100 * a / K, n, tabt, 100 * gg.mean() if n else 0, 100 * (gg > 0).mean() if n else 0, skaev, 100 * a2 / K, 100 * uden / K))
            print("T2 konto %3.0f USD, grænse %.2f%% | " % (K, 100 * graense) + " | ".join(ud), flush=True)
