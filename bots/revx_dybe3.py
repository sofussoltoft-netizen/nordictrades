"""Runde 59: som revx_dybe2, men uden regnefejlen. Falder kursen på Binance under vores bud, blev det før altid regnet som købt, også når andre på Revolut X stadig bød mere end os. Her tre udgaver: 0 som før, 1 budet tages, og mønten sælges straks med tab, 2 budet tages kun, hvis seneste salg på Revolut X også er nede ved vores bud.
Runde 36, del 2: prøver at få de dybe købsbud til at falde. Som del 1, men så tæt på en rigtig bot som muligt:
- Botten flytter højst ét bud pr. 0,1 sekund (Revolut X tillader 10 i sekundet) og det, der haster mest, først. Den ser kursen forsinket.
- Ligger et bud for højt, fordi kursen lige er faldet på Binance, tager andre det altid (0,11 % + halvdelen af Binances spread over kursen).
- Mønten sælges kun til folk, der faktisk købte dyrere, eller til et købsbud, nogen faktisk solgte til. Ellers til markedspris, og aldrig til mere end den seneste kurs, nogen fik for et salg på Revolut X.
- N bud ad gangen med pengene delt ligeligt. Hvilke par? De mest handlede, eller dem, hvor nogen har solgt dybt de seneste timer.
Kun de 24 dage, valget må se (SET=laast for de andre, ÉN gang, når reglen er valgt). Kun samlede tal."""
import os
import pickle
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor

import numba as nb
import numpy as np
from . import revolutx as rx
from .revx_streng import SAG
from .revx_uden import periode
from .revx_udgang import klar, kol

MAPPE = "revxdata"; GROV = .005
# navn: (par, N bud, dybde, halve spreads, valg efter salg de seneste timer (halveringstid i timer, 0 = nej), udgang: over, levetid, købsbud, ekstra forsinkelse i 0,1 s)
GRUND = dict(par="alle", N=80, d=.005, c=0., hl=0., c2=.8, T=14400, y=-.001, ekstra=0)
UDG = {"grund": {}, **{"d %.2f%%" % (100 * d): dict(d=d) for d in (.0025, .003, .004, .006, .0075, .01)}, **{"c %.1f" % c: dict(c=c) for c in (1., 1.5, 2.)}, "kun top": dict(par="top", N=56), "kun vilde": dict(par="vilde", N=30),
       **{"N %d aktive" % n: dict(N=n, hl=6.) for n in (10, 20, 40, 80)}, "N 20 mest handlede": dict(N=20), "N 40 mest handlede": dict(N=40), "midt": dict(c2=0., T=7200), "midt 30 min": dict(c2=0., T=1800), "uden købsbud": dict(y=9.),
       "5 s langsommere": dict(ekstra=50), "20 s langsommere": dict(ekstra=200), "60 s langsommere": dict(ekstra=600), "N 20 aktive, d 0,75%": dict(N=20, hl=6., d=.0075), "N 20 aktive, d 0,4%": dict(N=20, hl=6., d=.004), "N 10 aktive, d 1%": dict(N=10, hl=6., d=.01), "N 20 aktive, 5 s": dict(N=20, hl=6., ekstra=50)}
if os.environ.get("NET"):                            # finere net omkring det bedste fra første omgang (få bud, dybt nede, hvor nogen lige har solgt dybt)
    UDG = {"N%d d%.2f hl%g" % (n, 100 * d, h): dict(N=n, d=d, hl=h) for n in (5, 10) for d in (.0075, .01, .015, .02) for h in (1., 6., 24.)}


@nb.njit(cache=True)
def dybe2(t2, w2, p2, q2, s2, t3, w3, p3, q3, med, maa, M, H, bs, kt, K, N, d, c, hl, c2, T, y, latb, lat, maker, glid, udn=0, taker=.0009, start=108000, slut=rx.TRIN - 610, a0=.0002):
    """med[l]: når andre os ved dette salg (konkurrenter)? maa[j, minut]: må vi have et bud?"""
    P = M.shape[0]; stk = K / N; ejer, siden, salg, brugt, bud, bundet, vent, sidste, sidst_t = np.zeros(P), np.zeros(P), np.zeros(P), np.zeros(P), np.zeros(P), np.zeros(P), np.zeros(P), np.zeros(P), np.full(P, -1e9)
    penge, n, k, l = K, 0, 0, 0; res = np.zeros(P); V = np.zeros(9); score = np.zeros(P); valgt = np.zeros(P, np.bool_); fald = .5 ** (1 / (60 * hl)) if hl > 0 else 1.
    while k < len(t2) and t2[k] * 10 < start: k += 1
    while l < len(t3) and t3[l] * 10 < start:
        j = w3[l]; g = int(t3[l] * 10)
        if p3[l] < M[j, max(g - latb, 0)] * (1 - d) and M[j, max(g - latb, 0)] > 0: score[j] += 1.
        sidste[j] = p3[l]; sidst_t[j] = g; l += 1
    for g in range(start, slut + 1):
        nu = g // 10; mi = nu // 60 - 1
        if g % 600 == 0:                                                              # hvert minut: hvilke par må have et bud?
            score *= fald; valgt[:] = False; m2 = 0
            if hl > 0:
                for z in np.argsort(-score):
                    if maa[z, mi] and score[z] > .05 and m2 < N: valgt[z] = True; m2 += 1
            for z in range(P):
                if maa[z, mi] and not valgt[z] and m2 < N: valgt[z] = True; m2 += 1
        vig, hvem, saelg = 0., -1, False; ib = 0.
        for j in range(P):
            ib += bundet[j]
        for j in range(P):
            if not (valgt[j] or bundet[j] > 0 or ejer[j] > 0): continue
            m = M[j, g - latb]; h = H[j, (g - latb) // 10]
            if ejer[j] > 0 and (g - siden[j] > T * 10 or g == slut):
                x = M[j, g] * (1 - max(H[j, nu], .0005))
                if g - sidst_t[j] < 18000: x = min(x, sidste[j])
                v = ejer[j] * x * (1 - taker); V[2] += v; penge += v; res[j] += v; ejer[j] = salg[j] = brugt[j] = 0.
            ok = valgt[j] and h > 0 and nu < rx.S - 3600 and stk - brugt[j] > .2 * stk; z = 0.
            if ok:
                b = m * (1 - max(d, c * h))
                if bundet[j] <= 0: z = 1. if g >= vent[j] and penge - ib > .2 * stk else 0.
                elif bud[j] > b * 1.0005: z = 2. + 1e3 * (bud[j] / b - 1)
                elif bud[j] < b * .999: z = .5
            elif bundet[j] > 0: z = 1.5
            if z > vig: vig, hvem, saelg = z, j, False
            if ejer[j] > 0:
                a = M[j, g - lat] * (1 + (max(c2 * H[j, (g - lat) // 10], a0) if g - siden[j] < T * 5 else 0.)); z = 0.
                if salg[j] <= 0: z = 1.6 if g >= siden[j] + lat else 0.
                elif salg[j] < a * .9997: z = 1.9 + 1e3 * (a / salg[j] - 1)
                elif salg[j] > a * 1.0006: z = .9
                if z > vig: vig, hvem, saelg = z, j, True
        if hvem >= 0:
            j = hvem; V[4] += 1
            if saelg:
                a = M[j, g - lat] * (1 + (max(c2 * H[j, (g - lat) // 10], a0) if g - siden[j] < T * 5 else 0.)); V[5] += salg[j] <= 0; salg[j] = np.ceil(a / kt[j] - 1e-9) * kt[j] if kt[j] > 0 else a
            else:
                h = H[j, (g - latb) // 10]; ib -= bundet[j]; ny_ = bundet[j] <= 0; bundet[j] = bud[j] = 0.
                if valgt[j] and h > 0 and nu < rx.S - 3600:
                    b = M[j, g - latb] * (1 - max(d, c * h)); b = np.floor(b / kt[j] + 1e-9) * kt[j] if kt[j] > 0 else b; v = min((penge - ib) / (1 + maker), stk - brugt[j])
                    if v > .2 * stk and b > 0: bundet[j] = v; bud[j] = b; V[5] += ny_
        for j in range(P):                                                            # kursen er faldet under vores bud: andre tager det altid
            if bundet[j] > 0 and bud[j] > M[j, g] * (1 + bs[j] / 2 + .0011):
                if udn == 2 and not (g - sidst_t[j] < 6000 and sidste[j] <= bud[j] * 1.001):      # andre på Revolut X byder mere end os: ingen sælger til os
                    bundet[j] = bud[j] = 0.; vent[j] = g + latb; continue
                if udn == 1:
                    v = bundet[j]; tab = v * (1 + maker) - v / bud[j] * M[j, g] * (1 - max(H[j, nu], .0005)) * (1 - taker); penge -= tab; res[j] -= tab; bundet[j] = 0.; vent[j] = g + latb; n += 1; V[6] += 1; V[7] += v * (1 - M[j, g] / bud[j]); continue
                if ejer[j] <= 0: siden[j] = g
                v = bundet[j]; ejer[j] += v / bud[j]; brugt[j] += v; penge -= v * (1 + maker); res[j] -= v * (1 + maker); bundet[j] = 0.; vent[j] = g + latb; n += 1; V[6] += 1; V[7] += v * (1 - M[j, g] / bud[j])
        while k < len(t2) and t2[k] * 10 < g + 1:
            j = w2[k]
            if s2[k] > 0 and ejer[j] > 0 and salg[j] > 0 and p2[k] > salg[j] * (1 + 2e-5):
                v = min(ejer[j], q2[k]); ejer[j] -= v; V[0] += v * salg[j]; penge += v * salg[j] * (1 - maker); res[j] += v * salg[j] * (1 - maker)
                if ejer[j] * salg[j] < .02: penge += ejer[j] * salg[j] * .99; res[j] += ejer[j] * salg[j] * .99; ejer[j] = salg[j] = brugt[j] = 0.
            k += 1
        while l < len(t3) and t3[l] * 10 < g + 1:
            j = w3[l]; sidste[j] = p3[l]; sidst_t[j] = g; m = M[j, g - latb]
            if m > 0 and p3[l] < m * (1 - d): score[j] += 1.
            if med[l]:
                if bundet[j] > 0 and p3[l] < bud[j] * (1 - 2e-5):
                    v = min(bundet[j], q3[l] * bud[j])
                    if ejer[j] <= 0: siden[j] = g
                    ejer[j] += v / bud[j]; brugt[j] += v; penge -= v * (1 + maker); res[j] -= v * (1 + maker); bundet[j] -= v; n += 1; V[3] += v; V[8] += v * (M[j, min(g + 600, slut)] / bud[j] - 1); vent[j] = g + latb
                    if bundet[j] < .02: bundet[j] = 0.
                elif ejer[j] > 0 and y < 1 and g - siden[j] >= lat and p3[l] > max(M[j, g - lat - 1], M[j, g - lat - 10]) * (1 + y):
                    v = min(ejer[j], q3[l]); ejer[j] -= v; e = v * p3[l] * (1 - glid) * (1 - taker); V[1] += v * p3[l]; penge += e; res[j] += e
                    if ejer[j] * p3[l] < .02: penge += ejer[j] * p3[l] * .99; res[j] += ejer[j] * p3[l] * .99; ejer[j] = salg[j] = brugt[j] = 0.
            l += 1
    return penge, n, V, res


def en(a):
    dag, udg = a
    r, q, X, M, bs, sp, kt, moent = klar(dag); fr = int(dag.replace("-", "")); H = pickle.load(open(f"{MAPPE}/{dag}.pkl", "rb")); B = pickle.load(open(f"{MAPPE}/m{dag}.pkl", "rb")); H2, Vd, B2, par = pickle.load(open(f"{MAPPE}/v{dag}.pkl", "rb"))
    navne = [s for s, x in {**H2, **H}.items() if s.split("/")[0] in {**B2, **B} and len(x) >= 20]; assert len(navne) == len(moent); top = np.array([s in H for s in navne]); rk = {s: i for i, s in enumerate(H)}
    # rækkefølge: de mest handlede først
    ordn = np.argsort([rk.get(s, 999) for s in navne], kind="stable"); om = np.argsort(ordn); M, sp, bs, kt, moent, top = M[ordn], sp[ordn], bs[ordn], kt[ordn], moent[ordn], top[ordn]; X, q = X.copy(), q.copy(); X[:, 4] = om[X[:, 4].astype(int)]; q[:, 3] = om[q[:, 3].astype(int)]
    W = np.array([Vd.get(m, np.zeros(1440, np.float32)) for m in moent]) >= .15; fin = (bs <= GROV)[:, None]; T1 = np.repeat(top[:, None], 1440, 1); maa = {"top": T1 & fin, "alle": (T1 | W) & fin, "vilde": W & fin}; ud = {}
    for sag, (andre, lat, hv, maker, glid) in SAG.items():
        D = []
        for k in range(3 if andre else 1): gg = np.random.default_rng(fr * 10 + k); D.append((X[gg.random(len(X)) >= andre], gg.random(len(q)) >= andre))
        for navn, e in udg.items():
            e = {**GRUND, **e}
            for udn, K in ((0, 145.), (1, 145.), (2, 145.), (2, 725.)):
                w = [dybe2(*kol(a), a[:, 3].copy(), *kol(q), b, maa[e["par"]], M, sp, bs, kt, K, e["N"], e["d"], e["c"], e["hl"], e["c2"], e["T"], e["y"], lat + e["ekstra"], lat, maker, glid, udn) for a, b in D]
                bm = defaultdict(float)
                for j, v in enumerate(np.mean([z[3] for z in w], 0) / K): bm[moent[j]] += 100 * v
                ud["%s udgave %d" % (navn, udn), K, sag] = (100 * (np.mean([z[0] for z in w]) / K - 1), np.mean([z[1] for z in w]), np.mean([z[2] for z in w], 0) / np.r_[[K] * 4, 1, 1, 1, K, K], dict(bm))
    return dag, ud


def main():
    alle = sorted(x[1:-4] for x in os.listdir(MAPPE) if x.startswith("m2")); set_ = set(alle[::2]); laast = os.environ.get("SET") == "laast"; vis = os.environ.get("KUN", "").split(";") if os.environ.get("KUN") else [*UDG]; udg = {k: UDG[k] for k in vis}
    dage = sorted(d for d in alle if (d in set_) != laast and os.path.exists(f"{MAPPE}/v{d}.pkl")) if os.environ.get("SET") != "ingen" else [d for d in alle if os.path.exists(f"{MAPPE}/v{d}.pkl")]; t0 = time.time()
    R = dict([en((dage[0], udg))]); print("D3 første dag, sek.", round(time.time() - t0), flush=True)
    with ProcessPoolExecutor(4) as ex: R.update(ex.map(en, [(d, udg) for d in dage[1:]]))
    print("D2", len(dage), "dage", dage[0], dage[-1], "låste" if laast else "", "| sek.", round(time.time() - t0), flush=True); jan = [d for d in dage if periode(d) == "jan-jun"]
    for navn, K, sag in R[dage[0]]:
        a = np.array([R[d][navn, K, sag][0] for d in dage]); V = np.mean([R[d][navn, K, sag][2] for d in dage], 0); bm = defaultdict(float)
        for d in dage:
            for m, v in R[d][navn, K, sag][3].items(): bm[m] += v / len(dage)
        bedst = sorted(bm.items(), key=lambda z: -z[1])
        print("D3 %-20s %3.0f %-10s | %s | alle %+.2f (%d af %d i plus, værste %+.2f, median %+.2f) | %.0f handler, købt for %.1f x kontoen, 1 min efter %+.2f%%, solgt fast/bud/marked %.0f/%.0f/%.0f%%, udnyttet %.0f gange (%+.3f%%) | kald pr. s %.1f, nye ordrer %.0f | bedst %s, uden de 5 bedste %+.2f, værst %s" % (
            navn, K, sag, " ".join("%s %+.2f" % (p[:7], np.mean([R[d][navn, K, sag][0] for d in dage if periode(d) == p])) for p in ("jan-jun", "jul-sep", "okt-dec", "8.-21. dec") if any(periode(d) == p for d in dage)), a.mean(), (a > 0).sum(), len(a), a.min(), np.median(a), np.mean([R[d][navn, K, sag][1] for d in dage]), V[3],
            100 * V[8] / max(V[3], 1e-9), *(100 * V[:3] / max(V[:3].sum(), 1e-9)), V[6], -100 * V[7], V[4] / 75600, V[5], " ".join("%s %+.2f" % z for z in bedst[:3]), a.mean() - sum(z[1] for z in bedst[:5]), "%s %+.2f" % bedst[-1]), flush=True)


if __name__ == "__main__":
    main()
