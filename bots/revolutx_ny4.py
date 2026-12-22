"""Revolut X-forsøget: to strategier på mindre kryptomønter. På Revolut X er faste bud gratis, og et øjeblikkeligt køb koster 0,09 %. Alt er solgt inden midnat (UTC).

Faste bud: lægger købsbud lidt under markedet og sælger lidt over.
Glemte salgsbud: når kursen stiger på Binance, og nogens salgsbud på Revolut X bliver liggende til den gamle pris, køber botten det og sætter mønten til salg med et fast bud.
Den findes i fire udgaver: En sælger lidt over markedet. En køber kun de billigste bud og sælger hurtigt midt i markedet. En gør det samme, men må også købe mønter uden for de mest handlede, når de har svinget mindst 15 % på et døgn.
Den sidste køber de samme mønter, men sælger også til andres glemte købsbud, som er dem, der bliver liggende for højt, når kursen falder på Binance.

Reglerne er låst 2026-12-22. De regnes én gang om dagen på alle rigtige handler på Revolut X dagen før.
Et fast bud tæller kun som handlet, når nogen faktisk handlede til en dårligere kurs, og et glemt salgsbud kun, når nogen faktisk købte det.
Papirhandel kan ikke vise, om andre ville have været hurtigere end os. Derfor regnes hver konto både som regnet og med hårdere antagelser.

    python -m bots.revolutx     henter og regner de dage, der mangler (ca. et kvarter pr. dag, kræver numba og pandas)

Kurserne gemmes ikke, kun resultatet i data/revolutx_dage.csv.
"""
import csv
import io
import json
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import numpy as np

try:
    from numba import njit
except ImportError:                                   # siden og testene klarer sig uden; den daglige kørsel bliver for langsom
    def njit(**_):
        return lambda f: f

START = "2026-12-23"
FASTE = {"fastebud-1": (145., 0., 0), "fastebud-2": (145., .5, 0), "fastebud-3": (145., .5, 1),       # startkapital i USD (1.000 og 5.000 kr.),
         "fastebud-4": (725., 0., 0), "fastebud-5": (725., .5, 0), "fastebud-6": (725., .5, 1)}       # andel af handlerne, andre tager, og om gamle bud altid udnyttes
# andel af vores salg, andre tager; tiendedele sekund, botten er om at reagere, og salgsbuddet mindst skal have været glemt; gebyr på faste bud; så meget dyrere køber vi
NORMAL, HAARDT = (0., 3, 10, 0., 0.), (.8, 20, 30, .0009, .0005)
GLEMTE, HURTIGE, VILDE, BEGGE = ({f"{navn}-{i}": v for i, v in enumerate(((145., *NORMAL), (145., *HAARDT), (725., *NORMAL), (725., *HAARDT)), 1)} for navn in ("glemte", "hurtig", "vild", "begge"))
SALDO = {k: v[0] for k, v in (FASTE | GLEMTE | HURTIGE | VILDE | BEGGE).items()}
LODTRAEK = 5                                          # så mange lodtrækninger om, hvilke handler andre tager; resultatet er snittet
ANTAL, HANDLET_I = 56, 30                             # de mest handlede par i de foregående 30 dage
UDELADT = {"BTC", "ETH", "SOL", "XRP",                # for smalt spread, og derefter mønter med fast værdi
           "USDC", "USDT", "EURC", "EUR", "USD", "GBP", "PYUSD", "USDS", "DAI", "RLUSD", "USDG", "PAXG", "XAUT"}
# (halvt spread, der skal til; bud under midten som andel af det halve spread, dog mindst; andel af udsvinget på 10 minutter; salg over midten som andel af det halve spread)
REGEL = (.001, .9, .0025, 1., .7)
LEVETID, ANDEL = 14400, .25                           # sælges til midten efter 2 timer og til markedet efter 4; højst en fjerdedel af kontoen pr. par
GLEMT, OVER, GLEMT_LEVETID = .003, .8, 7200           # så langt under Binance skal salgsbuddet ligge; salg over midten som andel af det halve spread; midten efter 1 time, markedet efter 2
GROV = .005                                              # mønter med større spread end det på Binance købes ikke: når kurstrinnene er grove, hopper midterkursen, uden at mønten har flyttet sig
UDSVING = .15                                         # de vilde mønter: højeste kurs mod laveste de seneste 24 timer på Binance
HURTIG = (.004, 0.)                                   # det samme to tal i udgaven med hurtigt salg, valgt efter den hårde regning på januar-juni
BEGGE_VEJE = (.004, .8, 14400, -.001)                 # udgaven, der også sælger til købsbud: under, over, levetid, og så langt over Binance skal købsbuddet mindst ligge. Valgt på samme måde
FORSINKET, TOLERANCE = 3, .0003                       # tiendedele sekund; så meget må et bud ligge forkert, før det flyttes
DYBT, DYBE_BUD, DYBT_HUSK = .02, 5, 6                 # udgaven med dybe købsbud: så langt under kursen, antal bud ad gangen, og efter så mange timer tæller et dybt salg halvt, når parrene vælges. Valgt på samme måde
TAKER, MAKER, UDNYT = .0009, 0., .0011                # Revolut X' gebyrer, og hvor skævt et bud skal ligge, før andre kan tjene på det
S, TRIN = 86400, 864000                               # sekunder og tiendedele sekund på et døgn
REVOLUT = "https://revx.revolut.com/api"
BINANCE = "https://data.binance.vision/data/spot/daily"
DATA = Path(__file__).resolve().parent.parent / "data"
KOL = ["dag", "konto", "saldo", "afkast", "handler", "omsat", "udnyttet"]


# ---------- papirhandlen ----------

@njit(cache=True)
def faste(t, par, kurs, maengde, side, midte, bspread, spread, uro, kurstrin, K, haard, regel=REGEL, start=108000, slut=TRIN - 610):
    """Én dag i trin på 0,1 sekund. t, par, kurs, maengde, side: alle handler i tidsorden. midte: [par, trin]. spread og uro: [par, sekund].
    Botten flytter højst ét bud pr. trin (Revolut X tillader 10 i sekundet). Giver (saldo, antal handler, omsat, gange et gammelt bud blev udnyttet)."""
    (min_spread, under, mindst, faktor, over), P, N = regel, midte.shape[0], len(t)
    ejer, siden, bud, salg, bundet, vent = np.zeros(P), np.zeros(P), np.zeros(P), np.zeros(P), np.zeros(P), np.zeros(P)
    penge, n, omsat, udnyttet, i, aktive = K, 0, 0., 0, 0, 1
    while i < N and t[i] * 10 < start:
        i += 1
    for g in range(start, slut + 1):
        k, sk, nu = g - FORSINKET, (g - FORSINKET) // 10, g // 10
        vigtigst, hvem, saelg, taeller, i_bud = 0., -1, False, 0, bundet.sum()
        for j in range(P):
            m, h = midte[j, k], spread[j, sk]
            if ejer[j] > 0 and (g - siden[j] > LEVETID * 10 or g == slut):                          # for gammel, eller dagen er slut: sælg til markedet
                x = ejer[j] * midte[j, g] * (1 - max(spread[j, nu], .0005) - TAKER)
                penge += x; omsat += x; ejer[j] = salg[j] = 0.; n += 1
            maa = h >= min_spread and nu < S - 3600 and ejer[j] * m < ANDEL * K * .8
            z = 0.
            if maa:
                b = m * (1 - max(mindst, under * h, faktor * uro[j, sk])); taeller += 1
                if bundet[j] <= 0:
                    z = 1. if g >= vent[j] and min(penge - i_bud, penge / aktive, ANDEL * K - ejer[j] * b) > .5 else 0.
                elif bud[j] > b * (1 + TOLERANCE):                                                  # for højt bud: andre kan snart udnytte det
                    z = 2. + 1e3 * (bud[j] / b - 1)
                elif bud[j] < b * (1 - 2 * TOLERANCE):
                    z = .5
            elif bundet[j] > 0:
                z = 1.5
            if z > vigtigst:
                vigtigst, hvem, saelg = z, j, False
            if ejer[j] > 0:
                a = m * (1 + (max(over * h, .0002) if g - siden[j] < LEVETID * 5 else 0.))
                z = 0.
                if salg[j] <= 0:
                    z = 1.6 if g >= vent[j] else 0.
                elif salg[j] < a * (1 - TOLERANCE):
                    z = 2. + 1e3 * (a / salg[j] - 1)
                elif salg[j] > a * (1 + 2 * TOLERANCE):
                    z = .9
                if z > vigtigst:
                    vigtigst, hvem, saelg = z, j, True
        aktive = max(taeller, 1)
        if hvem >= 0:                                                                               # flyt det bud, der haster mest
            j = hvem; m, h, kt = midte[j, k], spread[j, sk], kurstrin[j]
            if saelg:
                a = m * (1 + (max(over * h, .0002) if g - siden[j] < LEVETID * 5 else 0.))
                salg[j] = np.ceil(a / kt - 1e-9) * kt if kt > 0 else a
            else:
                i_bud = bundet.sum() - bundet[j]; bundet[j] = bud[j] = 0.
                if h >= min_spread and nu < S - 3600 and ejer[j] * m < ANDEL * K * .8:
                    b = m * (1 - max(mindst, under * h, faktor * uro[j, sk]))
                    b = np.floor(b / kt + 1e-9) * kt if kt > 0 else b
                    v = min(penge - i_bud, penge / aktive, ANDEL * K - ejer[j] * b)
                    if v > .5:
                        bundet[j] = v; bud[j] = b
        for j in range(P):                                                                          # ligger et bud så forkert, at andre kan tjene på det?
            if bundet[j] > 0 and bud[j] > midte[j, g] * (1 + bspread[j] / 2 + UDNYT):
                if haard:
                    penge += bundet[j] / bud[j] * midte[j, g] * (1 - max(spread[j, nu], .0005) - TAKER) - bundet[j] * (1 + MAKER)
                    omsat += 2 * bundet[j]; n += 2
                else:
                    if ejer[j] <= 0:
                        siden[j] = g
                    ejer[j] += bundet[j] / bud[j]; penge -= bundet[j] * (1 + MAKER); omsat += bundet[j]; n += 1
                udnyttet += 1; bundet[j] = 0.; vent[j] = g + FORSINKET                              # botten opdager først handlen efter forsinkelsen
            if ejer[j] > 0 and salg[j] > 0 and salg[j] < midte[j, g] * (1 - bspread[j] / 2 - UDNYT):
                x = ejer[j] * salg[j] * (1 - MAKER)
                penge += x; omsat += x; ejer[j] = salg[j] = 0.; n += 1; udnyttet += 1
        while i < N and t[i] * 10 < g + 1:                                                          # de rigtige handler i dette trin
            j = par[i]
            if side[i] < 0:
                if bundet[j] > 0 and kurs[i] < bud[j] * (1 - 2e-5):
                    v = min(bundet[j] / bud[j], maengde[i]) * bud[j]
                    if ejer[j] <= 0:
                        siden[j] = g
                    ejer[j] += v / bud[j]; penge -= v * (1 + MAKER); omsat += v; bundet[j] -= v; n += 1; vent[j] = g + FORSINKET
                    if bundet[j] < .5:
                        bundet[j] = 0.
            elif ejer[j] > 0 and salg[j] > 0 and kurs[i] > salg[j] * (1 + 2e-5):
                v = min(ejer[j], maengde[i])
                ejer[j] -= v; penge += v * salg[j] * (1 - MAKER); omsat += v * salg[j]; n += 1
                if ejer[j] * salg[j] < K * 2e-4:                                                    # smuler sælges til markedet
                    penge += ejer[j] * salg[j] * (1 - spread[j, nu] - TAKER); ejer[j] = salg[j] = 0.
            i += 1
    return penge, n, omsat, udnyttet


@njit(cache=True)
def glemte(kt, kpar, kkurs, kmaengde, bt, bpar, bkurs, bmaengde, t, par, kurs, maengde, side, midte, spread, kurstrin, K, forsinket, glemt, gebyr, dyrere, mindst=GLEMT, over=OVER, levetid=GLEMT_LEVETID, koebsbud=9., start=108000, slut=TRIN - 610):
    """Én dag i trin på 0,1 sekund. kt, kpar, kkurs, kmaengde: andres køb, hvert prisniveau for sig, for det er de salgsbud, vi kunne have taget. bt, bpar, bkurs, bmaengde: andres salg på samme måde, altså købsbuddene.
    t, par, kurs, maengde, side: alle handler, der kan ramme vores salg.
    Vi køber kun, hvis salgsbuddet allerede var glemt, da ordren skulle sendes, og sælger kun, når nogen faktisk købte dyrere, eller til markedet efter levetiden.
    koebsbud: sælg også til et købsbud, der ligger mindst så langt over Binance; 9 slår det fra. Giver (saldo, handler, omsat, 0) ligesom faste()."""
    P = midte.shape[0]
    ejer, siden, salg = np.zeros(P), np.zeros(P), np.zeros(P)
    penge, n, omsat, i, k, b = K, 0, 0., 0, 0, 0
    while i < len(kt) and kt[i] * 10 < start:
        i += 1
    while b < len(bt) and bt[b] * 10 < start:
        b += 1
    while k < len(t) and t[k] * 10 < start:
        k += 1
    for g in range(start, slut + 1):
        nu, sk = g // 10, (g - forsinket) // 10
        for j in range(P):
            if ejer[j] <= 0:
                continue
            if g - siden[j] > levetid * 10 or g == slut:                                            # for gammel, eller dagen er slut: sælg til markedet
                x = ejer[j] * midte[j, g] * (1 - max(spread[j, nu], .0005) - TAKER)
                penge += x; omsat += x; ejer[j] = salg[j] = 0.; n += 1
                continue
            a = midte[j, g - forsinket] * (1 + (max(over * spread[j, sk], .0002) if g - siden[j] < levetid * 5 else 0.))
            if g - siden[j] >= forsinket and (salg[j] <= 0 or salg[j] < a * (1 - TOLERANCE) or salg[j] > a * (1 + 2 * TOLERANCE)):
                salg[j] = np.ceil(a / kurstrin[j] - 1e-9) * kurstrin[j] if kurstrin[j] > 0 else a
        while i < len(kt) and kt[i] * 10 < g + 1:
            j, graense = kpar[i], kkurs[i] * (1 + mindst)
            if nu < S - 3600 and midte[j, g - forsinket - 1] > graense and midte[j, g - forsinket - glemt] > graense and spread[j, sk] > 0:
                v = min(penge / (1 + TAKER), ANDEL * K - ejer[j] * kkurs[i], kmaengde[i] * kkurs[i])
                if v > 1:
                    if ejer[j] <= 0:
                        siden[j] = g
                    ejer[j] += v / (kkurs[i] * (1 + dyrere)); penge -= v * (1 + TAKER); omsat += v; n += 1
            i += 1
        while k < len(t) and t[k] * 10 < g + 1:
            j = par[k]
            if side[k] > 0 and ejer[j] > 0 and salg[j] > 0 and kurs[k] > salg[j] * (1 + 2e-5):
                v = min(ejer[j], maengde[k])
                ejer[j] -= v; penge += v * salg[j] * (1 - gebyr); omsat += v * salg[j]; n += 1
                if ejer[j] * salg[j] < .05:                                                         # smuler
                    penge += ejer[j] * salg[j] * .99; ejer[j] = salg[j] = 0.
            k += 1
        while b < len(bt) and bt[b] * 10 < g + 1:
            j = bpar[b]
            if koebsbud < 1 and ejer[j] > 0 and g - siden[j] >= forsinket and bkurs[b] > max(midte[j, g - forsinket - 1], midte[j, g - forsinket - glemt]) * (1 + koebsbud):
                v = min(ejer[j], bmaengde[b])
                ejer[j] -= v; penge += v * bkurs[b] * (1 - dyrere) * (1 - TAKER); omsat += v * bkurs[b]; n += 1
                if ejer[j] * bkurs[b] < .05:
                    penge += ejer[j] * bkurs[b] * .99; ejer[j] = salg[j] = 0.
            b += 1
    return penge, n, omsat, 0


# ---------- det, botten ved undervejs (kun ud fra tidligere handler) ----------

def omregning(H, B, valuta):
    """USDT mod dollar eller euro, hvert 5. minut ud fra alle pars handler den foregående time, midt mellem køb og salg."""
    x = np.array(sorted((t, p / fair(B, s)[int(t)], g) for s in H if s.endswith("/" + valuta) for t, p, _, g in H[s]))
    ud = np.ones(S)
    if not len(x):
        return ud
    x = x[np.isfinite(x[:, 1]) & (np.abs(x[:, 1] - 1) < .03)]
    for h in range(300, S, 300):
        a, b = np.searchsorted(x[:, 0], (h - 3600, h))
        koeb, salg = (x[a:b][x[a:b, 2] == g, 1] for g in (1, -1))
        ud[h:h + 300] = (np.median(koeb) + np.median(salg)) / 2 if min(len(koeb), len(salg)) >= 10 else ud[h - 1]
    ud[:300] = ud[300]                                # bruges kun til at måle bagud; botten handler først fra kl. 3
    return ud


def fair(B, s):
    """Binances kurs pr. sekund i parrets valuta, før USDT er regnet om."""
    moent, valuta = s.split("/")
    return B[moent][0][9::10].astype(float) / (B["EUR"][0][9::10].astype(float) if valuta == "EUR" else 1.)


def skaevt_og_spread(x, F):
    """(parrets skævhed mod Binance, halvt spread) de foregående tre timer. Spread 0 betyder intet bud: for få handler, eller parret handles over 1 % skævt."""
    skaevt, spread = np.zeros(S), np.zeros(S)
    r = x[:, 1] / F[x[:, 0].astype(int)] - 1
    kt, kr, st, sr = x[x[:, 3] > 0, 0], r[x[:, 3] > 0], x[x[:, 3] < 0, 0], r[x[:, 3] < 0]
    for h in range(600, S, 300):
        a, b = np.searchsorted(kt, (h - 10800, h)); c, d = np.searchsorted(st, (h - 10800, h))
        if min(b - a, d - c) >= 5:
            u, v = np.median(kr[a:b]), np.median(sr[c:d])
            if abs(u + v) / 2 < .01 and u - v < .04:
                skaevt[h:h + 300] = (u + v) / 2; spread[h:h + 300] = max((u - v) / 2, 0)
    return skaevt, spread


def uro(F):
    """Typisk bevægelse på 10 minutter, målt på minutkurser de seneste 30 minutter."""
    m = F[59::60]; c = np.cumsum(np.r_[0, np.diff(np.log(m))] ** 2)
    v = np.sqrt(10 * np.r_[c[:30], c[30:] - c[:-30]] / np.minimum(np.arange(1, len(c) + 1), 30))
    return np.r_[np.zeros(60), np.repeat(v, 60)][:S]


def samlet(x):
    """Handler på samme tid og side er én ordre, der åd sig gennem buddene. Vi ligger forrest, så dens bedste kurs afgør, om den ramte os."""
    ud = []
    for t, p, q, g in x:
        if ud and t - ud[-1][0] < .02 and g == ud[-1][3]:
            ud[-1][1] = max(ud[-1][1], p) if g < 0 else min(ud[-1][1], p)
            ud[-1][2] += q
        else:
            ud.append([t, p, q, g])
    return np.array(ud)


def klargoer(H, B):
    """H: {par: handler (sekund, kurs, mængde, 1 for køb og -1 for salg)}. B: {mønt: (midterkurs pr. 0,1 sekund, spread)} fra Binance."""
    H = {s: x for s, x in H.items() if s.split("/")[0] in B and len(x) >= 20}
    om = {v: omregning(H, B, v) for v in ("USD", "EUR")}
    navne, M, bs, sp, ur, X = [], [], [], [], [], []
    for s, x in H.items():
        moent, valuta = s.split("/")
        F = fair(B, s) * om[valuta]
        skaevt, spread = skaevt_og_spread(x, F)
        m = B[moent][0].astype(float) / (B["EUR"][0] if valuta == "EUR" else 1.)
        M.append((m * np.repeat(om[valuta] * (1 + skaevt), 10)).astype(np.float32))
        bs.append(B[moent][1]); sp.append(spread); ur.append(uro(F))
        x = samlet(x); X.append(np.c_[x, np.full(len(x), len(navne))]); navne.append(s)
    X = np.concatenate(X); X = X[np.argsort(X[:, 0], kind="stable")]
    return navne, X, np.array(M), np.array(bs), np.array(sp), np.array(ur)


def regn(dag, H, B, kurstrin, saldi, vilde=({}, {}, {})):
    """Dagens rækker til regnskabet, en pr. konto. vilde: det, hent_vilde() giver."""
    H2, B2, V = vilde
    rows = []
    for konti, h, b in ((FASTE | GLEMTE | HURTIGE, H, B), (VILDE | BEGGE, H2 | H, B2 | B)):
        navne, X, M, bs, sp, ur = klargoer(h, b)
        trin = np.array([kurstrin.get(s, 0.) for s in navne])
        koeb, salg = (np.concatenate([np.c_[h[s][h[s][:, 3] == g, :3], np.full((h[s][:, 3] == g).sum(), j)] for j, s in enumerate(navne)]) for g in (1, -1))
        koeb, salg = (x[np.argsort(x[:, 0], kind="stable")] for x in (koeb, salg))
        if "vild-1" in konti:                         # de mest handlede par ligesom ellers, og resten kun, mens mønten svinger voldsomt
            j, minut = koeb[:, 3].astype(int), np.maximum(koeb[:, 0].astype(int) // 60 - 1, 0)
            vild = np.array([V.get(s.split("/")[0], np.zeros(1440)) for s in navne])[j, minut] >= UDSVING
            koeb = koeb[vild | np.array([s in H for s in navne])[j]]
        koeb = koeb[bs[koeb[:, 3].astype(int)] <= GROV]
        kolonner = lambda x: (x[:, 0].copy(), x[:, -1].astype(np.int64), x[:, 1].copy(), x[:, 2].copy())
        for konto, v in konti.items():
            r, K = [], saldi[konto]
            for k in range(LODTRAEK if v[1] else 1):
                rng = np.random.default_rng(int(dag.replace("-", "")) * 10 + k)
                Y, Z = X[rng.random(len(X)) >= v[1]], salg[rng.random(len(salg)) >= v[1]]
                if konto in FASTE:
                    r.append(faste(*kolonner(Y), Y[:, 3].copy(), M, bs, sp, ur, trin, K, v[2]))
                else:
                    r.append(glemte(*kolonner(koeb), *kolonner(Z), *kolonner(Y), Y[:, 3].copy(), M, sp, trin, K, *v[2:], *((GLEMT, OVER) if konto in GLEMTE else BEGGE_VEJE if konto in BEGGE else HURTIG)))
            saldo, n, omsat, udnyttet = np.array(r, float).mean(0).tolist()
            rows.append(dict(dag=dag, konto=konto, saldo=round(saldo, 4), afkast=round(saldo / K - 1, 6), handler=round(n, 1), omsat=round(omsat, 2), udnyttet=round(udnyttet, 1)))
    return rows


# ---------- hentning ----------

_naeste = [0.]


def revolut(sti, version="1.0", **q):
    """Åbne data uden nøgle, højst ét kald i sekundet."""
    for forsoeg in range(8):
        time.sleep(max(0, _naeste[0] - time.time()))
        _naeste[0] = time.time() + 1.02
        try:
            with urllib.request.urlopen(urllib.request.Request(f"{REVOLUT}/{version}/public{sti}?{urllib.parse.urlencode(dict(q, region='EEA'))}", headers={"User-Agent": "Mozilla/5.0", "Accept": "application/json"}), timeout=30) as r:
                return json.load(r)
        except urllib.error.HTTPError as e:
            if e.code != 429 and e.code < 500:
                raise RuntimeError(f"Revolut X svarede {e.code} på {sti}")
        except OSError:
            pass
        time.sleep(2 + 3 * forsoeg)
    raise RuntimeError(f"Revolut X svarer ikke på {sti}")


ms = lambda dag: int(datetime.fromisoformat(dag).replace(tzinfo=timezone.utc).timestamp() * 1000)


def omsaetning(par, dag):
    """Snit pr. dag de foregående 30 dage; en euro regnes som 1,1 dollar."""
    fra = str(date.fromisoformat(dag) - timedelta(days=HANDLET_I))
    r = revolut(f"/candles/{par.replace('/', '-')}", interval=1440, since=ms(fra), until=ms(dag) - 1)
    r = r.get("data", r) if isinstance(r, dict) else r
    return sum(float(x["volume"]) * float(x["close"]) for x in r if ms(fra) <= int(x["start"]) < ms(dag)) / HANDLET_I * (1.1 if par.endswith("EUR") else 1)


def handler(par, dag, sider=1000):
    """Alle dagens handler. De kommer bagfra, så med for få sider ville morgenen mangle for de travleste mønter."""
    q, ud = dict(symbol=par, start_date=ms(dag), end_date=ms(dag) + 86399_999, limit=100), []
    for _ in range(sider):
        r = revolut("/trades/all", **q)
        ud += [((x["timestamp"] - ms(dag)) / 1000, float(x["price"]), float(x["quantity"]), 1 if x["side"] == "buy" else -1) for x in r.get("data", [])]
        q["cursor"] = (r.get("metadata") or {}).get("next_cursor")
        if not q["cursor"] or not r.get("data"):
            break
    return np.array(sorted(ud)) if ud else np.zeros((0, 4))


def findes(moent, dag):
    """Har Binance lagt dagens handler ud for mønten?"""
    try:
        urllib.request.urlopen(urllib.request.Request(f"{BINANCE}/aggTrades/{moent}USDT/{moent}USDT-aggTrades-{dag}.zip", method="HEAD"), timeout=60).close()
        return True
    except urllib.error.HTTPError as e:
        if e.code == 404:
            return False
        raise


def midterkurs(a, dag):
    """a: Binances handler (kurs, tid, solgte den hurtige). Giver (midterkurs pr. 0,1 sekund, typisk spread), eller None ved under 500 handler."""
    p, t, salg = a
    t = t / (1e6 if t[0] > 1e14 else 1e3) - ms(dag) / 1000
    ok = (t >= 0) & (t < S); p, t, salg = p[ok], t[ok], salg[ok]
    if len(p) < 500:
        return None
    skift = (salg[1:] != salg[:-1]) & (np.diff(t) < 1)
    sp = float(np.median(np.abs(p[1:] / p[:-1] - 1)[skift])) if skift.sum() > 50 else .0005
    k = (t * 10).astype(int); u = np.r_[np.flatnonzero(np.diff(k)), len(k) - 1]                     # sidste handel i hvert trin
    m = np.full(TRIN, np.nan, np.float32); m[k[u]] = p[u] * np.where(salg[u], 1 + sp / 2, 1 - sp / 2)
    i = np.where(np.isnan(m), 0, np.arange(TRIN)); np.maximum.accumulate(i, out=i)
    m = m[i]; m[np.isnan(m)] = m[np.isfinite(m)][0]
    return m, sp


def arkiv(sti, kolonner):
    """En fil fra Binances arkiv, eller None, hvis den ikke findes. Overskrifter er sorteret fra."""
    import pandas as pd
    for forsoeg in range(4):
        try:
            with urllib.request.urlopen(f"{BINANCE}/{sti}", timeout=180) as r:
                z = zipfile.ZipFile(io.BytesIO(r.read()))
            break
        except OSError as e:
            if getattr(e, "code", 0) == 404:
                return None
            if forsoeg == 3:
                raise
            time.sleep(3 + 5 * forsoeg)
    a = pd.read_csv(z.open(z.namelist()[0]), header=None, usecols=kolonner, low_memory=False)
    return a[pd.to_numeric(a[kolonner[0]], errors="coerce").notna()]


def binance(moent, dag):
    a = arkiv(f"aggTrades/{moent}USDT/{moent}USDT-aggTrades-{dag}.zip", [1, 5, 6])
    return None if a is None else midterkurs((a[1].to_numpy(float), a[5].to_numpy(np.int64).astype(float), a[6].astype(str).str.lower().eq("true").to_numpy()), dag)


def hent(dag, alle):
    """(handler pr. par, Binances kurser) for de mest handlede par, valgt ud fra dagene før."""
    rang = sorted(((omsaetning(p, dag), p) for p in alle), reverse=True)
    L, paa_binance = [], {}
    for _, p in rang:
        moent = p.split("/")[0]
        if moent not in paa_binance:
            paa_binance[moent] = findes(moent, dag)
        if paa_binance[moent]:
            L.append(p)
        if len(L) == ANTAL:
            break
    H = {p: handler(p, dag) for p in L}
    moenter = [*dict.fromkeys(p.split("/")[0] for p in L), "EUR"]
    with ThreadPoolExecutor(3) as ex:
        B = dict(zip(moenter, ex.map(lambda m: binance(m, dag), moenter)))
    return H, {m: b for m, b in B.items() if b is not None}


def udsving(moent, dag):
    """Højeste kurs mod laveste på Binance de seneste 24 timer, kendt ved udgangen af hvert minut den dag. None, hvis mønten ikke handles der."""
    x = np.full((2, 2880), np.nan)
    for k, d in enumerate((str(date.fromisoformat(dag) - timedelta(days=1)), dag)):
        a = arkiv(f"klines/{moent}USDT/1m/{moent}USDT-1m-{d}.zip", [0, 2, 3])
        if a is not None:
            t = a[0].to_numpy(float)
            i = ((t / (1e6 if t[0] > 1e14 else 1e3) - ms(d) / 1000) // 60).astype(int)
            x[:, 1440 * k + i] = a[[2, 3]].to_numpy(float).T
        elif k:
            return None
    vindue = np.lib.stride_tricks.sliding_window_view(x, 1440, 1)[:, 1:]
    return np.nanmax(vindue[0], 1) / np.nanmin(vindue[1], 1) - 1


def hent_vilde(dag, alle, H, B):
    """(handler, Binances kurser) for de andre par, hvis mønt på et tidspunkt den dag havde svinget voldsomt, og {mønt: udsving pr. minut}."""
    moenter = sorted({p.split("/")[0] for p in alle})
    with ThreadPoolExecutor(16) as ex:
        V = {m: v for m, v in zip(moenter, ex.map(lambda m: udsving(m, dag), moenter)) if v is not None}
    H2 = {p: handler(p, dag) for p in alle if p not in H and p.split("/")[0] in V and np.nanmax(V[p.split("/")[0]][179:1380]) >= UDSVING}
    H2 = {p: x for p, x in H2.items() if len(x) >= 20}
    moenter = sorted({p.split("/")[0] for p in H2} - {*B})
    with ThreadPoolExecutor(3) as ex:
        B2 = dict(zip(moenter, ex.map(lambda m: binance(m, dag), moenter)))
    return H2, {m: b for m, b in B2.items() if b is not None}, V


# ---------- regnskabet ----------

def laes(data=DATA):
    f = data / "revolutx_dage.csv"
    return list(csv.DictReader(f.open())) if f.exists() else []


def main(nu=None, data=DATA, hoejst=3):
    """Regner alle færdige døgn, der mangler, højst tre pr. kørsel."""
    i_dag = str(datetime.fromtimestamp(nu or time.time(), timezone.utc).date())
    rows = laes(data)
    dag = str(date.fromisoformat(rows[-1]["dag"]) + timedelta(days=1)) if rows else START
    saldi = SALDO | {r["konto"]: float(r["saldo"]) for r in rows}
    par = None
    while dag < i_dag and hoejst:
        if not findes("BTC", dag) or not findes("EUR", dag):
            print("revolutx: Binance har ikke lagt kurser ud for", dag, "endnu")
            break
        if par is None:
            P = revolut("/configuration/pairs")
            P = P.get("data", P)
            par = {p: float(v["quote_step"]) for p, v in P.items() if p.split("/")[0] not in UDELADT and p.split("/")[-1] in ("USD", "EUR")}
        H, B = hent(dag, par)
        nye = regn(dag, H, B, par, saldi, hent_vilde(dag, par, H, B))
        with (data / "revolutx_dage.csv").open("a", newline="") as f:
            w = csv.DictWriter(f, KOL, lineterminator="\n")
            if not rows:
                w.writeheader()
            w.writerows(nye)
        rows += nye
        saldi |= {r["konto"]: r["saldo"] for r in nye}
        print("revolutx", dag, " ".join(f"{100 * r['afkast']:+.2f}%" for r in nye), flush=True)
        dag, hoejst = str(date.fromisoformat(dag) + timedelta(days=1)), hoejst - 1


def site_data(rows):
    bots = []
    for konto, start in SALDO.items():
        R = [r for r in rows if r["konto"] == konto]
        a = [float(r["afkast"]) for r in R]
        saldo = float(R[-1]["saldo"]) if R else start
        bots.append(dict(id=konto, start=start, saldo=saldo, afkast=saldo / start - 1, dage=len(a), plus=sum(x > 0 for x in a), vaerste=min([0, *a]),
                         handler=sum(float(r["handler"]) for r in R) / max(len(R), 1), kurve=[[r["dag"], float(r["saldo"]) / start - 1] for r in R]))
    return dict(start=START, bots=bots)


if __name__ == "__main__":
    sys.exit(main())
