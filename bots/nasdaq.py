"""Nasdaq-forsøget: følger dagens retning i Nasdaq-100, når kursen er længere fra åbningen, end den plejer at være på det tidspunkt ("støjbånd", Zarattini, Aziz og Barbon 2024).

Reglen er låst 2026-12-22. Stillingen er gennemsnittet af 128 udgaver af samme regel, så resultatet ikke hviler på én heldig indstilling.
Den afgøres én gang om dagen, når børsen er lukket, på 5-minutters kurser for fonden QQQ, der følger Nasdaq-100. Alt lukkes samme dag.
"""
import csv
import itertools
from datetime import date, datetime, timedelta, timezone

import numpy as np
from . import config as C
from .data import NY, alpaca_headers

START = "2026-12-23"
DAGE, BREDDE, TJEK, UD = (14, 30, 60, 90), (1., 1.25, 1.5, 2.), (6, 12), ("bånd og snitpris", "bånd", "modsat bånd", "snitpris")
REGLER = list(itertools.product(DAGE, BREDDE, TJEK, UD))
KONTI = {"nasdaq-1": .04, "nasdaq-2": .08, "nasdaq-3": .12}     # ønsket udsving pr. dag; gearing = ønsket udsving / Nasdaqs udsving de seneste 14 dage
LOFT = 20                                                       # EU's grænse for private i store indeks
OMK = .00006                                                    # pr. side: halvt spread og glidning
BARER = 78
KOL = ["dag", "aab", "luk", "udsving", "brutto", "handlet", "dybest", "koeb", "short"]


def fyld(a):
    """Bar uden handel får forrige lukkekurs."""
    a = np.array(a, float)
    for k in range(1, len(a)):
        if np.isnan(a[k, 3]):
            a[k, :4], a[k, 4] = a[k - 1, 3], 0
    return a


def stilling(a, forrige_luk, stoej):
    """Gennemsnitlig stilling (-1 til 1) ved slutningen af hver bar. stoej: {antal dage: normalt udsving fra åbningen pr. bar}."""
    luk = a[:, 3]
    snitpris = np.cumsum(a[:, 1:4].mean(1) * a[:, 4]) / np.maximum(np.cumsum(a[:, 4]), 1)
    top, bund = max(a[0, 0], forrige_luk), min(a[0, 0], forrige_luk)
    ud = np.zeros(len(a))
    for n, bredde, tjek, regel in REGLER:
        s, p = 0, np.zeros(len(a))
        for t in range(len(a)):
            if (t + 1) % tjek == 0:
                over, under, c, v = top * (1 + bredde * stoej[n][t]), bund * (1 - bredde * stoej[n][t]), luk[t], snitpris[t]
                if regel == "bånd og snitpris":
                    if s > 0 and c < max(over, v) or s < 0 and c > min(under, v):
                        s = 0
                    if c > over and c > v:
                        s = 1
                    elif c < under and c < v:
                        s = -1
                else:
                    if regel == "bånd" and (s > 0 and c < over or s < 0 and c > under):
                        s = 0
                    if regel == "snitpris" and (s > 0 and c < v or s < 0 and c > v):
                        s = 0
                    if c > over:
                        s = 1
                    elif c < under:
                        s = -1
            p[t] = s
        ud += p
    return ud / len(REGLER)


def dagens(dage, i):
    """Resultatet af dag i ved 1x gearing. dage: [(dato, (78,5))] i rækkefølge, uden huller."""
    a = dage[i][1]
    luk = np.array([x[-1, 3] for _, x in dage[i - 15:i]])
    udsving = float(np.std(luk[1:] / luk[:-1] - 1))
    fra = np.array([np.abs(x[:, 3] / x[0, 0] - 1) for _, x in dage[i - max(DAGE):i]])
    p = stilling(a, luk[-1], {n: fra[-n:].mean(0) for n in DAGE})
    h = np.r_[0, p[:-1]]                                         # besluttes ved barens slut, handles ved næste åbning
    r = np.r_[a[1:, 0] / a[:-1, 0], a[-1, 3] / a[-1, 0]] - 1
    g = np.cumsum(h * r)
    return dict(dag=dage[i][0], aab=round(a[0, 0], 4), luk=round(a[-1, 3], 4), udsving=round(udsving, 6), brutto=round(g[-1], 7),
                handlet=round(np.abs(np.diff(h, prepend=0)).sum() + abs(h[-1]), 5), dybest=round(min(g.min(), 0), 7),
                koeb=round(np.maximum(h, 0).mean(), 4), short=round(np.maximum(-h, 0).mean(), 4))


def gearing(d, maal):
    return min(LOFT, maal / float(d["udsving"]))


def regnskaber(dage):
    """{bot: kurve}, hvor kurven er [[dag, saldo, gearing, dagens afkast]]."""
    ud = {}
    for bot, maal in KONTI.items():
        eq, k = C.START_CAPITAL, []
        for d in dage:
            w = gearing(d, maal)
            r = max(-.99, w * (float(d["brutto"]) - OMK * float(d["handlet"])))
            eq *= 1 + r
            k.append([d["dag"], round(eq, 4), round(w, 2), round(r, 6)])
        ud[bot] = k
    return ud
