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
from .short_live import Api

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
    tal = dict(aab=(a[0, 0], 4), luk=(a[-1, 3], 4), udsving=(udsving, 6), brutto=(g[-1], 7),
               handlet=(np.abs(np.diff(h, prepend=0)).sum() + abs(h[-1]), 5), dybest=(min(g.min(), 0), 7),
               koeb=(np.maximum(h, 0).mean(), 4), short=(np.maximum(-h, 0).mean(), 4))
    return dict(dag=dage[i][0], **{k: round(float(x), n) for k, (x, n) in tal.items()})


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


# ---------- hentning ----------

def lukketid(x):
    D = date.fromisoformat(x["date"])
    return datetime(D.year, D.month, D.day, int(x["close"][:2]), int(x["close"][-2:]), tzinfo=NY).timestamp()


def saml(rows, kal):
    """Alpacas 5-minutters kurser som [(dato, (78,5))]. På halve børsdage fyldes resten af dagen op med lukkekursen."""
    ud = {x["date"]: np.full((BARER, 5), np.nan) for x in kal}
    slut = {x["date"]: lukketid(x) for x in kal}
    for b in rows:
        t = datetime.fromisoformat(b["t"].replace("Z", "+00:00")).astimezone(NY)
        k, d = (t.hour * 60 + t.minute - 570) // C.BAR_MIN, str(t.date())
        if d in ud and 0 <= k < BARER and t.timestamp() < slut[d]:
            ud[d][k] = b["o"], b["h"], b["l"], b["c"], b["v"]
    for x in kal:
        a, sidste = ud[x["date"]], int(slut[x["date"]] - datetime.fromisoformat(x["date"] + "T09:30").replace(tzinfo=NY).timestamp()) // 300 - 1
        if np.isnan(a[[0, sidste], 3]).any():
            raise ValueError(f"QQQ mangler kurser den {x['date']}")
    return [(d, fyld(a)) for d, a in sorted(ud.items())]


def hent(api, fra, til):
    kal = api("https://paper-api.alpaca.markets/v2/calendar", start=str(fra), end=til)
    kal = [x for x in kal if x["date"] <= til]
    iso = datetime.fromtimestamp(lukketid(kal[-1]) - 1, timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    return saml(api.bars(["QQQ"], 1, timeframe="5Min", adjustment="split", start=f"{fra}T09:00:00Z", end=iso)["QQQ"], kal)


def update(data, now):
    """Afregner alle færdige børsdage, der mangler."""
    f = data / "nasdaq_dage.csv"
    dage = list(csv.DictReader(f.open())) if f.exists() else []
    today, since = str(datetime.fromtimestamp(now, NY).date()), dage[-1]["dag"] if dage else START
    if alpaca_headers() and today >= since:
        api = Api()
        nye = [x["date"] for x in api("https://paper-api.alpaca.markets/v2/calendar", start=since, end=today)
               if x["date"] >= START and (not dage or x["date"] > since) and now >= lukketid(x) + 30 * 60]
        if nye:
            alle = hent(api, date.fromisoformat(nye[0]) - timedelta(days=160), nye[-1])
            rows = [dagens(alle, i) for i, (d, _) in enumerate(alle) if d in nye]
            with f.open("a", newline="") as h:
                w = csv.DictWriter(h, KOL, lineterminator="\n")
                if not dage:
                    w.writeheader()
                w.writerows(rows)
            dage += rows
            print("nasdaq", len(rows), "nye dage")
    return dage


def site_data(dage):
    bots = []
    for bot, k in regnskaber(dage).items():
        eq = k[-1][1] if k else C.START_CAPITAL
        bots.append(dict(id=bot, maal=KONTI[bot], saldo=eq, afkast=eq / C.START_CAPITAL - 1, gearing=k[-1][2] if k else None,
                         vaerste=min([0, *(x[3] for x in k)]), plus=sum(x[3] > 0 for x in k), handlet=sum(x[3] != 0 for x in k),
                         kurve=[x[:2] for x in k]))
    seneste = [dict(dag=d["dag"], nasdaq=float(d["luk"]) / float(d["aab"]) - 1, koeb=float(d["koeb"]), short=float(d["short"]),
                    resultat=float(d["brutto"]) - OMK * float(d["handlet"])) for d in dage[::-1][:50]]
    return dict(start=START, bots=bots, dage=seneste)
