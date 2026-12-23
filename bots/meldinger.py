"""Meldings-forsøget: nogle meldinger fra kryptobørser får en mønt til at falde i timevis.

To slags: Binance fjerner en mønt eller sætter den under overvågning, og den koreanske børs Upbit sætter en ny mønt på (den stiger først og falder ofte bagefter).
Reglen er låst 2026-12-23: en time efter meldingen sælges mønten kort på Krakens evighedsfutures, og otte timer senere købes den tilbage, senest kl. 23.50 UTC.
Der handles kun, hvis der inden for en halv time er højst 1,5 % mellem købs- og salgspris for 1.000 dollar. Beløbet deles ligeligt mellem meldingens mønter.
Ved Upbits meldinger lukkes handlen med det samme, hvis mønten stiger 30 %.
Regnes på Krakens egen historik over ordrebogen, minut for minut, så resultatet ikke afhænger af, hvornår botten kører.

Kontoen bred-1 følger samme regel, men handler på OKX' europæiske futures (X-Perps), når Kraken ikke kan bruges til mønten.
OKX gemmer ikke gamle ordrebøger. Derfor måles forskellen mellem købs- og salgspris hver gang botten kører, mens en melding er åben, og kursen er OKX' egen markpris minut for minut.
"""
import html
import json
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone

from . import config as C

START = "2026-12-23"
IND, HOLD, VENT, SPREAD, GEBYR = 3600, 28800, 1800, 1.5, .0005      # sekunder, % og gebyr pr. side
SIDST, MINDST = 85800, 3600                                         # alt er lukket 23.50 UTC; er der under en time til det, handles der ikke
STOP, STOPSPREAD = .3, 4                                            # kun Upbit: lukkes, når købsprisen to minutter i træk er steget 30 % og bogen ikke er tom
BINANCE, NOTERES = ("fjernes", "overvåges"), ("sættes på Upbit",)
KONTI = {"melding-1": (BINANCE, 1.), "melding-2": (BINANCE, 2.), "melding-3": (("fjernes",), 1.),
         "upbit-1": (NOTERES, 1.), "samlet-1": (BINANCE + NOTERES, 1.), "samlet-2": (BINANCE + NOTERES, 2.), "bred-1": (BINANCE + NOTERES, 1.)}
MED_OKX = ("bred-1",)
KATEGORIER = (161, 49)                                              # Binances "Delisting" og "Latest Binance News"
MOENT = r"\b[A-Z0-9]{1,12}\b"
KRAKEN = "https://futures.kraken.com/"
OKX = "https://www.okx.com/api/v5/"
UPBIT = "https://t.me/s/upbit_news"                                 # Upbits egen kanal; siden viser de seneste ca. 20 meldinger
FEJL = (OSError, KeyError, IndexError, TypeError, ValueError)       # en børs, der ikke svarer eller svarer noget uventet


def hent(u, laes=json.loads, **q):
    u += "?" + urllib.parse.urlencode(q) if q else ""
    for k in range(4):
        try:
            with urllib.request.urlopen(urllib.request.Request(u, headers={"User-Agent": "Mozilla/5.0", "Accept": "application/json, text/html"}), timeout=30) as r:
                return laes(r.read().decode())
        except urllib.error.HTTPError as e:
            if e.code == 404 or k == 3:
                raise
        except OSError:
            if k == 3:
                raise
        time.sleep(3 + 7 * k)


# ---------- meldinger ----------

def laes_titel(s):
    """(type, mønter) for en overskrift, eller None. Kun mønter, der fjernes helt eller får overvågningsmærket."""
    if re.search(r"Margin|Futures|Loan|Pairs|Perpetual|Earn|Options|Network", s):
        return None
    m = re.search(r"\bWill Delist (.+?)(?: on \d{4}| and Support|$)", s)
    typ = "fjernes"
    if not m:
        m, typ = re.search(r"Extend the Monitoring Tag to (?:Include )?(.+?)(?:,? and Remove|, Remove| on \d{4}|$)", s), "overvåges"
    moenter = [x for x in re.findall(MOENT, m.group(1)) if not re.fullmatch(r"\d{4}", x)] if m else []
    return (typ, moenter) if moenter else None


def meldinger(fra):
    """Nye meldinger siden fra: [{tid, titel, type, moenter}], ældste først."""
    ud = {}
    for kat in KATEGORIER:
        d = hent("https://www.binance.com/bapi/composite/v1/public/cms/article/list/query", type=1, catalogId=kat, pageNo=1, pageSize=50)["data"]
        for a in [a for c in d.get("catalogs") or [] for a in c.get("articles") or []]:
            t, x = a["releaseDate"] // 1000, laes_titel(a["title"])
            if t >= fra and x:
                ud[a["title"]] = dict(tid=t, titel=" ".join(a["title"].split()), type=x[0], moenter=x[1])
    return sorted(ud.values(), key=lambda x: x["tid"])


def laes_upbit(side):
    """Upbits noteringer på kanalens side: [{tid, titel, type, moenter}]. Rettelser af gamle meldinger springes over."""
    ud = []
    for b in re.findall(r'data-post="[^"]+/\d+"(.*?)(?=data-post="|\Z)', side, re.S):
        t, x = re.search(r'datetime="([^"]+)"', b), re.search(r'<div class="tgme_widget_message_text[^>]*>(.*?)</div>', b, re.S)
        s = " ".join(html.unescape(re.sub(r"<[^>]+>", " ", x.group(1))).split()) if x else ""
        moenter = [m for m in re.findall(r"\(([A-Z0-9]{1,12})\)", s) if not m.isdigit()]
        if t and moenter and re.search("신규 거래지원|디지털 자산 추가", s) and "업데이트" not in s:
            ud.append(dict(tid=int(datetime.fromisoformat(t.group(1)).timestamp()), titel=s.split("🔗")[0].strip(), type=NOTERES[0], moenter=moenter))
    return ud


def noteringer(fra):
    side = hent(UPBIT, str)
    if "data-post=" not in side:
        raise ValueError("ingen meldinger på siden")
    return [x for x in laes_upbit(side) if x["tid"] >= fra]


# ---------- handel ----------

def slut(t):
    """Hvornår handlen skal lukkes."""
    return min(t + IND + HOLD, t - t % 86400 + SIDST)


def bog(m, fra, til):
    """Krakens ordrebog pr. minut: [(tid, salgspris og købspris for 1.000 dollar)]."""
    ud = {}
    while fra < til:
        r = hent(f"{KRAKEN}api/charts/v1/analytics/PF_{m}USD/orderbook", since=int(fra), to=int(til), interval=60).get("result") or {}
        t, d = r.get("timestamp") or [], r.get("data") or {}
        ud.update({a: (float(b), float(k)) for a, b, k in zip(t, d["bid"]["slippage1k"], d["ask"]["slippage1k"]) if b and k} if t else {})
        if not t or not r.get("more"):
            break
        fra = t[-1] + 60
    return [(a, *ud[a]) for a in sorted(ud)]


def taet(bud, fra):
    """Første minut inden for en halv time, hvor købs- og salgspris ligger tæt nok."""
    return next((x for x in bud if fra <= x[0] < fra + VENT and 100 * (1 - x[1] / x[2]) <= SPREAD), None)


def handel(t, bud, renter, stop=None):
    """Én mønt: {ind, ud, salg, koeb, rente, afkast} efter gebyr og rente, uden gearing, eller {grund}. renter: [(tid, timens rente som andel; plus = kort får den)]."""
    if slut(t) < t + IND + MINDST:
        return dict(grund="for sent på dagen")
    a = taet(bud, t + IND)
    if not a:
        return dict(grund="for langt mellem købs- og salgspris" if any(t + IND <= x[0] < t + IND + VENT for x in bud) else "kan ikke handles på Kraken")
    b = None
    if stop:
        steget = [x[2] >= a[1] * (1 + stop) and 100 * (1 - x[1] / x[2]) <= STOPSPREAD for x in bud]
        b = next((x for x, foer, nu in zip(bud[1:], steget, steget[1:]) if foer and nu and a[0] < x[0] < slut(t)), None)
    # Bliver bogen ikke tæt igen, købes der tilbage til den bedste pris i den halve time eller i yderste fald den sidst kendte.
    b = b or taet(bud, slut(t)) or min((x for x in bud if slut(t) <= x[0] < slut(t) + VENT), key=lambda x: x[2], default=None) or bud[-1]
    if b[0] <= a[0]:
        return dict(grund="kan ikke handles på Kraken")
    rente = sum(r for u, r in renter if a[0] < u <= b[0])
    return dict(ind=a[0], ud=b[0], salg=a[1], koeb=b[2], rente=round(rente, 6), afkast=round(1 - b[2] / a[1] - 2 * GEBYR + rente, 6))


def renter(m):
    r = hent(KRAKEN + "derivatives/api/v4/historicalfundingrates", symbol=f"PF_{m}USD").get("rates") or []
    return [(int(datetime.fromisoformat(x["timestamp"].replace("Z", "+00:00")).timestamp()), float(x.get("relativeFundingRate") or 0)) for x in r]


def afregn(x):
    ud = []
    for m in x["moenter"]:
        try:
            bud = bog(m, x["tid"] + IND, slut(x["tid"]) + VENT)
        except urllib.error.HTTPError as e:
            if e.code != 404:
                raise
            bud = []
        stop = STOP if x["type"] in NOTERES else None
        h = handel(x["tid"], bud, [], stop) if bud else dict(grund="findes ikke på Kraken")
        ud.append(dict(moent=m, **(h if "grund" in h else handel(x["tid"], bud, renter(m), stop))))
    return ud


# ---------- OKX ----------

def okx_futures():
    """{mønt: (navn, åbnet, mønter pr. kontrakt)} for OKX' europæiske evighedsfutures."""
    return {x["instId"].split("-")[0]: (x["instId"], int(x["listTime"]) // 1000, float(x["ctVal"]) * float(x.get("ctMult") or 1))
            for x in hent(OKX + "public/instruments", instType="FUTURES")["data"] if "XPERP" in x["instId"]}


def spread(bog, pr_kontrakt, dollar=1000):
    """Procent mellem købs- og salgspris for beløbet i ordrebogen. None, hvis der ikke er nok i den."""
    pris = []
    for side in ("bids", "asks"):
        rest, antal = dollar, 0.
        for p, n, *_ in bog[side]:
            tag = min(rest, float(p) * float(n) * pr_kontrakt)
            rest, antal = rest - tag, antal + tag / float(p)
            if rest <= 0:
                break
        if rest > 0:
            return None
        pris.append(dollar / antal)
    return round(100 * (1 - pris[0] / pris[1]), 3)


def maal(M, now):
    """Måler ordrebogen på OKX for mønterne i åbne meldinger: x["okx"] = {mønt: [[tid, spread]]}."""
    aabne = [x for x in M if x["tid"] <= now < slut(x["tid"]) + VENT and slut(x["tid"]) >= x["tid"] + IND + MINDST]
    F = okx_futures() if aabne else {}
    for x in aabne:
        for m in x["moenter"]:
            if m in F and F[m][1] < x["tid"]:
                x.setdefault("okx", {}).setdefault(m, []).append([int(now), spread(hent(OKX + "market/books", instId=F[m][0], sz=400)["data"][0], F[m][2])])


def okx_kurs(navn, fra, til):
    """OKX' markpris pr. minut: [(tid, åbning, luk)]."""
    ud, foer = {}, til + 60
    while foer > fra:
        d = hent(OKX + "market/history-mark-price-candles", instId=navn, bar="1m", after=foer * 1000, limit=100)["data"]
        if not d:
            break
        ud.update({int(x[0]) // 1000: (float(x[1]), float(x[4])) for x in d})
        foer = int(d[-1][0]) // 1000
    return [(t, *ud[t]) for t in sorted(ud) if fra <= t <= til]


def okx_renter(navn, fra, til):
    d = hent(OKX + "public/funding-rate-history", instId=navn, before=fra * 1000, after=(til + 1) * 1000, limit=100)["data"]
    return [(int(x["fundingTime"]) // 1000, float(x["realizedRate"])) for x in d]


def handel_okx(t, maalt, kurs, renter, stop=None):
    """Som handel(), men på markprisen og det spread, der blev målt tættest på. Halvdelen af spreadet lægges til hver vej."""
    maalt = [x for x in maalt if x[1] is not None]
    naer = lambda u: min(maalt, key=lambda x: abs(x[0] - u))[1]
    i_tide = [x for x in maalt if t + IND <= x[0] < t + IND + VENT]
    if maalt and not i_tide:                                            # kørte botten ikke i den halve time, bruges den nærmeste måling
        i_tide = [(t + IND, naer(t + IND))]
    ind = next((x for x in i_tide if x[1] <= SPREAD), None)
    if not ind:
        return dict(grund="for langt mellem købs- og salgspris")
    a = next((x for x in kurs if x[0] >= ind[0]), None)
    z = next((x for x in kurs if x[0] >= slut(t)), None)
    if not a or not z:
        return dict(grund="ingen kurs")
    salg = a[1] * (1 - ind[1] / 200)
    ud, pris = z[0], z[1]
    if stop:
        halv = 1 + ind[1] / 200
        for foer, nu in zip(kurs, kurs[1:]):
            if foer[0] > a[0] and nu[0] < z[0] and min(foer[2], nu[2]) * halv >= salg * (1 + stop):
                ud, pris = nu[0], nu[2]
                break
    rente = sum(r for u, r in renter if a[0] < u <= ud)
    koeb = pris * (1 + naer(ud) / 200)
    return dict(ind=a[0], ud=ud, salg=salg, koeb=koeb, rente=round(rente, 6), afkast=round(1 - koeb / salg - 2 * GEBYR + rente, 6))


def afregn_okx(x):
    """Regner de mønter på OKX, som Kraken ikke kunne bruges til. Kraken-kontiene ser aldrig på tallene."""
    mangler = [h for h in x["handler"] if "grund" in h and "okx" not in h and h["moent"] in x.get("okx", {})]
    F = okx_futures() if mangler else {}
    for h in mangler:
        if h["moent"] not in F:                                         # OKX har fjernet mønten imens
            h["okx"] = dict(grund="ingen kurs")
            continue
        navn, t = F[h["moent"]][0], x["tid"]
        h["okx"] = handel_okx(t, x["okx"][h["moent"]], okx_kurs(navn, t + IND, slut(t) + 300), okx_renter(navn, t + IND, slut(t) + 300), STOP if x["type"] in NOTERES else None)


# ---------- regnskab ----------

def regnskaber(M):
    """{bot: [[dag, saldo, afkast, tid]]}. Flere meldinger på samme dag handles med hele kontoen efter hinanden, for de overlapper sjældent."""
    ud = {}
    for bot, (typer, gearing) in KONTI.items():
        eq, k = C.START_CAPITAL, []
        for x in M:
            h = [h["okx"] if bot in MED_OKX and "okx" in h else h for h in x.get("handler") or []]
            a = [y["afkast"] for y in h if "afkast" in y]
            if a and x["type"] in typer:
                r = max(-1., gearing * sum(a) / len(a))
                eq *= 1 + r
                k.append([datetime.fromtimestamp(x["tid"], timezone.utc).strftime("%Y-%m-%d"), round(eq, 4), round(r, 6), x["tid"]])
        ud[bot] = k
    return ud


def tilfoej(M, ny):
    """Lægger ukendte meldinger til. Nævner Upbit samme mønt igen inden for et døgn, tæller kun den første gang."""
    kendt = {x["titel"] for x in M}
    for x in ny:
        set_foer = {m for y in M if y["type"] in NOTERES and 0 <= x["tid"] - y["tid"] < 86400 for m in y["moenter"]} if x["type"] in NOTERES else ()
        moenter = [m for m in x["moenter"] if m not in set_foer]
        if x["titel"] not in kendt and moenter:
            M.append(dict(x, moenter=moenter))


def update(data, now):
    """Finder nye meldinger og afregner dem, der er færdige. Filen ændres kun, når der er nyt. Returnerer (meldinger, de børser der ikke svarede)."""
    f = data / "meldinger.json"
    M = json.loads(f.read_text()) if f.exists() else []
    foer, tavs = json.dumps(M), []
    for navn, kilde, typer in (("Binance", meldinger, BINANCE), ("Upbit", noteringer, NOTERES)):
        fra = max([datetime.fromisoformat(START + "T00:00:00+00:00").timestamp()] + [x["tid"] - 86400 for x in M if x["type"] in typer])
        try:
            tilfoej(M, kilde(fra))
        except FEJL as e:                                               # svarer børsen ikke, prøves der igen om en halv time
            print(navn, "kunne ikke hentes:", repr(e))
            tavs.append(navn)
    M.sort(key=lambda x: x["tid"])
    for x in M:
        if "handler" not in x and now >= slut(x["tid"]) + VENT + 300:
            x["handler"] = afregn(x)
            print("melding", x["titel"], x["handler"])
    try:
        maal(M, now)
        for x in M:
            if "handler" in x:
                afregn_okx(x)
    except FEJL as e:
        print("OKX kunne ikke hentes:", repr(e))
        tavs.append("OKX")
    if json.dumps(M) != foer:
        f.write_text(json.dumps(M, ensure_ascii=False, indent=1) + "\n")
    return M, tavs


def site_data(M, tavs=()):
    bots = []
    for bot, k in regnskaber(M).items():
        eq = k[-1][1] if k else C.START_CAPITAL
        bots.append(dict(id=bot, gearing=KONTI[bot][1], saldo=eq, afkast=eq / C.START_CAPITAL - 1, meldinger=len(k), plus=sum(x[2] > 0 for x in k), vaerste=min([0, *(x[2] for x in k)]), kurve=[x[:2] for x in k]))
    return dict(start=START, tavs=list(tavs), bots=bots, meldinger=[dict(x, slut=slut(x["tid"])) for x in M[::-1][:30]])
