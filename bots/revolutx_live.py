"""Glemte salgsbud, live: følger de rigtige bud på Revolut X sekund for sekund døgnet rundt og handler på papir efter de låste regler fra revolutx.py.

Her er alle glemte salgsbud med, også dem ingen andre nåede at købe, og botten får kun det, der stadig ligger i ordrebogen, når dens ordre ville være nået frem.
Når botten vil sælge, sætter den mønten til salg med et fast bud. Det tæller som solgt, når nogen byder så meget, eller når nogen faktisk køber dyrere.

De vilde konti ser på alle par og må også købe mønter uden for de mest handlede, når de har svinget mindst 15 % på et døgn.
Halvdelen af dem sælger også til andres glemte købsbud, altså dem, der bliver liggende for højt, når kursen falder på Binance.

De dybe konti gør det omvendte: De har selv faste købsbud langt under kursen og venter på, at nogen sælger så stort, at ordren når ned til dem. De kører for sig, så de ikke forsinker de andre.

    python -m bots.revolutx_live [minutter] [dybe]

Forsøget varer to uger, og hver kørsel starter selv den næste. Der købes ikke den sidste time før midnat UTC, og alt er solgt inden midnat. Kurserne gemmes ikke, kun bottens egne handler.
"""
import csv
import json
import sys
import threading
import time
import urllib.parse
import urllib.request
from collections import defaultdict, deque
from datetime import datetime, timezone

import numpy as np

from . import revolutx as rx
from .meldinger import START_KR

START, SLUT = "2026-12-23", "2027-01-06"
# startkapital i USD; andel af vores salg, andre tager; gebyr på faste bud; så meget dyrere køber vi; et billede (ca. et sekund) langsommere
VILKAAR = ((145., 0., 0., 0., False), (145., .8, .0009, .0005, True), (725., 0., 0., 0., False), (725., .8, .0009, .0005, True))
# og så langt under Binance skal salgsbuddet ligge; salg over midten; i de sidste også sekunder til salg til markedet, og så langt over Binance skal et købsbud ligge, før vi sælger til det
KONTI = {f"live-{i}": v + regel for i, (regel, v) in enumerate(((regel, v) for regel in ((rx.GLEMT, rx.OVER), rx.HURTIG) for v in VILKAAR), 1)}
VILDE = {f"{navn}-{i}": v + regel for navn, regel in (("vild", rx.HURTIG), ("begge", rx.BEGGE_VEJE)) for i, v in enumerate(VILKAAR, 1)}
DYBE = {f"net-{i}": v + rx.BEGGE_VEJE for i, v in enumerate(VILKAAR, 1)}      # afløste dybe-1 til 4 den 23. december, se Dyb.byd
GRUPPER = KONTI, VILDE, DYBE
VIST = dict(glemte="begge-4", dybe="net-4")           # kontiene på hjemmesiden: 5.000 kr., hårdt regnet
BREDEST = {False: .01, True: .02}                     # så stort må parrets normale halve spread højst være i den almindelige og den vilde udgave
UDSVING, HANDLET = .15, 5                             # de vilde mønter: højeste kurs mod laveste det seneste døgn på Binance, og så mange køb og salg skal parret have haft på tre timer
STORE = ("BTC", "ETH", "SOL", "XRP")                  # viser, hvad USDT er værd i dollar og euro
VARM, STOP = 600, 1800                                # sekunder: først måles parrenes normale spread, og til sidst købes der ikke mere
HUSK = 10800                                          # normalt spread og skævhed måles over de seneste tre timer
BINANCE = "https://data-api.binance.vision/api/v3/ticker/"
KOL = ["konto", "par", "koebt", "koebskurs", "beloeb", "solgt", "salgskurs", "resultat", "maade"]
KOL_GANGE = ["start", "minutter", "konto", "saldo", "afkast", "handler", "set", "naaet"]
FILER = [(f"revolutx_{navn}_gange.csv", f"revolutx_{navn}.csv") for navn in ("live", "vild", "net")]
DYBE_SALG = "revolutx_dybe_salg.json"                 # hvor der for nylig er solgt dybt, så den næste kørsel ikke begynder forfra


# ---------- hentning ----------

def bud():
    """(tid, {par: (bedste bud, bedste udbud)}) for alle par."""
    r = rx.revolut("/tickers")
    r = r.get("data", r) if isinstance(r, dict) else r
    return time.time(), {x["symbol"].replace("-", "/"): (float(x.get("bid") or "nan"), float(x.get("ask") or "nan")) for x in r}


def bog(par):
    """(salgsbud, købsbud), de bedste først: [(kurs, mængde)]. Intet, mens en stor markedsordre bliver handlet: den vises som et bud op til 5 % på den forkerte side, men ingen andre kan handle til den kurs."""
    r = rx.revolut(f"/order-book/{par.replace('/', '-')}", version="2.0", limit=10)["data"]
    salgsbud, koebsbud = (sorted((float(x["price"]), float(x["quantity"])) for x in r[side]) for side in ("asks", "bids"))
    if salgsbud and koebsbud and salgsbud[0][0] <= koebsbud[-1][0]:
        return [], []
    return salgsbud, koebsbud[::-1]


def handler_siden(ms, sider=10):
    """Andres handler på alle par siden et tidspunkt: [(tid, par, kurs, mængde)]. Mængden er negativ, når nogen solgte."""
    q, ud = dict(start_date=ms, end_date=int(time.time() * 1000), limit=100), []
    for _ in range(sider):
        r = rx.revolut("/trades/all", **q)
        ud += [(x["timestamp"] / 1000, x["symbol"].replace("-", "/"), float(x["price"]), float(x["quantity"]) * (1 if x["side"] == "buy" else -1)) for x in r.get("data", [])]
        q["cursor"] = (r.get("metadata") or {}).get("next_cursor")
        if not q["cursor"] or not r.get("data"):
            break
    return sorted(ud)


def _binance(sti, moenter, **q):
    u = BINANCE + sti + "?" + urllib.parse.urlencode(q | ({"symbols": json.dumps([m + "USDT" for m in moenter], separators=(",", ":"))} if moenter else {}))
    with urllib.request.urlopen(urllib.request.Request(u, headers={"User-Agent": "Mozilla/5.0"}), timeout=10) as r:
        return {x["symbol"][:-4]: x for x in json.load(r) if x["symbol"].endswith("USDT")}


def binance(moenter=None):
    """{mønt: midterkurs i USDT}."""
    return {m: (float(x["bidPrice"]) + float(x["askPrice"])) / 2 for m, x in _binance("bookTicker", moenter).items() if float(x["bidPrice"]) > 0}


def fine():
    """De mønter, hvis kurs på Binance er til at stole på, fordi afstanden mellem køb og salg er lille."""
    S = []
    for _ in range(5):
        S.append({m: float(x["askPrice"]) / float(x["bidPrice"]) - 1 for m, x in _binance("bookTicker", None).items() if float(x["bidPrice"]) > 0})
        time.sleep(2)
    return {m for m in S[0] if np.median([s.get(m, 1.) for s in S]) <= rx.GROV}


def udsving(moenter):
    """{mønt: højeste kurs mod laveste de seneste 24 timer, .15 er 15 %}."""
    return {m: float(x["highPrice"]) / float(x["lowPrice"]) - 1 for m, x in _binance("24hr", moenter, type="MINI").items() if float(x["lowPrice"]) > 0}


class Binance(threading.Thread):
    """Henter noget fra Binance ved siden af, normalt kurserne hvert sekund, så de to børsers kurser er lige friske."""

    def __init__(self, moenter, hent=binance, hvert=1):
        super().__init__(daemon=True)
        self.moenter, self.hent, self.hvert, self.seneste = moenter, hent, hvert, (0., {})

    def run(self):
        while True:
            a = time.time()
            try:
                k = self.hent(self.moenter)
                self.seneste = (a + time.time()) / 2, k
            except (OSError, ValueError):
                pass
            time.sleep(max(0, a + self.hvert - time.time()))


def vaelg(dag):
    """Alle par, som Binance har gode kurser på, og deres mindste kurstrin. Først de mest handlede de foregående 30 dage; kun de 130 mest handlede det seneste døgn undersøges."""
    P = rx.revolut("/configuration/pairs")
    P = P.get("data", P)
    r = rx.revolut("/tickers")
    doegn = {x["symbol"].replace("-", "/"): float(x.get("quote_volume_24h") or 0) * (1.1 if x["symbol"].endswith("EUR") else 1) for x in (r.get("data", r) if isinstance(r, dict) else r)}
    paa_binance = fine()
    L = [p for p in P if p.split("/")[0] in paa_binance and p.split("/")[0] not in rx.UDELADT and p.split("/")[-1] in ("USD", "EUR")]
    top = sorted(L, key=lambda p: -doegn.get(p, 0))[:130]
    top = sorted(top, key=lambda p: -rx.omsaetning(p, dag))[:rx.ANTAL]
    L = top + [p for p in L if p not in top]
    return L, np.array([float(P[p]["quote_step"]) for p in L])


# ---------- botten ----------

class Marked:
    """Hvad mønten burde koste på Revolut X: Binances kurs i parrets valuta, plus parrets normale skævhed. Alt måles kun bagud."""

    def __init__(self, par, mindst=rx.GLEMT, plads=40000):
        self.par, self.mindst, self.n = [p.split("/") for p in par], mindst, 0
        self.skaevhed, self.spread = np.full((plads, len(par)), np.nan), np.full((plads, len(par)), np.nan)
        self.skaev, self.h = np.full(len(par), np.nan), np.full(len(par), np.nan)
        self.basis = {v: deque(maxlen=61) for v in ("USD", "EUR")}

    def nyt(self, B, K):
        """B: {par: (bud, udbud)} på Revolut X, K: {mønt: kurs} på Binance. Giver (kurs, halvt spread, er salgsbuddet glemt?, bud, udbud) for hvert par."""
        for v, b in self.basis.items():
            b.append(np.median([sum(B[f"{c}/{v}"]) / 2 / K[c] for c in STORE]))
        om = {v: np.median(b) for v, b in self.basis.items()}
        F = np.array([K.get(m, np.nan) * om[v] for m, v in self.par])
        bid, ask = np.array([B.get(f"{m}/{v}", (np.nan, np.nan)) for m, v in self.par]).T
        if self.n % 10 == 0 and self.n >= VARM * .9:
            a = slice(max(0, self.n - HUSK), self.n)
            maalt = np.isfinite(self.skaevhed[a]).sum(0) > 100
            self.skaev, self.h = (np.where(maalt, np.nanmedian(np.where(maalt, x[a], 0.), 0), np.nan) for x in (self.skaevhed, self.spread))
        midt = (bid + ask) / 2
        self.skaevhed[self.n], self.spread[self.n] = midt / F - 1, (ask - bid) / midt / 2
        self.n += 1
        M = F * (1 + self.skaev)
        glemt = (ask * (1 + self.mindst) < M) & (np.abs(self.skaev) < .01) & (self.h > .0003) & (self.h < BREDEST[True]) & (ask > bid)
        return M, self.h, glemt, bid, ask


class Vilde:
    """Hvilke par må den vilde udgave købe? De mest handlede ligesom ellers, og alle andre, når mønten svinger voldsomt, og parret er handlet nok til, at dets normale spread er til at stole på."""

    def __init__(self, par, sving):
        self.moenter, self.nr, self.sving = [p.split("/")[0] for p in par], {p: j for j, p in enumerate(par)}, sving
        self.handlet = [(deque(maxlen=HANDLET), deque(maxlen=HANDLET)) for _ in par]                # tidspunkter for de seneste salg og køb

    def handel(self, t, par, maengde):
        if par in self.nr:
            self.handlet[self.nr[par]][maengde > 0].append(t)

    def maa(self, t):
        vild = np.array([self.sving.seneste[1].get(m, 0.) for m in self.moenter]) >= UDSVING
        nok = np.array([all(len(x) == HANDLET and x[0] > t - HUSK for x in to) for to in self.handlet])
        return vild & nok | (np.arange(len(vild)) < rx.ANTAL)


class Konto:
    def __init__(self, navn, saldo, andre=0., gebyr=0., dyrere=0., langsom=False, mindst=rx.GLEMT, over=rx.OVER, levetid=rx.GLEMT_LEVETID, koebsbud=9., froe=0, vild=False):
        self.navn, self.start, self.penge, self.vild = navn, saldo, saldo, vild
        self.andre, self.gebyr, self.dyrere, self.langsom, self.mindst, self.over, self.levetid, self.koebsbud = andre, gebyr, dyrere, langsom, mindst, over, levetid, koebsbud
        self.koebsgebyr = rx.TAKER
        self.rng, self.ejer, self.handler, self.venter, self.saelger = np.random.default_rng(froe), {}, [], [], []

    def plads(self, j):
        return min(self.penge / (1 + rx.TAKER), rx.ANDEL * self.start - self.ejer.get(j, {}).get("brugt", 0.))

    def koeb(self, j, t, salgsbud):
        """Køber de salgsbud, der er plads til."""
        loft, brugt, antal = self.plads(j), 0., 0.
        for kurs, maengde in salgsbud:
            v = min(loft - brugt, kurs * maengde)
            if v > 0:
                brugt += v
                antal += v / (kurs * (1 + self.dyrere))
        if brugt > 1:
            e = self.ejer.setdefault(j, dict(siden=t, antal=0., koebt=0., brugt=0., ind=0., bud=deque(maxlen=60)))
            e["antal"] += antal; e["koebt"] += antal; e["brugt"] += brugt
            self.penge -= brugt * (1 + rx.TAKER)

    def saelg(self, j, t, koebsbud):
        """Sælger til de købsbud, der er plads i."""
        for kurs, maengde in koebsbud:
            if j in self.ejer:
                self._solgt(j, t, min(self.ejer[j]["antal"], maengde), kurs * (1 - self.dyrere), rx.TAKER, "koebsbud")

    def _solgt(self, j, t, antal, kurs, gebyr, maade):
        e = self.ejer[j]
        rest = (e["antal"] - antal) * kurs
        ind = antal * kurs * (1 - gebyr) + (rest * .99 if rest < .05 else 0)                        # smuler regnes med til sidst
        self.penge += ind; e["ind"] += ind; e["antal"] -= antal
        if rest < .05:
            del self.ejer[j]
            self.handler.append(dict(konto=self.navn, j=j, koebt=round(e["siden"]), koebskurs=e["brugt"] / e["koebt"], beloeb=round(e["brugt"], 2), solgt=round(t), salgskurs=e["ind"] / e["koebt"],
                                     resultat=round(e["ind"] / (e["brugt"] * (1 + self.koebsgebyr)) - 1, 6), maade=maade))

    def flyt(self, t, M, h, bid, trin, luk=False):
        """Sælger det, nogen nu byder nok for, eller som er blevet for gammelt, og flytter de andre salgsbud efter kursen. bid: det senest kendte bedste bud."""
        for j, e in [*self.ejer.items()]:
            if luk or t - e["siden"] > self.levetid:
                self._solgt(j, t, e["antal"], bid[j], rx.TAKER, "tid")
            elif e["bud"] and bid[j] >= e["bud"][-1][1]:
                self._solgt(j, t, e["antal"], e["bud"][-1][1], self.gebyr, "bud")
            elif np.isfinite(M[j]):
                a = M[j] * (1 + (max(self.over * h[j], .0002) if t - e["siden"] < self.levetid / 2 else 0.))
                e["bud"].append((t, np.ceil(a / trin[j] - 1e-9) * trin[j]))

    def handel(self, j, t, kurs, maengde):
        """Nogen købte: ramte de vores salgsbud, som det så ud et halvt sekund før?"""
        e = self.ejer.get(j)
        a = [s for u, s in e["bud"] if u < t - .5] if e else []
        if a and kurs > a[-1] * (1 + 2e-5) and self.rng.random() >= self.andre:
            self._solgt(j, t, min(e["antal"], maengde), a[-1], self.gebyr, "fast")


class DybeSalg:
    """Hvor har nogen for nylig solgt dybt under kursen? Der lægger de dybe konti deres købsbud, og ellers i de mest handlede par."""

    def __init__(self, par, gemt=None):
        self.par, self.gemt, self.set, self.minut, self.M = par, gemt or {}, 0, 0, deque(maxlen=60)
        self.tal, self.valgt = np.array([self.gemt.get("salg", {}).get(p, 0.) for p in par]), []

    def nyt(self, t, M, maa):
        """Vælger par én gang i minuttet. Et salg tæller halvt efter seks timer."""
        self.M.append((t, M))
        if t // 60 > self.minut:
            self.tal *= .5 ** ((t - self.gemt.get("tid", t)) / 3600 / rx.DYBT_HUSK)
            self.gemt["tid"], self.minut = t, t // 60
            self.valgt = sorted(np.flatnonzero(maa), key=lambda j: (-self.tal[j] if self.tal[j] > .05 else 0, j))[:rx.DYBE_BUD]

    def handel(self, j, t, kurs, maengde):
        m = [M[j] for u, M in self.M if u < t - .5]
        if maengde < 0 and m and kurs < m[-1] * (1 - rx.DYBT):
            self.tal[j] += 1
            self.set += 1

    def gem(self):
        return dict(tid=round(self.gemt.get("tid", 0)), salg={p: round(float(x), 3) for p, x in zip(self.par, self.tal) if x > .05})


class Dyb(Konto):
    """Har hele tiden faste købsbud langt under kursen. De er gratis og rammes kun, når nogen sælger så langt ned. Sælger igen som udgaven begge veje."""

    def __init__(self, navn, saldo, andre=0., gebyr=0., dyrere=0., langsom=False, _=None, *salg, **k):
        super().__init__(navn, saldo, andre, gebyr, dyrere, langsom, 9., *salg, **k)                 # 9: køber aldrig selv andres salgsbud
        self.koebsgebyr, self.bud, self.ramte = gebyr, {}, 0                                        # {par: [beløb, de seneste købskurser]}

    def byd(self, t, M, trin, valgt, bid):
        """Flytter købsbuddene efter kursen. Er kursen allerede faldet under et bud, når andre altid at tage det først. bid: det bedste bud på Revolut X.
        Byder andre stadig mere end os, er der dog ingen, der sælger til os. Det overså dybe-1 til 4, så da DIA kostede 20 % mere på Revolut X end på Binance, fik de mønter alt for billigt."""
        for j, (beloeb, bud) in [*self.bud.items()]:
            if bud[-1][1] > M[j] * (1 + rx.UDNYT) and not bid[j] > bud[-1][1]:
                self.ramt(j, t, beloeb, bud[-1][1])
        stk, foer, self.bud = self.start / rx.DYBE_BUD, self.bud, {}
        for j in valgt:
            plads = min((self.penge - sum(b for b, _ in self.bud.values())) / (1 + self.gebyr), stk - self.ejer.get(j, {}).get("brugt", 0.))
            if plads > .2 * stk and np.isfinite(M[j]):
                bud = foer[j][1] if j in foer else deque(maxlen=60)
                bud.append((t, np.floor(M[j] * (1 - rx.DYBT) / trin[j] + 1e-9) * trin[j]))
                self.bud[j] = [plads, bud]

    def ramt(self, j, t, beloeb, kurs):
        e = self.ejer.setdefault(j, dict(siden=t, antal=0., koebt=0., brugt=0., ind=0., bud=deque(maxlen=60)))
        e["antal"] += beloeb / kurs; e["koebt"] += beloeb / kurs; e["brugt"] += beloeb
        self.penge -= beloeb * (1 + self.gebyr)
        self.bud[j][0] -= beloeb
        self.ramte += 1
        if self.bud[j][0] < .02:
            del self.bud[j]

    def handel(self, j, t, kurs, maengde):
        """Nogen solgte: nåede de ned til vores købsbud, som det så ud et halvt sekund før?"""
        if maengde > 0:
            return super().handel(j, t, kurs, maengde)
        beloeb, bud = self.bud.get(j, (0., ()))
        a = [k for u, k in bud if u < t - .5]
        if a and kurs < a[-1] * (1 - 2e-5) and self.rng.random() >= self.andre:
            self.ramt(j, t, min(beloeb, -maengde * a[-1]), a[-1])


def koer(par, trin, konti, minutter, kurser, vilde=None, dybe=None):
    """Én gang. kurser: tråden med Binances kurser. vilde og dybe: se klasserne. Giver (sekunder, {vild: antal glemte salgsbud set}, {vild: antal der stadig lå der})."""
    m, start, set_, naaet = Marked(par, min(k.mindst for k in konti)), time.time(), {False: 0, True: 0}, {False: 0, True: 0}
    mindst = {v: min(k.mindst for k in konti if k.vild == v) for v in {k.vild for k in konti}}      # de to udgaver leder hver for sig
    top = np.arange(len(par)) < rx.ANTAL
    if vilde:
        for u, p, _, maengde in handler_siden(int((start - HUSK) * 1000), sider=250):
            vilde.handel(u, p, maengde)
    slut, foer, foer_hoejt, vent, hentet, n = start + 60 * minutter, {v: np.zeros(len(par), bool) for v in mindst}, np.zeros(len(par), bool), {}, start, 0
    graense = min(k.koebsbud for k in konti)
    M = h = kendt = np.full(len(par), np.nan)
    nr = {p: j for j, p in enumerate(par)}
    while time.time() < slut:
        try:
            t, B = bud()
            if not all(np.isfinite(B.get(f"{c}/{v}", (np.nan,))).all() for c in STORE for v in ("USD", "EUR")) or t - kurser.seneste[0] > 3:
                foer, foer_hoejt = {v: np.zeros(len(par), bool) for v in mindst}, np.zeros(len(par), bool)
                continue                                                                            # uden friske kurser gør botten ingenting
            M, h, glemt, bid, ask = m.nyt(B, kurser.seneste[1])
            bid, ask = np.where(ask > bid, (bid, ask), np.nan)                                      # samme markedsordrer som i bog()
            maa = {False: top & (h < BREDEST[False]), True: vilde.maa(t) if vilde else top}
            glemt = {v: glemt & maa[v] & (ask * (1 + x) < M) for v, x in mindst.items()}
            kendt = np.where(np.isfinite(bid), bid, kendt)
            n += 1
            for k in konti:
                k.flyt(t, M, h, kendt, trin, luk=t % 86400 > 86340)
                for j, kurs, salgsbud in k.venter:                                                  # den langsomme konto får kun det, der stadig ligger der nu
                    if ask[j] <= kurs * (1 + 1e-6):
                        k.koeb(j, t, salgsbud)
                k.venter = []
                for j, kurs, koebsbud in k.saelger:
                    if bid[j] >= kurs * (1 - 1e-6):
                        k.saelg(j, t, koebsbud)
                k.saelger = []
            hoejt = bid > M * (1 + graense)
            for j in sorted({j for k in konti if k.koebsbud < 1 for j in k.ejer if hoejt[j] and foer_hoejt[j] and vent.get(-1 - j, 0) <= t})[:2]:
                vent[-1 - j] = t + 5
                koebsbud = [x for x in bog(par[j])[1] if x[0] >= bid[j] * (1 - 1e-6)]
                for k in konti:
                    if k.koebsbud < 1 and k.langsom:
                        k.saelger.append((j, bid[j], koebsbud))
                    elif k.koebsbud < 1:
                        k.saelg(j, time.time(), koebsbud)
            foer_hoejt = hoejt
            if start + VARM < t < slut - STOP and t % 86400 < 82800:
                klar = {v: glemt[v] & foer[v] for v in mindst}
                for j in sorted(np.flatnonzero(np.any([*klar.values()], 0)), key=lambda j: ask[j] / M[j])[:4]:
                    koebere = [k for k in konti if klar[k.vild][j] and ask[j] * (1 + k.mindst) < M[j]]
                    if vent.get(j, 0) > t or max(k.plads(j) for k in koebere) < 1:
                        continue
                    vent[j] = t + 5
                    salgsbud = [x for x in bog(par[j])[0] if x[0] <= ask[j] * (1 + 1e-6)]
                    for v in {k.vild for k in koebere}:
                        set_[v] += 1
                        naaet[v] += bool(salgsbud)
                    for k in koebere:
                        if k.langsom:
                            k.venter.append((j, ask[j], salgsbud))
                        elif salgsbud:
                            k.koeb(j, time.time(), salgsbud)
            foer = glemt
            if dybe:
                dybe.nyt(t, M, maa[True] & (h > 0))
                aabent = start + VARM < t < slut - STOP and t % 86400 < 82800
                for k in konti:
                    k.byd(t, dybe.M[-2 if k.langsom and len(dybe.M) > 1 else -1][1], trin, dybe.valgt if aabent else [], kendt)
            if n % 10 == 0:
                til = time.time()
                if vilde or any(k.ejer for k in konti):
                    for u, p, kurs, maengde in handler_siden(int(hentet * 1000)):
                        if p in nr and hentet < u <= til:
                            if vilde:
                                vilde.handel(u, p, maengde)
                            if dybe:
                                dybe.handel(nr[p], u, kurs, maengde)
                            for k in konti if maengde > 0 or dybe else ():
                                k.handel(nr[p], u, kurs, maengde)
                hentet = til
        except (RuntimeError, OSError, KeyError, ValueError) as e:
            print("revolutx_live:", repr(e)[:200], flush=True)
            foer, foer_hoejt = {v: np.zeros(len(par), bool) for v in mindst}, np.zeros(len(par), bool)
    for k in konti:
        k.flyt(time.time(), M, h, kendt, trin, luk=True)
    if dybe:
        set_, naaet = {2: dybe.set}, {2: konti[0].ramte}
    return time.time() - start, set_, naaet


# ---------- regnskabet ----------

def laes(data=rx.DATA, vild=False):
    ud = []
    for navn in FILER[vild]:
        f = data / navn
        ud.append(list(csv.DictReader(f.open())) if f.exists() else [])
    return ud


def main(minutter=320., data=rx.DATA, nu=None, dybe=False):
    nu = nu or datetime.now(timezone.utc)
    if not START <= str(nu.date()) <= SLUT:
        print("revolutx_live: kører ikke nu")
        return
    par, trin = vaelg(str(nu.date()))
    konti, grupper = [], (2,) if dybe else (0, 1)
    for i in grupper:
        saldi = {k: v[0] for k, v in GRUPPER[i].items()} | {r["konto"]: float(r["saldo"]) for r in laes(data, i)[0]}
        konti += [(Dyb if dybe else Konto)(k, saldi[k], *v[1:], froe=int(nu.timestamp()), vild=i > 0) for k, v in GRUPPER[i].items()]
    moenter = sorted({p.split("/")[0] for p in par} | {*STORE})
    kurser, sving = Binance(moenter), Binance(moenter, udsving, 60)
    kurser.start()
    sving.start()
    f = data / DYBE_SALG
    salg = DybeSalg(par, json.loads(f.read_text()) if f.exists() else None) if dybe else None
    sek, set_, naaet = koer(par, trin, konti, minutter, kurser, Vilde(par, sving), salg)
    if dybe:
        f.write_text(json.dumps(salg.gem()) + "\n")
    for i in grupper:
        K = [k for k in konti if k.navn in GRUPPER[i]]
        gange = [dict(start=nu.strftime("%Y-%m-%dT%H:%MZ"), minutter=round(sek / 60), konto=k.navn, saldo=round(k.penge, 4), afkast=round(k.penge / k.start - 1, 6), handler=len(k.handler), set=set_[i], naaet=naaet[i]) for k in K]
        handler = [dict(h, par=par[h["j"]], koebskurs=f"{h['koebskurs']:.8g}", salgskurs=f"{h['salgskurs']:.8g}") for k in K for h in k.handler]
        for navn, kol, rows in zip(FILER[i], (KOL_GANGE, KOL), (gange, handler)):
            ny = not (data / navn).exists()
            with (data / navn).open("a", newline="") as f:
                w = csv.DictWriter(f, kol, lineterminator="\n", extrasaction="ignore")
                if ny:
                    w.writeheader()
                w.writerows(rows)
        print("revolutx_live", ("", "vild,", "dybe,")[i], round(sek / 60), "minutter,", set_[i], *(("dybe salg,", naaet[i], "til os |") if dybe else ("glemte salgsbud,", naaet[i], "lå der stadig |")), " ".join(f"{k.navn} {100 * (k.penge / k.start - 1):+.2f}% ({len(k.handler)})" for k in K))


def site_data(navn, data=rx.DATA):
    """Det, hjemmesiden viser: kontoen i kroner, som om den begyndte med 5.000."""
    konto = VIST[navn]
    i = next(i for i, g in enumerate(GRUPPER) if konto in g)
    gange, handler = ([r for r in rows if r["konto"] == konto] for rows in laes(data, i))
    kr = START_KR / GRUPPER[i][konto][0]
    tider = [int(datetime.fromisoformat(r["start"].replace("Z", "+00:00")).timestamp()) for r in gange]
    H = [dict(par=r["par"], koebt=int(r["koebt"]), solgt=int(r["solgt"]), resultat=float(r["resultat"]), kr=round(kr * float(r["resultat"]) * float(r["beloeb"]) * (1 + rx.TAKER), 2)) for r in sorted(handler, key=lambda r: int(r["solgt"]))]
    saldo, moenter = round(kr * float(gange[-1]["saldo"]), 2) if gange else START_KR, defaultdict(float)
    for h in H:
        moenter[h["par"].split("/")[0]] += h["kr"]
    bedst = max(moenter, key=moenter.get, default=None)
    return dict(start=min(tider, default=None), slut=SLUT, til=max((t + 60 * int(r["minutter"]) for t, r in zip(tider, gange)), default=None), saldo=saldo,
                uden=[bedst, round(saldo - moenter[bedst], 2)] if saldo > START_KR and bedst else None,             # hviler gevinsten på én mønt?
                handler=len(H), plus=sum(h["resultat"] > 0 for h in H), kurve=[[h["solgt"], round(START_KR + float(k), 2)] for h, k in zip(H, np.cumsum([h["kr"] for h in H]))], seneste=H[::-1][:12])


if __name__ == "__main__":
    sys.exit(main(*map(float, sys.argv[1:2]), dybe="dybe" in sys.argv))
