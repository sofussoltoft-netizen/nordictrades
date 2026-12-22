"""Glemte salgsbud, live: følger de rigtige bud på Revolut X sekund for sekund i godt fem timer ad gangen og handler på papir efter den låste regel fra revolutx.py.

Her er alle glemte salgsbud med, også dem ingen andre nåede at købe, og botten får kun det, der stadig ligger i ordrebogen, når dens ordre ville være nået frem.
Når botten vil sælge, sætter den mønten til salg med et fast bud. Det tæller som solgt, når nogen byder så meget, eller når nogen faktisk køber dyrere.

    python -m bots.revolutx_live [minutter]

Forsøget kører højst to gange om dagen i to uger. Kurserne gemmes ikke, kun bottens egne handler.
"""
import csv
import json
import sys
import threading
import time
import urllib.parse
import urllib.request
from collections import deque
from datetime import datetime, timedelta, timezone

import numpy as np

from . import revolutx as rx

START, SLUT = "2026-12-23", "2027-01-06"
GANGE, MELLEMRUM = 2, 6.5                             # højst så mange gange pr. døgn, og mindst så mange timer fra start til start
# startkapital i USD; andel af vores salg, andre tager; gebyr på faste bud; så meget dyrere køber vi; et billede (ca. et sekund) langsommere; så langt under Binance skal salgsbuddet ligge; salg over midten
KONTI = {f"live-{i}": v + regel for i, (regel, v) in enumerate(((regel, v) for regel in ((rx.GLEMT, rx.OVER), rx.HURTIG)
                                                                for v in ((145., 0., 0., 0., False), (145., .8, .0009, .0005, True), (725., 0., 0., 0., False), (725., .8, .0009, .0005, True))), 1)}
STORE = ("BTC", "ETH", "SOL", "XRP")                  # viser, hvad USDT er værd i dollar og euro
VARM, STOP = 600, 1800                                # sekunder: først måles parrenes normale spread, og til sidst købes der ikke mere
HUSK = 10800                                          # normalt spread og skævhed måles over de seneste tre timer
BINANCE = "https://data-api.binance.vision/api/v3/ticker/bookTicker"
KOL = ["konto", "par", "koebt", "koebskurs", "beloeb", "solgt", "salgskurs", "resultat", "maade"]
KOL_GANGE = ["start", "minutter", "konto", "saldo", "afkast", "handler", "set", "naaet"]


# ---------- hentning ----------

def bud():
    """(tid, {par: (bedste bud, bedste udbud)}) for alle par."""
    r = rx.revolut("/tickers")
    r = r.get("data", r) if isinstance(r, dict) else r
    return time.time(), {x["symbol"].replace("-", "/"): (float(x.get("bid") or "nan"), float(x.get("ask") or "nan")) for x in r}


def bog(par):
    """De billigste salgsbud: [(kurs, mængde)]."""
    r = rx.revolut(f"/order-book/{par.replace('/', '-')}", version="2.0", limit=10)
    return sorted((float(x["price"]), float(x["quantity"])) for x in r["data"]["asks"])


def koeb_siden(ms):
    """Andres køb på alle par siden et tidspunkt: [(tid, par, kurs, mængde)]."""
    q, ud = dict(start_date=ms, end_date=int(time.time() * 1000), limit=100), []
    for _ in range(10):
        r = rx.revolut("/trades/all", **q)
        ud += [(x["timestamp"] / 1000, x["symbol"].replace("-", "/"), float(x["price"]), float(x["quantity"])) for x in r.get("data", []) if x["side"] == "buy"]
        q["cursor"] = (r.get("metadata") or {}).get("next_cursor")
        if not q["cursor"] or not r.get("data"):
            break
    return sorted(ud)


def binance(moenter=None):
    """{mønt: midterkurs i USDT}."""
    u = BINANCE + ("?" + urllib.parse.urlencode({"symbols": json.dumps([m + "USDT" for m in moenter], separators=(",", ":"))}) if moenter else "")
    with urllib.request.urlopen(urllib.request.Request(u, headers={"User-Agent": "Mozilla/5.0"}), timeout=10) as r:
        return {x["symbol"][:-4]: (float(x["bidPrice"]) + float(x["askPrice"])) / 2 for x in json.load(r) if x["symbol"].endswith("USDT") and float(x["bidPrice"]) > 0}


class Binance(threading.Thread):
    """Henter Binances kurser hvert sekund ved siden af, så de to børsers kurser er lige friske."""

    def __init__(self, moenter):
        super().__init__(daemon=True)
        self.moenter, self.seneste = moenter, (0., {})

    def run(self):
        while True:
            a = time.time()
            try:
                k = binance(self.moenter)
                self.seneste = (a + time.time()) / 2, k
            except (OSError, ValueError):
                pass
            time.sleep(max(0, a + 1 - time.time()))


def vaelg(dag):
    """De mest handlede par de foregående 30 dage, som også findes på Binance, og deres mindste kurstrin. Kun de 130 mest handlede det seneste døgn undersøges."""
    P = rx.revolut("/configuration/pairs")
    P = P.get("data", P)
    r = rx.revolut("/tickers")
    doegn = {x["symbol"].replace("-", "/"): float(x.get("quote_volume_24h") or 0) * (1.1 if x["symbol"].endswith("EUR") else 1) for x in (r.get("data", r) if isinstance(r, dict) else r)}
    paa_binance = set(binance())
    L = [p for p in P if p.split("/")[0] in paa_binance and p.split("/")[0] not in rx.UDELADT and p.split("/")[-1] in ("USD", "EUR")]
    L = sorted(L, key=lambda p: -doegn.get(p, 0))[:130]
    L = sorted(L, key=lambda p: -rx.omsaetning(p, dag))[:rx.ANTAL]
    return L, np.array([float(P[p]["quote_step"]) for p in L])


# ---------- botten ----------

class Marked:
    """Hvad mønten burde koste på Revolut X: Binances kurs i parrets valuta, plus parrets normale skævhed. Alt måles kun bagud."""

    def __init__(self, par, plads=40000):
        self.par, self.n = [p.split("/") for p in par], 0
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
        glemt = (ask * (1 + rx.GLEMT) < M) & (np.abs(self.skaev) < .01) & (self.h > .0003) & (self.h < .01) & (ask > bid)
        return M, self.h, glemt, bid, ask


class Konto:
    def __init__(self, navn, saldo, andre=0., gebyr=0., dyrere=0., langsom=False, mindst=rx.GLEMT, over=rx.OVER, froe=0):
        self.navn, self.start, self.penge = navn, saldo, saldo
        self.andre, self.gebyr, self.dyrere, self.langsom, self.mindst, self.over = andre, gebyr, dyrere, langsom, mindst, over
        self.rng, self.ejer, self.handler, self.venter = np.random.default_rng(froe), {}, [], []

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

    def _solgt(self, j, t, antal, kurs, gebyr, maade):
        e = self.ejer[j]
        rest = (e["antal"] - antal) * kurs
        ind = antal * kurs * (1 - gebyr) + (rest * .99 if rest < .05 else 0)                        # smuler regnes med til sidst
        self.penge += ind; e["ind"] += ind; e["antal"] -= antal
        if rest < .05:
            del self.ejer[j]
            self.handler.append(dict(konto=self.navn, j=j, koebt=round(e["siden"]), koebskurs=e["brugt"] / e["koebt"], beloeb=round(e["brugt"], 2), solgt=round(t), salgskurs=e["ind"] / e["koebt"],
                                     resultat=round(e["ind"] / (e["brugt"] * (1 + rx.TAKER)) - 1, 6), maade=maade))

    def flyt(self, t, M, h, bid, trin, luk=False):
        """Sælger det, nogen nu byder nok for, eller som er blevet for gammelt, og flytter de andre salgsbud efter kursen. bid: det senest kendte bedste bud."""
        for j, e in [*self.ejer.items()]:
            if luk or t - e["siden"] > rx.GLEMT_LEVETID:
                self._solgt(j, t, e["antal"], bid[j], rx.TAKER, "tid")
            elif e["bud"] and bid[j] >= e["bud"][-1][1]:
                self._solgt(j, t, e["antal"], e["bud"][-1][1], self.gebyr, "bud")
            elif np.isfinite(M[j]):
                a = M[j] * (1 + (max(self.over * h[j], .0002) if t - e["siden"] < rx.GLEMT_LEVETID / 2 else 0.))
                e["bud"].append((t, np.ceil(a / trin[j] - 1e-9) * trin[j]))

    def handel(self, j, t, kurs, maengde):
        """Nogen købte: ramte de vores salgsbud, som det så ud et halvt sekund før?"""
        e = self.ejer.get(j)
        a = [s for u, s in e["bud"] if u < t - .5] if e else []
        if a and kurs > a[-1] * (1 + 2e-5) and self.rng.random() >= self.andre:
            self._solgt(j, t, min(e["antal"], maengde), a[-1], self.gebyr, "fast")


def koer(par, trin, konti, minutter, kurser):
    """Én gang. kurser: tråden med Binances kurser. Giver (sekunder, antal glemte salgsbud set, antal der stadig lå der)."""
    m, start, set_, naaet = Marked(par), time.time(), 0, 0
    slut, foer, vent, hentet, n = start + 60 * minutter, np.zeros(len(par), bool), {}, start, 0
    M = h = kendt = np.full(len(par), np.nan)
    nr = {p: j for j, p in enumerate(par)}
    while time.time() < slut:
        try:
            t, B = bud()
            if not all(np.isfinite(B.get(f"{c}/{v}", (np.nan,))).all() for c in STORE for v in ("USD", "EUR")) or t - kurser.seneste[0] > 3:
                foer[:] = False
                continue                                                                            # uden friske kurser gør botten ingenting
            M, h, glemt, bid, ask = m.nyt(B, kurser.seneste[1])
            kendt = np.where(np.isfinite(bid), bid, kendt)
            n += 1
            for k in konti:
                k.flyt(t, M, h, kendt, trin)
                for j, kurs, salgsbud in k.venter:                                                  # den langsomme konto får kun det, der stadig ligger der nu
                    if ask[j] <= kurs * (1 + 1e-6):
                        k.koeb(j, t, salgsbud)
                k.venter = []
            if start + VARM < t < slut - STOP:
                for j in sorted(np.flatnonzero(glemt & foer), key=lambda j: ask[j] / M[j])[:4]:
                    if vent.get(j, 0) > t or max(k.plads(j) for k in konti) < 1:
                        continue
                    set_ += 1
                    vent[j] = t + 5
                    salgsbud = [x for x in bog(par[j]) if x[0] <= ask[j] * (1 + 1e-6)]
                    naaet += bool(salgsbud)
                    for k in konti:
                        if ask[j] * (1 + k.mindst) >= M[j]:
                            continue
                        if k.langsom:
                            k.venter.append((j, ask[j], salgsbud))
                        elif salgsbud:
                            k.koeb(j, time.time(), salgsbud)
            foer = glemt
            if n % 10 == 0:
                til = time.time()
                if any(k.ejer for k in konti):
                    for u, p, kurs, maengde in koeb_siden(int(hentet * 1000)):
                        for k in konti:
                            if p in nr and hentet < u <= til:
                                k.handel(nr[p], u, kurs, maengde)
                hentet = til
        except (RuntimeError, OSError, KeyError, ValueError) as e:
            print("revolutx_live:", repr(e)[:200], flush=True)
            foer[:] = False
    for k in konti:
        k.flyt(time.time(), M, h, kendt, trin, luk=True)
    return time.time() - start, set_, naaet


# ---------- regnskabet ----------

def laes(data=rx.DATA):
    ud = []
    for navn in ("revolutx_live_gange.csv", "revolutx_live.csv"):
        f = data / navn
        ud.append(list(csv.DictReader(f.open())) if f.exists() else [])
    return ud


def main(minutter=320., data=rx.DATA, nu=None):
    gange, _ = laes(data)
    nu = nu or datetime.now(timezone.utc)
    dag, starter = str(nu.date()), sorted({r["start"] for r in gange})
    if not START <= dag <= SLUT or sum(s[:10] == dag for s in starter) >= GANGE or starter and nu - datetime.fromisoformat(starter[-1]) < timedelta(hours=MELLEMRUM):
        print("revolutx_live: kører ikke nu")
        return
    saldi = {k: v[0] for k, v in KONTI.items()} | {r["konto"]: float(r["saldo"]) for r in gange}
    par, trin = vaelg(dag)
    kurser = Binance(sorted({p.split("/")[0] for p in par} | {*STORE}))
    kurser.start()
    konti = [Konto(k, saldi[k], *v[1:], froe=int(nu.timestamp())) for k, v in KONTI.items()]
    sek, set_, naaet = koer(par, trin, konti, minutter, kurser)
    for navn, kol, rows in (("revolutx_live_gange.csv", KOL_GANGE, [dict(start=nu.strftime("%Y-%m-%dT%H:%MZ"), minutter=round(sek / 60), konto=k.navn, saldo=round(k.penge, 4), afkast=round(k.penge / k.start - 1, 6), handler=len(k.handler), set=set_, naaet=naaet) for k in konti]),
                            ("revolutx_live.csv", KOL, [dict(h, par=par[h["j"]], koebskurs=f"{h['koebskurs']:.8g}", salgskurs=f"{h['salgskurs']:.8g}") for k in konti for h in k.handler])):
        ny = not (data / navn).exists()
        with (data / navn).open("a", newline="") as f:
            w = csv.DictWriter(f, kol, lineterminator="\n", extrasaction="ignore")
            if ny:
                w.writeheader()
            w.writerows(rows)
    print("revolutx_live", round(sek / 60), "minutter,", set_, "glemte salgsbud,", naaet, "lå der stadig |", " ".join(f"{k.navn} {100 * (k.penge / k.start - 1):+.2f}% ({len(k.handler)})" for k in konti))


def site_data(gange, handler):
    konti = []
    for navn, v in KONTI.items():
        G, H = [r for r in gange if r["konto"] == navn], [float(r["resultat"]) for r in handler if r["konto"] == navn]
        saldo = float(G[-1]["saldo"]) if G else v[0]
        konti.append(dict(id=navn, start=v[0], saldo=saldo, afkast=saldo / v[0] - 1, handler=len(H), plus=sum(x > 0 for x in H), snit=float(np.mean(H)) if H else 0.))
    G = [r for r in gange if r["konto"] == "live-1"]
    return dict(start=START, slut=SLUT, konti=konti, gange=len(G), timer=sum(float(r["minutter"]) for r in G) / 60, set=sum(int(r["set"]) for r in G), naaet=sum(int(r["naaet"]) for r in G),
                handler=[dict(par=r["par"], koebt=int(r["koebt"]), koebskurs=float(r["koebskurs"]), solgt=int(r["solgt"]), salgskurs=float(r["salgskurs"]), beloeb=float(r["beloeb"]), resultat=float(r["resultat"]))
                         for r in sorted((r for r in handler if r["konto"] == "live-1"), key=lambda r: -int(r["solgt"]))[:15]])


if __name__ == "__main__":
    sys.exit(main(*map(float, sys.argv[1:2])))
