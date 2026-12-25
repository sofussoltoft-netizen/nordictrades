"""Glemte bud med rigtige penge på Revolut X. Samme regel som papirkontoen begge-4 (revolutx_live.py), men kun par i dollar, så der kun skal ligge dollar på kontoen.

    python -m bots.rigtig opsaet     laver nøglen og gemmer opsætningen på denne maskine
    python -m bots.rigtig tjek       prøver nøglen og viser saldo og gebyrer. Handler ikke
    python -m bots.rigtig proev      følger de rigtige kurser, men lader kun som om den handler
    python -m bots.rigtig start      handler med rigtige penge
    python -m bots.rigtig status     viser resultatet indtil nu
    python -m bots.rigtig nulstil    begynder forfra på regnskabet, efter at bremsen har slået til

Ctrl-C eller "systemctl stop" får den til at sælge alt og slukke.

Bremser: Den bruger højst det beløb, der står i opsætningen, og højst en fjerdedel i én mønt. Har den tabt en femtedel af beløbet, sælger den alt og stopper, til "nulstil" bliver kørt.
Den sælger kun det, den selv har købt. Handl ikke selv på kontoen, mens den kører, for den regner alle handler i dens mønter som sine egne.
Alt er solgt før midnat UTC. Stopper programmet, sælges alt. Går maskinen ned, sælges resten til markedet, næste gang botten starter.

Nøglen må aldrig ligge i repoet. Den ligger i mappen ~/.nordictrades, som kun ejeren kan læse.
"""
import base64
import getpass
import json
import os
import signal
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from datetime import datetime, timezone
from decimal import ROUND_CEILING, ROUND_FLOOR, Decimal
from pathlib import Path

import numpy as np

from . import revolutx as rx
from . import revolutx_live as rl

MAPPE = Path(os.environ.get("NORDICTRADES_MAPPE", Path.home() / ".nordictrades"))
VAERT, ROD = "https://revx.revolut.com", "/api/1.0"
UNDER, OVER, LEVETID, KOEBSBUD = rx.BEGGE_VEJE
STOPTAB = .2                     # stop, når så stor en del af beløbet er tabt
FLYT = 2e-4                      # et salgsbud flyttes først, når prisen har ændret sig så meget
RO = 5                           # sekunder mellem to forsøg i samme par
BLIND, BLINDT_SALG = 10, 300      # sekunder uden friske kurser, før salgsbuddene trækkes tilbage, og før alt sælges
ORDRER = 900                     # Revolut tillader 1.000 nye ordrer om dagen. Resten gemmes til at sælge
SIDSTE_KOEB, LUKKER = 82800, 86100          # ingen køb efter kl. 23, og alt sælges fra kl. 23.55 UTC


class Afvist(Exception):
    """Revolut X sagde nej. Der er ikke sket noget."""


class Uvist(Exception):
    """Der kom intet klart svar, så ordren kan være gået igennem. Næste runde ser efter."""


def rund(x, trin, op=False):
    """Et tal rundet til børsens mindste trin, som tekst."""
    trin = Decimal(str(trin))
    return format((Decimal(repr(float(x))) / trin).to_integral_value(ROUND_CEILING if op else ROUND_FLOOR) * trin, "f")


# ---------- børsen ----------

class Boers:
    """Den rigtige konto. Hver forespørgsel skrives under med den private nøgle, som aldrig forlader maskinen."""

    def __init__(self, noegle, privat):
        self.noegle, self.privat = noegle, privat

    def kald(self, metode, sti, krop=None, **q):
        sti, q = ROD + sti, urllib.parse.urlencode(q)
        tekst = json.dumps(krop, separators=(",", ":")) if krop is not None else ""
        for forsoeg in range(3 if metode == "GET" else 1):
            nu = str(int(time.time() * 1000))
            skrevet = base64.b64encode(self.privat.sign((nu + metode + sti + q + tekst).encode())).decode()
            hoved = {"X-Revx-API-Key": self.noegle, "X-Revx-Timestamp": nu, "X-Revx-Signature": skrevet, "Accept": "application/json", "User-Agent": "Mozilla/5.0"} | ({"Content-Type": "application/json"} if tekst else {})
            try:
                with urllib.request.urlopen(urllib.request.Request(VAERT + sti + ("?" + q if q else ""), tekst.encode() or None, hoved, method=metode), timeout=10) as r:
                    svar = r.read()
                    return json.loads(svar) if svar else {}
            except urllib.error.HTTPError as e:
                fejl = f"{e.code} på {metode} {sti}: {e.read()[:300].decode(errors='replace')}"
                if e.code < 500 and not (e.code == 429 and metode == "GET"):
                    raise Afvist(fejl) from None
            except (OSError, ValueError) as e:
                fejl = f"{metode} {sti}: {e!r}"
            time.sleep(.5 * (forsoeg + 1))
        raise Uvist(fejl)

    def saldi(self):
        """{mønt: (fri, i alt)}"""
        r = self.kald("GET", "/balances")
        return {x["currency"]: (float(x["available"]), float(x["total"])) for x in (r.get("data", []) if isinstance(r, dict) else r)}

    def aktive(self):
        """Åbne bud: [dict(id, par, side, kurs, rest)]"""
        r = self.kald("GET", "/orders/active", limit=300)["data"]
        return [dict(id=x["id"], par=x["symbol"].replace("-", "/"), side=x["side"], kurs=float(x.get("price") or "nan"), rest=float(x.get("leaves_quantity") or x.get("quantity") or 0)) for x in r]

    def handler(self, par, fra):
        """Vores egne handler i et par siden et tidspunkt: [(id, side, kurs, mængde, fast bud?)]"""
        ud, q = {}, dict(start_date=int(fra * 1000), end_date=int(time.time() * 1000) + 1000, limit=100)
        for _ in range(20):
            r = self.kald("GET", f"/trades/private/{par.replace('/', '-')}", **q)
            ud |= {x["tid"]: (x["tid"], x["s"], float(x["p"]), float(x["q"]), bool(x["im"])) for x in r["data"]}
            q["cursor"] = (r.get("metadata") or {}).get("next_cursor")
            if not q["cursor"] or not r["data"]:
                break
        return [*ud.values()]

    def laeg(self, par, side, kurs, antal, straks=False):
        self.kald("POST", "/orders", dict(client_order_id=str(uuid.uuid4()), symbol=par.replace("/", "-"), side=side,
                                          order_configuration=dict(limit=dict(price=kurs, base_size=antal, time_in_force="ioc" if straks else "gtc"))))

    def flyt(self, id, kurs):
        self.kald("PUT", f"/orders/{id}", dict(client_order_id=str(uuid.uuid4()), price=kurs))

    def fjern(self, id):
        self.kald("DELETE", f"/orders/{id}")

    def marked(self, bud, andres):
        pass


class Proeveboers:
    """Lader som om. Køb lykkes altid, og et salgsbud bliver taget, når nogen byder så meget eller køber dyrere."""

    def __init__(self, usd):
        self.penge, self.bud, self.egne, self.n = {"USD": usd}, {}, [], 0

    def _handel(self, par, side, kurs, antal, fast):
        m, tegn = par.split("/")[0], 1 if side == "buy" else -1
        self.penge[m] = self.penge.get(m, 0.) + tegn * antal
        self.penge["USD"] -= tegn * antal * kurs + (0 if fast else antal * kurs * rx.TAKER)
        self.n += 1
        self.egne.append((time.time(), par, (str(self.n), side, kurs, antal, fast)))

    def saldi(self):
        laast = {b["par"].split("/")[0]: b["rest"] for b in self.bud.values()}
        return {m: (x - laast.get(m, 0.), x) for m, x in self.penge.items()}

    def aktive(self):
        return [dict(b) for b in self.bud.values()]

    def handler(self, par, fra):
        return [h for t, p, h in self.egne if p == par and t >= fra]

    def laeg(self, par, side, kurs, antal, straks=False):
        if straks:
            return self._handel(par, side, float(kurs), float(antal), False)
        self.n += 1
        self.bud[str(self.n)] = dict(id=str(self.n), par=par, side=side, kurs=float(kurs), rest=float(antal))

    def flyt(self, id, kurs):
        self.bud[id]["kurs"] = float(kurs)

    def fjern(self, id):
        self.bud.pop(id, None)

    def marked(self, bud, andres):
        """bud: {par: bedste købsbud}, andres: [(par, kurs, mængde)] siden sidst."""
        for id, b in [*self.bud.items()]:
            taget = b["rest"] if bud.get(b["par"], 0.) >= b["kurs"] else min(b["rest"], sum(m for p, k, m in andres if p == b["par"] and m > 0 and k > b["kurs"]))
            if taget > 0:
                self._handel(b["par"], "sell", b["kurs"], taget, bud.get(b["par"], 0.) < b["kurs"])
                b["rest"] -= taget
                if b["rest"] * b["kurs"] < .01:
                    del self.bud[id]


# ---------- botten ----------

class Bot:
    """Holder styr på, hvad botten selv har købt. Mængden læses fra saldoen og pengene fra kontoens egne handler, så et tabt svar aldrig får den til at regne forkert."""

    def __init__(self, boers, usd, fil, par=None):
        self.boers, self.usd, self.fil, self.par = boers, usd, Path(fil), par or {}
        self.S = json.loads(self.fil.read_text()) if self.fil.exists() else dict(begyndt=round(time.time()), usd=usd, tjent=0., handler=0, plus=0, stoppet=None, pos={})
        self.vent, self.ordrer, self.luk, self.bid, self.under = {}, [0, 0], False, {}, 0

    def gem(self):
        ny = self.fil.with_suffix(".ny")
        ny.write_text(json.dumps(self.S, indent=1))
        ny.replace(self.fil)

    def skriv(self, hvad, **k):
        r = dict(tid=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), hvad=hvad, **k)
        with self.fil.with_name(self.fil.stem + "_log.jsonl").open("a") as f:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(r["tid"], hvad, *(f"{a}={b}" for a, b in k.items()), flush=True)

    def _proev(self, hvad, par, f, *a, **k):
        """Sender noget til børsen. Et nej eller et tabt svar bliver skrevet ned, og næste runde ser, hvordan det gik."""
        try:
            f(*a, **k)
            return True
        except (Afvist, Uvist) as e:
            self.skriv("fejl", ved=hvad, par=par, svar=str(e)[:200])
            self.vent[par], self.vent["salg" + par] = time.time() + RO, time.time() + 2
            return False

    def _ny_ordre(self):
        dag = int(time.time() // 86400)
        self.ordrer = [dag, self.ordrer[1] + 1 if self.ordrer[0] == dag else 1]

    def brugt(self):
        return sum(p["brugt"] - p["ind"] for p in self.S["pos"].values())

    def plads(self, par, fri):
        """Hvor mange dollar må der købes for i parret?"""
        p = self.S["pos"].get(par)
        i_alt = self.usd + min(self.S["tjent"], 0.) - self.brugt()                                  # gevinst bliver stående på kontoen, men der købes aldrig for mere end beløbet
        return max(0., min(i_alt, fri, rx.ANDEL * self.usd - (p["brugt"] if p else 0.)) / (1 + rx.TAKER))

    def koeb(self, par, salgsbud, saldi, t):
        """Køber et glemt salgsbud med en ordre, der enten bliver opfyldt med det samme eller forsvinder."""
        if self.luk or self.S["stoppet"] or self.vent.get(par, 0) > t or t % 86400 >= SIDSTE_KOEB or self.ordrer[1] >= ORDRER and self.ordrer[0] == int(t // 86400):
            return
        kurs, trin = max(k for k, _ in salgsbud), self.par[par]
        beloeb = min(self.plads(par, saldi.get("USD", (0., 0.))[0]), sum(k * m for k, m in salgsbud))
        antal = rund(beloeb / kurs, trin["base_step"])
        if float(antal) < trin["min_base"] or float(antal) * kurs < max(1., 1.05 * trin["min_quote"]):
            return
        m = par.split("/")[0]
        p = self.S["pos"].setdefault(par, dict(siden=t, foer=saldi.get(m, (0., 0.))[1], brugt=0., ind=0., koebt=0., solgt=0.))
        p["nyt"] = t
        p["brugt"] += float(antal) * kurs * (1 + rx.TAKER)                                          # et skøn, til handlen kan læses på kontoen
        self.gem()                                                                                  # før ordren, så købet huskes, hvis maskinen går ned
        self.vent[par] = t + RO
        self._ny_ordre()
        self.skriv("køber", par=par, kurs=rund(kurs, trin["quote_step"], True), antal=antal)
        self._proev("køb", par, self.boers.laeg, par, "buy", rund(kurs, trin["quote_step"], True), antal, straks=True)

    def afstem(self, par):
        """Regner købt, solgt og penge ud af kontoens egne handler."""
        p = self.S["pos"][par]
        H = self.boers.handler(par, p["siden"] - 1)
        for side, antal, penge, tegn in (("buy", "koebt", "brugt", 1), ("sell", "solgt", "ind", -1)):
            p[antal] = sum(m for _, s, _, m, _ in H if s == side)
            p[penge] = sum(k * m * (1 + tegn * rx.TAKER) for _, s, k, m, _ in H if s == side)           # gebyret regnes altid med, også på faste bud, så tallet hellere er for lavt
        p["fast"] = sum(m for _, s, _, m, fast in H if s == "sell" and fast)

    def pas_paa(self, saldi, aktive, M, h, bid, t):
        """Én runde for det, botten ejer: flytter salgsbud, sælger til glemte købsbud, sælger det for gamle og lukker det solgte."""
        self.bid |= {p: b for p, b in bid.items() if np.isfinite(b)}
        for par, p in [*self.S["pos"].items()]:
            trin, bud = self.par[par], [a for a in aktive if a["par"] == par and a["side"] == "sell"]
            fri, ialt = saldi.get(par.split("/")[0], (0., 0.))
            rest, b = ialt - p["foer"], self.bid.get(par, np.nan)
            smuler = rest < trin["min_base"] or np.isfinite(b) and rest * b < max(.02, trin["min_quote"])
            if t - p.get("nyt", t) > 2 or "nyt" not in p and smuler and not bud:
                self.afstem(par)
                if p["koebt"]:
                    p.pop("nyt", None)
                if smuler and not bud:                                                              # alt solgt, eller intet købt. Saldo og handler kan komme lidt forskudt
                    p.setdefault("tom", t)
                    if p["koebt"] and p["solgt"] + rest >= .99 * p["koebt"] or t - p["tom"] > 20:
                        self.slut(par, max(0., rest), b)
                        continue
                self.gem()
            if not smuler:
                p.pop("tom", None)
            if smuler or self.vent.get("salg" + par, 0) > t:
                continue
            for a in bud[1:]:
                self._proev("fjern", par, self.boers.fjern, a["id"])
            alder = t - p["siden"]
            if self.luk or self.S["stoppet"] or alder > LEVETID or t % 86400 >= LUKKER:
                if bud:                                                                             # først tilbage med buddet, og i næste runde sælges der til markedet
                    self._proev("fjern", par, self.boers.fjern, bud[0]["id"])
                elif np.isfinite(b) and float(antal := rund(min(rest, fri), trin["base_step"])) > 0:
                    self.vent["salg" + par] = t + 2
                    self._ny_ordre()
                    self._proev("salg til markedet", par, self.boers.laeg, par, "sell", rund(b * .98, trin["quote_step"]), antal, straks=True)
                continue
            if not np.isfinite(M.get(par, np.nan)):
                continue
            pris = M[par] * (1 + (max(OVER * h[par], .0002) if alder < LEVETID / 2 else 0.))
            glemt = np.isfinite(bid.get(par, np.nan)) and bid[par] > M[par] * (1 + KOEBSBUD)
            if glemt and p.get("glemt"):
                pris = min(pris, bid[par])
            p["glemt"] = bool(glemt)
            pris = rund(pris, trin["quote_step"], op=not (glemt and pris == bid[par]))
            if not bud:
                if float(antal := rund(min(rest, fri), trin["base_step"])) > 0 and self._proev("salgsbud", par, self.boers.laeg, par, "sell", pris, antal):
                    self._ny_ordre()
            elif rest > bud[0]["rest"] * 1.02 + float(trin["base_step"]):                            # der er købt mere, så buddet skal være større
                self._proev("fjern", par, self.boers.fjern, bud[0]["id"])
            elif abs(float(pris) / bud[0]["kurs"] - 1) > FLYT:
                self._proev("flyt", par, self.boers.flyt, bud[0]["id"], pris)
        self.bremse(saldi)

    def slut(self, par, rest, bid):
        p = self.S["pos"].pop(par)
        if p["koebt"]:
            if p["koebt"] - p["solgt"] - rest > .0005 * p["koebt"]:                                  # gebyret blev taget i mønter, så det skal ikke også trækkes i dollar
                p["brugt"] /= 1 + rx.TAKER
            r = p["ind"] + (rest * bid if np.isfinite(bid) else 0.) - p["brugt"]
            self.S["tjent"] += r; self.S["handler"] += 1; self.S["plus"] += r > 0
            self.skriv("solgt", par=par, brugt=round(p["brugt"], 2), resultat=round(r, 3), pct=round(100 * r / p["brugt"], 2), fast=round(p["fast"] / p["solgt"], 2) if p["solgt"] else 0,
                       minutter=round((time.time() - p["siden"]) / 60), tjent=round(self.S["tjent"], 2))
        else:
            self.skriv("for sent", par=par)                                                          # en anden nåede buddet før os
        self.gem()

    def stilling(self, saldi):
        """Tjent i alt i dollar, hvis alt blev solgt til markedet nu."""
        x = self.S["tjent"]
        for par, p in self.S["pos"].items():
            rest, b = max(0., saldi.get(par.split("/")[0], (0., 0.))[1] - p["foer"]), self.bid.get(par)
            if p["koebt"] and b:
                x += p["ind"] + rest * b * (1 - rx.TAKER) - p["brugt"]
        return x

    def bremse(self, saldi):
        x = self.stilling(saldi)
        self.under = self.under + 1 if x <= -STOPTAB * self.usd else 0
        if not self.S["stoppet"] and self.under >= 5:                                               # fem runder i træk, så en enkelt skæv kurs ikke slukker den
            self.S["stoppet"] = f"har tabt {-x:.2f} dollar"
            self.gem()
            self.skriv("STOPPER", grund=self.S["stoppet"])

    def traek_tilbage(self, aktive):
        for a in aktive:
            if a["par"] in self.S["pos"] and a["side"] == "sell":
                self._proev("fjern", a["par"], self.boers.fjern, a["id"])

    def saelg_alt(self, sekunder=120):
        """Sælger alt til markedet, også uden friske kurser fra Binance."""
        self.luk, slut = True, time.time() + sekunder
        while self.S["pos"] and time.time() < slut:
            try:
                _, B = rl.bud()
                bid = {p: b for p, (b, a) in B.items()}
                self.boers.marked(bid, [])
                self.pas_paa(self.boers.saldi(), self.boers.aktive(), {}, {}, bid, time.time())
            except (Afvist, Uvist, RuntimeError, OSError, KeyError, ValueError) as e:
                self.skriv("fejl", ved="sælg alt", svar=repr(e)[:200])
            time.sleep(1)
        if self.S["pos"]:
            self.skriv("ADVARSEL", grund="ikke alt blev solgt", par=[*self.S["pos"]])
        return not self.S["pos"]


def trin_for(P, L):
    return {p: dict(base_step=P[p]["base_step"], quote_step=P[p]["quote_step"], min_base=float(P[p]["min_order_size"]), min_quote=float(P[p].get("min_order_size_quote") or 0)) for p in L}


def doegn(bot, stop, slut):
    """Handler til midnat UTC eller til slut. Begynder med at måle parrenes normale spread i ti minutter."""
    dag = datetime.now(timezone.utc).date()
    L, _ = rl.vaelg(str(dag))
    P = rx.revolut("/configuration/pairs")
    P = P.get("data", P)
    L = [p for p in L if p.endswith("/USD") and P[p].get("status", "active") == "active"]
    nr, moenter = {p: j for j, p in enumerate(L)}, sorted({p.split("/")[0] for p in L} | {*rl.STORE})
    bot.par |= trin_for(P, L)
    kurser, sving = rl.Binance(moenter), rl.Binance(moenter, rl.udsving, 60)
    kurser.start(); sving.start()
    vilde, m, top = rl.Vilde(L, sving), rl.Marked(L, UNDER, plads=86000), np.arange(len(L)) < rx.ANTAL
    start = hentet = frisk = time.time()
    saldi, aktive = {}, []
    for u, p, _, maengde in rl.handler_siden(int((start - rl.HUSK) * 1000), sider=250):
        vilde.handel(u, p, maengde)
    foer, n, set_ = np.zeros(len(L), bool), 0, 0
    bot.skriv("i gang", par=len(L), beloeb=bot.usd)
    while not stop() and not bot.S["stoppet"] and time.time() < slut and datetime.now(timezone.utc).date() == dag:
        try:
            t, B = rl.bud()
            andres = []
            if n % 10 == 0:
                til = time.time()
                for u, p, kurs, maengde in rl.handler_siden(int(hentet * 1000)):
                    if hentet < u <= til:
                        vilde.handel(u, p, maengde)
                        andres.append((p, kurs, maengde))
                hentet = til
            n += 1
            bid = {p: B.get(p, (np.nan,))[0] for p in {*L, *bot.S["pos"]}}
            bot.boers.marked(bid, andres)
            saldi, aktive = (bot.boers.saldi(), bot.boers.aktive()) if bot.S["pos"] or n % 30 == 1 else (saldi, [])
            if not all(np.isfinite(B.get(f"{c}/{v}", (np.nan,))).all() for c in rl.STORE for v in ("USD", "EUR")) or t - kurser.seneste[0] > 3:
                foer = np.zeros(len(L), bool)
                bot.luk = t - frisk > BLINDT_SALG
                if BLIND < t - frisk <= BLINDT_SALG:
                    bot.traek_tilbage(aktive)
                else:
                    bot.pas_paa(saldi, aktive, {}, {}, bid, t)
                continue                                                                            # uden friske kurser købes der ikke
            frisk, bot.luk = t, False
            M, h, glemt, b, ask = m.nyt(B, kurser.seneste[1])
            maa = top & (h < rl.BREDEST[False]) | vilde.maa(t)
            glemt &= maa & (ask * (1 + UNDER) < M)
            if bot.S["pos"]:
                bot.pas_paa(saldi, aktive, dict(zip(L, M)), dict(zip(L, h)), {p: B[p][0] if p in B and B[p][1] > B[p][0] else np.nan for p in bid}, t)
            if t > start + rl.VARM:
                klar = [j for j in np.flatnonzero(glemt & foer) if bot.vent.get(L[j], 0) <= t and bot.plads(L[j], saldi.get("USD", (0., 0.))[0]) >= 1]
                for j in sorted(klar, key=lambda j: ask[j] / M[j])[:2]:
                    set_ += 1
                    salgsbud = [x for x in rl.bog(L[j])[0] if x[0] <= ask[j] * (1 + 1e-6)]
                    if salgsbud:
                        saldi = bot.boers.saldi()
                        bot.koeb(L[j], salgsbud, saldi, time.time())
                    else:
                        bot.vent[L[j]] = t + RO
            foer = glemt
            if n % 1200 == 0:
                bot.skriv("status", tjent=round(bot.stilling(saldi), 2), ejer=len(bot.S["pos"]), handler=bot.S["handler"], glemte_set=set_)
        except (Afvist, Uvist, RuntimeError, OSError, KeyError, ValueError) as e:
            bot.skriv("fejl", ved="runden", svar=repr(e)[:200])
            foer = np.zeros(len(L), bool)
            time.sleep(2)
    bot.saelg_alt()
    bot.luk = False


def koer(bot, minutter=None):
    """Kører døgn efter døgn, til nogen siger stop, eller bremsen slår til."""
    sagt_stop = []
    for s in (signal.SIGTERM, signal.SIGINT):
        signal.signal(s, lambda *_: sagt_stop.append(1))
    stop, slut = lambda: bool(sagt_stop), time.time() + 60 * (1e9 if minutter is None else minutter)
    if bot.S["pos"]:                                                                                # maskinen gik ned med mønter på hånden
        P = rx.revolut("/configuration/pairs")
        bot.par |= trin_for(P.get("data", P), bot.S["pos"])
        bot.saelg_alt()
        bot.luk = False
    while not stop() and not bot.S["stoppet"] and time.time() < slut:
        try:
            doegn(bot, stop, slut)
        except (Afvist, Uvist, RuntimeError, OSError, KeyError, ValueError) as e:
            bot.skriv("fejl", ved="start af døgnet", svar=repr(e)[:200])
            time.sleep(30)
    bot.skriv("slukket", tjent=round(bot.S["tjent"], 2), grund=bot.S["stoppet"] or ("stop" if stop() else "færdig"))


# ---------- opsætning ----------

def opsaet():
    from cryptography.hazmat.primitives import serialization as s
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
    MAPPE.mkdir(mode=0o700, exist_ok=True)
    pem, konf = MAPPE / "privat.pem", MAPPE / "opsaetning.json"
    if not pem.exists():
        with os.fdopen(os.open(pem, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "wb") as f:
            f.write(Ed25519PrivateKey.generate().private_bytes(s.Encoding.PEM, s.PrivateFormat.PKCS8, s.NoEncryption()))
    offentlig = s.load_pem_private_key(pem.read_bytes(), None).public_key().public_bytes(s.Encoding.PEM, s.PublicFormat.SubjectPublicKeyInfo).decode()
    print("Kopiér alt mellem linjerne, og sæt det ind på https://exchange.revolut.com/account/api-keys\n" + "-" * 40 + f"\n{offentlig}" + "-" * 40)
    noegle = getpass.getpass("Sæt den API-nøgle ind, Revolut X giver dig (den vises ikke): ").strip()
    usd = float(input("Hvor mange dollar må botten højst bruge? ").replace(",", "."))
    if len(noegle) != 64 or not 20 <= usd <= 1000:
        sys.exit("Nøglen er ikke på 64 tegn, eller beløbet er ikke mellem 20 og 1.000 dollar. Prøv igen.")
    with os.fdopen(os.open(konf, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), "w") as f:
        json.dump(dict(noegle=noegle, usd=usd), f)
    print("Gemt. Kør nu: python -m bots.rigtig tjek")


def aaben():
    from cryptography.hazmat.primitives.serialization import load_pem_private_key
    konf = json.loads((MAPPE / "opsaetning.json").read_text())
    return Boers(konf["noegle"], load_pem_private_key((MAPPE / "privat.pem").read_bytes(), None)), konf["usd"]


def tjek():
    boers, usd = aaben()
    saldi = boers.saldi()
    fri = saldi.get("USD", (0., 0.))[0]
    print("Nøglen virker. Saldo:", {m: x for m, (_, x) in saldi.items() if x > 0})
    print("Åbne bud:", len(boers.aktive()))
    print("Gebyrer:", json.dumps(boers.kald("GET", "/configuration/fees/tiers"))[:1500])
    print(f"Botten må bruge {usd} dollar, og der er {fri} klar." + ("" if fri >= usd else " Der mangler dollar på Revolut X."))


def status():
    f = MAPPE / "rigtig.json"
    if not f.exists():
        return print("Botten har ikke handlet endnu.")
    S = json.loads(f.read_text())
    L = [json.loads(x) for x in f.with_name("rigtig_log.jsonl").read_text().splitlines()]
    solgt, sent = [x for x in L if x["hvad"] == "solgt"], sum(x["hvad"] == "for sent" for x in L)
    print(f"Tjent: {S['tjent']:+.2f} dollar ({100 * S['tjent'] / S['usd']:+.1f} %). {S['handler']} handler, {S['plus']} i plus. Ejer nu: {', '.join(S['pos']) or 'intet'}." + (f" STOPPET: {S['stoppet']}" if S["stoppet"] else ""))
    if solgt:
        print(f"Vi nåede {len(solgt)} af {len(solgt) + sent} glemte bud. {100 * np.mean([x['fast'] for x in solgt]):.0f} % blev solgt til vores egen pris og resten til andres bud.")


def main(hvad="", *a):
    if hvad in ("opsaet", "tjek", "status"):
        return globals()[hvad]()
    if hvad == "proev":
        MAPPE.mkdir(mode=0o700, exist_ok=True)
        return koer(Bot(Proeveboers(145.), 145., MAPPE / "proev.json"), float(a[0]) if a else None)
    if hvad == "nulstil":
        f = MAPPE / "rigtig.json"
        S = json.loads(f.read_text())
        if S["pos"]:
            sys.exit("Botten ejer stadig mønter. Start den, så den kan sælge dem.")
        return f.rename(f.with_name(f"rigtig_{int(time.time())}.json")) and None
    if hvad == "start":
        boers, usd = aaben()
        try:
            boers.saldi()
        except Afvist as e:
            print("Revolut X siger nej til nøglen:", e)
            sys.exit(2)                                                                             # så systemd ikke prøver igen og igen
        return koer(Bot(boers, usd, MAPPE / "rigtig.json"))
    sys.exit(__doc__)


if __name__ == "__main__":
    main(*sys.argv[1:])
