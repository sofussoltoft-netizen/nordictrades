"""Prøver den live papirbot i en halv time: kan den hente alt, og ser handlerne rigtige ud? For hvert glemt salgsbud skrives, hvor mange penge der lå i ordrebogen, og hvor længe det blev liggende. Ingen kurser gemmes."""
import csv
import os
import time
from pathlib import Path

import numpy as np
from . import revolutx_ny as rx, revolutx_live3 as lv

lv.START, lv.STOP = "2026-01-01", 300
if os.environ.get("HURTIG"): lv.VARM, lv.STOP = 240, 60                                                 # kort prøve af, om alt virker
ud = Path("/tmp/live"); ud.mkdir(exist_ok=True); t0 = time.time(); tael, sete, hoeje, M, EFTER = {}, [], [], {}, (60, 300, 900, 1800, 3600)
bud, bog, koeb, nyt = lv.bud, lv.bog, lv.handler_siden, lv.Marked.nyt


def tid(navn, a, n):
    x = tael.setdefault(navn, [0, 0., 0]); x[0] += 1; x[1] += time.time() - a; x[2] += n


def bud2():
    a = time.time(); t, B = bud(); tid("bud", a, len(B))
    for e in sete:
        if e["slut"] is None and not B.get(e["par"], (0, 0))[1] <= e["ask"] * (1 + 1e-6): e["slut"] = t
    return t, B


def nyt2(self, B, K):
    r = nyt(self, B, K); M.update({"/".join(p): (r[0][j], r[1][j], r[3][j], r[4][j]) for j, p in enumerate(self.par)}); nu = time.time()
    for e in sete:                                                                                    # hvad kunne mønten sælges for bagefter?
        for s in EFTER:
            if s not in e["efter"] and nu >= e["t"] + s: m, _, b, _ = M[e["par"]]; e["efter"][s] = (b / e["ask"] - 1, m / e["ask"] - 1)
    return r


def bog2(par):
    a = time.time(); r, kb = bog(par); tid("bog", a, len(r)); m, h, b, ask = M[par]
    if not ask * 1.0025 < m: hoeje.append((a, par, b / m - 1, [round(p * q, 1) for p, q in kb if p >= b * (1 - 1e-6)])); return r, kb
    sete.append(dict(t=a, par=par, ask=ask, fordel=m / ask - 1, h=h, bud=b / m - 1, usd=[round(p * q, 1) for p, q in r if p <= ask * (1 + 1e-6)], naeste=[round(100 * (m / p - 1), 2) for p, q in r[:4]], slut=None, efter={})); return r, kb


def koeb2(ms, sider=10):
    a = time.time(); r = koeb(ms, sider); tid("handler, tre timer" if sider > 10 else "handler_siden", a, len(r)); return r


lv.bud, lv.bog, lv.handler_siden, lv.Marked.nyt = bud2, bog2, koeb2, nyt2
maa, VED = lv.Vilde.maa, []


def maa2(self, t):
    r = maa(self, t)
    if not VED or t - VED[-1][0] > 600:
        v = {m: self.sving.seneste[1].get(m, 0.) for m in self.moenter}; VED.append((t, len(self.moenter), sum(x >= lv.UDSVING for x in v.values()), int(r[rx.ANTAL:].sum()), sorted(((round(100 * x), m) for m, x in v.items()), reverse=True)[:12]))
    return r


lv.Vilde.maa = maa2
lv.main(float(os.environ.get("MIN", "35")), ud)
print("LV kald, sekunder pr. kald, svar pr. kald:", {k: (n, round(s / n, 2), round(m / n, 1)) for k, (n, s, m) in tael.items()}, "| sek. i alt", round(time.time() - t0))
for t, a, b, c, d in VED: print("LV", time.strftime("%H:%M", time.gmtime(t)), a, "par,", b, "mønter har svinget nok,", c, "ekstra par må købes | mest:", d)
for vild in (False, True):
    for r in csv.DictReader((ud / lv.FILER[vild][0]).open()): print("LV", " ".join(f"{k}={v}" for k, v in r.items()))
print("LV glemte salgsbud set:", len(sete), "| lå der stadig i ordrebogen:", sum(bool(e["usd"]) for e in sete), "| USD i dem: 10/25/50/75/90 %:", " ".join("%.0f" % x for x in np.percentile([sum(e["usd"]) for e in sete if e["usd"]] or [0], (10, 25, 50, 75, 90))),
      "| lå der median %.0f s" % np.median([(e["slut"] or time.time()) - e["t"] for e in sete] or [0]))
for s in EFTER:
    x = np.array([e["efter"][s] for e in sete if s in e["efter"]]); x = x[np.isfinite(x).all(1)] if len(x) else x
    if len(x): print("LV efter %d min (%d bud): bedste købsbud er i snit %+.2f%% over vores købspris (median %+.2f%%), Binance %+.2f%% (median %+.2f%%)" % (s / 60, len(x), *[100 * f(x[:, i]) for i in (0, 1) for f in (np.mean, np.median)]))
print("LV købsbud, vi prøvede at sælge til:", len(hoeje), "| lå der stadig:", sum(bool(x[3]) for x in hoeje), "| bud mod Binance i snit %+.2f%%" % (100 * np.mean([x[2] for x in hoeje]) if hoeje else 0), "| USD i dem, median %.0f" % np.median([sum(x[3]) for x in hoeje if x[3]] or [0]))
for e in sete[:250]:
    print("LV", time.strftime("%H:%M:%S", time.gmtime(e["t"])), "%-12s %+.2f%% under Binance, halvt spread %.2f%%, bedste købsbud %+.2f%% mod Binance | i bogen %s USD, de billigste ligger %s %% under Binance | væk efter %s s" % (
        e["par"], 100 * e["fordel"], 100 * e["h"], 100 * e["bud"], e["usd"], [float(x) for x in e["naeste"]], round(e["slut"] - e["t"]) if e["slut"] else "over %d" % (time.time() - e["t"])))
for r in (r for vild in (False, True) for r in csv.DictReader((ud / lv.FILER[vild][1]).open())):
    print("LV", r["konto"], r["par"], "købt", time.strftime("%H:%M:%S", time.gmtime(int(r["koebt"]))), r["koebskurs"], "for", r["beloeb"], "solgt", time.strftime("%H:%M:%S", time.gmtime(int(r["solgt"]))), r["salgskurs"], "%+.2f%%" % (100 * float(r["resultat"])), r["maade"])
