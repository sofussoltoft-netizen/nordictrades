"""Kort prøve af de dybe konti på de rigtige bud: med bud kun 0,3 % under kursen, så der sker noget på et kvarter. Skriver, hvad der blev ramt, og hvordan det blev solgt igen. Ingen kurser."""
import csv
import json
import os
import time
from pathlib import Path

from . import revolutx_live4 as lv, revolutx_ny4 as rx

lv.START, lv.VARM, lv.STOP, lv.HUSK = "2026-01-01", 150, 30, 1800; rx.DYBT, rx.DYBE_BUD = float(os.environ.get("DYBT", .003)), int(os.environ.get("BUD", 10))
ud = Path("/tmp/live"); ud.mkdir(exist_ok=True); tael = {}; t0 = time.time(); byd, ramt, nyt = lv.Dyb.byd, lv.Dyb.ramt, lv.DybeSalg.nyt; hist = []


def pak(navn):
    f = getattr(lv, navn)
    def g(*a, **k):
        t = time.time(); r = f(*a, **k); x = tael.setdefault(navn, [0, 0.]); x[0] += 1; x[1] += time.time() - t; return r
    setattr(lv, navn, g)


def byd2(self, t, M, trin, valgt):
    byd(self, t, M, trin, valgt); hist.append((self.navn, len(self.bud), sum(b for b, _ in self.bud.values()) / self.start, sum(e["brugt"] for e in self.ejer.values()) / self.start, self.penge / self.start))


def ramt2(self, j, t, beloeb, kurs):
    M = self._M[j] if hasattr(self, "_M") else float("nan"); print("LD4 ramt %s kl. +%.0f s, par nr. %d, %.2f USD, %.2f%% under kursen nu, registreret %.1f s efter" % (self.navn, t - t0, j, beloeb, 100 * (M / kurs - 1), time.time() - t), flush=True); ramt(self, j, t, beloeb, kurs)


def nyt2(self, t, M, maa):
    nyt(self, t, M, maa); lv.Dyb._M = M


for n in ("bud", "bog", "handler_siden"): pak(n)
lv.Dyb.byd, lv.Dyb.ramt, lv.DybeSalg.nyt = byd2, ramt2, nyt2
lv.main(float(os.environ.get("MIN", 14)), ud, dybe=True)
print("LD4 kald:", {k: (n, "%.2f s" % (s / n)) for k, (n, s) in tael.items()}, "runder", len(hist) / 4)
for navn in lv.DYBE:
    H = [h for h in hist if h[0] == navn and h[1]]; print("LD4", navn, "runder med bud", len(H), "| bud i snit %.1f, bundet %.0f%%, mønter for %.0f%%, lavest kontant %.0f%%" % (tuple(sum(h[i] for h in H) / max(len(H), 1) * f for i, f in ((1, 1), (2, 100), (3, 100))) + (100 * min((h[4] for h in H), default=1),)))
for f in ("revolutx_dybe_gange.csv", "revolutx_dybe.csv"):
    for r in csv.DictReader(open(ud / f)): print("LD4", {k: v for k, v in r.items() if k not in ("koebskurs", "salgskurs")})
x = json.load(open(ud / "revolutx_dybe_salg.json")); print("LD4 dybe salg gemt for", len(x["salg"]), "par, størst", sorted(x["salg"].values())[-5:])
