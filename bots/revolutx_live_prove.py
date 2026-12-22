"""Prøver den live papirbot i en halv time: kan den hente alt, og ser handlerne rigtige ud? Ingen kurser gemmes."""
import csv
import os
import time
from pathlib import Path

from . import revolutx as rx, revolutx_live as lv

lv.START, lv.STOP = "2026-01-01", 300
ud = Path("/tmp/live"); ud.mkdir(exist_ok=True); t0 = time.time(); tael = {}
for navn in ("bud", "bog", "koeb_siden"):
    def maal(f=getattr(lv, navn), navn=navn):
        def g(*a):
            t = time.time(); r = f(*a); x = tael.setdefault(navn, [0, 0., 0]); x[0] += 1; x[1] += time.time() - t; x[2] += len(r) if navn != "bud" else len(r[1]); return r
        return g
    setattr(lv, navn, maal())
lv.main(float(os.environ.get("MIN", "35")), ud)
print("LV kald, sekunder pr. kald, svar pr. kald:", {k: (n, round(s / n, 2), round(m / n, 1)) for k, (n, s, m) in tael.items()}, "| sek. i alt", round(time.time() - t0))
for r in csv.DictReader((ud / "revolutx_live_gange.csv").open()):
    print("LV", r)
f = ud / "revolutx_live.csv"
for r in csv.DictReader(f.open()) if f.exists() else ():
    print("LV", r["konto"], r["par"], "købt", time.strftime("%H:%M:%S", time.gmtime(int(r["koebt"]))), r["koebskurs"], "for", r["beloeb"], "solgt", time.strftime("%H:%M:%S", time.gmtime(int(r["solgt"]))), r["salgskurs"], "%+.2f%%" % (100 * float(r["resultat"])), r["maade"])
