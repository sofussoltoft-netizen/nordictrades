"""Runde 57b: den nye papirkontos egen kode (bots/meldinger.py) på de meldinger, hvor OKX havde mønten. Kun afkast i procent."""
import os
import time

from . import meldinger_ny as m


def main():
    F = m.okx_futures(); H = os.path.dirname(__file__); sidst = {}; print("KV futures", len(F), list(F.items())[:2], flush=True)
    for fil, typ, valg in (("korea_liste.txt", m.NOTERES[0], lambda y: y.startswith("noteres") and y.endswith("upbit")), ("kort_liste.txt", "fjernes", lambda y: True)):
        for l in open(os.path.join(H, fil)):
            p = l.split(); t, k = int(float(p[0])), p[1]
            if not valg(p[2]) or t < 1774800000: continue
            gentaget = t - sidst.get((k, fil), 0) < 86400; sidst[k, fil] = t
            if gentaget or k not in F or F[k][1] >= t or m.slut(t) < t + m.IND + m.MINDST: continue
            s = m.spread(m.hent(m.OKX + "market/books", instId=F[k][0], sz=400)["data"][0], F[k][2])
            x = dict(tid=t, type=typ, okx={k: [[t + m.IND, s]]}, handler=[dict(moent=k, grund="findes ikke på Kraken")]); m.afregn_okx(x); h = x["handler"][0]["okx"]
            print("KV", time.strftime("%F %H:%M", time.gmtime(t)), typ, k, "| spread", s, "|", h.get("grund") or "afkast %+.2f%% rente %+.2f%% minutter %d" % (100 * h["afkast"], 100 * h["rente"], (h["ud"] - h["ind"]) // 60), flush=True)
            time.sleep(.3)


if __name__ == "__main__": main()
