"""Prøver papirforsøgets kode på gamle meldinger: samme tal som i den historiske test?"""
import time

from . import meldinger as m

if __name__ == "__main__":
    t0 = time.time(); M = m.meldinger(1767225600); print("MP", len(M), "meldinger i år på første side", flush=True)
    for x in M[-14:]:
        x["handler"] = m.afregn(x); print("MP", time.strftime("%F %H:%M", time.gmtime(x["tid"])), x["type"], *("%s %s" % (h["moent"], h.get("grund") or "%+.2f%% (ind %s ud %s, rente %+.2f)" % (100 * h["afkast"], time.strftime("%H:%M", time.gmtime(h["ind"])), time.strftime("%H:%M", time.gmtime(h["ud"])), 100 * h["rente"])) for h in x["handler"]), sep=" | ", flush=True)
    print("MP", {k: (len(v), v[-1][:3] if v else None) for k, v in m.regnskaber(M).items()}, "sek", round(time.time() - t0)); s = m.site_data(M); print("MP", len(str(s)), s["bots"][0]["afkast"])
