"""Runde 16: samme mønt i dollar og euro på Revolut X. Er salgsbuddet i den ene valuta billigere end købsbuddet i den anden, kan man købe og sælge med det samme (0,09 % hver vej), uden at vente på en køber.
Regnes på de optagne bud: hvor tit, hvor længe, og hvad giver det efter gebyr, når vi først når frem i næste billede?"""
import glob
import os

import numpy as np

MAPPE, GEB = "revxdata", .0009


def main():
    for fil in sorted(glob.glob(f"{MAPPE}/bbo*.npz")):
        z = np.load(fil, allow_pickle=False); par, rv, tid = list(z["par"]), z["rv"], z["rt"][:, 1]
        if len(tid) < 1500: continue
        rm = rv.mean(2); timer = (tid[-1] - tid[0]) / 3600
        fx = np.nanmedian([rm[:, par.index(f"{c}/USD")] / rm[:, par.index(f"{c}/EUR")] for c in ("BTC", "ETH", "SOL", "XRP")], 0)          # dollar pr. euro
        H = {p: z[f"h{i}"] for i, p in enumerate(z["hp"])}
        oms = {p: (h[:, 1] * h[:, 2]).sum() / timer * 24 for p, h in H.items()}
        S = sorted({p.split("/")[0] for p in par if p.endswith("/USD") and p.split("/")[0] + "/EUR" in par} - {"USDC", "USDT", "EURC", "PAXG", "XAUT", "DAI", "USDS", "PYUSD", "RLUSD", "USDG"})
        print("TO", os.path.basename(fil), len(tid), "billeder, %.1f timer, %d mønter i begge valutaer" % (timer, len(S)), flush=True)
        R = []
        for c in S:
            u, e = par.index(c + "/USD"), par.index(c + "/EUR")
            bu, au, be, ae = rv[:, u, 0], rv[:, u, 1], rv[:, e, 0] * fx, rv[:, e, 1] * fx
            for navn, koeb, salg, kp in (("køb i euro", ae, bu, c + "/EUR"), ("køb i dollar", au, be, c + "/USD")):
                with np.errstate(all="ignore"):
                    g = salg * (1 - GEB) / (koeb * (1 + GEB)) - 1
                k = 1
                while k < len(tid) - 3:
                    if g[k] > 0 and g[k - 1] > 0:
                        n = k
                        while n < len(tid) - 1 and g[n] > 0: n += 1
                        t = H.get(kp, np.zeros((0, 4))); q = t[(t[:, 0] > tid[k] - 1) & (t[:, 0] < tid[n] + 1) & (t[:, 3] > 0)]
                        R.append((c, navn, tid[k] - tid[0], tid[n] - tid[k - 1], g[k], g[k + 1], g[k + 2], g[k - 1:n].max(), (q[:, 1] * q[:, 2]).sum(), oms.get(c + "/USD", 0), oms.get(c + "/EUR", 0)))
                        k = n + 1
                    k += 1
        A = np.array([r[2:] for r in R], float)
        if not len(A): print("TO ingen"); continue
        for navn, m in (("alle", np.ones(len(A), bool)), ("begge par over 5.000 om dagen", np.minimum(A[:, 7], A[:, 8]) > 5000), ("begge par over 20.000 om dagen", np.minimum(A[:, 7], A[:, 8]) > 20000)):
            for lim in (0, .001, .002, .004):
                a = A[m & (A[:, 2] > lim)]
                if len(a):
                    f = a[:, 3]; ok = f > -.05
                    print("TO %-32s over %.1f%% netto: %3d gange (%.1f i timen), varer median %.0f s | netto ved næste billede %+.3f%% (median %+.3f, plus %.0f%%), efter to billeder %+.3f%% | andre købte for median %.0f i mellemtiden, i %.0f%% af tilfældene slet intet" % (
                        navn, 100 * lim, len(a), len(a) / timer, np.median(a[:, 1]), 100 * np.nanmean(f[ok]), 100 * np.nanmedian(f), 100 * np.nanmean(f > 0), 100 * np.nanmean(a[:, 4][a[:, 4] > -.05]), np.median(a[:, 6]), 100 * (a[:, 6] == 0).mean()), flush=True)
        s = {}
        for r in R: s.setdefault(r[0] + " " + r[1], []).append(100 * r[5])
        print("TO mønter:", ", ".join("%s %dx %+.2f" % (c, len(v), np.mean(v)) for c, v in sorted(s.items(), key=lambda x: -len(x[1]))[:30]))


if __name__ == "__main__":
    main()
