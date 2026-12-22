"""Runde 15, del 3: samme regel på de optagne bud. Her er også de forældede salgsbud med, som ingen nåede at købe, så prøven er ikke skæv.
Botten ser alle par én gang i sekundet, køber når et salgsbud har ligget over X under Binances kurs i to billeder i træk, og får det kun, hvis det stadig lå der i næste billede."""
import glob
import os

import numpy as np

MAPPE = "revxdata"


def fremad(t, v, tid):
    return v[np.maximum(np.searchsorted(t, tid, side="right") - 1, 0)]


def loebende(v, n, mindst):
    """Median af de n foregående billeder (regnet hvert 10. billede), kun bagud."""
    ud = np.full(v.shape, np.nan)
    for k in range(mindst, len(v), 10):
        ud[k:k + 10] = np.nanmedian(v[max(0, k - n):k], 0)
    return ud


def main():
    for fil in sorted(glob.glob(f"{MAPPE}/bbo*.npz")):
        z = np.load(fil, allow_pickle=False); par, rv, tid = list(z["par"]), z["rv"], z["rt"][:, 1]
        if len(tid) < 1500:
            continue
        ib = {b: i for i, b in enumerate(z["bi"])}; bm = fremad(z["bt"], z["bv"].mean(2), tid); rm = rv.mean(2)
        F = np.full(rm.shape, np.nan)
        for q in ("USD", "EUR"):
            b = np.nanmedian([rm[:, par.index(f"{c}/{q}")] / bm[:, ib[c + "USDT"]] for c in ("BTC", "ETH", "SOL", "XRP")], 0)
            b = np.array([np.median(b[max(0, k - 60):k + 1]) for k in range(len(b))])
            for j, p in enumerate(par):
                a, v = p.split("/")
                if v == q and a + "USDT" in ib and a not in ("USDC", "USDT", "EURC", "PAXG", "XAUT", "DAI", "USDS", "PYUSD", "RLUSD", "USDG"):
                    F[:, j] = bm[:, ib[a + "USDT"]] * b
        with np.errstate(all="ignore"):
            skaev = loebende(rm / F - 1, 10800, 600); h = loebende((rv[:, :, 1] - rv[:, :, 0]) / rm / 2, 10800, 600)
        F = F * (1 + skaev); ask, bid = rv[:, :, 1], rv[:, :, 0]
        H = {p: z[f"h{i}"] for i, p in enumerate(z["hp"])}
        print("SB", os.path.basename(fil), len(tid), "billeder", round((tid[-1] - tid[0]) / 60), "minutter, par", int(np.isfinite(F[-1]).sum()), flush=True)
        for x in (.002, .003, .005):
            for blandt in ("spread 0,03-1 %",):
                R = []
                for j, p in enumerate(par):
                    if not np.isfinite(F[-1, j]):
                        continue
                    f, a, b = F[:, j], ask[:, j], bid[:, j]; hh = h[:, j]; t = H.get(p, np.zeros((0, 4)))
                    ok = (a * (1 + x) < f) & (np.abs(skaev[:, j]) < .01) & (hh > .0003) & (hh < .01) & (a > b)
                    k = 601
                    while k < len(tid) - 2:
                        if not (ok[k] and ok[k - 1]):
                            k += 1; continue
                        faaet = a[k + 1] <= a[k] * (1 + 1e-6)
                        koebt_af_andre = ((t[:, 0] > tid[k]) & (t[:, 0] < tid[k] + 5) & (t[:, 3] > 0) & (t[:, 1] <= a[k] * 1.00001)).any()
                        if not faaet:
                            R.append((p, k, 0, np.nan, np.nan, np.nan, koebt_af_andre, f[k] / a[k] - 1)); k += 5; continue
                        pris, solgt, slut = a[k] * 1.0009, None, len(tid) - 1
                        for g in range(k + 2, len(tid)):
                            s = f[g - 1] * (1 + (max(.8 * hh[g - 1], .0002) if tid[g] - tid[k] < 3600 else 0.))
                            if b[g] >= s or ((t[:, 0] > tid[g - 1]) & (t[:, 0] <= tid[g]) & (t[:, 3] > 0) & (t[:, 1] > s * 1.00002)).any():
                                solgt, slut = s, g; break
                        ud = solgt if solgt else b[-1] * .9991
                        R.append((p, k, 1, ud / pris - 1, tid[slut] - tid[k], float(solgt is not None), koebt_af_andre, f[k] / a[k] - 1))
                        k = max(slut, k + 5) if solgt else len(tid)
                if not R:
                    print("SB  over %.1f%%: ingen" % (100 * x)); continue
                r = np.array([q[1:] for q in R], float); m = r[:, 1] == 1; s = r[:, 4] == 1
                print("SB  over %.1f%%: %d muligheder, %d nået (%.0f%%), kant %.2f%% | solgt %d: %+.2f%% pr. handel, median %.0f min | ikke solgt endnu %d: %+.2f%% (til bedste bud) | alle %+.2f%%, plus %.0f%%, median %+.2f%% | taget af andre inden 5 s %.0f%%" % (
                    100 * x, len(r), m.sum(), 100 * m.mean(), 100 * r[:, 6].mean(), s.sum(), 100 * r[s, 2].mean() if s.any() else 0, np.median(r[s, 3]) / 60 if s.any() else 0, (m & ~s).sum(), 100 * r[m & ~s, 2].mean() if (m & ~s).any() else 0,
                    100 * r[m, 2].mean() if m.any() else 0, 100 * (r[m, 2] > 0).mean() if m.any() else 0, 100 * np.median(r[m, 2]) if m.any() else 0, 100 * r[:, 5].mean()), flush=True)
                g = {}
                for q in R:
                    if q[2]:
                        g.setdefault(q[0], []).append(100 * q[3])
                print("SB     par: " + ", ".join("%s %dx %+.2f" % (p, len(v), np.mean(v)) for p, v in sorted(g.items(), key=lambda y: -len(y[1]))[:25]), flush=True)


if __name__ == "__main__":
    main()
