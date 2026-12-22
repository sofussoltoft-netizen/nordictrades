"""Runde 16, del 2: samme mønt i dollar og euro som en rigtig konto. Halvdelen af pengene i hver valuta. Er mønten billigere i den ene valuta end i den anden efter begge gebyrer, i to billeder i træk, købes og sælges den med det samme.
Ordrerne når frem `slip` billeder senere (ca. et sekund hver): købet sker kun, hvis salgsbuddet stadig ligger der, og salget sker til det bud, der så er. Beløbene i ordrebogen kendes ikke, så hvert køb er loftet."""
import glob
import itertools
import os

import numba as nb
import numpy as np

MAPPE = "revxdata"
UDELADT = {"USDC", "USDT", "EURC", "PAXG", "XAUT", "DAI", "USDS", "PYUSD", "RLUSD", "USDG"}


def laes(fil):
    z = np.load(fil, allow_pickle=False); par, rv, tid = list(z["par"]), z["rv"], z["rt"][:, 1]; rm = rv.mean(2)
    fx = np.nanmedian([rm[:, par.index(f"{c}/USD")] / rm[:, par.index(f"{c}/EUR")] for c in ("BTC", "ETH", "SOL", "XRP")], 0)
    S = sorted({p.split("/")[0] for p in par if p.endswith("/USD") and p.split("/")[0] + "/EUR" in par} - UDELADT)
    u, e = [par.index(c + "/USD") for c in S], [par.index(c + "/EUR") for c in S]
    return tid, S, rv[:, u, 0], rv[:, u, 1], rv[:, e, 0] * fx[:, None], rv[:, e, 1] * fx[:, None], z


@nb.njit(cache=True)
def konto(tid, bu, au, be, ae, K, lim, slip, loft, geb_k=.0009, geb_s=.0009, veksel=.0005):
    n, P = bu.shape; pu = pe = K / 2; ud = []; vent = np.zeros((P, 2)); vekslet = 0.
    for k in range(1, n - slip):
        for j in range(P):
            for r in range(2):
                kk, ss = (ae, bu) if r == 0 else (au, be)                                      # r = 0: køb i euro, sælg i dollar
                if vent[j, r] > k or not (kk[k, j] > 0 and ss[k, j] > 0): continue
                f = (1 - geb_s) / (1 + geb_k) - lim
                if not (ss[k, j] / kk[k, j] * f > 1 and ss[k - 1, j] / kk[k - 1, j] * f > 1): continue
                q = k + slip; vent[j, r] = q + 1
                if not kk[q, j] <= kk[k, j] * (1 + 1e-6) or not ss[q, j] > 0:
                    ud.append((float(j), float(r), float(k), 0., 0.)); continue
                v = min(loft * K, (pe if r == 0 else pu) / (1 + geb_k))
                if v < loft * K * .2: continue
                y = v / kk[q, j] * ss[q, j] * (1 - geb_s)
                if r == 0: pe -= v * (1 + geb_k); pu += y
                else: pu -= v * (1 + geb_k); pe += y
                ud.append((float(j), float(r), float(k), v, y - v * (1 + geb_k)))
        if min(pu, pe) < .15 * (pu + pe):                                                      # veksl tilbage til halvt af hver
            m = abs(pu - pe) / 2; vekslet += m; s = pu + pe - m * veksel; pu = pe = s / 2
    return (pu + pe) / K - 1, vekslet / K, ud


def main():
    for fil in sorted(glob.glob(f"{MAPPE}/bbo*.npz")):
        tid, S, bu, au, be, ae, z = laes(fil)
        if len(tid) < 1500: continue
        timer = (tid[-1] - tid[0]) / 3600
        print("T2", os.path.basename(fil), len(tid), "billeder, %.1f timer, %d mønter" % (timer, len(S)), flush=True)
        for (lim, slip), (navn, loft, gk, veksel) in itertools.product(itertools.product((0., .0002, .0005, .001, .002), (1, 2, 4)), (("25% pr. køb", .25, .0009, .0005), ("50% pr. køb", .5, .0009, .0005), ("25%, dyrere", .25, .0014, .002))):
            r, w, L = konto(tid, bu, au, be, ae, 145., lim, slip, loft, gk, .0009, veksel); L = np.array(L).reshape(-1, 5); h = L[L[:, 3] > 0]; g = h[:, 4] / h[:, 3] if len(h) else np.zeros(1)
            uden = np.sort(h[:, 4])[:-3].sum() / 145 if len(h) > 3 else 0
            print("T2 grænse %.2f%%, %d billeder frem, %-12s: %+.2f%% i alt (%+.3f%% i timen, uden de tre bedste handler %+.2f%%) | %d signaler, %d handlet, netto pr. handel %+.3f%% (median %+.3f, plus %.0f%%, værst %+.2f%%), køb i euro %.0f%%, vekslet %.1fx" % (
                100 * lim, slip, navn, 100 * r, 100 * r / timer, 100 * uden, len(L), len(h), 100 * g.mean(), 100 * np.median(g), 100 * (g > 0).mean(), 100 * g.min(), 100 * (h[:, 1] == 0).mean() if len(h) else 0, w), flush=True)
        r, w, L = konto(tid, bu, au, be, ae, 145., .0002, 1, .25); s = {}
        for j, d, k, v, y in L:
            if v: s.setdefault(S[int(j)] + (" euro" if d == 0 else " dollar"), []).append(100 * y / 145)
        print("T2 bidrag:", ", ".join("%s %dx %+.3f" % (c, len(v), sum(v)) for c, v in sorted(s.items(), key=lambda x: -abs(sum(x[1])))[:25]), flush=True)


if __name__ == "__main__":
    main()
