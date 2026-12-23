"""Runde 40, del 2: skødesløse handler på One Trading. For hvert minut: hvor langt gik kursen ud over Binances laveste og højeste i samme og forrige minut (med kontraktens normale skævhed den seneste time)?
Så måles det, hvor meget en fast ordre d under/over ville have tjent mod Binances kurs 1, 5 og 30 minutter efter. Gebyr: fast ordre 0, luk til markedet 0,04 %. Kun samlede tal."""
import pickle
import time

import numpy as np

D = (.0005, .001, .002, .003, .005, .01)


def main():
    t0 = time.time(); I, O, B = pickle.load(open("onexdata/minutter.pkl", "rb")); alle = {d: [] for d in D}
    for n, a in O.items():
        m, q = n.split("_")[:2]
        if m not in B or not len(B[m]) or I[n]["type"] == "SPOT" and m == "USDC": continue
        b = B[m]; t = np.intersect1d(a[:, 0].astype(int), b[:, 0].astype(int)); a = a[np.isin(a[:, 0].astype(int), t)]; b = b[np.isin(b[:, 0].astype(int), t)]
        if len(t) < 5000: continue
        hand = a[:, 5] > 0; r = np.where(hand, a[:, 4] / b[:, 4], np.nan); sk = np.full(len(t), np.nan); u = []                              # skævhed: median af de seneste 30 minutter med handel
        for i in range(len(t)):
            if len(u) >= 10: sk[i] = np.median(u[-30:])
            if hand[i]: u.append(r[i])
        lav, hoej = np.fmin(b[:, 3], np.r_[np.nan, b[:-1, 3]]) * sk, np.fmax(b[:, 2], np.r_[np.nan, b[:-1, 2]]) * sk; luk = b[:, 4] * sk; ud = []
        for d in D:
            k, s = hand & (a[:, 3] < lav * (1 - d)), hand & (a[:, 2] > hoej * (1 + d)); G = []
            for z, sd, kant in ((k, 1, lav * (1 - d)), (s, -1, hoej * (1 + d))):
                i = np.flatnonzero(z); G.append(np.c_[t[i], *[sd * (luk[np.minimum(i + h, len(t) - 1)] / kant[i] - 1) for h in (0, 1, 5, 30)], a[i, 5]] if len(i) else np.zeros((0, 6)))
            g = np.concatenate(G); alle[d].append(g); dage = (t[-1] - t[0]) / 1440; ny = g[g[:, 0] * 60 >= 1796774400]
            ud.append("%.2f%%: %.2f/dag (siden 9. dec. %.2f), efter 0/1/5/30 min %s, i plus %.0f%%" % (100 * d, len(g) / dage, len(ny) / 14, "/".join("%+.2f" % (100 * np.nanmean(g[:, j])) for j in (1, 2, 3, 4)) if len(g) else "-", 100 * np.nanmean(g[:, 2] > 0) if len(g) else 0))
        print("OV %-12s %d dage, handel i %.0f%% af minutterne | " % (n, dage, 100 * hand.mean()), " | ".join(ud), flush=True)
    for d in D: g = np.concatenate(alle[d]); ny = g[g[:, 0] * 60 >= 1796774400]; print("OV ALLE %.2f%%: %d gange, siden 9. dec. %d (%.1f pr. dag) | gevinst efter 1/5/30 min %s | siden 9. dec. %s" % (100 * d, len(g), len(ny), len(ny) / 14, "/".join("%+.3f%%" % (100 * np.nanmean(g[:, j])) for j in (2, 3, 4)), "/".join("%+.3f%%" % (100 * np.nanmean(ny[:, j])) for j in (2, 3, 4)) if len(ny) else "-"))
    print("OV færdig", round(time.time() - t0))


if __name__ == "__main__":
    main()
