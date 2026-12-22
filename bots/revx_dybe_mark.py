"""Runde 37, del 2: tjener faste bud uden for prisen på selve handlen, eller kun fordi mønterne steg den aften?
For hvert salg, der gik under vores tænkte købsbud (og køb over vores salgsbud), måles kursen 10 sekunder, 1 minut og 10 minutter efter mod det, vi betalte. Det er uafhængigt af, om markedet steg. På de 5,4 optagne timer. Kun samlede tal."""
import glob
import os
import warnings
from collections import defaultdict

import numpy as np
from . import revolutx as rx, revx_snup_bbo2 as s2
from .revx_snup_bbo import fremad, loebende

warnings.filterwarnings("ignore"); MAPPE = "revxdata"; STORE = ("BTC", "ETH", "SOL", "XRP"); DYB = (.0002, .0004, .0006, .0008, .001, .0015, .002, .003, .005, .0075, .01)


def main():
    for fil in sorted(glob.glob(f"{MAPPE}/bbo*.npz")):
        z = np.load(fil, allow_pickle=False); par, rv, tid = [*z["par"]], z["rv"], z["rt"][:, 1]
        if len(tid) < 1500: continue
        ib = {b: i for i, b in enumerate(z["bi"])}; bv = z["bv"]; bm = fremad(z["bt"], bv.mean(2), tid); bsp = np.nanmedian((bv[:, :, 1] - bv[:, :, 0]) / bv.mean(2), 0); rm = rv.mean(2); H = {p: z[f"h{i}"] for i, p in enumerate(z["hp"])}
        bas = {}
        for q in ("USD", "EUR"):
            b = np.nanmedian([rm[:, par.index(f"{c}/{q}")] / bm[:, ib[c + "USDT"]] for c in STORE], 0); bas[q] = np.array([np.median(b[max(0, k - 60):k + 1]) for k in range(len(b))])
        midnat = np.floor(tid[0] / 86400) * 86400; t = tid - midnat; t0, t1 = t[600], t[-1] - 610; timer = (t1 - t0) / 3600
        S = defaultdict(list); pr_par = {}
        for p in par:
            a, v = p.split("/")
            if v not in bas or a + "USDT" not in ib or bsp[ib[a + "USDT"]] > .005 or p not in H or len(H[p]) < 5: continue
            F = bm[:, ib[a + "USDT"]] * bas[v]; j = par.index(p); sk = loebende(rm[:, [j]] / F[:, None] - 1, 10800, 600)[:, 0]; M = F * (1 + np.nan_to_num(sk)); at = lambda s: M[np.clip(np.searchsorted(t, s, side="right") - 1, 0, len(t) - 1)]
            x = H[p] - [midnat, 0, 0, 0]; x = x[(x[:, 0] > t0) & (x[:, 0] < t1)]
            if not len(x): continue
            g = a if a in STORE else "de andre"
            for side in (-1, 1):
                y = x[x[:, 3] == side] if side > 0 else x[x[:, 3] < 0]
                if not len(y): continue
                for lat in (.3, 1., 2.):
                    m0 = at(y[:, 0] - lat)
                    for d in DYB:
                        bud = m0 * (1 + side * d); ok = side * (y[:, 1] / bud - 1) > 2e-5
                        if not ok.any(): continue
                        # samme hændelse: handler inden for 1 sekund
                        ts = y[ok, 0]; b = bud[ok]; usd = y[ok, 2] * b * (1 if v == "USD" else 1.1); nr = np.cumsum(np.r_[True, np.diff(ts) > 1]) - 1; vol = np.bincount(nr, usd); f = np.unique(nr, return_index=True)[1]; e = [side * (b[f] / at(ts[f] + h) - 1) for h in (0., 10., 60., 600.)]
                        for navn in (g, p if g != "de andre" else None):
                            if navn: S[navn, side, lat, d].append(np.c_[ts[f], vol, *e, np.full(len(f), j)])
        print("DM", os.path.basename(fil), "timer %.1f" % timer, flush=True)
        for (navn, side, lat, d), L in sorted(S.items(), key=lambda z: (z[0][0], z[0][1], z[0][2], z[0][3])):
            if lat != 1. and "/" in navn: continue
            y = np.concatenate(L); w = np.minimum(y[:, 1], 145.); w5 = np.minimum(y[:, 1], 725.); s = w.sum()
            if len(y) < 4: continue
            top = 100 * np.sort(w * y[:, 4])[-1] / max((w * y[:, 4]).sum(), 1e-9)
            print("DM %-9s %s lat %.1f %.2f%% | %4d gange (%.1f i timen), %.0f USD i alt, efter 0 s/10 s/1 min/10 min %+.3f/%+.3f/%+.3f/%+.3f%% (median 1 min %+.3f, i plus %.0f%%) | højst 145 USD pr. gang: %+.2f USD i timen, 725: %+.2f, største enkelte %.0f%%" % (navn, "køb " if side < 0 else "salg", lat, 100 * d, len(y), len(y) / timer, y[:, 1].sum(), *(100 * (w * y[:, 2 + i]).sum() / s for i in range(4)), 100 * np.median(y[:, 4]), 100 * (y[:, 4] > 0).mean(), (w * y[:, 4]).sum() / timer, (w5 * y[:, 4]).sum() / timer, top), flush=True)


if __name__ == "__main__":
    main()
