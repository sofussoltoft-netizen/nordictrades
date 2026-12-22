"""Runde 24, del 2: overblik over salg og køb af optioner, der udløber samme dag. Valgt på februar 2024-juni 2025, tjekket på juli-december 2025. 2026 er låst og vises ikke her.
Omkostning pr. ben i S&P-point (1 point = 10 dollar pr. XSP-kontrakt): normalt 0,15 (halvt spread) + 0,07 (gebyr 0,65-0,70 dollar), hårdt 0,30 + 0,10. Ben, der udløber, koster intet."""
import os

import numpy as np

from .opt_salg import DD, E, UD, W

U = os.environ.get("UNDER", "SPXW"); OMK = dict(normal=.22, hård=.40)
z = np.load(f"revxdata/ops_{U}.npz"); d = z["d"]; G, KR, EM, M = (z[k].astype(float) for k in ("G", "KR", "EM", "M"))
TR, VA = d < "2025-07", (d >= "2025-07") & (d < "2026")
print("OV", U, "dage", len(d), "valg", TR.sum(), "tjek", VA.sum(), "| straddle kl. 9.31 i %% af kursen: median %.2f" % (100 * np.nanmedian(EM[TR | VA, 0, 0] / EM[TR | VA, 0, 1])),
      "| |luk-åbning| i %% median %.2f, snit %.2f, snit straddle %.2f" % (100 * np.nanmedian(np.abs(M[:, 1] / M[:, 0] - 1)[TR | VA]), 100 * np.nanmean(np.abs(M[:, 1] / EM[:, 0, 4] - 1)[TR | VA]), 100 * np.nanmean((EM[:, 0, 0] / EM[:, 0, 1])[TR | VA])))


def afkast(slags, c, koeb=False):
    """R[dag, e, afstand, bredde, udgang]: gevinst efter omkostninger i forhold til det mest, man kan tabe."""
    g = G[..., 0]; ben = G[..., 1]
    if slags == "begge": g, ben, kr, n = g[:, 0] + g[:, 1], ben[:, 0] + ben[:, 1], KR[:, 0] + KR[:, 1], 4
    else: s = 0 if slags == "put" else 1; g, ben, kr, n = g[:, s], ben[:, s], KR[:, s], 2
    w = np.array(W, float)[None, None, None]
    if koeb: return (-g - c * (n + ben)) / (kr + c * n)[..., None]
    risk = w - kr + c * n; return np.where((risk > 1)[..., None], (g - c * (n + ben)) / np.maximum(risk, 1)[..., None], np.nan)


def t(x): return np.nanmean(x, 0) / np.nanstd(x, 0) * np.sqrt(np.isfinite(x).sum(0))


if __name__ == "__main__":
    np.seterr(all="ignore"); import warnings; warnings.simplefilter("ignore")
    for koeb in (False, True):
        for slags in ("put", "call", "begge"):
            R = {k: afkast(slags, c, koeb) for k, c in OMK.items()}; a, b = np.nanmean(R["normal"][TR], 0), np.nanmean(R["normal"][VA], 0); h = np.nanmean(R["hård"][TR | VA], 0)
            navn = ("køb " if koeb else "salg ") + slags; f = np.isfinite(a) & np.isfinite(b)
            print("OV", navn, "udgaver", f.sum(), "| plus i valg %d, i tjek %d, i begge %d, også hårdt %d | snit pr. handel i %% af det mest, man kan tabe: valg %+.2f tjek %+.2f hårdt %+.2f" % ((a > 0)[f].sum(), (b > 0)[f].sum(), ((a > 0) & (b > 0))[f].sum(), ((a > 0) & (b > 0) & (h > 0))[f].sum(), 100 * a[f].mean(), 100 * b[f].mean(), 100 * h[f].mean()), flush=True)
            for i, u in enumerate(UD): print("OV  ", navn, "%-22s" % u, "valg %+.2f tjek %+.2f hårdt %+.2f" % tuple(100 * np.nanmean(x[..., i]) for x in (a, b, h)))
            for i, e in enumerate(E): print("OV  ", navn, "minut %3d" % e, "holdt til udløb, pr. afstand", " ".join("%g: %+.1f/%+.1f" % (dd, 100 * np.nanmean(a[i, j, :, 0]), 100 * np.nanmean(b[i, j, :, 0])) for j, dd in enumerate(DD)))
            T_ = t(R["normal"][TR | VA]); o = np.argsort(-np.where(f & (a > 0) & (b > 0), np.nan_to_num(T_), -99).ravel())[:8]
            for q in o:
                i = np.unravel_index(q, a.shape); print("OV   bedst", navn, "minut", E[i[0]], "afstand", DD[i[1]], "bredde", W[i[2]], UD[i[3]], "| valg %+.2f tjek %+.2f hårdt %+.2f t %.1f, handler %d, plus %.0f%%, værste %.0f%%" % (100 * a[i], 100 * b[i], 100 * h[i], T_[i], np.isfinite(R["normal"][(TR | VA,) + i]).sum(), 100 * np.nanmean(R["normal"][(TR | VA,) + i] > 0), 100 * np.nanmin(R["normal"][(TR | VA,) + i])), flush=True)
