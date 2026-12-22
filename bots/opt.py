"""Runde 24, fælles: gør en dags optionskurser klar. Alt i S&P-point (SPXW). XSP er en tiendedel: 1 point = 10 dollar pr. XSP-kontrakt, og XSP har kun strikes for hver 10. point.
Kursen er minuttets gennemsnit (vw). Den side, der er uden for pengene, bruges; den anden regnes ud af den (call - put = kurs - strike), fordi den handles for lidt."""
import os

import numpy as np

MAPPE, U = "revxdata", os.environ.get("UNDER", "SPXW")
N = 390


def dage(u=U):
    return sorted(f[len(u) + 3:-4] for f in os.listdir(MAPPE) if f.startswith(f"o_{u}_"))


def fyld(a, maks=5):
    """Fylder huller med den seneste kurs, højst maks minutter gammel."""
    i = np.where(np.isfinite(a), np.arange(len(a))[:, None], -10 ** 6); i = np.maximum.accumulate(i, 0)
    return np.where(np.arange(len(a))[:, None] - i <= maks, np.take_along_axis(a, np.maximum(i, 0), 0), np.nan)


def dag(d, u=U):
    """(strikes, call[minut, strike], put[minut, strike], kurs[minut], sidste minut). None hvis data er for tynde."""
    z = np.load(f"{MAPPE}/o_{u}_{d}.npz"); x = z["x"]; slut = str(z["naeste"]); T = int(slut[:2]) * 60 + int(slut[3:5]) - 570
    x = x[(x[:, 0] >= 0) & (x[:, 0] < T)]; K = np.unique(x[:, 1]); A = [np.full((T, len(K)), np.nan) for _ in range(2)]; Q = [np.zeros((T, len(K))) for _ in range(2)]
    for t in (0, 1):
        y = x[x[:, 2] == t]; A[t][y[:, 0].astype(int), np.searchsorted(K, y[:, 1])] = y[:, 4]; Q[t][y[:, 0].astype(int), np.searchsorted(K, y[:, 1])] = y[:, 5]
    C, P = fyld(A[0]), fyld(A[1]); G = K[None] + A[0] - A[1]                           # samme minut for begge
    F = np.full(T, np.nan); v = np.where(np.isfinite(G), 1 / (1 + np.fmin(A[0], A[1])), 0)
    for m in range(T):
        g = np.isfinite(G[m])
        if g.sum() >= 2:
            i = np.flatnonzero(g); i = i[np.argsort(np.abs(A[0][m, i] - A[1][m, i]))[:6]]; F[m] = np.median(G[m, i])
    F = fyld(F[:, None], 5)[:, 0]
    if np.isfinite(F).mean() < .95: return None
    otm = K[None] >= F[:, None]; C2 = np.where(otm, C, P + F[:, None] - K[None]); P2 = np.where(~otm, P, C - F[:, None] + K[None])
    return K, np.maximum(C2, 0.), np.maximum(P2, 0.), F, T
