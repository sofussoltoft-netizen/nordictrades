"""Koreanske kursspring: når en mønt stiger på Upbit og bliver dyrere der end alle andre steder, falder den så bagefter på resten af verdens futures? Og omvendt?
Mønstret måles på Upbits timekurser; handlen regnes på Binances futures i åbningen af timen efter ("straks") eller en time senere. Lukkes senest 23 UTC. 0,2 % i omkostning (hårdt 0,4 %).
Udskriften har kun samlede tal."""
import glob
import itertools
import os
import pickle
from datetime import datetime, timezone

import numpy as np

LAAST = bool(os.environ.get("LAAST"))                 # 2026 vises kun for den udgave, der er valgt på 2022-25
HOLD = (1, 2, 4, 8, 12, 20)


def main():
    D = {}
    for f in glob.glob("nydata/**/upbit*.pkl", recursive=True): D |= pickle.load(open(f, "rb"))
    D = {m: v for m, v in D.items() if v[1] is not None and len(v[0]) > 500 and len(v[1]) > 500}
    t0 = int(datetime(2022, 1, 1, tzinfo=timezone.utc).timestamp()); N = (int(datetime(2026, 12, 1, tzinfo=timezone.utc).timestamp()) - t0) // 3600; J = sorted(D)
    U, V, O, C, Hh = (np.full((len(J), N), np.nan) for _ in range(5))
    for j, m in enumerate(J):
        u, b = D[m]
        i = ((u[:, 0] - t0) // 3600).astype(int); ok = (i >= 0) & (i < N); U[j, i[ok]] = u[ok, 4]; V[j, i[ok]] = u[ok, 5]
        i = ((b[:, 0] / 1000 - t0) // 3600).astype(int); ok = (i >= 0) & (i < N); O[j, i[ok]] = b[ok, 1]; C[j, i[ok]] = b[ok, 4]; Hh[j, i[ok]] = b[ok, 2]
    print(len(J), "mønter")
    forhold = U / C; niv = np.nanmedian(np.where(np.isfinite(forhold), np.log(forhold), np.nan)[[j for j, m in enumerate(J) if m in ("BTC", "ETH", "XRP", "SOL", "ADA")]], 0)
    prem = np.log(forhold) - niv
    prem -= np.array([np.round(np.nanmedian(p) / np.log(1000)) * np.log(1000) for p in prem])[:, None]          # 1000-kontrakter
    time_ = np.arange(N) % 24; aar = np.array([datetime.fromtimestamp(t0 + 3600 * i, timezone.utc).year for i in range(N)])
    r1 = np.full_like(U, np.nan); r1[:, 1:] = np.log(U[:, 1:] / U[:, :-1]); r3 = np.full_like(U, np.nan); r3[:, 3:] = np.log(U[:, 3:] / U[:, :-3])
    dp = np.full_like(U, np.nan); dp[:, 1:] = prem[:, 1:] - prem[:, :-1]
    vm = np.full_like(U, np.nan); cv = np.nancumsum(V, 1); vm[:, 169:] = V[:, 169:] / ((cv[:, 168:-1] - cv[:, :-169]) / 168)
    KRAV = {"præmie": (prem, (.005, .01, .02, .03, .05)), "præmie op 1t": (dp, (.005, .01, .02, .03)), "steget 1t": (r1, (.03, .05, .1, .15)), "steget 3t": (r3, (.05, .1, .2)), "handel x snit": (vm, (5, 10, 20, 50))}
    if os.environ.get("ARG") == "liste":                                                 # kun dag, mønt og afrundede kendetegn, ingen kurser
        for i in range(24, N):
            if i % 24 not in (0, 1) or (aar[i] > 2025 and not LAAST): continue
            for j in np.flatnonzero((vm[:, i] > 5) | (r3[:, i] > .04) | (r1[:, i] > .03)):
                f = lambda x: "nan" if not np.isfinite(x) else f"{x:.3f}"
                print("KL", i // 24, i % 24, J[j], f"{vm[j, i]:.1f}", f(r1[j, i]), f(r3[j, i]), f(prem[j, i]), f(dp[j, i]), int(np.nan_to_num((vm[:, i] > vm[j, i]).sum())))
        return
    ud = []
    enk = [(k, g) for k, (_, G) in KRAV.items() for g in G]
    saet = [(a,) for a in enk] + [(a, b) for a, b in itertools.combinations(enk, 2) if a[0] != b[0]]
    for S in saet:
        for vind, tm in (("altid", None), ("kl. 9 i Korea", (0,)), ("kl. 9-12 i Korea", (0, 1, 2))):
            m = np.ones_like(U, bool)
            for k, g in S: m &= KRAV[k][0] > g
            if tm is not None: m &= np.isin(time_, tm)[None]
            jj, ii = np.nonzero(m)
            if len(jj) < 80: continue
            sidst, E = {}, []
            for j, i in sorted(zip(jj, ii), key=lambda x: x[1]):                       # højst én handel pr. mønt pr. døgn
                if i // 24 != sidst.get(j): sidst[j] = i // 24; E.append((j, i))
            E = np.array(E)
            for vent in (1, 2):
                for H in HOLD:
                    i0 = E[:, 1] + vent; i1 = np.minimum(i0 + H - 1, i0 // 24 * 24 + 22); ok = (i0 < N) & (i0 % 24 < 22); ok &= i1 < N
                    e, a, b = E[ok], i0[ok], i1[ok]; r = C[e[:, 0], b] / O[e[:, 0], a] - 1; f = np.isfinite(r); r, a = r[f], a[f]
                    if len(r) < 60: continue
                    q = []
                    for y0, y1 in ((2022, 2024), (2025, 2025), (2026, 2026)):
                        w = (aar[a] >= y0) & (aar[a] <= y1); x = r[w]; d = a[w] // 24
                        if len(x) < 10: q += [np.nan] * 3; continue
                        dag = np.array([x[d == z].mean() for z in np.unique(d)]); q += [x.mean() * 100, dag.mean() / (dag.std() + 1e-9) * len(dag) ** .5, len(x)]
                    ud.append((S, vind, vent, H, q))
    print(len(ud), "udgaver")
    A = np.array([u[4] for u in ud])
    for navn, s in (("kort", -1), ("køb", 1)):
        net = s * A[:, [0, 3, 6]] - .2
        print("==", navn, "| andel i plus efter omkostning 22-24:", round(np.nanmean(net[:, 0] > 0), 3), "og også 2025:", round(np.nanmean((net[:, 0] > 0) & (net[:, 1] > 0)), 3), *(("og også 2026:", round(np.nanmean((net > 0).all(1)), 3)) if LAAST else ()))
        orden = np.argsort(-(s * A[:, 1] - .2 / (np.abs(A[:, 0]) + 1e-9) * np.abs(A[:, 1])))          # t efter omkostning på 2022-24
        for o in orden[:25]:
            S, vind, vent, H, q = ud[o]
            print(" + ".join(f"{k}>{g}" for k, g in S), "|", vind, "| vent", vent - 1, "| hold", H, "|", " | ".join(f"{s * q[3 * k] - .2:+.2f} % t {s * q[3 * k + 1]:+.1f} n {q[3 * k + 2]:.0f}" for k in range(3 if LAAST else 2)))


if __name__ == "__main__":
    main()
