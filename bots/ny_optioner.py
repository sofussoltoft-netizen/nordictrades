"""Korte optioner på BTC og ETH: sælg (eller køb) kl. 08 og hold til udløb 24 timer senere, eller sælg kl. 00 og hold til kl. 08 samme dag.
Vi handler kun til priser, andre faktisk fik: sælger vi, bruges snittet af de handler, hvor nogen solgte til købsbuddet, og omvendt. Gebyr: 0,03 % af kursen, højst 12,5 % af præmien, pr. ben; afregning 0,015 %.
Udskriften har kun samlede tal."""
import glob
import os
import pickle
import sys
from collections import defaultdict
from datetime import datetime, timezone

import numpy as np

FEE = lambda p: min(.0003, .125 * p)
AFR = lambda v: min(.00015, .125 * v) if v > 0 else 0.
DAG = lambda x: datetime.fromtimestamp(x / 1000, timezone.utc)


def afregning(val):
    from .ny_hent import kald
    P, o = {}, 0
    while o < 2500:
        r = (kald(f"https://www.deribit.com/api/v2/public/get_delivery_prices?index_name={val.lower()}_usd&count=100&offset={o}") or {}).get("result", {}).get("data", [])
        if not r: break
        P |= {x["date"]: x["delivery_price"] for x in r}; o += len(r)
    print(val, "afregninger", len(P), min(P))
    return P


def dage(val):
    X, P = [], afregning(val)
    for f in sorted(glob.glob(f"nydata/**/deribit{val}*.pkl", recursive=True)):
        X.append(pickle.load(open(f, "rb"))[0])
    X = np.concatenate([a for a in X if len(a)])
    t = X[:, 0]; time_ = (t // 3.6e6 % 24).astype(int)
    G = defaultdict(list)
    for x, h in zip(X, time_):
        rest = (x[1] - x[0]) / 3.6e6
        if h == 8 and 22 < rest < 24.01: G["24t", int(x[1])].append(x)
        if h == 0 and 7 < rest < 8.01: G["8t", int(x[1])].append(x)
    return {k: np.array(v) for k, v in G.items()}, P


def main():
    for val in ("BTC", "ETH"):
        G, P = dage(val)
        print(val, "dage", sum(k[0] == "24t" for k in G), sum(k[0] == "8t" for k in G), flush=True)
        for hor in ("24t", "8t"):
            R = defaultdict(dict)
            for (h, ex), g in G.items():
                S = P.get(DAG(ex).strftime("%Y-%m-%d"))
                if h != hor or S is None: continue
                S0 = np.median(g[:, 7]); aar = DAG(ex).year
                iv = np.nanmedian(g[np.abs(g[:, 2] / S0 - 1) < .02, 8]) if (np.abs(g[:, 2] / S0 - 1) < .02).any() else np.nan
                sd = iv / 100 * np.sqrt((24 if hor == "24t" else 8) / 8766)
                if not np.isfinite(sd): continue
                pris = {}
                for K in np.unique(g[:, 2]):
                    for cp in (1, -1):
                        for side in (1, -1):
                            q = g[(g[:, 2] == K) & (g[:, 3] == cp) & (g[:, 4] == side)]
                            if len(q): pris[K, cp, side] = np.average(q[:, 5], weights=q[:, 9])
                for d in (0., .5, 1., 1.5, 2.):
                    for side, navn in ((-1, "sælg"), (1, "køb")):
                        ben = []
                        for cp in (1, -1):
                            maal = S0 * (1 + cp * d * sd)
                            KK = [K for K, c, s in pris if c == cp and s == side and abs(K / maal - 1) < max(.35 * sd, .004)]
                            if not KK: break
                            K = min(KK, key=lambda K: abs(K - maal)); p = pris[K, cp, side]; v = max(cp * (S - K), 0) / S
                            ben.append((p, v, K, cp))
                        if len(ben) < 2: continue
                        pr, vd = sum(b[0] for b in ben), sum(b[1] for b in ben); gb = sum(FEE(b[0]) + AFR(b[1]) for b in ben)
                        R[navn, d, "nøgen"][ex] = (-side * (pr - vd) - gb, pr)
                        if side < 0:                                                # køb vinger 2 udsving længere ude, så tabet er begrænset
                            vv = []
                            for p, v, K, cp in ben:
                                maal = K + cp * 1.5 * sd * S0
                                KK = [k for k, c, s in pris if c == cp and s == 1 and cp * (k - K) > 0 and abs(k / maal - 1) < .8 * sd]
                                if KK: k = min(KK, key=lambda k: abs(k - maal)); vv.append((pris[k, cp, 1], max(cp * (S - k), 0) / S, abs(k - K) / S0))
                            if len(vv) == 2:
                                net = pr - vd - sum(a[0] for a in vv) + sum(a[1] for a in vv) - gb - sum(FEE(a[0]) for a in vv)
                                R[navn, d, "vinger"][ex] = (net, max(a[2] for a in vv) - pr + sum(a[0] for a in vv))
            for k in sorted(R, key=str):
                ud = []
                for a, b in ((2024, 2025),) + (((2026, 2026),) if os.environ.get("LAAST") else ()):
                    x = np.array([v for e, v in R[k].items() if a <= DAG(e).year <= b])
                    if len(x) > 25:
                        y = x[:, 0] * 1e4; ud.append(f"{a}-{b % 100}: n {len(y)} {y.mean():+.1f} bp t {y.mean() / y.std() * len(y) ** .5:+.1f} plus {(y > 0).mean():.0%} værst {y.min():.0f} præmie/risiko {x[:, 1].mean() * 1e4:.0f}")
                print(val, hor, *k, "|", " | ".join(ud), flush=True)


if __name__ == "__main__":
    main()
