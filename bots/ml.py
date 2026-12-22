"""Runde 14: kan mange svage signaler lagt sammen slå støjbåndet? Hver halve time gættes afkastet frem til luk ud fra ca. 30 ting, man kender på det tidspunkt.
Vægtene lægges kun på tidligere år og bruges på det næste år (2019-23). Efter valget er reglen en fast formel. 2024-26 indlæses ikke."""
import sys
import warnings
from datetime import date

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from .billig import lagm, load
from .billig2 import grund
from .billig3 import dag, familier, flyt, sh

warnings.filterwarnings("ignore")
T = np.arange(5, 72, 6)                              # beslutning ved slutningen af disse barer: 10.00, 10.30 ... 15.30
KRYDS = ("SPY", "QQQ", "IWM", "TLT", "GLD", "SMH")


def felter(a):
    O, C, r, pc, vw, s14 = grund(a)
    H, L, V = a[:, :, 1], a[:, :, 2], a[:, :, 4]
    D = len(C); op = O[:, :1]
    ab = np.abs(C / op - 1); sig = lagm(ab, 30); v30 = lagm(np.abs(C[:, 5:] / C[:, :-5] - 1).mean(1)[:, None], 30)
    mv = C / op - 1
    s = s14[:, None]
    dr = np.r_[np.nan, C[1:, -1] / C[:-1, -1] - 1]
    lagd = lambda n: np.array([C[i - 1, -1] / C[i - 1 - n, -1] - 1 if i > n else np.nan for i in range(D)])
    hi, lo = np.maximum.accumulate(H, 1), np.minimum.accumulate(L, 1)
    cv = np.cumsum(V, 1); rv = cv / np.maximum(lagm(cv, 30), 1)
    s5 = np.array([dr[i - 5:i].std() if i > 6 else np.nan for i in range(D)]); s60 = np.array([dr[i - 60:i].std() if i > 60 else np.nan for i in range(D)])
    F = {}
    F["z"] = mv / sig
    F["zpc"] = (C / pc[:, None] - 1) / s
    F["gab"] = np.repeat((op[:, 0] / pc - 1)[:, None] / s, 78, 1)
    m30 = np.full_like(C, np.nan); m30[:, 6:] = C[:, 6:] / C[:, :-6] - 1; m30[:, :6] = mv[:, :6]
    F["m30"] = m30 / v30
    F["vwap"] = (C / vw - 1) / sig
    F["foerste"] = np.repeat((C[:, 5:6] / op - 1) / sig[:, 5:6], 78, 1)
    for n in (1, 5, 20):
        F[f"d{n}"] = np.repeat(lagd(n)[:, None] / (s * n ** .5), 78, 1)
    F["pladsen"] = (C - lo) / np.maximum(hi - lo, 1e-9) - .5
    F["foerluk"] = np.repeat((np.r_[np.nan, C[:-1, -1] / C[:-1, -7] - 1])[:, None] / v30, 78, 1)
    F["vol"] = np.repeat(np.log(s5 / s14)[:, None], 78, 1)
    F["vol60"] = np.repeat(np.log(s14 / s60)[:, None], 78, 1)
    F["oms"] = np.log(np.maximum(rv, .05))
    F["z_oms"] = F["z"] * F["oms"]; F["z_vol"] = F["z"] * F["vol60"]; F["z_stor"] = F["z"] * np.minimum(np.abs(F["z"]), 4); F["z_ud"] = np.sign(F["z"]) * (np.abs(F["z"]) > 1)
    F["z_dag"] = F["z"] * np.sign(F["d1"]); F["vwap_oms"] = F["vwap"] * F["oms"]
    rest = np.stack([C[:, -1] / O[:, t + 1] - 1 for t in T], 1)
    halv = np.stack([(O[:, t + 7] if t + 7 < 78 else C[:, -1]) / O[:, t + 1] - 1 for t in T], 1)
    return {k: v[:, T] for k, v in F.items()}, rest, halv, s14


def main():
    X = load("etf", range(2016, 2024)); X.update(load("store", range(2016, 2024)) if "store" in sys.argv else {})
    alle = np.array(sorted({int(d) for ds, _ in X.values() for d in ds})); D = len(alle); yr = np.array([date.fromordinal(int(d)).year for d in alle])
    Z = {}
    for s, (ds, a) in X.items():
        F, rest, halv, s14 = felter(a)
        ix = np.searchsorted(alle, ds)
        g = lambda v: (lambda u: (u.__setitem__(ix, v), u)[1])(np.full((D,) + v.shape[1:], np.nan))
        Z[s] = ({k: g(v) for k, v in F.items()}, g(rest), g(halv), g(s14))
    navne = list(Z["SPY"][0])
    tid = np.tile(np.arange(len(T)), (D, 1))

    def matrix(s):
        F = Z[s][0]
        M = [np.clip(F[k], -6, 6) for k in navne]
        for c in KRYDS:
            M += [np.clip(Z[c][0][k], -6, 6) for k in ("z", "m30")]
        M += [F["z"].clip(-6, 6) * (tid >= 9), F["z"].clip(-6, 6) * (tid <= 2), np.clip(F["m30"], -6, 6) * (tid >= 9)]
        return np.stack(M, -1)
    MX = {s: matrix(s) for s in Z}
    rod = np.sqrt((len(T) - np.arange(len(T))) / 13.)          # forventet udsving til luk
    grp = {"indeks": ["SPY", "QQQ", "DIA", "IWM"], "alle fonde": [s for s in Z if s in "SPY QQQ DIA IWM GLD SLV USO UNG FXE FXB FXY FXA TLT EWG EWU EWJ XLE XLF XLK SMH".split()], "alt": list(Z)}
    maal = [s for s in ("QQQ", "SPY", "IWM", "DIA", "SMH", "GLD", "TLT") if s in Z]

    def handel(s, P, omk):
        """P: (D,12) stilling; dagens afkast ved 2 % ønsket udsving."""
        h = np.nan_to_num(P); w = np.nan_to_num(np.minimum(20, .02 / Z[s][3]))
        r = np.nan_to_num(Z[s][2])
        t = np.abs(np.diff(h, axis=1, prepend=0)).sum(1) + np.abs(h[:, -1])
        return w * ((h * r).sum(1) - omk * t)
    te = yr >= 2019
    F = familier(X["QQQ"][1])
    b = np.zeros(D); h = flyt(F[0]["støjbånd, alle 128"]); g, t, _ = dag(h, F[1]); w = np.nan_to_num(np.minimum(20, .02 / F[2])); b[np.searchsorted(alle, X["QQQ"][0])] = w * (g - .00006 * t)
    vis = lambda x: "Sharpe %.2f | %s" % (sh(x[te]), " ".join("%d: %.1f" % (y, sh(x[yr == y])) for y in range(2019, 2024)))
    print("ML sammenligning: støjbånd QQQ", vis(b), flush=True)
    for gn, syms in grp.items():
        if gn == "alt" and "store" not in sys.argv:
            continue
        for mn in ("ridge", "træer"):
            for lab in ("til luk", "halv time"):
                pred = {s: np.full((D, len(T)), np.nan) for s in maal}
                for y in range(2019, 2024):
                    A, B = [], []
                    for s in syms:
                        k = 1 if lab == "til luk" else 2
                        q = Z[s][k] / (Z[s][3][:, None] * (rod if k == 1 else (1 / 13) ** .5)); m = (yr < y)[:, None] & np.isfinite(q) & np.isfinite(MX[s]).all(-1)
                        A.append(MX[s][m]); B.append(np.clip(q[m], -5, 5))
                    A, B = np.concatenate(A), np.concatenate(B)
                    if mn == "ridge":
                        mu, sd = A.mean(0), A.std(0) + 1e-9
                        f = Ridge(alpha=len(A) * .05).fit((A - mu) / sd, B); g = lambda v: f.predict((v - mu) / sd)
                    else:
                        f = HistGradientBoostingRegressor(max_depth=3, learning_rate=.03, max_iter=150, min_samples_leaf=max(500, len(A) // 200), l2_regularization=10.).fit(A, B); g = f.predict
                    sk = np.std(g(A[::7]))
                    for s in maal:
                        m = (yr == y)[:, None] & np.isfinite(MX[s]).all(-1)
                        pred[s][m] = g(MX[s][m]) / sk
                for gr, pf in (("trinløs", lambda p: np.clip(p / 1.5, -1, 1)), ("kun stærke", lambda p: np.where(np.abs(p) > 1, np.sign(p), 0))):
                    ud = {s: handel(s, pf(pred[s]), .00006) for s in maal}
                    print("ML %-10s %-6s %-9s %-10s QQQ %s | alle 4 indeks %.2f | korr med støjbånd %.2f | andre %s" % (gn, mn, lab, gr, vis(ud["QQQ"]), sh(np.mean([ud[s] for s in ("QQQ", "SPY", "IWM", "DIA")], 0)[te]),
                          np.corrcoef(ud["QQQ"][te], b[te])[0, 1], " ".join("%s %.1f" % (s, sh(ud[s][te])) for s in maal[1:])), flush=True)
                    if gr == "trinløs":
                        print("ML    halvt af hver (støjbånd + formel) QQQ", vis((b / b[te].std() + ud["QQQ"] / max(ud["QQQ"][te].std(), 1e-9)) / 2), flush=True)


if __name__ == "__main__":
    main()
