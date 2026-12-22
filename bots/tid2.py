"""Runde 5c: er opsvinget i S&P/Nasdaq om natten og formiddagen (dansk tid) bredt, eller er det ét heldigt tidsrum? 2024-26 vises ikke."""
import pickle
from datetime import date

import numpy as np
from .billig import lagm
from .cfd import NY, OMK, PER, session, sh
from .tid import START


def main():
    for m in ("spxusd", "nsxusd", "grxeur", "ukxgbp", "frxeur", "jpxjpy", "xauusd", "eurusd"):
        ds, a = session(pickle.load(open(f"cfddata/{m}.pkl", "rb")), NY, (START - 24) * 60, 16 * 60 + 50)
        O, C, c = a[:, :, 0], a[:, :, 3], OMK[m][0]
        y = np.array([date.fromordinal(int(d)).year for d in ds])
        P = [(y >= A) & (y <= B) for A, B in PER]
        dag = np.r_[np.nan, C[1:, -1] / C[:-1, -1] - 1]
        ab = np.abs(np.nan_to_num(dag))[:, None]
        v20, v120 = lagm(ab, 20)[:, 0], lagm(ab, 120)[:, 0]
        v5 = lagm(ab, 5)[:, 0]
        F = {"alle": np.ones(len(ds), bool), "urolig": v20 > v120, "rolig": v20 <= v120, "meget urolig": v20 > 1.3 * v120, "urolig 5 dage": v5 > v120, "udsving over 0,7%": v20 > .007}
        print(f"\n== {m} ({len(ds)} dage)")
        for fn, f in F.items():
            T, n = [], O.shape[1]
            for s in range(1, 9):
                for e in range(6, 15):
                    if e - s >= 5 and e * 12 <= n:
                        r = np.where(f, C[:, e * 12 - 1] / O[:, s * 12] - 1 - 2 * c, 0)
                        h = np.where(f, C[:, e * 12 - 1] / O[:, s * 12] - 1 - 5 * c, 0)
                        T.append([sh(r[p]) for p in P] + [sh(h[p]) for p in P] + [2100 * r[p].mean() for p in P])
            T = np.array(T)
            print("  %-18s dage %.0f%% | snit af %d tidsrum (start kl. 2-9, slut kl. 7-15 dansk tid): normal %s | hårdt %s | %%/md ved 1x %s | i plus i alle tre: %.0f%% (hårdt %.0f%%)" % (
                fn, 100 * f.mean(), len(T), " ".join("%5.2f" % q for q in T[:, :3].mean(0)), " ".join("%5.2f" % q for q in T[:, 3:6].mean(0)), " ".join("%.2f" % q for q in T[:, 6:].mean(0)), 100 * (T[:, :3] > 0).all(1).mean(), 100 * (T[:, 3:6] > 0).all(1).mean()))
        for fn in ("urolig", "rolig"):
            print("  pr. time, snit i 0,01 % før omkostninger,", fn)
            for p, q in zip(P, PER):
                print("    ", q, " ".join("%d:%+.1f" % ((START + 6 + s) % 24, 1e4 * (C[p & F[fn], min(s * 12 + 11, O.shape[1] - 1)] / O[p & F[fn], s * 12] - 1).mean()) for s in range(22)))


if __name__ == "__main__":
    main()
