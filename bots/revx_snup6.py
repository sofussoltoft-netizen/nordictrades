"""Runde 15, del 8: glemte salgsbud, hvis andre er hurtigere end os til at købe dem. Reglen er den låste fra revolutx.py; kun de salgsbud, vi får lov at købe, skæres ned.
Et salgsbud og alle handler på samme par i samme fem sekunder er én mulighed: enten når vi den, eller også gør vi ikke. Til sidst en typisk måned, trukket tilfældigt blandt dagene."""
import os
import pickle
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from . import revolutx as rx

MAPPE = "revxdata"
NAAR = {"vi når alle": (1., 9.), "andre når halvdelen": (.5, 9.), "andre når 3 af 4": (.25, 9.), "andre når 9 af 10": (.1, 9.),            # andel af mulighederne, vi når; så gode må de højst være
        "andre når alle over 0,6 %": (1., .006), "over 0,5 % og 1 af 2 af resten": (.5, .005)}


def en(dag):
    H, B = pickle.load(open(f"{MAPPE}/{dag}.pkl", "rb")), pickle.load(open(f"{MAPPE}/m{dag}.pkl", "rb"))
    navne, X, M, bs, sp, ur = rx.klargoer(H, B); kt = np.zeros(len(navne)); fr = int(dag.replace("-", ""))
    r = np.concatenate([np.c_[H[s][H[s][:, 3] > 0][:, :3], np.full((H[s][:, 3] > 0).sum(), j)] for j, s in enumerate(navne)]); r = r[np.argsort(r[:, 0], kind="stable")]
    g = np.maximum((r[:, 0] * 10).astype(int) - 4, 0); fordel = M[r[:, 3].astype(int), g] / r[:, 1] - 1
    _, nr = np.unique((r[:, 0] // 5).astype(np.int64) * 1000 + r[:, 3].astype(np.int64), return_inverse=True)
    kol = lambda x: (x[:, 0].copy(), x[:, -1].astype(np.int64), x[:, 1].copy(), x[:, 2].copy()); ud = {}
    for navn, v in (("som regnet", rx.NORMAL), ("hårdt", rx.HAARDT)):
        for n, (andel, loft) in NAAR.items():
            G = 1 if andel == 1 and v[0] == 0 else 5
            for K in (145., 725.):
                a = []
                for q in range(G):
                    Y = X[np.random.default_rng(fr * 10 + q).random(len(X)) >= v[0]]; med = (np.random.default_rng(fr * 10 + q + 5).random(nr.max() + 1) < andel)[nr] & (fordel < loft)
                    p, h, _, _ = rx.glemte(*kol(r[med]), *kol(Y), Y[:, 3].copy(), M, bs, sp, kt, K, *v[1:]); a.append((p / K - 1, h / 2))
                ud[(navn, n, K)] = np.mean(a, 0)
    return dag, ud


def main():
    dage = sorted(x[1:-4] for x in os.listdir(MAPPE) if x.startswith("m2")); t0 = time.time(); en(dage[0])
    with ProcessPoolExecutor(4) as ex:
        R = list(ex.map(en, dage))
    print("S7", len(dage), "dage", dage[0], "til", dage[-1], "| sek.", round(time.time() - t0), flush=True); rng = np.random.default_rng(1)
    for navn in ("som regnet", "hårdt"):
        for n in NAAR:
            for K in (145., 725.):
                A = np.array([r[1][(navn, n, K)] for r in R]); a = A[:, 0]; f = lambda x, y: 100 * np.mean([q for q, r in zip(a, R) if x <= r[0] < y] or [np.nan])
                m = np.prod(1 + rng.choice(a, (20000, 30)), 1) - 1
                print("S7 %.0f %-10s %-32s %+.2f%%/dag, plus %2d af %d, værst %+.2f | jan-jun %+.2f, jul-sep %+.2f, okt-dec %+.2f | %.0f handler/dag | 30 dage: typisk %+.0f%%, 1 af 10 under %+.0f%%, under 5%%: %.0f%%, minus: %.0f%%" % (
                    K, navn, n, 100 * a.mean(), (a > 0).sum(), len(a), 100 * a.min(), f("2026-01", "2026-07"), f("2026-07", "2026-10"), f("2026-10", "2027"), A[:, 1].mean(), 100 * np.median(m), 100 * np.percentile(m, 10), 100 * (m < .05).mean(), 100 * (m < 0).mean()))


if __name__ == "__main__":
    main()
