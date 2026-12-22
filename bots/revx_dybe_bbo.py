"""Runde 36, del 3: de dybe købsbud på de 5,4 timer, hvor alle bud blev optaget, med den kurs fra Binance, en rigtig bot så i det øjeblik (hentet én gang i sekundet). Samme regnestykke som del 2.
Tæller også, hvor meget vores bud lå bag det bedste købsbud, og hvor tit de lå bedst (så kunne almindelige salg ramme dem). Kun samlede tal."""
import glob
import os
import pickle
import warnings
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone

import numpy as np
from . import revolutx as rx
from .revx_dybe2 import GRUND, GROV, UDG, dybe2
from .revx_snup_bbo2 import laes
from .revx_snup_bbo3 import sving
from .revx_streng import SAG
from .revx_udgang import kol

warnings.filterwarnings("ignore"); MAPPE = "revxdata"
VIS = ("grund", "d 0.40%", "d 0.75%", "d 1.00%", "kun top", "N 20 aktive", "N 40 aktive", "midt", "5 s langsommere", "20 s langsommere", "N 10 aktive, d 1%", "N 20 aktive, d 0,75%")


def main():
    for fil in sorted(glob.glob(f"{MAPPE}/bbo*.npz")):
        par, tid, bid, ask, M, h, skaev, H = laes(fil)
        if len(tid) < 1500: continue
        z = np.load(fil, allow_pickle=False); bv = z["bv"][:: 20]; sp = dict(zip([b[:-4] for b in z["bi"]], np.nanmedian(bv[:, :, 1] / bv[:, :, 0] - 1, 0))); moent = np.array([p.split("/")[0] for p in par]); bs = np.array([sp.get(m, 9.) for m in moent])
        kendt = pickle.load(open(f"{MAPPE}/2026-12-21.pkl", "rb")); rk = {p: i for i, p in enumerate(kendt)}; paa = np.isfinite(M[-1]) & (bs <= GROV); top = np.isin(par, [*kendt]); ms = sorted({m for m, a in zip(moent, paa) if a})
        with ThreadPoolExecutor(8) as ex: S = dict(zip(ms, ex.map(lambda m: sving(m, tid[0], tid[-1]), ms)))
        midnat = np.floor(tid[0] / 86400) * 86400; t = tid - midnat; start, slut = int((t[600]) * 10), int(t[-1] * 10) - 20; m0 = int(tid[0] // 60) - int(midnat // 60)
        vild = np.zeros((len(par), 1440), bool)
        for j, (m, a) in enumerate(zip(moent, paa)):
            if a:
                s = S[m] >= .15
                for i in range(1440):
                    k = i - m0
                    if 0 <= k < len(s): vild[j, i] = s[k]
        js = np.array(sorted(np.flatnonzero(paa & (top | vild.any(1))), key=lambda j: rk.get(par[j], 999))); print("DO", os.path.basename(fil), datetime.fromtimestamp(tid[600], timezone.utc).strftime("%d/%m %H:%M"), "%.1f timer, %d par, heraf %d blandt de mest handlede" % ((slut - start) / 36000, len(js), top[js].sum()), flush=True)
        ix = np.clip(np.searchsorted(t, np.arange(864000) / 10, side="right") - 1, 0, len(t) - 1); MM = M[ix][:, js].T.astype(np.float32); sek = np.clip(np.searchsorted(t, np.arange(86400), side="right") - 1, 0, len(t) - 1); hh = np.nan_to_num(np.where((np.abs(skaev) < .01) & (h < .04), h, 0.), nan=0.)[sek][:, js].T.astype(float)
        X = np.concatenate([np.c_[rx.samlet(H[par[j]] - [midnat, 0, 0, 0]), np.full(len(rx.samlet(H[par[j]])), i)] for i, j in enumerate(js) if par[j] in H]); X = X[np.argsort(X[:, 0], kind="stable")]
        q = np.concatenate([np.c_[(x := H[par[j]][H[par[j]][:, 3] < 0])[:, :3] - [midnat, 0, 0], np.full(len(x), i)] for i, j in enumerate(js) if par[j] in H]); q = q[np.argsort(q[:, 0], kind="stable")]
        T1 = np.repeat(top[js][:, None], 1440, 1); maa = {"top": T1, "alle": T1 | vild[js], "vilde": vild[js]}; b2 = bid[:, js] / M[:, js] - 1; print("DO bedste købsbud under kursen: median %.2f%%, 10/90 %%: %.2f/%.2f%% | andel af tiden, hvor et bud 0,5 %% under var det bedste: %.0f%%" % (100 * np.nanmedian(-b2[600:]), *(-100 * np.nanpercentile(b2[600:], (90, 10))), 100 * np.nanmean(b2[600:] < -.005)))
        for navn in VIS:
            e = {**GRUND, **UDG[navn]}
            for K in (145., 725.):
                for sag, (andre, lat, hv, maker, glid) in SAG.items():
                    w = []
                    for k in range(5 if andre else 1): gg = np.random.default_rng(k); a = X[gg.random(len(X)) >= andre]; w.append(dybe2(*kol(a), a[:, 3].copy(), *kol(q), gg.random(len(q)) >= andre, maa[e["par"]], MM, hh, bs[js].astype(float), np.zeros(len(js)), K, e["N"], e["d"], e["c"], e["hl"], e["c2"], e["T"], e["y"], lat + e["ekstra"], lat, maker, glid, start=start, slut=slut))
                    V = np.mean([x[2] for x in w], 0); bm = defaultdict(float)
                    for j, v in enumerate(np.mean([x[3] for x in w], 0) / K): bm[moent[js[j]]] += 100 * v
                    bedst = sorted(bm.items(), key=lambda x: -x[1])
                    print("DO %-20s %3.0f %-10s %+.2f%% (%.0f handler, købt for %.2f x kontoen, 1 min efter %+.2f%%, solgt fast/bud/marked %.0f/%.0f/%.0f%%, udnyttet %.0f gange %+.3f%%, kald pr. s %.1f) | bedst %s, værst %s" % (navn, K, sag, 100 * (np.mean([x[0] for x in w]) / K - 1), np.mean([x[1] for x in w]), V[3] / K, 100 * V[8] / max(V[3], 1e-9), *(100 * V[:3] / max(V[:3].sum(), 1e-9)), V[6], -100 * V[7] / K, V[4] / ((slut - start) / 10), " ".join("%s %+.2f" % x for x in bedst[:3]), "%s %+.2f" % bedst[-1]), flush=True)


if __name__ == "__main__":
    main()
