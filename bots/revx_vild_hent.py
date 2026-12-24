"""Runde 20: vilde mønter. Næsten hele gevinsten i glemte salgsbud kommer fra mønter, der svinger voldsomt den dag (INIT, BICO), men papirforsøget ser kun på de 56 mest handlede par.
Her hentes alle andre par på Revolut X for de mønter, der på et tidspunkt i løbet af dagen havde svinget mindst 15 % på et døgn på Binance. Testen bruger bagefter kun det, der var kendt i øjeblikket.
DEL=0/2 tager hver anden dag, så to job kan dele arbejdet. Gemmes kun i Actions' interne cache."""
import glob
import io
import os
import pickle
import time
import urllib.error
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view as vindue
from . import revolutx as rx

MAPPE, MINDST = "revxdata", .15


def minut(m, dag):
    """(højeste, laveste) kurs pr. minut på Binance, eller None."""
    for k in range(4):
        try:
            with urllib.request.urlopen(f"https://data.binance.vision/data/spot/daily/klines/{m}USDT/1m/{m}USDT-1m-{dag}.zip", timeout=60) as r:
                z = zipfile.ZipFile(io.BytesIO(r.read()))
            break
        except urllib.error.HTTPError as e:
            if e.code == 404: return None
        except OSError:
            pass
        time.sleep(1 + 2 * k)
    else:
        return None
    a = np.array([l.split(",")[:4] for l in z.read(z.namelist()[0]).decode().split("\n") if l[:1].isdigit()], float); ud = np.full((2, 1440), np.nan)
    i = ((a[:, 0] / (1e6 if a[0, 0] > 1e14 else 1e3) - rx.ms(dag) / 1000) // 60).astype(int); ok = (i >= 0) & (i < 1440); ud[:, i[ok]] = a[ok, 2:4].T
    return ud


def udsving(m, dag):
    """Største udsving de seneste 24 timer, kendt ved udgangen af hvert minut."""
    a, b = minut(m, str(date.fromisoformat(dag) - timedelta(days=1))), minut(m, dag)
    if b is None: return None
    x = np.c_[a if a is not None else np.full((2, 1440), np.nan), b]
    return (np.nanmax(vindue(x[0], 1440)[1:], 1) / np.nanmin(vindue(x[1], 1440)[1:], 1) - 1).astype(np.float32)


def main():
    t0 = time.time(); dage = sorted(x[1:-4] for x in os.listdir(MAPPE) if x.startswith("m2")); k, n = map(int, os.environ.get("DEL", "0/1").split("/"))
    kendt = {d: (set(pickle.load(open(f"{MAPPE}/{d}.pkl", "rb"))), set(pickle.load(open(f"{MAPPE}/m{d}.pkl", "rb")))) for d in dage[k::n]}
    for f in glob.glob(MAPPE + "/*"): os.remove(f)                                                    # kun det nye skal gemmes i denne cache
    P = rx.revolut("/configuration/pairs"); P = P.get("data", P)
    par = {p: float(v["quote_step"]) for p, v in P.items() if p.split("/")[0] not in rx.UDELADT and p.split("/")[-1] in ("USD", "EUR")}; moenter = sorted({p.split("/")[0] for p in par})
    print("VH", len(par), "par,", len(moenter), "mønter,", len(kendt), "dage | sek.", round(time.time() - t0), flush=True)
    for dag, (har, har_kurs) in kendt.items():
        with ThreadPoolExecutor(16) as ex:
            V = {m: v for m, v in zip(moenter, ex.map(lambda m: udsving(m, dag), moenter)) if v is not None}
        top = {m: float(np.nanmax(v[179:1380])) for m, v in V.items()}; L = [p for p in par if top.get(p.split("/")[0], 0) >= MINDST and p not in har]
        H = {p: rx.handler(p, dag) for p in L}; H = {p: x for p, x in H.items() if len(x) >= 20}; ny = sorted({p.split("/")[0] for p in H} - har_kurs)
        with ThreadPoolExecutor(3) as ex:
            B = {m: b for m, b in zip(ny, ex.map(lambda m: rx.binance(m, dag), ny)) if b is not None}
        pickle.dump((H, V, B, par), open(f"{MAPPE}/v{dag}.pkl", "wb"))
        a = np.array(list(top.values())); print("VH", dag, len(V), "mønter på Binance, svinget over 10/15/20/30 %:", *[int((a >= x).sum()) for x in (.1, .15, .2, .3)], "| nye par", len(L), "heraf med handel", len(H), "i alt", sum(map(len, H.values())), "handler | kendte vilde par", sum(top.get(p.split("/")[0], 0) >= MINDST for p in har), "| sek.", round(time.time() - t0), flush=True)


if __name__ == "__main__":
    main()
