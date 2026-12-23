"""Runde 48, del 3b: Krakens handler dagen før hver af dagene, så botten kan vælge mønter fra morgenen af. Kun i Actions' interne cache."""
import glob
import pickle
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta

from .kraken_hdl_hent import handler, tael


def main():
    t0 = time.time()
    for f in sorted(glob.glob("revxdata/handler_*.pkl")):
        dag = f[-14:-4]; S = sorted(pickle.load(open(f, "rb"))); foer = (date.fromisoformat(dag) - timedelta(1)).isoformat()
        with ThreadPoolExecutor(8) as ex: K = dict(zip(S, ex.map(lambda m: handler(m, foer, 25)[0], S)))
        pickle.dump(K, open(f"revxdata/foer_{dag}.pkl", "wb")); print("KF", dag, "handler dagen før", sum(len(v) for v in K.values()), "| kald", tael, "| sek", round(time.time() - t0), flush=True)


if __name__ == "__main__":
    main()
