"""Runde 34: optager bedste bud og udbud på alle par på Revolut X hvert sekund sammen med kurser fra flere andre børser, så også de mønter, Binance ikke har, får en kurs at måle mod. Henter bagefter alle handler i samme tidsrum.
Gemmes kun i Actions' interne cache. MIN=minutter."""
import os
import threading
import time

import numpy as np
from . import revolutx as rx
from . import revolutx_live3 as lv
from .revx_ref_pilot import KILDER, f

MIN = float(os.environ.get("MIN", "325")); BRUG = os.environ.get("KILDER", "binance,kucoin,gate,okx,okx-swap,bitget,hyperliquid").split(",")


def main():
    os.makedirs("revxdata", exist_ok=True); r = rx.revolut("/tickers"); r = r.get("data", r) if isinstance(r, dict) else r; par = sorted(x["symbol"].replace("-", "/") for x in r); ip = {p: i for i, p in enumerate(par)}; moent = sorted({p.split("/")[0] for p in par} | {"EUR", "USDC"}); im = {m: i for i, m in enumerate(moent)}
    alle = {x[:-4] for x in (y["symbol"] for y in lv.json.load(lv.urllib.request.urlopen(lv.urllib.request.Request(lv.BINANCE + "bookTicker", headers={"User-Agent": "Mozilla/5.0"}), timeout=20))) if x.endswith("USDT")}; paa = [m for m in moent if m in alle]
    KILDER["binance"] = lambda: {m: (f(x["bidPrice"]), f(x["askPrice"])) for m, x in lv._binance("bookTicker", paa).items()}       # kun de mønter, vi skal bruge
    t0, slut = time.time(), time.time() + MIN * 60; K = {k: [] for k in BRUG}; fejl = {k: 0 for k in (*BRUG, "revx")}; RX = []

    def hent(k):
        while time.time() < slut:
            a = time.time()
            try:
                v = np.full((len(moent), 2), np.nan, np.float32)
                for m, x in KILDER[k]().items():
                    if m in im: v[im[m]] = x
                K[k].append(((a + time.time()) / 2, v))
            except Exception as e:
                fejl[k] += 1
                if fejl[k] < 4: print("OP fejl", k, repr(e)[:160], flush=True)
                time.sleep(1)
            time.sleep(max(0, a + 1 - time.time()))
    T = [threading.Thread(target=hent, args=(k,), daemon=True) for k in BRUG]; [t.start() for t in T]
    while time.time() < slut:
        try:
            a = time.time(); r = rx.revolut("/tickers"); b = time.time(); v = np.full((len(par), 2), np.nan)
            for x in r.get("data", r) if isinstance(r, dict) else r:
                i = ip.get(x["symbol"].replace("-", "/"))
                if i is not None: v[i] = f(x.get("bid")), f(x.get("ask"))
            RX.append((a, b, float((r.get("metadata") or {}).get("timestamp", 0)) / 1000 if isinstance(r, dict) else 0., v))
        except Exception as e:
            fejl["revx"] += 1
            if fejl["revx"] < 6: print("OP fejl revx", repr(e)[:160], flush=True)
    [t.join(30) for t in T]; t1 = time.time(); print("OP billeder: Revolut X", len(RX), {k: len(v) for k, v in K.items()}, "| fejl", fejl, "| minutter", round((t1 - t0) / 60), flush=True)
    H, q, n = {}, dict(start_date=int(t0 * 1000) - 3 * 3600000, end_date=int(t1 * 1000), limit=100), 0
    while n < 2500:
        r = rx.revolut("/trades/all", **q); n += 1
        for x in r.get("data", []): H.setdefault(x["symbol"].replace("-", "/"), []).append((x["timestamp"] / 1000, float(x["price"]), float(x["quantity"]), 1 if x["side"] == "buy" else -1))
        q["cursor"] = (r.get("metadata") or {}).get("next_cursor")
        if not q["cursor"]: break
    H = {p: np.array(sorted(v)) for p, v in H.items()}
    np.savez_compressed(f"revxdata/opt{int(t0)}.npz", rt=np.array([x[:3] for x in RX]), rv=np.array([x[3] for x in RX]), par=np.array(par), moent=np.array(moent), kilder=np.array(BRUG), hp=np.array(list(H), dtype=str), **{f"h{i}": v for i, v in enumerate(H.values())}, **{f"t{i}": np.array([x[0] for x in K[k]]) for i, k in enumerate(BRUG)}, **{f"v{i}": np.array([x[1] for x in K[k]]) for i, k in enumerate(BRUG)})
    print("OP handler", sum(map(len, H.values())), "i", len(H), "par,", n, "kald | fil MB", round(os.path.getsize(f"revxdata/opt{int(t0)}.npz") / 1e6), flush=True)


if __name__ == "__main__":
    main()
