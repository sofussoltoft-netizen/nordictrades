"""Kontrol: sorterer livebotten de rigtige mønter fra?"""
from . import revolutx_live3 as lv, revolutx_ny as rx
f = lv.fine(); alle = lv.binance(); P = rx.revolut("/configuration/pairs"); P = P.get("data", P); m = {p.split("/")[0] for p in P} & set(alle)
print("FI", len(alle), "mønter på Binance,", len(f), "fine |", len(m), "af dem på Revolut X,", len(m & f), "fine | taget ud:", " ".join(sorted(m - f)), "| WLFI ude:", "WLFI" not in f)
