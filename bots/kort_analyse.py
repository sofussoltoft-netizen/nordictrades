"""Hvordan ser Krakens historik over spread, dybde og glidning ud? Kun formen og få tal skrives ud."""
import json
import time

from .fjern_boers import hent


def form(d, n=2):
    if isinstance(d, dict): return {k: form(v, n) for k, v in list(d.items())[:14]}
    if isinstance(d, list): return [form(x, n) for x in d[:n]] + (["... %d i alt" % len(d)] if len(d) > n else [])
    return d


def main():
    for sym, fra in (("PF_TRUUSD", 1776416400 + 3600), ("PF_KEYUSD", 1732608000 + 3600)):
        for ty in ("spreads", "slippage", "liquidity", "orderbook", "trade-volume", "aggressor-differential", "future-basis"): print("KA", sym, ty, json.dumps(form((hent(f"https://futures.kraken.com/api/charts/v1/analytics/{sym}/{ty}?since={fra}&to={fra + 600}&interval=60").get("result") or {}).get("data")))[:900], flush=True); time.sleep(.3)


if __name__ == "__main__":
    main()
