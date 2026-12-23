"""Hvilke offentlige kilder til begivenheder kan nås herfra? Skriver kun status og form, ingen kurser."""
import json
import urllib.request

UA = {"User-Agent": "Mozilla/5.0", "Accept": "application/json,text/html"}
U = """https://defillama-datasets.llama.fi/emissionsProtocolsList
https://defillama-datasets.llama.fi/emissions/arbitrum
https://defillama-datasets.llama.fi/emissionsBreakdown
https://api.llama.fi/emissions
https://api.bytick.com/v5/announcements/index?locale=en-US&type=delistings&limit=50
https://api.bybit.eu/v5/announcements/index?locale=en-US&type=delistings&limit=50
https://api.bybit.nl/v5/announcements/index?locale=en-US&type=delistings&limit=50
https://api.bybit.kz/v5/announcements/index?locale=en-US&type=delistings&limit=50
https://api.bybitgeorgia.ge/v5/announcements/index?locale=en-US&type=delistings&limit=50
https://status.exchange.coinbase.com/api/v2/incidents.json
https://status.coinbase.com/api/v2/incidents.json
https://api.bithumb.com/v1/notices?count=20
https://api.bithumb.com/v1/market/all?isDetails=true
https://api.gateio.ws/api/v4/spot/currency_pairs
https://www.mexc.com/api/platform/spot/market-v2/web/announcements
https://status.kraken.com/api/v2/incidents.json
https://api.kraken.com/0/public/AssetPairs
https://api.hyperliquid.xyz/info
https://api.coingecko.com/api/v3/ping
https://api.coinpaprika.com/v1/coins/btc-bitcoin/events
https://api.tokenunlocks.app/v1/tokens
https://www.cryptocraft.com/calendar""".split()
if __name__ == "__main__":
    for u in U:
        try:
            d = None
            if "hyperliquid" in u: r = urllib.request.Request(u, data=json.dumps({"type": "meta"}).encode(), headers=UA | {"Content-Type": "application/json"})
            else: r = urllib.request.Request(u, headers=UA)
            with urllib.request.urlopen(r, timeout=25) as q: b = q.read(); s = q.status
            t = b[:260].decode("utf-8", "replace").replace("\n", " ")
            try: d = json.loads(b)
            except ValueError: pass
            print("PK", s, u, len(b), "json" if d is not None else "ikke json", (type(d).__name__, len(d)) if d is not None and hasattr(d, "__len__") else "", "|", t, flush=True)
            if d is not None and u.endswith("emissions/arbitrum"): print("PK   nøgler:", list(d), {k: list(v)[:12] if isinstance(v, dict) else (type(v).__name__, len(v) if hasattr(v, "__len__") else v) for k, v in d.items()}, "| events:", json.dumps((d.get("metadata") or {}).get("events", [])[:3])[:600], flush=True)
        except Exception as e: print("PK fejl", u, repr(e)[:140], flush=True)
