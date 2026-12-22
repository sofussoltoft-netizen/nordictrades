"""Pilot: kan vi få gamle kurser på optioner, der udløber samme dag, fra Alpaca? Skriver kun antal og fejl, ingen kurser."""
import json
import urllib.error
import urllib.parse
import urllib.request

from .data import alpaca_headers

hd = alpaca_headers()


def kald(u, **q):
    try:
        with urllib.request.urlopen(urllib.request.Request(u + "?" + urllib.parse.urlencode(q), headers=hd), timeout=30) as r: return json.load(r)
    except urllib.error.HTTPError as e: return dict(fejl=(e.code, e.read()[:200]))


D = "https://data.alpaca.markets/"
for under, dag, strikes in (("SPY", "2024-02-16", range(495, 506)), ("SPY", "2024-02-06", range(488, 499)), ("SPY", "2025-04-09", range(490, 551, 5)), ("SPY", "2026-06-17", range(560, 800, 5)), ("QQQ", "2025-09-10", range(570, 590)),
                            ("SPXW", "2025-09-10", range(6480, 6580, 5)), ("XSP", "2025-09-10", range(648, 658)), ("NVDA", "2026-06-17", range(100, 300, 5)), ("IWM", "2025-09-10", range(230, 245))):
    syms = [f"{under}{dag[2:].replace('-', '')}{t}{k * 1000:08d}" for k in strikes for t in "CP"][:100]
    r = kald(D + "v1beta1/options/bars", symbols=",".join(syms), timeframe="1Min", start=dag + "T13:30:00Z", end=dag + "T21:00:00Z", limit=10000)
    b = r.get("bars") or {}
    print("OP", under, dag, "kontrakter spurgt", len(syms), "med kurser", len(b), "minutter", sum(map(len, b.values())), "handler", sum(x["n"] for v in b.values() for x in v), "mere:", bool(r.get("next_page_token")), r.get("fejl", ""), flush=True)
s = "SPY240216C00500000"
r = kald(D + "v1beta1/options/quotes", symbols=s, start="2024-02-16T15:00:00Z", end="2024-02-16T15:01:00Z", limit=100); print("OP quotes", str(r)[:200].replace("bp", "").replace("ap", ""), flush=True)
r = kald(D + "v1beta1/options/trades", symbols=s, start="2024-02-16T15:00:00Z", end="2024-02-16T15:01:00Z", limit=100); print("OP trades", len((r.get("trades") or {}).get(s, [])), r.get("fejl", ""), flush=True)
r = kald("https://paper-api.alpaca.markets/v2/options/contracts", underlying_symbols="SPY", expiration_date="2024-02-16", status="inactive", limit=1000); print("OP kontrakter udløbne", len(r.get("option_contracts") or []), r.get("fejl", ""), flush=True)
r = kald(D + "v1beta1/options/bars", symbols=s, timeframe="1Day", start="2024-01-01", end="2024-03-01"); print("OP dage", len((r.get("bars") or {}).get(s, [])), r.get("fejl", ""), flush=True)
