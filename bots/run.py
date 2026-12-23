"""Hovedprogram: henter kurser, afregner færdige dage, regner på dagen i dag og skriver sidens data.

    python -m bots.run            (kører rigtigt)
Afregnede dage tilføjes til data/ og ændres aldrig bagefter.
"""
import csv
import json
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

from . import config as C, data, meldinger, nasdaq, revolutx, revolutx_live, short
from .engine import run_day
from .report import build
from .strategies import LIVE

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
EQ, TR, START = DATA / "saldo.csv", DATA / "handler.csv", DATA / "start.json"
TR_COLS = ["dag", "bot", "sym", "ind", "ud", "koeb", "salg", "brutto", "netto", "aarsag"]


def read(path):
    return list(csv.DictReader(path.open())) if path.exists() else []


def append(path, cols, rows):
    new = not path.exists()
    with path.open("a", newline="") as f:
        w = csv.DictWriter(f, cols, lineterminator="\n")
        if new:
            w.writeheader()
        w.writerows(rows)


def bots(market):
    return [(f"{s['id']}-{i + 1}", s, p) for s in LIVE if s["market"] == market for i, p in enumerate(s["variants"])]


def signals(mk, wanted):
    return {bid: s["fn"](mk, p) for bid, s, p in wanted}


def is_final(mk, b):
    return mk.mtc[b - 1] == 0


def day_slices(mk):
    out = []
    for k, d in enumerate(mk.days):
        ix = (mk.sess == k).nonzero()[0]
        if len(ix):
            out.append((d, int(ix[0]), int(ix[-1]) + 1))
    return out


def control_value(mk, equity_row, a, b, first):
    """Kontrol-botten køber SPY på første dags åbning og sælger aldrig. Udbytte er ikke regnet med."""
    n = mk.i("SPY")
    if first:
        px = mk.o[a, n] * (1 + C.STOCK_SLIP)
        shares = (C.START_CAPITAL - C.IB_MIN) / px
    else:
        shares = float(equity_row["andele"])
    return shares * mk.c[b - 1, n], shares


def process(market, mk, start, last):
    """last: {bot: seneste række i saldo.csv}. Giver nye rækker, handler og dagens foreløbige stand."""
    want, rows, trades, live = bots(market), [], [], {}
    sigs = None
    for d, a, b in day_slices(mk):
        day = d.isoformat()
        if day < start or (any(r["dag"] >= day for r in [last.get(want[0][0])] if r)):
            continue
        sigs = sigs or signals(mk, want)
        final = is_final(mk, b)
        for bid, _, _ in want:
            eq = float(last[bid]["saldo"]) if bid in last else C.START_CAPITAL
            val, tr, op = run_day(mk, sigs[bid], a, b, eq, final)
            tr = [dict(dag=day, bot=bid, **t) for t in tr]
            if final:
                row = dict(dag=day, bot=bid, saldo=round(val, 4), andele="")
                rows.append(row); last[bid] = row; trades += tr
            else:
                live[bid] = dict(dag=day, saldo=val, handler=tr, aabne=op)
        if market == "aktier":
            val, sh = control_value(mk, last.get("kontrol"), a, b, "kontrol" not in last)
            if final:
                row = dict(dag=day, bot="kontrol", saldo=round(val, 4), andele=repr(float(sh)))
                rows.append(row); last["kontrol"] = row
            else:
                live["kontrol"] = dict(dag=day, saldo=val, handler=[], aabne=[])
    return rows, trades, live


def main(now=None):
    now = now or time.time()
    DATA.mkdir(exist_ok=True)
    starts = json.loads(START.read_text()) if START.exists() else {}
    today = datetime.fromtimestamp(now, timezone.utc).date()
    last = {r["bot"]: r for r in read(EQ)}
    live, status, failed = {}, {}, False
    for market, fetch in (("krypto", data.fetch_crypto), ("aktier", data.fetch_stocks)):
        if market == "aktier" and not data.alpaca_headers():
            status[market] = dict(ok=False, tekst="Venter på nøgler til Alpaca")
            continue
        try:
            done = [r["dag"] for b, r in last.items() if b.startswith(market[0] + "-")]
            since = datetime.fromisoformat(max(done)).date() if done else today
            mk = fetch(since - timedelta(days=C.WARMUP_DAYS[market]), now)
            # Første handelsdag er altid dagen efter, at botterne blev tændt: ingen handler bagud i tiden.
            starts.setdefault(market, (today + timedelta(days=1)).isoformat())
            rows, trades, lv = process(market, mk, starts[market], last)
            if rows:
                append(TR, TR_COLS, trades)
                append(EQ, ["dag", "bot", "saldo", "andele"], rows)
            live.update(lv)
            status[market] = dict(ok=True, kurser_til=int(mk.ts[-1]) + 300, start=starts[market])
            print(market, len(mk.ts), "barer,", len(rows), "nye dagsrækker,", len(trades), "nye handler")
        except Exception as e:                      # et marked må ikke stoppe det andet
            failed = True
            status[market] = dict(ok=False, tekst=f"Fejl: {e}")
            print("FEJL", market, repr(e), file=sys.stderr)
    extra = {}
    for navn, f in (("short", lambda: short.site_data(*short.update(DATA, now))), ("nasdaq", lambda: nasdaq.site_data(nasdaq.update(DATA, now))), ("meldinger", lambda: meldinger.site_data(*meldinger.update(DATA, now))),
                    ("revolutx", lambda: revolutx.site_data(revolutx.laes(DATA))), ("live", lambda: revolutx_live.site_data(*revolutx_live.laes(DATA))),
                    ("vild", lambda: revolutx_live.site_data(*revolutx_live.laes(DATA, True), True)), ("dybe", lambda: revolutx_live.site_data(*revolutx_live.laes(DATA, 2), 2))):     # de fire regnes i deres egne kørsler
        try:
            extra[navn] = f()
        except Exception as e:                      # et forsøg må ikke stoppe resten
            failed = True
            print("FEJL", navn, repr(e), file=sys.stderr)
    START.write_text(json.dumps(starts, indent=1) + "\n")
    build(ROOT, read(EQ), read(TR), live, status, now, extra)
    return failed


if __name__ == "__main__":
    sys.exit(main())
