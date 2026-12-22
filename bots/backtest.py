"""Historisk test på krypto ud fra Binances månedsfiler: python -m bots.backtest MAPPE
Bruges til at fange fejl og give et fingerpeg. Den er ikke bevis, og tallene er ikke brugt til at vælge regler."""
import json
import sys
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from . import config as C
from .data import crypto_market
from .engine import run_day
from .run import ROOT, bots, day_slices

MK = None


def load(folder):
    bars = {}
    for s in C.CRYPTO:
        bars[s] = {}
        for f in sorted(Path(folder).glob(f"{s}USDT-5m-*.zip")):
            z = zipfile.ZipFile(f)
            for line in z.read(z.namelist()[0]).decode().splitlines():
                x = line.split(",")
                if x[0].isdigit():
                    ts = int(x[0]) // (10**6 if len(x[0]) > 13 else 1000)
                    bars[s][ts] = tuple(float(y) for y in x[1:6])
    t0, t1 = max(min(b) for b in bars.values()), min(max(b) for b in bars.values()) + 300
    return crypto_market(bars, t0, t1)


def one(k):
    bid, s, p = bots("krypto")[k]
    sig = s["fn"](MK, p)
    eq, tr, daily = C.START_CAPITAL, [], []
    for d, a, b in day_slices(MK)[C.WARMUP_DAYS["krypto"]:]:
        e0 = eq
        eq, t, _ = run_day(MK, sig, a, b, eq, True)
        tr += t
        daily.append(eq / e0 - 1)
    # Før omkostninger: gennemsnit pr. handel, så resultatet ikke afhænger af, at saldoen skrumper.
    g = [t["salg"] / t["koeb"] - 1 for t in tr]
    return dict(bot=bid, afkast=eq / C.START_CAPITAL - 1, handler=len(tr), brutto_pr_handel=sum(g) / len(g) if g else 0,
                vundet=sum(t["netto"] > 0 for t in tr), daily=daily)


def main(folder):
    global MK
    MK = load(folder)
    with ProcessPoolExecutor(2) as ex:             # fork: MK deles med arbejderne
        res = list(ex.map(one, range(len(bots("krypto")))))
    days = MK.days[C.WARMUP_DAYS["krypto"]:]
    n = MK.i("BTC")
    a = day_slices(MK)[C.WARMUP_DAYS["krypto"]][1]
    out = dict(fra=str(days[0]), til=str(days[-1]), btc=float(MK.c[-1, n] / MK.o[a, n] - 1),
               kurv=float((MK.c[-1] / MK.o[a] - 1).mean()), bots=[{k: v for k, v in r.items() if k != "daily"} for r in res])
    (ROOT / "data").mkdir(exist_ok=True)
    (ROOT / "data" / "historisk_test.json").write_text(json.dumps(out, indent=1) + "\n")
    for i in range(0, len(res), 3):
        g = res[i:i + 3]
        print(f"{g[0]['bot'][:-2]:14}", *(f"{r['afkast']:+7.1%} n={r['handler']:<5} br={r['brutto_pr_handel']*1e4:+6.1f}bp" for r in g))
    print({k: v for k, v in out.items() if k != "bots"})


if __name__ == "__main__":
    main(sys.argv[1])
