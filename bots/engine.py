"""Papirhandel. Et signal ved slutningen af en bar handles først på næste bars åbningskurs.

Alle bots starter og slutter dagen uden positioner, så en dag kan altid regnes forfra ud fra
bottens saldo ved dagens start. Derfor giver det samme resultat, om programmet kører hvert
5. minut eller én gang i timen.
"""
import numpy as np
from . import config as C


def run_limit_day(mk, sig, a, b, equity, final):
    """Som run_day, men med faste bud: sig["bid"] (T,N) er købsbuddet for næste bar (NaN = intet bud).

    Forsigtige antagelser: Pengene er bundet, mens et bud står, så der står højst bud på de ledige pladser.
    Åbner næste bar under buddet, afvises det (det ville have kostet fuldt gebyr). Købes der i en bar, kan
    stoppet rammes i samme bar, men salgsbuddet tidligst i den næste. Stop, tid og dagens slutning sælger
    til markedskurs med fuldt gebyr og spread.
    """
    slots, hold = C.SLOTS[mk.name], sig.get("hold", 10**9) / C.BAR_MIN
    bid, stop_p, target_p = sig["bid"], sig["stop"], sig["target"]
    cash, pos, trades, quotes, sell, cool, entries = equity, {}, [], {}, {}, {}, 0

    def close(n, t, px, why, maker):
        nonlocal cash
        p = pos.pop(n)
        extra = C.STOP_EXTRA_SLIP if why == "stop" else 0
        px_net = px if maker else px * (1 - C.slip(mk.name, mk.syms[n]) - extra)
        rate = C.CRYPTO_MAKER_FEE if maker else C.CRYPTO_FEE
        got = p["sh"] * px_net * (1 - rate)
        cash += got
        trades.append(dict(sym=mk.syms[n], ind=int(mk.ts[p["t"]]), ud=int(mk.ts[t]), koeb=p["raw"], salg=float(px),
                           brutto=round(float(p["sh"] * (px - p["raw"])), 4), netto=round(float(got - p["cost"]), 4),
                           aarsag=why))
        cool[n] = t + C.COOLDOWN_BARS

    for t in range(a, b):
        for n, why in sell.items():
            close(n, t, mk.o[t, n], why, False)
        sell = {}
        held = list(pos)
        for n in held:
            p = pos[n]
            stop, target = p["raw"] * (1 - stop_p), p["raw"] * (1 + target_p)
            if mk.l[t, n] <= stop:
                close(n, t, min(mk.o[t, n], stop), "stop", False)
            elif mk.h[t, n] >= target * (1 + C.FILL_THROUGH):
                close(n, t, target, "mål", True)
        for n, (px, budget) in quotes.items():
            if n in pos or mk.o[t, n] <= px or mk.l[t, n] > px * (1 - C.FILL_THROUGH) or entries >= C.MAX_ENTRIES_PER_DAY:
                continue
            cost = budget
            sh = cost * (1 - C.CRYPTO_MAKER_FEE) / px
            cash -= cost
            pos[n] = dict(sh=sh, raw=px, cost=cost, t=t)
            entries += 1
            if mk.l[t, n] <= px * (1 - stop_p):
                close(n, t, px * (1 - stop_p), "stop", False)
        quotes = {}
        left = mk.mtc[t]
        for n, p in pos.items():
            if left <= C.FLAT_MIN:
                sell[n] = "dagen slutter"
            elif t - p["t"] + 1 >= hold:
                sell[n] = "tid"
        free = slots - len(pos)
        if left > C.LAST_ENTRY_MIN and entries < C.MAX_ENTRIES_PER_DAY and free > 0:
            gap = bid[t] / mk.c[t] - 1                       # de bud, der er tættest på kursen, får pengene
            cand = [n for n in np.argsort(-np.where(np.isfinite(gap), gap, -np.inf), kind="stable")
                    if np.isfinite(gap[n]) and gap[n] < 0 and mk.tradable[n] and n not in pos and cool.get(n, -1) <= t]
            for n in cand[:free]:
                quotes[n] = (float(bid[t, n]), cash / free)
    if final:
        for n in list(pos):
            close(n, b - 1, mk.c[b - 1, n], "dagen slutter", False)
    value = cash + sum(p["sh"] * mk.c[b - 1, n] for n, p in pos.items())
    opened = [dict(sym=mk.syms[n], ind=int(mk.ts[p["t"]]), koeb=p["raw"], nu=float(mk.c[b - 1, n]),
                   afkast=float(mk.c[b - 1, n] / p["raw"] - 1)) for n, p in pos.items()]
    return float(value), trades, opened


def run_day(mk, sig, a, b, equity, final):
    if "bid" in sig:
        return run_limit_day(mk, sig, a, b, equity, final)
    return run_market_day(mk, sig, a, b, equity, final)


def run_market_day(mk, sig, a, b, equity, final):
    """Handler barerne a..b-1 (én dag). final=False: dagen er i gang, åbne positioner beholdes."""
    slots = C.SLOTS[mk.name]
    score, exit_ = sig["score"], sig["exit"]
    stop_p, target_p = sig.get("stop"), sig.get("target")
    hold = sig.get("hold", 10**9) / C.BAR_MIN
    cash, pos, trades = equity, {}, []
    sell, buy, cool, entries = {}, [], {}, 0

    def close(n, t, px, why):
        nonlocal cash
        p = pos.pop(n)
        px_net = px * (1 - C.slip(mk.name, mk.syms[n]))
        f = C.fee(mk.name, p["sh"], px_net)
        cash += p["sh"] * px_net - f
        gross = p["sh"] * (px - p["raw"])
        net = p["sh"] * px_net - f - p["cost"]
        trades.append(dict(sym=mk.syms[n], ind=int(mk.ts[p["t"]]), ud=int(mk.ts[t]), koeb=p["raw"], salg=float(px),
                           brutto=round(float(gross), 4), netto=round(float(net), 4), aarsag=why))
        cool[n] = t + C.COOLDOWN_BARS

    for t in range(a, b):
        for n, why in sell.items():
            if n in pos:
                close(n, t, mk.o[t, n], why)
        sell = {}
        for n in buy:
            if n in pos or len(pos) >= slots:
                continue
            value = cash + sum(p["sh"] * mk.o[t, m] for m, p in pos.items())
            budget = min(cash, value / slots)
            raw = float(mk.o[t, n])
            px = raw * (1 + C.slip(mk.name, mk.syms[n]))
            sh = budget / px
            sh -= C.fee(mk.name, sh, px) / px       # gebyret skal kunne være i budgettet
            cost = sh * px + C.fee(mk.name, sh, px)
            cash -= cost
            pos[n] = dict(sh=sh, raw=raw, cost=cost, t=t)
            entries += 1
        buy = []
        for n in list(pos):
            p = pos[n]
            if stop_p and mk.l[t, n] <= p["raw"] * (1 - stop_p):       # stop før mål, hvis begge rammes
                close(n, t, min(mk.o[t, n], p["raw"] * (1 - stop_p)), "stop")
            elif target_p and mk.h[t, n] >= p["raw"] * (1 + target_p):
                close(n, t, max(mk.o[t, n], p["raw"] * (1 + target_p)), "mål")
        left = mk.mtc[t]
        for n, p in pos.items():
            if left <= C.FLAT_MIN:
                sell[n] = "dagen slutter"
            elif exit_[t, n]:
                sell[n] = "signal"
            elif t - p["t"] + 1 >= hold:
                sell[n] = "tid"
        if left > C.LAST_ENTRY_MIN and entries < C.MAX_ENTRIES_PER_DAY:
            free = slots - len(pos) + len(sell)
            row = score[t]
            if free > 0:
                cand = [n for n in np.argsort(-np.where(np.isfinite(row), row, -np.inf), kind="stable")
                        if np.isfinite(row[n]) and mk.tradable[n] and n not in pos and cool.get(n, -1) <= t]
                buy = cand[:min(free, C.MAX_ENTRIES_PER_DAY - entries)]
    if final:
        for n in list(pos):
            close(n, b - 1, mk.c[b - 1, n], "dagen slutter")
    value = cash + sum(p["sh"] * mk.c[b - 1, n] for n, p in pos.items())
    opened = [dict(sym=mk.syms[n], ind=int(mk.ts[p["t"]]), koeb=p["raw"], nu=float(mk.c[b - 1, n]),
                   afkast=float(mk.c[b - 1, n] / p["raw"] - 1)) for n, p in pos.items()]
    return float(value), trades, opened
