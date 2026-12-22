"""Papirhandel. Et signal ved slutningen af en bar handles først på næste bars åbningskurs.

Alle bots starter og slutter dagen uden positioner, så en dag kan altid regnes forfra ud fra
bottens saldo ved dagens start. Derfor giver det samme resultat, om programmet kører hvert
5. minut eller én gang i timen.
"""
import numpy as np
from . import config as C


def run_day(mk, sig, a, b, equity, final):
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
